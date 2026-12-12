from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

import torch

from . import _status as S, _sync
from ._jit import compile_and_load
from ._ptx import ld_v4, load_i64, multimem_st_v4, multimem_sum_v4, st_v4
from ._vec import (
    compile_stream,
    CUTE_DTYPES,
    finish,
    NVLS_PTX,
    raw_stream,
    reduce_vectors,
    UNROLL,
    VEC_BYTES,
    vec_tensor,
)


THREADS: int = 512
SKIP: int = -1


def blocks(n_vec: int) -> int:
    return max(1, min(_sync.MAX_BLOCKS, -(-n_vec // THREADS)))


@cute.jit
def _copy(dst: Int64, src: Int64, n_vec: Int32) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    gdim, _, _ = cute.arch.grid_dim()
    stride = gdim * bdim
    step = stride * Int32(UNROLL)
    full = n_vec // step * step
    for i in cutlass.range(bidx * bdim + tidx, full, step):
        values = [
            ld_v4(src + Int64(i + Int32(u) * stride) * Int64(VEC_BYTES))
            for u in range(UNROLL)
        ]
        for u in cutlass.range_constexpr(UNROLL):
            st_v4(dst + Int64(i + Int32(u) * stride) * Int64(VEC_BYTES), values[u])
    for i in cutlass.range(full + bidx * bdim + tidx, n_vec, stride):
        st_v4(
            dst + Int64(i) * Int64(VEC_BYTES), ld_v4(src + Int64(i) * Int64(VEC_BYTES))
        )


@cute.kernel
def _hier_reduce_scatter_kernel(
    src: Int64,
    copy: Int32,
    bufs: Int64,
    pads: Int64,
    mc: Int64,
    control: Int64,
    rank: Int32,
    in_off: Int64,
    dst: Int64,
    n_vec: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    local_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    divisor: cutlass.Constexpr[int],
    nvls: cutlass.Constexpr[bool],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if n_vec >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gdim, _, _ = cute.arch.grid_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        S.enter(control)
        vec = VEC_BYTES * 8 // dtype.width
        mine = load_i64(bufs, rank) + in_off
        _sync.debug_delay(0, delay_phase, delay_ns, debug)
        seg = Int64(n_vec) * Int64(VEC_BYTES)
        if copy != Int32(0):
            for r in cutlass.range_constexpr(local_size):
                _copy(mine + Int64(r) * seg, src + Int64(r) * seg, n_vec)
        _sync.barrier(pads, rank, _sync.COPIED, control, deadline, local_size, bounded)
        _sync.debug_delay(1, delay_phase, delay_ns, debug)
        first = rank * n_vec
        stride = gdim * bdim
        step = stride * Int32(UNROLL)
        full = n_vec // step * step
        if cutlass.const_expr(nvls):
            cute.arch.fence_proxy("alias")
            at = mc + in_off + Int64(first) * Int64(VEC_BYTES)
            for i in cutlass.range(bidx * bdim + tidx, full, step):
                sums = [
                    multimem_sum_v4(
                        at + Int64(i + Int32(u) * stride) * Int64(VEC_BYTES),
                        NVLS_PTX[dtype],
                    )
                    for u in range(UNROLL)
                ]
                for u in cutlass.range_constexpr(UNROLL):
                    st_v4(
                        dst + Int64(i + Int32(u) * stride) * Int64(VEC_BYTES), sums[u]
                    )
            for i in cutlass.range(full + bidx * bdim + tidx, n_vec, stride):
                st_v4(
                    dst + Int64(i) * Int64(VEC_BYTES),
                    multimem_sum_v4(
                        at + Int64(i) * Int64(VEC_BYTES),
                        NVLS_PTX[dtype],
                    ),
                )
        else:
            peers = [load_i64(bufs, r) + in_off for r in range(local_size)]
            for i in cutlass.range(bidx * bdim + tidx, full, step):
                loaded = [
                    [
                        vec_tensor(p, first + i + Int32(u) * stride, dtype, vec)
                        for p in peers
                    ]
                    for u in range(UNROLL)
                ]
                for u in cutlass.range_constexpr(UNROLL):
                    vec_tensor(dst, i + Int32(u) * stride, dtype, vec).store(
                        finish(reduce_vectors(loaded[u]), dtype, divisor)
                    )
            for i in cutlass.range(full + bidx * bdim + tidx, n_vec, stride):
                vec_tensor(dst, i, dtype, vec).store(
                    finish(
                        reduce_vectors(
                            [vec_tensor(p, first + i, dtype, vec) for p in peers]
                        ),
                        dtype,
                        divisor,
                    )
                )
        _sync.barrier(pads, rank, _sync.REDUCED, control, deadline, local_size, bounded)


@cute.kernel
def _hier_all_gather_kernel(
    dst: Int64,
    copy: Int32,
    bufs: Int64,
    pads: Int64,
    mc: Int64,
    control: Int64,
    rank: Int32,
    in_off: Int64,
    shard_off: Int64,
    n_vec: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    local_size: cutlass.Constexpr[int],
    nvls: cutlass.Constexpr[bool],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if n_vec >= 0:
        deadline = cute.arch.globaltimer() + timeout_ns
        S.enter(control)
        if cutlass.const_expr(nvls):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            bdim, _, _ = cute.arch.block_dim()
            gdim, _, _ = cute.arch.grid_dim()
            shard = load_i64(bufs, rank) + shard_off
            at = mc + in_off + Int64(rank * n_vec) * Int64(VEC_BYTES)
            stride = gdim * bdim
            step = stride * Int32(UNROLL)
            full = n_vec // step * step
            _sync.debug_delay(2, delay_phase, delay_ns, debug)
            for i in cutlass.range(bidx * bdim + tidx, full, step):
                values = [
                    ld_v4(shard + Int64(i + Int32(u) * stride) * Int64(VEC_BYTES))
                    for u in range(UNROLL)
                ]
                for u in cutlass.range_constexpr(UNROLL):
                    multimem_st_v4(
                        at + Int64(i + Int32(u) * stride) * Int64(VEC_BYTES), values[u]
                    )
            for i in cutlass.range(full + bidx * bdim + tidx, n_vec, stride):
                multimem_st_v4(
                    at + Int64(i) * Int64(VEC_BYTES),
                    ld_v4(shard + Int64(i) * Int64(VEC_BYTES)),
                )
            _sync.barrier(
                pads, rank, _sync.GATHER, control, deadline, local_size, bounded
            )
            cute.arch.fence_proxy("alias")
            if copy != Int32(0):
                seg = Int64(n_vec) * Int64(VEC_BYTES)
                gathered = load_i64(bufs, rank) + in_off
                for r in cutlass.range_constexpr(local_size):
                    part = gathered + Int64(r) * seg
                    if Int32(r) == rank:
                        part = shard
                    _copy(dst + Int64(r) * seg, part, n_vec)
        else:
            _sync.barrier(
                pads, rank, _sync.GATHER, control, deadline, local_size, bounded
            )
            _sync.debug_delay(2, delay_phase, delay_ns, debug)
            for r in cutlass.range_constexpr(local_size):
                _copy(
                    dst + Int64(r) * Int64(n_vec) * Int64(VEC_BYTES),
                    load_i64(bufs, r) + shard_off,
                    n_vec,
                )


@cute.jit
def _launch_reduce_scatter(
    src: Int64,
    copy: Int32,
    bufs: Int64,
    pads: Int64,
    mc: Int64,
    control: Int64,
    rank: Int32,
    in_off: Int64,
    dst: Int64,
    n_vec: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    grid: Int32,
    local_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    divisor: cutlass.Constexpr[int],
    nvls: cutlass.Constexpr[bool],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _hier_reduce_scatter_kernel(
        src,
        copy,
        bufs,
        pads,
        mc,
        control,
        rank,
        in_off,
        dst,
        n_vec,
        timeout_ns,
        delay_phase,
        delay_ns,
        local_size,
        dtype,
        divisor,
        nvls,
        bounded,
        debug,
    ).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


@cute.jit
def _launch_all_gather(
    dst: Int64,
    copy: Int32,
    bufs: Int64,
    pads: Int64,
    mc: Int64,
    control: Int64,
    rank: Int32,
    in_off: Int64,
    shard_off: Int64,
    n_vec: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    grid: Int32,
    local_size: cutlass.Constexpr[int],
    nvls: cutlass.Constexpr[bool],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _hier_all_gather_kernel(
        dst,
        copy,
        bufs,
        pads,
        mc,
        control,
        rank,
        in_off,
        shard_off,
        n_vec,
        timeout_ns,
        delay_phase,
        delay_ns,
        local_size,
        nvls,
        bounded,
        debug,
    ).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


@cache
def reduce_scatter_kernel(
    local_size: int,
    dtype: torch.dtype,
    divisor: int,
    nvls: bool,
    bounded: bool,
    debug: bool,
    device: int,
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_reduce_scatter,
            (
                i64,
                i32,
                *(i64,) * 4,
                i32,
                i64,
                i64,
                i32,
                i64,
                i32,
                i64,
                i32,
                local_size,
                CUTE_DTYPES[dtype],
                divisor,
                nvls,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, 0, 0, SKIP, 0, *_sync.NO_DELAY, 1, raw_stream()),
        )


@cache
def all_gather_kernel(
    local_size: int, nvls: bool, bounded: bool, debug: bool, device: int
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_all_gather,
            (
                i64,
                i32,
                *(i64,) * 4,
                i32,
                i64,
                i64,
                i32,
                i64,
                i32,
                i64,
                i32,
                local_size,
                nvls,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, 0, 0, SKIP, 0, *_sync.NO_DELAY, 1, raw_stream()),
        )
