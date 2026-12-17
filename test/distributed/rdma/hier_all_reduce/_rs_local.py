from __future__ import annotations

from functools import cache
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

import torch

from . import _pack, _status as S, _sync
from ._jit import compile_and_load
from ._ptx import ld_v4, load_i64, st_v4
from ._vec import (
    compile_stream,
    CUTE_DTYPES,
    finish,
    raw_stream,
    reduce_vectors,
    UNROLL,
    VEC_BYTES,
    vec_tensor,
)


THREADS: int = 512
SKIP: int = -1


@cute.jit
def _push(
    tensors: Int64,
    ntensors: Int32,
    peers: list[Int64],
    i: Int32,
    v0: Int64,
    at0: Int32,
    stride: Int32,
    row: Int64,
    blocks: cutlass.Constexpr,
    me: cutlass.Constexpr[int],
    count: cutlass.Constexpr[int],
) -> Int32:
    nodes = len(blocks)
    stores = []
    for u in cutlass.range_constexpr(count):
        at = at0 + Int32(u) * stride
        p = v0 + Int64(at)
        i = _pack.locate(tensors, ntensors, i, p)
        for r in cutlass.range_constexpr(len(blocks[0])):
            if cutlass.const_expr(r != me):
                for n in cutlass.range_constexpr(nodes):
                    addr = peers[r] + Int64(me * nodes + n) * row
                    value = ld_v4(_pack.source(tensors, i, blocks[n][r], p))
                    stores.append((addr + Int64(at) * Int64(VEC_BYTES), value))
    for addr, value in stores:
        st_v4(addr, value)
    return i


@cute.jit
def _reduce(
    tensors: Int64,
    ntensors: Int32,
    mine: Int64,
    dst: Int64,
    i: Int32,
    v0: Int64,
    at0: Int32,
    stride: Int32,
    row: Int64,
    blocks: cutlass.Constexpr,
    me: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    divisor: cutlass.Constexpr[int],
    count: cutlass.Constexpr[int],
) -> Int32:
    nodes = len(blocks)
    vec = VEC_BYTES * 8 // dtype.width
    results = []
    for u in cutlass.range_constexpr(count):
        at = at0 + Int32(u) * stride
        p = v0 + Int64(at)
        i = _pack.locate(tensors, ntensors, i, p)
        for n in cutlass.range_constexpr(nodes):
            parts = []
            for r in cutlass.range_constexpr(len(blocks[0])):
                if cutlass.const_expr(r == me):
                    addr = _pack.source(tensors, i, blocks[n][me], p)
                else:
                    addr = mine + Int64(r * nodes + n) * row
                    addr = addr + Int64(at) * Int64(VEC_BYTES)
                parts.append(vec_tensor(addr, 0, dtype, vec))
            if cutlass.const_expr(nodes == 1):
                out = _pack.target(tensors, i, p)
            else:
                out = dst + Int64(n) * row + Int64(at) * Int64(VEC_BYTES)
            results.append((out, finish(reduce_vectors(parts), dtype, divisor)))
    for out, value in results:
        vec_tensor(out, 0, dtype, vec).store(value)
    return i


@cute.kernel
def _rs_local_kernel(
    tensors: Int64,
    ntensors: Int32,
    bufs: Int64,
    pads: Int64,
    control: Int64,
    inbox: Int64,
    dst: Int64,
    v0: Int64,
    n_vec: Int32,
    cap: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    blocks: cutlass.Constexpr,
    me: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    divisor: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    local_size = len(blocks[0])
    if n_vec >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gdim, _, _ = cute.arch.grid_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        S.enter(control)
        rank = Int32(me)
        first = bidx * bdim + tidx
        stride = gdim * bdim
        step = stride * Int32(UNROLL)
        full = n_vec // step * step
        row = cap * Int64(VEC_BYTES)
        mine = Int64(0)
        _sync.debug_delay(0, delay_phase, delay_ns, debug)
        if cutlass.const_expr(local_size > 1):
            peers = [load_i64(bufs, r) + inbox for r in range(local_size)]
            mine = peers[me]
            i = Int32(0)
            for v in cutlass.range(first, full, step):
                i = _push(
                    tensors, ntensors, peers, i, v0, v, stride, row, blocks, me, UNROLL
                )
            for v in cutlass.range(full + first, n_vec, stride):
                i = _push(
                    tensors, ntensors, peers, i, v0, v, stride, row, blocks, me, 1
                )
            _sync.barrier(
                pads, rank, _sync.COPIED, control, deadline, local_size, bounded
            )
        _sync.debug_delay(1, delay_phase, delay_ns, debug)
        j = Int32(0)
        for v in cutlass.range(first, full, step):
            j = _reduce(
                tensors,
                ntensors,
                mine,
                dst,
                j,
                v0,
                v,
                stride,
                row,
                blocks,
                me,
                dtype,
                divisor,
                UNROLL,
            )
        for v in cutlass.range(full + first, n_vec, stride):
            j = _reduce(
                tensors,
                ntensors,
                mine,
                dst,
                j,
                v0,
                v,
                stride,
                row,
                blocks,
                me,
                dtype,
                divisor,
                1,
            )
        if cutlass.const_expr(local_size > 1):
            _sync.barrier(
                pads, rank, _sync.REDUCED, control, deadline, local_size, bounded
            )


@cute.jit
def _launch(
    tensors: Int64,
    ntensors: Int32,
    bufs: Int64,
    pads: Int64,
    control: Int64,
    inbox: Int64,
    dst: Int64,
    v0: Int64,
    n_vec: Int32,
    cap: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    grid: Int32,
    blocks: cutlass.Constexpr,
    me: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    divisor: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _rs_local_kernel(
        tensors,
        ntensors,
        bufs,
        pads,
        control,
        inbox,
        dst,
        v0,
        n_vec,
        cap,
        timeout_ns,
        delay_phase,
        delay_ns,
        blocks,
        me,
        dtype,
        divisor,
        bounded,
        debug,
    ).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


@cache
def local_kernel(
    blocks: tuple[tuple[int, ...], ...],
    me: int,
    dtype: torch.dtype,
    divisor: int,
    bounded: bool,
    debug: bool,
    device: int,
) -> Callable[..., None]:
    """
    Level 1 of the reduce-scatter. ``blocks[n][l]`` is the block of local rank
    ``l`` of node ``n``, and ``me`` is the local rank. Each rank writes, for
    each local peer and node, the peer's block of its inputs into the peer's
    inbox. After a barrier, it adds the slices of all local ranks in local rank
    order and writes one partial for each node, or the outputs on one node.
    """
    i64, i32 = Int64(0), Int32(0)
    args: list[Any] = [i64, i32, *(i64,) * 6, i32, i64, i64, i32, i64, i32]
    with torch.cuda.device(device):
        return compile_and_load(
            _launch,
            (
                *args,
                blocks,
                me,
                CUTE_DTYPES[dtype],
                divisor,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, 0, SKIP, 0, 0, *_sync.NO_DELAY, 1, raw_stream()),
        )
