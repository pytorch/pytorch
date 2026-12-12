from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

import torch

from . import _mlx5 as M, _status as S
from ._jit import compile_and_load
from ._ptx import ld_relaxed_sys_u64, ld_u32, load_i64, st_u32, st_u64, store_i64
from ._sync import debug_delay, NO_DELAY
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
LL_THREADS: int = 1024
POST_THREADS: int = 1024
BLOCKS_PER_SM: int = 1
WARP: int = 32
ROW_ALIGN: int = 64
SKIP: int = -1
PAGE: int = 4096


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _round_up(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


@dataclass(frozen=True)
class Layout:
    nodes: int
    slots: int
    piece: int
    ll_cap: int
    send: int
    rs: int
    ag_send: int
    ag: int
    ll_send: int
    ll_recv: int
    ll_dense: int
    nbytes: int


def layout(nodes: int, chunk_bytes: int, ll_cap: int, lag: int, base: int) -> Layout:
    piece = max(VEC_BYTES, chunk_bytes // nodes // PAGE * PAGE)
    count = 2 * lag + 2
    offsets = {}
    end = base
    for name, size in (
        ("send", count * nodes * piece),
        ("rs", count * nodes * piece),
        ("ag_send", count * piece),
        ("ag", count * nodes * piece),
        ("ll_send", 2 * 2 * ll_cap),
        ("ll_recv", 2 * nodes * 2 * ll_cap),
        ("ll_dense", nodes * ll_cap),
    ):
        offsets[name] = end
        end += _round_up(size, PAGE)
    return Layout(
        nodes=nodes,
        slots=count,
        piece=piece,
        ll_cap=ll_cap,
        nbytes=end - base,
        **offsets,
    )


def windows(nbytes: int, nodes: int, per_peer: int, piece: int) -> tuple[int, int, int]:
    grain = nodes * per_peer * VEC_BYTES
    capacity = nodes * (piece - per_peer * VEC_BYTES)
    count = _ceil_div(nbytes, capacity)
    wlen = _round_up(_ceil_div(nbytes, count), grain)
    split = wlen // nodes
    return wlen, split, split // per_peer


@cute.jit
def _part(
    length: Int64, parts: cutlass.Constexpr[int], align: cutlass.Constexpr[int]
) -> Int64:
    per = (length + Int64(parts - 1)) // Int64(parts)
    return (per + Int64(align - 1)) // Int64(align) * Int64(align)


@cute.jit
def _clamp(x: Int64, hi: Int64) -> Int64:
    return cutlass.min(cutlass.max(x, Int64(0)), hi)


@cute.jit
def _peer_node(q: cutlass.Constexpr[int], me: Int32) -> Int64:
    node = Int64(q)
    if node >= Int64(me):
        node = node + Int64(1)
    return node


@cute.jit
def _copy_units(
    dst: Int64,
    src: Int64,
    nbytes: Int64,
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bdim, _, _ = cute.arch.block_dim()
    units = Int32(nbytes // Int64(vec * dtype.width // 8))
    step = bdim * Int32(UNROLL)
    full = units // step * step
    for i in cutlass.range(tidx, full, step):
        values = [
            vec_tensor(src, i + Int32(u) * bdim, dtype, vec).load()
            for u in range(UNROLL)
        ]
        for u in cutlass.range_constexpr(UNROLL):
            vec_tensor(dst, i + Int32(u) * bdim, dtype, vec).store(values[u])
    for i in cutlass.range(full + tidx, units, bdim):
        vec_tensor(dst, i, dtype, vec).store(vec_tensor(src, i, dtype, vec).load())


@cute.kernel
def _hier_net_flush_kernel(
    table: Int64,
    state: Int64,
    control: Int64,
    rows: Int32,
    timeout_ns: Int64,
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if rows >= 0 and tidx % WARP == 0:
        deadline = cute.arch.globaltimer() + timeout_ns
        for r in cutlass.range(tidx // WARP, rows, POST_THREADS // WARP):
            M.drain(table, state, Int64(r), Int64(0), 0, deadline, control, bounded)


@cute.jit
def _gather_window(
    table: Int64,
    state: Int64,
    control: Int64,
    region: Int64,
    dst: Int64,
    me: Int32,
    w: Int64,
    nbytes: Int64,
    wlen: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    ag_off: Int64,
    k: Int64,
    deadline: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    count: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        for q in cutlass.range_constexpr(nodes - 1):
            M.receive(table, state, Int64(q * per_peer) + k, deadline, control, bounded)
    cute.arch.sync_threads()
    p = w % Int64(count)
    base = w * wlen
    wl = cutlass.min(wlen, nbytes - base)
    off = k * sub
    line = Int64(nodes) * slot
    for n in cutlass.range_constexpr(nodes):
        if Int32(n) != me:
            length = _clamp(_clamp(wl - Int64(n) * split, split) - off, sub)
            _copy_units(
                dst + base + Int64(n) * split + off,
                region + ag_off + p * line + Int64(n) * slot + off,
                length,
                dtype,
                vec,
            )


@cute.kernel
def _hier_net_all_reduce_kernel(
    table: Int64,
    state: Int64,
    control: Int64,
    region: Int64,
    src: Int64,
    dst: Int64,
    me: Int32,
    nbytes: Int64,
    wlen: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    send_off: Int64,
    rs_off: Int64,
    ag_send_off: Int64,
    ag_off: Int64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    divisor: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    lag: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    if nbytes >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        count = 2 * lag + 2
        keep = count + 1
        k = Int64(bidx)
        off = k * sub
        line = Int64(nodes) * slot
        windows = (nbytes + wlen - Int64(1)) // wlen
        for it in cutlass.range(Int32(windows) + Int32(2 * lag + 1)):
            i = Int64(it)
            if i < windows:
                p = i % Int64(count)
                base = i * wlen
                wl = cutlass.min(wlen, nbytes - base)
                for n in cutlass.range_constexpr(nodes):
                    length = _clamp(_clamp(wl - Int64(n) * split, split) - off, sub)
                    _copy_units(
                        region + send_off + p * line + Int64(n) * slot + off,
                        src + base + Int64(n) * split + off,
                        length,
                        dtype,
                        vec,
                    )
                cute.arch.sync_threads()
                if tidx == 0:
                    for q in cutlass.range_constexpr(nodes - 1):
                        n = _peer_node(q, me)
                        length = _clamp(_clamp(wl - n * split, split) - off, sub)
                        M.post(
                            table,
                            state,
                            Int64(q * per_peer) + k,
                            rs_off + p * line + Int64(me) * slot + off,
                            send_off + p * line + n * slot + off,
                            length,
                            True,
                            keep,
                            deadline,
                            control,
                            bounded,
                        )
            g = i - Int64(2 * lag + 1)
            if g >= Int64(0):
                _gather_window(
                    table,
                    state,
                    control,
                    region,
                    dst,
                    me,
                    g,
                    nbytes,
                    wlen,
                    split,
                    sub,
                    slot,
                    ag_off,
                    k,
                    deadline,
                    nodes,
                    per_peer,
                    dtype,
                    vec,
                    count,
                    bounded,
                )
            j = i - Int64(lag)
            if j >= Int64(0):
                if j < windows:
                    p = j % Int64(count)
                    base = j * wlen
                    wl = cutlass.min(wlen, nbytes - base)
                    if tidx == 0:
                        for q in cutlass.range_constexpr(nodes - 1):
                            M.receive(
                                table,
                                state,
                                Int64(q * per_peer) + k,
                                deadline,
                                control,
                                bounded,
                            )
                    cute.arch.sync_threads()
                    mine = _clamp(_clamp(wl - Int64(me) * split, split) - off, sub)
                    bases = []
                    for n in cutlass.range_constexpr(nodes):
                        b = region + rs_off + p * line + Int64(n) * slot + off
                        if Int32(n) == me:
                            b = region + send_off + p * line + Int64(me) * slot + off
                        bases.append(b)
                    out = dst + base + Int64(me) * split + off
                    staged = region + ag_send_off + p * slot + off
                    units = Int32(mine // Int64(vec * dtype.width // 8))
                    for u in cutlass.range(tidx, units, bdim):
                        acc = reduce_vectors(
                            [vec_tensor(b, u, dtype, vec) for b in bases]
                        )
                        res = finish(acc, dtype, divisor)
                        vec_tensor(staged, u, dtype, vec).store(res)
                        vec_tensor(out, u, dtype, vec).store(res)
                    cute.arch.sync_threads()
                    if tidx == 0:
                        for q in cutlass.range_constexpr(nodes - 1):
                            M.post(
                                table,
                                state,
                                Int64(q * per_peer) + k,
                                ag_off + p * line + Int64(me) * slot + off,
                                ag_send_off + p * slot + off,
                                mine,
                                True,
                                keep,
                                deadline,
                                control,
                                bounded,
                            )


@cute.kernel
def _hier_net_ll_all_reduce_kernel(
    table: Int64,
    state: Int64,
    counter: Int64,
    control: Int64,
    region: Int64,
    src: Int64,
    out: Int64,
    me: Int32,
    nbytes: Int64,
    ll_cap: Int64,
    ll_send: Int64,
    ll_recv: Int64,
    ll_dense: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    divisor: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if nbytes >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        rows = (nodes - 1) * per_peer
        deadline = cute.arch.globaltimer() + timeout_ns
        epoch = load_i64(counter, 0) + Int64(1)
        flag = epoch & Int64(0xFFFFFFFF)
        parity = epoch & Int64(1)
        words = nbytes // Int64(4)
        line = Int64(2) * ll_cap
        send = ll_send + parity * line
        recv = region + ll_recv + parity * Int64(nodes) * line
        if tidx % WARP == 0:
            for r in cutlass.range(tidx // WARP, rows, LL_THREADS // WARP):
                M.drain(table, state, Int64(r), Int64(1), 1, deadline, control, bounded)
        cute.arch.sync_threads()
        for w in cutlass.range(tidx, Int32(words), LL_THREADS):
            word = Int64(ld_u32(src + Int64(w) * Int64(4))) & Int64(0xFFFFFFFF)
            st_u64(region + send + Int64(w) * Int64(8), (flag << Int64(32)) | word)
        cute.arch.sync_threads()
        if tidx % WARP == 0:
            for r in cutlass.range(tidx // WARP, rows, LL_THREADS // WARP):
                row = Int64(r)
                per = _part(words * Int64(8), per_peer, ROW_ALIGN)
                off = cutlass.min((row % Int64(per_peer)) * per, words * Int64(8))
                part = cutlass.min(per, words * Int64(8) - off)
                if part > Int64(0):
                    M.post(
                        table,
                        state,
                        row,
                        ll_recv + parity * Int64(nodes) * line + Int64(me) * line + off,
                        send + off,
                        part,
                        False,
                        1,
                        deadline,
                        control,
                        bounded,
                    )
        debug_delay(3, delay_phase, delay_ns, debug)
        for w in cutlass.range(tidx, Int32(words), LL_THREADS):
            for n in cutlass.range_constexpr(nodes):
                if Int32(n) != me:
                    addr = recv + Int64(n) * line + Int64(w) * Int64(8)
                    v = ld_relaxed_sys_u64(addr)
                    spins = Int32(0)
                    while ((v >> Int64(32)) & Int64(0xFFFFFFFF)) != flag:
                        spins = spins + Int32(1)
                        if S.check(
                            control,
                            spins,
                            deadline,
                            S.LL_TIMEOUT,
                            addr,
                            Int64(n),
                            v,
                            bounded,
                        ) != Int64(0):
                            v = Int64(flag) << Int64(32)
                        else:
                            v = ld_relaxed_sys_u64(addr)
                    st_u32(
                        region + ll_dense + Int64(n) * ll_cap + Int64(w) * Int64(4),
                        Int32(v),
                    )
        cute.arch.sync_threads()
        bases = []
        for n in cutlass.range_constexpr(nodes):
            base = region + ll_dense + Int64(n) * ll_cap
            if Int32(n) == me:
                base = src
            bases.append(base)
        units = Int32(nbytes // Int64(vec * dtype.width // 8))
        for i in cutlass.range(tidx, units, LL_THREADS):
            acc = reduce_vectors([vec_tensor(b, i, dtype, vec) for b in bases])
            vec_tensor(out, i, dtype, vec).store(finish(acc, dtype, divisor))
        cute.arch.sync_threads()
        if tidx == 0:
            store_i64(counter, 0, epoch)


@cute.jit
def _launch_flush(
    table: Int64,
    state: Int64,
    control: Int64,
    rows: Int32,
    timeout_ns: Int64,
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _hier_net_flush_kernel(table, state, control, rows, timeout_ns, bounded).launch(
        grid=[1, 1, 1], block=[POST_THREADS, 1, 1], smem=0, stream=stream
    )


@cute.jit
def _launch_ll(
    table: Int64,
    state: Int64,
    counter: Int64,
    control: Int64,
    region: Int64,
    src: Int64,
    out: Int64,
    me: Int32,
    nbytes: Int64,
    ll_cap: Int64,
    ll_send: Int64,
    ll_recv: Int64,
    ll_dense: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    divisor: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _hier_net_ll_all_reduce_kernel(
        table,
        state,
        counter,
        control,
        region,
        src,
        out,
        me,
        nbytes,
        ll_cap,
        ll_send,
        ll_recv,
        ll_dense,
        timeout_ns,
        delay_phase,
        delay_ns,
        nodes,
        per_peer,
        divisor,
        dtype,
        vec,
        bounded,
        debug,
    ).launch(grid=[1, 1, 1], block=[LL_THREADS, 1, 1], smem=0, stream=stream)


@cute.jit
def _launch_all_reduce(
    table: Int64,
    state: Int64,
    control: Int64,
    region: Int64,
    src: Int64,
    dst: Int64,
    me: Int32,
    nbytes: Int64,
    wlen: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    send_off: Int64,
    rs_off: Int64,
    ag_send_off: Int64,
    ag_off: Int64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    divisor: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    lag: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _hier_net_all_reduce_kernel(
        table,
        state,
        control,
        region,
        src,
        dst,
        me,
        nbytes,
        wlen,
        split,
        sub,
        slot,
        send_off,
        rs_off,
        ag_send_off,
        ag_off,
        timeout_ns,
        nodes,
        per_peer,
        divisor,
        dtype,
        vec,
        lag,
        bounded,
    ).launch(
        grid=[per_peer, 1, 1],
        block=[THREADS, 1, 1],
        smem=0,
        stream=stream,
        min_blocks_per_mp=BLOCKS_PER_SM,
    )


@cache
def flush_kernel(bounded: bool, device: int) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_flush,
            (i64, i64, i64, i32, i64, bounded, compile_stream()),
            (0, 0, 0, SKIP, 0, raw_stream()),
        )


@cache
def ll_kernel(
    nodes: int,
    per_peer: int,
    divisor: int,
    dtype: torch.dtype,
    vec: int,
    bounded: bool,
    debug: bool,
    device: int,
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_ll,
            (
                *(i64,) * 7,
                i32,
                *(i64,) * 6,
                i32,
                i64,
                nodes,
                per_peer,
                divisor,
                CUTE_DTYPES[dtype],
                vec,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, 0, SKIP, 0, 0, 0, 0, 0, *NO_DELAY, raw_stream()),
        )


@cache
def all_reduce_kernel(
    nodes: int,
    per_peer: int,
    divisor: int,
    dtype: torch.dtype,
    vec: int,
    lag: int,
    bounded: bool,
    device: int,
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_all_reduce,
            (
                *(i64,) * 6,
                i32,
                *(i64,) * 10,
                nodes,
                per_peer,
                divisor,
                CUTE_DTYPES[dtype],
                vec,
                lag,
                bounded,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, SKIP, 1, 1, 1, 1, 0, 0, 0, 0, 0, raw_stream()),
        )
