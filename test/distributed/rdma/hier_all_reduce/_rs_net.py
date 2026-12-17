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

from . import _mlx5 as M, _pack, _sync
from ._jit import compile_and_load
from ._ptx import load_i64, store_i64
from ._vec import (
    compile_stream,
    CUTE_DTYPES,
    finish,
    raw_stream,
    reduce_vectors,
    VEC_BYTES,
    vec_tensor,
)


THREADS: int = 512
BLOCKS_PER_SM: int = 1
SKIP: int = -1
# The chunks of a CTA's slice: at least 64 KiB and at most 64, so that the
# writes of two calls fit in the receive queue (QUEUE_DEPTH 256).
MIN_CHUNK: int = 4096
MAX_CHUNKS: int = 64
KEEP: int = 2 * MAX_CHUNKS


@cute.kernel
def _rs_net_kernel(
    table: Int64,
    state: Int64,
    epochs: Int64,
    control: Int64,
    region: Int64,
    tensors: Int64,
    ntensors: Int32,
    send: Int64,
    recv: Int64,
    v0: Int64,
    n_vec: Int32,
    cap: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    nodes: cutlass.Constexpr[int],
    node: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    divisor: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if n_vec >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        vec = VEC_BYTES * 8 // dtype.width
        k = Int64(bidx)
        # Each CTA counts the calls, so that all CTAs of a call use the same
        # receive area. A receive completion of call e + 1 tells that the peer
        # has finished call e, so two areas are sufficient.
        epoch = load_i64(epochs, k)
        row = cap * Int64(VEC_BYTES)
        inbox = recv + (epoch & Int64(1)) * Int64(nodes) * row
        per = (Int64(n_vec) + Int64(per_peer - 1)) // Int64(per_peer)
        lo = cutlass.min(k * per, Int64(n_vec))
        hi = cutlass.min(lo + per, Int64(n_vec))
        if hi > lo:
            # The slice goes in chunks, each one write with immediate, so that
            # the reduce of a chunk overlaps the transfer of the next ones.
            sub = cutlass.max(
                Int64(MIN_CHUNK), (hi - lo + Int64(MAX_CHUNKS - 1)) // Int64(MAX_CHUNKS)
            )
            chunks = (hi - lo + sub - Int64(1)) // sub
            if tidx == 0:
                for c in cutlass.range(chunks):
                    a = lo + c * sub
                    length = (cutlass.min(a + sub, hi) - a) * Int64(VEC_BYTES)
                    for q in cutlass.range_constexpr(nodes - 1):
                        n = q if q < node else q + 1
                        M.post(
                            table,
                            state,
                            Int64(q * per_peer) + k,
                            inbox + Int64(node) * row + a * Int64(VEC_BYTES),
                            send + Int64(n) * row + a * Int64(VEC_BYTES),
                            length,
                            True,
                            KEEP,
                            deadline,
                            control,
                            bounded,
                        )
            _sync.debug_delay(2, delay_phase, delay_ns, debug)
            bases = []
            for n in cutlass.range_constexpr(nodes):
                if cutlass.const_expr(n == node):
                    bases.append(region + send + Int64(n) * row)
                else:
                    bases.append(region + inbox + Int64(n) * row)
            i = Int32(0)
            for c in cutlass.range(chunks):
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
                a = lo + c * sub
                b = cutlass.min(a + sub, hi)
                for v in cutlass.range(Int32(a) + tidx, Int32(b), bdim):
                    p = v0 + Int64(v)
                    i = _pack.locate(tensors, ntensors, i, p)
                    at = Int64(v) * Int64(VEC_BYTES)
                    acc = reduce_vectors(
                        [vec_tensor(x + at, 0, dtype, vec) for x in bases]
                    )
                    vec_tensor(_pack.target(tensors, i, p), 0, dtype, vec).store(
                        finish(acc, dtype, divisor)
                    )
            cute.arch.sync_threads()
            # The next part writes the send area. Wait for the NIC to read it.
            if tidx == 0:
                for q in cutlass.range_constexpr(nodes - 1):
                    M.drain(
                        table,
                        state,
                        Int64(q * per_peer) + k,
                        Int64(0),
                        0,
                        deadline,
                        control,
                        bounded,
                    )
        if tidx == 0:
            store_i64(epochs, k, epoch + Int64(1))


@cute.jit
def _launch(
    table: Int64,
    state: Int64,
    epochs: Int64,
    control: Int64,
    region: Int64,
    tensors: Int64,
    ntensors: Int32,
    send: Int64,
    recv: Int64,
    v0: Int64,
    n_vec: Int32,
    cap: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    nodes: cutlass.Constexpr[int],
    node: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    divisor: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _rs_net_kernel(
        table,
        state,
        epochs,
        control,
        region,
        tensors,
        ntensors,
        send,
        recv,
        v0,
        n_vec,
        cap,
        timeout_ns,
        delay_phase,
        delay_ns,
        nodes,
        node,
        per_peer,
        divisor,
        dtype,
        bounded,
        debug,
    ).launch(
        grid=[per_peer, 1, 1],
        block=[THREADS, 1, 1],
        smem=0,
        stream=stream,
        min_blocks_per_mp=BLOCKS_PER_SM,
    )


@cache
def net_kernel(
    nodes: int,
    node: int,
    per_peer: int,
    divisor: int,
    dtype: torch.dtype,
    bounded: bool,
    debug: bool,
    device: int,
) -> Callable[..., None]:
    """
    Level 2 of the reduce-scatter, between the nodes of a rail. CTA k sends
    slice k of each partial to its node with one RDMA write with immediate on
    queue pair k, waits for the receive completions of the peers, adds the
    partials in node order and writes the outputs.
    """
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch,
            (
                *(i64,) * 6,
                i32,
                *(i64,) * 3,
                i32,
                i64,
                i64,
                i32,
                i64,
                nodes,
                node,
                per_peer,
                divisor,
                CUTE_DTYPES[dtype],
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, SKIP, 0, 0, *_sync.NO_DELAY, raw_stream()),
        )
