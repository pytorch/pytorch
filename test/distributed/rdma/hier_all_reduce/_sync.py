from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from . import _status as S
from ._ptx import GMEM, load_i64


MAX_BLOCKS: int = 128
PHASES: int = 3
COPIED: int = 0
REDUCED: int = 1
GATHER: int = 2
NO_DELAY: tuple[int, int] = (-1, 0)


def pad_bytes(local_size: int) -> int:
    return 4 * PHASES * MAX_BLOCKS * local_size


@cute.jit
def _flag(
    pads: Int64,
    owner: Any,
    phase: cutlass.Constexpr[int],
    src: Any,
    local_size: cutlass.Constexpr[int],
) -> Int64:
    bidx, _, _ = cute.arch.block_idx()
    index = (Int64(phase * MAX_BLOCKS) + Int64(bidx)) * Int64(local_size) + Int64(src)
    return load_i64(pads, owner) + Int64(4) * index


@cute.jit
def _notify(
    pads: Int64,
    peer: Any,
    phase: cutlass.Constexpr[int],
    src: Any,
    local_size: cutlass.Constexpr[int],
) -> None:
    addr = _flag(pads, peer, phase, src, local_size)
    cute.arch.fence_acq_rel_sys()
    cute.arch.red(
        cute.make_ptr(Int32, addr, GMEM).llvm_ptr,
        Int32(1),
        op="add",
        dtype="s32",
        sem="relaxed",
        scope="sys",
    )


@cute.jit
def _wait(
    pads: Int64,
    rank: Any,
    phase: cutlass.Constexpr[int],
    src: Any,
    control: Int64,
    deadline: Int64,
    local_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> Int32:
    addr = _flag(pads, rank, phase, src, local_size)
    flag = cute.make_ptr(Int32, addr, GMEM)
    seen = Int32(0)
    spins = Int32(0)
    while seen == Int32(0):
        seen = cute.arch.load(flag.llvm_ptr, Int32, sem="acquire", scope="sys")
        if seen == Int32(0):
            spins = spins + Int32(1)
            if S.check(
                control,
                spins,
                deadline,
                S.FLAG_TIMEOUT,
                addr,
                Int64(src),
                Int64(phase),
                bounded,
            ) != Int64(0):
                seen = Int32(-1)
    stop = Int32(1)
    if seen > Int32(0):
        stop = Int32(0)
        cute.arch.red(
            flag.llvm_ptr, Int32(-1), op="add", dtype="s32", sem="relaxed", scope="sys"
        )
    return stop


@cute.jit
def barrier(
    pads: Int64,
    rank: Int32,
    phase: cutlass.Constexpr[int],
    control: Int64,
    deadline: Int64,
    local_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    cute.arch.sync_threads()
    stop = Int32(0)
    if tidx < local_size and tidx != rank:
        _notify(pads, tidx, phase, rank, local_size)
        stop = _wait(pads, rank, phase, tidx, control, deadline, local_size, bounded)
    S.leave_if(stop)


@cute.jit
def debug_delay(
    phase: cutlass.Constexpr[int],
    delay_phase: Int32,
    delay_ns: Int64,
    debug: cutlass.Constexpr[bool],
) -> None:
    if cutlass.const_expr(debug):
        if delay_phase == Int32(phase):
            start = cute.arch.globaltimer()
            while cute.arch.globaltimer() - start < delay_ns:
                pass
