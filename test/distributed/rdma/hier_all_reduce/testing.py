from __future__ import annotations

import hashlib

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

import torch

from . import _status as S, _sync
from ._jit import compile_and_load
from ._ptx import GMEM, ld_relaxed_sys_u64, load_i64, st_u64
from ._vec import compile_stream, raw_stream, ReduceOp


BITS: dict[torch.dtype, torch.dtype] = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
}


def _fold(inputs: list[torch.Tensor]) -> torch.Tensor:
    acc = inputs[0].to(torch.float32)
    for x in inputs[1:]:
        acc = acc + x.to(torch.float32)
    return acc


def _finish(
    acc: torch.Tensor, op: ReduceOp, n: int, dtype: torch.dtype
) -> torch.Tensor:
    if op is ReduceOp.AVG:
        # A CPU scalar divisor makes CUDA multiply by its reciprocal
        # (BinaryDivTrueKernel.cu), which is not the IEEE quotient.
        acc = acc / torch.tensor(n, dtype=torch.float32, device=acc.device)
    return acc.to(dtype)


def contract(inputs: list[torch.Tensor], op: ReduceOp) -> torch.Tensor:
    return _finish(_fold(inputs), op, len(inputs), inputs[0].dtype)


def contract_levels(groups: list[list[torch.Tensor]], op: ReduceOp) -> torch.Tensor:
    if len(groups) == 1:
        return contract(groups[0], op)
    dtype = groups[0][0].dtype
    partials = [_fold(g).to(dtype) for g in groups]
    return _finish(_fold(partials), op, sum(len(g) for g in groups), dtype)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().view(BITS[t.dtype])


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(bits(t).numpy().tobytes()).hexdigest()


def first_mismatch(
    out: torch.Tensor, expect: torch.Tensor
) -> tuple[int, float, float] | None:
    out, expect = out.detach().cpu().flatten(), expect.detach().cpu().flatten()
    nan = torch.isnan(out) & torch.isnan(expect)
    bad = torch.nonzero((bits(out) != bits(expect)) & ~nan)
    if not len(bad):
        return None
    i = int(bad[0])
    return i, float(out[i]), float(expect[i])


PUSH_BLOCKS: int = 64
PUSH_THREADS: int = 512


@cute.kernel
def _push_kernel(
    bufs: Int64,
    pads: Int64,
    control: Int64,
    rank: Int32,
    rounds: Int32,
    errors: Int64,
    timeout_ns: Int64,
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    gdim, _, _ = cute.arch.grid_dim()
    deadline = cute.arch.globaltimer() + timeout_ns
    n = Int64(gdim * bdim)
    at = Int64(bidx * bdim + tidx) * Int64(8)
    mine = load_i64(bufs, rank)
    theirs = load_i64(bufs, Int32(1) - rank)
    for r in cutlass.range(rounds):
        half = Int64(r % Int32(2)) * n * Int64(8)
        st_u64(theirs + half + at, Int64(r + Int32(1)))
        _sync.barrier(pads, rank, _sync.COPIED, control, deadline, 2, True)
        if ld_relaxed_sys_u64(mine + half + at) != Int64(r + Int32(1)):
            cute.arch.atomic_add(
                ptr=cute.make_ptr(Int32, errors, GMEM).llvm_ptr,
                val=Int32(1),
                sem="relaxed",
                scope="gpu",
            )
        _sync.barrier(pads, rank, _sync.REDUCED, control, deadline, 2, True)


@cute.jit
def _push_launch(
    bufs: Int64,
    pads: Int64,
    control: Int64,
    rank: Int32,
    rounds: Int32,
    errors: Int64,
    timeout_ns: Int64,
    stream: cuda_driver.CUstream,
) -> None:
    _push_kernel(bufs, pads, control, rank, rounds, errors, timeout_ns).launch(
        grid=[PUSH_BLOCKS, 1, 1], block=[PUSH_THREADS, 1, 1], smem=0, stream=stream
    )


def push_through_barrier(
    handle: object, rank: int, rounds: int, timeout_ns: int
) -> tuple[int, bool]:
    """
    Each thread of 2 ranks stores to the peer buffer over NVLink, then passes
    the COPIED barrier, and reads the store of the peer. Returns the number of
    stale reads and whether a kernel stopped. The buffer of ``handle`` must hold
    2 * PUSH_BLOCKS * PUSH_THREADS * 8 zero bytes.
    """
    status = S.Status(torch.device("cuda", torch.cuda.current_device()))
    errors = torch.zeros(1, dtype=torch.int32, device=status.control.device)
    i64, i32 = Int64(0), Int32(0)
    kernel = compile_and_load(
        _push_launch,
        (i64, i64, i64, i32, i32, i64, i64, compile_stream()),
        (0, 0, status.ptr, 0, 0, errors.data_ptr(), 0, raw_stream()),
    )
    bufs = int(handle.buffer_ptrs_dev)  # type: ignore[attr-defined]
    pads = int(handle.signal_pad_ptrs_dev)  # type: ignore[attr-defined]
    kernel(
        bufs,
        pads,
        status.ptr,
        rank,
        rounds,
        errors.data_ptr(),
        timeout_ns,
        raw_stream(),
    )
    torch.cuda.synchronize()
    return int(errors.item()), status.stopped
