from __future__ import annotations

from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

import cutlass.cute as cute
from cutlass import Int32, Int64

import torch

from ._ptx import load_i64
from ._vec import VEC_BYTES


# The virtual pack of a reduce-scatter of N tensors: block b of the pack is
# block b of each tensor, one after the other. Position p of a block is in
# tensor i when PREFIX_i <= p < PREFIX_i + COUNT_i. Positions, PREFIX and COUNT
# are in 16-byte vectors. The kernels read the N inputs and write the N outputs
# through a table with one row for each tensor and an end row.
IN, OUT, PREFIX, COUNT = range(4)
ROW: int = 4
END: int = 1 << 62


def table(
    outputs: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]
) -> tuple[list[int], int]:
    rows: list[int] = []
    prefix = 0
    for out, x in zip(outputs, inputs):
        count = out.numel() * out.element_size() // VEC_BYTES
        rows += [x.data_ptr(), out.data_ptr(), prefix, count]
        prefix += count
    rows += [0, 0, END, 0]
    return rows, prefix


def upload(rows: list[int], device: torch.device) -> torch.Tensor:
    # Pinned memory and a copy on the stream, so that a CUDA graph capture
    # records the copy. The host allocator keeps a block that a capture used.
    host = torch.tensor(rows, dtype=torch.int64).pin_memory()
    return torch.empty_like(host, device=device).copy_(host, non_blocking=True)


@cute.jit
def _prefix(tensors: Int64, i: Int32) -> Int64:
    return load_i64(tensors, Int64(i) * Int64(ROW) + Int64(PREFIX))


@cute.jit
def locate(tensors: Int64, n: Int32, i: Int32, p: Int64) -> Int32:
    """
    Gives the tensor of position ``p`` of the ``n`` tensors. ``i`` is a tensor
    with ``PREFIX_i <= p``. One load if ``p`` is still in tensor ``i``, else a
    binary search of the tensors after ``i``.
    """
    if _prefix(tensors, i + Int32(1)) <= p:
        lo = i + Int32(1)
        hi = n
        while hi - lo > Int32(1):
            mid = (lo + hi) // Int32(2)
            if _prefix(tensors, mid) <= p:
                lo = mid
            else:
                hi = mid
        i = lo
    return i


@cute.jit
def source(tensors: Int64, i: Int32, block: Any, p: Int64) -> Int64:
    row = Int64(i) * Int64(ROW)
    count = load_i64(tensors, row + Int64(COUNT))
    at = Int64(block) * count + p - load_i64(tensors, row + Int64(PREFIX))
    return load_i64(tensors, row + Int64(IN)) + at * Int64(VEC_BYTES)


@cute.jit
def target(tensors: Int64, i: Int32, p: Int64) -> Int64:
    row = Int64(i) * Int64(ROW)
    at = p - load_i64(tensors, row + Int64(PREFIX))
    return load_i64(tensors, row + Int64(OUT)) + at * Int64(VEC_BYTES)
