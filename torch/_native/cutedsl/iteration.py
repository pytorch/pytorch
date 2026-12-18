from collections.abc import Sequence
from typing import Any

import cutlass
import cutlass.cute as cute

import torch

from .config import ITERATION_DIMS


def iteration_view(
    tensor: torch.Tensor, shape: Sequence[int], strides: Sequence[int], dimensions: int
) -> torch.Tensor:
    """Pad a TI operand's fastest-dimension-first geometry for a kernel descriptor."""
    padding = dimensions - len(shape)
    if padding < 0:
        raise ValueError(f"iterator has {len(shape)} dimensions, limit is {dimensions}")
    return tensor.as_strided(
        tuple(shape) + (1,) * padding, tuple(strides) + (0,) * padding
    )


@cute.jit
def iteration_offsets(
    operands: Any,
    divisors: Any,
    rank: cutlass.Int32,
    index: cutlass.Int32,
    offsets: list[cutlass.Int32],
    axis: cutlass.Constexpr = 0,
) -> list[cutlass.Int32]:
    # Native TI chunks bound element offsets to signed 32 bits.
    if axis < rank:
        coord = index
        if cutlass.const_expr(axis + 1 < ITERATION_DIMS):
            if axis + 1 < rank:
                index, coord = divmod(index, divisors[axis])
        for k in cutlass.range_constexpr(len(operands)):
            if cutlass.const_expr(isinstance(operands[k], cute.Tensor)):
                offsets[k] += coord * cutlass.Int32(operands[k].stride[axis])
        if cutlass.const_expr(axis + 1 < ITERATION_DIMS):
            offsets = iteration_offsets(
                operands, divisors, rank, index, offsets, axis + 1
            )
    return offsets
