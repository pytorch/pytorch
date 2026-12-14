from typing import Any

import cutlass
import cutlass.cute as cute


ITERATION_DIMS = 32


@cute.jit
def iteration_offsets(
    operands: Any,
    divisors: Any,
    rank: cutlass.Int32,
    index: cutlass.Int32,
    offsets: list[cutlass.Int32],
    axis: cutlass.Constexpr = 0,
) -> list[cutlass.Int32]:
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
