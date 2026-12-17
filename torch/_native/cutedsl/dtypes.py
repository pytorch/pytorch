# Import dtype mappings lazily: this module imports cutlass.

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Float64, Int32, Int64
from cutlass._mlir.dialects import arith
from cutlass._mlir.extras import types as T

import torch

from ..utils.scalar import f32, round_float
from .math import storage_cast
from .types import NumericType, Scalar


# torch dtype -> cute numeric type. Extend as new dtypes are supported.
torch2cute: dict[torch.dtype, NumericType] = {
    torch.float32: Float32,
    torch.float64: Float64,
    torch.float16: cutlass.Float16,
    torch.bfloat16: cutlass.BFloat16,
    torch.int32: Int32,
    torch.int64: Int64,
    torch.int8: cutlass.Int8,
    torch.int16: cutlass.Int16,
    torch.uint8: cutlass.Uint8,
    torch.uint16: cutlass.Uint16,
    torch.uint32: cutlass.Uint32,
    torch.uint64: cutlass.Uint64,
    torch.bool: cutlass.Boolean,
}

# Inverse mapping for allocating torch scratch from a trait's cute accumulator dtype.
cute2torch: dict[NumericType, torch.dtype] = {v: k for k, v in torch2cute.items()}


def scalar_arg(value: bool | int | float | complex, dtype: torch.dtype) -> Scalar:
    r"""Box scalars with native rounding before narrow floating conversions."""
    if (isinstance(value, float) and dtype is torch.float32) or (
        isinstance(value, int)
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        value = f32(value)
    if isinstance(value, (int, float)) and dtype in (torch.float16, torch.bfloat16):
        value = round_float(value, dtype)
    return torch2cute[dtype](value)


def cpu_scalar_arg(tensor: torch.Tensor, dtype: torch.dtype) -> Scalar:
    """Use native tensor casts before boxing CPU scalar operands."""
    return scalar_arg(tensor.to(dtype).item(), dtype)


@cute.jit
def cpu_scalar_value(bits: Int64, kind: Int32, dtype: cutlass.Constexpr) -> Scalar:
    """Convert an FP64, Int64 or UInt64 CPU scalar payload using its functor type."""
    value = dtype(0)
    if kind == 0:
        value = storage_cast(Float64(arith.bitcast(T.f64(), bits.ir_value())), dtype)
    elif kind == 2:
        value = storage_cast(cutlass.Uint64(bits), dtype)
    else:
        value = storage_cast(bits, dtype)
    return value
