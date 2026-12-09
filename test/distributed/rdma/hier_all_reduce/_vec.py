from __future__ import annotations

import enum
from typing import Any

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver
from cutlass import Int64

import torch

from ._ptx import GMEM


VEC_BYTES: int = 16
UNROLL: int = 4
CUTE_DTYPES: dict[torch.dtype, type[cutlass.Numeric]] = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
}
NVLS_PTX: dict[type[cutlass.Numeric], str] = {
    cutlass.BFloat16: ".acc::f32.v4.bf16x2",
    cutlass.Float16: ".acc::f32.v4.f16x2",
    cutlass.Float32: ".v4.f32",
}


class ReduceOp(enum.IntEnum):
    SUM = 0
    AVG = 1


@cute.jit
def vec_tensor(
    base: Int64, index: Any, dtype: cutlass.Constexpr, vec: cutlass.Constexpr[int]
) -> cute.Tensor:
    nbytes = vec * dtype.width // 8
    ptr = cute.make_ptr(dtype, base + Int64(index) * nbytes, GMEM, assumed_align=nbytes)
    return cute.make_tensor(ptr, cute.make_layout(vec))


@cute.jit
def reduce_vectors(tensors: list[cute.Tensor]) -> cute.TensorSSA:
    acc = tensors[0].load().to(cutlass.Float32)
    for t in tensors[1:]:
        acc = acc + t.load().to(cutlass.Float32)
    return acc


@cute.jit
def finish(
    acc: cute.TensorSSA, dtype: cutlass.Constexpr, divisor: cutlass.Constexpr[int]
) -> cute.TensorSSA:
    if cutlass.const_expr(divisor > 1):
        acc = acc / cutlass.Float32(divisor)
    return acc.to(dtype)


def compile_stream() -> cuda_driver.CUstream:
    return cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)


def raw_stream() -> int:
    return torch.cuda.current_stream().cuda_stream
