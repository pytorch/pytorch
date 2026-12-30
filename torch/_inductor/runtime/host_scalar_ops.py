"""IEEE-754 fp64 scalar math helpers for wrapper-hoisted 0-D CPU expressions.

Normal finite inputs run through Python's `math` C bindings (~0.05 us, zero
tensor allocation). Domain, overflow, and zero-division errors fall back to
PyTorch on 0-D float64 tensors so sign bits, infinities, and NaNs match ATen.
"""

from __future__ import annotations

import ctypes
import math
from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from collections.abc import Callable


def _unary_fp64(
    math_fn: Callable[[float], float],
    torch_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Callable[[float], float]:
    def fn(x: float) -> float:
        try:
            return math_fn(x)
        except (ValueError, OverflowError, ZeroDivisionError):
            return torch_fn(torch.tensor(x, dtype=torch.float64)).item()

    return fn


def _binary_fp64(
    math_fn: Callable[[float, float], float],
    torch_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Callable[[float, float], float]:
    def fn(a: float, b: float) -> float:
        try:
            return math_fn(a, b)
        except (ValueError, OverflowError, ZeroDivisionError):
            return torch_fn(
                torch.tensor(a, dtype=torch.float64),
                torch.tensor(b, dtype=torch.float64),
            ).item()

    return fn


def _fmod_remainder(a: float, b: float) -> float:
    r = math.fmod(a, b)
    return r + b if r != 0.0 and (r < 0.0) != (b < 0.0) else r


host_pow = _binary_fp64(math.pow, torch.pow)
host_div = _binary_fp64(lambda a, b: a / b, torch.div)
host_atan2 = _binary_fp64(math.atan2, torch.atan2)
host_hypot = _binary_fp64(math.hypot, torch.hypot)
host_fmod = _binary_fp64(math.fmod, torch.fmod)
host_remainder = _binary_fp64(_fmod_remainder, torch.remainder)

host_sqrt = _unary_fp64(math.sqrt, torch.sqrt)
host_exp = _unary_fp64(math.exp, torch.exp)
host_exp2 = _unary_fp64(math.exp2, torch.exp2)
host_expm1 = _unary_fp64(math.expm1, torch.expm1)
host_log = _unary_fp64(math.log, torch.log)
host_log2 = _unary_fp64(math.log2, torch.log2)
host_log10 = _unary_fp64(math.log10, torch.log10)
host_log1p = _unary_fp64(math.log1p, torch.log1p)
host_sin = _unary_fp64(math.sin, torch.sin)
host_cos = _unary_fp64(math.cos, torch.cos)
host_tan = _unary_fp64(math.tan, torch.tan)
host_asin = _unary_fp64(math.asin, torch.asin)
host_acos = _unary_fp64(math.acos, torch.acos)
host_atan = _unary_fp64(math.atan, torch.atan)
host_sinh = _unary_fp64(math.sinh, torch.sinh)
host_cosh = _unary_fp64(math.cosh, torch.cosh)
host_tanh = _unary_fp64(math.tanh, torch.tanh)
host_asinh = _unary_fp64(math.asinh, torch.asinh)
host_acosh = _unary_fp64(math.acosh, torch.acosh)
host_atanh = _unary_fp64(math.atanh, torch.atanh)
host_erf = _unary_fp64(math.erf, torch.erf)
host_erfc = _unary_fp64(math.erfc, torch.erfc)


def host_reciprocal(x: float) -> float:
    return host_div(1.0, x)


def host_rsqrt(x: float) -> float:
    return host_div(1.0, host_sqrt(x))


def host_sigmoid(x: float) -> float:
    return host_div(1.0, 1.0 + host_exp(-x))


def host_ldexp(a: float, b: int | float) -> float:
    try:
        return math.ldexp(a, int(b))
    except (ValueError, OverflowError):
        return torch.ldexp(
            torch.tensor(a, dtype=torch.float64),
            torch.tensor(b, dtype=torch.int64),
        ).item()


def host_floor(x: float) -> float:
    if not math.isfinite(x):
        return x
    return math.copysign(float(math.floor(x)), x)


def host_ceil(x: float) -> float:
    if not math.isfinite(x):
        return x
    return math.copysign(float(math.ceil(x)), x)


def host_trunc(x: float) -> float:
    if not math.isfinite(x):
        return x
    return math.copysign(float(math.trunc(x)), x)


def host_round(x: float) -> float:
    if not math.isfinite(x):
        return x
    return math.copysign(float(round(x)), x)


def host_maximum(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return max(a, b)


def host_minimum(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return min(a, b)


def host_isinf(x: float) -> bool:
    return math.isinf(x)


def host_isnan(x: float) -> bool:
    return math.isnan(x)


def host_cast_fp32(x: float) -> float:
    return ctypes.c_float(x).value


def host_cast_int(x: float | int | bool, dtype: torch.dtype) -> int:
    if isinstance(x, (bool, int)):
        if dtype == torch.int32:
            return ctypes.c_int32(int(x)).value
        return ctypes.c_int64(int(x)).value
    if math.isfinite(x):
        val = int(x)
        if dtype == torch.int64 and -(1 << 63) <= val < (1 << 63):
            return val
        if dtype == torch.int32 and -(1 << 31) <= val < (1 << 31):
            return val
    return int(torch.tensor(x, dtype=torch.float64).to(dtype).item())
