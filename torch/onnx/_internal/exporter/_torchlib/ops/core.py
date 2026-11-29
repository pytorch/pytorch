"""torch.ops.aten operators under the `core` module."""
# mypy: disable-error-code="misc,arg-type,type-arg,valid-type,assignment,return-value,type-var,operator,no-untyped-def,index"
# pyrefly: ignore-errors
# ruff: noqa: TCH001

from __future__ import annotations

import math
import operator

from onnxscript.onnx_opset import opset18 as op

import torch
from torch.onnx._internal._lazy_import import onnx_ir as ir
from torch.onnx._internal.exporter._torchlib._tensor_typing import (
    TensorType,
    TRealOrUInt8,
)
from torch.onnx._internal.exporter._torchlib._torchlib_registry import onnx_impl


aten = torch.ops.aten


@onnx_impl((aten.abs.default, operator.abs), trace_only=True)
def aten_abs(self: TRealOrUInt8) -> TRealOrUInt8:
    """abs(Tensor self) -> Tensor"""

    return op.Abs(self)


@onnx_impl(aten.abs.default, complex=True, trace_only=True)
def aten_abs_complex(self: TRealOrUInt8) -> TRealOrUInt8:
    """abs(Tensor self) -> Tensor"""

    return op.ReduceL2(self, [-1], keepdims=False)


def _const(value: float, dtype: ir.DataType):
    return op.Constant(value=ir.tensor(value, dtype=dtype))


def _scalar_as(value: float | TensorType, dtype: ir.DataType):
    if isinstance(value, (int, float)):
        return _const(float(value), dtype)
    return op.Cast(value, to=dtype)


def _window_setup(window_length: int, periodic: bool, dtype: int | None):
    output_dtype = ir.DataType.FLOAT if dtype is None or dtype == -1 else dtype
    # Compute low-precision dtypes (float16/bfloat16) in float32 then cast once,
    # matching torch._decomp.decompositions.hann_window_periodic and avoiding fp16
    # overflow in kaiser_window.
    compute_dtype = (
        ir.DataType.DOUBLE if output_dtype == ir.DataType.DOUBLE else ir.DataType.FLOAT
    )
    length = op.Cast(window_length, to=ir.DataType.INT64)
    indices = op.Cast(op.Range(0, length, 1), to=compute_dtype)
    denom_int = length if periodic else op.Sub(length, 1)
    safe_denom = op.Cast(
        op.Where(op.LessOrEqual(denom_int, 0), 1, denom_int), to=compute_dtype
    )
    is_len_one = op.Equal(length, 1)
    return indices, safe_denom, is_len_one, compute_dtype, output_dtype


def _window_finalize(values, is_len_one, compute_dtype: ir.DataType, output_dtype: int):
    result = op.Where(is_len_one, _const(1.0, compute_dtype), values)
    if output_dtype != compute_dtype:
        return op.Cast(result, to=output_dtype)
    return result


def _make_i0e_large_coeffs() -> tuple[float, ...]:
    coeffs = [1.0]
    for k in range(1, 16):
        coeffs.append(coeffs[-1] * ((2 * k - 1) ** 2) / (8.0 * k))
    return tuple(reversed(coeffs))


# Precomputed closed-form series coefficients for exponentially scaled Bessel I_0e(x):
# small |x| <= 16: I_0e(x) = exp(-|x|) * sum_{k=0}^{34} (x^2 / 4)^k / (k!)^2
# large |x| > 16:  I_0e(x) ~ (2*pi*|x|)^(-1/2) * sum_{k=0}^{15} ((2k-1)!!)^2 / (k! * 8^k * |x|^k)
_I0E_SMALL_COEFFS = tuple(1.0 / (math.factorial(k) ** 2) for k in range(34, -1, -1))
_I0E_LARGE_COEFFS = _make_i0e_large_coeffs()


def _bessel_i0e(x, compute_dtype: ir.DataType):
    ax = op.Abs(x)
    cut = _const(16.0, compute_dtype)
    zero = _const(0.0, compute_dtype)
    in_small = op.LessOrEqual(ax, cut)

    ax_small = op.Where(in_small, ax, zero)
    z = op.Mul(op.Mul(ax_small, ax_small), _const(0.25, compute_dtype))
    acc_small = _const(_I0E_SMALL_COEFFS[0], compute_dtype)
    for coeff in _I0E_SMALL_COEFFS[1:]:
        acc_small = op.Add(op.Mul(acc_small, z), _const(coeff, compute_dtype))
    res_small = op.Mul(acc_small, op.Exp(op.Neg(ax_small)))

    ax_large = op.Where(in_small, cut, ax)
    inv_x = op.Reciprocal(ax_large)
    acc_large = _const(_I0E_LARGE_COEFFS[0], compute_dtype)
    for coeff in _I0E_LARGE_COEFFS[1:]:
        acc_large = op.Add(op.Mul(acc_large, inv_x), _const(coeff, compute_dtype))
    res_large = op.Div(
        acc_large, op.Sqrt(op.Mul(_const(2.0 * math.pi, compute_dtype), ax_large))
    )
    return op.Where(in_small, res_small, res_large)


@onnx_impl(
    (
        aten.hamming_window.default,
        aten.hamming_window.periodic,
        aten.hamming_window.periodic_alpha,
        aten.hamming_window.periodic_alpha_beta,
    ),
    trace_only=True,
)
def aten_hamming_window(
    window_length: int,
    periodic: bool = True,
    alpha: float = 0.54,
    beta: float = 0.46,
    dtype: int | None = None,
    layout: str | None = None,
    device: str | None = None,
    pin_memory: bool | None = None,
) -> TensorType:
    """hamming_window(int window_length, bool periodic=True, float alpha=0.54, float beta=0.46, ...) -> Tensor"""

    indices, safe_denom, is_len_one, compute_dtype, output_dtype = _window_setup(
        window_length, periodic, dtype
    )
    phase = op.Div(op.Mul(indices, _const(2.0 * math.pi, compute_dtype)), safe_denom)
    values = op.Sub(
        _scalar_as(alpha, compute_dtype),
        op.Mul(_scalar_as(beta, compute_dtype), op.Cos(phase)),
    )
    return _window_finalize(values, is_len_one, compute_dtype, output_dtype)


@onnx_impl(
    (aten.blackman_window.default, aten.blackman_window.periodic),
    trace_only=True,
)
def aten_blackman_window(
    window_length: int,
    periodic: bool = True,
    dtype: int | None = None,
    layout: str | None = None,
    device: str | None = None,
    pin_memory: bool | None = None,
) -> TensorType:
    """blackman_window(int window_length, bool periodic=True, ...) -> Tensor"""

    indices, safe_denom, is_len_one, compute_dtype, output_dtype = _window_setup(
        window_length, periodic, dtype
    )
    phase = op.Div(op.Mul(indices, _const(2.0 * math.pi, compute_dtype)), safe_denom)
    values = op.Add(
        op.Sub(
            _const(0.42, compute_dtype),
            op.Mul(_const(0.5, compute_dtype), op.Cos(phase)),
        ),
        op.Mul(
            _const(0.08, compute_dtype),
            op.Cos(op.Mul(_const(2.0, compute_dtype), phase)),
        ),
    )
    return _window_finalize(values, is_len_one, compute_dtype, output_dtype)


@onnx_impl(
    (aten.bartlett_window.default, aten.bartlett_window.periodic),
    trace_only=True,
)
def aten_bartlett_window(
    window_length: int,
    periodic: bool = True,
    dtype: int | None = None,
    layout: str | None = None,
    device: str | None = None,
    pin_memory: bool | None = None,
) -> TensorType:
    """bartlett_window(int window_length, bool periodic=True, ...) -> Tensor"""

    indices, safe_denom, is_len_one, compute_dtype, output_dtype = _window_setup(
        window_length, periodic, dtype
    )
    one = _const(1.0, compute_dtype)
    two = _const(2.0, compute_dtype)
    values = op.Sub(one, op.Abs(op.Sub(op.Div(op.Mul(two, indices), safe_denom), one)))
    return _window_finalize(values, is_len_one, compute_dtype, output_dtype)


@onnx_impl(
    (
        aten.kaiser_window.default,
        aten.kaiser_window.periodic,
        aten.kaiser_window.beta,
    ),
    trace_only=True,
)
def aten_kaiser_window(
    window_length: int,
    periodic: bool = True,
    beta: float = 12.0,
    dtype: int | None = None,
    layout: str | None = None,
    device: str | None = None,
    pin_memory: bool | None = None,
) -> TensorType:
    """kaiser_window(int window_length, bool periodic=True, float beta=12.0, ...) -> Tensor"""

    indices, safe_denom, is_len_one, compute_dtype, output_dtype = _window_setup(
        window_length, periodic, dtype
    )
    beta_abs = op.Abs(_scalar_as(beta, compute_dtype))
    half_denom = op.Mul(_const(0.5, compute_dtype), safe_denom)
    ratio = op.Div(op.Sub(indices, half_denom), half_denom)
    radicand = op.Max(
        _const(0.0, compute_dtype),
        op.Sub(_const(1.0, compute_dtype), op.Mul(ratio, ratio)),
    )
    arg = op.Mul(beta_abs, op.Sqrt(radicand))
    # Compute unscaled I_0(x) = exp(x) * I_0e(x) so overflow/NaN behavior at
    # large finite beta (e.g. beta=100 in float32, beta=1000 in float64) matches eager.
    i0_arg = op.Mul(op.Exp(arg), _bessel_i0e(arg, compute_dtype))
    i0_beta = op.Mul(op.Exp(beta_abs), _bessel_i0e(beta_abs, compute_dtype))
    values = op.Div(i0_arg, i0_beta)
    return _window_finalize(values, is_len_one, compute_dtype, output_dtype)
