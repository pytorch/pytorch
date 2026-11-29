"""torch.ops.aten operators under the `core` module."""
# mypy: disable-error-code="misc,arg-type,type-arg,valid-type,assignment,return-value,type-var,operator,no-untyped-def,index"
# pyrefly: ignore-errors
# ruff: noqa: TCH001

from __future__ import annotations

import operator

from onnxscript.onnx_opset import opset18 as op

import torch
from torch.onnx._internal.exporter._torchlib._tensor_typing import (
    TFloat,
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


@onnx_impl(aten.log1p.default, trace_only=True)
def aten_log1p(self: TFloat) -> TFloat:
    """log1p(Tensor self) -> Tensor"""

    # Compensated Kahan/Higham form avoids catastrophic cancellation in log(1 + x)
    # for small |x|: when |x| < 0.5, d = (1 + x) - 1 is exact by Sterbenz's lemma,
    # so log(1 + x) * (x / d) keeps relative error within a few ULPs (and returns x when d == 0).
    zero = op.CastLike(0.0, self)
    half = op.CastLike(0.5, self)
    one = op.CastLike(1.0, self)
    u = op.Add(one, self)
    d = op.Sub(u, one)
    log_u = op.Log(u)
    is_tiny = op.Equal(d, zero)
    safe_d = op.Where(is_tiny, one, d)
    compensated = op.Where(is_tiny, self, op.Mul(log_u, op.Div(self, safe_d)))
    return op.Where(op.Less(op.Abs(self), half), compensated, log_u)


@onnx_impl((aten.expm1.default, aten.special_expm1.default), trace_only=True)
def aten_expm1(self: TFloat) -> TFloat:
    """expm1(Tensor self) -> Tensor"""

    # Compensated Kahan/Higham form avoids catastrophic cancellation in exp(x) - 1
    # for small |x|: when |x| < 0.5, d = exp(x) - 1 is exact by Sterbenz's lemma,
    # so d * (x / log(exp(x))) keeps relative error within a few ULPs (and returns x when d == 0).
    zero = op.CastLike(0.0, self)
    half = op.CastLike(0.5, self)
    one = op.CastLike(1.0, self)
    u = op.Exp(self)
    d = op.Sub(u, one)
    is_tiny = op.Equal(d, zero)
    log_u = op.Log(u)
    safe_log_u = op.Where(op.Equal(log_u, zero), one, log_u)
    compensated = op.Where(is_tiny, self, op.Mul(d, op.Div(self, safe_log_u)))
    return op.Where(op.Less(op.Abs(self), half), compensated, d)
