from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass
import cutlass.cute as cute
from cutlass import dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm


if TYPE_CHECKING:
    from .types import Scalar


@cute.jit
def storage_cast(value: Scalar, dtype: cutlass.Constexpr) -> Scalar:
    if cutlass.const_expr(
        dtype in (cutlass.Float16, cutlass.BFloat16)
        and value.__class__.width >= 32
        and value.__class__ is not cutlass.Float32
    ):
        value = round_float32(
            value, round_to_odd=cutlass.const_expr(value.__class__ is cutlass.Float64)
        )
    return dtype(value)


@dsl_user_op
def round_float32(
    x: Scalar,
    *,
    round_to_odd: bool = False,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Float32:
    """Round to FP32, optionally using the native FP64 odd bridge for narrowing."""
    if round_to_odd and type(x) is cutlass.Float64:
        value = x.ir_value(loc=loc, ip=ip)
        asm = """{
            .reg .f64 back;
            .reg .pred inexact, ordered;
            .reg .b32 bits, sticky;
            cvt.rz.f32.f64 $0, $1;
            cvt.f64.f32 back, $0;
            setp.ne.f64 inexact, back, $1;
            setp.eq.f64 ordered, $1, $1;
            and.pred inexact, inexact, ordered;
            selp.u32 sticky, 1, 0, inexact;
            mov.b32 bits, $0;
            or.b32 bits, bits, sticky;
            mov.b32 $0, bits;
        }"""
        constraints = "=f,d"
    else:
        value = cutlass.Float32(x).ir_value(loc=loc, ip=ip)
        asm, constraints = "", "=f,0"
    return cutlass.Float32(
        llvm.inline_asm(
            ir.F32Type.get(),
            [value],
            asm,
            constraints,
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hypot(
    x: Scalar,
    y: Scalar,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Scalar:
    r"""Compute CUDA hypot in the operands' FP32 or FP64 type."""
    dtype = type(x)
    if dtype not in (cutlass.Float32, cutlass.Float64) or type(y) is not dtype:
        raise TypeError("hypot requires matching Float32 or Float64 operands")
    symbol = "__nv_hypotf" if dtype is cutlass.Float32 else "__nv_hypot"
    scope = ir.InsertionPoint.current.block.owner
    while scope.operation.name not in ("gpu.module", "builtin.module"):
        scope = scope.parent
    if symbol not in ir.SymbolTable(scope):
        value_type = str(x.ir_value().type)
        signature = ir.Type.parse(
            f"!llvm.func<{value_type} ({value_type}, {value_type})>"
        )
        with ir.InsertionPoint(scope.regions[0].blocks[0]):
            llvm.LLVMFuncOp(symbol, ir.TypeAttr.get(signature))
    value = llvm.call(
        x.ir_value().type,
        [x.ir_value(), y.ir_value()],
        [],
        [],
        callee=symbol,
        loc=loc,
        ip=ip,
    )
    return dtype(value)
