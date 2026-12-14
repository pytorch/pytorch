from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass
import cutlass.cute as cute
from cutlass import dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm

from . import fpbits


if TYPE_CHECKING:
    from .types import ComputeScalar, Scalar, StorageScalar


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
    return _binary_libdevice(x, y, ("__nv_hypotf", "__nv_hypot"), loc, ip)


def _binary_libdevice(
    x: Scalar,
    y: Scalar,
    symbols: tuple[str, str],
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Scalar:
    dtype = type(x)
    if dtype not in (cutlass.Float32, cutlass.Float64) or type(y) is not dtype:
        raise TypeError("libdevice requires matching Float32 or Float64 operands")
    symbol = symbols[0] if dtype is cutlass.Float32 else symbols[1]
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


@dsl_user_op
def fmod(
    x: Scalar,
    y: Scalar,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Scalar:
    return _binary_libdevice(x, y, ("__nv_fmodf", "__nv_fmod"), loc, ip)


@dsl_user_op
def divide_rn(
    x: Scalar,
    y: Scalar,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Scalar:
    dtype = type(x)
    bits = 32 if dtype is cutlass.Float32 else 64
    register = "f" if bits == 32 else "d"
    return dtype(
        llvm.inline_asm(
            x.ir_value().type,
            [x.ir_value(), y.ir_value()],
            f"div.rn.f{bits} $0, $1, $2;",
            f"={register},{register},{register}",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def pow_bfloat16(x: StorageScalar, y: StorageScalar) -> ComputeScalar:
    """Compute BF16 powers with FP32 intermediates."""
    x, y = cutlass.Float32(x), cutlass.Float32(y)
    a = cute.abs(x)
    result = cute.math.exp2(cute.math.log2(a) * y)
    inf = x.__class__(float("inf"))
    if (x == 1) or (y == 0) or ((a == 1) and (cute.abs(y) == inf)):
        result = x.__class__(1)
    elif (x != x) or (y != y):
        result = x + y
    elif fpbits.signbit(x):
        if (
            (a != 0)
            and (a < inf)
            and (y != cute.math.floor(y))
            and (cute.abs(y) != inf)
        ):
            result = x.__class__(float("nan"))
        elif y - 2 * cute.math.floor(y * 0.5) == 1:
            result = -result
    return result
