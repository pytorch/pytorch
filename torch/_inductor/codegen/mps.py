# This is not a feature-complete compiler backend
# Just an early prototype that shows that one can compile elementwise ops into a Metal shader
from __future__ import annotations

import functools
import itertools
import logging
import math
from pathlib import Path
from typing import Any, TYPE_CHECKING

import sympy
from sympy.printing.precedence import PRECEDENCE

import torch
from torch._utils_internal import get_file_path
from torch.utils._cpp_embed_headers import _embed_headers
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Min
from torch.utils._sympy.printers import CppPrinter, ExprPrinter as ExprPrinter_
from torch.utils._sympy.value_ranges import ValueRanges

from .. import config, ir
from ..codecache import code_hash, get_path
from ..scheduler import WhyNoFuse
from ..utils import (
    ceildiv,
    get_bounds_index_expr,
    get_kernel_metadata,
    Placeholder,
    sympy_subs,
)
from ..virtualized import ops, OpsWrapper, V
from .common import (
    CSEVariable,
    DeferredLine,
    DTYPE_TO_COMPUTATION_DTYPE,
    IndentedBuffer,
    OpOverrides,
    PythonPrinter,
)
from .cpp_wrapper_gpu import cpp_string_literal
from .simd import IterationRangesEntry, SIMDKernel, SIMDScheduling


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..ops_handler import ReductionType, StoreMode
    from ..scheduler import BaseSchedulerNode, Scheduler, SchedulerNode
    from .common import OpVarT

log = logging.getLogger(__name__)

DTYPE_TO_METAL = {
    torch.bool: "bool",
    torch.int8: "char",
    torch.int16: "short",
    torch.int32: "int",
    torch.int64: "long",
    torch.uint8: "uchar",
    torch.uint16: "ushort",
    torch.uint32: "uint",
    torch.uint64: "ulong",
    torch.float: "float",
    torch.half: "half",
    torch.bfloat16: "bfloat",
    torch.float8_e4m3fn: "c10::metal::float8_e4m3fn",
    torch.float8_e8m0fnu: "c10::metal::float8_e8m0fnu",
    # Two packed e2m1 values that kernels only copy or bitcast, as Triton does
    torch.float4_e2m1fn_x2: "uchar",
}
FP8_METAL_NAMES = {
    torch.float8_e4m3fn: "fp8e4m3fn",
    torch.float8_e8m0fnu: "fp8e8m0fnu",
}
# Reduced-precision types that are computed in float32
LOW_PRECISION_TYPES = (torch.float16, torch.bfloat16, *FP8_METAL_NAMES)


def value_to_metal(val: float | int | bool | str | CSEVariable) -> str:
    if isinstance(val, float):
        if val == torch.inf:
            return "HUGE_VALF"
        elif val == -torch.inf:
            return "-HUGE_VALF"
        elif val != val:  # Only float that not equal to self is nan
            return "NAN"
        return str(val)
    elif isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


class MetalExprPrinter(ExprPrinter_):
    """Converts sympy expression to Metal code snippet"""

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:
        x, div = expr.args
        x = self.doprint(x)
        div = self.doprint(div)
        if expr.is_integer:
            return f"c10::metal::floor_divide({x}, {div})"
        return f"metal::floor({x}) / ({div})"

    def _print_PythonMod(self, expr: sympy.Expr) -> str:
        x, div = expr.args
        if x.is_nonnegative and div.is_nonnegative:
            return f"({self.doprint(x)}) % ({self.doprint(div)})"
        return f"c10::metal::remainder({self.doprint(x)}, {self.doprint(div)})"

    def _print_ModularIndexing(self, expr: sympy.Expr) -> str:
        x, div, mod = expr.args
        # Workaround for Metal compiler bug with fused (x / A) % B, see PR 175481
        use_safe_mod = div == 65536 and (mod & (mod - 1)) != 0

        x = self.doprint(x)
        if div != 1:
            div = self.doprint(div)
            if expr.is_integer:
                x = f"({x}) / ({div})"
            else:
                x = f"metal::floor({x}) / ({div})"
        mod = self.doprint(mod)
        if use_safe_mod:
            return f"c10::metal::safe_mod({x}, {mod})"
        return f"({x}) % ({mod})"

    def _print_min_max(self, expr: sympy.Expr, fn: str) -> str:
        # pyrefly: ignore [missing-attribute]
        args = list(map(self._print, expr.args))
        result = args[0]
        for arg in args[1:]:
            result = self._print_binary_min_max(result, arg, fn)
        return result

    @staticmethod
    def _print_binary_min_max(a: str, b: str, fn: str) -> str:
        typecast_a = f"static_cast<decltype({a}+{b})>({a})"
        typecast_b = f"static_cast<decltype({a}+{b})>({b})"
        return f"metal::{fn}({typecast_a}, {typecast_b})"

    def _print_Min(self, expr: sympy.Expr) -> str:
        return self._print_min_max(expr, "min")

    def _print_Max(self, expr: sympy.Expr) -> str:
        return self._print_min_max(expr, "max")

    def _print_Abs(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"metal::abs({self._print(expr.args[0])})"

    def _print_RoundToInt(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        # pyrefly: ignore [missing-attribute]
        return f"static_cast<long>(metal::rint({self._print(expr.args[0])}))"

    def _print_RoundDecimal(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 2:
            raise AssertionError(f"expected 2 args, got {len(expr.args)}")
        number, ndigits = expr.args
        if number.is_integer:
            # ndigits < 0 should have been filtered by the sympy function
            if ndigits >= 0:
                raise AssertionError(f"expected ndigits < 0, got {ndigits}")
            raise ValueError(
                f"For integer inputs, only non-negative ndigits are currently supported, but got {ndigits}."
            )
        number_str = self.parenthesize(number, PRECEDENCE["Mul"])
        return f"static_cast<float>(metal::rint(1e{ndigits} * {number_str}) * 1e{-ndigits})"

    def _print_IntTrueDiv(self, expr: sympy.Expr) -> str:
        lhs, rhs = expr.args
        # TODO: This is only accurate up to 2**23
        # pyrefly: ignore [missing-attribute]
        return f"static_cast<float>({self._print(lhs)}) / static_cast<float>({self._print(rhs)})"

    def _print_PowByNatural(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 2:
            raise AssertionError(f"expected 2 args, got {len(expr.args)}")
        x, y = map(self.doprint, expr.args)
        return f"metal::precise::pow(static_cast<float>({x}), static_cast<float>({y}))"

    _print_FloatPow = _print_PowByNatural

    def _print_ToFloat(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        x = self.doprint(expr.args[0])
        return f"static_cast<float>({x})"

    def _print_Float(self, expr: sympy.Expr) -> str:
        if expr.is_integer:
            # sympy considers 0.0 to be integer, but Metal doesn't.
            # this workaround prints the float as an integer
            # xref: https://github.com/sympy/sympy/issues/26620
            return str(int(expr))
        else:
            return str(expr)

    def _print_FloorToInt(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        x = self.doprint(expr.args[0])
        return f"static_cast<int>(metal::floor(static_cast<float>({x})))"

    _print_floor = _print_FloorToInt

    def _print_TruncToInt(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        x = self.doprint(expr.args[0])
        return f"static_cast<int>(metal::trunc({x}))"

    def _print_OpaqueUnaryFn_log2(self, expr: sympy.Expr) -> str:
        if len(expr.args) != 1:
            raise AssertionError(f"expected 1 arg, got {len(expr.args)}")
        x = self.doprint(expr.args[0])
        return f"metal::precise::log2({x})"

    def _print_Where(self, expr: sympy.Expr) -> str:
        c, p, q = (
            self.parenthesize(arg, PRECEDENCE["Atom"] - 0.5) for arg in expr.args
        )
        return f"{c} ? {p} : {q}"


# Note [MPS sort index division]
# In JIT kernels, SIMDScheduling.can_use_32bit_indexing guards the full sort
# output's storage size, even when we only read a slice. Unmodified sort
# indices therefore fit in int32. AOTI can rely on unguarded size hints.
# Track the load and literal on the values themselves. Masked branches reuse
# temporary names, and inferred bounds can miss rounding in computed divisors.
class MetalCSEVariable(CSEVariable):
    is_bounded_sort_index: bool = False
    int_literal: int | None = None

    def update_on_args(self, name: str, args: Any, kwargs: Any) -> None:
        if name == "constant" and isinstance(args[0], int):
            self.int_literal = args[0]


class MetalOverrides(OpOverrides):
    """Implements Metal-specific overrides for ops. Base class emits Python-friendly overrides."""

    @staticmethod
    def to_dtype(
        x: CSEVariable,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> str:
        if dtype == torch.double:
            log.warning(
                "float64 cast requested, probably from tensorify_python_scalars"
            )
            return f"static_cast<float>({x})"
        if use_compute_types and dtype in LOW_PRECISION_TYPES:
            return f"static_cast<float>(static_cast<{DTYPE_TO_METAL[dtype]}>({x}))"
        return f"static_cast<{DTYPE_TO_METAL[dtype]}>({x})"

    @staticmethod
    def to_dtype_bitcast(
        x: CSEVariable, dtype: torch.dtype, src_dtype: torch.dtype
    ) -> str:
        # as_type rejects fp8 structs; fp8 values are held as float, so go through the encoders
        if src_dtype in FP8_METAL_NAMES:
            src = f"c10::metal::detail::{FP8_METAL_NAMES[src_dtype]}_from_fp32({x})"
        else:
            src = f"static_cast<{DTYPE_TO_METAL[src_dtype]}>({x})"
        if dtype in FP8_METAL_NAMES:
            return f"c10::metal::detail::{FP8_METAL_NAMES[dtype]}_to_fp32(as_type<uchar>({src}))"
        return f"as_type<{DTYPE_TO_METAL[dtype]}>({src})"

    @staticmethod
    def constant(val: bool | float | int, dtype: torch.dtype) -> str:
        return value_to_metal(val)

    @staticmethod
    def index_expr(expr: sympy.Expr, dtype: torch.dtype) -> str:
        idx_str = V.kernel.index_to_str(V.kernel.prepare_indexing(expr))
        var = V.kernel.cse.generate(
            V.kernel.compute, idx_str, bounds=get_bounds_index_expr(expr)
        )
        return ops.to_dtype(var, dtype)

    @staticmethod
    def value_expr(expr: sympy.Expr, dtype: torch.dtype) -> str:
        # Metal index_expr already emits the requested dtype, so value_expr has
        # the same lowering here.
        return MetalOverrides.index_expr(expr, dtype)

    @staticmethod
    def masked(mask: CSEVariable, body: sympy.Expr, other: CSEVariable) -> str:
        # TODO: Type annotation for other is wrong, it's often float or int
        # TODO: Should it be converted to lambda on MacOS-15+?

        other_str = value_to_metal(other)
        scoped_body = IndentedBuffer()
        with V.kernel.swap_buffers(scoped_body), scoped_body.indent():
            # Reset the scoped variable counter so that each invocation of the same body
            # generates identical variable names. Without this reset, repeated calls to
            # body() would keep incrementing the counter, resulting in different cache key.
            V.kernel.cse.iter_buffer_ids = itertools.count()
            # Append "_scoped" to the current prefix so each nesting level gets unique vars
            V.kernel.cse.name_prefix += "_scoped"
            rc = body()

        # Compute cache key manually as variable name is needed to actually generate the code
        cache_key = f"{mask}:{scoped_body.getvalue()}:{rc}:{other_str}"
        var = V.kernel.cse.try_get(cache_key)
        if not var:
            var = V.kernel.cse.newvar(dtype=rc.dtype)
            V.kernel.cse.put(cache_key, var)
            V.kernel.compute.writelines(
                [f"{DTYPE_TO_METAL[rc.dtype]} {var};", f"if ({mask}) {{"]
            )
            with V.kernel.compute.indent():
                V.kernel.compute.splice(scoped_body)
                V.kernel.compute.writeline(
                    f"{var} = static_cast<decltype({var})>({rc});"
                )
            V.kernel.compute.writeline(
                f"}} else {var} = static_cast<decltype({var})>({other_str});"
            )
        return var

    @staticmethod
    # pyrefly: ignore [bad-override]
    def where(a: OpVarT, b: OpVarT, c: OpVarT) -> str:
        typecast_b = f"static_cast<decltype({b}+{c})>({b})"
        typecast_c = f"static_cast<decltype({b}+{c})>({c})"
        return f"{a} ? {typecast_b} : {typecast_c}"

    @staticmethod
    def remainder(a: OpVarT, b: OpVarT) -> str:
        return f"c10::metal::remainder({a}, {b})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def maximum(a: CSEVariable, b: CSEVariable) -> str:
        typecast_a = f"static_cast<decltype({a}+{b})>({a})"
        typecast_b = f"static_cast<decltype({a}+{b})>({b})"
        return f"c10::metal::max({typecast_a}, {typecast_b})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def minimum(a: CSEVariable, b: CSEVariable) -> str:
        typecast_a = f"static_cast<decltype({a}+{b})>({a})"
        typecast_b = f"static_cast<decltype({a}+{b})>({b})"
        return f"c10::metal::min({typecast_a}, {typecast_b})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def logical_or(a: CSEVariable, b: CSEVariable) -> str:
        return f"{a} || {b}"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def logical_and(a: CSEVariable, b: CSEVariable) -> str:
        return f"{a} && {b}"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def logical_xor(a: CSEVariable, b: CSEVariable) -> str:
        return f"{a} != {b}"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def isnan(x: CSEVariable) -> str:
        return f"metal::isnan({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def isinf(x: CSEVariable) -> str:
        return f"metal::isinf({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def log(x: CSEVariable) -> str:
        return f"metal::precise::log({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def log1p(x: CSEVariable) -> str:
        return f"c10::metal::log1p({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def exp(x: CSEVariable) -> str:
        return f"metal::precise::exp({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def expm1(x: CSEVariable) -> str:
        # same form as expm1_functor in UnaryKernel.metal
        V.kernel.headers.add("special_math")
        return (
            f"(metal::fabs({x}) < 0.1f ? c10::metal::expm1f({x})"
            f" : metal::precise::exp({x}) - 1.0f)"
        )

    @staticmethod
    # pyrefly: ignore [bad-override]
    def abs(x: CSEVariable) -> str:
        return f"metal::abs({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def signbit(x: CSEVariable) -> str:
        return f"metal::signbit({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def sin(x: CSEVariable) -> str:
        return f"metal::precise::sin({x})"

    @staticmethod
    def sinc(x: CSEVariable) -> str:
        return f"c10::metal::sinc({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def cos(x: CSEVariable) -> str:
        return f"metal::precise::cos({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def tan(x: CSEVariable) -> str:
        return f"metal::precise::tan({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def asin(x: CSEVariable) -> str:
        return f"metal::precise::asin({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def acos(x: CSEVariable) -> str:
        return f"metal::precise::acos({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def atan(x: CSEVariable) -> str:
        return f"metal::precise::atan({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def atan2(x: CSEVariable, y: CSEVariable) -> str:
        return f"::metal::precise::atan2({x}, {y})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def sqrt(x: CSEVariable) -> str:
        return f"metal::precise::sqrt({x})"

    @staticmethod
    def neg(x: CSEVariable) -> str:
        # TODO: Does it rely on undefined behavior?
        # If so, add special logic for unsigned types
        return f"static_cast<decltype({x})>(-{x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def rsqrt(x: CSEVariable) -> str:
        return f"metal::precise::rsqrt({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def tanh(x: CSEVariable) -> str:
        return f"metal::precise::tanh({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def sinh(x: CSEVariable) -> str:
        return f"metal::precise::sinh({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def cosh(x: CSEVariable) -> str:
        return f"metal::precise::cosh({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def atanh(x: CSEVariable) -> str:
        return f"metal::precise::atanh({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def asinh(x: CSEVariable) -> str:
        return f"metal::precise::asinh({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def acosh(x: CSEVariable) -> str:
        return f"metal::precise::acosh({x})"

    @staticmethod
    def floordiv(a: MetalCSEVariable, b: MetalCSEVariable) -> str:
        # Both operands are integers. See Note [MPS sort index division].
        divisor = b.int_literal
        if (
            a.is_bounded_sort_index
            and divisor is not None
            and 0 < divisor <= torch.iinfo(torch.int32).max
        ):
            return f"long(uint({a}) / uint({b}))"
        return f"c10::metal::floor_divide({a}, {b})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def floor(x: CSEVariable) -> str:
        return f"metal::floor({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def sign(x: CSEVariable) -> str:
        # metal::sign has no integer overloads
        if x.dtype is not None and not x.dtype.is_floating_point:
            return f"static_cast<decltype({x})>(({x} > 0) - ({x} < 0))"
        return f"metal::sign({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def fmod(a: CSEVariable, b: CSEVariable) -> str:
        typecast_a = f"static_cast<decltype({a}+{b})>({a})"
        typecast_b = f"static_cast<decltype({a}+{b})>({b})"
        return f"metal::fmod({typecast_a}, {typecast_b})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def copysign(a: CSEVariable, b: CSEVariable) -> str:
        typecast_a = f"static_cast<decltype({a}+{b})>({a})"
        typecast_b = f"static_cast<decltype({a}+{b})>({b})"
        return f"metal::copysign({typecast_a}, {typecast_b})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def hypot(a: CSEVariable, b: CSEVariable) -> str:
        return f"c10::metal::hypot(metal::fabs({a}), metal::fabs({b}))"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def ldexp(x: CSEVariable, n: CSEVariable) -> str:
        return f"metal::ldexp({x}, static_cast<int>({n}))"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def frexp(x: CSEVariable) -> tuple[CSEVariable, CSEVariable]:
        cache_keys = f"frexp({x})[0]", f"frexp({x})[1]"
        cached = [V.kernel.cse.try_get(key) for key in cache_keys]
        if cached[0] is not None and cached[1] is not None:
            return cached[0], cached[1]
        mantissa = V.kernel.cse.newvar(dtype=x.dtype)
        exponent = V.kernel.cse.newvar(dtype=torch.int32)
        V.kernel.compute.writeline(f"int {exponent};")
        V.kernel.compute.writeline(f"auto {mantissa} = metal::frexp({x}, {exponent});")
        for key, var in zip(cache_keys, (mantissa, exponent)):
            V.kernel.cse.put(key, var)
        return mantissa, exponent

    @staticmethod
    # pyrefly: ignore [bad-override]
    def trunc(x: CSEVariable) -> str:
        return f"metal::trunc({x})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def truncdiv(a: CSEVariable, b: CSEVariable) -> str:
        quot = f"{a} / {b}"
        if (a.dtype is not None and a.dtype.is_floating_point) or (
            b.dtype is not None and b.dtype.is_floating_point
        ):
            return f"metal::trunc({quot})"
        return quot

    @staticmethod
    # pyrefly: ignore [bad-override]
    def ceil(x: CSEVariable) -> str:
        return f"metal::ceil({x})"

    @staticmethod
    def rand(seed: CSEVariable, offset: CSEVariable) -> str:
        V.kernel.headers.add("random")
        return f"c10::metal::rand({seed}, {offset})"

    @staticmethod
    def randn(seed: CSEVariable, offset: CSEVariable) -> str:
        V.kernel.headers.add("random")
        return f"c10::metal::randn({seed}, {offset})"

    @staticmethod
    def randint64(
        seed: CSEVariable, offset: CSEVariable, low: CSEVariable, high: CSEVariable
    ) -> str:
        V.kernel.headers.add("random")
        return f"c10::metal::randint64({seed}, {offset}, {low}, {high})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def round(x: CSEVariable) -> str:
        return f"metal::rint({x})"

    @staticmethod
    def pow(a: CSEVariable, b: CSEVariable) -> str:
        cast_a = f"static_cast<decltype({a}+{b})>({a})"
        cast_b = f"static_cast<decltype({a}+{b})>({b})"
        return f"metal::pow({cast_a}, {cast_b})"

    def _special_unary(self, a: CSEVariable, name: str) -> str:
        V.kernel.headers.add("special_math")
        return f"c10::metal::{name}({a})"

    def _special_binary(self, a: CSEVariable, b: CSEVariable, name: str) -> str:
        V.kernel.headers.add("special_math")
        return f"c10::metal::{name}({a}, {b})"

    @classmethod
    def _initialize_special_ops(cls) -> None:
        # Unary special ops
        for name in [
            "erf",
            "erfc",
            "erfinv",
            "i0",
            "i0e",
            "i1",
            "i1e",
            "digamma",
            "spherical_bessel_j0",
        ]:
            setattr(cls, name, functools.partialmethod(cls._special_unary, name=name))

        cls.lgamma = functools.partialmethod(cls._special_unary, name="log_gamma")  # type: ignore[assignment]

        # Unary special ops with forward in method name
        for name in [
            "airy_ai",
            "bessel_j0",
            "bessel_j1",
            "bessel_y0",
            "bessel_y1",
            "modified_bessel_i0",
            "modified_bessel_i1",
            "modified_bessel_k0",
            "modified_bessel_k1",
            "scaled_modified_bessel_k0",
            "scaled_modified_bessel_k1",
        ]:
            setattr(
                cls,
                name,
                functools.partialmethod(cls._special_unary, name=name + "_forward"),
            )

        # Binary special ops
        for name in [
            "polygamma",
            "igamma",
            "igammac",
            "zeta",
        ]:
            setattr(cls, name, functools.partialmethod(cls._special_binary, name=name))

        # Binary special ops with forward in method name
        for name in [
            "chebyshev_polynomial_t",
            "chebyshev_polynomial_u",
            "chebyshev_polynomial_v",
            "chebyshev_polynomial_w",
            "hermite_polynomial_h",
            "hermite_polynomial_he",
            "laguerre_polynomial_l",
            "legendre_polynomial_p",
            "shifted_chebyshev_polynomial_t",
            "shifted_chebyshev_polynomial_u",
            "shifted_chebyshev_polynomial_v",
            "shifted_chebyshev_polynomial_w",
        ]:
            setattr(
                cls,
                name,
                functools.partialmethod(cls._special_binary, name=name + "_forward"),
            )


MetalOverrides._initialize_pointwise_overrides("mps")
MetalOverrides._initialize_special_ops()


class MetalKernel(SIMDKernel[MetalCSEVariable]):
    """Implement Metal codegen based on the SIMDKernel abstraction"""

    overrides = MetalOverrides  # type: ignore[assignment]
    suffix = ";"
    newvar_prefix = "auto "
    max_threadgroup_size = 1024
    simd_group_size = 32
    max_buffer_args = 31
    # thread_position_in_grid is 32-bit per axis; Metal silently truncates larger grids
    max_grid_size = torch.iinfo(torch.uint32).max
    # Power-of-two stride of the in-kernel loop over ranges that may not fit the grid
    grid_stride = 2**31
    # Device that generated kernels are launched on. Subclasses reusing the
    # Metal-style call plumbing for another device can override this instead of
    # copying call_kernel(). A retarget is not usable on its own yet: the
    # non-triton branch of PythonWrapperCodegen._generate_kernel_call_helper()
    # raises "device ... nyi" for device types other than cpu/cuda/xpu/mps, so
    # subclasses need the wrapper-side follow-up noted in the PR description.
    device_type = "mps"
    pexpr = PythonPrinter().doprint
    cexpr = CppPrinter().doprint
    sexpr = MetalExprPrinter().doprint
    kexpr = sexpr
    headers: OrderedSet[str]
    multistage_reduction_entry: list[IterationRangesEntry] = []

    def __init__(
        self,
        tiling: dict[str, sympy.Expr],
        **kwargs: Any,
    ) -> None:
        super().__init__(tiling, **kwargs)
        self.headers = OrderedSet(["utils"])
        self.acc_var_ids = itertools.count()
        # Reductions shorter than a simdgroup run serially, in one thread per output
        rnumel = self.features.reduction_numel
        if isinstance(rnumel, sympy.Integer) and rnumel < self.simd_group_size:
            self.max_threadgroup_size = 1

    def dtype_to_str(self, dtype: torch.dtype) -> str:
        return DTYPE_TO_METAL[dtype]

    def create_cse_var(self, *args: Any, **kwargs: Any) -> MetalCSEVariable:
        return MetalCSEVariable(*args, **kwargs)

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        """Codegen a load from an InputBuffer"""
        var = self.args.input(name)
        index = self.prepare_indexing(index)
        dtype = V.graph.get_dtype(name)
        line = f"{var}[{self.index_to_str(index)}]"
        if dtype in LOW_PRECISION_TYPES:
            # TODO(NS): Figure out the right balance between optype casts
            # op_math_t for half-precision floats should be float32
            # Otherwise it can lead to a correctness issues with eager
            # fp8 structs can't be static_cast from the constant address space
            cast = "c10::metal::cast_to" if dtype in FP8_METAL_NAMES else "static_cast"
            line = f"{cast}<float>({line})"
            dtype = torch.float32
        value = self.cse.generate(self.loads, line, dtype=dtype)
        # See Note [MPS sort index division].
        if dtype == torch.int64 and self.index_dtype == "int" and not V.aot_compilation:
            buf = V.graph.try_get_buffer(name)
            value.is_bounded_sort_index = (
                isinstance(buf, ir.MultiOutput)
                and buf.indices == [(tuple, 1)]
                and name not in V.graph.mutated_buffers
                and isinstance(buf.inputs[0], ir.FallbackKernel)
                and buf.inputs[0].op_overload == torch.ops.aten.sort.stable
            )
        return value

    def store(
        self, name: str, index: sympy.Expr, value: CSEVariable, mode: StoreMode = None
    ) -> None:
        var = self.args.output(name)
        index = self.prepare_indexing(index)
        dtype_str = self.dtype_to_str(V.graph.get_dtype(name))
        cast_val = f"static_cast<{dtype_str}>({value})"
        if mode is None:
            line = f"{var}[{self.index_to_str(index)}] = {cast_val};"
        elif mode == "atomic_add":
            self.headers.add("atomic")
            atomic_type = f"c10::metal::AtomicType<{dtype_str}>"
            cast_var = f"reinterpret_cast<device {atomic_type}::type *>({var})"
            line = f"{atomic_type}::atomic_add({cast_var}, {self.index_to_str(index)}, {cast_val});"
        else:
            raise RuntimeError(f"Unimplemented store mode {mode}")
        if self.inside_reduction:
            self.compute.writeline(DeferredLine(name, line))
        else:
            if self.features.is_reduction() and self.max_threadgroup_size > 1:
                # Past the reduction all lanes hold the same value, so only lane 0 stores.
                # In-place stores wait until every lane has loaded the old value.
                if self.mutations and not self.stores:
                    self.stores.writeline(
                        "threadgroup_barrier(metal::mem_flags::mem_device);"
                    )
                reduction_dim = next(t for t in self.range_trees if t.is_reduction)
                line = f"if ({reduction_dim.name} == 0) {line}"
            self.stores.writeline(DeferredLine(name, line))

    def store_reduction(self, name: str, index: sympy.Expr, value: CSEVariable) -> None:
        var = self.args.output(name)
        index = self.prepare_indexing(index)
        dtype_str = self.dtype_to_str(V.graph.get_dtype(name))

        reduction_dim = next(t for t in self.range_trees if t.is_reduction)
        # Only one thread in the reduction group needs to store the results
        line = f"{var}[{self.index_to_str(index)}] = static_cast<{dtype_str}>({value});"
        line = f"if ({reduction_dim.name} == 0) {line}"
        self.stores.writeline(DeferredLine(name, line))

    def _new_idxvar(
        self,
        dtype: torch.dtype,
        elem_count: int | None = None,
        default_value: Any | None = None,
        is_threadgroup: bool = True,
        bounds: ValueRanges[Any] = ValueRanges.unknown(),
        metal_type: str | None = None,
    ) -> CSEVariable:
        is_threadgroup &= self.max_threadgroup_size > 1
        var_name = f"tmp_acc_{next(self.acc_var_ids)}"
        var = V.kernel.create_cse_var(var_name, bounds, dtype)
        var_def = "threadgroup " if is_threadgroup else ""
        var_def += f"{metal_type or self.dtype_to_str(dtype)} {var_name}"
        if elem_count:
            var_def += f"[{self.sexpr(elem_count)}]"
        if default_value is not None:
            if is_threadgroup:
                raise AssertionError("Thread group var can not have default value")
            var_def += f" = {default_value}"
        self.indexing_code.writeline(var_def + self.suffix)
        return var

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: ReductionType,
        value: CSEVariable | tuple[CSEVariable, ...],
    ) -> CSEVariable | tuple[CSEVariable, ...]:
        "Caching wrapper around _reduction_nocache"
        cache_key = (src_dtype, reduction_type, value)
        # Return cached reduction
        if cache_key in self.cse.reduction_cache:
            return self.cse.reduction_cache[cache_key]
        result = self._reduction_nocache(dtype, src_dtype, reduction_type, value)
        self.cse.reduction_cache[cache_key] = result  # type: ignore[assignment]
        return result

    def _reduction_nocache(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: ReductionType,
        value: CSEVariable | tuple[CSEVariable, ...],
    ) -> CSEVariable | tuple[CSEVariable, ...]:
        """Codegen a reduction operation.
        Only sum and prod operations are somewhat reasonable optimized"""
        if not self.inside_reduction:
            raise AssertionError("expected to be inside reduction")
        if self._load_mask:
            raise AssertionError("expected no load mask during reduction")
        # Loop over every reduction dim, including those the value does not index,
        # otherwise a reduction of a constant over more than max_threadgroup_size
        # elements would only accumulate one value per thread
        for tree in self.range_trees:
            if tree.is_reduction:
                tree.full_range().codegen()

        def _unwrap_helper(res3: CSEVariable) -> tuple[CSEVariable, ...]:
            # Unwraps vec3 dtype into individual components
            return OpsWrapper._unwrap(
                [
                    self.create_cse_var(f"{res3}.{t}", res3.bounds, res3.dtype)
                    for t in "xyz"
                ]
            )

        # Establish reduction buffer size and index expression
        reduction_idx = ""
        acc_buf_size = 1
        for rd in self.range_trees:
            if not rd.is_reduction:
                continue
            if reduction_idx:
                reduction_idx += " + "
            reduction_idx += f"{rd.name} * {acc_buf_size}"

            if isinstance(rd.numel, sympy.Integer):
                acc_buf_size *= rd.numel
            else:
                acc_buf_size *= sympy.Symbol(
                    f"{rd.prefix}numel", integer=True, positive=True
                )

        acc_buf_size = Min(acc_buf_size, self.max_threadgroup_size)
        acc_buf_size_str = self.sexpr(acc_buf_size)
        # metal threadgroup arrays need a compile time constant size, so
        # fall back to the static upper bound when acc buf size is symbolic
        # happens when dynamic=True
        acc_buf_alloc_size = (
            acc_buf_size
            if isinstance(acc_buf_size, sympy.Integer)
            else self.max_threadgroup_size
        )
        shmem_buf_size = (
            ceildiv(acc_buf_size, self.simd_group_size)
            if isinstance(acc_buf_size, sympy.Integer)
            else self.simd_group_size
        )

        if reduction_type == "any":
            acc = self._new_idxvar(dtype)
            self.indexing_code.writeline(f"{acc} = false;")
            # Serial reductions keep acc thread-local, so barriers protect nothing here.
            # They would also be unsafe: a serial threadgroup spans many rows, and under a
            # grid-stride loop its threads can handle different numbers of rows, while
            # Metal requires every thread of a threadgroup to reach each barrier.
            if self.max_threadgroup_size > 1:
                self.indexing_code.writeline(
                    "threadgroup_barrier(metal::mem_flags::mem_threadgroup);"
                )
            self.compute.splice(
                f"""
                if ({value}) {{
                    {acc} = true;
                }}
            """
            )
            if self.max_threadgroup_size > 1:
                self.stores.writeline(
                    "threadgroup_barrier(metal::mem_flags::mem_threadgroup);"
                )
            return acc

        self.headers.add("reduction_utils")

        if reduction_type in ["prod", "sum"]:
            acc_dtype = DTYPE_TO_COMPUTATION_DTYPE[src_dtype]
            acc_buf = self._new_idxvar(acc_dtype, shmem_buf_size)
            if not self.multistage_reduction_entry:
                val = f"static_cast<{DTYPE_TO_METAL[acc_dtype]}>({value})"  # type: ignore[assignment]
            else:
                default_val, reduction_op = (
                    (0, "+") if reduction_type == "sum" else (1, "*")
                )
                val = self._new_idxvar(
                    acc_dtype, default_value=default_val, is_threadgroup=False
                )
                self.compute.splice(f"{val} {reduction_op}= {value};")

            return self.cse.generate(
                self.stores,
                f"c10::metal::threadgroup_{reduction_type}({acc_buf}, {val}, {reduction_idx}, {acc_buf_size_str})"
                if self.max_threadgroup_size > 1
                else str(val),
                dtype=DTYPE_TO_COMPUTATION_DTYPE[dtype],
            )
        if reduction_type in ["max", "min"]:
            acc_buf = self._new_idxvar(src_dtype, shmem_buf_size)
            src_metal_type = DTYPE_TO_METAL[src_dtype]
            cast_value = f"static_cast<{src_metal_type}>({value})"
            if not self.multistage_reduction_entry:
                val = cast_value  # type: ignore[assignment]
            else:
                op_struct = "MaxOp" if reduction_type == "max" else "MinOp"
                limit_val = f"::c10::metal::{op_struct}<{src_metal_type}>::identity()"
                val = self._new_idxvar(
                    src_dtype, default_value=limit_val, is_threadgroup=False
                )
                self.compute.splice(
                    f"{val} = ::c10::metal::{reduction_type}({val}, {cast_value});"
                )
            return self.cse.generate(
                self.stores,
                f"c10::metal::threadgroup_{reduction_type}({acc_buf}, {val}, {reduction_idx}, {acc_buf_size_str})"
                if self.max_threadgroup_size > 1
                else str(val),
                dtype=DTYPE_TO_COMPUTATION_DTYPE[dtype],
            )
        if reduction_type in ["argmin", "argmax"]:
            value, logical_idx = value if isinstance(value, tuple) else (value, None)
            # Metal compiler miscompiles the bf16 simd argmax/argmin for some reduction
            # sizes (wrong indices), so combine bf16 partials in fp32. Not done for fp16,
            # where it is correct and fp32 partials make the kernel up to 4x slower.
            # See https://github.com/pytorch/pytorch/pull/199132
            acc_dtype = torch.float32 if src_dtype == torch.bfloat16 else src_dtype
            data_acc_buf = self._new_idxvar(acc_dtype, shmem_buf_size)
            idx_acc_buf = self._new_idxvar(dtype, shmem_buf_size)
            src_metal_type = DTYPE_TO_METAL[src_dtype]
            cast_value = f"static_cast<{src_metal_type}>({value})"
            if not self.multistage_reduction_entry:
                val = cast_value  # type: ignore[assignment]
                idx_val = f"static_cast<{DTYPE_TO_METAL[dtype]}>({logical_idx or reduction_idx})"
            else:
                op_struct = "MaxOp" if reduction_type == "argmax" else "MinOp"
                limit_val = f"::c10::metal::{op_struct}<{src_metal_type}>::identity()"
                val = self._new_idxvar(
                    src_dtype, default_value=limit_val, is_threadgroup=False
                )
                idx_val = self._new_idxvar(dtype, default_value=0, is_threadgroup=False)  # type: ignore[assignment]
                idx_var = f"{self.multistage_reduction_entry[0].root.prefix}_linear_idx"
                self.compute.splice(f"""
                if (::c10::metal::{op_struct}<{src_metal_type}>::replace({cast_value}, {val})) {{
                    {val} = {cast_value};
                    {idx_val} = {logical_idx or idx_var};
                }}
                """)
            return self.cse.generate(
                self.stores,
                f"c10::metal::threadgroup_{reduction_type}({data_acc_buf}, {idx_acc_buf}, "
                f"static_cast<{DTYPE_TO_METAL[acc_dtype]}>({val}), {idx_val}, {reduction_idx}, {acc_buf_size_str})"
                if self.max_threadgroup_size > 1
                else str(idx_val),
                dtype=dtype,
            )
        if reduction_type == "welford_reduce":
            if not self.multistage_reduction_entry:
                acc_buf = self._new_idxvar(
                    torch.float32, acc_buf_alloc_size, metal_type="float3"
                )
                self.compute.splice(
                    f"{acc_buf}[{reduction_idx}] = float3({value}, 0.0, 1.0);"
                )
                wf_res = self.cse.generate(
                    self.compute,
                    f"c10::metal::threadgroup_welford_combine({acc_buf}, {reduction_idx}, {acc_buf_size_str})",
                    dtype=torch.float32,
                )
                return _unwrap_helper(wf_res)
            acc_buf = self._new_idxvar(
                torch.float32, acc_buf_alloc_size, metal_type="float3"
            )
            acc_thread_var = f"{acc_buf}[{reduction_idx}]"
            self.indexing_code.splice(f"{acc_thread_var} = 0.0;")
            self.compute.writeline(
                f"{acc_thread_var} = ::c10::metal::welford_combine({acc_thread_var}, float3({value}, 0.0, 1.0));"
            )
            wf_res = self.cse.generate(
                self.stores,
                f"c10::metal::threadgroup_welford_combine({acc_buf}, {reduction_idx}, {acc_buf_size_str})"
                if self.max_threadgroup_size > 1
                else acc_thread_var,
                dtype=torch.float32,
            )
            return _unwrap_helper(wf_res)
        if reduction_type == "welford_combine":
            if not isinstance(value, tuple):
                raise AssertionError("Input to welford combine must be tuple")
            acc_buf = self._new_idxvar(
                torch.float32, acc_buf_alloc_size, metal_type="float3"
            )
            acc_thread_var = f"{acc_buf}[{reduction_idx}]"
            inp_value = f"float3({value[0]}, {value[1]}, {value[2]})"
            self.indexing_code.splice(f"{acc_thread_var} = 0.0;")
            if self.multistage_reduction_entry:
                self.indexing_code.splice(f"{acc_thread_var} = 0.0;")
                self.compute.writeline(
                    f"{acc_thread_var} = ::c10::metal::welford_combine({acc_thread_var}, {inp_value});"
                )
            else:
                self.compute.writeline(f"{acc_thread_var} = {inp_value};")
            wf_res = self.cse.generate(
                self.stores if self.multistage_reduction_entry else self.compute,
                f"c10::metal::threadgroup_welford_combine({acc_buf}, {reduction_idx}, {acc_buf_size_str})"
                if self.max_threadgroup_size > 1
                else acc_thread_var,
                dtype=torch.float32,
            )
            return _unwrap_helper(wf_res)
        raise NotImplementedError(reduction_type)

    def codegen_iteration_ranges_entry(self, entry: IterationRangesEntry) -> None:
        """Map the linear thread or reduction index to a coordinate in this range."""
        index_expr = self.rename_indexing(entry.expr)
        if self.index_dtype == "int" and index_expr.args:
            # Divisors and moduli divide the guarded iteration space, so they
            # fit in int32. Other uses of the same arguments may need 64 bits.
            index_expr = sympy_subs(
                index_expr,
                {
                    arg: f"static_cast<int>({arg})"
                    for arg in index_expr.args[1:]
                    if isinstance(arg, sympy.Symbol)
                },
            )
        index_str = self.sexpr(index_expr)  # type: ignore[misc]

        if not entry.is_reduction or (
            isinstance(entry.root.numel, sympy.Integer)
            and entry.root.numel <= self.max_threadgroup_size
        ):
            self.indexing_code.writeline(
                f"{self.index_dtype} {entry.name} = {index_str};"
            )
            return

        acc_size = (
            entry.root.numel
            if isinstance(entry.root.numel, sympy.Integer)
            else sympy.Symbol(f"{entry.root.prefix}numel", integer=True, positive=True)
        )

        # Check if we've already generated a loop for this reduction root
        root_already_processed = any(
            e.root is entry.root for e in self.multistage_reduction_entry
        )

        linear_idx_name = f"{entry.root.prefix}_linear_idx"

        if not root_already_processed:
            self.multistage_reduction_entry.append(entry)
            # When reducing the tensor whose size exceeds max threadgroup size
            # loop over extra indices per reduction thread and perform part of the operation
            # using values in the shared memory

            # Use floats so that it doesn't do integer division
            loop_size = (acc_size + float(self.max_threadgroup_size - 1)) // float(
                self.max_threadgroup_size
            )
            loop_size_str = self.sexpr(loop_size)

            root_name = entry.root.name

            self.body.writeline(
                f"for(auto {entry.root.prefix}_cnt = 0; {entry.root.prefix}_cnt < {loop_size_str}; ++{entry.root.prefix}_cnt) {{"
            )
            with self.body.indent():
                if isinstance(acc_size, sympy.Symbol):
                    self.body.writeline(
                        f"{self.index_dtype} {linear_idx_name} = "
                        f"{self.max_threadgroup_size} * {entry.root.prefix}_cnt + {root_name};"
                    )
                else:
                    self.body.writeline(
                        f"{self.index_dtype} {linear_idx_name} = {loop_size_str} * {root_name} + {entry.root.prefix}_cnt;"
                    )

                # Check that reduction is performed only within tensor boundary
                if (
                    isinstance(acc_size, sympy.Symbol)
                    or loop_size * self.max_threadgroup_size != acc_size
                ):
                    self.body.writeline(f"if ({linear_idx_name} >= {acc_size}) break;")

                # Compute entry value from linear index by substituting root name
                sub_index_str = index_str.replace(entry.root.name, linear_idx_name)
                self.body.writeline(
                    f"{self.index_dtype} {entry.name} = {sub_index_str};"
                )
        else:
            # root is already processed so just need to compute this entry's value inside the existing loop
            with self.body.indent():
                sub_index_str = index_str.replace(entry.root.name, linear_idx_name)
                self.body.writeline(
                    f"{self.index_dtype} {entry.name} = {sub_index_str};"
                )

    def codegen_body(self) -> None:
        """
        Concat output code from index_code, loads, compute, stores,
        suffix into self.body.

        For pointwise kernels, this is called just once at the end.

        For reduction kernels, this generates a loop over the reduction
        axis.
        """
        if self.multistage_reduction_entry:
            with self.body.indent():
                self.body.splice(self.loads)
                self.body.splice(self.compute)
            self.body.writeline("}" * len(self.multistage_reduction_entry))
            # Invalidate variables instantiated inside loop
            # But results of reduction alive. Reduction cache values can be
            # either CSEVariable or tuple of CSEVariables, in which case all
            # variables in the tuple must be preserved
            self.cse.invalidate(
                OrderedSet(
                    v
                    for item in self.cse.reduction_cache.values()
                    for v in (item if isinstance(item, tuple) else (item,))
                )
            )
            # And loop codegen
            roots = [e.root for e in self.multistage_reduction_entry]
            self.multistage_reduction_entry.clear()
            for node in self.range_tree_nodes.values():
                if any(node.root is r for r in roots):
                    node.cache_clear()
        else:
            self.body.splice(self.loads)
            self.body.splice(self.compute)
        self.body.splice(self.stores)
        self.loads.clear()
        self.compute.clear()
        self.stores.clear()

    def grid_stride_prefixes(self) -> OrderedSet[str]:
        """Prefixes of non-reduction ranges that may exceed the grid. These launch
        min(numel, grid_stride) threads that each loop over the range in grid_stride steps."""
        # 32-bit indexing already guards the whole iteration space to fit in int32
        if self.get_index_dtype_and_disable_body_reuse() != torch.int64:
            return OrderedSet()
        return OrderedSet(
            t.prefix
            for t in self.active_range_trees()
            if not t.is_reduction
            and not V.graph.sizevars.statically_known_leq(t.numel, self.max_grid_size)
        )

    def codegen_kernel(self, name: str = "generated_kernel") -> str:
        """Called at the end to generate a final kernel string"""
        self.codegen_body()
        code = IndentedBuffer()
        fn_name = name

        if V.graph.cpp_wrapper:
            code.writeline('(R"MTL(')
        else:
            code.writeline("compile_mps_shader('''")

        idx_vars = self.active_range_trees()
        strided = self.grid_stride_prefixes()
        with code.indent():
            if not V.graph.cpp_wrapper:
                for header in self.headers:
                    code.writeline(f"#include <c10/metal/{header}.h>")
            else:
                headers = [
                    f"#include <c10/metal/{header}.h>" for header in self.headers
                ]
                header_contents = _embed_headers(
                    headers,
                    [Path(get_file_path("torch")) / "include"],
                    OrderedSet(),  # type: ignore[arg-type]
                )
                code.writeline(header_contents)

            head = []
            if self.inside_reduction and self.max_threadgroup_size > 1:
                total_reduction_size = math.prod(
                    t.numel for t in self.range_trees if t.is_reduction
                )
                # If using dynamic shapes, set the threadgroup size to be the
                # max possible size
                threadgroup_size = (
                    min(total_reduction_size, self.max_threadgroup_size)
                    if isinstance(total_reduction_size, sympy.Integer)
                    else self.max_threadgroup_size
                )
                head.append(
                    f"[[max_total_threads_per_threadgroup({threadgroup_size})]]"
                )
            head.append(f"kernel void {fn_name}(")
            with code.indent():
                tensors = []
                for outer, inner in self.args.output_buffers.items():
                    if outer in self.removed_buffers:
                        continue
                    dtype_str = self.dtype_to_str(V.graph.get_dtype(outer))
                    tensors.append((f"device {dtype_str}*", inner, False))
                for outer, inner in self.args.input_buffers.items():
                    dtype = V.graph.get_dtype(outer)
                    # MPS does not support float64, but scalar inputs are fine
                    if dtype == torch.float64:
                        outer_buf = V.graph.try_get_buffer(outer)
                        if outer_buf is None or outer_buf.get_size() != []:
                            raise RuntimeError("float64 is not supported by MPS")
                        dtype_str = "float"
                    else:
                        dtype_str = self.dtype_to_str(dtype)
                    on_cpu = V.graph.is_zero_dim_cpu_buffer(outer)
                    # Tensor view offsets can violate the 4-byte alignment
                    # required for Metal constant buffers.
                    qualifier = "constant" if on_cpu else "device const"
                    tensors.append((f"{qualifier} {dtype_str}*", inner, on_cpu))
                ints = list(self.args.sizevars.values())

                # Write dynamic values as inputs
                for idx_var in idx_vars:
                    if isinstance(idx_var.numel, sympy.Integer):
                        pass
                    else:
                        ints.append(f"{idx_var.prefix}numel")
                n_args = len(tensors) + len(ints) + ("error" in self.headers)
                pack_ints = n_args > self.max_buffer_args
                pack_tensors = pack_ints and not V.graph.cpp_wrapper
                params = [f"{t} {n}," for t, n, _ in tensors]
                if pack_tensors:
                    fields = [f"{'ulong' if c else t} {n};" for t, n, c in tensors]
                    head = [f"struct {fn_name}_buffers {{", *fields, "};", *head]
                    params = [f"constant {fn_name}_buffers& buffers,"]
                int_params = [f"constant long& {n}," for n in ints]
                if pack_ints and ints:
                    int_params = ["constant long* int_args,"]
                with code.indent(-1):
                    code.writelines(head)
                code.writelines(params + int_params)

                # Add error buffer parameter if error header is used
                if "error" in self.headers:
                    code.writeline("device c10::metal::ErrorMessages* error_buf,")

                if len(idx_vars) >= 4:
                    raise AssertionError("Up to 3 index variables are supported")
                thread_pos_dtype = (
                    f"uint{len(idx_vars)}" if len(idx_vars) > 1 else "uint"
                )
                thread_pos_var_name = (
                    idx_vars[0].name
                    if len(idx_vars) == 1 and not strided
                    else "thread_pos"
                )
                thread_pos_suffix = "," if self.inside_reduction else ""
                code.writeline(
                    f"{thread_pos_dtype} {thread_pos_var_name} [[thread_position_in_grid]]{thread_pos_suffix}"
                )
                if self.inside_reduction:
                    code.writeline(
                        f"{thread_pos_dtype} group_pos [[thread_position_in_threadgroup]]"
                    )
            code.writeline(") {")
            with code.indent():
                if pack_tensors:
                    for metal_type, inner, on_cpu in tensors:
                        cast = f"({metal_type})&" if on_cpu else ""
                        code.writeline(f"{metal_type} {inner} = {cast}buffers.{inner};")
                if pack_ints:
                    for idx, inner in enumerate(ints):
                        code.writeline(f"const long {inner} = int_args[{idx}];")
                if len(idx_vars) > 1 or strided:
                    for idx, var in enumerate(idx_vars):
                        pos = (
                            f"thread_pos.{chr(120 + idx)}"
                            if len(idx_vars) > 1
                            else "thread_pos"
                        )
                        if var.prefix not in strided:
                            code.writeline(f"auto {var.name} = {pos};")
                            continue
                        numel = (
                            self.sexpr(var.numel)
                            if isinstance(var.numel, sympy.Integer)
                            else f"{var.prefix}numel"
                        )
                        code.writeline(
                            f"for ({self.index_dtype} {var.name} = {pos}; {var.name} < {numel}; {var.name} += {self.grid_stride}) {{"
                        )
                with code.indent(len(strided)):
                    code.splice(self.indexing_code)
                    code.splice(self.body)
                    # Threads of a threadgroup share their non-reduction indices and so
                    # iterate in lockstep; the next iteration must not overwrite threadgroup
                    # memory that other threads are still reading.
                    if (
                        strided
                        and self.inside_reduction
                        and self.max_threadgroup_size > 1
                    ):
                        code.writeline(
                            "threadgroup_barrier(metal::mem_flags::mem_threadgroup);"
                        )
                if strided:
                    code.writeline("}" * len(strided))
            code.writeline("}")

        if V.graph.cpp_wrapper:
            code.writeline(')MTL");')
        else:
            code.writeline("''')")

        return code.getvalue()

    def call_kernel(
        self, name: str, node: Any = None, deallocate_ws: bool = True
    ) -> None:
        """
        Codegens a call to this kernel
        """
        wrapper = V.graph.wrapper_code
        # Make sure sizevars has been computed
        for v in self.args.sizevars:
            wrapper.ensure_size_computed(v)

        _, call_args, _, arg_types = self.args.python_argdefs()
        arg_name_to_type = {
            str(call_arg): arg_type for call_arg, arg_type in zip(call_args, arg_types)
        }

        args = [*self.args.output_buffers.keys(), *self.args.input_buffers.keys()]
        args = [arg for arg in args if arg not in self.removed_buffers]
        num_tensors = len(args)
        args += [str(v) for v in self.args.sizevars]
        arg_types = [arg_name_to_type[arg] for arg in args]

        # Add any dynamic ints as inputs
        for tree in self.range_trees:
            if isinstance(tree.numel, (sympy.Integer, int)):
                # Don't need to pass in integers as inputs
                continue
            elif isinstance(tree.numel, sympy.Symbol):
                expr = tree.numel
            else:
                expr = V.graph.wrapper_code.generate_numel_expr(name, tree).inner

            if not tree.is_reduction or self.inside_reduction:
                args.append(str(expr))
                arg_types.append(int)

        if len(args) + ("error" in self.headers) > self.max_buffer_args:
            tensors, ints = args[:num_tensors], args[num_tensors:]
            if not V.graph.cpp_wrapper:
                args = [f"[{', '.join(a)}]" for a in (tensors, ints) if a]
            elif ints:
                args[num_tensors:] = [f"{{{', '.join(ints)}}}"]
                arg_types[num_tensors:] = [list]
        expr_printer = self.cexpr if V.graph.cpp_wrapper else self.pexpr

        def format_threads(threads: list[str], kwarg: str) -> str:
            if V.graph.cpp_wrapper:
                threads = [f"static_cast<uint64_t>({t})" for t in threads]
                return f"{{{', '.join(threads)}}}"
            else:
                return f"{kwarg}=[{', '.join(threads)}]"

        # For reduction kernels, limit the maximum size over reduction dimensions to
        # a maximum threadgroup size
        if len(self.active_range_trees()) > 0:
            strided = self.grid_stride_prefixes()
            threads = [
                expr_printer(
                    Min(v.numel, self.max_threadgroup_size)  # type: ignore[misc]
                    if v.is_reduction
                    else Min(v.numel, self.grid_stride)  # type: ignore[misc]
                    if v.prefix in strided
                    else v.numel
                )
                for v in self.active_range_trees()
            ]

            args.append(format_threads(threads, "threads"))
            arg_types.append(list)
        else:
            if V.graph.cpp_wrapper:
                raise RuntimeError("We should always have threads?")

        if self.inside_reduction and self.max_threadgroup_size > 1:
            threads = [
                expr_printer(Min(v.numel, self.max_threadgroup_size))  # type: ignore[misc]
                if v.is_reduction
                else "1"
                for v in self.active_range_trees()
            ]
            args.append(format_threads(threads, "group_size"))
            arg_types.append(list)
        else:
            if V.graph.cpp_wrapper:
                # Add a None so that we always have a group_size in the
                # arguments. We won't use it if the value is None.
                args += [None]  # type: ignore[list-item]
                arg_types.append(None)

        # Add error buffer index if error reporting is used
        # TODO(malfet) Figure out how to do it for aoti
        if "error" in self.headers and not V.graph.cpp_wrapper:
            args.append(
                f"error_buf_idx={len([arg for arg in args if arg is not None and '=' not in arg])}"
            )

        wrapper.generate_kernel_call(
            name,
            args,
            device=torch.device(self.device_type),
            triton=False,
            arg_types=arg_types,
        )

    def device_assert_async(self, cond: CSEVariable, msg: str) -> None:
        if V.graph.cpp_wrapper:
            self.cse.generate(self.compute, f"if (!{cond}) return", assignment=False)
        else:
            self.headers.add("error")
            self.compute.writelines(
                [
                    f"if (!{cond}) {{",
                    f"    TORCH_REPORT_ERROR(error_buf, {cpp_string_literal(msg)});",
                    "    return;",
                    "}",
                ]
            )

    def check_bounds(
        self, expr: sympy.Expr, size: sympy.Expr, lower: bool, upper: bool
    ) -> None:
        if not (lower or upper):
            return

        expr_str = self.index_to_str(expr)
        size_str = self.index_to_str(size)

        # Generate bounds checking with error reporting
        # TODO(malfet): Is upper bound inclusive or exclusive?
        if lower and upper:
            # Check both lower and upper bounds
            condition = f"({expr_str} < 0 || {expr_str} >= {size_str})"
        elif lower:
            condition = f"{expr_str} < 0"
        else:
            condition = f"{expr_str} >= {size_str}"

        # Generate error reporting code
        if V.graph.cpp_wrapper:
            self.cse.generate(
                self.compute, f"if ({condition}) return", assignment=False
            )
        else:
            # Add error header for error reporting
            self.headers.add("error")
            self.compute.writelines(
                [
                    f"if ({condition}) {{",
                    f'    TORCH_REPORT_ERROR(error_buf, "Index ", {expr_str}, " out of range [0, ", {size_str}, ")");',
                    "    return;",
                    "}",
                ]
            )


class MetalScheduling(SIMDScheduling):
    """Scheduling for MPS: emits Metal kernels, plus external template kernels
    (e.g. Helion) that render and emit their own Python source."""

    kernel_type = MetalKernel  # type: ignore[assignment]

    def __init__(self, scheduler: Scheduler | None) -> None:
        max_tiles = config.triton.max_tiles
        if max_tiles is not None and max_tiles > 3:
            raise RuntimeError(
                "MPS requires torch._inductor.config.triton.max_tiles <= 3, "
                f"got {max_tiles}"
            )
        super().__init__(scheduler)

    def can_fuse(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
        # MPS has no Metal templates, so every template here is an external one
        # (e.g. Helion), whose fusion hooks generate Triton code; fusing other
        # nodes into it gives wrong results or breaks MPS wrapper codegen. Helion
        # turns template fusion off on Metal; this covers templates that leave it
        # on. A multi-output template still absorbs its MultiOutput children: the
        # scheduler fuses those before asking the backend.
        if node1.is_template() or node2.is_template():
            WhyNoFuse(node1, node2)("MPS does not fuse into external templates")
            return False
        cap = MetalKernel.max_buffer_args - 1
        too_many = node1.scheduler.fusion_prevent_too_many_reads_and_writes
        if V.graph.cpp_wrapper and too_many(node1, node2, cap):
            return False
        return super().can_fuse(node1, node2)

    can_fuse_vertical = can_fuse
    can_fuse_horizontal = can_fuse

    def codegen_template(
        self,
        template_node: BaseSchedulerNode,
        epilogue_nodes: Sequence[BaseSchedulerNode],
        prologue_nodes: Sequence[BaseSchedulerNode],
        *,
        only_gen_src_code: bool = False,
        hint_override: int | None = None,
    ) -> str | None:
        # Checked before rendering, since rendering is where Helion autotunes.
        if V.graph.cpp_wrapper:
            raise NotImplementedError(
                "External template kernels (e.g. Helion) are not supported on MPS "
                "with cpp_wrapper or AOTInductor; use torch.compile with the default "
                "Python wrapper"
            )
        return super().codegen_template(
            template_node,
            epilogue_nodes,
            prologue_nodes,
            only_gen_src_code=only_gen_src_code,
            hint_override=hint_override,
        )

    def define_kernel(
        self, src_code: str, node_schedule: list[SchedulerNode], kernel: SIMDKernel
    ) -> str:
        wrapper = V.graph.wrapper_code
        if src_code in wrapper.src_to_kernel:
            return wrapper.src_to_kernel[src_code]

        if not isinstance(kernel, MetalKernel):
            # External template kernels (e.g. Helion) render their own Python source
            # and emit it themselves, as with TritonScheduling.
            fn_name = f"generated_kernel_{wrapper.next_kernel_suffix()}"
            named_src = src_code.replace(
                str(Placeholder.DESCRIPTIVE_NAME), fn_name
            ).replace(str(Placeholder.KERNEL_NAME), fn_name)
            _, _, kernel_path = get_path(code_hash(named_src.strip()), "py")
            if not kernel.emit_kernel_override(
                wrapper,
                named_src,
                fn_name,
                node_schedule,
                kernel_path,
                get_kernel_metadata,
            ):
                raise NotImplementedError(
                    f"MPS cannot emit {type(kernel).__name__}: only Metal kernels and "
                    "kernels whose emit_kernel_override emits their source are supported"
                )
            wrapper.src_to_kernel[src_code] = fn_name
            return fn_name

        if V.graph.cpp_wrapper:
            # C++ path: one library per kernel (each has a single "generated_kernel" function)
            mps_lib_name = f"mps_lib_{wrapper.next_kernel_suffix()}"
            kernel_name = mps_lib_name
            wrapper.src_to_kernel[src_code] = kernel_name
            src_code = f"const char* {mps_lib_name}_source = " + src_code
            origins, detailed_origins = get_kernel_metadata(node_schedule, wrapper)
            wrapper.define_kernel(
                mps_lib_name, src_code, f"{origins}\n{detailed_origins}", gpu=False
            )
            return kernel_name

        # Python path: register kernel with async_compile; wait() will compile all
        # accumulated Metal kernels into a single library and replace each placeholder.
        fn_name = f"generated_kernel_{wrapper.next_kernel_suffix()}"
        wrapper.src_to_kernel[src_code] = fn_name

        # Extract Metal source from compile_mps_shader('''...''') call
        metal_src_start = "compile_mps_shader('''"
        start = src_code.index(metal_src_start) + len(metal_src_start)
        end = src_code.rindex("''')")
        metal_src = src_code[start:end]

        # Strip #include lines and rename the kernel function
        body_lines = []
        for line in metal_src.split("\n"):
            if line.strip().startswith("#include"):
                continue
            body_lines.append(line.replace("generated_kernel", fn_name))

        headers_repr = repr(sorted(kernel.headers))
        wrapper.header.writeline(f"{fn_name} = async_compile.metal({fn_name!r}, '''")
        for line in body_lines:
            wrapper.header.writeline(line.replace("\\", "\\\\").replace("'", "\\'"))
        wrapper.header.writeline(f"''', {headers_repr})")

        return fn_name
