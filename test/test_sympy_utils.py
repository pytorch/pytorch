# Owner(s): ["oncall: pt2"]

import functools
import itertools
import math
import pickle
import sys
from collections.abc import Callable
from unittest import mock

import sympy

import torch
import torch.fx as fx
from sympy.core.relational import is_ge, is_gt, is_le, is_lt
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_Z3,
    TestCase,
)
from torch.utils._sympy.functions import (
    CeilDiv,
    CeilToInt,
    FloorDiv,
    FloorToInt,
    Identity,
    IntTrueDiv,
    Max as TorchSymMax,
    Min as TorchSymMin,
    LShift,
    Mod,
    ModularIndexing,
    OpaqueUnaryFn_cos,
    PythonMod,
    RoundToInt,
    RShift,
    BitwiseFn_bitwise_and,
    simple_floordiv_gcd,
    ToFloat,
    TruncToInt,
)
from torch.utils._sympy.interp import sympy_interp
from torch.utils._sympy.numbers import int_oo, IntInfinity, NegativeIntInfinity
from torch.utils._sympy.printers import CppPrinter
from torch.utils._sympy.reference import (
    OptimizedPythonReferenceAnalysis,
    PythonReferenceAnalysis,
    ReferenceAnalysis,
    TensorReferenceAnalysis,
)
from torch.utils._sympy.singleton_int import SingletonInt
from torch.utils._sympy.solve import INEQUALITY_TYPES, mirror_rel_op, try_solve
from torch.utils._sympy.value_ranges import (
    bound_sympy,
    SymPyValueRangeAnalysis,
    ValueRanges,
)
from torch._inductor.bounds import ValueRangeAnalysis
from torch._inductor.index_propagation import TypedExpr


UNARY_OPS = [
    "reciprocal",
    "square",
    "abs",
    "neg",
    "exp",
    "log",
    "sqrt",
    "floor",
    "ceil",
]
BINARY_OPS = [
    "truediv",
    "floordiv",
    # "truncdiv",  # TODO
    # NB: pow is float_pow
    "add",
    "mul",
    "sub",
    "pow",
    "pow_by_natural",
    "minimum",
    "maximum",
    "mod",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
]
BITWISE_OPS = [
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
]

UNARY_BOOL_OPS = ["not_"]
BINARY_BOOL_OPS = ["or_", "and_"]
COMPARE_OPS = ["eq", "ne", "lt", "gt", "le", "ge"]

# a mix of constants, powers of two, primes
CONSTANTS = [
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    8,
    16,
    32,
    64,
    100,
    101,
    2**24,
    2**32,
    2**37 - 1,
    sys.maxsize - 1,
    sys.maxsize,
]
# less constants for N^2 situations
LESS_CONSTANTS = [-1, 0, 1, 2, 100]
# SymPy relational types.
RELATIONAL_TYPES = [sympy.Eq, sympy.Ne, sympy.Gt, sympy.Ge, sympy.Lt, sympy.Le]


def valid_unary(fn, v):
    if fn == "log" and v <= 0:
        return False
    elif fn == "reciprocal" and v == 0:
        return False
    elif fn == "sqrt" and v < 0:
        return False
    return True


def valid_binary(fn, a, b):
    if fn == "pow" and (
        # sympy will expand to x*x*... for integral b; don't do it if it's big
        b > 4
        # no imaginary numbers
        or a <= 0
        # 0**0 is undefined
        or (a == b == 0)
    ):
        return False
    elif fn == "pow_by_natural" and (
        # sympy will expand to x*x*... for integral b; don't do it if it's big
        b > 4
        or b < 0
        or (a == b == 0)
    ):
        return False
    elif fn == "mod" and (a < 0 or b <= 0):
        return False
    elif (fn in ["div", "truediv", "floordiv"]) and b == 0:
        return False
    return True


def generate_range(vals):
    for a1, a2 in itertools.product(vals, repeat=2):
        if a1 in [sympy.true, sympy.false]:
            if a1 == sympy.true and a2 == sympy.false:
                continue
        else:
            if a1 > a2:
                continue
        # ranges that only admit infinite values are not interesting
        if a1 == sympy.oo or a2 == -sympy.oo:
            continue
        yield ValueRanges(a1, a2)


class TestNumbers(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_int_infinity(self):
        self.assertIsInstance(int_oo, IntInfinity)
        self.assertIsInstance(-int_oo, NegativeIntInfinity)
        self.assertTrue(int_oo.is_integer)
        # is tests here are for singleton-ness, don't use it for comparisons
        # against numbers
        self.assertIs(int_oo + int_oo, int_oo)
        self.assertIs(int_oo + 1, int_oo)
        self.assertIs(int_oo - 1, int_oo)
        self.assertIs(-int_oo - 1, -int_oo)
        self.assertIs(-int_oo + 1, -int_oo)
        self.assertIs(-int_oo + (-int_oo), -int_oo)
        self.assertIs(-int_oo - int_oo, -int_oo)
        self.assertIs(1 + int_oo, int_oo)
        self.assertIs(1 - int_oo, -int_oo)
        self.assertIs(int_oo * int_oo, int_oo)
        self.assertIs(2 * int_oo, int_oo)
        self.assertIs(int_oo * 2, int_oo)
        self.assertIs(-1 * int_oo, -int_oo)
        self.assertIs(-int_oo * int_oo, -int_oo)
        self.assertIs(2 * -int_oo, -int_oo)
        self.assertIs(-int_oo * 2, -int_oo)
        self.assertIs(-1 * -int_oo, int_oo)
        self.assertIs(int_oo / 2, sympy.oo)
        self.assertIs(-(-int_oo), int_oo)  # noqa: B002
        self.assertIs(abs(int_oo), int_oo)
        self.assertIs(abs(-int_oo), int_oo)
        self.assertIs(int_oo**2, int_oo)
        self.assertIs((-int_oo) ** 2, int_oo)
        self.assertIs((-int_oo) ** 3, -int_oo)
        self.assertEqual(int_oo**-1, 0)
        self.assertEqual((-int_oo) ** -1, 0)
        self.assertIs(int_oo**int_oo, int_oo)
        self.assertTrue(int_oo == int_oo)
        self.assertFalse(int_oo != int_oo)
        self.assertTrue(-int_oo == -int_oo)
        self.assertFalse(int_oo == 2)
        self.assertTrue(int_oo != 2)
        self.assertFalse(int_oo == sys.maxsize)
        self.assertTrue(int_oo >= sys.maxsize)
        self.assertTrue(int_oo >= 2)
        self.assertTrue(int_oo >= -int_oo)

    def test_relation(self):
        self.assertIs(sympy.Add(2, int_oo), int_oo)
        self.assertFalse(-int_oo > 2)

    def test_lt_self(self):
        self.assertFalse(int_oo < int_oo)
        self.assertIs(min(-int_oo, -4), -int_oo)
        self.assertIs(min(-int_oo, -int_oo), -int_oo)

    def test_float_cast(self):
        self.assertEqual(float(int_oo), math.inf)
        self.assertEqual(float(-int_oo), -math.inf)

    def test_mixed_oo_int_oo(self):
        # Arbitrary choice
        self.assertTrue(int_oo < sympy.oo)
        self.assertFalse(int_oo > sympy.oo)
        self.assertTrue(sympy.oo > int_oo)
        self.assertFalse(sympy.oo < int_oo)
        self.assertIs(max(int_oo, sympy.oo), sympy.oo)
        self.assertTrue(-int_oo > -sympy.oo)
        self.assertIs(min(-int_oo, -sympy.oo), -sympy.oo)

        # oo is "bigger" than int_oo, so mixing them in +/- gives the float
        # infinity. https://github.com/pytorch/pytorch/issues/195464
        oo = sympy.oo
        self.assertIs(int_oo + oo, oo)
        self.assertIs(int_oo + -oo, -oo)
        self.assertIs(int_oo - oo, -oo)
        self.assertIs(int_oo - -oo, oo)
        self.assertIs(-int_oo + oo, oo)
        self.assertIs(-int_oo + -oo, -oo)
        self.assertIs(-int_oo - oo, -oo)
        self.assertIs(-int_oo - -oo, oo)
        # and + commutes
        for a in (int_oo, -int_oo):
            for b in (oo, -oo):
                self.assertIs(a + b, b + a)


class TestCppPrinter(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_min_max_preserve_float_expressions(self):
        s0 = sympy.Symbol("s0")
        expr = TorchSymMin(
            sympy.Float(4.0), sympy.Float(0.5) + sympy.Float(1.5) * s0
        )
        printed = CppPrinter().doprint(expr)

        self.assertIn("std::min", printed)
        self.assertIn("static_cast<double>", printed)
        self.assertNotIn("static_cast<int64_t>", printed)

        expr = TorchSymMax(
            sympy.Float(4.0), sympy.Float(0.5) + sympy.Float(1.5) * s0
        )
        printed = CppPrinter().doprint(expr)

        self.assertIn("std::max", printed)
        self.assertIn("static_cast<double>", printed)
        self.assertNotIn("static_cast<int64_t>", printed)

    def test_min_max_preserve_integer_expressions(self):
        s0 = sympy.Symbol("s0", integer=True)
        printed = CppPrinter().doprint(TorchSymMin(sympy.Integer(4), s0))
        self.assertIn("std::min", printed)
        self.assertIn("static_cast<int64_t>", printed)

        printed = CppPrinter().doprint(TorchSymMax(sympy.Integer(4), s0))
        self.assertIn("std::max", printed)
        self.assertIn("static_cast<int64_t>", printed)


class TestValueRanges(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("fn", UNARY_OPS)
    @parametrize("dtype", ("int", "float"))
    def test_unary_ref(self, fn, dtype):
        dtype = {"int": sympy.Integer, "float": sympy.Float}[dtype]
        for v in CONSTANTS:
            if not valid_unary(fn, v):
                continue
            with self.subTest(v=v):
                v = dtype(v)
                ref_r = getattr(ReferenceAnalysis, fn)(v)
                r = getattr(ValueRangeAnalysis, fn)(v)
                self.assertEqual(r.lower.is_integer, r.upper.is_integer)
                self.assertEqual(r.lower, r.upper)
                self.assertEqual(ref_r.is_integer, r.upper.is_integer)
                self.assertEqual(ref_r, r.lower)

    def test_pow_half(self):
        ValueRangeAnalysis.pow(ValueRanges.unknown(), ValueRanges.wrap(0.5))

    def test_bound_sympy_negative_pow(self):
        x = sympy.Symbol("x", integer=True, positive=True)

        self.assertEqual(
            bound_sympy(x**-1, {x: ValueRanges(3, 4)}), ValueRanges.unknown()
        )

    def test_bound_sympy_shared_subexpressions(self):
        x = sympy.Symbol("x", integer=True)
        expr = x
        for _ in range(8):
            expr = FloorDiv(expr + 1, 2) + FloorDiv(expr + 2, 3)

        ranges = {x: ValueRanges(1, 3)}
        with mock.patch.object(
            SymPyValueRangeAnalysis, "floordiv", wraps=SymPyValueRangeAnalysis.floordiv
        ) as floordiv:
            self.assertEqual(bound_sympy(expr, ranges), ValueRanges(2, 3))
        self.assertEqual(floordiv.call_count, len(expr.atoms(FloorDiv)))

        # Reusing the same dict must not reuse bounds from an earlier call.
        ranges[x] = ValueRanges(0, 0)
        self.assertEqual(bound_sympy(expr, ranges), ValueRanges(0, 0))

    def test_bound_sympy_custom_range_lookups(self):
        class Ranges(dict):
            get = mock.Mock(side_effect=[ValueRanges(2, 2), ValueRanges(4, 4)])

        x = sympy.Symbol("x", integer=True)
        shared = FloorDiv(x, 2)
        expr = sympy.Add(shared, shared, evaluate=False)
        ranges = Ranges({x: ValueRanges(2, 2)})
        self.assertEqual(bound_sympy(expr, ranges), ValueRanges(3, 3))

    @parametrize("fn", BINARY_OPS)
    @parametrize("dtype", ("int", "float"))
    def test_binary_ref(self, fn, dtype):
        to_dtype = {"int": sympy.Integer, "float": sympy.Float}
        # Don't test bitwise methods since value range analysis on a singleton
        # range may not return a singleton result.
        if fn in BITWISE_OPS:
            return
        # Don't test float on int only methods
        if dtype == "float" and fn in ["pow_by_natural", "mod"]:
            return
        dtype = to_dtype[dtype]
        for a, b in itertools.product(CONSTANTS, repeat=2):
            if not valid_binary(fn, a, b):
                continue
            a = dtype(a)
            b = dtype(b)
            with self.subTest(a=a, b=b):
                r = getattr(ValueRangeAnalysis, fn)(a, b)
                if r == ValueRanges.unknown():
                    continue
                ref_r = getattr(ReferenceAnalysis, fn)(a, b)

                self.assertEqual(r.lower.is_integer, r.upper.is_integer)
                self.assertEqual(ref_r.is_integer, r.upper.is_integer)
                self.assertEqual(r.lower, r.upper)
                self.assertEqual(ref_r, r.lower)

    def test_mul_zero_unknown(self):
        self.assertEqual(
            ValueRangeAnalysis.mul(ValueRanges.wrap(0), ValueRanges.unknown()),
            ValueRanges.wrap(0),
        )
        self.assertEqual(
            ValueRangeAnalysis.mul(ValueRanges.wrap(0.0), ValueRanges.unknown()),
            ValueRanges.wrap(0.0),
        )

    def test_trunc_infinite(self):
        self.assertEqual(
            ValueRangeAnalysis.trunc(ValueRanges.wrap(sympy.Float('inf'))),
            ValueRanges.wrap(sympy.Float('inf')),
        )
        self.assertEqual(
            ValueRangeAnalysis.trunc(ValueRanges.wrap(sympy.Float('-inf'))),
            ValueRanges.wrap(sympy.Float('-inf')),
        )

    @parametrize("fn", UNARY_BOOL_OPS)
    def test_unary_bool_ref_range(self, fn):
        vals = [sympy.false, sympy.true]
        for a in generate_range(vals):
            with self.subTest(a=a):
                ref_r = getattr(ValueRangeAnalysis, fn)(a)
                unique = set()
                for a0 in vals:
                    if a0 not in a:
                        continue
                    with self.subTest(a0=a0):
                        r = getattr(ReferenceAnalysis, fn)(a0)
                        self.assertIn(r, ref_r)
                        unique.add(r)
                if ref_r.lower == ref_r.upper:
                    self.assertEqual(len(unique), 1)
                else:
                    self.assertEqual(len(unique), 2)

    @parametrize("fn", BINARY_BOOL_OPS + BITWISE_OPS)
    def test_binary_bool_ref_range(self, fn):
        vals = [sympy.false, sympy.true]
        for a, b in itertools.product(generate_range(vals), repeat=2):
            with self.subTest(a=a, b=b):
                ref_r = getattr(ValueRangeAnalysis, fn)(a, b)
                unique = set()
                for a0, b0 in itertools.product(vals, repeat=2):
                    if a0 not in a or b0 not in b:
                        continue
                    with self.subTest(a0=a0, b0=b0):
                        r = getattr(ReferenceAnalysis, fn)(a0, b0)
                        self.assertIn(r, ref_r)
                        unique.add(r)
                if ref_r.lower == ref_r.upper:
                    self.assertEqual(len(unique), 1)
                else:
                    self.assertEqual(len(unique), 2)

    def test_bool_minimum_maximum(self):
        vals = [sympy.false, sympy.true]
        for fn in ("minimum", "maximum"):
            for a, b in itertools.product(generate_range(vals), repeat=2):
                with self.subTest(fn=fn, a=a, b=b):
                    ref_r = getattr(ValueRangeAnalysis, fn)(a, b)
                    self.assertTrue(ref_r.is_bool)
                    unique = set()
                    for a0, b0 in itertools.product(vals, repeat=2):
                        if a0 not in a or b0 not in b:
                            continue
                        if fn == "minimum":
                            expected = bool(a0) and bool(b0)
                        else:
                            expected = bool(a0) or bool(b0)
                        r = sympy.true if expected else sympy.false
                        self.assertIn(r, ref_r)
                        unique.add(r)
                    if ref_r.lower == ref_r.upper:
                        self.assertEqual(len(unique), 1)
                    else:
                        self.assertEqual(len(unique), 2)

    def test_bool_minimum_maximum_mixed_raises(self):
        # min/max require both operands to be boolean or both non-boolean;
        # a mixed boolean/non-boolean pair must raise.
        bool_range = ValueRanges(sympy.false, sympy.true)
        int_range = ValueRanges(sympy.Integer(0), sympy.Integer(4))
        for fn in ("minimum", "maximum"):
            for a, b in ((bool_range, int_range), (int_range, bool_range)):
                with self.subTest(fn=fn, a=a, b=b):
                    with self.assertRaisesRegex(
                        AssertionError, "operands must both be boolean"
                    ):
                        getattr(ValueRangeAnalysis, fn)(a, b)

    def test_eq_ne_bool_ranges(self):
        # eq/ne must accept boolean ranges. sympy booleans do not support
        # ordered comparison (bool >/< raises), which the disjoint-range test in
        # eq would otherwise hit. Regression test for eq/ne raising TypeError on
        # a boolean range, which test_binary_bool_ref_range does not cover (it
        # omits COMPARE_OPS).
        full = ValueRanges(sympy.false, sympy.true)
        T = ValueRanges.wrap(sympy.true)
        F = ValueRanges.wrap(sympy.false)
        for a, b in [(full, full), (full, T), (F, full), (T, F), (T, T), (F, F)]:
            with self.subTest(a=a, b=b):
                for fn in ("eq", "ne"):
                    r = getattr(ValueRangeAnalysis, fn)(a, b)
                    self.assertTrue(r.is_bool)
                    self.assertIn(r.lower, (sympy.true, sympy.false))
                    self.assertIn(r.upper, (sympy.true, sympy.false))
        # singletons resolve precisely: equal -> definitely eq, disjoint -> not
        self.assertEqual(ValueRangeAnalysis.eq(T, T), T)
        self.assertEqual(ValueRangeAnalysis.ne(T, T), F)
        self.assertEqual(ValueRangeAnalysis.eq(F, F), T)
        self.assertEqual(ValueRangeAnalysis.ne(F, F), F)
        self.assertEqual(ValueRangeAnalysis.eq(T, F), F)
        self.assertEqual(ValueRangeAnalysis.ne(T, F), T)
        self.assertEqual(ValueRangeAnalysis.eq(F, T), F)
        self.assertEqual(ValueRangeAnalysis.ne(F, T), T)

    @parametrize("fn", UNARY_OPS)
    def test_unary_ref_range(self, fn):
        # TODO: bring back sympy.oo testing for float unary fns
        vals = CONSTANTS
        for a in generate_range(vals):
            with self.subTest(a=a):
                ref_r = getattr(ValueRangeAnalysis, fn)(a)
                for a0 in CONSTANTS:
                    if a0 not in a:
                        continue
                    if not valid_unary(fn, a0):
                        continue
                    with self.subTest(a0=a0):
                        r = getattr(ReferenceAnalysis, fn)(sympy.Integer(a0))
                        self.assertIn(r, ref_r)

    # This takes about 4s for all the variants
    @parametrize("fn", BINARY_OPS + COMPARE_OPS)
    def test_binary_ref_range(self, fn):
        # TODO: bring back sympy.oo testing for float unary fns
        vals = LESS_CONSTANTS
        for a, b in itertools.product(generate_range(vals), repeat=2):
            # don't attempt pow on exponents that are too large (but oo is OK)
            if fn == "pow" and b.upper > 4 and b.upper != sympy.oo:
                continue
            with self.subTest(a=a, b=b):
                for a0, b0 in itertools.product(LESS_CONSTANTS, repeat=2):
                    if a0 not in a or b0 not in b:
                        continue
                    if not valid_binary(fn, a0, b0):
                        continue
                    with self.subTest(a0=a0, b0=b0):
                        ref_r = getattr(ValueRangeAnalysis, fn)(a, b)
                        r = getattr(ReferenceAnalysis, fn)(
                            sympy.Integer(a0), sympy.Integer(b0)
                        )
                        if r.is_finite:
                            self.assertIn(r, ref_r)

    # stronger test specially for bitwise ops
    @parametrize("fn", BITWISE_OPS)
    def test_bitwise_ref_range(self, fn):
        # N^4 complexity
        vals = range(-4, 5)
        for a, b in itertools.product(generate_range(vals), repeat=2):
            with self.subTest(a=a, b=b):
                for a0, b0 in itertools.product(vals, repeat=2):
                    if a0 not in a or b0 not in b:
                        continue
                    with self.subTest(a0=a0, b0=b0):
                        ref_r = getattr(ValueRangeAnalysis, fn)(a, b)
                        r = getattr(ReferenceAnalysis, fn)(a0, b0)
                        self.assertIn(r, ref_r)

        # test that bitwise ops can take bool arguments
        bool_vals = [
            (3, sympy.true),
            (3, sympy.false),
            (sympy.true, 3),
            (sympy.false, 3),
            (sympy.true, sympy.true),
            (sympy.true, sympy.false),
            (sympy.false, sympy.true),
            (sympy.false, sympy.false),
        ]
        for a, b in bool_vals:
            with self.subTest(a=a, b=b):
                ref_r = getattr(ValueRangeAnalysis, fn)(a, b)
                r = getattr(ReferenceAnalysis, fn)(a, b)
                self.assertIn(r, ref_r)


    def test_python_mod(self):
        """Test python_mod value range analysis."""
        # Test with positive divisor
        # x % 4 should be in [0, 3]
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(4, 4))
        self.assertEqual(r, ValueRanges(0, 3))

        # Test with range of positive divisors
        # x % [2, 10] should be in [0, 9]
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(2, 10))
        self.assertEqual(r, ValueRanges(0, 9))

        # Test with negative divisor
        # x % -4 should be in [-3, 0]
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(-4, -4))
        self.assertEqual(r, ValueRanges(-3, 0))

        # Test with range of negative divisors
        # x % [-10, -2] should be in [-9, 0]
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(-10, -2))
        self.assertEqual(r, ValueRanges(-9, 0))

        # Test with mixed divisor range (assuming y != 0)
        # x % [-5, 5] should be in [-4, 4]
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(-5, 5))
        self.assertEqual(r, ValueRanges(-4, 4))

        # Test with infinite bounds
        # x % [1, int_oo] should be in [0, int_oo - 1] = [0, int_oo]
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(1, int_oo))
        self.assertEqual(r.lower, 0)
        self.assertEqual(r.upper, int_oo)  # int_oo - 1 == int_oo

        # x % [-int_oo, -1] should be in [-int_oo + 1, 0] = [-int_oo, 0]
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(-int_oo, -1))
        self.assertEqual(r.lower, -int_oo)  # -int_oo + 1 == -int_oo
        self.assertEqual(r.upper, 0)

        # x % [-int_oo, int_oo] should be in [-int_oo + 1, int_oo - 1] = [-int_oo, int_oo]
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(-int_oo, int_oo))
        self.assertEqual(r.lower, -int_oo)  # -int_oo + 1 == -int_oo
        self.assertEqual(r.upper, int_oo)  # int_oo - 1 == int_oo

        # x % [0, int_oo] should be in [0, int_oo - 1] = [0, int_oo]
        # (assuming y != 0 at runtime, lower bound should be 0, not 1)
        r = ValueRangeAnalysis.python_mod(ValueRanges(-int_oo, int_oo), ValueRanges(0, int_oo))
        self.assertEqual(r.lower, 0)
        self.assertEqual(r.upper, int_oo)  # int_oo - 1 == int_oo

        # Test edge case: y = [1, 1] -> result is always 0
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(1, 1))
        self.assertEqual(r, ValueRanges(0, 0))

        # Test edge case: y = [-1, -1] -> result is always 0
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100, 100), ValueRanges(-1, -1))
        self.assertEqual(r, ValueRanges(0, 0))

        # Test that actual values fall within computed range
        for x in range(-20, 21):
            for y in [1, 2, 3, 4, 5, -1, -2, -3, -4, -5]:
                result = x % y
                y_range = ValueRanges(y, y)
                r = ValueRangeAnalysis.python_mod(ValueRanges(x, x), y_range)
                self.assertIn(result, r, lambda msg: f"{msg}\nx={x}, y={y}, result={result}, range={r}")

        # Test with float divisors
        # result is in range [0, y] for y > 0 and [y, 0] for y < 0
        r = ValueRangeAnalysis.python_mod(ValueRanges(0.0, 100.0), ValueRanges(0.5, 0.5))
        self.assertEqual(r, ValueRanges(0.0, 0.5))
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100.0, 100.0), ValueRanges(-0.5, -0.5))
        self.assertEqual(r, ValueRanges(-0.5, 0.0))
        r = ValueRangeAnalysis.python_mod(ValueRanges(-100.0, 100.0), ValueRanges(-2.5, 0.25))
        self.assertEqual(r, ValueRanges(-2.5, 0.25))
        for x in [*range(-20, 21), -1e-20, 1e-20]:
            for y in [0.25, 0.5, 1.5, -0.25, -0.5, -1.5]:
                result = float(x) % y
                r = ValueRangeAnalysis.python_mod(ValueRanges(float(x), float(x)), ValueRanges(y, y))
                self.assertIn(result, r)

        # unknown integer check
        r = ValueRangeAnalysis.python_mod(ValueRanges.unknown(), ValueRanges(3, 3))
        self.assertEqual(r, ValueRanges(0, 2))
        self.assertTrue(r.is_int)

        r = ValueRangeAnalysis.python_mod(ValueRanges(0, 10), ValueRanges.unknown())
        self.assertEqual(r, ValueRanges.unknown())

    def test_truncdiv(self):
        V = ValueRanges
        self.assertEqual(ValueRangeAnalysis.truncdiv(V(2, int_oo), V(1, int_oo)), V(0, int_oo))
        self.assertEqual(ValueRangeAnalysis.truncdiv(V(-int_oo, -2), V(1, int_oo)), V(-int_oo, 0))
        self.assertEqual(ValueRangeAnalysis.truncdiv(V(2, int_oo), V(-int_oo, -1)), V(-int_oo, 0))
        self.assertEqual(ValueRangeAnalysis.truncdiv(V(-int_oo, int_oo), V(1, int_oo)), V(-int_oo, int_oo))
        self.assertEqual(ValueRangeAnalysis.truncdiv(V(5, 9), V(0, int_oo)), V(0, int_oo))
        self.assertEqual(ValueRangeAnalysis.truncdiv(V(-7, -7), V(2, 2)), V(-3, -3))
        self.assertEqual(ValueRangeAnalysis.truncdiv(V(-5, -2), V(3, 3)), V(-1, 0))

    def test_bound_sympy_mod_subtraction(self):
        s0 = sympy.Symbol("s0", integer=True)
        s1 = sympy.Symbol("s1", integer=True)
        ranges = {s0: ValueRanges(2, int_oo), s1: ValueRanges(1, int_oo)}

        for mod in (Mod, PythonMod, sympy.Mod):
            with self.subTest(mod=mod.__name__):
                self.assertEqual(
                    bound_sympy(s0 - mod(s0, 8), ranges), ValueRanges(0, int_oo)
                )
                self.assertEqual(
                    bound_sympy(1 + s0 - mod(s0, 8), ranges),
                    ValueRanges(1, int_oo),
                )
                self.assertEqual(
                    bound_sympy(2 * s0 - 2 * mod(s0, 8), ranges),
                    ValueRanges(0, int_oo),
                )
                self.assertEqual(
                    bound_sympy(s0 - mod(s0, s1), ranges), ValueRanges(0, int_oo)
                )
                self.assertEqual(
                    bound_sympy(
                        (2 * s0 + 1) - mod(2 * s0 + 1, 8),
                        ranges,
                    ),
                    ValueRanges(0, int_oo),
                )
                self.assertEqual(
                    bound_sympy(mod(s0, 8) - s0, ranges), ValueRanges(-int_oo, 0)
                )

    def test_bound_sympy_python_mod_subtraction_negative_base(self):
        s0 = sympy.Symbol("s0", integer=True)
        ranges = {s0: ValueRanges(-2, int_oo)}

        self.assertEqual(
            bound_sympy(s0 - PythonMod(s0, 8), ranges), ValueRanges(-8, int_oo)
        )
        self.assertEqual(
            bound_sympy(1 + s0 - PythonMod(s0, 8), ranges),
            ValueRanges(-7, int_oo),
        )


class TestSympyInterp(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_shared_subexpressions_preserve_missing_handler_calls(self):
        x = sympy.Symbol("x", integer=True)
        shared = x + 1
        expr = sympy.Add(shared, shared, evaluate=False)
        missing = mock.Mock(side_effect=[2, 4])
        self.assertEqual(
            sympy_interp(PythonReferenceAnalysis, {}, expr, missing_handler=missing),
            (2 + 1) + (4 + 1),
        )

    @parametrize(
        "fn", UNARY_OPS + BINARY_OPS + UNARY_BOOL_OPS + BINARY_BOOL_OPS + COMPARE_OPS
    )
    def test_interp(self, fn):
        # SymPy does not implement truncation for Expressions
        if fn in ("div", "truncdiv", "minimum", "maximum", "mod"):
            return

        is_integer = None
        if fn == "pow_by_natural":
            is_integer = True

        x = sympy.Dummy("x", integer=is_integer)
        y = sympy.Dummy("y", integer=is_integer)

        vals = CONSTANTS
        if fn in {*UNARY_BOOL_OPS, *BINARY_BOOL_OPS}:
            vals = [True, False]
        elif fn in BITWISE_OPS:
            vals = vals + [True, False]
        arity = 1
        if fn in {*BINARY_OPS, *BINARY_BOOL_OPS, *COMPARE_OPS}:
            arity = 2
        symbols = [x]
        if arity == 2:
            symbols = [x, y]
        for args in itertools.product(vals, repeat=arity):
            if arity == 1 and not valid_unary(fn, *args):
                continue
            elif arity == 2 and not valid_binary(fn, *args):
                continue
            with self.subTest(args=args):
                sargs = [sympy.sympify(a) for a in args]
                sympy_expr = getattr(ReferenceAnalysis, fn)(*symbols)
                ref_r = getattr(ReferenceAnalysis, fn)(*sargs)
                # Yes, I know this is a long-winded way of saying xreplace; the
                # point is to test sympy_interp
                r = sympy_interp(
                    ReferenceAnalysis, dict(zip(symbols, sargs)), sympy_expr
                )
                self.assertEqual(ref_r, r)

    @parametrize(
        "fn", UNARY_OPS + BINARY_OPS + UNARY_BOOL_OPS + BINARY_BOOL_OPS + COMPARE_OPS
    )
    def test_python_interp_fx(self, fn):
        # These never show up from symbolic_shapes
        if fn in ("log", "exp"):
            return

        # Sympy does not support truncation on symbolic shapes
        if fn in ("truncdiv", "mod"):
            return

        vals = CONSTANTS
        if fn in {*UNARY_BOOL_OPS, *BINARY_BOOL_OPS}:
            vals = [True, False]
        elif fn in BITWISE_OPS:
            vals = vals + [True, False]

        arity = 1
        if fn in {*BINARY_OPS, *BINARY_BOOL_OPS, *COMPARE_OPS}:
            arity = 2

        is_integer = None
        if fn == "pow_by_natural":
            is_integer = True

        x = sympy.Dummy("x", integer=is_integer)
        y = sympy.Dummy("y", integer=is_integer)

        symbols = [x]
        if arity == 2:
            symbols = [x, y]

        for args in itertools.product(vals, repeat=arity):
            if arity == 1 and not valid_unary(fn, *args):
                continue
            elif arity == 2 and not valid_binary(fn, *args):
                continue
            if fn == "truncdiv" and args[1] == 0:
                continue
            elif fn in ("pow", "pow_by_natural") and (args[0] == 0 and args[1] <= 0):
                continue
            elif fn == "floordiv" and args[1] == 0:
                continue
            with self.subTest(args=args):
                # Workaround mpf from symbol error
                if fn == "minimum":
                    sympy_expr = sympy.Min(x, y)
                elif fn == "maximum":
                    sympy_expr = sympy.Max(x, y)
                else:
                    sympy_expr = getattr(ReferenceAnalysis, fn)(*symbols)

                if arity == 1:

                    def trace_f(px):
                        return sympy_interp(
                            PythonReferenceAnalysis, {x: px}, sympy_expr
                        )

                else:

                    def trace_f(px, py):
                        return sympy_interp(
                            PythonReferenceAnalysis, {x: px, y: py}, sympy_expr
                        )

                gm = fx.symbolic_trace(trace_f)

                self.assertEqual(
                    sympy_interp(
                        PythonReferenceAnalysis, dict(zip(symbols, args)), sympy_expr
                    ),
                    gm(*args),
                )

    def test_python_interp_fx_int_truediv(self):
        x = sympy.Symbol("x", integer=True)
        y = sympy.Symbol("y", integer=True)
        expr = IntTrueDiv(x, y)

        def trace_f(px, py):
            return sympy_interp(PythonReferenceAnalysis, {x: px, y: py}, expr)

        gm = fx.symbolic_trace(trace_f)
        self.assertEqual(gm(7, 2), 3.5)

    def test_python_interp_trunc_to_int_on_graph_appending_proxy(self):
        x = sympy.Symbol("x", integer=True)
        expr = TruncToInt(sympy.Float(0.6) * ToFloat(x))
        for analysis in (PythonReferenceAnalysis, OptimizedPythonReferenceAnalysis):
            with self.subTest(analysis=analysis.__name__):
                graph = fx.Graph()
                tracer = fx.proxy.GraphAppendingTracer(graph)
                px = fx.Proxy(graph.placeholder("x"), tracer)
                graph.output(sympy_interp(analysis, {x: px}, expr).node)
                gm = fx.GraphModule(torch.nn.Module(), graph)

                self.assertEqual((gm(10), gm(11), gm(-11)), (6, 6, -6))
                self.assertIsInstance(gm(11), int)


class TestSympyInterpDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR


    @parametrize(
        "fn", UNARY_OPS + BINARY_OPS + UNARY_BOOL_OPS + BINARY_BOOL_OPS + COMPARE_OPS
    )
    def test_tensor_interp(self, device, fn):
        # Skip operations not implemented or not applicable for tensors
        if fn in ("div", "truncdiv", "int_truediv", "mod", "round_decimal"):
            return

        is_integer = None
        if fn == "pow_by_natural":
            is_integer = True

        x = sympy.Symbol("x", integer=is_integer)
        y = sympy.Symbol("y", integer=is_integer)

        vals = CONSTANTS
        if fn in {*UNARY_BOOL_OPS, *BINARY_BOOL_OPS}:
            vals = [True, False]
        elif fn in BITWISE_OPS:
            vals = vals + [True, False]

        arity = 1
        if fn in {*BINARY_OPS, *BINARY_BOOL_OPS, *COMPARE_OPS}:
            arity = 2

        symbols = [x]
        if arity == 2:
            symbols = [x, y]

        for args in itertools.product(vals, repeat=arity):
            if arity == 1 and not valid_unary(fn, *args):
                continue
            elif arity == 2 and not valid_binary(fn, *args):
                continue

            with self.subTest(args=args):
                tensor_args = [
                    torch.tensor(
                        a,
                        dtype=torch.double if isinstance(a, float) else torch.int64,
                        device=device,
                    )
                    for a in args
                ]

                try:
                    tensor_fn = getattr(TensorReferenceAnalysis, fn)
                    sympy_expr = getattr(ReferenceAnalysis, fn)(*symbols)
                    direct_result = tensor_fn(*tensor_args)
                    interp_result = sympy_interp(
                        TensorReferenceAnalysis,
                        dict(zip(symbols, tensor_args)),
                        sympy_expr,
                    )

                    # Ensure both results are of the same dtype for comparison
                    if direct_result.dtype != interp_result.dtype:
                        if (
                            direct_result.dtype == torch.bool
                            or interp_result.dtype == torch.bool
                        ):
                            direct_result = direct_result.to(torch.bool)
                            interp_result = interp_result.to(torch.bool)
                        else:
                            direct_result = direct_result.to(torch.double)
                            interp_result = interp_result.to(torch.double)

                    self.assertTrue(
                        torch.allclose(
                            direct_result, interp_result, rtol=1e-5, atol=1e-8
                        ),
                        lambda msg: f"{msg}\nMismatch for {fn}{args}: direct={direct_result}, interp={interp_result}",
                    )

                    if fn in UNARY_BOOL_OPS + BINARY_BOOL_OPS + COMPARE_OPS:
                        self.assertEqual(direct_result.dtype, torch.bool)
                        self.assertEqual(interp_result.dtype, torch.bool)

                    if fn in (
                        "floor_to_int",
                        "ceil_to_int",
                        "round_to_int",
                        "trunc_to_int",
                    ):
                        self.assertEqual(direct_result.dtype, torch.int64)
                        self.assertEqual(interp_result.dtype, torch.int64)

                except NotImplementedError:
                    print(f"Operation {fn} not implemented for TensorReferenceAnalysis")
                except Exception as e:
                    self.fail(f"Unexpected error for {fn}{args}: {str(e)}")


def type_name_fn(type: type) -> str:
    return type.__name__


def parametrize_relational_types(*types):
    def wrapper(f: Callable):
        return parametrize("op", types or RELATIONAL_TYPES, name_fn=type_name_fn)(f)

    return wrapper


class TestSympySolve(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _create_integer_symbols(self) -> list[sympy.Symbol]:
        return sympy.symbols("a b c", integer=True)

    def test_give_up(self):
        from sympy import Eq, Ne

        a, b, c = self._create_integer_symbols()

        cases = [
            # Not a relational operation.
            a + b,
            # 'a' appears on both sides.
            Eq(a, a + 1),
            # 'a' doesn't appear on neither side.
            Eq(b, c + 1),
            # Result is a 'sympy.And'.
            Eq(FloorDiv(a, b), c),
            # Result is a 'sympy.Or'.
            Ne(FloorDiv(a, b), c),
            # Relational operation over booleans, not arithmetic expressions.
            Eq(Eq(a, 0, evaluate=False), Eq(b, 0, evaluate=False), evaluate=False),
        ]

        for case in cases:
            e = try_solve(case, a)
            self.assertEqual(e, None)

    @parametrize_relational_types()
    def test_noop(self, op):
        a, b, _ = self._create_integer_symbols()

        lhs, rhs = a, 42 * b
        expr = op(lhs, rhs)

        r = try_solve(expr, a)
        self.assertNotEqual(r, None)

        r_expr, r_rhs = r
        self.assertEqual(r_expr, expr)
        self.assertEqual(r_rhs, rhs)

    @parametrize_relational_types()
    def test_noop_rhs(self, op):
        a, b, _ = self._create_integer_symbols()

        lhs, rhs = 42 * b, a

        mirror = mirror_rel_op(op)
        self.assertNotEqual(mirror, None)

        expr = op(lhs, rhs)

        r = try_solve(expr, a)
        self.assertNotEqual(r, None)

        r_expr, r_rhs = r
        self.assertEqual(r_expr, mirror(rhs, lhs))
        self.assertEqual(r_rhs, lhs)

    def _test_cases(
        self,
        cases: list[tuple[sympy.Basic, sympy.Basic]],
        thing: sympy.Basic,
        op: type[sympy.Rel],
        **kwargs,
    ):
        for source, expected in cases:
            r = try_solve(source, thing, **kwargs)

            self.assertTrue(
                (r is None and expected is None)
                or (r is not None and expected is not None)
            )

            if r is not None:
                r_expr, r_rhs = r
                self.assertEqual(r_rhs, expected)
                self.assertEqual(r_expr, op(thing, expected))

    def test_addition(self):
        from sympy import Eq

        a, b, c = self._create_integer_symbols()

        cases = [
            (Eq(a + b, 0), -b),
            (Eq(a + 5, b - 5), b - 10),
            (Eq(a + c * b, 1), 1 - c * b),
        ]

        self._test_cases(cases, a, Eq)

    @parametrize_relational_types(sympy.Eq, sympy.Ne)
    def test_multiplication_division(self, op):
        a, b, c = self._create_integer_symbols()
        pos = sympy.Symbol("pos", integer=True, positive=True)

        cases = [
            (op(a * b, 1), 1 / b),
            (op(a * 5, b - 5), (b - 5) / 5),
            (op(a * pos, c), c / pos),
            # 'b' may be zero, and then the relation doesn't depend on 'a'.
            (op(a * b, c), None),
            (op(a * b + b, 0), None),
        ]

        self._test_cases(cases, a, op)

    @parametrize_relational_types(*INEQUALITY_TYPES)
    def test_multiplication_division_inequality(self, op):
        a, b, _ = self._create_integer_symbols()
        intneg = sympy.Symbol("neg", integer=True, negative=True)
        intpos = sympy.Symbol("pos", integer=True, positive=True)
        intnonneg = sympy.Symbol("nonneg", integer=True, nonnegative=True)

        cases = [
            # Divide/multiply both sides by positive number.
            (op(a * intpos, 1), 1 / intpos),
            (op(a / (5 * intpos), 1), 5 * intpos),
            (op(a * 5, b - 5), (b - 5) / 5),
            # 'b' is not strictly positive nor negative, so we can't
            # divide/multiply both sides by 'b'.
            (op(a * b, 1), None),
            (op(a / b, 1), None),
            (op(a * b * intpos, 1), None),
            # 'nonneg' may be zero, and then the relation doesn't depend on 'a'.
            (op(a * intnonneg, 1), None),
        ]

        mirror_cases = [
            # Divide/multiply both sides by negative number.
            (op(a * intneg, 1), 1 / intneg),
            (op(a / (5 * intneg), 1), 5 * intneg),
            (op(a * -5, b - 5), -(b - 5) / 5),
        ]
        mirror_op = mirror_rel_op(op)
        if mirror_op is None:
            raise AssertionError("mirror_op should not be None")

        self._test_cases(cases, a, op)
        self._test_cases(mirror_cases, a, mirror_op)

    @parametrize_relational_types()
    def test_multiplication_division_with_bounds(self, op):
        a, b, c = self._create_integer_symbols()

        def bounds(expr):
            return bound_sympy(expr, {b: ValueRanges(1, 5)})

        cases = [
            # 'b' is positive by its range.
            (op(a * b, c), c / b),
            # 'b - 1' may be zero.
            (op(a * (b - 1), c), None),
        ]
        mirror_cases = [
            # '-b' is negative by its range.
            (op(a * -b, c), -c / b),
        ]

        self._test_cases(cases, a, op, bounds=bounds)
        self._test_cases(mirror_cases, a, mirror_rel_op(op), bounds=bounds)

    @parametrize_relational_types()
    def test_floordiv(self, op):
        from sympy import Eq, Ge, Gt, Le, Lt, Ne

        a, b, c = sympy.symbols("a b c")
        pos = sympy.Symbol("pos", positive=True)
        integer = sympy.Symbol("integer", integer=True)

        # (Eq(FloorDiv(a, pos), integer), And(Ge(a, integer * pos), Lt(a, (integer + 1) * pos))),
        # (Eq(FloorDiv(a + 5, pos), integer), And(Ge(a, integer * pos), Lt(a, (integer + 1) * pos))),
        # (Ne(FloorDiv(a, pos), integer), Or(Lt(a, integer * pos), Ge(a, (integer + 1) * pos))),

        special_case = {
            # 'FloorDiv' turns into 'And', which can't be simplified any further.
            Eq: (Eq(FloorDiv(a, pos), integer), None),
            # 'FloorDiv' turns into 'Or', which can't be simplified any further.
            Ne: (Ne(FloorDiv(a, pos), integer), None),
            Gt: (Gt(FloorDiv(a, pos), integer), (integer + 1) * pos),
            Ge: (Ge(FloorDiv(a, pos), integer), integer * pos),
            Lt: (Lt(FloorDiv(a, pos), integer), integer * pos),
            Le: (Le(FloorDiv(a, pos), integer), (integer + 1) * pos),
        }[op]

        cases: list[tuple[sympy.Basic, sympy.Basic]] = [
            # 'b' is not strictly positive
            (op(FloorDiv(a, b), integer), None),
            # 'c' is not strictly positive
            (op(FloorDiv(a, pos), c), None),
        ]

        # The result might change after 'FloorDiv' transformation.
        # Specifically:
        #   - [Ge, Gt] => Ge
        #   - [Le, Lt] => Lt
        if op in (sympy.Gt, sympy.Ge):
            r_op = sympy.Ge
        elif op in (sympy.Lt, sympy.Le):
            r_op = sympy.Lt
        else:
            r_op = op

        self._test_cases([special_case, *cases], a, r_op)
        self._test_cases(
            [(special_case[0], None), *cases], a, r_op, floordiv_inequality=False
        )

    def test_floordiv_eq_simplify(self):
        from sympy import Eq, Le, Lt

        a = sympy.Symbol("a", positive=True, integer=True)

        def check(expr, expected):
            r = try_solve(expr, a)
            self.assertNotEqual(r, None)
            r_expr, _ = r
            self.assertEqual(r_expr, expected)

        # (a + 10) // 3 == 3
        # =====================================
        # 3 * 3 <= a + 10         (always true)
        #          a + 10 < 4 * 3 (not sure)
        check(Eq(FloorDiv(a + 10, 3), 3), Lt(a, (3 + 1) * 3 - 10))

        # (a + 10) // 2 == 4
        # =====================================
        # 4 * 2 <= 10 - a         (not sure)
        #          10 - a < 5 * 2 (always true)
        check(Eq(FloorDiv(10 - a, 2), 4), Le(a, -(4 * 2 - 10)))

    @skipIf(not TEST_Z3, "Z3 not installed")
    def test_z3_proof_floordiv_eq_simplify(self):
        import z3
        from sympy import Eq, Lt

        a = sympy.Symbol("a", positive=True, integer=True)
        a_ = z3.Int("a")

        # (a + 10) // 3 == 3
        # =====================================
        # 3 * 3 <= a + 10         (always true)
        #          a + 10 < 4 * 3 (not sure)
        solver = z3.SolverFor("QF_NRA")

        # Add assertions for 'a_'.
        solver.add(a_ > 0)

        expr = Eq(FloorDiv(a + 10, 3), 3)
        r_expr, _ = try_solve(expr, a)

        # Check 'try_solve' really returns the 'expected' below.
        expected = Lt(a, (3 + 1) * 3 - 10)
        self.assertEqual(r_expr, expected)

        # Check whether there is an integer 'a_' such that the
        # equation below is satisfied.
        solver.add(
            # expr
            (z3.ToInt((a_ + 10) / 3.0) == 3)
            !=
            # expected
            (a_ < (3 + 1) * 3 - 10)
        )

        # Assert that there's no such an integer.
        # i.e. the transformation is sound.
        r = solver.check()
        self.assertEqual(r, z3.unsat)

    def test_simple_floordiv_gcd(self):
        x, y, z = sympy.symbols("x y z")

        # positive tests
        self.assertEqual(simple_floordiv_gcd(x, x), x)
        self.assertEqual(simple_floordiv_gcd(128 * x, 2304), 128)
        self.assertEqual(simple_floordiv_gcd(128 * x + 128 * y, 2304), 128)
        self.assertEqual(simple_floordiv_gcd(128 * x + 128 * y + 8192 * z, 9216), 128)
        self.assertEqual(simple_floordiv_gcd(49152 * x, 96 * x), 96 * x)
        self.assertEqual(simple_floordiv_gcd(96 * x, 96 * x), 96 * x)
        self.assertEqual(simple_floordiv_gcd(x * y, x), x)
        self.assertEqual(simple_floordiv_gcd(384 * x * y, x * y), x * y)
        self.assertEqual(simple_floordiv_gcd(256 * x * y, 8 * x), 8 * x)

        # negative tests
        self.assertEqual(simple_floordiv_gcd(x * y + x + y + 1, x + 1), 1)


class TestSympyFunctions(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_rounding_to_int_safely_canonicalizes_pytorch_integer_functions(self):
        x, y = sympy.symbols("x y")
        integer_exprs = (
            CeilToInt(x),
            FloorDiv(x, y),
            FloorToInt(x),
            TruncToInt(x),
        )

        for outer in (CeilToInt, FloorToInt, TruncToInt):
            for inner in integer_exprs:
                with self.subTest(outer=outer, inner=inner):
                    self.assertIs(outer(inner), inner)

        integer_symbol = sympy.Symbol("integer_symbol", integer=True)
        for rounding in (CeilToInt, FloorToInt, TruncToInt):
            with self.subTest(rounding=rounding):
                self.assertIs(rounding(integer_symbol), integer_symbol)

    def test_ceil_div_wide_sum(self):
        width = sympy.Add(*sympy.symbols("s0:30", integer=True, positive=True))
        with mock.patch.object(sympy, "gcd", side_effect=AssertionError):
            result = CeilDiv(width, 16)
        self.assertEqual(result, FloorDiv(width + 15, 16))
        self.assertEqual(CeilDiv(width, width), 1)

        # The visible factor of 2 doesn't make the first term even for odd s.
        s = sympy.Symbol("s", integer=True, positive=True)
        base = 2 * s * (s + sympy.S.Half) + 2 * width
        self.assertEqual(CeilDiv(base, 2).subs(s, 1), width + 2)

    def test_ceil_div_piecewise(self):
        s = sympy.Symbol("s", integer=True, positive=True)
        base = sympy.Piecewise((s, s < 10), (s + 1, True))
        expr = CeilDiv(base, 16)
        for n in (7, 9, 10, 16, 31, 40):
            self.assertEqual(expr.subs(s, n), math.ceil(base.subs(s, n) / 16))

    def test_trunc_to_int_preserves_integer_composite_canonicalization(self):
        integer_symbol = sympy.Symbol("integer_symbol", integer=True)
        addition = integer_symbol + 1
        multiplication = 2 * integer_symbol

        self.assertIs(TruncToInt(addition), addition)
        self.assertIs(TruncToInt(multiplication), multiplication)

    @parametrize("modulo", (Mod, PythonMod))
    @parametrize("rounding", (CeilToInt, FloorToInt, TruncToInt))
    def test_rounding_to_int_canonicalizes_integer_modulo(self, modulo, rounding):
        integer_symbol = sympy.Symbol("integer_symbol", integer=True)
        expr = modulo(integer_symbol, sympy.Integer(3))

        self.assertIs(expr.func, modulo)
        self.assertIs(rounding(expr), expr)

    @parametrize("modulo", (Mod, PythonMod))
    @parametrize("rounding", (CeilToInt, FloorToInt))
    def test_rounding_to_int_does_not_canonicalize_float_modulo(
        self, modulo, rounding
    ):
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        value = sympy.Float("0.7") * ToFloat(s0)
        expr = modulo(value, sympy.Float(2.0))

        self.assertIs(expr.func, modulo)
        self.assertIs(rounding(expr).func, rounding)

    def test_rounding_to_int_does_not_canonicalise_expressions_with_incorrect_assumptions(
        self,
    ):
        s14 = sympy.Symbol("s14", integer=True, positive=True)
        s37 = sympy.Symbol("s37", integer=True, positive=True)
        s46 = sympy.Symbol("s46", integer=True, positive=True)
        incorrectly_assumed_integer = sympy.Mul(
            sympy.Rational(1, 22),
            24 * s37 + 672,
            FloorDiv(s14 * s46, 2016),
        )

        self.assertEqual(
            incorrectly_assumed_integer.subs({s14: 2016, s37: 1, s46: 1}),
            sympy.Rational(348, 11),
        )
        if incorrectly_assumed_integer.is_integer is not True:
            self.skipTest("SymPy does not infer this expression to be integer-valued")

        for rounding in (CeilToInt, FloorToInt):
            with self.subTest(rounding=rounding):
                result = rounding(incorrectly_assumed_integer)
                self.assertIs(result.func, rounding)
                self.assertEqual(result.args, (incorrectly_assumed_integer,))

    def test_shift_edges(self):
        x = sympy.Symbol("x", integer=True)
        self.assertEqual(LShift(x, 0), x)
        self.assertEqual(RShift(x, 0), x)
        with self.assertRaisesRegex(ValueError, "negative shift count"):
            LShift(x, -1)
        with self.assertRaisesRegex(ValueError, "negative shift count"):
            RShift(x, -1)

    def test_pickle(self):
        x = OpaqueUnaryFn_cos(sympy.Symbol("a"))
        r = pickle.loads(pickle.dumps(x))
        self.assertEqual(x, r)

        x = BitwiseFn_bitwise_and(sympy.Symbol("a"), sympy.Symbol("b"))
        r = pickle.loads(pickle.dumps(x))
        self.assertEqual(x, r)

    def test_min_max_scaled_known_sign_term(self):
        s = sympy.Symbol("s", positive=True, integer=True)
        self.assertEqual(TorchSymMin(128 * s, 512 * s), 128 * s)
        self.assertEqual(TorchSymMax(128 * s, 512 * s), 512 * s)

        z = sympy.Symbol("z", nonpositive=True, integer=True)
        self.assertEqual(TorchSymMin(128 * z, 512 * z), 512 * z)
        self.assertEqual(TorchSymMax(128 * z, 512 * z), 128 * z)

        x = sympy.Symbol("x", integer=True)
        self.assertIsInstance(TorchSymMin(128 * x, 512 * x), TorchSymMin)
        self.assertIsInstance(TorchSymMax(128 * x, 512 * x), TorchSymMax)

    def test_gcd_cancellation_avoids_simplify(self):
        # https://github.com/pytorch/pytorch/issues/206153: sympy.simplify
        # recurses into the arguments of every nested function, so dividing out
        # the gcd with it was exponential in the nesting depth of sizes like this.
        s = sympy.Symbol("s", integer=True, positive=True)
        x = sympy.Symbol("x", integer=True, nonnegative=True)
        size = s
        for _ in range(3):
            size = 4 * CeilToInt(IntTrueDiv(size - 1, 2) + 1.0) - 1

        def fail_simplify(expr):
            raise AssertionError(f"unexpected sympy.simplify({expr})")

        sympy.core.cache.clear_cache()
        with mock.patch.object(sympy, "simplify", fail_simplify):
            self.assertEqual(FloorDiv(4 * x * size, 8 * size), FloorDiv(x, 2))
            self.assertEqual(
                ModularIndexing(4 * x * size, 8 * size, 16), ModularIndexing(x, 2, 16)
            )
            # Polynomial gcd from sympy.gcd that does not divide term by term.
            self.assertEqual(FloorDiv(s * x + x, 2 * s + 2), FloorDiv(x, 2))
            self.assertEqual(
                ModularIndexing(s * x + x, 2 * s + 2, 16), ModularIndexing(x, 2, 16)
            )
            # Factored products stay factored.
            factored = x * (s + 1)
            self.assertEqual(FloorDiv(2 * factored, 4).args, (factored, 2))
            self.assertEqual(ModularIndexing(2 * factored, 4, 16).args, (factored, 2, 16))
            # Common factors are pulled out of a sum, so the period check still
            # sees that x*(s + 1) and (s + 2)*(x + 1) are multiples of the modulus.
            self.assertEqual(ModularIndexing(s**2 * x + s * x, s, s + 1), 0)
            base = (s + 1) ** 2 * (x + 1) + (s + 1) * (x + 1)
            self.assertEqual(ModularIndexing(base, s + 1, s + 2), 0)

    def test_gcd_cancellation_padding_avoids_simplify(self):
        s, b = sympy.symbols("s b", integer=True, positive=True)

        sympy.core.cache.clear_cache()
        with mock.patch.object(sympy, "simplify", side_effect=AssertionError):
            size = FloorDiv(s, 4)
            padded_sizes = []
            for _ in range(4):
                padded = size + PythonMod(7 - PythonMod(size, 7), 7)
                padded_sizes.append(padded)
                size = FloorDiv(padded + 1, 2)

            first, last = padded_sizes[0], padded_sizes[-1]
            numel = b * last**2
            self.assertEqual(FloorDiv(96 * numel, 96 * first).args, (numel, first))
            self.assertEqual(ModularIndexing(96 * numel, 96 * first, 7).args, (numel, first, 7))

    def test_floordiv_gcd_cancellation(self):
        x, y, z = sympy.symbols("x y z", integer=True, positive=True)
        self.assertEqual(FloorDiv(6 * x * y + 3 * x, 9 * x), FloorDiv(2 * y + 1, 3))
        self.assertEqual(FloorDiv(12 * x * y * z, 8 * y * z), FloorDiv(3 * x, 2))
        self.assertEqual(FloorDiv(x * (y + 1), y + 1), x)
        self.assertEqual(FloorDiv(2 * x * (y + 1), 2 * y + 2), x)
        self.assertEqual(FloorDiv(x * (2 * y + 2), 2 * y + 2), x)
        self.assertEqual(FloorDiv(4 * x * (y + 1) * (z + 1), 2 * (y + 1) * (z + 1)), 2 * x)
        self.assertEqual(FloorDiv(x * (y + 1) + z * (y + 1), y + 1), x + z)
        self.assertEqual(FloorDiv(x * y + x + y + 1, x + 1), y + 1)
        self.assertEqual(FloorDiv(x**2 + 2 * x + 1, x + 1), x + 1)
        self.assertEqual(FloorDiv(2 * x * (y + 1), x * (y + 1)), 2)
        self.assertEqual(FloorDiv(4 * x * (y + 1), 2 * x * (y + 1)), 2)
        self.assertEqual(FloorDiv(4, x * (2 * y + 2) + 4), FloorDiv(2, x * y + x + 2))

    def test_modular_indexing_gcd_cancellation(self):
        x, y, z = sympy.symbols("x y z", integer=True, positive=True)
        self.assertEqual(ModularIndexing(2 * z * (x + 1) * (y + 1), 2 * z, 7).args, ((x + 1) * (y + 1), 1, 7))
        self.assertEqual(ModularIndexing(4 * x * (y + 1), 2 * y + 2, 5).args, (2 * x, 1, 5))
        self.assertEqual(ModularIndexing(x * (2 * y + 2), 2 * y + 2, 5).args, (x, 1, 5))
        self.assertEqual(ModularIndexing(x * y + x + y + 1, x + 1, 7).args, (y + 1, 1, 7))
        self.assertEqual(ModularIndexing(2 * x * (y + 1), x * (y + 1), 7), 2)
        self.assertEqual(ModularIndexing(x * (2 * y + 2), 4, 8).args, (x * (y + 1), 2, 8))

    def test_modular_indexing_does_not_strip_unproven_nonnegative_term(self):
        q0 = sympy.Symbol("q0", integer=True, nonnegative=True)
        n = sympy.Symbol("n", integer=True, positive=True)
        poisoned_base = n**2 + FloorDiv(-1 - q0, 2)
        expr = ModularIndexing(poisoned_base, 1, n**2)

        self.assertNotEqual(expr, ModularIndexing(-1 - q0, 2, n**2))
        for nv in range(2, 9):
            for q0v in range(4 * nv * nv):
                actual = int(expr.subs({n: nv, q0: q0v}))
                expected = (nv * nv + (-1 - q0v) // 2) % (nv * nv)
                self.assertEqual(actual, expected)
                self.assertTrue(0 <= actual < nv * nv)

    def test_modular_indexing_trunc_to_int_float_zero(self):
        # https://github.com/pytorch/pytorch/issues/203979
        from torch.utils._sympy.functions import ToFloat, TruncToInt

        c0 = sympy.Symbol("c0", integer=True, nonnegative=True)
        s = sympy.Symbol("s", integer=True, positive=True)
        r = TruncToInt(ToFloat(s))
        expr = ModularIndexing(Identity(c0), r + 1, r)

        const_part = expr.subs({c0: 0, s: 0})
        self.assertFalse(const_part.atoms(sympy.Float))
        for sv in range(1, 5):
            for c0v in range(20):
                actual = int(expr.subs({s: sv, c0: c0v}).expand(identity=True))
                self.assertEqual(actual, (c0v // (sv + 1)) % sv)

        self.assertIs(TruncToInt(sympy.Float(0.0)), sympy.S.Zero)
        self.assertEqual(TruncToInt(sympy.Integer(2**60 + 1)), 2**60 + 1)

    def test_rounding_to_int_large_rational(self):
        n = 2**58
        below = sympy.Rational(sys.maxsize - 1, 32)
        above = sympy.Rational(sys.maxsize + 3, 32)
        half = sympy.Rational(2**55 + 3, 2)
        cases = [
            (FloorToInt, below, n - 1),
            (FloorToInt, -above, -n - 1),
            (CeilToInt, above, n + 1),
            (CeilToInt, -below, -n + 1),
            (TruncToInt, below, n - 1),
            (TruncToInt, -below, -n + 1),
            (RoundToInt, half, 2**54 + 2),
            (RoundToInt, -half, -(2**54) - 2),
        ]
        for fn, arg, expected in cases:
            self.assertEqual(fn(arg), expected, msg=f"{fn.__name__}({arg})")


class TestSingletonInt(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_basic(self):
        j1 = SingletonInt(1, coeff=1)
        j1_copy = SingletonInt(1, coeff=1)
        j2 = SingletonInt(2, coeff=1)
        j1x2 = SingletonInt(1, coeff=2)

        def test_eq(a, b, expected):
            self.assertEqual(sympy.Eq(a, b), expected)
            self.assertEqual(sympy.Ne(b, a), not expected)

        # eq, ne
        test_eq(j1, j1, True)
        test_eq(j1, j1_copy, True)
        test_eq(j1, j2, False)
        test_eq(j1, j1x2, False)
        test_eq(j1, sympy.Integer(1), False)
        test_eq(j1, sympy.Integer(3), False)

        def test_ineq(a, b, expected, *, strict=True):
            greater = (sympy.Gt, is_gt) if strict else (sympy.Ge, is_ge)
            less = (sympy.Lt, is_lt) if strict else (sympy.Le, is_le)

            if isinstance(expected, bool):
                # expected is always True
                for fn in greater:
                    self.assertEqual(fn(a, b), expected)
                    self.assertEqual(fn(b, a), not expected)
                for fn in less:
                    self.assertEqual(fn(b, a), expected)
                    self.assertEqual(fn(a, b), not expected)
            else:
                for fn in greater:
                    with self.assertRaisesRegex(ValueError, expected):
                        fn(a, b)
                for fn in less:
                    with self.assertRaisesRegex(ValueError, expected):
                        fn(b, a)

        # ge, le, gt, lt
        for strict in (True, False):
            _test_ineq = functools.partial(test_ineq, strict=strict)
            _test_ineq(j1, sympy.Integer(0), True)
            _test_ineq(j1, sympy.Integer(3), "indeterminate")
            _test_ineq(j1, j2, "indeterminate")
            _test_ineq(j1x2, j1, True)

        # Special cases for ge, le, gt, lt:
        for ge in (sympy.Ge, is_ge):
            self.assertTrue(ge(j1, j1))
            self.assertTrue(ge(j1, sympy.Integer(2)))
            with self.assertRaisesRegex(ValueError, "indeterminate"):
                ge(sympy.Integer(2), j1)
        for le in (sympy.Le, is_le):
            self.assertTrue(le(j1, j1))
            self.assertTrue(le(sympy.Integer(2), j1))
            with self.assertRaisesRegex(ValueError, "indeterminate"):
                le(j1, sympy.Integer(2))

        for gt in (sympy.Gt, is_gt):
            self.assertFalse(gt(j1, j1))
            self.assertFalse(gt(sympy.Integer(2), j1))
            # it is only known to be that j1 >= 2, j1 > 2 is indeterminate
            with self.assertRaisesRegex(ValueError, "indeterminate"):
                gt(j1, sympy.Integer(2))

        for lt in (sympy.Lt, is_lt):
            self.assertFalse(lt(j1, j1))
            self.assertFalse(lt(j1, sympy.Integer(2)))
            with self.assertRaisesRegex(ValueError, "indeterminate"):
                lt(sympy.Integer(2), j1)

        # mul
        self.assertEqual(j1 * 2, j1x2)
        # Unfortunately, this doesn't not automatically simplify to 2*j1
        # since sympy.Mul doesn't trigger __mul__ unlike the above.
        self.assertIsInstance(sympy.Mul(j1, 2), sympy.core.mul.Mul)

        with self.assertRaisesRegex(ValueError, "cannot be multiplied"):
            j1 * j2

        self.assertEqual(j1.free_symbols, set())

class TestIdentity(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_expand_identity(self):
        """
        Test removing an identity via expansion.
        """
        x = sympy.Symbol("x")
        arg = x + sympy.S.One
        expr = Identity(arg)
        expanded = expr.expand(identity=True)
        self.assertEqual(expanded.count(Identity), 0)
        self.assertEqual(expanded, arg)

    def test_cast_identity_int(self):
        num = 1
        expr = Identity(num, evaluate=False)
        self.assertEqual(num, int(expr))

    def test_cast_identity_float(self):
        num = 1.1
        expr = Identity(num, evaluate=False)
        self.assertEqual(num, float(expr))

    def test_cast_identity_illegal(self):
        sym = Identity(sympy.Symbol("x"))
        self.assertRaises(TypeError, int, sym)
        self.assertRaises(TypeError, float, sym)

        tup = (0, 1, 2)
        tup_I = Identity(tup)
        self.assertRaises(TypeError, int, tup_I)
        self.assertRaises(TypeError, float, tup_I)

class TestTypedExpr(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_typed_expr(self):
        I = Identity(1, evaluate=False)
        typed_I = TypedExpr(I, torch.int32)
        self.assertEqual(typed_I.expr, 1)


class TestCCodePrinting(TestCase):
    """Test _ccode methods on sympy function classes."""

    hw_classification = HardwareClassification.GENERIC

    def test_floor_to_int_ccode(self):
        from torch.utils._sympy.functions import FloorToInt

        x = sympy.Symbol("x")
        expr = FloorToInt(x)
        self.assertEqual(sympy.ccode(expr), "(int64_t)(floor(x))")

    def test_floor_to_int_ccode_compound(self):
        from torch.utils._sympy.functions import FloorToInt

        x, y = sympy.symbols("x y")
        expr = FloorToInt(x + y)
        self.assertEqual(sympy.ccode(expr), "(int64_t)(floor(x + y))")

    def test_ceil_to_int_ccode(self):
        from torch.utils._sympy.functions import CeilToInt

        x = sympy.Symbol("x")
        expr = CeilToInt(x)
        self.assertEqual(sympy.ccode(expr), "(int64_t)(ceil(x))")

    def test_trunc_to_int_ccode(self):
        from torch.utils._sympy.functions import TruncToInt

        x = sympy.Symbol("x")
        expr = TruncToInt(x)
        self.assertEqual(sympy.ccode(expr), "(int64_t)(trunc(x))")

    def test_to_float_ccode(self):
        from torch.utils._sympy.functions import ToFloat

        x = sympy.Symbol("x", integer=True)
        expr = ToFloat(x)
        self.assertEqual(sympy.ccode(expr), "(double)(x)")

    def test_ccode_in_compound_expr(self):
        from torch.utils._sympy.functions import FloorToInt, ToFloat

        x = sympy.Symbol("x")
        expr = FloorToInt(ToFloat(x) + 1)
        result = sympy.ccode(expr)
        self.assertIn("int64_t", result)
        self.assertIn("floor", result)
        self.assertIn("double", result)


instantiate_parametrized_tests(TestValueRanges)
instantiate_parametrized_tests(TestSympyInterp)
instantiate_device_type_tests(TestSympyInterpDevice, globals(), allow_xpu=True)
instantiate_parametrized_tests(TestSympySolve)
instantiate_parametrized_tests(TestSympyFunctions)


if __name__ == "__main__":
    run_tests()
