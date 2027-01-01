# Owner(s): ["module: dynamo"]
import cmath
import math
import sys
import unittest

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import same
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class FunctionMathTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("name, expected", (("ceil", 42), ("floor", 7), ("trunc", 3)))
    def test_math_ceil_floor_trunc_custom_object(self, name, expected):
        class C:
            def __ceil__(self):
                return 42

            def __floor__(self):
                return 7

            def __trunc__(self):
                return 3

        fn = getattr(math, name)

        @torch.compile(backend="eager", fullgraph=True)
        def func(x):
            return x + fn(C())

        x = torch.rand(10)
        self.assertEqual(func(x), x + expected)

    @parametrize("name", ("ceil", "floor", "trunc"))
    def test_math_ceil_floor_trunc_special_lookup(self, name):
        class C:
            def __ceil__(self):
                return 42

            __floor__ = __trunc__ = __ceil__

        obj = C()
        obj.__ceil__ = obj.__floor__ = obj.__trunc__ = lambda: 99
        fn = getattr(math, name)

        @torch.compile(backend="eager", fullgraph=True)
        def func(x):
            return x + fn(obj)

        x = torch.rand(10)
        self.assertEqual(func(x), x + 42)

    def test_math_ceil_floor_float_fallback(self):
        class FloatLike:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                return self.value

        @torch.compile(backend="eager", fullgraph=True)
        def func(x):
            return x + math.ceil(FloatLike(42.5)) + math.floor(FloatLike(41.9))

        x = torch.rand(10)
        self.assertEqual(func(x), x + 43 + 41)

    @parametrize("name", ("ceil", "floor"))
    @parametrize("value", (42, 2**53 + 1))
    def test_math_ceil_floor_index_fallback(self, name, value):
        class IndexLike:
            def __index__(self):
                return value

        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(IndexLike())

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("ceil", "floor"))
    @parametrize("base", (int, float))
    def test_math_ceil_floor_conversion_subclass(self, name, base):
        class Number(base):
            def __float__(self):
                return 99.5

            def __ceil__(self):
                return 99

            __floor__ = __ceil__

        value = Number(42.5 if base is float else 42)

        class FloatLike:
            def __float__(self):
                return value

        class IndexLike:
            def __index__(self):
                return value

        obj = FloatLike() if base is float else IndexLike()
        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(obj)

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        with self.assertWarns(DeprecationWarning):
            expected = func(x)
        self.assertEqual(opt(x), expected)

    @parametrize("name", ("ceil", "floor"))
    @parametrize("protocol", ("float", "index"))
    def test_math_ceil_floor_symbolic_fallback(self, name, protocol):
        class FloatLike:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                return self.value / 2

        class IndexLike:
            def __init__(self, value):
                self.value = value

            def __index__(self):
                return self.value

        cls = FloatLike if protocol == "float" else IndexLike
        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(cls(x.shape[0]))

        x = torch.rand(7)
        opt = torch.compile(func, backend="eager", fullgraph=True, dynamic=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("ceil", "floor"))
    @parametrize(
        "protocol,value,error",
        (
            ("float", 1, TypeError),
            ("float", float("inf"), OverflowError),
            ("float", float("nan"), ValueError),
            ("index", 1.5, TypeError),
            ("index", 10**400, OverflowError),
        ),
    )
    # Unspecialized, 10**400 hits sym_float: RuntimeError, not OverflowError.
    @torch._dynamo.config.patch(specialize_int=True)
    def test_math_ceil_floor_invalid_conversion(self, name, protocol, value, error):
        class FloatLike:
            def __float__(self):
                return value

        class IndexLike:
            def __index__(self):
                return value

        obj = FloatLike() if protocol == "float" else IndexLike()
        fn = getattr(math, name)

        def func(x):
            try:
                fn(obj)
            except error as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("ceil", "floor"))
    @parametrize("base", (object, str))
    def test_math_ceil_floor_non_numeric(self, name, base):
        class C(base):
            pass

        obj = C("2.5") if base is str else C()
        fn = getattr(math, name)

        def func(x):
            try:
                fn(obj)
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("ceil", "floor", "trunc"))
    @parametrize("call", ("extra", "keyword", "both"))
    def test_math_ceil_floor_trunc_invalid_arguments(self, name, call):
        class C:
            def __ceil__(self):
                raise AssertionError("special method must not be called")

            __floor__ = __trunc__ = __ceil__

        fn = getattr(math, name)

        def func(x):
            try:
                if call == "keyword":
                    fn(x=C())
                elif call == "both":
                    fn(C(), 0, x=C())
                else:
                    fn(C(), 0)
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    def test_math_integer_functions_constant_fold(self):
        def func(x):
            ints = math.gcd(12, 18), math.lcm(4, 6), math.isqrt(17)
            return x + 1, ints, math.comb(5, 2), math.perm(5, 2), math.factorial(5)

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("gcd", "lcm"))
    def test_math_gcd_lcm_index_objects(self, name):
        class IndexLike:
            def __init__(self, value):
                self.value = value

            def __index__(self):
                return self.value

        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(IndexLike(12), 18), fn(IndexLike(4), IndexLike(6), 10)

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    def test_math_ceil_floor_trunc_unchanged(self):
        @torch.compile(backend="eager", fullgraph=True)
        def constant(x):
            return x + math.ceil(2.3) + math.floor(-2.3) + math.trunc(-2.3)

        x = torch.rand(10)
        self.assertEqual(constant(x), x + 3 - 3 - 2)

        @torch.compile(backend="eager", fullgraph=True, dynamic=True)
        def symbolic(t):
            return t.new_zeros(math.ceil(t.shape[0] / 2))

        self.assertEqual(symbolic(torch.ones(7)).shape[0], 4)
        self.assertEqual(symbolic(torch.ones(9)).shape[0], 5)

    @parametrize("name", ("atan2", "copysign", "remainder"))
    def test_math_two_doubles_custom_object(self, name):
        class FloatLike:
            def __float__(self):
                return 2.5

        class IndexLike:
            def __index__(self):
                return 3

        class FloatSubclass(float):
            pass

        fn = getattr(math, name)
        sub_arg = FloatSubclass(1.5)

        def func(x):
            sub = fn(sub_arg, 2.0)
            return x + 1, fn(FloatLike(), 1.0), fn(1.0, IndexLike()), sub

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("atan2", "copysign", "remainder"))
    def test_math_two_doubles_conversion_order(self, name):
        class FloatLike:
            def __float__(self):
                self.converted = True
                return 2.5

        fn = getattr(math, name)

        def func(x, obj):
            try:
                fn("not a number", obj)
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        eager_obj, opt_obj = FloatLike(), FloatLike()
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x, opt_obj), func(x, eager_obj))
        self.assertFalse(hasattr(eager_obj, "converted"))
        self.assertFalse(hasattr(opt_obj, "converted"))

    @parametrize("name", ("atan2", "copysign", "remainder"))
    @parametrize("call", ("non_numeric", "one_arg", "three_args", "keyword"))
    def test_math_two_doubles_invalid_arguments(self, name, call):
        class Bad:
            pass

        class C:
            def __float__(self):
                raise AssertionError("__float__ must not be called")

        fn = getattr(math, name)

        def func(x):
            try:
                if call == "non_numeric":
                    fn(Bad(), C())
                elif call == "one_arg":
                    fn(C())
                elif call == "three_args":
                    fn(C(), 1.0, 2.0)
                else:
                    fn(C(), y=1.0)
            except TypeError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @parametrize("name", ("atan2", "copysign", "remainder"))
    def test_math_two_doubles_symbolic(self, name):
        class FloatLike:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                return self.value / 2

        fn = getattr(math, name)

        def func(x):
            return x + 1, fn(FloatLike(x.shape[0]), 2.0)

        opt = torch.compile(func, backend="eager", fullgraph=True, dynamic=True)
        for size in (7, 9, 11):
            x = torch.rand(size)
            self.assertEqual(opt(x), func(x))

    def test_math_remainder_domain_error(self):
        class FloatLike:
            def __float__(self):
                return 1.0

        def func(x):
            try:
                math.remainder(FloatLike(), 0.0)
            except ValueError as exc:
                return x + 1, str(exc)
            return x - 1, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    def test_math_radians(self):
        def func(x, a):
            return x + math.radians(a)

        cnt = torch._dynamo.testing.CompileCounter()
        cfunc = torch._dynamo.optimize_assert(cnt)(func)

        if cnt.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt.frame_count}")
        x = torch.rand(10)
        expected = func(x, 12)
        output = cfunc(x, 12)
        self.assertTrue(same(output, expected))
        if cnt.frame_count != 1:
            raise AssertionError(f"Expected frame_count 1, got {cnt.frame_count}")

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    def test_math_sumprod_non_constant(self):
        class Seq:
            def __init__(self, n):
                self.i = 0
                self.n = n

            def __iter__(self):
                return self

            def __next__(self):
                if self.i == self.n:
                    raise StopIteration
                self.i += 1
                return self.i

        class Num:
            def __init__(self, v):
                self.v = v

            def __mul__(self, other):
                return Num(self.v * other.v)

            def __add__(self, other):
                return Num(self.v + other.v)

            def __radd__(self, other):
                return Num(other + self.v)

            def __eq__(self, other):
                return isinstance(other, Num) and self.v == other.v

        def func(x):
            nums = [Num(1), Num(2)]
            return (
                x + 1,
                math.sumprod(nums, nums),
                math.sumprod((i for i in range(4)), [1, 2, 3, 4]),
                math.sumprod(Seq(3), Seq(3)),
            )

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    def test_math_sumprod_float_iterables(self):
        # Plain float summation gives 0.0 here; CPython's sumprod gives 1.0.
        vals = [1e20, 1.0, -1e20]

        def func(x):
            return (
                x + 1,
                math.sumprod((v for v in vals), [1.0, 1.0, 1.0]),
                math.sumprod(iter(vals), (1, 1, 1)),
                math.sumprod(map(float, vals), iter([1.0, 1.0, 1.0])),
                math.sumprod([0.1] * 10, (v for v in [0.1] * 10)),
            )

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        expected = func(x)
        actual = opt(x)
        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1:], expected[1:], atol=0, rtol=0)

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    def test_math_sumprod_tensor_elements(self):
        def func(x):
            return math.sumprod([x.sum(), x.mean()], (v for v in [2.0, 3.0]))

        cnt = torch._dynamo.testing.CompileCounter()
        opt = torch.compile(func, backend=cnt, fullgraph=True)
        x = torch.rand(10)
        self.assertEqual(opt(x), func(x))
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    def test_math_sumprod_mixed_constant_and_tensor(self):
        # Documented divergence, same as the sum polyfill in polyfills/builtins.py:
        # a list with any non-constant element is accumulated plainly, so the
        # float constants lose CPython's extended precision (eager gives 1.0 for
        # them, compiled gives 0.0).
        def func(x):
            return math.sumprod([1e20, 1.0, -1e20, x.sum()], [1, 1, 1, 1])

        cnt = torch._dynamo.testing.CompileCounter()
        opt = torch.compile(func, backend=cnt, fullgraph=True)
        x = torch.rand(10)
        self.assertEqual(func(x), x.sum() + 1.0)
        self.assertEqual(opt(x), x.sum())
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(
        sys.version_info < (3, 12), "math.sumprod introduced in python 3.12"
    )
    @parametrize("call", ("uneven", "raising_mul", "keyword"))
    def test_math_sumprod_errors(self, call):
        class BadMul:
            def __mul__(self, other):
                raise RuntimeError("bad mul")

        def func(x):
            try:
                if call == "uneven":
                    math.sumprod((i for i in range(3)), [1, 2])
                elif call == "raising_mul":
                    math.sumprod([BadMul()], [1])
                else:
                    math.sumprod(p=(i for i in range(3)), q=[1, 2, 3])
            except (ValueError, RuntimeError, TypeError) as exc:
                return x + 1, type(exc), str(exc)
            return x - 1, None, "no exception"

        x = torch.rand(10)
        opt = torch.compile(func, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), func(x))

    @unittest.skipIf(sys.version_info < (3, 13), "math.fma introduced in python 3.13")
    def test_math_fma(self):
        def fma_func(a, b, c):
            return math.fma(a, b, c)

        # Test with scalar constants (constant folding path)
        cnt = torch._dynamo.testing.CompileCounter()
        cfma_scalars = torch._dynamo.optimize_assert(cnt)(fma_func)

        if cnt.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt.frame_count}")
        expected = fma_func(2.0, 3.0, 4.0)
        output = cfma_scalars(2.0, 3.0, 4.0)
        self.assertEqual(output, expected)
        if cnt.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt.frame_count}")

        # Test with tensors (Inductor path)
        cnt2 = torch._dynamo.testing.CompileCounter()
        cfma_tensors = torch._dynamo.optimize_assert(cnt2)(fma_func)

        if cnt2.frame_count != 0:
            raise AssertionError(f"Expected frame_count 0, got {cnt2.frame_count}")
        x = torch.tensor(2.0)
        y = torch.tensor(3.0)
        z = torch.tensor(4.0)
        expected_tensors = x * y + z
        output_tensors = cfma_tensors(x, y, z)
        torch.testing.assert_close(output_tensors, expected_tensors)
        if cnt2.frame_count != 1:
            raise AssertionError(f"Expected frame_count 1, got {cnt2.frame_count}")

    @parametrize(
        "name",
        (
            "acos",
            "acosh",
            "asin",
            "asinh",
            "atan",
            "atanh",
            "cos",
            "cosh",
            "exp",
            "isclose",
            "isfinite",
            "isinf",
            "isnan",
            "log",
            "log10",
            "phase",
            "polar",
            "rect",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
        ),
        name_fn=lambda name: name,
    )
    def test_cmath_constant_fold(self, name):
        args = {
            "acos": (0.3 + 0.4j,),
            "acosh": (0.3 + 0.4j,),
            "asin": (0.3 + 0.4j,),
            "asinh": (0.3 + 0.4j,),
            "atan": (0.3 + 0.4j,),
            "atanh": (0.3 + 0.4j,),
            "cos": (0.3 + 0.4j,),
            "cosh": (0.3 + 0.4j,),
            "exp": (0.3 + 0.4j,),
            "isclose": (0.3 + 0.4j, 0.3 + 0.4j),
            "isfinite": (0.3 + 0.4j,),
            "isinf": (0.3 + 0.4j,),
            "isnan": (0.3 + 0.4j,),
            "log": (0.3 + 0.4j,),
            "log10": (0.3 + 0.4j,),
            "phase": (0.3 + 0.4j,),
            "polar": (0.3 + 0.4j,),
            "rect": (1.0, 0.5),
            "sin": (0.3 + 0.4j,),
            "sinh": (0.3 + 0.4j,),
            "sqrt": (0.3 + 0.4j,),
            "tan": (0.3 + 0.4j,),
            "tanh": (0.3 + 0.4j,),
        }[name]
        fn = getattr(cmath, name)

        def call():
            return fn(*args)

        torch._dynamo.reset()
        cnt = torch._dynamo.testing.CompileCounter()
        opt_call = torch._dynamo.optimize_assert(cnt)(call)
        expected = fn(*args)
        actual = opt_call()
        self.assertEqual(actual, expected)
        self.assertEqual(cnt.frame_count, 0)

    def test_pow_int(self):
        def fn(a, b):
            return torch.pow(a, b)

        x = torch.ones(2, 2)
        opt_fn = torch.compile(fullgraph=True, backend="eager", dynamic=True)(fn)
        self.assertEqual(opt_fn(x, 2), fn(x, 2))

    def test_round_symint_negative_ndigits(self):
        # https://github.com/pytorch/pytorch/issues/198064
        def fn(x):
            n = x.shape[0]
            return x.new_full((round(n, -1),), round(n * 5, -1)), round(n, -2)

        cnt = CompileCounterWithBackend("inductor")
        opt_fn = torch.compile(fn, backend=cnt, dynamic=True, fullgraph=True)
        for n in (14, 15, 16, 25, 35, 105):
            x = torch.ones(n)
            self.assertEqual(opt_fn(x), fn(x))
        # The rounding is traced symbolically: no recompilation across sizes.
        self.assertEqual(cnt.frame_count, 1)

    def test_round_without_dunder_round_type_error(self):
        class NoRound:
            pass

        class InstanceRound:
            def __init__(self):
                self.__round__ = lambda: 5

        class Shadowed:
            def __init__(self):
                self.__round__ = lambda: 2

            def __round__(self):
                return 1

        class RoundNone:
            __round__ = None

        cases = {
            "str": lambda: round("abc"),
            "object": lambda: round(NoRound()),
            "instance_attr": lambda: round(InstanceRound()),
            "ndigits": lambda: round([1], 2),
            "shadowed": lambda: round(Shadowed()),
            "none": lambda: round(RoundNone()),
        }
        for name, case in cases.items():

            def fn(x, case=case):
                try:
                    return case()
                except TypeError as e:
                    return str(e)

            with self.subTest(name):
                opt = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(opt(torch.zeros(1)), fn(None))

    def test_round(self):
        def fn(t):
            return t + round(1.00002000011, 7)

        t = torch.randn(2)
        e = fn(t)
        g = torch.compile(fn, backend="eager", fullgraph=True)(t)
        self.assertEqual(e, g)


instantiate_parametrized_tests(FunctionMathTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
