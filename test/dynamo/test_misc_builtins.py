# Owner(s): ["module: dynamo"]
import itertools
import operator
import types

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import ifdynstaticdefault
from torch.testing import make_tensor
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)


class BuiltinTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_builtin_abs(self):
        def fn(x, y):
            return abs(x) + abs(y)

        sample = torch.randn(10, 10)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        for sample in [
            (torch.randn(10, 10), torch.randn(10, 10)),
            (-10, make_tensor(10, dtype=torch.int64, device="cpu")),
            (-0.1, torch.randn(10)),
        ]:
            expect = fn(*sample)
            actual = opt_fn(*sample)
            self.assertEqual(expect, actual)

    def test_builtin_eval_constant_expr(self):
        def fn(x):
            values = eval("{'scale': 2, 'offset': (3, 4)}")
            return x * values["scale"] + eval(" 1+1\n") + eval("1/2")

        x = torch.randn(4)
        cnt = CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 1)

    def test_builtin_eval_rejects_non_constant_expr(self):
        def fn(x):
            return x + eval("len([1])")

        with self.assertRaisesRegex(Unsupported, "Failed to trace builtin operator"):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))

    def test_builtin_eval_propagates_syntax_error(self):
        def fn(x):
            try:
                eval("1+")
            except SyntaxError:
                return x + 1
            return x - 1

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    def test_min_max_over_iterable(self):
        def get_test_fn(func):
            def _fn(a, b, func=func):
                # try all of list, iterator, tuple, vararg.
                lst = [a.shape[0] + 1, 8, a.shape[0]]
                x = func(lst)
                y = func(iter(lst))
                z = func(tuple(lst))
                w = func(*lst)
                return a + (x + y + z + w)

            return _fn

        torch._dynamo.testing.standard_test(
            self,
            get_test_fn(func=min),
            2,
            expected_ops=1,
            expected_ops_dynamic=ifdynstaticdefault(1, 7),
        )
        torch._dynamo.testing.standard_test(
            self,
            get_test_fn(func=max),
            2,
            expected_ops=1,
            expected_ops_dynamic=ifdynstaticdefault(1, 7),
        )

    def test_min_max_tuple_const(self):
        # min/max on tuple constants should use ConstantVariable.create
        # to properly handle the tuple return type
        def fn():
            a = min((1, 2), (3, 4))
            b = max((1, 2), (3, 4))
            return a, b

        opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        result = opt_fn()
        self.assertEqual(result, ((1, 2), (3, 4)))

    def test_min_max_key_and_default(self):
        # Items are non-constant (tensors), so the fully-constant fold path is
        # skipped; the key maps each to a compile-time-constant (ndim), which is
        # what the key comparison requires. Comparison is on key(item) but the
        # original tensor is returned.
        def fn(x, y, z):
            tensors = [x, y, z]
            return (
                max(tensors, key=lambda t: t.ndim).sum(),
                min(tensors, key=lambda t: t.ndim).sum(),
                max(tensors, key=lambda t: t.ndim, default=x).sum(),
                max([], default=y).sum(),
                min([x + 1], default=z).sum(),
                max(x, z, key=lambda t: t.ndim).sum(),
                min(x, z, key=lambda t: t.ndim).sum(),
            )

        cnt = CompileCounter()
        opt = torch.compile(fn, backend=cnt, fullgraph=True)
        x, y, z = torch.randn(2), torch.randn(2, 2), torch.randn(2, 2, 2)
        self.assertEqual(opt(x, y, z), fn(x, y, z))
        self.assertEqual(cnt.frame_count, 1)

    def test_min_max_key_none(self):
        # key=None behaves like no key argument at all.
        def fn(x):
            return x + max([4, 1, 7], key=None) + min([4, 1, 7], key=None)

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        self.assertEqual(opt(x), fn(x))

    def test_min_max_default_none_sentinel(self):
        # A real default=None must be honored for empty iterables and not be
        # confused with the internal "omitted" sentinel (which raises).
        def fn(x):
            return (
                max((), default=None),
                min((), default=None),
                max((), default=0),
                x + 1,
            )

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        self.assertEqual(opt(x), fn(x))
        self.assertEqual(opt(x)[:3], (None, None, 0))

    def test_min_max_default_varargs_type_error(self):
        def fn(a, b):
            return max(a, b, default=0)

        opt = torch.compile(fn, backend="eager")
        with self.assertRaises(TypeError):
            fn(1, 2)
        with self.assertRaises(TypeError):
            opt(1, 2)

    def test_min_max_empty_no_default_value_error(self):
        def fn(xs):
            return max(xs)

        opt = torch.compile(fn, backend="eager")
        with self.assertRaises(ValueError):
            fn([])
        with self.assertRaises(ValueError):
            opt([])

    def test_min_max_incomparable_constants_type_error(self):
        cases = {
            "max": lambda: max(1, "a"),
            "min": lambda: min(1, "a"),
            "max_iterable": lambda: max([1, "a"]),
            "min_three": lambda: min(3, 1, None),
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

    def test_min_max_rich_comparison(self):
        # builtin_min_max compares each item (or its key) against the best so
        # far with item > best for max and item < best for min, so an object
        # defining only one comparison, or only the reflected one, works.
        class Gt:
            def __init__(self, v):
                self.v = v

            def __gt__(self, other):
                return self.v > other.v

        class Lt:
            def __init__(self, v):
                self.v = v

            def __lt__(self, other):
                return self.v < other.v

        class LtRaises(Gt):
            def __lt__(self, other):
                raise KeyError("__lt__")

        class NoCompare:
            pass

        cases = {
            "max_gt": lambda: max(Gt(1), Gt(3), Gt(2)).v,
            "min_lt": lambda: min([Lt(2), Lt(1), Lt(3)]).v,
            "max_reflected": lambda: max(Lt(1), Lt(3)).v,
            "min_reflected": lambda: min(Gt(2), Gt(1)).v,
            "max_key_uses_gt": lambda: max(
                [LtRaises(1), LtRaises(3)], key=lambda o: o
            ).v,
            "min_uses_lt": lambda: min(LtRaises(1), LtRaises(3)).v,
            "tuples": lambda: (max([(1, 2), (1, 3)]), min([[2], [1, 5]])),
            "no_compare": lambda: max(NoCompare(), NoCompare()),
        }
        for name, case in cases.items():

            def fn(x, case=case):
                try:
                    return case()
                except (KeyError, TypeError) as e:
                    return type(e), str(e)

            with self.subTest(name):
                torch._dynamo.reset()
                opt = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(opt(torch.zeros(1)), fn(None))

    def test_int_base_indexable(self):
        # int(x, base) resolves base via __index__ (PyNumber_AsSsize_t), so a
        # non-constant __index__-able base must be accepted. Previously this
        # raised an "invalid call to builtin op handler" graph break because
        # call_int ignored the base argument entirely.
        class MyIndexable:
            def __init__(self, value):
                self.value = value

            def __index__(self):
                return self.value

        def fn(x):
            a = int("101", base=MyIndexable(2))
            b = int("101", MyIndexable(36))
            c = int(b"ff", base=MyIndexable(16))
            return x + a + b + c

        cnt = CompileCounter()
        opt = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(3)
        self.assertEqual(opt(x), fn(x))
        self.assertEqual(cnt.frame_count, 1)

    @parametrize(
        "make",
        [
            subtest(range, name="range"),
            subtest(
                lambda n: types.MappingProxyType(dict.fromkeys(range(n))),
                name="mappingproxy",
            ),
            subtest(lambda n: dict.fromkeys(range(n)).keys(), name="dict_keys"),
        ],
    )
    @parametrize(
        "branch_fn",
        [
            subtest(lambda d: 1 if d else 0, name="if"),
            subtest(lambda d: 1 if operator.truth(d) else 0, name="operator_truth"),
        ],
    )
    def test_branch_on_non_constant_truthiness(self, make, branch_fn):
        def fn(x, d):
            return x + branch_fn(d)

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.zeros(1)
        for n in (1, 0):
            self.assertEqual(opt(x, make(n)), fn(x, make(n)))

    @parametrize(
        "not_fn",
        [
            subtest(lambda d: not d, name="not"),
            subtest(operator.not_, name="operator_not"),
        ],
    )
    def test_not_on_user_defined_symbolic_len(self, not_fn):
        class MyLen:
            def __init__(self, n):
                self.n = n

            def __len__(self):
                return self.n

        def fn(x, d):
            return x + int(not_fn(d)), 0 if not_fn(d) else 1

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.zeros(1)
        # The recompile makes `n` symbolic, so `bool(d)` is a SymBool.
        for n in (0, 1, 0, 2):
            self.assertEqual(opt(x, MyLen(n)), fn(x, MyLen(n)))

    def test_int_base_out_of_range_value_error(self):
        class MyIndexable:
            def __index__(self):
                return 37

        def fn(xs):
            return int("43", base=MyIndexable())

        opt = torch.compile(fn, backend="eager")
        with self.assertRaises(ValueError):
            fn([])
        with self.assertRaises(ValueError):
            opt([])

    def test_int_base_non_string_type_error(self):
        def fn(n):
            return int(n, base=16)

        opt = torch.compile(fn, backend="eager")
        with self.assertRaises(TypeError):
            fn(5)
        with self.assertRaises(TypeError):
            opt(5)

    def test_int_base_symint_type_error(self):
        def fn(x):
            try:
                return int(x.size(0), 16)
            except TypeError as e:
                return str(e)

        opt = torch.compile(fn, backend="eager", dynamic=True, fullgraph=True)
        x = torch.ones(5)
        self.assertEqual(opt(x), fn(x))

    def test_builtin_str_on_user_defined_function(self):
        def another_fn():
            pass

        def fn():
            return "another_fn" in str(another_fn)

        opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
        self.assertTrue(opt_fn())

    def test_str_format_return1(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(img):
            x = torch.sin(img)
            y = f"shape {img.shape[-2:]} batch size {img.shape[0]}"
            return img + x, y

        img1 = torch.randn(1, 1, 8, 8)
        res, msg = fn(img1)
        self.assertEqual(msg, "shape torch.Size([8, 8]) batch size 1")
        self.assertEqual(res, img1 + torch.sin(img1))

    def test_str___iter__(self):
        def fn(x):
            s = "a"
            if next(s.__iter__()) == "a":
                return x + 1
            else:
                return x

        x = torch.randn(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_builtin_bool_on_symint(self):
        def f(x):
            return bool(x.item())

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.randint(10, (1,))

        ref = f(x)
        res = opt_f(x)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_builtin_bool_on_tensor(self):
        def f_all(mask):
            return bool((mask == 0).all())

        opt_f_all = torch.compile(f_all, backend="eager", fullgraph=True)

        mask_zeros = torch.zeros(2, 3)
        mask_nonzero = torch.tensor([[0, 1], [0, 0]])

        self.assertEqual(f_all(mask_zeros), opt_f_all(mask_zeros))
        self.assertEqual(f_all(mask_nonzero), opt_f_all(mask_nonzero))

        def f(x):
            return bool(x)

        opt_f = torch.compile(f, backend="eager", fullgraph=True)

        for val in [42, 0, 3.14, 0.0]:
            x = torch.tensor(val)
            self.assertEqual(f(x), opt_f(x))
        non_scalar = torch.tensor([1, 2, 3])
        with self.assertRaises(RuntimeError):
            f(non_scalar)
        with self.assertRaises(RuntimeError):
            opt_f(non_scalar)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_builtin_bool_on_symfloat(self):
        def f(x):
            return bool(x.item())

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.randn(1)

        ref = f(x)
        res = opt_f(x)
        self.assertEqual(ref, res)

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_builtin_bool_on_symbool(self):
        def f(x):
            return bool(x.item())

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.randn(1) == 1

        ref = f(x)
        res = opt_f(x)
        self.assertEqual(ref, res)

    def test_builtin_complex(self):
        def f(x):
            c = (
                complex(),
                complex(1),
                complex(2, 3),
                complex(imag=2),
                complex(real=1),
                complex(imag=1, real=2),
                complex("1+2j"),
                complex(1, 2).conjugate(),
            )
            return [x + z for z in c]

        x = torch.randn(1)
        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        res = opt_f(x)
        ref = f(x)
        self.assertEqual(res, ref)

    def test_builtin_complex_args(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(*args, **kwargs):
            return torch.tensor(complex(*args, **kwargs))

        self.assertRaises(Unsupported, f, 1, 1, 1)
        self.assertRaises(Unsupported, f, 1, 1, fake_arg=1)
        self.assertRaises(Unsupported, f, fake_arg=1)
        self.assertRaises(Unsupported, f, [])
        self.assertRaises(Unsupported, f, "1 + j")

    def test_builtin_format_with_spec(self):
        def fn(x):
            out = [format("ab", ">5"), format(3, ">4"), format(1.5, ".3f"), format(10)]
            for args in ((1, 2), ("s", "d")):
                try:
                    format(*args)
                except (TypeError, ValueError) as e:
                    out.append(str(e))
            return x + 1, out

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize(
        "call",
        [
            lambda: hasattr(x=2),
            lambda: staticmethod(func=id),
            lambda: classmethod(),
            lambda: itertools.product(0, repeat=1, foo=2),
            lambda: itertools.product(0, foo=2),
        ],
    )
    def test_builtin_call_error_messages(self, call):
        def fn(x):
            try:
                call()
            except TypeError as e:
                return x + 1, str(e)

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_str_join_with_list(self):
        def fn():
            return ", ".join(["a", "b", "c"])

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(), "a, b, c")

    def test_str_join_with_tuple(self):
        def fn():
            return "-".join(("x", "y", "z"))

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(), "x-y-z")

    def test_str_join_with_generator(self):
        def fn():
            return ", ".join(s.upper() for s in ["a", "b", "c"])

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(), "A, B, C")

    def test_str_join_with_map(self):
        def fn():
            return ":".join(map(str, [1, 2, 3]))

        opt = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt(), "1:2:3")

    def test_builtin_lhs_dispatches_to_subclass_ror(self):
        # A set subclass that inherits __or__ but overrides __ror__ must still
        # win reflected dispatch when the lhs is a plain builtin set.
        class S(set):
            def __ror__(self, other):
                return "reverse"

        def fn(x, value):
            return x + 1, {1} | value

        cnts = CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.tensor(1)
        self.assertEqual(opt_fn(x, S({2})), fn(x, S({2})))
        self.assertEqual(opt_fn(x, S({2}))[1], "reverse")
        self.assertEqual(cnts.frame_count, 1)

    def test_subclass_lhs_dispatches_to_deeper_subclass_ror(self):
        # Subtype priority: when the rhs is a strict subclass of the lhs type
        # and overrides the reflected method, the reflected method runs first.
        class BaseSet(set):
            pass

        class SubSet(BaseSet):
            def __ror__(self, other):
                return "reverse"

        def fn(x, lhs, rhs):
            return x + 1, lhs | rhs

        cnts = CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        x = torch.tensor(1)
        lhs, rhs = BaseSet({1}), SubSet({2})
        self.assertEqual(opt_fn(x, lhs, rhs), fn(x, lhs, rhs))
        self.assertEqual(opt_fn(x, lhs, rhs)[1], "reverse")
        self.assertEqual(cnts.frame_count, 1)


instantiate_parametrized_tests(BuiltinTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
