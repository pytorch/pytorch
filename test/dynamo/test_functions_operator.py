# Owner(s): ["module: dynamo"]
import collections
import functools
import operator

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.exc import Unsupported
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


try:
    from .utils import WithIndex
except ImportError:
    from utils import WithIndex


class WithLengthHint:
    def __init__(self, value):
        self.value = value

    def __length_hint__(self):
        if type(self.value) is type:
            raise self.value
        return self.value


class NoHint:
    pass


class LenRaisesTypeError:
    def __len__(self):
        raise TypeError

    def __length_hint__(self):
        return 7


class LenRaisesTypeErrorNoHint:
    def __len__(self):
        raise TypeError


class BadIndex:
    def __index__(self):
        raise RuntimeError("index failed")


def unbound_length_hint(obj):
    return type(obj).__length_hint__(obj)


def deque_length_hints():
    # (clean, unbound, after-mutation) hints for iter(deque) and
    # reversed(deque): a deque iterator reports 0 once it raised for a mutated
    # deque, and `type(it).__length_hint__(it)` must resolve for both types.
    hints = []
    for make_iter in (iter, reversed):
        d = collections.deque([1, 2, 3])
        it = make_iter(d)
        hints.append(operator.length_hint(it))
        hints.append(unbound_length_hint(it))
        next(it)
        d.append(4)
        try:
            next(it)
        except RuntimeError:
            pass
        hints.append(operator.length_hint(it))
    return tuple(hints)


class FunctionOperatorTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_compare_constant_and_tensor(self):
        for op in [
            operator.lt,
            operator.le,
            operator.gt,
            operator.ge,
            operator.ne,
            operator.eq,
            operator.is_,
            operator.is_not,
        ]:
            with self.subTest(op=op):

                def fn(x):
                    return op(-10, x)

                opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)

                x = torch.randn(10)
                self.assertEqual(opt_fn(x), fn(x))

    def test_pos(self):
        def fn(x, y):
            return operator.pos(x) * +y

        opt_fn = torch.compile(fullgraph=True, dynamic=True, backend="eager")(fn)

        def test(x, y):
            self.assertEqual(opt_fn(x, y), fn(x, y))

        test(torch.ones(4), 1)
        test(1, torch.ones(4))
        test(-1, -1)
        test(-1.1, 1.1)
        test(True, False)
        test(torch.ones(4, dtype=torch.float32), 1.1)

    def test_index(self):
        def fn(x, t):
            v = operator.index(x)
            torch.mul(t, v)

        def test(a, b):
            self.assertEqual(opt_fn(a, b), fn(a, b))

        for dynamic in [True, False]:
            torch._dynamo.reset()
            opt_fn = torch.compile(fn, dynamic=dynamic, backend="eager")
            t = torch.ones(1)
            test(10, t)
            test(-100, t)
            test(10, t)
            test(False, t)
            test(True, t)

    def test_truth(self):
        def fn(x, y):
            return operator.truth(x) and bool(y)

        opt_fn = torch.compile(dynamic=False, backend="eager")(fn)

        def test(x, y):
            self.assertEqual(opt_fn(x, y), fn(x, y))

        test(1, 100)
        test(-1.1, True)
        test(-1.1, 1.1)
        test(True, False)
        test(torch.ones(1), 1)
        test(torch.zeros(1), 1)
        test(torch.ones(1), torch.ones(1))

    def test_unary_fold_op(self):
        for op in (operator.abs, abs, operator.neg, operator.pos, operator.truth):
            with self.subTest(op=op):

                def fn():
                    a = range(-10, 10)
                    return list(map(op, a))

                opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
                self.assertEqual(opt_fn(), fn())

    def test_unary_fold_op_seq(self):
        for op in (operator.length_hint,):
            with self.subTest(op=op):

                def fn():
                    a = [tuple(range(-10, i)) for i in range(10)]
                    return tuple(map(op, a))

                opt_fn = torch.compile(fn, fullgraph=True, backend="eager")
                self.assertEqual(opt_fn(), fn())

    @parametrize(
        "name,call",
        (
            ("len", lambda: operator.length_hint([], 2)),
            ("iterator", lambda: operator.length_hint(iter([1, 2, 3]))),
            ("hint", lambda: operator.length_hint(WithLengthHint(2))),
            (
                "not_implemented_falls_back_to_default",
                lambda: operator.length_hint(WithLengthHint(NotImplemented), 4),
            ),
            (
                "type_error_falls_back_to_default",
                lambda: operator.length_hint(WithLengthHint(TypeError), 12),
            ),
            ("non_int_hint", lambda: operator.length_hint(WithLengthHint("abc"))),
            ("negative_hint", lambda: operator.length_hint(WithLengthHint(-2))),
            (
                "other_hint_error_propagates",
                lambda: operator.length_hint(WithLengthHint(LookupError)),
            ),
            ("bad_default", lambda: operator.length_hint(WithLengthHint(2), "abc")),
            (
                "overflowing_default",
                lambda: operator.length_hint(WithLengthHint(2), 2**200),
            ),
            (
                "index_default",
                lambda: operator.length_hint(WithLengthHint(2), WithIndex()),
            ),
            ("bad_index_default", lambda: operator.length_hint(NoHint(), BadIndex())),
            ("overflowing_hint", lambda: operator.length_hint(WithLengthHint(2**200))),
            ("no_hint", lambda: operator.length_hint(NoHint(), 10)),
            (
                "len_type_error_falls_back",
                lambda: operator.length_hint(LenRaisesTypeError()),
            ),
            (
                "len_type_error_no_hint_uses_default",
                lambda: operator.length_hint(LenRaisesTypeErrorNoHint(), 10),
            ),
            ("iterator_bound_hint", lambda: iter([1, 2, 3]).__length_hint__()),
            ("iterator_unbound_hint", lambda: unbound_length_hint(iter([1, 2, 3]))),
            (
                "range_iterator_unbound_hint",
                lambda: unbound_length_hint(iter(range(5))),
            ),
            ("deque_iterator_hints", deque_length_hints),
            ("too_many_args", lambda: operator.length_hint([], 1, 2)),
            ("keyword_default", lambda: operator.length_hint([], default=3)),
        ),
        name_fn=lambda name, call: name,
    )
    def test_operator_length_hint(self, name, call):
        def fn(x):
            try:
                return ("ok", call()), x + 1
            except Exception as e:
                return ("raise", type(e).__name__), x + 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(torch.ones(2)), fn(torch.ones(2)), msg=name)

    def test_operator_length_hint_type_error_subclass(self):
        # CPython's PyErr_ExceptionMatches catches TypeError subclasses when
        # deciding whether to fall back to the default, but Dynamo only tracks
        # ObservedTypeError for TypeError itself. Subclasses therefore propagate
        # instead of selecting the default; revisit if this shows up in practice.
        class MyTypeError(TypeError):
            pass

        class HintRaisesSubclass:
            def __length_hint__(self):
                raise MyTypeError("boom")

        def fn(x):
            try:
                return ("ok", operator.length_hint(HintRaisesSubclass(), 42)), x + 1
            except MyTypeError as e:
                return ("raise", type(e).__name__, str(e)), x + 1

        self.assertEqual(operator.length_hint(HintRaisesSubclass(), 42), 42)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(torch.ones(2))[0], ("raise", "MyTypeError", "boom"))

    def test_operator_length_hint_bool(self):
        # _operator.length_hint is declared -> Py_ssize_t and ends in
        # PyLong_FromSsize_t, so a bool from __length_hint__ arrives as an int.
        # assertEqual cannot show this: RelaxedBooleanPair treats 1 and True as
        # equal, so the type of the compiled result is what has to be checked.
        def fn(x):
            hint = operator.length_hint
            hints = tuple(hint(WithLengthHint(b)) for b in (True, False))
            return hints, x + 1

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        hints = opt_fn(torch.ones(2))[0]
        self.assertIs(type(hints), tuple)
        self.assertEqual(hints, fn(torch.ones(2))[0])
        for hint in hints:
            self.assertIs(type(hint), int)

    @parametrize("offset", (1, -5))
    def test_operator_length_hint_symbolic(self, offset):
        # A symbolic hint stays symbolic with its sign guarded; a symbolic
        # default is specialized.
        def fn(x):
            try:
                hint = operator.length_hint(WithLengthHint(x.shape[0] + offset))
                default = operator.length_hint(NoHint(), x.shape[0] + offset)
                return ("ok", hint, default), x + 1
            except Exception as e:
                return ("raise", type(e).__name__, str(e)), x + 1

        opt_fn = torch.compile(fn, backend="eager", dynamic=True, fullgraph=True)
        self.assertEqual(opt_fn(torch.ones(3)), fn(torch.ones(3)))

    def test_list_extend_symbolic_length_hint_no_recompile(self):
        class SizedHint:
            def __init__(self, t):
                self.t = t

            def __iter__(self):
                return iter([1, 2])

            def __length_hint__(self):
                return self.t.shape[0]

        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt, dynamic=True, fullgraph=True)
        def fn(t):
            out = [0]
            out.extend(SizedHint(t))
            return t.sum() + len(out)

        for n in (3, 4, 5, 6):
            self.assertEqual(fn(torch.ones(n)), n + 3)
        self.assertEqual(cnt.frame_count, 1)

    def test_operator_length_hint_non_constant(self):
        # id() of an object created while tracing is a compile-time-only int
        # that is not a python constant. A non-constant hint is returned
        # unchecked, but the default (which PyObject_LengthHint converts to an
        # ssize_t up front, even when unused) cannot be converted here.
        def hint_fn(x):
            hint = operator.length_hint(WithLengthHint(id([1, 2])))
            return isinstance(hint, int), x + 1

        def default_fn(x):
            return operator.length_hint(NoHint(), id([1, 2])), x + 1

        x = torch.ones(3)
        opt_fn = torch.compile(hint_fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), hint_fn(x))

        opt_fn = torch.compile(default_fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            Unsupported, "length_hint with a non-constant default"
        ):
            opt_fn(x)

    def test_operator_concat(self):
        for seq_type in (list, tuple):
            with self.subTest(seq_type=seq_type):

                def fn(a, b):
                    return operator.concat(a, b)

                opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
                a = seq_type([1, 2, 3])
                b = seq_type([4, 5, 6])
                self.assertEqual(opt_fn(a, b), fn(a, b))

    def test_operator_iconcat(self):
        def fn(a, b):
            return operator.iconcat(a, b)

        opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        self.assertEqual(opt_fn([1, 2, 3], [4, 5, 6]), [1, 2, 3, 4, 5, 6])

    def test_operator_concat_iconcat_reduce(self):
        # Regression test for the functools.reduce pattern reported in #116396.
        def fn_concat(seqs):
            return functools.reduce(operator.concat, seqs, [])

        def fn_iconcat(seqs):
            return functools.reduce(operator.iconcat, seqs, [])

        seqs = [[1, 2], [3], [4, 5, 6]]
        for fn in (fn_concat, fn_iconcat):
            with self.subTest(fn=fn.__name__):
                opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
                self.assertEqual(opt_fn(seqs), fn(seqs))

    def test_operator_iconcat_inplace_mutation(self):
        # operator.iconcat mutates its first argument in place and returns it.
        def fn(a, b):
            return operator.iconcat(a, b)

        opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        a = [1, 2, 3]
        b = [4, 5]
        self.assertEqual(opt_fn(a, b), [1, 2, 3, 4, 5])
        self.assertEqual(a, [1, 2, 3, 4, 5])

    def test_operator_concat_iconcat_empty(self):
        def fn_concat(a, b):
            return operator.concat(a, b)

        def fn_iconcat(a, b):
            return operator.iconcat(a, b)

        for fn in (fn_concat, fn_iconcat):
            with self.subTest(fn=fn.__name__):
                opt_fn = torch.compile(fn, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
                self.assertEqual(opt_fn([], [1, 2]), [1, 2])
                self.assertEqual(opt_fn([1, 2], []), [1, 2])

    def test_attrgetter(self):
        for attrs in (
            ("shape",),
            ("data.shape",),
            ("device", "shape"),
            ("device", "shape", "data.shape"),
        ):
            with self.subTest(attrs=attrs):

                def fn(x, y):
                    getter = operator.attrgetter(*attrs)
                    return getter(x), getter(y)

                opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)

                x = torch.randn(3, 4)
                y = torch.randn(3, 4)
                self.assertEqual(opt_fn(x, y), fn(x, y))

    def test_itemgetter(self):
        for items in (
            (0,),
            (slice(1, 3),),
            (0, 1),
            (slice(1, 3), 0, 1),
        ):
            with self.subTest(items=items):

                def fn(x, y):
                    getter = operator.itemgetter(*items)
                    return getter(x), getter(y)

                opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)

                x = torch.randn(3, 4)
                y = torch.randn(3, 4)
                self.assertEqual(opt_fn(x, y), fn(x, y))

    def test_methodcaller(self):
        for name, args, kwargs in (
            ("size", (), {}),
            ("size", (0,), {}),
            ("add", (torch.randn(3, 4),), {}),
            ("add", (torch.randn(3, 4),), {"alpha": 2.0}),
        ):
            with self.subTest(name=name, args=args, kwargs=kwargs):

                def fn(x, y):
                    caller = operator.methodcaller(name, *args, **kwargs)
                    return caller(x), caller(y)

                opt_fn = torch.compile(fullgraph=True, backend="eager")(fn)

                x = torch.randn(3, 4)
                y = torch.randn(3, 4)
                self.assertEqual(opt_fn(x, y), fn(x, y))


instantiate_parametrized_tests(FunctionOperatorTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
