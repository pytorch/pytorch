# Owner(s): ["module: dynamo"]
"""Tests for tp_richcompare_impl: unified comparison protocol in Dynamo."""

import collections
import operator

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._library.opaque_object import register_custom_class
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification


class _OpaqueVal(torch._custom_class_base.CustomClassBase):
    def __init__(self, val):
        self.val = val

    def __eq__(self, other):
        if not isinstance(other, _OpaqueVal):
            return NotImplemented
        return self.val == other.val

    def __hash__(self):
        return hash(self.val)

    def __repr__(self):
        return f"_OpaqueVal({self.val})"

    def __fx_repr__(self):
        return (f"_OpaqueVal({self.val})", {"_OpaqueVal": _OpaqueVal})


register_custom_class(_OpaqueVal, typ="constant", hoist=True)


class TpRichcompareTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _assert_cmp_equals(self, a, b, op, *, expect_type_error=None):
        """Assert Dynamo's op(a, b) matches eager Python's op(a, b).

        If expect_type_error is set, also asserts that the eager behavior
        matches the expectation (True = must raise, False = must not raise).
        """
        try:
            expected = op(a, b)
        except TypeError as eager_exc:
            if expect_type_error is not None:
                self.assertTrue(
                    expect_type_error,
                    f"Expected {op.__name__}({a!r}, {b!r}) to succeed but "
                    f"eager raised TypeError: {eager_exc}",
                )

            def fn(_, _op=op, _a=a, _b=b):
                try:
                    return _op(_a, _b)
                except TypeError as e:
                    return str(e)

            result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
            self.assertIn("not supported between", result)
            return

        if expect_type_error is not None:
            self.assertFalse(
                expect_type_error,
                lambda msg: f"{msg}\nExpected {op.__name__}({a!r}, {b!r}) to raise TypeError "
                f"but eager returned {expected!r}",
            )

        def fn(_):
            return op(a, b)

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, expected)

    _ALL_OPS = (
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    )
    _ORDERING_OPS = frozenset({operator.lt, operator.le, operator.gt, operator.ge})
    _LE_GE = frozenset({operator.le, operator.ge})

    def _check_batched(self, expected, result, error_ops, labels):
        for (op, label), exp, res in zip(labels, expected, result):
            with self.subTest(op=op.__name__, order=label):
                raised = isinstance(exp, TypeError)
                self.assertEqual(raised, op in error_ops)
                if raised:
                    self.assertIn("not supported between", res)
                else:
                    self.assertEqual(res, exp)

    @staticmethod
    def _run_all_ops(a, b, *, as_str):
        out = []
        for op in TpRichcompareTests._ALL_OPS:
            try:
                out.append(op(a, b))
            except TypeError as e:
                out.append(str(e) if as_str else e)
        return out

    def _assert_all_cmp_equals(self, a, b, *, error_ops=frozenset()):
        """Assert all 6 comparison ops match eager for (a, b) and (b, a), in one compile.

        error_ops: set of operator functions expected to raise TypeError.
        Use _ORDERING_OPS for types that support eq/ne but not ordering.
        """
        run = self._run_all_ops
        expected = run(a, b, as_str=False) + run(b, a, as_str=False)

        def fn(_):
            return run(a, b, as_str=True) + run(b, a, as_str=True)

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        labels = [(op, o) for o in ("a,b", "b,a") for op in self._ALL_OPS]
        self._check_batched(expected, result, error_ops, labels)
        torch._dynamo.reset()

    def _assert_all_sourceless_cmp_equals(
        self, make_a, make_b, *, error_ops=frozenset()
    ):
        """Like _assert_all_cmp_equals but for objects created inside the compile region."""
        run = self._run_all_ops
        expected = run(make_a(), make_b(), as_str=False)

        def fn(_):
            return run(make_a(), make_b(), as_str=True)

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        labels = [(op, "a,b") for op in self._ALL_OPS]
        self._check_batched(expected, result, error_ops, labels)
        torch._dynamo.reset()

    # =====================================================================
    # Constants (ConstantVariable)
    # =====================================================================

    def test_int_cmp_equal(self):
        self._assert_all_cmp_equals(42, 42)

    def test_int_cmp_diff(self):
        self._assert_all_cmp_equals(1, 2)

    def test_str_cmp_equal(self):
        self._assert_all_cmp_equals("hello", "hello")

    def test_str_cmp_diff(self):
        self._assert_all_cmp_equals("hello", "world")

    def test_float_cmp_equal(self):
        self._assert_all_cmp_equals(1.5, 1.5)

    def test_float_cmp_diff(self):
        self._assert_all_cmp_equals(1.5, 2.5)

    def test_bool_cmp_equal(self):
        self._assert_all_cmp_equals(True, True)

    def test_bool_cmp_diff(self):
        self._assert_all_cmp_equals(True, False)

    def test_mixed_numeric_cmp_equal(self):
        self._assert_all_cmp_equals(1, 1.0)

    def test_mixed_numeric_cmp_diff(self):
        self._assert_all_cmp_equals(1, 2.5)

    # =====================================================================
    # Cross-type comparison (identity fallback)
    # =====================================================================

    def test_cross_type_list_tuple(self):
        self._assert_all_cmp_equals([1, 2], (1, 2), error_ops=self._ORDERING_OPS)

    def test_cross_type_int_str(self):
        self._assert_all_cmp_equals(1, "1", error_ops=self._ORDERING_OPS)

    # =====================================================================
    # List / Tuple comparison (BaseListVariable)
    # =====================================================================

    def test_list_cmp(self):
        self._assert_all_cmp_equals([1, 2], [1, 3])

    def test_list_cmp_equal(self):
        self._assert_all_cmp_equals([1, 2, 3], [1, 2, 3])

    def test_list_cmp_length_mismatch(self):
        self._assert_all_cmp_equals([1, 2], [1, 2, 3])

    def test_list_cmp_empty(self):
        self._assert_all_cmp_equals([], [])

    def test_tuple_cmp(self):
        self._assert_all_cmp_equals((1, 2), (1, 3))

    def test_tuple_cmp_equal(self):
        self._assert_all_cmp_equals((1, 2, 3), (1, 2, 3))

    # =====================================================================
    # Dict comparison (ConstDictVariable)
    # =====================================================================

    def test_dict_cmp_equal(self):
        self._assert_all_cmp_equals(
            {1: 2, 3: 4}, {1: 2, 3: 4}, error_ops=self._ORDERING_OPS
        )

    def test_dict_cmp_diff(self):
        self._assert_all_cmp_equals({1: 2}, {3: 4}, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # Set comparison (SetVariable)
    # =====================================================================

    def test_set_cmp_subset(self):
        self._assert_all_cmp_equals({1, 2}, {1, 2, 3})

    def test_set_cmp_equal(self):
        self._assert_all_cmp_equals({1, 2, 3}, {3, 2, 1})

    def test_set_cmp_disjoint(self):
        self._assert_all_cmp_equals({1, 2}, {3, 4})

    def test_frozenset_cmp_equal(self):
        self._assert_all_cmp_equals(frozenset({1, 2}), frozenset({2, 1}))

    def test_frozenset_cmp_diff(self):
        self._assert_all_cmp_equals(frozenset({1, 2}), frozenset({1, 2, 3}))

    def test_set_cross_type(self):
        self._assert_all_cmp_equals({1, 2}, [1, 2], error_ops=self._ORDERING_OPS)

    # =====================================================================
    # Range comparison (RangeVariable)
    # =====================================================================

    def test_range_cmp_equal(self):
        self._assert_all_cmp_equals(range(10), range(10), error_ops=self._ORDERING_OPS)

    def test_range_cmp_diff(self):
        self._assert_all_cmp_equals(range(10), range(5), error_ops=self._ORDERING_OPS)

    def test_range_cmp_with_step(self):
        self._assert_all_cmp_equals(
            range(0, 10, 2), range(0, 10, 2), error_ops=self._ORDERING_OPS
        )

    # =====================================================================
    # Slice comparison (SliceVariable)
    # =====================================================================

    def test_slice_cmp_equal(self):
        self._assert_all_cmp_equals(slice(1, 10), slice(1, 10))

    def test_slice_cmp_diff(self):
        self._assert_all_cmp_equals(slice(1, 10), slice(2, 10))

    def test_slice_cmp_with_step(self):
        self._assert_all_cmp_equals(slice(1, 10, 2), slice(1, 10, 3))

    # =====================================================================
    # Tensor comparison (TensorVariable)
    # =====================================================================

    def test_tensor_cmp(self):
        self._assert_all_cmp_equals(torch.tensor([1, 2, 3]), torch.tensor([1, 0, 3]))

    def test_tensor_cmp_equal(self):
        self._assert_all_cmp_equals(torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3]))

    # =====================================================================
    # User-defined comparison methods
    # =====================================================================

    def test_user_defined_eq_and_lt(self):
        """User type with __eq__ and __lt__: gt works via reflected lt, le/ge raise."""

        class MyObj:
            def __init__(self, val):
                self.val = val

            def __eq__(self, other):
                if not isinstance(other, MyObj):
                    return NotImplemented
                return self.val == other.val

            def __lt__(self, other):
                if not isinstance(other, MyObj):
                    return NotImplemented
                return self.val < other.val

        self._assert_all_cmp_equals(MyObj(1), MyObj(2), error_ops=self._LE_GE)
        self._assert_all_cmp_equals(MyObj(42), MyObj(42), error_ops=self._LE_GE)

    def test_user_defined_eq_only(self):
        """Class with __eq__ but no ordering — ordering raises TypeError."""

        class MyObj:
            def __init__(self, val):
                self.val = val

            def __eq__(self, other):
                if not isinstance(other, MyObj):
                    return NotImplemented
                return self.val == other.val

        self._assert_all_cmp_equals(MyObj(1), MyObj(2), error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(MyObj(42), MyObj(42), error_ops=self._ORDERING_OPS)

    def test_user_defined_no_cmp(self):
        """Type with no comparison methods — identity eq/ne, ordering raises."""

        class MyObj:
            pass

        self._assert_all_cmp_equals(MyObj(), MyObj(), error_ops=self._ORDERING_OPS)

    def test_user_defined_cross_type(self):
        """UDOV vs constant and vs different UDOV — __eq__ returns NotImplemented,
        falls back to identity (False); ordering raises TypeError."""

        class Foo:
            def __init__(self, val):
                self.val = val

            def __eq__(self, other):
                if not isinstance(other, Foo):
                    return NotImplemented
                return self.val == other.val

        class Bar:
            def __init__(self, val):
                self.val = val

            def __eq__(self, other):
                if not isinstance(other, Bar):
                    return NotImplemented
                return self.val == other.val

        self._assert_all_cmp_equals(Foo(1), 42, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(Foo(1), Bar(1), error_ops=self._ORDERING_OPS)

    # =====================================================================
    # Subclass priority
    # =====================================================================

    def test_subclass_priority(self):
        """B(A) overrides __eq__ — A() == B() calls B.__eq__ first."""

        class A:
            def __eq__(self, other):
                return "a_eq"

        class B(A):
            def __eq__(self, other):
                return "b_eq"

        self._assert_all_cmp_equals(B(), A(), error_ops=self._ORDERING_OPS)

    # =====================================================================
    # Identity fallback
    # =====================================================================

    def test_identity_cmp(self):
        """object.__eq__/__ne__: identity-based for same and different objects."""

        class MyObj:
            pass

        a = MyObj()
        self._assert_all_cmp_equals(a, a, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(a, MyObj(), error_ops=self._ORDERING_OPS)

    def test_rich_compare_bool_truthiness(self):
        """Containers test an element __eq__ result with PyObject_IsTrue."""

        class Falsy:
            def __bool__(self):
                return False

        class BoolRaises:
            def __bool__(self):
                raise KeyError("bool")

        class Eq:
            def __init__(self, result):
                self.result = result

            def __eq__(self, other):
                return self.result

            __hash__ = None

        cases = {
            "list_in": lambda: Eq([1]) in [1],
            "int_in": lambda: Eq(2) in [1],
            "one_in": lambda: Eq(1) in [1],
            "int_items_in": lambda: (1, Eq(2)) in {1: 1}.items(),
            "tuple_in": lambda: Eq([1]) in (1,),
            "deque_in": lambda: Eq([1]) in collections.deque([1]),
            "falsy_in": lambda: Eq(Falsy()) in [1, 2],
            "items_in": lambda: (1, Eq([1])) in {1: 1}.items(),
            "falsy_items_in": lambda: (1, Eq(Falsy())) in {1: 1}.items(),
            "list_eq": lambda: [Eq(Falsy())] == [1],
            "list_count": lambda: [1, 2].count(Eq([1])),
            "raises_in": lambda: Eq(BoolRaises()) in [1],
        }
        for name, case in cases.items():

            def fn(x, case=case):
                try:
                    return case()
                except KeyError:
                    return "KeyError"

            with self.subTest(name):
                expected = fn(None)
                torch._dynamo.reset()
                opt = torch.compile(fn, backend="eager", fullgraph=True)
                actual = opt(torch.zeros(1))
                self.assertIs(type(actual), type(expected))
                self.assertEqual(actual, expected)

    # =====================================================================
    # Function / module comparison (identity-based)
    # =====================================================================

    def test_function_cmp(self):
        """User functions use identity comparison."""

        def f():
            pass

        def g():
            pass

        self._assert_all_cmp_equals(f, f, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(f, g, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # Exception comparison (identity-based)
    # =====================================================================

    def test_exception_cmp(self):
        self._assert_all_cmp_equals(
            ValueError("a"), ValueError("a"), error_ops=self._ORDERING_OPS
        )

    # =====================================================================
    # Consistency: operator.eq matches __eq__
    # =====================================================================

    def test_consistency_int(self):
        """operator.eq(a, b) matches a.__eq__(b) for ints."""

        def fn(_):
            a, b = 1, 2
            return operator.eq(a, b), a.__eq__(b)

        r1, r2 = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(r1, r2)

    def test_consistency_list(self):
        def fn(_):
            a, b = [1, 2], [1, 2]
            return a == b, a.__eq__(b)

        r1, r2 = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(r1, r2)

    # =====================================================================
    # Graph-break tests
    # =====================================================================

    def _make_graph_break_class(self, *ops):
        """Create a class where the given comparison ops contain a graph break."""

        class Obj:
            def __init__(self, val):
                self.val = val

        for op in ops:

            def method(self, other, _op=op):
                torch._dynamo.graph_break()
                if not isinstance(other, Obj):
                    return NotImplemented
                return getattr(operator, _op)(self.val, other.val)

            setattr(Obj, f"__{op}__", method)
        return Obj

    def test_graph_break_in_eq_via_ne(self):
        """ne traces into __eq__ (via generic_richcompare) which graph-breaks."""
        Obj = self._make_graph_break_class("eq")

        @torch.compile(backend="eager")
        def fn(x):
            return x + 1, Obj(0) != Obj(0)

        _, ne = fn(torch.ones(1))
        self.assertFalse(ne)

    def test_graph_break_in_eq_via_eq(self):
        Obj = self._make_graph_break_class("eq")

        @torch.compile(backend="eager")
        def fn(x):
            return x + 1, Obj(1) == Obj(1)

        _, eq = fn(torch.ones(1))
        self.assertTrue(eq)

    def test_graph_break_in_eq_not_equal(self):
        Obj = self._make_graph_break_class("eq")

        @torch.compile(backend="eager")
        def fn(x):
            return x + 1, Obj(1) == Obj(2)

        _, eq = fn(torch.ones(1))
        self.assertFalse(eq)

    def test_graph_break_in_lt(self):
        Obj = self._make_graph_break_class("lt")

        @torch.compile(backend="eager")
        def fn(x):
            return x + 1, Obj(1) < Obj(2)

        _, lt = fn(torch.ones(1))
        self.assertTrue(lt)

    def test_graph_break_in_lt_false(self):
        Obj = self._make_graph_break_class("lt")

        @torch.compile(backend="eager")
        def fn(x):
            return x + 1, Obj(3) < Obj(2)

        _, lt = fn(torch.ones(1))
        self.assertFalse(lt)

    def test_graph_break_in_ne(self):
        Obj = self._make_graph_break_class("ne")

        @torch.compile(backend="eager")
        def fn(x):
            return x + 1, Obj(1) != Obj(2)

        _, ne = fn(torch.ones(1))
        self.assertTrue(ne)

    def test_graph_break_in_gt(self):
        Obj = self._make_graph_break_class("gt")

        @torch.compile(backend="eager")
        def fn(x):
            return x + 1, Obj(3) > Obj(1)

        _, gt = fn(torch.ones(1))
        self.assertTrue(gt)

    def test_graph_break_in_multiple_ops(self):
        """Class where both __eq__ and __lt__ graph-break."""
        Obj = self._make_graph_break_class("eq", "lt")

        @torch.compile(backend="eager")
        def fn(x):
            a, b = Obj(1), Obj(2)
            return x + 1, a == b, a < b

        _, eq, lt = fn(torch.ones(1))
        self.assertFalse(eq)
        self.assertTrue(lt)

    # =====================================================================
    # Dunder method dispatch
    # =====================================================================

    def test_dunder_eq_int(self):
        def fn(_):
            return (42).__eq__(42)

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertTrue(result)

    def test_dunder_ne_str(self):
        def fn(_):
            return "hello".__ne__("world")

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertTrue(result)

    def test_dunder_lt_list(self):
        def fn(_):
            return [1, 2].__lt__([1, 3])

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertTrue(result)

    # =====================================================================
    # C extension type comparison (datetime, decimal)
    # =====================================================================

    def test_datetime_cmp_equal(self):
        import datetime

        self._assert_all_cmp_equals(
            datetime.date(2024, 1, 1), datetime.date(2024, 1, 1)
        )

    def test_datetime_cmp_diff(self):
        import datetime

        self._assert_all_cmp_equals(
            datetime.date(2024, 1, 1), datetime.date(2024, 6, 1)
        )

    def test_decimal_cmp_equal(self):
        import decimal

        self._assert_all_cmp_equals(decimal.Decimal("1.5"), decimal.Decimal("1.5"))

    def test_decimal_cmp_diff(self):
        import decimal

        self._assert_all_cmp_equals(decimal.Decimal("1.0"), decimal.Decimal("2.0"))

    # =====================================================================
    # Enum comparison
    # =====================================================================

    def test_enum_cmp(self):
        from enum import Enum

        class Color(Enum):
            RED = 1
            BLUE = 2

        self._assert_all_cmp_equals(Color.RED, Color.RED, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(Color.RED, Color.BLUE, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # dict_keys / dict_items comparison (set-like)
    # =====================================================================

    def test_dict_keys_cmp(self):
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a", 2: "b"}.keys(),
            lambda: {2: "x", 1: "y"}.keys(),
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a"}.keys(),
            lambda: {1: "x", 2: "y"}.keys(),
        )

    # =====================================================================
    # NoneType
    # =====================================================================

    def test_none_cmp(self):
        self._assert_all_cmp_equals(None, None, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # Comparison with None (common pattern: obj == None / obj is None)
    # =====================================================================

    def test_obj_eq_none(self):
        self._assert_all_cmp_equals(42, None, error_ops=self._ORDERING_OPS)

    def test_list_eq_none(self):
        self._assert_all_cmp_equals([1, 2], None, error_ops=self._ORDERING_OPS)

    def test_str_eq_none(self):
        self._assert_all_cmp_equals("hello", None, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # Sourceless objects (created inside compile region)
    # =====================================================================

    def test_sourceless_udov_eq(self):
        class MyObj:
            def __init__(self, val):
                self.val = val

            def __eq__(self, other):
                if not isinstance(other, MyObj):
                    return NotImplemented
                return self.val == other.val

        self._assert_all_sourceless_cmp_equals(
            lambda: MyObj(1), lambda: MyObj(1), error_ops=self._ORDERING_OPS
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: MyObj(1), lambda: MyObj(2), error_ops=self._ORDERING_OPS
        )

    def test_sourceless_list_eq(self):
        self._assert_all_sourceless_cmp_equals(lambda: [1, 2], lambda: [1, 2])
        self._assert_all_sourceless_cmp_equals(lambda: [1, 2], lambda: [3, 4])

    # =====================================================================
    # NaN comparison
    # =====================================================================

    def test_nan_cmp_self(self):
        nan = float("nan")
        self._assert_all_cmp_equals(nan, nan)

    def test_nan_cmp_value(self):
        nan = float("nan")
        self._assert_all_cmp_equals(nan, 1.0)

    # =====================================================================
    # torch.Size comparison (tuple subclass, common in shape ops)
    # =====================================================================

    def test_torch_size_cmp_equal(self):
        self._assert_all_cmp_equals(torch.Size([1, 2, 3]), torch.Size([1, 2, 3]))

    def test_torch_size_cmp_diff(self):
        self._assert_all_cmp_equals(torch.Size([1, 2]), torch.Size([1, 3]))

    # =====================================================================
    # set vs frozenset cross-comparison
    # =====================================================================

    def test_set_frozenset_cmp(self):
        self._assert_all_cmp_equals({1, 2, 3}, frozenset({1, 2, 3}))

    def test_set_frozenset_cmp_diff(self):
        self._assert_all_cmp_equals({1, 2}, frozenset({1, 2, 3}))

    # =====================================================================
    # Nested container comparison
    # =====================================================================

    def test_nested_list_cmp(self):
        self._assert_all_cmp_equals([1, [2, 3]], [1, [2, 3]])

    def test_nested_list_cmp_diff(self):
        self._assert_all_cmp_equals([1, [2, 3]], [1, [2, 4]])

    def test_nested_tuple_cmp(self):
        self._assert_all_cmp_equals((1, (2, 3)), (1, (2, 3)))

    # =====================================================================
    # Deque comparison (DequeVariable)
    # =====================================================================

    def test_deque_cmp(self):
        from collections import deque

        self._assert_all_sourceless_cmp_equals(
            lambda: deque([1, 2, 3]), lambda: deque([1, 2, 3])
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: deque([1, 2]), lambda: deque([1, 3])
        )

    def test_deque_cmp_cross_type(self):
        """deque vs list: NotImplemented (different types)."""
        from collections import deque

        self._assert_all_sourceless_cmp_equals(
            lambda: deque([1, 2]), lambda: [1, 2], error_ops=self._ORDERING_OPS
        )

    # =====================================================================
    # List subclass comparison (UserDefinedListVariable)
    # =====================================================================

    def test_list_subclass_cmp(self):
        """list subclass without __eq__ uses list's comparison."""

        class MyList(list):
            pass

        self._assert_all_sourceless_cmp_equals(
            lambda: MyList([1, 2, 3]), lambda: MyList([1, 2, 3])
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: MyList([1, 2]), lambda: MyList([1, 3])
        )

    def test_list_subclass_vs_list(self):
        """MyList vs plain list."""

        class MyList(list):
            pass

        self._assert_all_sourceless_cmp_equals(
            lambda: MyList([1, 2, 3]), lambda: [1, 2, 3]
        )

    def test_immutable_list_cmp(self):
        """torch.fx.immutable_collections.immutable_list comparison."""
        from torch.fx.immutable_collections import immutable_list

        self._assert_all_sourceless_cmp_equals(
            lambda: immutable_list([1, 2, 3]), lambda: immutable_list([1, 2, 3])
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: immutable_list([1, 2]), lambda: immutable_list([1, 3])
        )

    # =====================================================================
    # dict_items comparison (set-like)
    # =====================================================================

    def test_dict_items_cmp(self):
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a", 2: "b"}.items(),
            lambda: {1: "a", 2: "b"}.items(),
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a"}.items(),
            lambda: {1: "b"}.items(),
        )

    def test_dict_keys_vs_set(self):
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a", 2: "b"}.keys(),
            lambda: {1, 2},
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a"}.keys(),
            lambda: {1, 2},
        )

    def test_dict_keys_vs_frozenset(self):
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a", 2: "b"}.keys(),
            lambda: frozenset({1, 2}),
        )

    def test_dict_keys_vs_custom_set(self):
        """dict_keys compared against a set subclass with custom __len__/__contains__.

        CPython's dictview_richcompare calls PyObject_Size and
        PySequence_Contains which go through sq_length/sq_contains slots.
        Our polyfill must respect these overrides.
        """

        class LyingSet(set):
            def __len__(self):
                return 999

            def __contains__(self, item):
                return True

        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a", 2: "b"}.keys(),
            lambda: LyingSet({1, 2}),
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: "a", 2: "b"}.keys(),
            lambda: LyingSet({1}),
        )

    # =====================================================================
    # bytes comparison
    # =====================================================================

    def test_bytes_cmp(self):
        self._assert_all_cmp_equals(b"hello", b"world")

    def test_bytes_cmp_equal(self):
        self._assert_all_cmp_equals(b"hello", b"hello")

    # =====================================================================
    # complex comparison (eq/ne only, ordering raises)
    # =====================================================================

    def test_complex_cmp(self):
        self._assert_all_cmp_equals(1 + 2j, 1 + 2j, error_ops=self._ORDERING_OPS)

    def test_complex_cmp_diff(self):
        self._assert_all_cmp_equals(1 + 2j, 3 + 4j, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # re.Pattern comparison (C extension type)
    # =====================================================================

    def test_re_pattern_cmp_equal(self):
        import re

        self._assert_all_cmp_equals(
            re.compile(r"\d+"), re.compile(r"\d+"), error_ops=self._ORDERING_OPS
        )

    def test_re_pattern_cmp_diff(self):
        import re

        self._assert_all_cmp_equals(
            re.compile(r"\d+"), re.compile(r"\w+"), error_ops=self._ORDERING_OPS
        )

    # =====================================================================
    # allow_c_slot API for C extension type comparison
    # =====================================================================

    def test_allow_c_slot_api(self):
        """allow_c_slot registers a C type's comparison, then it works."""
        import sqlite3

        from torch._dynamo.exc import Unsupported

        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE t (a, b)")
        conn.execute("INSERT INTO t VALUES (1, 2)")
        conn.row_factory = sqlite3.Row
        row1 = conn.execute("SELECT * FROM t").fetchone()
        row2 = conn.execute("SELECT * FROM t").fetchone()

        # Before registration: graph-breaks
        with self.assertRaisesRegex(Unsupported, "Untraceable C tp_richcompare"):
            torch.compile(lambda _: row1 == row2, backend="eager", fullgraph=True)(
                torch.tensor(0)
            )

        torch._dynamo.reset()

        # After registration: works
        self.addCleanup(torch._dynamo.decorators._disallow_c_slot, sqlite3.Row)
        torch._dynamo.allow_c_slot(sqlite3.Row)
        self._assert_cmp_equals(row1, row1, operator.eq)
        self._assert_cmp_equals(row1, row2, operator.eq)

    # =====================================================================
    # __eq__ returning NotImplemented visible to user code
    # =====================================================================

    def test_eq_returns_not_implemented(self):
        """a.__eq__(b) can return NotImplemented when types are incompatible."""

        class MyObj:
            def __eq__(self, other):
                if not isinstance(other, MyObj):
                    return NotImplemented
                return True

        obj = MyObj()

        @torch.compile(backend="eager", fullgraph=True)
        def fn(_):
            result = obj.__eq__(42)
            return result is NotImplemented

        self.assertTrue(fn(torch.tensor(0)))

    # =====================================================================
    # FakeIdVariable comparison (id() on sourceless objects)
    # =====================================================================

    def test_fake_id_comparison_graph_breaks(self):
        """FakeIdVariable comparisons are not guaranteed to be sound (the
        compile-time fake id may not match runtime values), so we
        unconditionally graph-break.
        See test_id.py for additional FakeId tests.
        """

        @torch.compile(backend="eager")
        def fn(x):
            lst = [1, 2, 3]
            if id(lst) == 42:
                return x + 1
            return x + 2

        result = fn(torch.tensor(0.0))
        expected = torch.tensor(2.0)
        self.assertEqual(result, expected)

    # =====================================================================
    # Comparison driving control flow (guard behavior)
    # =====================================================================

    def test_comparison_guard(self):
        """Comparison with a constant drives control flow (installs guard)."""

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, val):
            if val == 0:
                return x + 1
            return x + 2

        self.assertEqual(fn(torch.tensor(0.0), 0), torch.tensor(1.0))
        self.assertEqual(fn(torch.tensor(0.0), 1), torch.tensor(2.0))

    # =====================================================================
    # Sourceless containers (created inside compile region)
    # =====================================================================

    def test_sourceless_dict_eq(self):
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: 2}, lambda: {1: 2}, error_ops=self._ORDERING_OPS
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: {1: 2}, lambda: {3: 4}, error_ops=self._ORDERING_OPS
        )

    def test_sourceless_set_eq(self):
        self._assert_all_sourceless_cmp_equals(lambda: {1, 2}, lambda: {2, 1})
        self._assert_all_sourceless_cmp_equals(lambda: {1, 2}, lambda: {3, 4})

    def test_sourceless_tuple_eq(self):
        self._assert_all_sourceless_cmp_equals(lambda: (1, 2), lambda: (1, 2))
        self._assert_all_sourceless_cmp_equals(lambda: (1, 2), lambda: (1, 3))

    def test_sourceless_range_eq(self):
        self._assert_all_sourceless_cmp_equals(
            lambda: range(10), lambda: range(10), error_ops=self._ORDERING_OPS
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: range(10), lambda: range(5), error_ops=self._ORDERING_OPS
        )

    # =====================================================================
    # Builtin function comparison (TypeVariable)
    # =====================================================================

    def test_builtin_cmp(self):
        self._assert_all_cmp_equals(len, len, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(len, int, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # Module comparison (PythonModuleVariable)
    # =====================================================================

    def test_module_cmp(self):
        import math

        @torch.compile(backend="eager")
        def fn(x):
            eq = torch == torch
            ne = torch != math
            return x + 1, eq, ne

        _, eq, ne = fn(torch.tensor(0.0))
        self.assertTrue(eq)
        self.assertTrue(ne)

    # =====================================================================
    # torch op comparison (BaseTorchVariable)
    # =====================================================================

    def test_torch_op_cmp(self):
        self._assert_all_cmp_equals(torch.sin, torch.sin, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(torch.sin, torch.cos, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # TypingVariable comparison
    # =====================================================================

    def test_typing_cmp(self):
        import typing

        List = typing.List  # noqa: UP006
        Dict = typing.Dict  # noqa: UP006

        @torch.compile(backend="eager")
        def fn(x):
            eq = List == List
            ne = List != Dict
            return x + 1, eq, ne

        _, eq, ne = fn(torch.tensor(0.0))
        self.assertTrue(eq)
        self.assertTrue(ne)

    # =====================================================================
    # MethodWrapperVariable comparison
    # =====================================================================

    def test_method_wrapper_cmp(self):
        self._assert_all_cmp_equals(
            [].__add__, [].__add__, error_ops=self._ORDERING_OPS
        )

    # =====================================================================
    # functools.partial comparison (identity-based)
    # =====================================================================

    def test_partial_cmp(self):
        import functools

        p1 = functools.partial(int, base=2)
        p2 = functools.partial(int, base=2)

        @torch.compile(backend="eager")
        def fn(x):
            eq = p1 == p1
            ne = p1 != p2
            return x + 1, eq, ne

        _, eq, ne = fn(torch.tensor(0.0))
        self.assertTrue(eq)
        self.assertTrue(ne)

    # =====================================================================
    # NN module comparison (identity-based)
    # =====================================================================

    def test_nn_module_cmp(self):
        m1 = torch.nn.Linear(3, 3)
        m2 = torch.nn.Linear(3, 3)
        self._assert_all_cmp_equals(m1, m1, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(m1, m2, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # SymNode comparison
    # =====================================================================

    def test_symnode_cmp(self):
        def fn(x):
            s = x.shape[0]
            return s == s, s != s, s < 100, s >= 1

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(5))
        self.assertTrue(result[0])
        self.assertFalse(result[1])
        self.assertTrue(result[2])
        self.assertTrue(result[3])

    # =====================================================================
    # OrderedDict comparison (UserDefinedDictVariable)
    # =====================================================================

    def test_ordered_dict_cmp(self):
        """OrderedDict structural equality (order-sensitive)."""
        from collections import OrderedDict

        self._assert_all_sourceless_cmp_equals(
            lambda: OrderedDict(a=1, b=2),
            lambda: OrderedDict(a=1, b=2),
            error_ops=self._ORDERING_OPS,
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: OrderedDict(a=1, b=2),
            lambda: OrderedDict(b=2, a=1),
            error_ops=self._ORDERING_OPS,
        )

    def test_counter_cmp(self):
        """Counter defines Python-level ordering (subset/superset)."""
        from collections import Counter

        self._assert_all_sourceless_cmp_equals(
            lambda: Counter(a=3, b=1),
            lambda: Counter(a=3, b=1, c=1),
        )

    def test_dict_subclass_cmp_bypasses_dunders(self):
        """dict comparison uses C struct access, not __getitem__/__len__."""

        class TrapDict(dict):
            def __getitem__(self, key):
                raise RuntimeError("__getitem__ should not be called")

            def __len__(self):
                raise RuntimeError("__len__ should not be called")

            def __contains__(self, key):
                raise RuntimeError("__contains__ should not be called")

        self._assert_all_sourceless_cmp_equals(
            lambda: TrapDict(a=1, b=2),
            lambda: TrapDict(a=1, b=2),
            error_ops=self._ORDERING_OPS,
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: TrapDict(a=1),
            lambda: TrapDict(a=1, b=2),
            error_ops=self._ORDERING_OPS,
        )

    def test_set_subclass_cmp_bypasses_dunders(self):
        """set comparison uses C struct access, not __len__/__contains__."""

        class TrapSet(set):
            def __len__(self):
                raise RuntimeError("__len__ should not be called")

            def __contains__(self, item):
                raise RuntimeError("__contains__ should not be called")

        self._assert_all_sourceless_cmp_equals(
            lambda: TrapSet({1, 2, 3}),
            lambda: TrapSet({3, 2, 1}),
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: TrapSet({1, 2}),
            lambda: TrapSet({1, 2, 3}),
        )

    # =====================================================================
    # namedtuple comparison (UserDefinedTupleVariable)
    # =====================================================================

    def test_namedtuple_cmp(self):
        """namedtuple structural equality."""
        from collections import namedtuple

        Point = namedtuple("Point", ["x", "y"])

        self._assert_all_sourceless_cmp_equals(lambda: Point(1, 2), lambda: Point(1, 2))
        self._assert_all_sourceless_cmp_equals(lambda: Point(1, 2), lambda: Point(3, 4))

    # =====================================================================
    # MappingProxy comparison (identity-based)
    # =====================================================================

    def test_mappingproxy_cmp(self):
        from types import MappingProxyType

        d = {1: 2}
        mp = MappingProxyType(d)
        self._assert_all_cmp_equals(mp, mp, error_ops=self._ORDERING_OPS)

    def test_mappingproxy_vs_dict(self):
        """MappingProxyType delegates comparison to its underlying mapping."""
        from types import MappingProxyType

        d = {1: "a"}
        p = MappingProxyType({1: "a"})
        self._assert_all_cmp_equals(d, p, error_ops=self._ORDERING_OPS)

    def test_mappingproxy_vs_mappingproxy(self):
        """Two MappingProxyType with equal contents compare equal."""
        from types import MappingProxyType

        a = MappingProxyType({1: "a"})
        b = MappingProxyType({1: "a"})
        self._assert_all_cmp_equals(a, b, error_ops=self._ORDERING_OPS)

    # =====================================================================
    # dict_values comparison (identity-based, no tp_richcompare)
    # =====================================================================

    def test_dict_values_cmp(self):
        """dict_values uses identity comparison (no tp_richcompare)."""

        @torch.compile(backend="eager", fullgraph=True)
        def fn(_):
            d = {1: "a", 2: "b"}
            v = d.values()
            return v == v

        self.assertTrue(fn(torch.tensor(0)))

    # =====================================================================
    # Tuple/list comparison with symbolic elements
    # =====================================================================

    def test_tuple_cmp_symbolic_shapes_same(self):
        """Tuple comparison of symbolic shapes from the same tensor."""

        def fn(x):
            return x.shape == x.shape

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(3, 4))
        self.assertTrue(result)

    def test_tuple_cmp_symbolic_shapes_equal(self):
        """Tuple comparison where symbolic shapes happen to be equal."""

        def fn(x, y):
            return x.shape == y.shape

        result = torch.compile(fn, backend="eager", fullgraph=True)(
            torch.randn(3, 4), torch.randn(3, 4)
        )
        self.assertTrue(result)

    def test_tuple_cmp_symbolic_shapes_ne(self):
        """Tuple != comparison with symbolic shapes."""

        def fn(x, y):
            if x.shape != y.shape:
                return x + 1
            return x + 2

        x = torch.randn(3, 4)
        result = torch.compile(fn, backend="eager")(x, torch.randn(3, 4))
        self.assertEqual(result, x + 2)

    def test_tuple_cmp_symbolic_shapes_dynamic(self):
        """Tuple comparison with fully dynamic shapes produces symbolic result."""

        def fn(x, y):
            if x.shape != y.shape:
                return x + 1
            return x + 2

        x = torch.randn(3, 4)
        result = torch.compile(fn, backend="eager", dynamic=True)(x, torch.randn(3, 4))
        self.assertEqual(result, x + 2)

    def test_list_cmp_symbolic_shapes(self):
        """List comparison with symbolic shape elements."""

        def fn(x, y):
            a = list(x.shape)
            b = list(y.shape)
            if a != b:
                return x + 1
            return x + 2

        x = torch.randn(3, 4)
        result = torch.compile(fn, backend="eager")(x, torch.randn(3, 4))
        self.assertEqual(result, x + 2)

    def test_tuple_cmp_symbolic_shapes_fullgraph(self):
        """Shape tuple eq/ne with fullgraph=True: no graph break needed."""

        def fn(x, y):
            return x.shape == y.shape, x.shape != y.shape

        eq, ne = torch.compile(fn, backend="eager", fullgraph=True)(
            torch.randn(3, 4), torch.randn(3, 4)
        )
        self.assertTrue(eq)
        self.assertFalse(ne)

    def test_tuple_cmp_symbolic_mixed_constant(self):
        """Tuple with mix of constant and symbolic elements."""

        def fn(x):
            a = (1, x.shape[0])
            b = (1, x.shape[0])
            return a == b

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(5))
        self.assertTrue(result)

    def test_tuple_cmp_symbolic_shapes_ordering(self):
        """Tuple ordering (>=, <=, >, <) with symbolic shape elements."""

        def fn(x):
            return x.shape >= (3, 4), x.shape <= (3, 4), x.shape > (2, 5)

        ge, le, gt = torch.compile(fn, backend="eager")(torch.randn(3, 4))
        self.assertTrue(ge)
        self.assertTrue(le)
        self.assertTrue(gt)

    def test_tuple_cmp_symbolic_shapes_ordering_two_tensors(self):
        """Ordering between two tensor shapes."""

        def fn(x, y):
            return x.shape >= y.shape, x.shape < y.shape, x.shape == y.shape

        ge, lt, eq = torch.compile(fn, backend="eager")(
            torch.randn(3, 4), torch.randn(3, 5)
        )
        self.assertFalse(ge)
        self.assertTrue(lt)
        self.assertFalse(eq)

    # =====================================================================
    # Sourceless torch.Size
    # =====================================================================

    def test_sourceless_torch_size(self):
        self._assert_all_sourceless_cmp_equals(
            lambda: torch.Size([1, 2, 3]),
            lambda: torch.Size([1, 2, 3]),
        )
        self._assert_all_sourceless_cmp_equals(
            lambda: torch.Size([1, 2]),
            lambda: torch.Size([1, 3]),
        )

    # =====================================================================
    # Pybind11 enum comparison (DispatchKey, TransformType)
    # =====================================================================

    def test_pybind11_enum_cmp(self):
        """Pybind11 enums with C-level __eq__: constant-folded via allowlist."""
        dk_cpu = torch.DispatchKey.CPU
        dk_cuda = torch.DispatchKey.CUDA
        self._assert_all_cmp_equals(dk_cpu, dk_cpu, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(dk_cpu, dk_cuda, error_ops=self._ORDERING_OPS)

    def test_pybind11_enum_non_singleton(self):
        """Pybind11 enum values returned from C++ may not be the cached singleton."""
        ks = torch._C.DispatchKeySet(torch.DispatchKey.CPU)
        dk = ks.highestPriorityTypeId()
        self._assert_all_cmp_equals(
            dk, torch.DispatchKey.CPU, error_ops=self._ORDERING_OPS
        )

    # =====================================================================
    # OrderedSet comparison
    # =====================================================================

    def test_ordered_set_cmp_equal(self):
        """OrderedSet vs OrderedSet: structural equality via SetVariable."""
        from torch.utils._ordered_set import OrderedSet

        self._assert_all_sourceless_cmp_equals(
            lambda: OrderedSet([1, 2, 3]),
            lambda: OrderedSet([3, 2, 1]),
        )

    def test_ordered_set_cmp_subset(self):
        from torch.utils._ordered_set import OrderedSet

        self._assert_all_sourceless_cmp_equals(
            lambda: OrderedSet([1, 2]),
            lambda: OrderedSet([1, 2, 3]),
        )

    def test_ordered_set_vs_set(self):
        """OrderedSet vs plain set: cross-type accepted by SetVariable."""
        from torch.utils._ordered_set import OrderedSet

        self._assert_all_sourceless_cmp_equals(
            lambda: OrderedSet([1, 2, 3]),
            lambda: {3, 2, 1},
        )

    # =====================================================================
    # UserDefinedSetVariable cross-type comparison
    # =====================================================================

    def test_user_defined_set_cmp(self):
        """class MySet(set) vs MySet: unwraps to SetVariable."""

        class MySet(set):
            pass

        self._assert_all_sourceless_cmp_equals(
            lambda: MySet({1, 2, 3}),
            lambda: MySet({3, 2, 1}),
        )

    def test_user_defined_set_vs_plain_set(self):
        """class MySet(set) vs set: cross-type comparison."""

        class MySet(set):
            pass

        self._assert_all_sourceless_cmp_equals(
            lambda: MySet({1, 2, 3}),
            lambda: {3, 2, 1},
        )

    def test_user_defined_set_vs_frozenset(self):
        class MySet(set):
            pass

        self._assert_all_sourceless_cmp_equals(
            lambda: MySet({1, 2}),
            lambda: frozenset({1, 2, 3}),
        )

    # =====================================================================
    # IS_OP (is / is not)
    # =====================================================================

    def test_is_op(self):
        """IS_OP dispatches directly, not through COMPARE_OP's graph-break wrapper."""
        a = [1, 2, 3]

        def fn(x, obj):
            return obj is None, obj is not None, x is x

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0), a)
        self.assertEqual(result, (False, True, True))

    # =====================================================================
    # Opaque object comparison (CustomClassObjectVariable)
    # =====================================================================

    def test_opaque_object_cmp(self):
        """Opaque objects use value-based __eq__, not identity."""
        a1 = _OpaqueVal(1)
        a2 = _OpaqueVal(1)
        b = _OpaqueVal(2)
        self._assert_all_cmp_equals(a1, a2, error_ops=self._ORDERING_OPS)
        self._assert_all_cmp_equals(a1, b, error_ops=self._ORDERING_OPS)

    def test_opaque_object_tuple_cmp(self):
        """Tuple of opaque objects: mirrors DTensor's placements comparison."""
        p1 = (_OpaqueVal(1), _OpaqueVal(2))
        p2 = (_OpaqueVal(1), _OpaqueVal(2))
        p3 = (_OpaqueVal(1), _OpaqueVal(3))

        for op in (operator.eq, operator.ne):
            with self.subTest(op=op.__name__):
                self._assert_cmp_equals(p1, p2, op)
            torch._dynamo.reset()
            with self.subTest(op=op.__name__, args="diff"):
                self._assert_cmp_equals(p1, p3, op)
            torch._dynamo.reset()

    # =====================================================================
    # GetAttrVariable resolution
    # =====================================================================

    def test_getattr_bound_method_cmp(self):
        """tensor.data_ptr == captured_data_ptr after graph break."""
        t = torch.randn(5, 5)
        data_ptr = t.data_ptr

        cnt = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnt)
        def fn(copy, dp):
            return copy.data_ptr == dp

        self.assertTrue(fn(t, data_ptr))

    # =====================================================================
    # Higher-order operator comparison (TorchHigherOrderOperatorVariable)
    # =====================================================================

    def test_hop_eq(self):
        def fn():
            return (
                torch._higher_order_ops.flex_attention
                == torch._higher_order_ops.flex_attention
            )

        expected = fn()
        result = torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertEqual(result, expected)

    def test_hop_ne(self):
        def fn():
            return (
                torch._higher_order_ops.flex_attention != torch._higher_order_ops.cond
            )

        expected = fn()
        result = torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertEqual(result, expected)

    # =====================================================================
    # Context manager comparison (ContextWrappingVariable)
    # =====================================================================

    def test_grad_mode_eq_self(self):
        a = torch.no_grad()
        self._assert_all_cmp_equals(a, a, error_ops=self._ORDERING_OPS)

    def test_inference_mode_eq_self(self):
        a = torch.inference_mode()
        self._assert_all_cmp_equals(a, a, error_ops=self._ORDERING_OPS)

    def test_grad_mode_eq_different_graph_breaks(self):
        from torch._dynamo.exc import Unsupported

        def fn():
            a = torch.no_grad()
            b = torch.no_grad()
            return a == b

        with self.assertRaisesRegex(Unsupported, "richcompare identity fallback"):
            torch.compile(fn, backend="eager", fullgraph=True)()

    def test_inference_mode_ne_different_graph_breaks(self):
        from torch._dynamo.exc import Unsupported

        def fn():
            a = torch.inference_mode()
            b = torch.inference_mode()
            return a != b

        with self.assertRaisesRegex(Unsupported, "richcompare identity fallback"):
            torch.compile(fn, backend="eager", fullgraph=True)()

    # =====================================================================
    # Iterator comparison (IteratorVariable)
    # =====================================================================

    def test_zip_iterator_eq_self(self):
        def fn(a, b):
            z1 = zip(a, b)
            return z1 == z1, z1 != z1

        expected = fn([1, 2], [3, 4])
        result = torch.compile(fn, backend="eager", fullgraph=True)([1, 2], [3, 4])
        self.assertEqual(result, expected)

    def test_map_iterator_eq_self(self):
        def fn(a):
            m1 = map(lambda x: x + 1, a)  # noqa: C417
            return m1 == m1, m1 != m1

        expected = fn([1, 2])
        result = torch.compile(fn, backend="eager", fullgraph=True)([1, 2])
        self.assertEqual(result, expected)

    def test_zip_iterator_eq_different_graph_breaks(self):
        from torch._dynamo.exc import Unsupported

        def fn(a, b):
            z1 = zip(a, b)
            z2 = zip(a, b)
            return z1 == z2

        with self.assertRaisesRegex(Unsupported, "richcompare identity fallback"):
            torch.compile(fn, backend="eager", fullgraph=True)([1, 2], [3, 4])

    def test_map_iterator_ne_different_graph_breaks(self):
        from torch._dynamo.exc import Unsupported

        def fn(a):
            m1 = map(lambda x: x + 1, a)  # noqa: C417
            m2 = map(lambda x: x + 1, a)  # noqa: C417
            return m1 != m2

        with self.assertRaisesRegex(Unsupported, "richcompare identity fallback"):
            torch.compile(fn, backend="eager", fullgraph=True)([1, 2])

    # =====================================================================
    # itertools module comparison (ItertoolsVariable)
    # =====================================================================

    def test_itertools_eq(self):
        import itertools

        def fn():
            return itertools == itertools

        expected = fn()
        result = torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertEqual(result, expected)

    # =====================================================================
    # NaN identity in containers (followups)
    # =====================================================================

    def test_identity_of_constant_subclass(self):
        class Index(int):
            pass

        def fn(x, value):
            return x + (value is value)

        x = torch.ones(1)
        item = Index(5)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, item), fn(x, item))

    def test_nan_identity_changes(self):
        def fn(x, a, b):
            return x + 1 if a is b else x - 1

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        a, b = float("nan"), float("nan")
        for left, right in ((a, a), (a, b), (b, b)):
            self.assertEqual(compiled(x, left, right), fn(x, left, right))
        self.assertEqual(counter.frame_count, 2)

    def test_list_nan_identity(self):
        """NaN element identity: [nan] == [nan] is True, [nan] <= [nan] is True."""
        nan = float("nan")
        lst = [nan]
        self._assert_all_cmp_equals(lst, lst)

    def test_list_nan_different_objects(self):
        """Different NaN objects: [float('nan')] == [float('nan')] is False."""

        def fn():
            return [float("nan")] == [float("nan")]

        expected = fn()
        result = torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertEqual(result, expected)

    def test_tuple_nan_identity(self):
        """NaN element identity in tuples."""
        nan = float("nan")

        def fn(a, b):
            return a == b, a != b

        expected = fn((nan,), (nan,))
        result = torch.compile(fn, backend="eager", fullgraph=True)((nan,), (nan,))
        self.assertEqual(result, expected)

    def test_dict_nan_identity(self):
        """Dict value NaN identity: {k: nan} == {k: nan} is True."""
        nan = float("nan")

        def fn(a, b):
            return a == b, a != b

        expected = fn({"k": nan}, {"k": nan})
        result = torch.compile(fn, backend="eager", fullgraph=True)(
            {"k": nan}, {"k": nan}
        )
        self.assertEqual(result, expected)

    def test_dict_nan_different_objects(self):
        """Different NaN value objects in dicts compare as not equal."""

        def fn():
            return {"k": float("nan")} == {"k": float("nan")}

        expected = fn()
        result = torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertEqual(result, expected)

    def test_contains_nan_identity(self):
        """NaN in list: nan in [nan] is True (identity shortcut)."""
        nan = float("nan")

        def fn(lst, x):
            return x in lst

        expected = fn([nan, 1, 2], nan)
        result = torch.compile(fn, backend="eager", fullgraph=True)([nan, 1, 2], nan)
        self.assertEqual(result, expected)

    def test_contains_nan_different_objects(self):
        """Different NaN objects: float('nan') in [float('nan')] is False."""

        def fn():
            return float("nan") in [float("nan"), 1, 2]

        expected = fn()
        result = torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertEqual(result, expected)

    # =====================================================================
    # Subclass custom __eq__ (followups)
    # =====================================================================

    def test_set_subclass_custom_eq(self):
        """set subclass with custom __eq__ must use the custom method."""

        class MySet(set):
            def __eq__(self, other):
                return "custom_eq"

            def __ne__(self, other):
                return "custom_ne"

            def __hash__(self):
                return 0

        def fn(s1, s2):
            return (s1 == s2, s1 != s2)

        s1 = {1, 2, 3}
        s2 = MySet({1, 2, 3})
        expected = fn(s1, s2)
        torch._dynamo.reset()
        result = torch.compile(fn, backend="eager", fullgraph=True)(s1, s2)
        self.assertEqual(result, expected)

    def test_set_subclass_custom_eq_reversed(self):
        """MySet == set uses subclass priority."""

        class MySet(set):
            def __eq__(self, other):
                return "custom_eq"

            def __hash__(self):
                return 0

        def fn(s1, s2):
            return s2 == s1

        s1 = MySet({1, 2, 3})
        s2 = {1, 2, 3}
        expected = fn(s1, s2)
        torch._dynamo.reset()
        result = torch.compile(fn, backend="eager", fullgraph=True)(s1, s2)
        self.assertEqual(result, expected)

    def test_tuple_subclass_custom_eq(self):
        """tuple subclass with custom __eq__ must use the custom method."""

        class MyTuple(tuple):  # noqa: SLOT001
            def __eq__(self, other):
                return "custom_eq"

            def __hash__(self):
                return 0

        def fn(t1, t2):
            return t1 == t2

        t1 = (1, 2, 3)
        t2 = MyTuple((1, 2, 3))
        expected = fn(t1, t2)
        torch._dynamo.reset()
        result = torch.compile(fn, backend="eager", fullgraph=True)(t1, t2)
        self.assertEqual(result, expected)

    def test_tuple_subclass_inherited_eq(self):
        """tuple subclass without __eq__ uses tuple's comparison."""

        class MyTuple(tuple):  # noqa: SLOT001
            pass

        def fn(t1, t2):
            return t1 == t2, t1 != t2, t1 < t2

        t1 = MyTuple((1, 2, 3))
        t2 = MyTuple((1, 2, 4))
        expected = fn(t1, t2)
        torch._dynamo.reset()
        result = torch.compile(fn, backend="eager", fullgraph=True)(t1, t2)
        self.assertEqual(result, expected)

    def test_set_subclass_inherited_eq(self):
        """set subclass without __eq__ uses set's comparison."""

        class MySet(set):
            pass

        def fn(s1, s2):
            return s1 == s2, s1 != s2, s1 < s2

        s1 = MySet({1, 2})
        s2 = MySet({1, 2, 3})
        expected = fn(s1, s2)
        torch._dynamo.reset()
        result = torch.compile(fn, backend="eager", fullgraph=True)(s1, s2)
        self.assertEqual(result, expected)

    def test_set_subclass_inherited_cmp_uses_internal_contents(self):
        class LyingSet(set):
            def __iter__(self):
                return iter([99])

            def __len__(self):
                raise RuntimeError("__len__ should not be called")

            def __contains__(self, item):
                raise RuntimeError("__contains__ should not be called")

        class LyingFrozenSet(frozenset):
            def __iter__(self):
                return iter([99])

            def __len__(self):
                raise RuntimeError("__len__ should not be called")

            def __contains__(self, item):
                raise RuntimeError("__contains__ should not be called")

        def fn(x, a, b):
            offset = 0
            comparisons = (
                a == b,
                b == a,
                a != b,
                b != a,
                a <= b,
                b <= a,
                a < b,
                b < a,
                a >= b,
                b >= a,
                a > b,
                b > a,
            )
            for i, pred in enumerate(comparisons):
                if pred:
                    offset += 1 << i
            return x + offset

        cases = (
            ({1, 2, 3}, LyingSet({1, 2, 3})),
            (LyingSet({1, 2, 3}), {1, 2, 3}),
            (LyingSet({1, 2}), LyingSet({1, 2, 3})),
            ({1, 2, 3}, LyingFrozenSet({1, 2, 3})),
        )

        def base_len(obj):
            if isinstance(obj, set):
                return set.__len__(obj)
            return frozenset.__len__(obj)

        for a, b in cases:
            with self.subTest(a=type(a), b=type(b), sizes=(base_len(a), base_len(b))):
                x = torch.ones(())
                expected = fn(x, a, b)
                cnt = torch._dynamo.testing.CompileCounter()
                opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
                self.assertEqual(opt_fn(x, a, b), expected)
                self.assertEqual(opt_fn(x, a, b), expected)
                self.assertEqual(cnt.frame_count, 1)
            torch._dynamo.reset()

    # =====================================================================
    # Tensor vs non-proxyable types (followups)
    # =====================================================================

    def test_tensor_eq_user_defined_object(self):
        """tensor == UserDefinedObject() should return False (identity fallback)."""

        class MyObj:
            pass

        def fn(t):
            return t == MyObj()

        t = torch.randn(3)
        expected = fn(t)
        result = torch.compile(fn, backend="eager", fullgraph=True)(t)
        self.assertEqual(result, expected)

    def test_tensor_ne_user_defined_object(self):
        class MyObj:
            pass

        def fn(t):
            return t != MyObj()

        t = torch.randn(3)
        expected = fn(t)
        result = torch.compile(fn, backend="eager", fullgraph=True)(t)
        self.assertEqual(result, expected)

    # =====================================================================
    # DispatchKeySet comparison (followups)
    # =====================================================================

    def test_dispatch_key_set_eq(self):
        from torch._C import DispatchKey, DispatchKeySet

        def fn(a, b):
            return a == b

        ks1 = DispatchKeySet(DispatchKey.CPU)
        ks2 = DispatchKeySet(DispatchKey.CPU)
        expected = fn(ks1, ks2)
        result = torch.compile(fn, backend="eager", fullgraph=True)(ks1, ks2)
        self.assertEqual(result, expected)

    def test_dispatch_key_set_ne(self):
        from torch._C import DispatchKey, DispatchKeySet

        def fn(a, b):
            return a != b

        ks1 = DispatchKeySet(DispatchKey.CPU)
        ks2 = DispatchKeySet(DispatchKey.CUDA)
        expected = fn(ks1, ks2)
        result = torch.compile(fn, backend="eager", fullgraph=True)(ks1, ks2)
        self.assertEqual(result, expected)

    def test_unbound_builtin_cmp_dunder(self):
        """type.__cmp__(a, b) invokes only the left type's slot (may be
        NotImplemented) rather than the full comparison protocol."""

        def fn():
            return (
                complex.__eq__(1 + 1j, 1 + 1j),
                complex.__eq__(1 + 1j, 2 + 2j),
                complex.__eq__(1 + 1j, 2),
                complex.__ne__(1 + 1j, 1 + 1j),
                complex.__eq__(1 + 1j, None),
                complex.__lt__(1 + 1j, 2 + 2j),
                int.__eq__(1, 1),
                int.__lt__(1, 2),
                int.__eq__(1, None),
                float.__eq__(1.0, 2.0),
                float.__lt__(1.0, 2.0),
                str.__eq__("a", "a"),
                bool.__eq__(True, 1),
            )

        expected = fn()
        result = torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertEqual(len(expected), len(result))
        for e, r in zip(expected, result):
            self.assertIs(r, e)

    # =====================================================================
    # Default tp_richcompare (object_richcompare on VariableTracker)
    # =====================================================================

    def _assert_fn_matches_eager(self, fn, *args):
        expected = fn(*args)
        result = torch.compile(fn, backend="eager", fullgraph=True)(*args)
        self.assertEqual(result, expected)

    def test_object_richcompare_super(self):
        class Base:
            pass

        class Child(Base):
            def cmp(self):
                s = super(Child, self)  # noqa: UP008
                return s == s, s != s

        self._assert_fn_matches_eager(lambda x: (x + 1, Child().cmp()), torch.ones(1))

    def test_object_richcompare_super_ordering(self):
        class Base:
            pass

        class Child(Base):
            pass

        def fn(x):
            s = super(Child, Child())
            try:
                return s < s
            except TypeError as e:
                return str(e)

        self._assert_fn_matches_eager(fn, torch.ones(1))

    def test_object_richcompare_removable_handle(self):
        x = torch.zeros(3, requires_grad=True)

        def fn(t):
            h = x.register_hook(lambda g: g)
            return t + 1, h == h, h != h

        self._assert_fn_matches_eager(fn, torch.ones(1))

    def test_object_richcompare_random_class(self):
        import random

        self._assert_all_sourceless_cmp_equals(
            lambda: random.Random, lambda: random.Random, error_ops=self._ORDERING_OPS
        )
        self._assert_fn_matches_eager(lambda: random.Random != int)  # noqa: E721

    def test_object_richcompare_untyped_storage(self):
        def fn(x):
            s = x.untyped_storage()
            return x + 1, s == s, s != s

        self._assert_fn_matches_eager(fn, torch.ones(1))

    def test_object_richcompare_ne_uses_eq_truthiness(self):
        """object.__ne__ inverts PyObject_IsTrue(type(self).__eq__(...))."""

        class Truthy:
            def __init__(self, val):
                self.val = val

            def __bool__(self):
                return self.val

        class EqOnly:
            def __init__(self, val):
                self.val = val

            def __eq__(self, other):
                return Truthy(self.val == other.val)

        a, b, c = EqOnly(1), EqOnly(1), EqOnly(2)

        def fn(x):
            return x + 1, a != b, a != c

        self._assert_fn_matches_eager(fn, torch.ones(1))

    def test_object_richcompare_missing_override_graph_breaks(self):
        import logging

        from torch._dynamo.exc import Unsupported

        class CustomEqLogger(logging.Logger):
            def __eq__(self, other):
                return "custom"

        logger = CustomEqLogger("custom_eq")

        def fn(x):
            return x + 1, logger == logger

        msg = "Missing tp_richcompare_impl override"
        with self.assertRaisesRegex(Unsupported, msg):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))

    def test_object_richcompare_missing_override_graph_breaks_ordering(self):
        import logging

        from torch._dynamo.exc import Unsupported

        class CustomLtLogger(logging.Logger):
            def __lt__(self, other):
                return "custom"

        logger = CustomLtLogger("custom_lt")

        def fn(x):
            return x + 1, logger < logger

        msg = "Missing tp_richcompare_impl override"
        with self.assertRaisesRegex(Unsupported, msg):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))

    def test_object_richcompare_missing_override_graph_breaks_sourceless(self):
        from torch._dynamo.exc import Unsupported

        def fn(x):
            return x + 1, f"{x}" == "tensor([1.])"

        msg = "Missing tp_richcompare_impl override"
        with self.assertRaisesRegex(Unsupported, msg):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))

    def test_object_richcompare_tuple_iterator_source(self):
        def f1():
            pass

        def f2():
            pass

        def fn(it):
            g = next(it)
            return g == g, g != None  # noqa: E711

        expected = fn(iter((f1, f2)))
        result = torch.compile(fn, backend="eager", fullgraph=True)(iter((f1, f2)))
        self.assertEqual(result, expected)

    def test_object_richcompare_torch_function_mode_stack(self):
        from torch.overrides import _get_current_function_mode_stack

        class Mode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        def fn(x):
            stack = _get_current_function_mode_stack()
            return x + 1, stack[0] == stack[0], stack[0] != None  # noqa: E711

        with Mode():
            self._assert_fn_matches_eager(fn, torch.ones(1))

    def test_wrapped_skip_function_dunder_eq(self):
        import time

        def fn():
            w = torch.no_grad()(time.time)
            return w.__eq__(w), w.__ne__(w), w == w, w != w

        self._assert_fn_matches_eager(fn)

    def test_skip_function_richcompare(self):
        import random

        r = random.Random()
        # Equal but not identical: tests value comparison, not identity.
        a, b = r.random, r.random
        self.assertIsNot(a, b)
        self._assert_all_cmp_equals(a, b, error_ops=self._ORDERING_OPS)

    def test_int_subclass_eq_sees_traced_attributes(self):
        # int subclass instances are ConstantVariables; their __eq__/__lt__
        # must be traced, not run on the real objects, which lack the
        # attribute writes made in the graph.
        class C(int):
            def __new__(cls, foo):
                self = int.__new__(cls)
                self.foo = foo
                return self

            def __eq__(self, other):
                return self.foo == other.foo

            def __lt__(self, other):
                return self.foo < other.foo

            __hash__ = int.__hash__

        def fn(t, a):
            b = C(2)
            a.foo = 2
            return t + 1, a == b, b == a, a < b, C(1) < b, a != C(3)

        def fn_inputs(t, a, b):
            a.foo = 2
            return t + 1, a == b, a < b

        # Fresh inputs per run, so the compiled run starts from foo=1.
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(torch.ones(1), C(1)), fn(torch.ones(1), C(1)))
        opt_fn_inputs = torch.compile(fn_inputs, backend="eager", fullgraph=True)
        self.assertEqual(
            opt_fn_inputs(torch.ones(1), C(1), C(2)),
            fn_inputs(torch.ones(1), C(1), C(2)),
        )

    def test_int_subclass_eq_from_unrelated_class(self):
        # bpo-37619: a slot wrapper taken from another class raises TypeError.
        class A(int):
            __eq__ = str.__eq__

        def fn(t, a):
            try:
                a == a  # noqa: B015
            except TypeError as e:
                return t + 1, str(e)
            return t + 1, None

        self._assert_fn_matches_eager(fn, torch.ones(1), A())

    def test_torch_version_compare_with_non_version(self):
        # TorchVersion falls back to str comparison for a string that is not
        # a version.
        def fn(t):
            v = torch.__version__
            return t + 1, v == "parrot", v != "N/A", v >= "2.1"

        self._assert_fn_matches_eager(fn, torch.ones(1))


# =====================================================================
# Event comparison (EventVariable)
# =====================================================================


class TestEventComparisonDevice(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_accelerator_event_eq(self, device):
        def fn(e1, e2):
            return e1 == e2, e1 != e2, e1 == e1

        # torch.Event(device=device) and torch.<device>.Event() are
        # different classes; test both to ensure Dynamo handles them
        # correctly.
        def Event():
            return torch.Event(device=device)

        def DeviceEvent():
            return torch.get_device_module(device).Event()

        for EventFactory in (Event, DeviceEvent):
            e1 = EventFactory()
            e2 = EventFactory()
            expected = fn(e1, e2)
            result = torch.compile(fn, backend="eager", fullgraph=True)(e1, e2)
            self.assertEqual(result, expected)


instantiate_device_type_tests(TestEventComparisonDevice, globals(), except_for="cpu")


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
