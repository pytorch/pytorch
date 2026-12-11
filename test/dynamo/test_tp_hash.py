# Owner(s): ["module: dynamo"]
"""Tests for tp_hash_impl: unified hash() / __hash__ protocol in Dynamo."""

import sys
import unittest
import weakref

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


@instantiate_parametrized_tests
class TpHashTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _assert_hash_equals(self, value):
        """Assert Dynamo's hash(value) matches eager Python's hash(value)."""
        expected = hash(value)

        def fn(_):
            return hash(value)

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, expected)

    def _assert_hash_raises(self, make_value, *, expect_msg):
        """Assert hash(make_value()) raises TypeError with expect_msg under Dynamo."""

        def fn(_):
            try:
                return hash(make_value())
            except TypeError as e:
                return str(e)

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertIn(expect_msg, result)

    # --- Constants (ConstantVariable) ---

    def test_hash_int(self):
        self._assert_hash_equals(42)

    def test_hash_str(self):
        self._assert_hash_equals("hello")

    def test_hash_bool(self):
        self._assert_hash_equals(True)

    def test_hash_none(self):
        self._assert_hash_equals(None)

    def test_hash_float(self):
        self._assert_hash_equals(3.14)

    # --- Tuples (TupleVariable) ---

    def test_hash_tuple(self):
        self._assert_hash_equals((1, 2, 3))

    def test_hash_tuple_strings(self):
        self._assert_hash_equals(("hello", "world"))

    def test_hash_tuple_mixed(self):
        self._assert_hash_equals((1, "hello", 3.14, None, True))

    def test_hash_empty_tuple(self):
        self._assert_hash_equals(())

    def test_hash_nested_tuple(self):
        self._assert_hash_equals(((1, 2), (3, 4)))

    def test_hash_tuple_with_tensor(self):
        """Tuple containing a tensor exercises the _RawHash fallback path
        (not the constant fast-path), and the hash is consistent."""
        t = torch.tensor([1.0])

        def fn(x):
            tup = (1, "hello", t)
            return hash(tup) == hash(tup)

        self.assertTrue(
            torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        )

    def test_hash_tuple_with_tensor_as_dict_key(self):
        """Tuple containing a tensor can be used as a dict key."""
        t = torch.tensor([1.0])

        def fn(x):
            tup = (1, "hello", t)
            d = {tup: 99}
            return d[tup]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 99)

    def test_hash_torch_size(self):
        self._assert_hash_equals(torch.Size([1, 2, 3]))

    def test_hash_torch_size_from_shape(self):
        """hash(x.shape) where shape items are symbolic, not plain constants."""

        def fn(x):
            s = x.shape
            d = {}
            d[s] = 42
            return d[s]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(3, 4))
        self.assertEqual(result, 42)

    # --- Frozenset (FrozensetVariable) ---

    def test_hash_frozenset(self):
        self._assert_hash_equals(frozenset({1, 2, 3}))

    def test_hash_empty_frozenset(self):
        self._assert_hash_equals(frozenset())

    def test_hash_frozenset_with_tensor(self):
        """Frozenset containing a tensor exercises the _RawHash fallback."""
        t = torch.tensor(1.0)

        def fn(x):
            fs = frozenset({1, 2, t})
            return hash(fs) == hash(fs)

        self.assertTrue(
            torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        )

    # --- Range (RangeVariable) ---

    def test_hash_range(self):
        self._assert_hash_equals(range(10))

    def test_hash_range_with_step(self):
        self._assert_hash_equals(range(0, 10, 2))

    def test_hash_empty_range(self):
        self._assert_hash_equals(range(0))

    def test_hash_single_element_range(self):
        self._assert_hash_equals(range(1))

    # --- Slice (SliceVariable) ---

    def test_hash_slice(self):
        """SliceVariable: CPython slicehash (hashable in 3.12+)."""
        if sys.version_info >= (3, 12):
            self._assert_hash_equals(slice(1, 10, 2))
        else:
            self._assert_hash_raises(
                lambda: slice(1, 10, 2), expect_msg="unhashable type: 'slice'"
            )

    # --- Unhashable types raise TypeError ---

    def test_hash_list_raises(self):
        self._assert_hash_raises(lambda: [1, 2], expect_msg="unhashable type: 'list'")

    def test_hash_dict_raises(self):
        self._assert_hash_raises(lambda: {1: 2}, expect_msg="unhashable type: 'dict'")

    def test_hash_set_raises(self):
        self._assert_hash_raises(lambda: {1, 2}, expect_msg="unhashable type: 'set'")

    def test_hash_deque_raises(self):
        from collections import deque

        self._assert_hash_raises(
            lambda: deque([1, 2]), expect_msg="unhashable type: 'deque'"
        )

    def test_hash_mappingproxy_raises(self):
        import types

        self._assert_hash_raises(
            lambda: types.MappingProxyType({1: 2}),
            expect_msg="unhashable type: 'dict'",
        )

    def test_hash_tuple_with_list_raises(self):
        self._assert_hash_raises(
            lambda: ([1, 2], 3), expect_msg="unhashable type: 'list'"
        )

    def test_hash_tuple_with_dict_raises(self):
        self._assert_hash_raises(
            lambda: (1, {2: 3}), expect_msg="unhashable type: 'dict'"
        )

    # --- Dict views ---

    def test_hash_dict_keys_raises(self):
        self._assert_hash_raises(
            lambda: {1: 2}.keys(), expect_msg="unhashable type: 'dict_keys'"
        )

    def test_hash_dict_items_raises(self):
        self._assert_hash_raises(
            lambda: {1: 2}.items(), expect_msg="unhashable type: 'dict_items'"
        )

    def test_hash_dict_values(self):
        """dict_values IS hashable (identity hash) — unlike dict_keys/dict_items,
        it does not define __eq__, so CPython does not set __hash__ = None.

        https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L6630
        """
        d = {1: 2, 3: 4}
        self._assert_hash_equals(d.values())
        counter = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(x, view):
            return x + 1, hash(view)

        x = torch.tensor(0)
        for view in (d.values(), d.values()):
            self.assertEqual(fn(x, view), (x + 1, hash(view)))
        self.assertEqual(counter.frame_count, 1)

    # --- Tensor (TensorVariable) ---

    def test_hash_tensor_as_dict_key(self):
        """hash(tensor) works for dict key usage."""
        t = torch.tensor([1.0, 2.0])

        def fn(x):
            d = {t: 42}
            return d[t]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 42)

    def test_hash_tensor_consistent(self):
        """hash(tensor) is consistent across calls within a compiled function."""
        t = torch.tensor([1.0, 2.0])

        def fn(x):
            return hash(t) == hash(t)

        self.assertTrue(
            torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        )

    def test_hash_tensor_return_graph_breaks(self):
        """Returning hash(tensor) graph-breaks — tensor hash is fake."""
        from torch._dynamo.exc import Unsupported

        t = torch.tensor([1.0, 2.0])

        def fn(x):
            return hash(t)

        with self.assertRaisesRegex(Unsupported, "compile-time-only hash value"):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))

    # --- SymNodeVariable ---

    def test_hash_symbolic_int(self):
        """hash() on a symbolic int specializes the value."""

        def fn(x):
            s = x.shape[0]
            d = {s: 99}
            return d[s]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(5))
        self.assertEqual(result, 99)

    # --- Functions ---

    def test_hash_function(self):
        def my_func():
            pass

        def fn(x):
            d = {my_func: 42}
            return d[my_func]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 42)

    def test_hash_lambda(self):
        my_lambda = lambda: None  # noqa: E731

        def fn(x):
            d = {my_lambda: 42}
            return d[my_lambda]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 42)

    # --- User-defined classes ---

    def test_hash_user_object_default(self):
        """Class without __hash__ override uses identity hash."""

        class MyClass:
            pass

        obj = MyClass()
        obj.__hash__ = lambda: 13  # hash() ignores attributes on the instance

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, obj, expected):
            return x + (1 if hash(obj) == expected else 2), hash(obj)

        x = torch.tensor(0)
        original = hash(obj)
        self.assertEqual(fn(x, obj, original), (x + 1, original))
        MyClass.__hash__ = lambda self: 13
        self.assertEqual(fn(x, obj, original), (x + 2, 13))

    def test_hash_user_class_custom_hash(self):
        """Class with custom __hash__ is traced into, no graph break."""

        class MyObj:
            def __init__(self, x):
                self.x = x

            def __hash__(self):
                return self.x * 31

        self._assert_hash_equals(MyObj(7))

    @parametrize(
        "value",
        [
            -1,
            -2,
            0,
            1,
            sys.maxsize,
            -sys.maxsize - 1,
            sys.hash_info.modulus,
            sys.maxsize + 1,
            -sys.maxsize - 2,
            2**100,
            -(2**100),
        ],
    )
    def test_custom_hash_normalization(self, value):
        class CustomHash:
            def __hash__(self):
                return value

        def fn(x, obj):
            return x + 1, hash(obj), obj.__hash__()

        x = torch.ones(1)
        obj = CustomHash()
        expected = fn(x, obj)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, obj), expected)
        self.assertEqual(expected[2], value)

    @parametrize("value", [-1, 2**100, -(2**100)])
    def test_custom_hash_normalization_container_lookup(self, value):
        class CustomHash:
            def __hash__(self):
                return value

            def __eq__(self, other):
                return other == normalized

        normalized = hash(CustomHash())
        obj = CustomHash()

        def fn(x, obj):
            return (
                x + {obj: 7}.get(normalized, 0),
                normalized in {obj},
                obj in {normalized},
                {normalized: 9}.get(obj, 0),
            )

        x = torch.ones(1)
        expected = fn(x, obj)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, obj), expected)
        self.assertEqual(expected[1:], (True, True, 9))

    @torch._dynamo.config.patch(assume_static_by_default=False)
    def test_custom_hash_normalization_symbolic(self):
        class ShapeHash:
            def __init__(self, tensor):
                self.tensor = tensor

            def __hash__(self):
                return self.tensor.size(0) - 6

        def fn(x):
            return x + 1, hash(ShapeHash(x))

        x = torch.ones(5)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))
        self.assertEqual(fn(x)[1], -2)

    @parametrize("value", [-1, sys.maxsize, 2**100])
    def test_custom_hash_int_subclass_ignores_overrides(self, value):
        class HashInt(int):
            def __index__(self):
                raise AssertionError("must not call __index__")

            def __hash__(self):
                raise AssertionError("must not call returned int's __hash__")

        returned = HashInt(value)

        class CustomHash:
            def __hash__(self):
                return returned

        obj = CustomHash()

        def fn(x, obj):
            return x + 1, hash(obj)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, obj), fn(x, obj))

    def test_custom_hash_normalizer_bypasses_int_override(self):
        from torch._dynamo.variables.user_defined import _normalize_custom_hash

        class HashInt(int):
            def __int__(self):
                raise AssertionError("must not call __int__")

            def __index__(self):
                raise AssertionError("must not call __index__")

            def __hash__(self):
                raise AssertionError("must not call returned int's __hash__")

        for value in (-1, sys.maxsize, 2**100):
            expected = -2 if value == -1 else value
            if value > sys.maxsize:
                expected = int.__hash__(value)
            self.assertEqual(_normalize_custom_hash(HashInt(value)), expected)

    def test_hash_user_class_custom_hash_as_dict_key(self):
        """Custom __hash__ works for dict key usage."""

        class MyKey:
            def __init__(self, v):
                self.v = v

            def __hash__(self):
                return hash(self.v)

            def __eq__(self, other):
                return isinstance(other, MyKey) and self.v == other.v

        key = MyKey(42)

        def fn(x):
            d = {key: 99}
            return d[key]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 99)

    def test_hash_user_class_unhashable(self):
        """Class with __hash__ = None raises TypeError."""

        class Unhashable:
            __hash__ = None

        obj = Unhashable()
        self._assert_hash_raises(
            lambda: obj, expect_msg="unhashable type: 'Unhashable'"
        )

    def test_hash_user_class_eq_without_hash(self):
        """Class with __eq__ but no __hash__ is unhashable (CPython sets __hash__=None)."""

        class EqOnly:
            def __eq__(self, other):
                return True

        obj = EqOnly()
        self._assert_hash_raises(lambda: obj, expect_msg="unhashable type: 'EqOnly'")

    def test_hash_object_created_in_compile_region(self):
        """hash() on an object created inside torch.compile uses VT identity."""

        class MyObj:
            pass

        def fn(x):
            obj = MyObj()
            d = {obj: 42}
            return d[obj]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 42)

    def test_hash_custom_hash_returns_fake_id(self):
        """Custom __hash__ returning id() of sourceless object: no graph break."""

        class HashByInnerID:
            def __init__(self):
                self.data = []

            def __hash__(self):
                return id(self.data)

        def fn(x):
            a = HashByInnerID()
            b = HashByInnerID()
            d = {a: 1, b: 2}
            return d[a] + d[b]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 3)

    @torch._dynamo.config.patch(assume_static_by_default=False)
    def test_hash_custom_hash_returns_symnode(self):
        """Custom __hash__ returning a dynamic shape: specializes, no graph break."""

        class ShapeHash:
            def __init__(self, t):
                self.t = t

            def __hash__(self):
                return self.t.shape[0]

        def fn(x):
            obj = ShapeHash(x)
            d = {obj: 42}
            return d[obj]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(5))
        self.assertEqual(result, 42)

    def test_hash_custom_hash_non_int_raises(self):
        """Custom __hash__ returning a non-int raises TypeError."""

        class BadHash:
            def __hash__(self):
                return "not an int"  # noqa: PLE0309

        obj = BadHash()
        self._assert_hash_raises(
            lambda: obj,
            expect_msg="__hash__ method should return an integer",
        )

    def test_hash_custom_hash_c_tp_hash(self):
        """User class inheriting C tp_hash (datetime_hash): no graph break."""
        import datetime

        class DateHash(datetime.datetime):
            pass

        dt = DateHash(2024, 1, 1)
        self._assert_hash_equals(dt)

    def test_hash_allow_c_slot_api(self):
        """allow_c_slot registers a C extension type's hash as safe."""
        import sqlite3

        from torch._dynamo.exc import Unsupported

        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE t (a, b)")
        conn.execute("INSERT INTO t VALUES (1, 2)")
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM t").fetchone()

        # Before registration: graph-breaks
        with self.assertRaisesRegex(Unsupported, "Untraceable C tp_hash"):
            torch.compile(lambda _: hash(row), backend="eager", fullgraph=True)(
                torch.tensor(0)
            )

        torch._dynamo.reset()

        # After registration: no graph break
        self.addCleanup(torch._dynamo.decorators._disallow_c_slot, sqlite3.Row)
        torch._dynamo.allow_c_slot(sqlite3.Row)
        self._assert_hash_equals(row)

    def test_hash_non_constant_getattr_graph_breaks(self):
        """Hashing a non-constant GetAttrVariable graph-breaks instead of crashing.

        Regression test for test_public_api_surface: v.__name__ in seen where
        the GetAttrVariable wraps a dict with non-constant values (ModuleSpec).
        """

        def fn(x):
            seen = set()
            seen.add(torch.fx.__name__)
            for v in torch.fx.__dict__.values():
                if hasattr(v, "__name__") and v.__name__ in seen:
                    pass
            return x

        result = torch.compile(fn, backend="eager")(torch.tensor(0))
        self.assertEqual(result, torch.tensor(0))

    # --- functools.partial ---

    def test_hash_partial_as_dict_key(self):
        """Same partial used as dict key works."""
        from functools import partial

        def gn(x, y):
            return x + y

        def fn(x):
            p = partial(gn, x=1)
            d = {p: 42}
            return d[p]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 42)

    def test_hash_partial_preexisting_as_dict_key(self):
        """Pre-existing partial works as dict key."""
        from functools import partial

        def gn(x, y):
            return x + y

        p = partial(gn, x=1)

        def fn(x):
            d = {p: 42}
            return d[p]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 42)

    def test_hash_partial_identity_based(self):
        """Two equivalent partials are different keys, matching CPython."""
        from functools import partial

        def gn(x, y):
            return x + y

        def fn(x):
            p1 = partial(gn, x=1)
            p2 = partial(gn, x=1)
            d = {p1: 42}
            try:
                return d[p2]
            except KeyError:
                return -1

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, -1)

    # --- Frozen dataclass ---

    def test_hash_frozen_dataclass(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Point:
            x: int
            y: int

        p = Point(1, 2)
        self._assert_hash_equals(p)

    def test_hash_frozen_dataclass_custom_hash(self):
        """A frozen dataclass with a custom __hash__ is traced, not replaced by
        the generated field-tuple hash. The unhashable ``payload`` field would
        make the field hash raise, so this also covers specs (e.g. the cxx
        pytree TreeSpec) that hold unhashable metadata."""
        from dataclasses import dataclass

        @dataclass(frozen=True, eq=False)
        class Custom:
            key: int
            payload: list  # unhashable; excluded by __hash__

            def __hash__(self):
                return hash(self.key)

        self._assert_hash_equals(Custom(7, [1, 2, 3]))

    # --- Weakref ---

    def test_hash_weakref(self):
        class MyObj:
            pass

        obj = MyObj()
        ref = weakref.ref(obj)
        self._assert_hash_equals(ref)
        MyObj.__hash__ = lambda self: 42
        other = MyObj()
        cached = weakref.ref(other)
        self.assertEqual(hash(cached), 42)
        del MyObj.__hash__
        self._assert_hash_equals(cached)

    def test_hash_weakref_after_referent_slot_change(self):
        class Value:
            pass

        @torch.compile(backend="eager")
        def fn(x, ref):
            return x + 1, hash(ref)

        obj, x = Value(), torch.tensor(0)
        ref = weakref.ref(obj)
        expected = (x + 1, hash(ref))
        self.assertEqual(fn(x, ref), expected)
        Value.__hash__ = lambda self: 42
        self.assertEqual(fn(x, ref), expected)
        Value.__hash__ = None
        self.assertEqual(fn(x, ref), expected)

    def test_hash_weakref_after_tensor_error(self):
        class Value:
            pass

        @torch.compile(backend="eager")
        def fn(x, indices, ref):
            return x.index_select(0, indices), hash(ref)

        obj = Value()
        ref = weakref.ref(obj)
        with self.assertRaises(IndexError):
            fn(torch.ones(1), torch.tensor([2]), ref)
        Value.__hash__ = lambda self: 42
        self.assertEqual(hash(ref), 42)

    # --- Bound method / user method ---

    def test_hash_bound_method(self):
        """GetAttrVariable wrapping a bound method — has wrapper_hash/meth_hash."""
        s = "hello"
        expected = hash(s.upper)

        def fn(_):
            return hash(s.upper)

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, expected)

    def test_hash_user_method(self):
        """UserMethodVariable: CPython method_hash."""

        class MyClass:
            def my_method(self):
                pass

        obj = MyClass()
        expected = hash(obj.my_method)

        def fn(_):
            return hash(obj.my_method)

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, expected)

    # --- Builtin types ---

    def test_hash_type(self):
        self._assert_hash_equals(int)

    def test_hash_builtin(self):
        self._assert_hash_equals(len)

    def test_hash_list_type(self):
        """hash(list) exercises the as_python_constant fallback in base tp_hash_impl."""
        self._assert_hash_equals(list)

    # --- C tp_hash types ---

    def test_hash_datetime(self):
        import datetime

        self._assert_hash_equals(datetime.datetime(2024, 1, 1))

    def test_hash_date(self):
        import datetime

        self._assert_hash_equals(datetime.date(2024, 1, 1))

    def test_hash_timedelta(self):
        import datetime

        self._assert_hash_equals(datetime.timedelta(days=7))

    def test_hash_timezone(self):
        import datetime

        self._assert_hash_equals(datetime.UTC)

    def test_hash_decimal(self):
        import decimal

        self._assert_hash_equals(decimal.Decimal("3.14"))

    def test_hash_re_pattern(self):
        import re

        self._assert_hash_equals(re.compile(r"\d+"))

    def test_hash_method_wrapper(self):
        """method-wrapper has wrapper_hash (C tp_hash), handled via as_python_constant."""
        mw = "hello".__hash__
        self._assert_hash_equals(mw)

    # --- TypingVariable ---

    def test_hash_typing_union(self):
        """TypingVariable: custom hash on typing special forms."""
        import typing

        u = typing.Union[int, str]  # noqa: UP007
        self._assert_hash_equals(u)

    # --- BaseTorchVariable ---

    def test_hash_torch_function(self):
        """BaseTorchVariable: hash of torch ops."""
        self._assert_hash_equals(torch.sin)

    # --- DistributedVariable ---

    @unittest.skipIf(
        not torch.distributed.is_available(), "torch.distributed not available"
    )
    def test_hash_distributed_group_member(self):
        """DistributedVariable (WorldMetaClassVariable): hash of GroupMember."""
        import torch.distributed as dist

        self._assert_hash_equals(dist.GroupMember)

    # --- CustomClassVariable ---

    def test_hash_opaque_value_type(self):
        """CustomClassVariable: hash of registered opaque value type."""
        from torch._library.opaque_object import register_custom_class

        class _HashTestOpaque:
            def __init__(self, x):
                self.x = x

            def __eq__(self, other):
                return isinstance(other, _HashTestOpaque) and self.x == other.x

            def __hash__(self):
                return hash(self.x)

            def __fx_repr__(self):
                return (f"_HashTestOpaque({self.x})", {})

        register_custom_class(_HashTestOpaque, typ="constant")
        self._assert_hash_equals(_HashTestOpaque(42))

    # --- Dunder __hash__ and consistency ---

    def test_dunder_hash_exact_bool(self):
        def fn(x, value):
            return x.sin(), bool.__hash__(value)

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for value in (True, False, True):
            self.assertEqual(compiled(x, value), fn(x, value))

    def test_dunder_hash_bool_accepts_int(self):
        def fn(x):
            return x.sin(), bool.__hash__(5)

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_dunder_hash_bound_builtin_extra_argument(self):
        def fn(x):
            try:
                return x.sin(), len.__hash__(x)
            except TypeError as exc:
                return x.sin(), str(exc)

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_dunder_hash_object_alias_second_call(self):
        def fn(x, a, b):
            return x.sin(), object.__hash__(a) == object.__hash__(b)

        x = torch.tensor(0)
        a, b = object(), object()
        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x, a, b), fn(x, a, b))
        self.assertEqual(compiled(x, a, a), fn(x, a, a))

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(fn, backend="eager", fullgraph=True)(x, a, b)

    # The second call makes the range bounds symbolic and RangeVariable.tp_hash_impl
    # needs constants, so it raises an internal error instead of a graph break.
    @unittest.expectedFailure
    def test_dunder_hash_range_second_call(self):
        def fn(x, r):
            return x.sin(), range.__hash__(r)

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager")
        for r in (range(3), range(4)):
            self.assertEqual(compiled(x, r), fn(x, r))

        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported unbound builtin __hash__ call"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x, range(3))

    @parametrize("receiver", ["object", "bytes_subclass", "bound_bytes_subclass"])
    @parametrize("catch_type_error", [False, True])
    def test_dunder_hash_preserves_base_method(self, receiver, catch_type_error):
        class HashedBytes(bytes):
            def __hash__(self):
                return 123

        value = HashedBytes(b"hello")

        def object_hash():
            return object.__hash__(5)

        def bytes_hash():
            return bytes.__hash__(value)

        def bound_bytes_hash():
            return bytes.__hash__.__get__(value)()

        hash_fn = {
            "object": object_hash,
            "bytes_subclass": bytes_hash,
            "bound_bytes_subclass": bound_bytes_hash,
        }[receiver]

        def fn(x):
            y = x.sin()
            if catch_type_error:
                try:
                    return y, hash_fn()
                except TypeError:
                    return y, None
            return y, hash_fn()

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

    def test_dunder_hash_bool_type_invalid_receiver(self):
        def fn(x):
            return x.sin(), bool.__hash__("hello")

        x = torch.tensor(0)
        with self.assertRaises(TypeError) as eager_error:
            fn(x)
        with self.assertRaises(TypeError) as compiled_error:
            torch.compile(fn, backend="eager")(x)
        self.assertEqual(str(compiled_error.exception), str(eager_error.exception))

        def catches_type_error(x):
            try:
                return fn(x)
            except TypeError as exc:
                return x.sin(), str(exc)

        self.assertEqual(
            torch.compile(catches_type_error, backend="eager", fullgraph=True)(x),
            catches_type_error(x),
        )

    def test_dunder_hash_int(self):
        expected = (42).__hash__()

        def fn(x):
            return (42).__hash__()

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, expected)

    def test_dunder_hash_str(self):
        expected = "hello".__hash__()

        def fn(x):
            return "hello".__hash__()

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, expected)

    def test_hash_consistency(self):
        expected = hash(42)

        def fn(x):
            return (42).__hash__()

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, expected)

    def test_hash_consistency_tuple(self):
        t = (1, 2, 3)
        expected = hash(t)

        def fn(x):
            return t.__hash__()

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, expected)

    # --- FakeIdVariable propagation through containers ---

    def test_hash_tuple_with_sourceless_object_graph_breaks_on_return(self):
        """hash(tuple) containing a sourceless object can't be returned."""

        class MyObj:
            pass

        def fn(x):
            obj = MyObj()
            return hash((1, obj))

        cnt = torch._dynamo.testing.CompileCounter()
        result = torch.compile(fn, backend=cnt)(torch.tensor(0))
        self.assertIsInstance(result, int)
        self.assertEqual(cnt.frame_count, 0)

    def test_hash_tuple_with_sourceless_object_works_as_dict_key(self):
        """hash(tuple) containing a sourceless object works for dict keys."""

        class MyObj:
            pass

        def fn(x):
            obj = MyObj()
            tup = (1, obj)
            d = {tup: 42}
            return d[tup]

        result = torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(0))
        self.assertEqual(result, 42)

    def test_hash_tuple_with_tensor_graph_breaks_on_return(self):
        """hash(tuple) containing a sourceless tensor can't be returned."""

        def fn(x):
            t = torch.tensor(1.0)
            return hash((1, "hello", t))

        cnt = torch._dynamo.testing.CompileCounter()
        result = torch.compile(fn, backend=cnt)(torch.tensor(0))
        self.assertIsInstance(result, int)
        self.assertEqual(cnt.frame_count, 0)


if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
