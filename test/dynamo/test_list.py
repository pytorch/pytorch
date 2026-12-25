# Owner(s): ["module: dynamo"]

# TODO: move set tests from test_functions.py/test_misc.py to this file


import collections
import enum
import sys
from unittest.mock import patch

import torch
import torch._dynamo.exc
import torch._dynamo.side_effects
import torch._dynamo.test_case
import torch._dynamo.testing
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    make_dynamo_test,
    parametrize,
)


lst = []


class AlwaysEqualForListRemove:
    def __eq__(self, other):
        return True


class NeverEqualForListRemove:
    def __eq__(self, other):
        return False


class DequeSubclassForRemove(collections.deque):
    pass


class IndexForListPop:
    def __index__(self):
        return 1


class IntEnumForListPop(enum.IntEnum):
    SECOND = 1


class CmpKeyForListSort:
    def __init__(self, v):
        self.v = v

    def __lt__(self, other):
        return self.v % 3 < other.v % 3


class TupleTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # Tuple methods
    # + count
    # + index
    # BinOps:
    # +, <, >, <=, >=, ==, !=
    # Dunder methods:
    # + __getitem__
    # + __contains__
    # + __delitem__

    thetype = tuple

    def setUp(self):
        self.old = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True
        super().setUp()

    def tearDown(self):
        torch._dynamo.config.enable_trace_unittest = self.old
        return super().tearDown()

    def assertEqual(self, a, b):
        return self.assertTrue(a == b, lambda msg: f"{msg}\n{a} != {b}")

    def assertNotEqual(self, x, y, msg=None, *, atol=None, rtol=None, **kwargs):
        return self.assertTrue(x != y, lambda msg: f"{msg}\n{x} == {y}")

    @make_dynamo_test
    def test_count(self):
        p = self.thetype("abcab")
        self.assertEqual(p.count("a"), 2)
        self.assertEqual(p.count("ab"), 0)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.count)
        self.assertRaises(TypeError, p.count, 2, 3)

    @make_dynamo_test
    def test_index(self):
        p = self.thetype("abc")
        self.assertEqual(p.index("a"), 0)
        self.assertRaises(ValueError, p.index, "e")

        # Bounds go through __index__
        self.assertRaisesRegex(TypeError, "slice indices", p.index, "a", "x")
        self.assertRaisesRegex(TypeError, "slice indices", p.index, "a", 0, 1.5)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.index)

    @make_dynamo_test
    def test_binop_imul(self):
        p = self.thetype([1, 2, 3])
        r = p.__mul__(2)
        self.assertIsInstance(r, self.thetype)
        self.assertEqual(r, self.thetype([1, 2, 3, 1, 2, 3]))
        self.assertEqual(p, self.thetype([1, 2, 3]))

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__mul__)

        # can only multiply list by an integer
        self.assertRaises(TypeError, p.__mul__, 2.2)

    @make_dynamo_test
    def test_binop_add(self):
        p, q = map(self.thetype, ["abc", "bcd"])
        self.assertIsInstance(p + q, self.thetype)
        self.assertEqual(p + q, self.thetype("abcbcd"))
        self.assertEqual(p.__add__(q), self.thetype("abcbcd"))

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__add__)

        # can only concatenate items of the same type
        self.assertRaises(TypeError, p.__add__, dict.fromkeys(q))

    @make_dynamo_test
    def test_cmp_eq(self):
        p, q, r = map(self.thetype, ["ab", "abc", "ab"])
        self.assertTrue(p == p)
        self.assertTrue(p == r)
        self.assertEqual(p, p)
        self.assertEqual(p, r)
        self.assertNotEqual(p, q)
        self.assertTrue(p.__eq__(r))

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__eq__)

    @make_dynamo_test
    def test_cmp_ne(self):
        p, q = map(self.thetype, ["ab", "abc"])
        self.assertTrue(p != q)
        self.assertNotEqual(p, q)
        self.assertTrue(p.__ne__(q))

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__ne__)

    @make_dynamo_test
    def test_cmp_less_than(self):
        p, q = map(self.thetype, ["ab", "abc"])
        self.assertTrue(p < q)
        self.assertTrue(p.__lt__(q))
        self.assertFalse(q < p)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__lt__)

    @make_dynamo_test
    def test_cmp_greater_than(self):
        p, q = map(self.thetype, ["ab", "abc"])
        self.assertTrue(q > p)
        self.assertTrue(q.__gt__(p))
        self.assertFalse(p > q)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__gt__)

    @make_dynamo_test
    def test_cmp_less_than_or_equal(self):
        p, q = map(self.thetype, ["ab", "abc"])
        self.assertTrue(p <= q)
        self.assertTrue(p.__le__(q))
        self.assertFalse(q <= p)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__le__)

    @make_dynamo_test
    def test_cmp_greater_than_or_equal(self):
        p, q = map(self.thetype, ["ab", "abc"])
        self.assertTrue(q >= p)
        self.assertTrue(q.__ge__(p))
        self.assertFalse(p >= q)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__ge__)

    @make_dynamo_test
    def test___getitem__(self):
        p = self.thetype("abc")
        self.assertEqual(p.__getitem__(2), "c")
        self.assertRaises(IndexError, p.__getitem__, 10)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__getitem__)
        self.assertRaises(TypeError, p.__getitem__, 1, 2)

    @make_dynamo_test
    def test___contains__(self):
        p = self.thetype("abc")
        self.assertTrue(p.__contains__("a"))
        self.assertIsInstance(p.__contains__("c"), bool)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__contains__)
        self.assertRaises(TypeError, p.__contains__, 1, 2)

    @make_dynamo_test
    def test___iter__(self):
        p = self.thetype([1])
        it = p.__iter__()
        self.assertEqual(next(it), 1)
        it = p.__iter__().__iter__()
        self.assertEqual(next(it), 1)

    @make_dynamo_test
    def test_list_mul_constant_tuple(self):
        tree = (1, 2)
        result = [tree] * 2
        self.assertEqual(result, [tree, tree])


class CustomNewTupleTests(torch._dynamo.test_case.TestCase):
    # No class between GrandchildPlainTuple and tuple overrides __new__ at
    # all (not even in Python) -- tp_new must resolve by walking the MRO to
    # find the owner (tuple), not by checking self.value.__new__ identity,
    # which happens to be depth-independent only for types where it was
    # explicitly special-cased.
    class PlainTuple(tuple):  # noqa: SLOT001
        pass

    class GrandchildPlainTuple(PlainTuple):
        pass

    def setUp(self):
        self.old = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True
        super().setUp()

    def tearDown(self):
        torch._dynamo.config.enable_trace_unittest = self.old
        return super().tearDown()

    def assertEqual(self, a, b):
        return self.assertTrue(a == b, lambda msg: f"{msg}\n{a} != {b}")

    @make_dynamo_test
    def test_tuple_new_exact_type(self):
        t = tuple.__new__(tuple, [1, 2])
        self.assertTrue(t == (1, 2))

    @make_dynamo_test
    def test_tuple_new_rejects_kwargs(self):
        self.assertRaises(TypeError, lambda: tuple.__new__(tuple, [1, 2], extra=1))

    @make_dynamo_test
    def test_tuple_new_multilevel_no_override(self):
        t = self.GrandchildPlainTuple.__new__(self.GrandchildPlainTuple, [1, 2, 3])
        self.assertTrue(type(t) is self.GrandchildPlainTuple)
        self.assertTrue(tuple(t) == (1, 2, 3))


class ListTests(TupleTests):
    # List methods
    # + append
    # + copy
    # + clear
    # + extend
    # + insert
    # + pop
    # + remove
    # + reverse
    # + sort
    # BinOps:
    # +, <, >, <=, >=, ==, !=
    # Dunder methods:
    # + __setitem__
    # + __getitem__
    # + __contains__
    # + __delitem__

    thetype = list

    @make_dynamo_test
    def test_append(self):
        p = self.thetype("abc")
        self.assertIsNone(p.append("d"))
        self.assertEqual(p, ["a", "b", "c", "d"])

        # Wrong number of arguments
        self.assertRaises(TypeError, p.append)
        self.assertRaises(TypeError, p.append, 2, 3)

    @make_dynamo_test
    def test_unbound_getitem(self):
        # list.__getitem__ is a METH_COEXIST method, not a slot wrapper.
        p = self.thetype([1, 2, 3])
        self.assertEqual(list.__getitem__(p, 0), 1)
        self.assertEqual(list.__getitem__(p, slice(1, None)), [2, 3])
        self.assertRaises(IndexError, list.__getitem__, p, 5)

    @make_dynamo_test
    def test_copy(self):
        p = self.thetype("abc")
        self.assertEqual(p.copy(), p)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.copy, 1)

    @make_dynamo_test
    def test_clear(self):
        p = self.thetype("abc")
        self.assertIsNone(p.clear())
        self.assertEqual(p, [])
        self.assertEqual(len(p), 0)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.clear, 1)

    @make_dynamo_test
    def test_extend(self):
        p, q = map(self.thetype, ["ab", "cd"])
        self.assertIsNone(p.extend(q))
        self.assertEqual(p, self.thetype("abcd"))

        # extend needs an iterable
        self.assertRaises(TypeError, p.extend, 1)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.extend)
        self.assertRaises(TypeError, p.extend, 2, 3)

    @make_dynamo_test
    def test_insert(self):
        p = self.thetype("abc")
        self.assertIsNone(p.insert(1, "ef"))
        self.assertEqual(p, ["a", "ef", "b", "c"])

        # Wrong number of arguments
        self.assertRaises(TypeError, p.insert)
        self.assertRaises(TypeError, p.insert, 1)
        self.assertRaises(TypeError, p.insert, 1, 2, 3)

    @make_dynamo_test
    def test_insert_index_conversion(self):
        p = self.thetype("ab")
        self.assertIsNone(p.insert(IndexForListPop(), "x"))
        p.insert(IntEnumForListPop.SECOND, "y")
        p.insert(True, "z")
        self.assertEqual(p, ["a", "z", "y", "x", "b"])
        self.assertRaises(TypeError, p.insert, 1.0, "w")
        self.assertRaisesRegex(
            OverflowError, "too large to convert to C ssize_t", p.insert, 2**80, "w"
        )

    @make_dynamo_test
    def test_deque_insert_index_conversion(self):
        d = collections.deque("ab")
        d.insert(IndexForListPop(), "x")
        self.assertEqual(list(d), ["a", "x", "b"])
        # The index converts before the maxlen check.
        full = collections.deque("a", maxlen=1)
        self.assertRaises(TypeError, full.insert, 1.0, "w")
        self.assertRaises(IndexError, full.insert, 0, "w")

    @make_dynamo_test
    def test_pop(self):
        p = self.thetype("abcd")
        self.assertEqual(p.pop(), "d")
        self.assertEqual(p.pop(1), "b")
        # The length of p is now 2, valid indices are 0, 1
        self.assertRaises(IndexError, p.pop, 2)

        # Wrong number of arguments
        self.assertRaises(TypeError, p.pop, 2, 3)

    @make_dynamo_test
    def test_pop_index_conversion(self):
        p = self.thetype("abcd")
        self.assertEqual(p.pop(-2), "c")
        self.assertEqual(p.pop(IndexForListPop()), "b")
        self.assertEqual(p, ["a", "d"])

        # An IntEnum and a bool are int subclasses, so both convert by value.
        p = self.thetype("abcd")
        self.assertEqual(p.pop(IntEnumForListPop.SECOND), "b")
        self.assertEqual(p.pop(True), "c")
        self.assertRaises(IndexError, p.pop, -3)
        self.assertRaises(TypeError, p.pop, 1.0)
        self.assertRaisesRegex(
            OverflowError, "too large to convert to C ssize_t", p.pop, 2**80
        )

        # The conversion precedes the empty-list check.
        self.assertRaises(TypeError, self.thetype().pop, 1.0)
        self.assertRaises(IndexError, self.thetype().pop, 0)

    @make_dynamo_test
    def test_remove(self):
        p = self.thetype("abad")
        self.assertIsNone(p.remove("a"))
        self.assertEqual(p, ["b", "a", "d"])
        self.assertRaises(ValueError, p.remove, "x")

        # Wrong number of arguments
        self.assertRaises(TypeError, p.remove)
        self.assertRaises(TypeError, p.remove, 2, 3)

    @make_dynamo_test
    def test_remove_uses_item_richcompare(self):
        p = [AlwaysEqualForListRemove()]
        self.assertIsNone(p.remove(NeverEqualForListRemove()))
        self.assertEqual(p, [])

    @make_dynamo_test
    def test_remove_matches_identity_before_richcompare(self):
        item = NeverEqualForListRemove()
        p = [item]
        self.assertIsNone(p.remove(item))
        self.assertEqual(p, [])

    @make_dynamo_test
    def test_reverse(self):
        p = self.thetype("abcd")
        self.assertIsNone(p.reverse())
        self.assertEqual(p, self.thetype("dcba"))

        # Wrong number of arguments
        self.assertRaises(TypeError, p.reverse, 1)

    @make_dynamo_test
    def test_sort(self):
        p = self.thetype("dbca")
        self.assertIsNone(p.sort())
        self.assertEqual(p, self.thetype("abcd"))

    @make_dynamo_test
    def test_sort_cmp_to_key(self):
        from functools import cmp_to_key

        def revcmp(a, b):
            return (a < b) - (a > b)

        p = self.thetype([1, 3, 2])
        p.sort(key=cmp_to_key(revcmp))
        self.assertEqual(p, self.thetype([3, 2, 1]))
        p.sort(key=cmp_to_key(revcmp), reverse=True)
        self.assertEqual(p, self.thetype([1, 2, 3]))

    @make_dynamo_test
    def test_sort_user_defined_lt(self):
        p = self.thetype([3, 4, 5])
        p.sort(key=CmpKeyForListSort)
        self.assertEqual(p, self.thetype([3, 4, 5]))
        p.sort(key=CmpKeyForListSort, reverse=True)
        self.assertEqual(p, self.thetype([5, 4, 3]))

    @make_dynamo_test
    def test_sort_modified_during_sort(self):
        from functools import cmp_to_key

        p = self.thetype([1, 3, 2])

        def selfmodifying(a, b):
            p.append(4)
            return (a > b) - (a < b)

        self.assertRaises(ValueError, p.sort, key=cmp_to_key(selfmodifying))
        # items appended during the sort are discarded
        self.assertEqual(p, self.thetype([1, 2, 3]))

    @make_dynamo_test
    def test_sort_empty_during_sort(self):
        p = self.thetype([1, 3, 2])
        sizes = []

        def key(x):
            sizes.append(len(p))
            return x

        p.sort(key=key)
        self.assertEqual(p, self.thetype([1, 2, 3]))
        self.assertEqual(sizes, [0, 0, 0])

    @make_dynamo_test
    def test_binop_imul(self):
        p = self.thetype([1, 2, 3])
        r = p.__imul__(2)
        self.assertIsInstance(r, self.thetype)
        self.assertEqual(r, self.thetype([1, 2, 3, 1, 2, 3]))
        self.assertEqual(p, self.thetype([1, 2, 3, 1, 2, 3]))

        p = self.thetype("ab")
        p *= 2
        self.assertEqual(p, self.thetype("abab"))

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__imul__)

        # can only multiply list by an integer
        self.assertRaises(TypeError, p.__imul__, 2.2)

    def test_binop_imul_global_list(self):
        global lst
        lst = self.thetype(["a", "b"])

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            global lst
            lst *= 2
            lst.__imul__(3)
            return x.sin()

        x = torch.tensor(1.0)
        self.assertEqual(fn(x), x.sin())
        self.assertEqual(lst, ["a", "b"] * 6)

    @make_dynamo_test
    def test_binop_iadd(self):
        p, q = map(self.thetype, ["abc", "bcd"])
        r = p.__iadd__(q)
        self.assertIsInstance(r, self.thetype)
        self.assertEqual(r, self.thetype("abcbcd"))
        self.assertEqual(p, self.thetype("abcbcd"))

        p = self.thetype("ab")
        p += "cd"
        self.assertEqual(p, self.thetype("abcd"))

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__iadd__)

        # can only concatenate items of the same type
        self.assertRaises(TypeError, p.__add__, dict.fromkeys(q))

    def test_binop_iadd_global_list(self):
        global lst
        lst = self.thetype([])

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            global lst
            lst += ["a"]
            lst.__iadd__(["b"])
            return x.sin()

        x = torch.tensor(1.0)
        self.assertEqual(fn(x), x.sin())
        self.assertEqual(lst, ["a", "b"])

    def test_binop_delitem_global_list(self):
        global lst
        lst = self.thetype(["a", "b", "c"])

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            global lst
            del lst[1]
            return x.sin()

        x = torch.tensor(1.0)
        self.assertEqual(fn(x), x.sin())
        self.assertEqual(lst, ["a", "c"])

    @make_dynamo_test
    def test___setitem__(self):
        p = self.thetype("abc")
        self.assertIsNone(p.__setitem__(2, "a"))
        self.assertEqual(p, self.thetype("aba"))

        p[0:] = []
        self.assertEqual(p, [])

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__setitem__)
        self.assertRaises(TypeError, p.__setitem__, 1)
        self.assertRaises(TypeError, p.__setitem__, 1, 2, 3)

    @make_dynamo_test
    def test___delitem__(self):
        p = self.thetype("abcdef")
        self.assertIsNone(p.__delitem__(1))
        self.assertEqual(p, self.thetype("acdef"))

        self.assertIsNone(p.__delitem__(slice(1, 3)))
        self.assertEqual(p, self.thetype("aef"))

        # Slice step == 0
        self.assertRaises(ValueError, p.__delitem__, slice(1, 1, 0))

        # Wrong number of arguments
        self.assertRaises(TypeError, p.__delitem__)
        self.assertRaises(TypeError, p.__delitem__, 1.1)
        self.assertRaises(TypeError, p.__delitem__, 1, 2)

    @make_dynamo_test
    def test___setitem___slice_non_iterable(self):
        # ref: https://github.com/python/cpython/pull/120442 (gh-120384),
        # which fixed an array-out-of-bounds crash by moving the
        # PySequence_Fast check ahead of the step==1 branch in
        # list_ass_subscript. Before this landed, simple (step is None or
        # 1) slices raised "can only assign an iterable" instead of the
        # unified extended-slice message. Verified empirically against
        # real CPython builds (cross-checked via two independent
        # toolchains): the fix shipped in 3.10.20, 3.11.15, and 3.12.5
        # (3.12.0 is the first 3.12 release, so 3.12.0-3.12.4 predate it);
        # 3.13+ never had the bug.
        v = sys.version_info
        has_bug = (
            (v[:2] == (3, 10) and v < (3, 10, 20))
            or (v[:2] == (3, 11) and v < (3, 11, 15))
            or (v[:2] == (3, 12) and v < (3, 12, 5))
        )
        p = self.thetype("abcdef")
        if has_bug:
            self.assertRaisesRegex(
                TypeError,
                "can only assign an iterable",
                p.__setitem__,
                slice(1, 3),
                1,
            )
        else:
            self.assertRaisesRegex(
                TypeError,
                "must assign iterable to extended slice",
                p.__setitem__,
                slice(1, 3),
                1,
            )

        # Extended slices (step != 1) always use the extended-slice message.
        self.assertRaisesRegex(
            TypeError,
            "must assign iterable to extended slice",
            p.__setitem__,
            slice(1, 5, 2),
            1,
        )

        # Valid iterable assignments are unaffected.
        p[1:3] = ["x", "y"]
        self.assertEqual(p, ["a", "x", "y", "d", "e", "f"])


class CustomNewListTests(torch._dynamo.test_case.TestCase):
    # No class between GrandchildPlainList and list overrides __new__ at
    # all -- tp_new must resolve by walking the MRO to find the owner
    # (list), not by checking self.value.__new__ identity.
    class PlainList(list):
        pass

    class GrandchildPlainList(PlainList):
        pass

    def setUp(self):
        self.old = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True
        super().setUp()

    def tearDown(self):
        torch._dynamo.config.enable_trace_unittest = self.old
        return super().tearDown()

    def assertEqual(self, a, b):
        return self.assertTrue(a == b, lambda msg: f"{msg}\n{a} != {b}")

    @make_dynamo_test
    def test_list_new_multilevel_no_override_ignores_extra_args(self):
        # list.__new__ (PyType_GenericNew) ignores extra args/kwargs even
        # when reached through a multi-level MRO chain with no override in
        # between.
        lst = self.GrandchildPlainList.__new__(
            self.GrandchildPlainList, [1, 2], extra="ignored"
        )
        self.assertTrue(type(lst) is self.GrandchildPlainList)
        self.assertTrue(lst == [])

    @make_dynamo_test
    def test_list_new_exact_type(self):
        lst = list.__new__(list)
        lst.append(1)
        self.assertTrue(lst == [1])

    @make_dynamo_test
    def test_list_new_ignores_kwargs(self):
        # list.__new__ (PyType_GenericNew) silently ignores extra args/kwargs
        # -- only list.__init__ (called separately) actually populates it.
        lst = list.__new__(list, [1, 2], extra="ignored")
        self.assertTrue(lst == [])

    def test_list_subclass_new_stores_no_init_args(self):
        # Regression test: list.__new__ ignores its extra (iterable) arg, so
        # UserDefinedClassVariable.tp_new_impl must not thread it through to
        # track_new_user_defined_object as init_args (which would otherwise
        # get replayed, unused, by reconstruction codegen). This used to only
        # work for the exact self.value.__new__ identities hardcoded there
        # (dict/set/deque/SimpleNamespace); list was missing from that list.
        class PlainList(list):
            pass

        class GrandchildPlainList(PlainList):
            pass

        def fn(x):
            return GrandchildPlainList([1, 2, 3]), x + 1

        seen_init_args = []
        orig = torch._dynamo.side_effects.SideEffects.track_new_user_defined_object

        def spy(self, base_cls_vt, cls_vt, init_args, **kwargs):
            seen_init_args.append(list(init_args))
            return orig(self, base_cls_vt, cls_vt, init_args, **kwargs)

        with patch.object(
            torch._dynamo.side_effects.SideEffects,
            "track_new_user_defined_object",
            spy,
        ):
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            lst, _ = opt_fn(torch.ones(2))

        self.assertEqual(list(lst), [1, 2, 3])
        self.assertTrue(len(seen_init_args) >= 1)
        for init_args in seen_init_args:
            self.assertEqual(init_args, [])


class IndexNotFoundTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # list/tuple/deque share BaseListVariable.list_index, but CPython's
    # ValueError text does not: on <=3.13 list and deque repr the missing
    # value while tuple ignores it; 3.14 dropped the repr everywhere
    # (gh-121288). Each sequence is built twice: from constants (the inline
    # fast path) and from opaque objects (the polyfills.index path).
    def _check(self, fn):
        x = torch.ones(2)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))

    def test_list(self):
        def fn(x):
            try:
                [1, 2, 3].index("z")
            except ValueError as e:
                return str(e)

        self._check(fn)

    def test_tuple(self):
        def fn(x):
            try:
                (1, 2, 3).index("z")
            except ValueError as e:
                return str(e)

        self._check(fn)

    def test_deque(self):
        def fn(x):
            try:
                collections.deque([1, 2, 3]).index("z")
            except ValueError as e:
                return str(e)

        self._check(fn)

    def test_deque_bad_bound(self):
        def fn(x):
            try:
                collections.deque([1, 2, 3]).index(1, "x")
            except TypeError as e:
                return str(e)

        self._check(fn)

    def test_list_nonconst(self):
        def fn(x):
            try:
                [NeverEqualForListRemove()].index("z")
            except ValueError as e:
                return str(e)

        self._check(fn)

    def test_tuple_nonconst(self):
        def fn(x):
            try:
                (NeverEqualForListRemove(),).index("z")
            except ValueError as e:
                return str(e)

        self._check(fn)

    def test_deque_nonconst(self):
        def fn(x):
            try:
                collections.deque([NeverEqualForListRemove()]).index("z")
            except ValueError as e:
                return str(e)

        self._check(fn)


class RemoveTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # list and deque share BaseListVariable.list_remove, which must delete in
    # place rather than call the public pop (deque.pop takes no index, see
    # https://github.com/pytorch/pytorch/issues/198682). deque wraps it to bump
    # the iterator mutation counter. The ValueError text differs from index():
    # list never reprs the value, deque does until 3.14.
    def _check(self, fn):
        x = torch.ones(2)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))

    def test_deque(self):
        def fn(x):
            d = collections.deque([1, 2, 2, 3])
            d.remove(2)
            return x + 1, list(d)

        self._check(fn)

    def test_deque_input(self):
        def fn(x, d):
            d.remove(2)
            return x + 1, list(d)

        x = torch.ones(2)
        d1 = collections.deque([1, 2, 3, 2])
        d2 = d1.copy()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, d2), fn(x, d1))
        self.assertEqual(d1, d2)

    def test_deque_not_found(self):
        def fn(x):
            d = collections.deque([1, 2, 3])
            try:
                d.remove("z")
            except ValueError as e:
                return str(e), list(d)

        self._check(fn)

    def test_deque_not_found_nonconst(self):
        def fn(x):
            d = collections.deque([NeverEqualForListRemove()])
            try:
                d.remove("z")
            except ValueError as e:
                return str(e), len(d)

        self._check(fn)

    def test_deque_nonconst(self):
        # Opaque items take the polyfills.index path; identity matches first.
        def fn(x):
            d = collections.deque([NeverEqualForListRemove(), x, x + 1])
            d.remove(x)
            return len(d), d[1]

        self._check(fn)

    def test_deque_subclass(self):
        def fn(x):
            d = DequeSubclassForRemove([1, 2, 3])
            d.remove(2)
            try:
                d.remove("z")
            except ValueError as e:
                return x + 1, list(d), str(e)

        self._check(fn)

    def test_deque_iterator_sees_mutation(self):
        def fn(x):
            d = collections.deque([1, 2, 3])
            it = iter(d)
            first = next(it)
            d.remove(2)
            try:
                return first, next(it)
            except RuntimeError as e:
                return first, str(e)

        self._check(fn)

    def test_deque_maxlen(self):
        def fn(x):
            d = collections.deque([1, 2, 3], maxlen=3)
            d.remove(2)
            d.append(4)
            d.append(5)
            return x + 1, list(d), d.maxlen

        self._check(fn)

    def test_deque_wrong_arity(self):
        def fn(x):
            d = collections.deque([1, 2, 3])
            msgs = []
            for args in [(), (1, 2)]:
                try:
                    d.remove(*args)
                except TypeError as e:
                    msgs.append(str(e))
            return msgs, list(d)

        self._check(fn)

    def test_list_not_found(self):
        def fn(x):
            try:
                [1, 2, 3].remove("z")
            except ValueError as e:
                return str(e)

        self._check(fn)

    def test_list_not_found_nonconst(self):
        def fn(x):
            try:
                [NeverEqualForListRemove()].remove("z")
            except ValueError as e:
                return str(e)

        self._check(fn)


class SymIntIndexTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # pop() specializes a shape-derived index under a guard, since which element
    # leaves the list is structural. ref: https://github.com/pytorch/pytorch/issues/196285
    def _check(self, fn, sizes):
        cnts = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=cnts, fullgraph=True, dynamic=True)
        for n in sizes:
            x = torch.ones(n)
            self.assertEqual(compiled(x), fn(x))
        return cnts

    def test_pop_sym_index(self):
        def fn(x):
            values = [x * 2, x * 3, x * 4]
            first = values.pop(x.shape[0] - 2)
            return first + values.pop(-x.shape[0] + 1)

        self._check(fn, [3])

    def test_pop_sym_index_recompiles(self):
        def fn(x):
            values = [x + 1, x + 2, x + 3]
            return values.pop(x.shape[0] - 3) * 10 + values[0]

        cnts = self._check(fn, [3, 4])
        self.assertEqual(cnts.frame_count, 2)

    def test_insert_sym_index_recompiles(self):
        def fn(x):
            values = [x + 1, x + 2]
            values.insert(x.shape[0] - 3, x)
            q = collections.deque([x + 1, x + 2])
            q.insert(x.shape[0] - 3, x * 2)
            return values[0] * 10 + q[0]

        cnts = self._check(fn, [3, 4])
        self.assertEqual(cnts.frame_count, 2)

    def test_pop_sym_index_out_of_range(self):
        # Caught inside the compiled region: fullgraph rejects an escaping one.
        def fn(x):
            try:
                return [1, 2, 3].pop(x.shape[0] + 5)
            except IndexError as e:
                return str(e)

        self._check(fn, [3])

    def test_deque_sym_maxlen(self):
        # maxlen goes through the same PyLong_AsSsize_t conversion as pop's index.
        def fn(x):
            q = collections.deque([1, 2, 3], maxlen=x.shape[0] - 1)
            return x + len(q)

        cnts = self._check(fn, [3, 4])
        self.assertEqual(cnts.frame_count, 2)

    def test_pop_unbacked_index_raises(self):
        # No guard can make an unbacked choice sound, so pop refuses rather than
        # specializing on the first sample.
        def fn(x):
            return [1, 2, 3].pop(x.sum().item() % 3)

        compiled = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
        with self.assertRaises(torch._dynamo.exc.UserError):
            compiled(torch.ones(3, dtype=torch.int64))


class ListSubclass(list):
    pass


class DequeSubclass(collections.deque):
    pass


@instantiate_parametrized_tests
class SubclassSideEffectTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("cls", [tuple, collections.deque], name_fn=lambda cls: cls.__name__)
    @torch.compiler.config.patch(dynamic_sources="L['seq'][0]")
    def test_unpack_subclass_after_getitem_change(self, cls):
        class Sequence(cls):
            pass

        def fn(seq):
            (item,) = seq
            return item + item.shape[0]

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=False)
        seq = Sequence([torch.ones(3)])
        self.assertEqual(compiled(seq), fn(seq))
        Sequence.__getitem__ = lambda self, index: torch.ones(11)
        seq = Sequence([torch.ones(4)])
        self.assertEqual(compiled(seq), fn(seq))
        self.assertEqual(counter.frame_count, 1)

    @parametrize("cls", [tuple, collections.deque], name_fn=lambda cls: cls.__name__)
    def test_unpack_subclass_with_overridden_getitem(self, cls):
        class Sequence(cls):
            def __getitem__(self, index):
                return 99

        @torch.compiler.nested_compile_region
        def add_item(x, items):
            (item,) = items
            return x + item

        def fn(x, items):
            (item,) = items
            return add_item(x, items), item, items[0]

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(3)
        for item in (x + 1, x.long(), x + 2):
            items = Sequence([item])
            self.assertEqual(compiled(x, items), fn(x, items))
        self.assertEqual(counter.frame_count, 2)

    # A container subclass input can mutate on two axes at once: the builtin
    # contents and the instance __dict__. Both must be replayed on the caller's
    # object.
    @parametrize("cls", [ListSubclass, DequeSubclass], name_fn=lambda cls: cls.__name__)
    def test_subclass_input_append(self, cls):
        def fn(lst, x):
            lst.append(5)
            lst.attr = len(lst)
            for v in lst:
                x = x * v
            return x

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        ref, res = cls([1, 2]), cls([1, 2])
        self.assertEqual(fn(ref, x), opt_fn(res, x))
        self.assertEqual(list(ref), list(res))
        self.assertEqual(list(res), [1, 2, 5])
        self.assertEqual(res.attr, ref.attr)

    @parametrize("cls", [ListSubclass, DequeSubclass], name_fn=lambda cls: cls.__name__)
    def test_subclass_input_pop(self, cls):
        def fn(lst, x):
            lst.pop()
            return x * len(lst)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        ref, res = cls([1, 2, 3]), cls([1, 2, 3])
        self.assertEqual(fn(ref, x), opt_fn(res, x))
        self.assertEqual(list(ref), list(res))
        self.assertEqual(list(res), [1, 2])

    @parametrize("cls", [ListSubclass, DequeSubclass], name_fn=lambda cls: cls.__name__)
    def test_subclass_input_iadd_ignores_rhs_radd(self, cls):
        # A list/deque subclass inherits nb_inplace_add = list_inplace_concat,
        # so `+=` must extend in place and never consult the rhs __radd__.
        class Rhs(cls):
            def __radd__(self, other):
                return "radd"

        def fn(lst, x):
            lst += Rhs([3])
            return x * len(lst)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        ref, res = cls([1, 2]), cls([1, 2])
        self.assertEqual(fn(ref, x), opt_fn(res, x))
        self.assertEqual(list(ref), list(res))
        self.assertEqual(list(res), [1, 2, 3])

    def test_list_subclass_input_read_only(self):
        def fn(lst, x):
            return x * len(lst)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        ref, res = ListSubclass([1, 2]), ListSubclass([1, 2])
        self.assertEqual(fn(ref, x), opt_fn(res, x))
        self.assertEqual(list(res), [1, 2])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
