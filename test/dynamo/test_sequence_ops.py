# Owner(s): ["module: dynamo"]

"""Tests for sequence protocol operations (sq_*) in PyTorch Dynamo."""

import collections
import sys

import torch
import torch._dynamo.test_case
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    make_dynamo_test,
    parametrize,
)


# --- User-defined sequence classes ---


class UserDefinedList(list):
    """User-defined list subclass."""


class UserDefinedTuple(tuple):
    """User-defined tuple subclass."""

    __slots__ = []


class UserDefinedDeque(collections.deque):
    """User-defined deque subclass."""


class UserDefinedDequeCustomInit(collections.deque):
    """deque subclass with a Python __init__ (side effect + super().__init__)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inited = True


class UserDefinedDequeMaxlenInit(collections.deque):
    """deque subclass whose __init__ forwards maxlen through super().__init__."""

    def __init__(self, items):
        super().__init__(items, maxlen=2)


class UserDefinedSequence:
    """User-defined sequence class with __add__ and __iadd__."""

    def __init__(self, items):
        self.items = list(items)

    def __add__(self, other):
        if isinstance(other, UserDefinedSequence):
            return UserDefinedSequence(self.items + other.items)
        return NotImplemented

    def __iadd__(self, other):
        if isinstance(other, UserDefinedSequence):
            self.items.extend(other.items)
            return self
        return NotImplemented

    def __eq__(self, other):
        if isinstance(other, UserDefinedSequence):
            return self.items == other.items
        return False

    def __repr__(self):
        return f"UserDefinedSequence({self.items})"


class IndexLike:
    """Object usable wherever an integer index is expected (defines __index__)."""

    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


class LengthHintRecorder:
    """Iterable that logs __iter__/__length_hint__/__next__ calls; hint_exc is raised by __length_hint__."""

    def __init__(self, items, hint_exc=None):
        self.items = list(items)
        self.hint_exc = hint_exc
        self.events = []

    def __iter__(self):
        self.events.append("iter")
        self.it = iter(self.items)
        return self

    def __next__(self):
        self.events.append("next")
        return next(self.it)

    def __length_hint__(self):
        self.events.append("hint")
        if self.hint_exc is not None:
            raise self.hint_exc
        return len(self.items)


class DictIterOverride(dict):
    def __iter__(self):
        return iter(["z"])


class SetIterOverride(set):
    def __iter__(self):
        return iter([42])


class TestSqConcat(torch._dynamo.test_case.TestCase):
    """Tests for sq_concat (+) and sq_inplace_concat (+=) operators for sequences."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self._u_prev = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True

    def tearDown(self):
        super().tearDown()
        torch._dynamo.config.enable_trace_unittest = self._u_prev

    # --- List concatenation ---

    @parametrize(
        "operand1,operand2,expected",
        [
            ([1, 2], [3, 4], [1, 2, 3, 4]),
            ([], [1, 2], [1, 2]),
            ([1, 2], [], [1, 2]),
        ],
    )
    @make_dynamo_test
    def test_list_concat(self, operand1, operand2, expected):
        self.assertEqual(operand1 + operand2, expected)

    @make_dynamo_test
    def test_list_concat_empty(self):
        self.assertEqual([] + [], [])

    @make_dynamo_test
    def test_list_concat_chained(self):
        self.assertEqual([1] + [2] + [3], [1, 2, 3])
        self.assertEqual([1, 2] + [3] + [4, 5], [1, 2, 3, 4, 5])

    # --- Tuple concatenation ---

    @parametrize(
        "operand1,operand2,expected",
        [
            ((1, 2), (3, 4), (1, 2, 3, 4)),
            ((), (1, 2), (1, 2)),
            ((1, 2), (), (1, 2)),
        ],
    )
    @make_dynamo_test
    def test_tuple_concat(self, operand1, operand2, expected):
        self.assertEqual(operand1 + operand2, expected)

    @make_dynamo_test
    def test_tuple_concat_empty(self):
        self.assertEqual(() + (), ())

    @make_dynamo_test
    def test_tuple_concat_chained(self):
        self.assertEqual((1,) + (2,) + (3,), (1, 2, 3))

    @make_dynamo_test
    def test_tuple_concat_empty_identity(self):
        # tuple_concat returns an exact tuple operand when the other one is empty.
        a, empty = (1, 2), ()
        self.assertIs(a + empty, a)
        self.assertIs(empty + a, a)
        u = UserDefinedTuple(a)
        self.assertIsNot(u + empty, u)
        self.assertIs(type(u + empty), tuple)

    # --- String concatenation (via ConstantVariable) ---

    @make_dynamo_test
    def test_string_concat(self):
        self.assertEqual("hello" + " " + "world", "hello world")
        self.assertEqual("a" + "b", "ab")
        self.assertEqual("" + "test", "test")

    @make_dynamo_test
    def test_string_concat_empty(self):
        self.assertEqual("" + "", "")

    # --- Inplace list concatenation (+=) ---

    @make_dynamo_test
    def test_list_inplace_concat(self):
        x = [1, 2]
        x += [3, 4]
        self.assertEqual(x, [1, 2, 3, 4])

    @make_dynamo_test
    def test_list_inplace_concat_empty(self):
        x = []
        x += [1, 2]
        self.assertEqual(x, [1, 2])

    @make_dynamo_test
    def test_list_inplace_concat_to_empty(self):
        x = [1, 2]
        x += []
        self.assertEqual(x, [1, 2])

    # --- Type mismatch errors ---

    @make_dynamo_test
    def test_list_concat_with_tuple_raises(self):
        with self.assertRaises(TypeError):
            [1, 2] + (3, 4)

    @make_dynamo_test
    def test_tuple_concat_with_list_raises(self):
        with self.assertRaises(TypeError):
            (1, 2) + [3, 4]

    @make_dynamo_test
    def test_list_concat_with_string_raises(self):
        with self.assertRaises(TypeError):
            [1, 2] + "string"

    @make_dynamo_test
    def test_list_concat_with_none_raises(self):
        with self.assertRaises(TypeError):
            [1, 2] + None

    # --- User-defined list subclass concatenation ---

    @make_dynamo_test
    def test_user_defined_list_concat(self):
        a = UserDefinedList([1, 2])
        b = UserDefinedList([3, 4])
        result = a + b
        self.assertEqual(list(result), [1, 2, 3, 4])

    @make_dynamo_test
    def test_user_defined_list_concat_with_list(self):
        a = UserDefinedList([1, 2])
        b = [3, 4]
        result = a + b
        self.assertEqual(list(result), [1, 2, 3, 4])

    @make_dynamo_test
    def test_user_defined_list_concat_returns_plain_list(self):
        # out-of-place C sq_concat constructs a fresh base-type object
        result = UserDefinedList([1]) + UserDefinedList([2])
        self.assertIs(type(result), list)

    @make_dynamo_test
    def test_user_defined_list_inplace_concat(self):
        # in-place C sq_inplace_concat mutates and returns self: subclass
        # type and identity preserved
        a = UserDefinedList([1])
        b = a
        a += [2]
        self.assertEqual(list(a), [1, 2])
        self.assertIs(type(a), UserDefinedList)
        self.assertIs(a, b)

    # --- User-defined tuple subclass concatenation ---

    @make_dynamo_test
    def test_user_defined_tuple_concat(self):
        a = UserDefinedTuple([1, 2])
        b = UserDefinedTuple([3, 4])
        result = a + b
        self.assertEqual(result, (1, 2, 3, 4))

    @make_dynamo_test
    def test_user_defined_tuple_concat_with_tuple(self):
        a = UserDefinedTuple([1, 2])
        b = (3, 4)
        result = a + b
        self.assertEqual(result, (1, 2, 3, 4))

    # --- User-defined tuple subclass construction ---

    @make_dynamo_test
    def test_user_defined_tuple_construct_empty(self):
        # tuple.__new__(cls) with no iterable arg builds an empty tuple.
        a = UserDefinedTuple()
        self.assertEqual(a, ())
        self.assertEqual(len(a), 0)
        self.assertIs(type(a), UserDefinedTuple)

    @make_dynamo_test
    def test_user_defined_tuple_construct_from_iterables(self):
        self.assertEqual(UserDefinedTuple([]), ())
        self.assertEqual(UserDefinedTuple(set()), ())
        self.assertEqual(UserDefinedTuple([1, 2, 3]), (1, 2, 3))
        self.assertEqual(UserDefinedTuple(obj for obj in [1, 2, 3]), (1, 2, 3))
        nested = tuple(UserDefinedTuple([obj]) for obj in [1, 2, 3])
        self.assertEqual(nested, ((1,), (2,), (3,)))

    # --- User-defined deque subclass concatenation ---

    @make_dynamo_test
    def test_user_defined_deque_concat(self):
        a = UserDefinedDeque([1, 2])
        b = UserDefinedDeque([3, 4])
        result = a + b
        self.assertEqual(list(result), [1, 2, 3, 4])

    @make_dynamo_test
    def test_user_defined_deque_maxlen(self):
        d = UserDefinedDeque([1, 2, 3], maxlen=2)
        self.assertEqual(list(d), [2, 3])
        self.assertEqual(d.maxlen, 2)

    @make_dynamo_test
    def test_user_defined_deque_custom_init(self):
        # A Python __init__ override is traced; its side effects apply and the
        # inherited deque storage is still populated via super().__init__.
        d = UserDefinedDequeCustomInit([1, 2, 3])
        self.assertEqual(list(d), [1, 2, 3])
        self.assertTrue(d.inited)

    @make_dynamo_test
    def test_user_defined_deque_custom_init_maxlen(self):
        # A custom __init__ that forwards maxlen through super().__init__ must
        # land maxlen (and its truncation) on the object itself.
        d = UserDefinedDequeMaxlenInit([1, 2, 3])
        self.assertEqual(list(d), [2, 3])
        self.assertEqual(d.maxlen, 2)

    def test_user_defined_deque_graph_input(self):
        # A deque subclass passed in as a graph input is built by VariableBuilder
        # (sourced path), and in-place mutations are replayed onto the original.
        def fn(d):
            d.append(99)
            return len(d)

        for maxlen in (None, 3):
            d = UserDefinedDeque([1, 2, 3], maxlen=maxlen)
            ref = UserDefinedDeque([1, 2, 3], maxlen=maxlen)
            ref_ret = fn(ref)
            ret = torch.compile(fn, backend="eager", fullgraph=True)(d)
            self.assertEqual(ret, ref_ret)
            self.assertEqual(list(d), list(ref))
            self.assertEqual(d.maxlen, ref.maxlen)

    @make_dynamo_test
    def test_user_defined_deque_inplace_concat(self):
        a = UserDefinedDeque([1, 2])
        a += UserDefinedDeque([3, 4])
        self.assertEqual(list(a), [1, 2, 3, 4])

    # --- Deque concatenation ---

    @make_dynamo_test
    def test_deque_concat(self):
        d1 = collections.deque([1, 2])
        d2 = collections.deque([3, 4])
        result = d1 + d2
        self.assertEqual(list(result), [1, 2, 3, 4])

    @make_dynamo_test
    def test_deque_concat_empty(self):
        d1 = collections.deque([])
        d2 = collections.deque([1, 2])
        result = d1 + d2
        self.assertEqual(list(result), [1, 2])

    @make_dynamo_test
    def test_deque_concat_with_maxlen(self):
        d1 = collections.deque([1, 2], maxlen=3)
        d2 = collections.deque([3, 4])
        result = d1 + d2
        # Result respects left operand's maxlen of 3
        self.assertEqual(list(result), [2, 3, 4])

    # --- Inplace deque concatenation (+=) ---

    @make_dynamo_test
    def test_deque_inplace_concat(self):
        d = collections.deque([1, 2])
        d += collections.deque([3, 4])
        self.assertEqual(list(d), [1, 2, 3, 4])

    @make_dynamo_test
    def test_deque_inplace_concat_with_maxlen(self):
        d = collections.deque([1, 2], maxlen=3)
        d += collections.deque([3, 4])
        # Result respects maxlen of 3
        self.assertEqual(list(d), [2, 3, 4])

    # --- Inplace deque repeat (*=) ---

    @make_dynamo_test
    def test_deque_inplace_repeat(self):
        d = collections.deque([1, 2])
        d *= 3
        self.assertEqual(list(d), [1, 2, 1, 2, 1, 2])

    @make_dynamo_test
    def test_deque_inplace_repeat_with_maxlen(self):
        d = collections.deque([1, 2], maxlen=3)
        d *= 3
        # A bounded deque keeps the last maxlen items after repeating.
        self.assertEqual(list(d), [2, 1, 2])

    @make_dynamo_test
    def test_deque_inplace_repeat_maxlen_zero(self):
        d = collections.deque([1, 2], maxlen=0)
        d *= 3
        self.assertEqual(list(d), [])

    @make_dynamo_test
    def test_deque_inplace_repeat_zero(self):
        d = collections.deque([1, 2, 3])
        d *= 0
        self.assertEqual(list(d), [])

    @make_dynamo_test
    def test_deque_inplace_repeat_negative(self):
        d = collections.deque([1, 2, 3])
        d *= -1
        self.assertEqual(list(d), [])

    # --- deque.rotate ---

    @make_dynamo_test
    def test_deque_rotate_default(self):
        d = collections.deque([1, 2, 3, 4, 5])
        d.rotate()
        self.assertEqual(list(d), [5, 1, 2, 3, 4])

    @make_dynamo_test
    def test_deque_rotate_positive(self):
        d = collections.deque([1, 2, 3, 4, 5])
        d.rotate(2)
        self.assertEqual(list(d), [4, 5, 1, 2, 3])

    @make_dynamo_test
    def test_deque_rotate_negative(self):
        d = collections.deque([1, 2, 3, 4, 5])
        d.rotate(-2)
        self.assertEqual(list(d), [3, 4, 5, 1, 2])

    @make_dynamo_test
    def test_deque_rotate_wraps(self):
        d = collections.deque([1, 2, 3, 4, 5])
        d.rotate(7)
        self.assertEqual(list(d), [4, 5, 1, 2, 3])

    @make_dynamo_test
    def test_deque_rotate_index_arg(self):
        d = collections.deque([1, 2, 3, 4, 5])
        d.rotate(IndexLike(2))
        self.assertEqual(list(d), [4, 5, 1, 2, 3])

    @make_dynamo_test
    def test_deque_rotate_short(self):
        d = collections.deque([1])
        d.rotate(3)
        self.assertEqual(list(d), [1])
        d = collections.deque([])
        d.rotate(2)
        self.assertEqual(list(d), [])

    @make_dynamo_test
    def test_deque_rotate_with_maxlen(self):
        d = collections.deque([1, 2, 3], maxlen=3)
        d.rotate(1)
        d.append(9)
        self.assertEqual(list(d), [1, 2, 9])

    @make_dynamo_test
    def test_deque_rotate_noop_bumps_state(self):
        # rotate() bumps the iteration-state counter whenever len > 1, even when
        # n is a multiple of len (no element actually moves), so mutation during
        # iteration is still detected.
        for n in (0, 4):
            d = collections.deque([1, 2, 3, 4])
            with self.assertRaises(RuntimeError):
                for _ in d:
                    d.rotate(n)

    # --- deque setattr (deque has no __dict__) ---

    @make_dynamo_test
    def test_deque_setattr_maxlen_readonly(self):
        d = collections.deque([1, 2, 3])
        with self.assertRaises(AttributeError):
            d.maxlen = 10

    @make_dynamo_test
    def test_deque_setattr_unknown_attr(self):
        d = collections.deque([1, 2, 3])
        with self.assertRaises(AttributeError):
            d.foo = 1

    # --- list re-init (list.__init__) ---

    @make_dynamo_test
    def test_list_reinit_clears_and_extends(self):
        x = list(range(-5, 0))
        x.__init__(range(3))
        self.assertEqual(x, [0, 1, 2])

    @make_dynamo_test
    def test_list_reinit_empty(self):
        x = [1, 2, 3]
        x.__init__()
        self.assertEqual(x, [])

    @make_dynamo_test
    def test_list_reinit_self_referential(self):
        # CPython clears before extending, so a.__init__(a) yields [].
        x = [1, 2, 3]
        x.__init__(x)
        self.assertEqual(x, [])

    @make_dynamo_test
    def test_list_reinit_non_iterable_clears_then_raises(self):
        # clear happens before extend, so the TypeError leaves the list empty.
        x = [1, 2, 3]
        with self.assertRaises(TypeError):
            x.__init__(5)
        self.assertEqual(x, [])

    # --- list.extend asks a generic iterable for a length hint (PyObject_LengthHint) ---

    @make_dynamo_test
    def test_list_extend_length_hint_order(self):
        # list_extend_iter_lock_held: GetIter, then LengthHint, then iterate.
        r = LengthHintRecorder([1, 2])
        x = [0]
        x.extend(r)
        self.assertEqual(x, [0, 1, 2])
        self.assertEqual(r.events, ["iter", "hint", "next", "next", "next"])

    @make_dynamo_test
    def test_list_extend_length_hint_error_propagates(self):
        r = LengthHintRecorder([1, 2], hint_exc=RuntimeError("boom"))
        x = [0]
        with self.assertRaises(RuntimeError):
            x.extend(r)
        self.assertEqual(x, [0])
        self.assertEqual(r.events, ["iter", "hint"])

    @make_dynamo_test
    def test_list_extend_length_hint_type_error_ignored(self):
        # PyObject_LengthHint swallows a TypeError and uses the default.
        r = LengthHintRecorder([1, 2], hint_exc=TypeError("ignored"))
        self.assertEqual(list(r), [1, 2])

    @make_dynamo_test
    def test_deque_extend_skips_length_hint(self):
        # deque_extend never calls PyObject_LengthHint.
        r = LengthHintRecorder([1, 2], hint_exc=RuntimeError("boom"))
        d = collections.deque([0])
        d.extend(r)
        self.assertEqual(list(d), [0, 1, 2])
        self.assertEqual(r.events, ["iter", "next", "next", "next"])

    @make_dynamo_test
    def test_deque_extend_trims_per_item(self):
        # deque_append_lock_held trims to maxlen after every item, so the
        # iterable sees a deque that never grows past maxlen.
        d = collections.deque([0, 1], maxlen=2)
        seen = []

        def gen():
            for i in range(2, 5):
                seen.append(len(d))
                yield i

        d.extend(gen())
        self.assertEqual(list(d), [3, 4])
        self.assertEqual(seen, [2, 2, 2])

    @make_dynamo_test
    def test_deque_extend_self(self):
        d = collections.deque([1, 2])
        d.extend(d)
        self.assertEqual(list(d), [1, 2, 1, 2])
        d += d
        self.assertEqual(len(d), 8)

    @make_dynamo_test
    def test_list_extend_dict_set_subclass_uses_iter(self):
        # Only exact dicts and sets skip __iter__ in list_extend.
        x = [0]
        x.extend(DictIterOverride(a=1))
        self.assertEqual(x, [0, "z"])
        self.assertEqual(list(SetIterOverride({1})), [42])

    # --- deque re-init (deque.__init__) ---

    @make_dynamo_test
    def test_deque_reinit_clears_and_extends(self):
        d = collections.deque(range(-5, 0))
        d.__init__(range(3))
        self.assertEqual(list(d), [0, 1, 2])

    @make_dynamo_test
    def test_deque_reinit_resets_maxlen(self):
        d = collections.deque([1, 2], maxlen=2)
        d.__init__(range(4))
        # No maxlen passed -> maxlen reset to None, all items kept
        self.assertEqual(d.maxlen, None)
        self.assertEqual(list(d), [0, 1, 2, 3])

    @make_dynamo_test
    def test_deque_reinit_with_maxlen(self):
        d = collections.deque([1, 2])
        d.__init__(range(5), 3)
        self.assertEqual(d.maxlen, 3)
        self.assertEqual(list(d), [2, 3, 4])

    @make_dynamo_test
    def test_deque_reinit_empty(self):
        d = collections.deque([1, 2, 3])
        d.__init__()
        self.assertEqual(list(d), [])

    @make_dynamo_test
    def test_deque_reinit_negative_maxlen(self):
        d = collections.deque([1, 2])
        with self.assertRaises(ValueError):
            d.__init__(range(3), -1)

    @make_dynamo_test
    def test_deque_reinit_float_maxlen(self):
        d = collections.deque([1, 2])
        with self.assertRaises(TypeError):
            d.__init__(maxlen=2.0)

    @make_dynamo_test
    def test_deque_reinit_str_maxlen(self):
        d = collections.deque([1, 2])
        with self.assertRaises(TypeError):
            d.__init__(maxlen="3")

    @make_dynamo_test
    def test_deque_ctor_float_maxlen(self):
        with self.assertRaises(TypeError):
            collections.deque([1, 2], maxlen=2.0)

    @make_dynamo_test
    def test_deque_reinit_overflow_maxlen(self):
        d = collections.deque([1, 2])
        with self.assertRaises(OverflowError):
            d.__init__(maxlen=2**63)

    @make_dynamo_test
    def test_deque_ctor_bool_maxlen(self):
        # bool is an int subclass; CPython accepts it.
        d = collections.deque(range(5), maxlen=True)
        self.assertEqual(list(d), [4])

    # --- deque copy (deque.copy / copy.copy / __copy__) ---

    @make_dynamo_test
    def test_deque_copy_method(self):
        d = collections.deque([1, 2, 3])
        e = d.copy()
        self.assertEqual(list(e), [1, 2, 3])
        self.assertIsNone(e.maxlen)
        d.append(4)
        self.assertEqual(list(e), [1, 2, 3])

    @make_dynamo_test
    def test_deque_copy_preserves_maxlen(self):
        d = collections.deque([1, 2, 3], maxlen=3)
        e = d.copy()
        self.assertEqual(list(e), [1, 2, 3])
        self.assertEqual(e.maxlen, 3)

    @make_dynamo_test
    def test_deque_copy_module(self):
        import copy

        d = collections.deque([1, 2], maxlen=5)
        e = copy.copy(d)
        self.assertEqual(list(e), [1, 2])
        self.assertEqual(e.maxlen, 5)

    @make_dynamo_test
    def test_deque_copy_shares_elements(self):
        mut = [10]
        d = collections.deque([mut])
        e = d.copy()
        mut[0] = 11
        self.assertEqual(list(d), list(e))

    @make_dynamo_test
    def test_deque_copy_too_many_args(self):
        d = collections.deque([1, 2])
        with self.assertRaises(TypeError):
            d.copy(1)

    # --- deque iterator mutation detection ---

    @make_dynamo_test
    def test_deque_iter_mutated_pop_raises(self):
        d = collections.deque("abcdefg")
        it = iter(d)
        d.pop()
        with self.assertRaises(RuntimeError):
            next(it)

    @make_dynamo_test
    def test_deque_iter_mutated_append_raises(self):
        d = collections.deque()
        it = iter(d)
        d.append(10)
        with self.assertRaises(RuntimeError):
            next(it)

    @make_dynamo_test
    def test_deque_reversed_iter_mutated_raises(self):
        d = collections.deque("abc")
        it = reversed(d)
        d.appendleft("z")
        with self.assertRaises(RuntimeError):
            next(it)

    @make_dynamo_test
    def test_deque_iter_unmutated_ok(self):
        d = collections.deque("abc")
        self.assertEqual(list(iter(d)), ["a", "b", "c"])
        self.assertEqual(list(reversed(d)), ["c", "b", "a"])

    @make_dynamo_test
    def test_deque_reverse_iterator_type(self):
        klass = type(reversed(collections.deque()))
        self.assertEqual(list(klass(collections.deque("abcd"))), list(reversed("abcd")))

    @make_dynamo_test
    def test_deque_forward_iterator_type(self):
        klass = type(iter(collections.deque()))
        self.assertEqual(list(klass(collections.deque("abcd"))), list("abcd"))

    @make_dynamo_test
    def test_deque_reverse_iterator_bad_arg(self):
        klass = type(reversed(collections.deque()))
        with self.assertRaises(TypeError):
            klass([1, 2, 3])

    # Eager parity: only mutations that bump CPython's deque->state invalidate
    # an active iterator. reverse() and setitem do NOT bump; delitem and a
    # non-empty extend do.

    @make_dynamo_test
    def test_deque_iter_reverse_does_not_raise(self):
        d = collections.deque("abcdefg")
        it = iter(d)
        d.reverse()
        self.assertEqual(list(it), list("gfedcba"))

    @make_dynamo_test
    def test_deque_iter_setitem_does_not_raise(self):
        d = collections.deque("abcdefg")
        it = iter(d)
        d[0] = "Z"
        self.assertEqual(next(it), "Z")

    @make_dynamo_test
    def test_deque_reversed_iter_reads_live_items(self):
        d = collections.deque([1, 2, 3])
        it = reversed(d)
        self.assertEqual(next(it), 3)
        d[1] = 99
        self.assertEqual(next(it), 99)
        d.reverse()
        self.assertEqual([*it], [3])

    @parametrize("factory", [iter, reversed])
    @parametrize("consumer", ["list", "tuple", "unpack"])
    @make_dynamo_test
    def test_deque_iter_bulk_mutation(self, factory, consumer):
        d = collections.deque([1, 2, 3])
        it = factory(d)
        next(it)
        d.append(4)
        self.assertEqual(it.__length_hint__(), 2)
        with self.assertRaisesRegex(RuntimeError, "deque mutated"):
            if consumer == "list":
                list(it)
            elif consumer == "tuple":
                tuple(it)
            else:
                _ = [*it]
        self.assertEqual(it.__length_hint__(), 0)
        with self.assertRaises(RuntimeError if factory is iter else StopIteration):
            next(it)

    @parametrize("count", [-1, 0, 1, 2])
    @make_dynamo_test
    def test_deque_iter_inplace_repeat(self, count):
        d = collections.deque([1, 2], maxlen=3)
        it = iter(d)
        d *= count
        if count == 1:
            self.assertEqual(list(it), [1, 2])
        else:
            with self.assertRaisesRegex(RuntimeError, "deque mutated during iteration"):
                next(it)

        empty = collections.deque()
        empty_it = iter(empty)
        empty *= count
        with self.assertRaises(StopIteration):
            next(empty_it)

    @make_dynamo_test
    def test_deque_iter_inplace_repeat_full(self):
        d = collections.deque([1, 2], maxlen=2)
        it = iter(d)
        d *= 2
        self.assertEqual(list(it), [1, 2])

        single = collections.deque([1], maxlen=1)
        single_it = iter(single)
        single *= 2
        with self.assertRaisesRegex(RuntimeError, "deque mutated during iteration"):
            next(single_it)

    @make_dynamo_test
    def test_deque_iter_inplace_repeat_overflow(self):
        d = collections.deque([1, 2], maxlen=2)
        it = iter(d)
        with self.assertRaises(MemoryError):
            d *= sys.maxsize
        self.assertEqual(list(it), [1, 2])

    @make_dynamo_test
    def test_deque_iter_rotate_overflow(self):
        d = collections.deque([1, 2])
        it = iter(d)
        with self.assertRaises(OverflowError):
            d.rotate(sys.maxsize + 1)
        self.assertEqual(list(it), [1, 2])

    @parametrize("items", [(), (1,)])
    @make_dynamo_test
    def test_deque_iter_clear(self, items):
        d = collections.deque(items)
        it = iter(d)
        d.clear()
        with self.assertRaises(RuntimeError if items else StopIteration):
            next(it)

    @make_dynamo_test
    def test_deque_iter_reinit_empty_with_maxlen(self):
        d = collections.deque()
        it = iter(d)
        d.__init__(maxlen=1)
        self.assertEqual(d.maxlen, 1)
        with self.assertRaises(StopIteration):
            next(it)

    @parametrize("method", ["extend", "extendleft"])
    @make_dynamo_test
    def test_deque_iter_extend_maxlen_zero(self, method):
        d = collections.deque(maxlen=0)
        it = iter(d)
        source = iter([1, 2])
        getattr(d, method)(source)
        self.assertEqual(list(source), [])
        with self.assertRaises(StopIteration):
            next(it)

    @parametrize("method, expected", [("extend", [1, 2, 1]), ("extendleft", [1, 1, 2])])
    @make_dynamo_test
    def test_deque_extend_consumes_own_iterator_one_at_a_time(self, method, expected):
        d = collections.deque([1, 2])
        it = iter(d)
        with self.assertRaisesRegex(RuntimeError, "deque mutated during iteration"):
            getattr(d, method)(it)
        self.assertEqual(list(d), expected)

    @make_dynamo_test
    def test_deque_iter_delitem_raises(self):
        d = collections.deque("abcdefg")
        it = iter(d)
        del d[0]
        with self.assertRaises(RuntimeError):
            next(it)

    @make_dynamo_test
    def test_deque_iter_extend_empty_does_not_raise(self):
        d = collections.deque("abcdefg")
        it = iter(d)
        d.extend([])
        next(it)  # must not raise

    @make_dynamo_test
    def test_deque_iter_extendleft_empty_does_not_raise(self):
        d = collections.deque("abcdefg")
        it = iter(d)
        d.extendleft([])
        next(it)  # must not raise

    @make_dynamo_test
    def test_deque_iter_extend_nonempty_raises(self):
        d = collections.deque("abcdefg")
        it = iter(d)
        d.extend([1])
        with self.assertRaises(RuntimeError):
            next(it)

    # --- torch.Size concatenation ---

    @make_dynamo_test
    def test_torch_size_concat(self):
        s1 = torch.Size([1, 2, 3])
        s2 = torch.Size([4, 5])
        result = s1 + s2
        self.assertEqual(result, torch.Size([1, 2, 3, 4, 5]))
        self.assertIsInstance(result, torch.Size)

    @make_dynamo_test
    def test_torch_size_concat_empty(self):
        s1 = torch.Size([])
        s2 = torch.Size([1, 2])
        result = s1 + s2
        self.assertEqual(result, torch.Size([1, 2]))

    @make_dynamo_test
    def test_torch_size_inplace_concat(self):
        s = torch.Size([1, 2])
        s += torch.Size([3, 4])
        self.assertEqual(s, torch.Size([1, 2, 3, 4]))
        self.assertIsInstance(s, torch.Size)

    @make_dynamo_test
    def test_torch_size_concat_with_tuple(self):
        # torch.Size + tuple works since torch.Size subclasses tuple
        s = torch.Size([1, 2])
        result = s + (3, 4)
        self.assertEqual(list(result), [1, 2, 3, 4])
        self.assertIsInstance(result, torch.Size)

    @make_dynamo_test
    def test_torch_size_concat_with_user_defined_tuple(self):
        # torch.Size + UserDefinedTuple should work
        s = torch.Size([1, 2])
        ud_tuple = UserDefinedTuple([3, 4])
        result = s + ud_tuple
        self.assertEqual(list(result), [1, 2, 3, 4])
        self.assertIsInstance(result, torch.Size)

    @make_dynamo_test
    def test_torch_size_concat_multiple_tuples(self):
        # torch.Size + regular tuple + UserDefinedTuple
        s = torch.Size([1, 2])
        result = s + (3, 4) + UserDefinedTuple([5, 6])
        self.assertEqual(list(result), [1, 2, 3, 4, 5, 6])
        self.assertIsInstance(result, torch.Size)

    # --- User-defined sequence class ---

    @make_dynamo_test
    def test_user_defined_sequence_concat(self):
        a = UserDefinedSequence([1, 2])
        b = UserDefinedSequence([3, 4])
        result = a + b
        self.assertEqual(result, UserDefinedSequence([1, 2, 3, 4]))

    @make_dynamo_test
    def test_user_defined_sequence_inplace_concat(self):
        a = UserDefinedSequence([1, 2])
        a += UserDefinedSequence([3, 4])
        self.assertEqual(a, UserDefinedSequence([1, 2, 3, 4]))

    @make_dynamo_test
    def test_user_defined_sequence_empty(self):
        a = UserDefinedSequence([])
        b = UserDefinedSequence([1, 2])
        result = a + b
        self.assertEqual(result, UserDefinedSequence([1, 2]))

    @make_dynamo_test
    def test_user_defined_sequence_chained(self):
        a = UserDefinedSequence([1])
        b = UserDefinedSequence([2])
        c = UserDefinedSequence([3])
        result = a + b + c
        self.assertEqual(result, UserDefinedSequence([1, 2, 3]))


instantiate_parametrized_tests(TestSqConcat)


class TestSqRepeat(torch._dynamo.test_case.TestCase):
    """Tests for sq_repeat (*) and sq_inplace_repeat (*=) on sequences."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self._u_prev = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True

    def tearDown(self):
        super().tearDown()
        torch._dynamo.config.enable_trace_unittest = self._u_prev

    # --- User-defined subclasses: the inherited C sq_repeat slot ---

    @make_dynamo_test
    def test_user_defined_list_repeat(self):
        # CPython runs list's inherited C sq_repeat: result is a plain list,
        # not the subclass
        result = UserDefinedList([1, 2]) * 2
        self.assertEqual(result, [1, 2, 1, 2])
        self.assertIs(type(result), list)

    @make_dynamo_test
    def test_user_defined_list_repeat_reflected(self):
        result = 2 * UserDefinedList([5])
        self.assertEqual(result, [5, 5])
        self.assertIs(type(result), list)

    @make_dynamo_test
    def test_user_defined_tuple_repeat(self):
        result = UserDefinedTuple([1, 2]) * 2
        self.assertEqual(result, (1, 2, 1, 2))
        self.assertIs(type(result), tuple)

    @make_dynamo_test
    def test_user_defined_list_inplace_repeat(self):
        # in-place repeat mutates the object: type and identity preserved
        a = UserDefinedList([1])
        b = a
        a *= 3
        self.assertEqual(list(a), [1, 1, 1])
        self.assertIs(type(a), UserDefinedList)
        self.assertIs(a, b)


class TestSubscript(torch._dynamo.test_case.TestCase):
    """Tests for mp_subscript ([]) on lists and tuples."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self._u_prev = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True

    def tearDown(self):
        super().tearDown()
        torch._dynamo.config.enable_trace_unittest = self._u_prev

    @make_dynamo_test
    def test_list_index_out_of_range(self):
        for lst in ([1, 2], UserDefinedList([1, 2])):
            with self.assertRaisesRegex(IndexError, "^list index out of range$"):
                lst[5]

    @make_dynamo_test
    def test_tuple_index_out_of_range(self):
        for t in ((1, 2), UserDefinedTuple((1, 2)), torch.Size([1, 2])):
            with self.assertRaisesRegex(IndexError, "^tuple index out of range$"):
                t[5]


# ---------------------------------------------------------------------------
# sq_ass_item / mp_ass_subscript on sequences (__setitem__)
# ---------------------------------------------------------------------------


class _WithSetitem:
    """Sequence-shaped class with explicit __setitem__ (int keys)."""

    def __init__(self, data):
        self.data = data

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value


class _MutableSequence:
    """Custom sequence with __setitem__ via sq_ass_item."""

    def __init__(self, data):
        self.data = list(data)

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def __len__(self):
        return len(self.data)


# (label, factory) — factory builds an instance from a list.
_SEQUENCE_TYPES = [
    ("list", list),
    ("deque", collections.deque),
    ("WithSetitem", _WithSetitem),
    ("MutableSequence", _MutableSequence),
]


class TestSqAssItem(torch._dynamo.test_case.TestCase):
    """All sequence __setitem__ tests in one class."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self._u_prev = torch._dynamo.config.enable_trace_unittest
        self._b_prev = torch._dynamo.config.enable_trace_load_build_class
        torch._dynamo.config.enable_trace_unittest = True
        torch._dynamo.config.enable_trace_load_build_class = True

    def tearDown(self):
        super().tearDown()
        torch._dynamo.config.enable_trace_unittest = self._u_prev
        torch._dynamo.config.enable_trace_load_build_class = self._b_prev

    # -- parameterized over sequence container type --

    @parametrize("label,factory", _SEQUENCE_TYPES)
    @make_dynamo_test
    def test_setitem_basic(self, label, factory):
        c = factory([1, 2, 3])
        c[0] = 100
        self.assertEqual(c[0], 100)

    @parametrize("label,factory", _SEQUENCE_TYPES)
    @make_dynamo_test
    def test_setitem_multiple(self, label, factory):
        c = factory([1, 2, 3])
        c[0] = 100
        c[1] = 200
        self.assertEqual(c[0], 100)
        self.assertEqual(c[1], 200)

    @parametrize("label,factory", _SEQUENCE_TYPES)
    @make_dynamo_test
    def test_setitem_replaces_value(self, label, factory):
        c = factory([1, 2, 3])
        c[0] = 999
        self.assertEqual(c[0], 999)

    @parametrize("label,factory", _SEQUENCE_TYPES)
    @make_dynamo_test
    def test_setitem_negative_index(self, label, factory):
        c = factory([1, 2, 3])
        c[-1] = 777
        self.assertEqual(c[-1], 777)

    # -- list slice (mp_ass_subscript_impl slice branch) --

    @make_dynamo_test
    def test_slice_basic(self):
        lst = [1, 2, 3, 4, 5]
        lst[1:3] = [10, 20]
        self.assertEqual(lst, [1, 10, 20, 4, 5])

    @make_dynamo_test
    def test_slice_step(self):
        lst = [1, 2, 3, 4, 5]
        lst[::2] = [10, 30, 50]
        self.assertEqual(lst, [10, 2, 30, 4, 50])

    @make_dynamo_test
    def test_slice_extending(self):
        lst = [1, 2, 3]
        lst[10:] = [4, 5]
        self.assertEqual(lst, [1, 2, 3, 4, 5])

    @make_dynamo_test
    def test_slice_shrinking(self):
        lst = [1, 2, 3, 4, 5]
        lst[1:4] = [99]
        self.assertEqual(lst, [1, 99, 5])

    @make_dynamo_test
    def test_slice_empty_insert(self):
        lst = [1, 2, 3]
        lst[1:1] = [10, 20]
        self.assertEqual(lst, [1, 10, 20, 2, 3])

    @make_dynamo_test
    def test_slice_full_replace(self):
        lst = [1, 2, 3]
        lst[:] = [10, 20, 30, 40]
        self.assertEqual(lst, [10, 20, 30, 40])

    @make_dynamo_test
    def test_slice_negative(self):
        lst = [1, 2, 3, 4, 5]
        lst[-2:] = [99, 100]
        self.assertEqual(lst, [1, 2, 3, 99, 100])

    # -- nb_index path (bool key) --

    @make_dynamo_test
    def test_nb_index_bool_key(self):
        lst = [1, 2, 3]
        lst[True] = 99
        self.assertEqual(lst[1], 99)

    # -- SymNode key --

    @make_dynamo_test
    def test_symnode_list_key(self):
        t = torch.randn(5)
        lst = [0, 0, 0, 0, 0]
        lst[t.shape[0] - 1] = 99
        self.assertEqual(lst[4], 99)

    @make_dynamo_test
    def test_symnode_list_key_zero(self):
        t = torch.randn(5)
        lst = [0, 0, 0, 0, 0]
        lst[t.shape[0] - 5] = 99
        self.assertEqual(lst[0], 99)

    @make_dynamo_test
    def test_symnode_list_key_then_read(self):
        t = torch.randn(5)
        lst = [10, 20, 30, 40, 50]
        idx = t.shape[0] - 3
        lst[idx] = 999
        self.assertEqual(lst[idx], 999)
        self.assertEqual(lst[2], 999)

    @make_dynamo_test
    def test_symnode_slice_stop(self):
        t = torch.randn(3)
        lst = [1, 2, 3, 4, 5]
        lst[1 : t.shape[0]] = [88, 99]
        self.assertEqual(lst, [1, 88, 99, 4, 5])

    @make_dynamo_test
    def test_symnode_slice_start_stop(self):
        t = torch.randn(4)
        lst = [1, 2, 3, 4, 5]
        lst[t.shape[0] - 3 : t.shape[0]] = [77, 88, 99]
        self.assertEqual(lst, [1, 77, 88, 99, 5])

    @make_dynamo_test
    def test_symnode_deque_key(self):
        t = torch.randn(5)
        d = collections.deque([0, 0, 0, 0, 0])
        d[t.shape[0] - 1] = 99
        self.assertEqual(d[4], 99)

    @make_dynamo_test
    def test_symnode_mutable_sequence_key(self):
        t = torch.randn(5)
        seq = _MutableSequence([0, 0, 0, 0, 0])
        seq[t.shape[0] - 2] = 99
        self.assertEqual(seq[3], 99)

    # -- list subclass --

    @make_dynamo_test
    def test_subclass_list_inherited(self):
        class L(list):
            pass

        lst = L([1, 2, 3])
        lst[0] = 99
        self.assertEqual(lst[0], 99)
        self.assertEqual(list(lst), [99, 2, 3])

        # slice
        lst2 = L([1, 2, 3, 4, 5])
        lst2[1:3] = [88, 99]
        self.assertEqual(list(lst2), [1, 88, 99, 4, 5])

        # negative
        lst3 = L([1, 2, 3])
        lst3[-1] = 99
        self.assertEqual(lst3[-1], 99)

    @make_dynamo_test
    def test_subclass_list_extra_state(self):
        class L(list):
            def __init__(self, *args):
                super().__init__(*args)
                self.write_count = 0

            def __setitem__(self, key, value):
                self.write_count += 1
                super().__setitem__(key, value)

        lst = L([0, 0, 0])
        lst[0] = 5
        lst[1] = 6
        self.assertEqual(lst[0], 5)
        self.assertEqual(lst[1], 6)
        self.assertEqual(lst.write_count, 2)

        # replace existing
        lst2 = L([10, 20, 30])
        lst2[1] = 99
        self.assertEqual(lst2[1], 99)
        self.assertEqual(lst2.write_count, 1)

    @make_dynamo_test
    def test_subclass_list_slice_override(self):
        class L(list):
            def __setitem__(self, key, value):
                if isinstance(key, slice):
                    super().__setitem__(key, [v + 100 for v in value])
                else:
                    super().__setitem__(key, value)

        lst = L([1, 2, 3, 4, 5])
        lst[1:3] = [10, 20]
        self.assertEqual(list(lst), [1, 110, 120, 4, 5])

    @make_dynamo_test
    def test_subclass_list_overriding(self):
        class L(list):
            def __setitem__(self, key, value):
                super().__setitem__(key, value + 1000)

        lst = L([0, 0, 0])
        lst[0] = 5
        self.assertEqual(lst[0], 1005)

    @make_dynamo_test
    def test_subclass_list_override_new(self):
        # list.__new__ ignores the initializer arg (PyType_GenericNew) and, when
        # __new__ is overridden, list.__init__ ignores excess keyword args.
        class L(list):
            def __new__(cls, seq, newarg=None):
                self = super().__new__(cls, seq)
                self.newarg = newarg
                return self

        lst = L([1, 2], newarg=3)
        self.assertIs(type(lst), L)
        self.assertEqual(list(lst), [1, 2])
        self.assertEqual(lst.newarg, 3)

    @make_dynamo_test
    def test_subclass_list_inherited_new(self):
        # __new__ override is inherited through an intermediate base; the kwarg
        # tolerance still applies since B's tp_new is not list's.
        class A(list):
            def __new__(cls, seq, newarg=None):
                self = super().__new__(cls, seq)
                self.newarg = newarg
                return self

        class B(A):
            pass

        lst = B([1, 2], newarg=3)
        self.assertIs(type(lst), B)
        self.assertEqual(list(lst), [1, 2])
        self.assertEqual(lst.newarg, 3)

    @make_dynamo_test
    def test_subclass_list_no_new_rejects_init_kwargs(self):
        # Without a __new__ override, list.__init__ rejects keyword args on
        # 3.11+ (the tp_new check was added when it moved to argument clinic);
        # 3.10 tolerates them.
        class L(list):
            pass

        with self.assertRaises(TypeError):
            L([1, 2], newarg=3)

    # -- mutation visibility --

    def test_mutation_outer_list_persists(self):
        outer = [1, 2, 3]

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            outer[0] = 99
            return x + 1

        f(torch.zeros(1))
        self.assertEqual(outer, [99, 2, 3])

    @make_dynamo_test
    def test_mutation_setitem_then_read(self):
        lst = [1, 2, 3]
        lst[0] = 99
        v = lst[0]
        self.assertEqual(v, 99)

    @make_dynamo_test
    def test_mutation_list_of_dicts(self):
        lst = [{"a": 1}, {"b": 2}]
        lst[0]["a"] = 100
        self.assertEqual(lst[0]["a"], 100)

    @make_dynamo_test
    def test_mutation_multiple_sequential(self):
        lst = [0, 0, 0, 0, 0]
        lst[0] = 1
        lst[1] = 2
        lst[2] = 3
        lst[3] = 4
        lst[4] = 5
        self.assertEqual(lst, [1, 2, 3, 4, 5])

    # -- misc index handling --

    @make_dynamo_test
    def test_list_int_var_index(self):
        lst = [1, 2, 3]
        idx = 1
        lst[idx] = 42
        self.assertEqual(lst[1], 42)

    @make_dynamo_test
    def test_list_negative_index_middle(self):
        lst = [1, 2, 3, 4, 5]
        lst[-2] = 88
        self.assertEqual(lst[-2], 88)
        self.assertEqual(lst[3], 88)

    @make_dynamo_test
    def test_list_negative_index_last(self):
        lst = [1, 2, 3, 4, 5]
        lst[-1] = 99
        self.assertEqual(lst[-1], 99)
        self.assertEqual(lst[4], 99)

    @make_dynamo_test
    def test_mutable_sequence_negative_index(self):
        seq = _MutableSequence([1, 2, 3, 4, 5])
        seq[-1] = 99
        self.assertEqual(seq[-1], 99)
        self.assertEqual(seq[4], 99)

    # -- errors --

    @make_dynamo_test
    def test_error_list_out_of_bounds(self):
        lst = [1, 2, 3]
        with self.assertRaises(IndexError):
            lst[10] = 100

    @make_dynamo_test
    def test_error_list_negative_oob(self):
        lst = [1, 2, 3]
        with self.assertRaises(IndexError):
            lst[-100] = 1

    @make_dynamo_test
    def test_error_list_string_key(self):
        lst = [1, 2, 3]
        with self.assertRaises(TypeError):
            lst["a"] = 1

    @make_dynamo_test
    def test_error_list_float_key(self):
        lst = [1, 2, 3]
        with self.assertRaises(TypeError):
            lst[2.5] = 1

    @make_dynamo_test
    def test_error_tuple_setitem(self):
        t = (1, 2, 3)
        with self.assertRaises(TypeError):
            t[0] = 1  # type: ignore[index]

    @make_dynamo_test
    def test_error_str_setitem(self):
        s = "abc"
        with self.assertRaises(TypeError):
            s[0] = "x"  # type: ignore[index]

    @make_dynamo_test
    def test_error_bytes_setitem(self):
        b = b"abc"
        with self.assertRaises(TypeError):
            b[0] = 1  # type: ignore[index]

    @make_dynamo_test
    def test_error_frozenset_setitem(self):
        fs = frozenset([1, 2, 3])
        with self.assertRaises(TypeError):
            fs[0] = 1  # type: ignore[index]

    # -- slice assignment errors --

    @make_dynamo_test
    def test_error_slice_step_zero(self):
        lst = [1, 2, 3, 4, 5]
        with self.assertRaisesRegex(ValueError, "slice step cannot be zero"):
            lst[::0] = [10, 20]

    @make_dynamo_test
    def test_error_range_slice_step_zero(self):
        with self.assertRaisesRegex(ValueError, "slice step cannot be zero"):
            range(5)[::0]

    @make_dynamo_test
    def test_error_extended_slice_size_mismatch(self):
        lst = [1, 2, 3, 4, 5]
        with self.assertRaisesRegex(
            ValueError, "attempt to assign sequence of size .* to extended slice"
        ):
            lst[::2] = [10, 20]

    @make_dynamo_test
    def test_error_slice_non_iterable_simple(self):
        lst = [1, 2, 3]
        # CPython 3.12.5+ reports "must assign iterable to extended slice" even
        # for simple slices; earlier versions say "can only assign an iterable".
        # See https://github.com/pytorch/pytorch/issues/187774.
        with self.assertRaisesRegex(
            TypeError,
            "must assign iterable to extended slice|can only assign an iterable",
        ):
            lst[1:2] = 99  # type: ignore[assignment]

    @make_dynamo_test
    def test_error_slice_non_iterable_extended(self):
        lst = [1, 2, 3, 4, 5]
        with self.assertRaisesRegex(
            TypeError, "must assign iterable to extended slice"
        ):
            lst[::2] = 99  # type: ignore[assignment]

    # -- slice assignment: alternative RHS types --

    @make_dynamo_test
    def test_slice_assign_tuple_rhs(self):
        lst = [1, 2, 3, 4, 5]
        lst[1:3] = (10, 20)
        self.assertEqual(lst, [1, 10, 20, 4, 5])

    @make_dynamo_test
    def test_slice_assign_string_rhs(self):
        lst = [1, 2, 3]
        lst[1:2] = "ab"
        self.assertEqual(lst, [1, "a", "b", 3])

    @make_dynamo_test
    def test_slice_assign_negative_step(self):
        lst = [1, 2, 3, 4, 5]
        lst[::-1] = [50, 40, 30, 20, 10]
        self.assertEqual(lst, [10, 20, 30, 40, 50])

    @make_dynamo_test
    def test_slice_assign_empty_to_simple_slice(self):
        lst = [1, 2, 3, 4, 5]
        lst[1:4] = []
        self.assertEqual(lst, [1, 5])

    def test_slice_mutation_visible_outside(self):
        # Outer list (captured by closure) mutated via slice assignment inside
        # a compiled function. Verifies side_effects.mutation is registered on
        # the slice path of mp_ass_subscript_impl.
        outer = [1, 2, 3, 4, 5]

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            outer[1:3] = [10, 20]
            return x + 1

        f(torch.zeros(1))
        self.assertEqual(outer, [1, 10, 20, 4, 5])

    # -- __delitem__ (NULL value via mp_ass_subscript / sq_ass_item) --
    # Only list/deque among the parametrized types support __delitem__.

    @parametrize(
        "label,factory",
        [("list", list), ("deque", collections.deque)],
    )
    @make_dynamo_test
    def test_delitem_basic(self, label, factory):
        c = factory([1, 2, 3, 4, 5])
        del c[2]
        self.assertEqual(list(c), [1, 2, 4, 5])

    @parametrize(
        "label,factory",
        [("list", list), ("deque", collections.deque)],
    )
    @make_dynamo_test
    def test_delitem_negative(self, label, factory):
        c = factory([1, 2, 3, 4, 5])
        del c[-1]
        self.assertEqual(list(c), [1, 2, 3, 4])

    @make_dynamo_test
    def test_delitem_list_first(self):
        lst = [1, 2, 3]
        del lst[0]
        self.assertEqual(lst, [2, 3])

    @make_dynamo_test
    def test_delitem_list_slice(self):
        lst = [1, 2, 3, 4, 5]
        del lst[1:3]
        self.assertEqual(lst, [1, 4, 5])

    @make_dynamo_test
    def test_delitem_list_slice_step(self):
        lst = [1, 2, 3, 4, 5]
        del lst[::2]
        self.assertEqual(lst, [2, 4])

    @make_dynamo_test
    def test_delitem_list_full_slice(self):
        lst = [1, 2, 3]
        del lst[:]
        self.assertEqual(lst, [])

    @make_dynamo_test
    def test_delitem_list_multiple(self):
        lst = [1, 2, 3, 4, 5]
        del lst[0]
        del lst[0]
        self.assertEqual(lst, [3, 4, 5])

    @make_dynamo_test
    def test_delitem_symnode_key(self):
        t = torch.randn(5)
        lst = [10, 20, 30, 40, 50]
        del lst[t.shape[0] - 1]
        self.assertEqual(lst, [10, 20, 30, 40])

    @make_dynamo_test
    def test_delitem_error_oob(self):
        lst = [1, 2, 3]
        with self.assertRaises(IndexError):
            del lst[10]

    @make_dynamo_test
    def test_delitem_error_string_key(self):
        lst = [1, 2, 3]
        with self.assertRaises(TypeError):
            del lst["a"]

    @make_dynamo_test
    def test_delitem_error_tuple(self):
        t = (1, 2, 3)
        with self.assertRaises(TypeError):
            del t[0]  # type: ignore[attr-defined]

    @make_dynamo_test
    def test_delitem_error_str(self):
        s = "abc"
        with self.assertRaises(TypeError):
            del s[0]  # type: ignore[attr-defined]

    @make_dynamo_test
    def test_delitem_subclass_list_inherited(self):
        class L(list):
            pass

        lst = L([1, 2, 3, 4])
        del lst[1]
        self.assertEqual(list(lst), [1, 3, 4])

    @make_dynamo_test
    def test_delitem_subclass_list_override(self):
        class L(list):
            def __init__(self, *args):
                super().__init__(*args)
                self.del_count = 0

            def __delitem__(self, key):
                self.del_count += 1
                super().__delitem__(key)

        lst = L([1, 2, 3])
        del lst[0]
        del lst[0]
        self.assertEqual(list(lst), [3])
        self.assertEqual(lst.del_count, 2)


instantiate_parametrized_tests(TestSqAssItem)


class _IndexObj:
    def __init__(self, n):
        self.n = int(n)

    def __index__(self):
        return self.n


class TestRangeUserIndex(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # range() and range subscript apply __index__ (PyNumber_Index) to their
    # arguments and slice members.

    def test_range_args_with_index(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return list(range(_IndexObj(2), _IndexObj(6), _IndexObj(2)))

        self.assertEqual(fn(), [2, 4])

    def test_range_slice_with_index(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return range(10)[: _IndexObj(5)]

        self.assertEqual(fn(), range(5))

    def test_range_index_raises(self):
        class IX:
            def __index__(self):
                raise RuntimeError("boom")

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            try:
                range(IX())
                return "no_error"
            except RuntimeError:
                return "runtime_error"

        self.assertEqual(fn(), "runtime_error")

    def test_range_index_non_int(self):
        class IN:
            def __index__(self):
                return "not a number"  # noqa: PLE0305

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            try:
                range(IN())
                return "no_error"
            except TypeError:
                return "type_error"

        self.assertEqual(fn(), "type_error")


@instantiate_parametrized_tests
class TestRangeIndex(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("value", [True, 1.0, 1 + 0j])
    def test_numeric_equality_returns_int(self, value):
        def fn():
            return range(3).index(value)

        result = torch.compile(fn, backend="eager", fullgraph=True)()
        self.assertEqual(result, 1)
        self.assertIs(type(result), int)

    @parametrize(
        "bounds,expected",
        [((1, 8, 2), (1, [1, 3])), ((7, 0, -2), (2, [7, 5, 3]))],
    )
    def test_custom_equality_stops_at_first_match(self, bounds, expected):
        seen = []

        class Match:
            def __eq__(self, other):
                seen.append(other)
                return other % 3 == 0

            def __index__(self):
                raise AssertionError("index() must use equality, not __index__")

        def fn():
            return range(*bounds).index(Match()), seen

        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(), expected)

    def test_int_subclass_uses_overridden_equality(self):
        class Match(int):
            def __eq__(self, other):
                return other == 2

        def fn():
            return range(5).index(Match(99))

        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(), 2)

    def test_int_subclass_uses_inherited_equality(self):
        class IntSubclass(int):
            pass

        def fn():
            return range(3).index(IntSubclass(1))

        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(), 1)

    def test_symbolic_integer_needle(self):
        def fn(x):
            return x + range(10).index(x.shape[0])

        compiled = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
        for size in (3, 4):
            x = torch.zeros(size)
            self.assertEqual(compiled(x), fn(x))

    def test_comparison_exception_propagates(self):
        seen = []

        class Match:
            def __eq__(self, other):
                seen.append(other)
                if other == 2:
                    raise RuntimeError("comparison failed")
                return False

        def fn():
            try:
                range(5).index(Match())
            except RuntimeError:
                return seen
            return None

        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(), [0, 1, 2]
        )

    @parametrize("stop", [0, 3])
    def test_missing_value_does_not_format_needle(self, stop):
        seen = []

        class Missing:
            def __eq__(self, other):
                seen.append(other)
                return False

            def __repr__(self):
                raise RuntimeError("index() must not format the missing value")

        def fn():
            try:
                range(stop).index(Missing())
            except ValueError:
                return seen
            return None

        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(), list(range(stop))
        )

    def test_large_range_non_integer_match(self):
        def fn():
            return range(2**100).index(1 + 0j)

        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(), 1)

    def test_recompiles_for_changed_bounds_and_search_value(self):
        class EqualTo:
            def __init__(self, target):
                self.target = target

            def __eq__(self, other):
                return other == self.target

        def fn(x, values, needle):
            return x + values.index(needle)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        x = torch.zeros(3)
        needle = EqualTo(3)
        self.assertEqual(compiled(x, range(-1, 8, 2), needle), x + 2)
        self.assertEqual(counter.frame_count, 1)
        needle.target = 5
        self.assertEqual(compiled(x, range(-1, 8, 2), needle), x + 3)
        self.assertEqual(counter.frame_count, 2)
        self.assertEqual(compiled(x, range(9, -2, -2), needle), x + 2)
        self.assertEqual(counter.frame_count, 3)


@instantiate_parametrized_tests
class TestRangeCount(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("backend", ["eager", "aot_eager"])
    @parametrize("value", [True, 1.0, 1 + 0j, 2.5])
    def test_numeric_equality(self, backend, value):
        def fn(x):
            return x + range(3).count(value)

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend=backend, fullgraph=True)(x), fn(x))

    @parametrize("bounds", [(0, 5, 1), (5, 0, -2), (0, 0, 1)])
    def test_custom_equality_counts_all_matches(self, bounds):
        class Match:
            def __init__(self):
                self.seen = []

            def __eq__(self, other):
                self.seen.append(other)
                return other % 2 == 1

        def fn(x):
            needle = Match()
            return x + range(*bounds).count(needle), needle.seen

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_int_subclass_uses_overridden_equality(self):
        class Match(int):
            def __eq__(self, other):
                return other % 2 == 1

        def fn(x):
            return x + range(5).count(Match(99))

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_int_subclass_uses_inherited_equality(self):
        class IntSubclass(int):
            pass

        def fn(x):
            return x + range(3).count(IntSubclass(1))

        x = torch.tensor(0)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_symbolic_integer_needle(self):
        def fn(x):
            return x + range(10).count(x.shape[0])

        compiled = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
        for size in (3, 12):
            x = torch.zeros(size)
            self.assertEqual(compiled(x), fn(x))

    def test_comparison_exception_propagates(self):
        seen = []

        class Match:
            def __eq__(self, other):
                seen.append(other)
                if other == 2:
                    raise RuntimeError("comparison failed")
                return False

        def fn():
            try:
                range(5).count(Match())
            except RuntimeError:
                return seen
            return None

        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(), [0, 1, 2]
        )

    def test_changed_bounds_and_search_value(self):
        class EqualTo:
            def __init__(self, target):
                self.target = target

            def __eq__(self, other):
                return other == self.target

        def fn(x, values, needle):
            return x + values.count(needle)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        x = torch.zeros(3)
        needle = EqualTo(3)
        self.assertEqual(compiled(x, range(5), needle), x + 1)
        self.assertEqual(counter.frame_count, 1)
        needle.target = 9
        self.assertEqual(compiled(x, range(5), needle), x)
        self.assertEqual(counter.frame_count, 2)
        self.assertEqual(compiled(x, range(10, 0, -1), needle), x + 1)
        self.assertEqual(counter.frame_count, 3)


class TestRangeIteratorSetstate(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # range_iterator.__setstate__(k) sets the iterator index, clamped to
    # [0, len], mirroring CPython rangeiter_setstate.

    def test_setstate_resumes_from_index(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            it = iter(range(10, 20, 2))
            it.__setstate__(2)
            return list(it)

        self.assertEqual(fn(), [14, 16, 18])

    def test_setstate_on_reversed(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            it = reversed(range(10, 20, 2))
            it.__setstate__(3)
            return list(it)

        self.assertEqual(fn(), [12, 10])

    def test_setstate_negative_clamps_to_zero(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            it = iter(range(5))
            it.__setstate__(-100)
            return list(it)

        self.assertEqual(fn(), [0, 1, 2, 3, 4])

    def test_setstate_overshoot_clamps_to_len(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            it = iter(range(5))
            it.__setstate__(100)
            return list(it)

        self.assertEqual(fn(), [])

    def test_setstate_after_partial_consume(self):
        # __setstate__ is RELATIVE to the current advanced position: after two
        # next() calls (index 2), __setstate__(7) advances 7 more -> index 9,
        # so only [9] remains. Matches eager CPython.
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            it = iter(range(10))
            next(it)
            next(it)
            it.__setstate__(7)
            return list(it)

        self.assertEqual(fn(), [9])

    def test_length_hint_tracks_index(self):
        # After one next() (index 1), __setstate__(4) advances 4 -> index 5,
        # so 5 items remain. Matches eager CPython.
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            it = iter(range(10))
            next(it)
            it.__setstate__(4)
            return it.__length_hint__()

        self.assertEqual(fn(), 5)


class TestRangeDynamicBounds(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # With assume_static_by_default=False a captured range object's
    # start/stop/step are wrapped as symbolic ints; range math must specialize
    # them instead of assuming a plain python constant.
    @torch._dynamo.config.patch(assume_static_by_default=False)
    def test_range_index_symbolic_bounds(self):
        keys = range(10)

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return keys[0]

        self.assertEqual(fn(), 0)

    @torch._dynamo.config.patch(assume_static_by_default=False)
    def test_range_slice_symbolic_bounds(self):
        keys = range(1, 10, 2)

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return keys[1:3]

        self.assertEqual(fn(), range(1, 10, 2)[1:3])

    @torch._dynamo.config.patch(assume_static_by_default=False)
    def test_range_iter_symbolic_bounds(self):
        keys = range(5)

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return list(keys)

        self.assertEqual(fn(), [0, 1, 2, 3, 4])


class TestRangeContains(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # range.__contains__ uses the arithmetic fast path only for exact int/bool
    # operands; everything else falls back to an __eq__ linear scan, matching
    # CPython range_contains / _PySequence_IterSearch.
    def test_non_int_members(self):
        class AlwaysEq:
            def __eq__(self, other):
                return True

            def __hash__(self):
                return 0

        class IntSubclassEq(int):
            def __eq__(self, other):
                return True

            def __hash__(self):
                return 0

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return (
                1.0 in range(3),
                True in range(3),
                (1 + 0j) in range(3),
                AlwaysEq() in range(3),
                IntSubclassEq(11) in range(10),
                5 in range(3),
                2.5 in range(3),
            )

        self.assertEqual(fn(), (True, True, True, True, True, False, False))

    def test_symbolic_integer_needle(self):
        def fn(x):
            return x + (x.shape[0] in range(10))

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        for size in (3, 12):
            x = torch.zeros(size)
            self.assertEqual(compiled(x), fn(x))
        self.assertEqual(counter.frame_count, 2)

    def test_negative_step_and_strided(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return (
                -1 in range(0, -20, -1),
                1.0 in range(0, -20, -1),
                2 in range(0, 101, 2),
                1 in range(0, 101, 2),
                2.0 in range(0, 101, 2),
                100.0 in range(0, 101, 2),
            )

        self.assertEqual(fn(), (True, False, True, False, True, True))


class TestDequeConstruct(torch._dynamo.test_case.TestCase):
    """Tests for collections.deque() construction under Dynamo."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self._u_prev = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True

    def tearDown(self):
        super().tearDown()
        torch._dynamo.config.enable_trace_unittest = self._u_prev

    @make_dynamo_test
    def test_deque_bad_kwarg_raises_typeerror(self):
        with self.assertRaises(TypeError):
            collections.deque(unsupported_arg=[])

    @make_dynamo_test
    def test_deque_too_many_positional_raises_typeerror(self):
        with self.assertRaises(TypeError):
            collections.deque([1], [2], [3])

    @make_dynamo_test
    def test_deque_valid_construction(self):
        d = collections.deque([1, 2, 3], maxlen=5)
        self.assertEqual(list(d), [1, 2, 3])
        self.assertEqual(d.maxlen, 5)

    @make_dynamo_test
    def test_deque_maxlen_conversion(self):
        # maxlen is a Py_ssize_t, so a bool arrives as a plain int.
        d = collections.deque([1], maxlen=True)
        self.assertEqual(d.maxlen, 1)
        self.assertIs(type(d.maxlen), int)
        self.assertEqual(collections.deque([1], maxlen=None).maxlen, None)
        with self.assertRaises(ValueError):
            collections.deque([1], maxlen=-1)
        with self.assertRaises(TypeError):
            collections.deque([1], maxlen=1.0)

    @make_dynamo_test
    def test_deque_iterable_by_name_and_position_raises_typeerror(self):
        # Must be a catchable TypeError, not a leaked StopIteration.
        with self.assertRaises(TypeError):
            collections.deque([1], iterable=[2])

    @make_dynamo_test
    def test_deque_valid_kwargs_over_positional_limit_raises_typeerror(self):
        # total (positional + keyword) > 2 with only valid kwarg names.
        with self.assertRaises(TypeError):
            collections.deque([1], [2], maxlen=3)

    @make_dynamo_test
    def test_deque_bad_kwarg_over_limit_reports_count(self):
        # CPython reports the arg-count TypeError (not the bad kwarg) here.
        with self.assertRaises(TypeError):
            collections.deque([], maxlen=1, bad=2)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
