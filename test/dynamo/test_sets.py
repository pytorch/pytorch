# Owner(s): ["module: dynamo"]

# TODO: move set tests from test_functions.py/test_misc.py to this file

import math
import unittest
from collections import OrderedDict
from collections.abc import Iterable

import torch
import torch._dynamo.test_case
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.exc import Unsupported
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    make_dynamo_test,
    munge_exc,
    parametrize,
)
from torch.testing._internal.logging_utils import LoggingTestCase, make_logging_test


_global_tensor_keys = set()


class SetSubclass(set):
    pass


class FrozenstSubclass(frozenset):
    pass


class BadCmp:
    # Elements collide on hash (so __eq__ runs during set insertion/lookup),
    # and __eq__ raises so the error must propagate.  Mirrors CPython
    # test_set.py BadCmp.
    def __hash__(self):
        return 1

    def __eq__(self, other):
        raise RuntimeError


class _CollidingKey:
    def __init__(self):
        self.hash_value = 17
        self.armed = False

    def __hash__(self):
        return self.hash_value

    def __eq__(self, other):
        if self.armed:
            raise ValueError("unexpected comparison")
        return self is other


class _CountingKey(_CollidingKey):
    hashes = 0
    comparisons = 0

    def __hash__(self):
        self.hashes += 1
        return super().__hash__()

    def __eq__(self, other):
        self.comparisons += 1
        return super().__eq__(other)


class _BaseSetTests(torch._dynamo.test_case.TestCase):
    def setUp(self):
        self.old = torch._dynamo.config.enable_trace_unittest
        torch._dynamo.config.enable_trace_unittest = True
        super().setUp()

    def tearDown(self):
        torch._dynamo.config.enable_trace_unittest = self.old
        return super().tearDown()

    def assertEqual(self, a, b):
        return self.assertTrue(a == b, lambda msg: f"{msg}\n{a} != {b}")

    def assertNotEqual(self, a, b):
        return self.assertTrue(a != b, lambda msg: f"{msg}\n{a} == {b}")


class CustomSetTests(_BaseSetTests):
    class CustomSet(set):
        def add(self, item):
            return super().add(item + 1)

        def contains(self, item):
            return True

    thetype = CustomSet

    @make_dynamo_test
    def test_custom_add(self):
        s = self.thetype([1, 2])
        s.add(3)
        self.assertTrue(s == {1, 2, 4})

    @make_dynamo_test
    def test_custom_contains(self):
        s = self.thetype([1, 2])
        self.assertTrue(s.contains(3))


class CustomNewSetTests(_BaseSetTests):
    # No class between the leaf and set/frozenset overrides __new__ at all
    # -- tp_new must resolve the owner by walking the MRO, not by checking
    # self.value.__new__ identity for a fixed list of known base types.
    class PlainSet(set):
        pass

    class GrandchildPlainSet(PlainSet):
        pass

    class PlainFrozenset(frozenset):
        pass

    class GrandchildPlainFrozenset(PlainFrozenset):
        pass

    @make_dynamo_test
    def test_set_new_exact_type(self):
        s = set.__new__(set)
        s.add(1)
        self.assertTrue(s == {1})

    @make_dynamo_test
    def test_frozenset_new_exact_type(self):
        s = frozenset.__new__(frozenset)
        self.assertTrue(s == frozenset())

    @make_dynamo_test
    def test_set_new_ignores_kwargs(self):
        # set.__new__ (tp_new) silently ignores extra args/kwargs -- only
        # set.__init__ (called separately) actually populates the set.
        s = set.__new__(set, [1, 2], extra="ignored")
        self.assertTrue(s == set())

    @make_dynamo_test
    def test_frozenset_new_rejects_kwargs(self):
        self.assertRaises(
            TypeError, lambda: frozenset.__new__(frozenset, [1, 2], extra=1)
        )

    @make_dynamo_test
    def test_set_new_multilevel_no_override_ignores_extra_args(self):
        s = self.GrandchildPlainSet.__new__(
            self.GrandchildPlainSet, [1, 2], extra="ignored"
        )
        self.assertTrue(type(s) is self.GrandchildPlainSet)
        self.assertTrue(s == set())

    @make_dynamo_test
    def test_frozenset_new_multilevel_no_override_rejects_kwargs(self):
        self.assertRaises(
            TypeError,
            lambda: self.GrandchildPlainFrozenset.__new__(
                self.GrandchildPlainFrozenset, [1, 2], extra=1
            ),
        )


@instantiate_parametrized_tests
class MiscTests(torch._dynamo.test_case.TestCase):
    def test_isdisjoint_with_generator(self):
        n = 0

        def gen():
            nonlocal n
            n += 1
            yield 1
            n += 2
            yield 2
            n += 3
            yield 3

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            nonlocal n
            s = {2, 4, 5}
            s.isdisjoint(gen())
            if n == 3:
                return x.sin()
            return x.cos()

        x = torch.randn(1)
        y = fn(x)
        self.assertEqual(y, x.sin())

    def test_intersection_stops_after_last_match(self):
        def fn(x):
            members = {1}
            result = members.intersection([1, []])
            other = iter([1, 2])
            members.intersection_update(other)
            tail = iter([1, 2])
            disjoint = members.isdisjoint(tail)
            return x + 1, result, members, next(other), disjoint, next(tail)

        x = torch.zeros(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("kind", ["tensor", "parameter", "static"])
    def test_set_tensor_tuple_lookup(self, kind):
        def fn(x, members):
            key = (x, 1)
            return x + int(key in members), x + len(members.intersection({key}))

        x = torch.ones(2)
        if kind == "parameter":
            x = torch.nn.Parameter(x)
        elif kind == "static":
            torch._dynamo.mark_static_address(x, guard=True)
        members = {(x, True)}
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        # A miss must also guard against the next input aliasing a stored key.
        for _ in range(2):
            other = x.clone()
            if kind == "parameter":
                other = torch.nn.Parameter(other)
            self.assertEqual(compiled(other, members), fn(other, members))
            self.assertEqual(compiled(x, members), fn(x, members))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("operation", ["contains", "cond", "pop"])
    def test_set_reuse_with_fresh_tensor_keys(self, operation):
        def fn(x, members):
            if operation == "contains":
                return x + int((x,) in members)
            if operation == "pop":
                return x + members.pop()[0]
            return torch.cond(
                x.sum() > 0,
                lambda y: y + len(members),
                lambda y: y - len(members),
                (x,),
            )

        x = torch.ones(2)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        # Keep the tensors alive so their identities cannot be recycled.
        keys = [{(x + i,)} for i in range(torch._dynamo.config.recompile_limit + 1)]
        for members in keys:
            expected = fn(x, members.copy())
            self.assertEqual(compiled(x, members), expected)
            self.assertEqual(len(members), int(operation != "pop"))
        self.assertEqual(counter.frame_count, 1)

    def test_set_update_alias_guard(self):
        def fn(x, left, right):
            left.update(right)
            right.add(5)
            return x + len(left)

        x = torch.ones(2)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        # A deleted entry changes the layout, but only aliasing changes len.
        for right in ({1}, {1, 9}):
            right.discard(9)
            left = {1}
            self.assertEqual(compiled(x, left, right), x + 1)
            self.assertEqual(left, {1})
            self.assertEqual(right, {1, 5})
        self.assertEqual(counter.frame_count, 1)
        (entry,) = _debug_get_cache_entry_list(fn.__code__)
        self.assertNotIn("replay_set_methods", entry.code.co_names)
        self.assertNotIn("clone_set_with_keys", entry.code.co_names)
        self.assertEqual(compiled(x, left, left), x + 2)
        self.assertEqual(left, {1, 5})
        self.assertEqual(counter.frame_count, 2)

        # The update must read right before the later add.
        left, right = {1}, {2}
        self.assertEqual(compiled(x, left, right), x + 2)
        self.assertEqual(left, {1, 2})
        self.assertEqual(right, {2, 5})

    def test_set_update_nan_identity(self):
        def fn(x, left, right):
            left.update(right)
            return x + len(left)

        x = torch.ones(2)
        nan = float("nan")
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, {nan}, {float("nan")}), x + 2)
        self.assertEqual(compiled(x, {nan}, {nan}), x + 1)

    def test_discard_aliased_tensor_tuple(self):
        def fn(x, members):
            members.discard((x.contiguous(),))
            return x + len(members)

        x = torch.ones(2)
        members = {(x,)}
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, members), x)
        self.assertEqual(len(members), 0)

    def test_global_set_tensor_tuple(self):
        def fn(x):
            return x + int((x,) in _global_tensor_keys)

        x = torch.ones(2)
        _global_tensor_keys.add((x,))
        self.addCleanup(_global_tensor_keys.clear)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), x + 1)
        self.assertEqual(compiled(x.clone()), x)

    def test_return_set_preserves_pop_cursor(self):
        def fn(x):
            members = {0, 1}
            members.add(members.pop())
            return x + 1, members

        x = torch.zeros(1)
        _, expected = fn(x)
        _, actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(actual.pop(), expected.pop())
        self.assertEqual(actual, expected)

    def test_union_dict_preserves_iteration(self):
        def fn(x, mapping):
            return x + 1, tuple(set().union(mapping))

        x = torch.ones(1)
        mapping = dict.fromkeys((1, 2, 3, 8, 16))
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, mapping), fn(x, mapping))

    def test_difference_does_not_recompare_stored_keys(self):
        def fn(x):
            first, second = _CollidingKey(), _CollidingKey()
            members = {first, second}
            first.armed = second.armed = True
            result = members.difference([first, second])
            return x + 1, len(members), result

        x = torch.zeros(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_copy_input_set_does_not_compare_keys(self):
        def fn(x, members):
            copies = (
                members.copy(),
                members.union(),
                members.difference(()),
                members.intersection(members),
            )
            # Only a real lookup should call the stored key's __eq__.
            try:
                copies[0].add(_CollidingKey())
            except ValueError:
                return x + 1, copies
            return x, copies

        first, second = _CountingKey(), _CountingKey()
        members = {first, second}
        first.armed = second.armed = True
        first.hashes = second.hashes = first.comparisons = second.comparisons = 0
        x = torch.zeros(1)
        result, copies = torch.compile(fn, backend="eager", fullgraph=True)(x, members)
        self.assertEqual(result, x + 1)
        self.assertEqual(first.hashes + second.hashes, 0)
        self.assertEqual(first.comparisons + second.comparisons, 1)
        self.assertEqual(len({id(s) for s in (*copies, members)}), 5)
        for copied in copies:
            self.assertEqual({id(key) for key in copied}, {id(first), id(second)})
            copied.clear()
        self.assertEqual(len(members), 2)

    def test_union_reuses_captured_hashes(self):
        def fn(x, left, right):
            result = left.union(right)
            left.update(right)
            return x + len(left), result

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        first, second, nested = _CountingKey(), _CountingKey(), _CountingKey()
        wrapped = (nested,)
        for run in (fn, compiled, compiled):
            left, right = {first, wrapped}, {second}
            first.hashes = second.hashes = nested.hashes = 0
            first.comparisons = second.comparisons = 0
            value, result = run(torch.zeros(1), left, right)
            self.assertEqual(value, torch.full((1,), 3.0))
            self.assertIsNot(result, left)
            self.assertEqual(first.hashes + second.hashes + nested.hashes, 0)
            self.assertEqual(first.comparisons + second.comparisons, 2)
            for members in (left, result):
                self.assertEqual(
                    {id(k) for k in members}, {id(first), id(second), id(wrapped)}
                )

    def test_return_set_copy_with_new_key(self):
        def fn(x):
            key = _CollidingKey()
            members = {key, 17}
            key.armed = True
            return x + 1, members.copy(), key

        x = torch.zeros(1)
        result, copied, key = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertTrue(key.armed)
        self.assertEqual(result, x + 1)
        self.assertTrue(any(item is key for item in copied))
        self.assertEqual([item for item in copied if item is not key], [17])

    def test_return_set_copy_with_nested_key_fields(self):
        class Key:
            def __init__(self, value, shared):
                self.payload = [[value]]
                self.shared = shared

            def __hash__(self):
                return 42

            def __eq__(self, other):
                if self.shared is not other.shared:
                    raise AssertionError("keys should share the same list")
                return getattr(self, "payload", None) == getattr(other, "payload", None)

        def fn(x):
            shared = []
            a, b = Key(1, shared), Key(2, shared)
            return x + 1, {a, b}.copy(), a, b

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for i in range(2):
            result, members, a, b = compiled(torch.tensor(i))
            self.assertEqual(result.item(), i + 1)
            self.assertEqual({id(member) for member in members}, {id(a), id(b)})
            self.assertIs(a.shared, b.shared)

    def test_return_set_copy_with_colliding_slots(self):
        def fn(x, a, b):
            members = {a, b}.copy()
            return x + len(members), list(members), members

        x = torch.zeros(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        # Both integers start at slot 5 in an eight-slot table. Reinserting
        # them in iteration order can swap their positions.
        expected, order, _ = fn(x, 53, 61)
        for _ in range(2):
            result, observed, members = compiled(x, 53, 61)
            self.assertEqual(result, expected)
            self.assertEqual(observed, order)
            self.assertEqual(list(members), order)

    @parametrize("write", ["before_tuple", "change_rule", "configure", "same_value"])
    def test_set_copy_with_mutated_equality_state(self, write):
        settings = [True, 0]
        change_rule = write == "change_rule"

        class Key:
            def __init__(self, value):
                self.value = value

            def __hash__(self):
                return 42

            def __eq__(self, other):
                return self.value == other.value if settings[0] else True

        class InputKey(Key):
            def __hash__(self):
                return 42 if settings[0] else 41

        def fn(x, a, b):
            if change_rule:
                settings[0] = True
                a, b = Key(1), Key(2)
            elif write in ("configure", "same_value"):
                settings[0] = True
                if write == "configure":
                    a, b = InputKey(1), InputKey(2)
            else:
                settings[1] = 7
                a, b = (a,), (b,)
            members = {a, b}
            if change_rule:
                settings[0] = False
            return x + 1, members.copy(), a, b

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for i in range(2):
            settings[:] = [write not in ("change_rule", "configure"), 0]
            result, copied, a, b = compiled(torch.tensor(i), InputKey(1), InputKey(2))
            self.assertEqual(result.item(), i + 1)
            self.assertEqual({id(key) for key in copied}, {id(a), id(b)})
            if write in ("configure", "same_value"):
                self.assertEqual(settings, [True, 0])
                self.assertIn(a, copied)
                self.assertIn(b, copied)
            else:
                self.assertEqual(settings, [False, 0] if change_rule else [True, 7])
        self.assertEqual(counter.frame_count, 1)

    @parametrize("access", ["direct", "nested"])
    def test_return_set_with_indirect_hash_inputs(self, access):
        nested = access == "nested"
        settings = [0, 43]
        buckets = [settings] if nested else settings

        def bucket(index):
            # Mutating the inner list leaves the outer container untouched.
            values = buckets[0] if nested else buckets
            return int(values[index])

        class Key:
            def __init__(self, index):
                self.index = index

            def __hash__(self):
                return bucket(self.index)

        def fn(x, b):
            # Each key's hash stays stable. The second key comes from
            # the caller and may still be lazy when it is added.
            settings[0] = 42
            a = Key(0)
            members = {a}
            settings[1] = 43
            members.add(b)
            return x + 1, members.copy(), a

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for i in range(2):
            settings[:] = [0, 43]
            b = Key(1)
            result, members, a = compiled(torch.tensor(i), b)
            self.assertEqual(result.item(), i + 1)
            self.assertEqual(settings, [42, 43])
            self.assertEqual(len(members), 2)
            self.assertIn(a, members)
            self.assertIn(b, members)
        self.assertEqual(counter.frame_count, 1)

    @parametrize(
        "operation",
        ["literal", "copy", "add", "update", "copy_then_clear", "copy_then_add"],
    )
    def test_return_set_with_tensor_and_colliding_keys(self, operation):
        settings = [0, 7]

        class Key:
            def __hash__(self):
                return settings[-1]

        def fn(x, key):
            settings[0] = 1
            # Reinserting in iteration order can swap key and 7.
            if operation == "add":
                members = {key, 7}
                members.add(x)
            elif operation == "update":
                members = {key}
                members.update([7, x])
            elif operation == "copy_then_add":
                # The fifth insertion can resize the copied table.
                members = {key, 7, x, 3}.copy()
                members.add(17)
            elif operation == "copy_then_clear":
                # A copy can have a different table size from its source.
                source = {key, 7, x, 10, 11}
                members = source.copy()
                source.clear()
            else:
                members = {key, 7, x}
                if operation == "copy":
                    members = members.copy()
            return x + 1, members

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for i in range(2):
            x, key = torch.tensor(i), Key()
            settings[0] = 0
            expected, reference = fn(x, key)
            settings[0] = 0
            actual, members = compiled(x, key)
            self.assertEqual(actual, expected)
            self.assertEqual(settings, [1, 7])
            self.assertEqual(list(map(id, members)), list(map(id, reference)))
            self.assertIn(key, members)
            self.assertIn(x, members)
            while reference:
                self.assertIs(members.pop(), reference.pop())
        self.assertEqual(counter.frame_count, 1)

    def test_set_iterator_length_hint(self):
        # setiter_len/dictiter_len: __length_hint__ returns the number of
        # not-yet-consumed elements and decreases as the iterator advances.
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            results = []
            for obj in ({1, 2, 3}, {1: "a", 2: "b"}, {1: "a"}.values()):
                it = iter(obj)
                results.append(it.__length_hint__())
                next(it)
                results.append(it.__length_hint__())
            results.append(iter(set()).__length_hint__())
            return x.sin(), results

        x = torch.randn(1)
        y, results = fn(x)
        self.assertEqual(y, x.sin())
        self.assertEqual(results, [3, 2, 2, 1, 1, 0, 0])

    def test_hash_table_iterator_types(self):
        from torch.utils._ordered_set import OrderedSet

        def fn(x, input_keys):
            d = {"a": 1}
            od = OrderedDict(a=1)
            iterables = [
                *(d, d.keys(), d.values(), d.items()),
                *(od, od.keys(), od.values(), od.items()),
                *({1}, frozenset({1}), OrderedSet([1]), input_keys),
            ]
            return x + 1, [type(iter(obj)).__name__ for obj in iterables]

        args = (torch.zeros(1), {"a": 1}.keys())
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(*args), opt_fn(*args))

    def test_id_arithmetic_in_custom_hash_fullgraph(self):
        # id() of an object created inside the compiled region is a fake,
        # compile-time-only int. Bitwise/arithmetic ops on it (a common way to
        # derive a __hash__, e.g. CPython test_set.test_subclass_with_custom_hash)
        # must not graph break and must stay compile-time. Covers set,
        # frozenset, and subclass bases whose __hash__ masks id(self).
        class HSet(set):
            def __hash__(self):
                return int((id(self) & 0x7FFFFFFF) ^ 3)

        class HFrozen(frozenset):
            def __hash__(self):
                return int((id(self) & 0x7FFFFFFF) ^ 3)

        class HSubclass(SetSubclass):
            def __hash__(self):
                return int((id(self) & 0x7FFFFFFF) ^ 3)

        for cls in (HSet, HFrozen, HSubclass):

            @torch.compile(backend="eager", fullgraph=True)
            def fn(x):
                s = cls()
                f = set()
                f.add(s)
                present = s in f
                f.discard(s)
                return x + 1, present

            res, present = fn(torch.zeros(1))
            self.assertEqual(res, torch.ones(1))
            self.assertTrue(present)

    def test_id_arithmetic_ops_stay_compile_time(self):
        # A spread of int arithmetic/bitwise/unary ops on a fake id() value
        # all stay compile-time-only and can serve as a hash without breaking.
        class H(set):
            def __hash__(self):
                i = id(self)
                return int((i & 0xFFFF) | (i >> 4) ^ (~i) + (i * 2) - (i // 3))

        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            f = {H()}
            return x + 1, len(f)

        res, n = fn(torch.zeros(1))
        self.assertEqual(res, torch.ones(1))
        self.assertEqual(n, 1)

    def test_set_pop_does_not_rehash(self):
        class HashCountingKey:
            def __init__(self):
                self.hash_count = 0

            def __hash__(self):
                self.hash_count += 1
                return 17

        def fn(x):
            key = HashCountingKey()
            members = {key}
            popped = members.pop()
            return x + 1, popped is key, key.hash_count, len(members)

        x = torch.zeros(1)
        expected = torch.ones(1), True, 1, 0
        self.assertEqual(fn(x), expected)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    def test_set_pop_does_not_compare_stored_keys(self):
        def fn(x):
            first, second = _CollidingKey(), _CollidingKey()
            members = {first, second}
            first.armed = second.armed = True
            popped, remaining = members.pop(), members.pop()
            if popped is first and remaining is second:
                return x + 1, True, len(members)
            if popped is second and remaining is first:
                return x + 1, False, len(members)
            raise AssertionError("pop returned an unexpected member")

        x = torch.zeros(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))

    def test_do_not_rehash_dict_keys(self):
        # Building a set/frozenset (or subclass) from a dict must reuse the
        # dict's stored hashes instead of re-invoking __hash__, mirroring
        # CPython's set_update_internal fast path.  Also covers the explicit
        # base-slot call `int.__hash__(self)` inside the custom __hash__.
        class HashCountingInt(int):
            def __init__(self, *args):
                self.hash_count = 0

            def __hash__(self):
                self.hash_count += 1
                return int.__hash__(self)

        def run(thetype, n):
            d = dict.fromkeys(map(HashCountingInt, range(n)))
            counts = [sum(e.hash_count for e in d)]
            s = thetype(d)
            counts.append(sum(e.hash_count for e in d))
            s.difference(d)
            counts.append(sum(e.hash_count for e in d))
            dict.fromkeys(set(d))
            counts.append(sum(e.hash_count for e in d))
            dict.fromkeys(frozenset(d))
            counts.append(sum(e.hash_count for e in d))
            return counts, len(s)

        for thetype in (set, frozenset, SetSubclass, FrozenstSubclass):
            n = 10
            ref = run(thetype, n)
            res = torch.compile(run, backend="eager", fullgraph=True)(thetype, n)
            self.assertEqual(ref, res)
            # Every key hashed exactly once (during the initial fromkeys).
            self.assertEqual(ref[0], [n] * 5)

    def test_unbound_contains(self):
        # set/frozenset.__contains__ are METH_COEXIST methods, not slot wrappers.
        def fn():
            return (
                set.__contains__({1, 2}, 1),
                set.__contains__(SetSubclass({1}), 2),
                frozenset.__contains__(frozenset({1}), 1),
                frozenset.__contains__(FrozenstSubclass({1}), 2),
                # An unhashable set key is retried as a frozenset.
                frozenset.__contains__(frozenset({frozenset({1})}), {1}),
            )

        self.assertEqual(fn(), torch.compile(fn, backend="eager", fullgraph=True)())

    def test_ordered_set_contains_unhashable_set_raises(self):
        # Only set/frozenset retry an unhashable set key as a frozenset.
        from torch.utils._ordered_set import OrderedSet

        def fn():
            try:
                OrderedSet([frozenset({1})]).__contains__({1})
                return "no error"
            except TypeError:
                return "TypeError"

        self.assertEqual(fn(), torch.compile(fn, backend="eager", fullgraph=True)())


@instantiate_parametrized_tests
class DictSetOperandTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("mapping_type", (dict, OrderedDict))
    @parametrize(
        "operation",
        ("set", "frozenset", "update", "union", "symmetric_difference", "isdisjoint"),
    )
    def test_dict_operand_keys(self, mapping_type, operation):
        def fn(x, mapping):
            if operation == "set":
                result = set(mapping)
            elif operation == "frozenset":
                result = frozenset(mapping)
            else:
                result = {"a", "z"}
                if operation == "update":
                    result.update(mapping)
                else:
                    result = getattr(result, operation)(mapping)
            return x + 1, result

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        frame_counts = []
        for value, keys in enumerate(
            (
                ("a", "b"),
                ("a", "b"),  # values are irrelevant to set operations
                ("a",),
                (),
                ("a", "c"),
                ("a", "b", "c"),
                ("b", "a"),
                ("a", "b"),
            )
        ):
            mapping = mapping_type.fromkeys(keys, value)
            expected = fn(x, mapping)
            actual = compiled(x, mapping)
            self.assertEqual(actual, expected)
            self.assertIs(type(actual[1]), type(expected[1]))
            frame_counts.append(counter.frame_count)
        self.assertEqual(frame_counts, [1, 1, 2, 3, 4, 5, 6, 6])

    @parametrize("operation", ["isdisjoint", "intersection", "difference"])
    def test_dict_operand_order_observed_by_equality(self, operation):
        events = []

        class Key:
            def __init__(self, name):
                self.name = name

            def __hash__(self):
                return 0

        class Probe(Key):
            __hash__ = Key.__hash__

            def __eq__(self, other):
                events.append(other.name)
                return False

        def fn(x, mapping):
            events.clear()
            getattr({Probe("probe")}, operation)(mapping)
            return x + 1, tuple(events)

        first, second = Key("first"), Key("second")
        mappings = [dict.fromkeys((first, second)), dict.fromkeys((second, first))]
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        expected = [fn(x, mapping) for mapping in mappings]
        self.assertNotEqual(expected[0][1], expected[1][1])
        for mapping, result in zip(mappings, expected):
            self.assertEqual(compiled(x, mapping), result)
        self.assertEqual(counter.frame_count, 2)


class TestSetGuards(LoggingTestCase):
    def test_membership_after_scalar_key_replaced(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, members):
            return x + (17 in members)

        x = torch.ones(1)
        self.assertEqual(fn(x, {18}), x)
        self.assertEqual(fn(x, {17}), x + 1)
        key = _CountingKey()
        members = {key}
        for _ in range(2):
            key.comparisons = 0
            self.assertEqual(fn(x, members), x)
            self.assertEqual(key.comparisons, 1)

    def test_set_with_function(self):
        s = {
            torch._C._set_grad_enabled,
            "hello",
            torch.amp._exit_autocast,
        }
        cnts = CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True)
        def fn(x, s):
            if torch.amp._exit_autocast in s:
                return x.sin()
            return x.cos()

        x = torch.randn(2)
        y = fn(x, s)
        self.assertEqual(y, x.sin())
        self.assertEqual(cnts.frame_count, 1)

        s.remove(torch.amp._exit_autocast)
        s.add(torch._C._set_fwd_grad_enabled)
        y = fn(x, s)
        self.assertEqual(y, x.cos())
        self.assertEqual(cnts.frame_count, 2)

    @make_logging_test(recompiles=True)
    def test_in_guard(self, records):
        s = {
            "Dynamo",
            "Inductor",
            "PyTorch",
            torch.sin,
        }
        cnts = CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True)
        def fn(x, s):
            if "PyTorch" in s:
                return x.sin()
            return x.cos()

        x = torch.randn(2)
        y = fn(x, s)
        self.assertEqual(y, x.sin())
        self.assertEqual(cnts.frame_count, 1)

        s.remove("PyTorch")
        s.add("Cuda")
        y = fn(x, s)
        self.assertEqual(y, x.cos())
        self.assertEqual(cnts.frame_count, 2)
        self.assertGreater(len(records), 0)
        record = self.getRecord(records, "set.__contains__")
        message = munge_exc(record.getMessage())
        self.assertIn("set.__contains__(s, 'PyTorch')", message)
        expected = (
            "(HINT: Set s must contain item 'PyTorch'; Dynamo specialized the "
            "compiled code on this item being present."
        )
        self.assertIn(expected, message)

    def test_not_in_guard_message(self):
        failures = []

        def fn(x, s):
            if "PyTorch" not in s:
                return x.sin()
            return x.cos()

        compiled_fn = torch._dynamo.optimize(
            "eager", guard_fail_fn=lambda failure: failures.append(failure.reason)
        )(fn)
        x = torch.randn(2)
        compiled_fn(x, set())
        compiled_fn(x, {"PyTorch"})

        self.assertEqual(len(failures), 1)
        self.assertIn("not set.__contains__(s, 'PyTorch')", failures[0])
        expected = (
            "(HINT: Set s must not contain item 'PyTorch'; Dynamo specialized the "
            "compiled code on this item being absent."
        )
        self.assertIn(expected, failures[0])

    def test_set_with_tensors(self):
        s = {
            torch.ones(1),
            torch.tensor([1.0]),
            torch.zeros(1),
        }
        cnts = CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True)
        def fn(x, s):
            z = torch.zeros(1)
            for i in s:
                z += i
            return x + z

        x = torch.tensor([1.0])
        self.assertExpectedInlineMunged(
            Unsupported,
            lambda: fn(x, s),
            """\
Attempted to wrap a set with tensors
  Explanation: Dynamo cannot trace sets of tensors. To get a stable ordering, Dynamo needs to convert the set into a list and the order might not be stable if the set contains tensors.
  Hint: Use a dictionary where the keys are tensors.
  Hint: It may be possible to write Dynamo tracing rules for this code. Please report an issue to PyTorch if you encounter this graph break often and it is causing performance issues.

  Developer debug context: Python set containing torch.Tensor elements

 For more details about this graph break, please visit: https://meta-pytorch.github.io/compile-graph-break-site/gb/gb0222.html

from user code:
   File "test_sets.py", line N, in fn
    for i in s:""",
        )

    def test_set_multiple_types(self):
        s = {
            "PyTorch",
            3.3,
            1j,
            math.nan,
        }
        cnts = CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True)
        def fn(x, s):
            if "PyTorch" in s:
                return x.sin()
            return x.cos()

        x = torch.tensor(1.0)
        y = fn(x, s)
        self.assertEqual(y, x.sin())
        self.assertEqual(cnts.frame_count, 1)

        s.remove("PyTorch")
        y = fn(x, s)
        self.assertEqual(y, x.cos())
        self.assertEqual(cnts.frame_count, 2)

    def test_set_recompile_on_key_pop(self):
        s = {
            torch._C._set_grad_enabled,
            torch.amp._enter_autocast,
            torch.amp._exit_autocast,
        }

        cnts = CompileCounter()

        def fn(x, s):
            if torch.amp._exit_autocast in s:
                return x.sin()
            return x.cos()

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x, s)
        opt_fn(x, s)
        self.assertEqual(res, fn(x, s))
        # No recompilation
        self.assertEqual(cnts.frame_count, 1)

        # Advancing the next pop position does not change membership.
        s.add(s.pop())
        self.assertEqual(opt_fn(x, s), fn(x, s))
        self.assertEqual(cnts.frame_count, 1)

        # Pop a value
        s.remove(torch.amp._exit_autocast)

        res = opt_fn(x, s)
        # Check recompilation
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(res, fn(x, s))

    def test_set_recompile_on_key_change(self):
        s = {
            torch._C._set_grad_enabled,
            torch.amp._enter_autocast,
            torch.amp._exit_autocast,
        }

        cnts = CompileCounter()

        def fn(x, s):
            if torch.amp._exit_autocast in s:
                return x.sin()
            return x.cos()

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        res = opt_fn(x, s)
        opt_fn(x, s)
        self.assertEqual(res, fn(x, s))
        # No recompilation
        self.assertEqual(cnts.frame_count, 1)

        # Pop a value
        s.remove(torch.amp._exit_autocast)
        # Add a different value
        s.add(torch._C._set_autograd_fallback_mode)

        res = opt_fn(x, s)
        # Check recompilation
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(res, fn(x, s))

    @unittest.skip("random failures on Python 3.9")
    def test_set_guard_on_keys_change(self):
        # This test guarantee that we're not triggering any of the dict guards
        # on sets
        s = {
            torch._C._set_grad_enabled,
            torch.amp._enter_autocast,
            torch.amp._exit_autocast,
        }

        cnts = CompileCounter()

        def fn(x, s):
            for e in s:
                x = x * len(str(e))
            return x

        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        opt_fn(torch.randn(4), s)
        opt_fn(torch.randn(4), s)
        # No recompilation
        self.assertEqual(cnts.frame_count, 1)

        # pop and add the same item
        s.remove(torch.amp._exit_autocast)
        # It is not guaranteed that _exit_autocast will be in a specific order
        s.add(torch.amp._exit_autocast)

        x = torch.randn(4)
        res = opt_fn(x, s)
        # Check Dynamo don't recompile
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(res, fn(x, s))


class _FrozensetBase:
    # Frozenset methods
    # + copy
    # + difference
    # + intersection
    # + isdisjoint
    # + issubset
    # + issuperset
    # + symmetric_difference
    # + union
    # BinOps:
    # +, -, |, &, ^, <, >, <=, >=, ==, !=

    @make_dynamo_test
    def test_binop_sub(self):
        p, q = map(self.thetype, ["abc", "bef"])
        self.assertEqual(p - p, self.thetype())
        self.assertEqual(p - q, self.thetype("ac"))
        self.assertEqual(q - p, self.thetype("ef"))
        self.assertRaises(TypeError, lambda: p - 1)
        self.assertEqual(self.thetype.__sub__(p, q), set("ac"))

    @make_dynamo_test
    def test_binop_or(self):
        p, q = map(self.thetype, ["abc", "bef"])
        self.assertEqual(p | p, self.thetype("abc"))
        self.assertEqual(p | q, self.thetype("abcef"))
        self.assertEqual(self.thetype.__or__(p, q), set("abcef"))

    @make_dynamo_test
    def test_binop_and(self):
        p, q = map(self.thetype, ["abc", "bef"])
        self.assertEqual(p & p, self.thetype("abc"))
        self.assertEqual(p & q, self.thetype("b"))
        self.assertEqual(self.thetype.__and__(p, q), set("b"))

    @make_dynamo_test
    def test_binop_xor(self):
        p, q = map(self.thetype, ["abc", "bef"])
        self.assertEqual(p ^ p, self.thetype())
        self.assertEqual(p ^ q, self.thetype("acef"))
        self.assertEqual(self.thetype.__xor__(p, q), set("acef"))

    @make_dynamo_test
    def test_badcmp(self):
        # A comparison error during insertion/lookup must propagate as the
        # user exception.  For frozenset types hasattr(s, "add") is False, so
        # the mutating block is skipped (regression: exact frozenset used to
        # report hasattr(set, "add")).  Mirrors CPython test_set.py test_badcmp.
        s = self.thetype([BadCmp()])
        self.assertRaises(RuntimeError, self.thetype, [BadCmp(), BadCmp()])
        self.assertRaises(RuntimeError, s.__contains__, BadCmp())
        if hasattr(s, "add"):
            self.assertRaises(RuntimeError, s.add, BadCmp())
            self.assertRaises(RuntimeError, s.discard, BadCmp())
            self.assertRaises(RuntimeError, s.remove, BadCmp())

    @make_dynamo_test
    def test_cmp_eq(self):
        p = self.thetype("abc")
        self.assertEqual(p, p)
        for C in set, frozenset, SetSubclass:
            self.assertEqual(p, C("abc"))
            self.assertEqual(p, C(p))
        self.assertTrue(self.thetype.__eq__(p, p))

    @make_dynamo_test
    def test_cmp_ne(self):
        p, q = map(self.thetype, ["abc", "bef"])
        self.assertNotEqual(p, q)
        self.assertNotEqual(q, p)
        for C in set, frozenset, SetSubclass, dict.fromkeys, str, list, tuple:
            self.assertNotEqual(p, C("abe"))
        self.assertNotEqual(p, 1)
        self.assertTrue(self.thetype.__ne__(p, q))

    @make_dynamo_test
    def test_cmp_less_than(self):
        p, q, r = map(self.thetype, ["abc", "bef", "ab"])
        self.assertFalse(p < p)
        self.assertFalse(p < q)
        self.assertTrue(r < p)
        self.assertFalse(r < q)
        self.assertFalse(self.thetype.__lt__(p, p))

    @make_dynamo_test
    def test_cmp_greater_than(self):
        p, q, r = map(self.thetype, ["abc", "bef", "ab"])
        self.assertFalse(p > p)
        self.assertFalse(p > q)
        self.assertTrue(p > r)
        self.assertFalse(q > r)
        self.assertFalse(self.thetype.__gt__(p, p))

    @make_dynamo_test
    def test_cmp_less_than_or_equal(self):
        p, q, r = map(self.thetype, ["abc", "bef", "ab"])
        self.assertTrue(p <= p)
        self.assertFalse(p <= q)
        self.assertTrue(r <= p)
        self.assertFalse(r <= q)
        self.assertTrue(self.thetype.__le__(p, p))

    @make_dynamo_test
    def test_cmp_greater_than_or_equal(self):
        p, q, r = map(self.thetype, ["abc", "bef", "ab"])
        self.assertTrue(p >= p)
        self.assertFalse(p >= q)
        self.assertTrue(p >= r)
        self.assertFalse(q >= r)
        self.assertTrue(self.thetype.__ge__(p, p))

    @make_dynamo_test
    def test_copy(self):
        p = self.thetype("abc")
        q = p.copy()
        self.assertEqual(p, q)
        self.assertRaises(TypeError, p.copy, 1)
        self.assertEqual(self.thetype.copy(p), p)

    @make_dynamo_test
    def test_issubset(self):
        p, q, r = map(self.thetype, ["abc", "bc", "bef"])
        self.assertTrue(q.issubset(p))
        self.assertFalse(r.issubset(p))
        self.assertRaises(TypeError, p.issubset)
        self.assertRaises(TypeError, p.issubset, 1)
        self.assertRaises(TypeError, p.issubset, [[]])
        self.assertTrue(self.thetype.issubset(q, p))

    @make_dynamo_test
    def test_issuperset(self):
        p, q, r = map(self.thetype, ["abc", "bc", "bef"])
        self.assertTrue(p.issuperset(q))
        self.assertFalse(p.issuperset(r))
        self.assertRaises(TypeError, p.issuperset)
        self.assertRaises(TypeError, p.issuperset, 1)
        self.assertRaises(TypeError, p.issuperset, [[]])
        self.assertTrue(self.thetype.issuperset(p, q))

    @make_dynamo_test
    def test_constructor_iterable(self):
        p = self.thetype("abc")
        self.assertIsInstance(p, self.thetype)
        self.assertIsInstance(p, Iterable)

    @make_dynamo_test
    def test_new_or_init(self):
        # set/frozenset constructors reject extra positional args and any
        # keyword arguments; set().__init__ rejects keywords even with 0 args.
        self.assertRaises(TypeError, set, [], 2)
        self.assertRaises(TypeError, frozenset, [], 2)
        self.assertRaises(TypeError, set, a=1)
        self.assertRaises(TypeError, frozenset, a=1)
        self.assertRaises(TypeError, set().__init__, a=1)

    @make_dynamo_test
    def test_equality(self):
        a = self.thetype("abc")
        for typ in (self.thetype, set, frozenset):
            self.assertEqual(a, typ(a))
            self.assertTrue(a == typ(a))
            self.assertTrue(a.__eq__(typ(a)))
            self.assertTrue(self.thetype.__eq__(a, typ(a)))

    @make_dynamo_test
    def test_in_frozenset(self):
        item = self.thetype("abc")
        container = self.thetype([frozenset("abc")])
        self.assertIn(item, container)

    @make_dynamo_test
    def test_contains(self):
        s = self.thetype(["a", "b", "c"])
        self.assertIn("a", s)
        self.assertNotIn("d", s)
        self.assertTrue(s.__contains__("a"))
        self.assertTrue(self.thetype.__contains__(s, "b"))

    @make_dynamo_test
    def test_isdisjoint(self):
        x = self.thetype({"apple", "banana", "cherry"})
        y = self.thetype({"google", "microsoft", "apple"})
        z = self.thetype({"shoes", "flipflops", "sneakers"})
        self.assertFalse(x.isdisjoint(y))
        self.assertTrue(x.isdisjoint(z))
        self.assertRaises(TypeError, x.isdisjoint)
        self.assertRaises(TypeError, x.isdisjoint, 1)
        self.assertRaises(TypeError, x.isdisjoint, [[]])
        p, q = map(self.thetype, ["abc", "bef"])
        self.assertFalse(self.thetype.isdisjoint(p, q))

    @make_dynamo_test
    def test_intersection(self):
        set1 = self.thetype({"apple", "banana", "cherry"})
        set2 = self.thetype({"google", "microsoft", "apple"})
        set3 = self.thetype({"shoes", "flipflops", "apple"})
        intersection_set = set1.intersection(set2, set3)
        self.assertEqual(intersection_set, {"apple"})
        self.assertRaises(TypeError, set1.intersection, 1)
        self.assertRaises(TypeError, set1.intersection, [[]])
        p, q = map(self.thetype, ["abc", "bef"])
        self.assertEqual(self.thetype.intersection(p, q), {"b"})

    @make_dynamo_test
    def test_union(self):
        p, q, r = map(self.thetype, ["abc", "bc", "bef"])
        union_set = p.union(q, r)
        self.assertEqual(union_set, {"a", "b", "c", "e", "f"})
        self.assertRaises(TypeError, p.union, 1)
        self.assertRaises(TypeError, p.union, [[]])
        s = self.thetype.union(q, r)
        self.assertEqual(s, {"b", "c", "e", "f"})

    @make_dynamo_test
    def test_difference(self):
        set1 = self.thetype({"apple", "banana", "cherry"})
        set2 = self.thetype({"google", "microsoft", "apple"})
        set3 = self.thetype({"shoes", "flipflops", "sneakers"})
        difference_set = set1.difference(set2, set3)
        self.assertEqual(difference_set, {"banana", "cherry"})
        self.assertRaises(TypeError, set1.difference, 1)
        self.assertRaises(TypeError, set1.difference, [[]])
        p, q = map(self.thetype, ["abc", "bef"])
        self.assertEqual(self.thetype.difference(p, q), {"a", "c"})

    @make_dynamo_test
    def test_symmetric_difference(self):
        set1 = self.thetype({"apple", "banana", "cherry"})
        set2 = self.thetype({"google", "microsoft", "apple"})
        symmetric_diff_set = set1.difference(set2)
        self.assertEqual(symmetric_diff_set, {"banana", "cherry"})
        self.assertRaises(TypeError, set1.symmetric_difference)
        self.assertRaises(TypeError, set1.symmetric_difference, 1)
        self.assertRaises(TypeError, set1.symmetric_difference, [[]])
        p, q = map(self.thetype, ["abc", "bef"])
        symmetric_diff_set = self.thetype.symmetric_difference(p, q)
        self.assertEqual(symmetric_diff_set, {"a", "c", "e", "f"})

    @make_dynamo_test
    def test_to_frozenset(self):
        set1 = frozenset(self.thetype({"apple", "banana", "cherry"}))
        self.assertIsInstance(set1, frozenset)
        self.assertEqual(len(set1), 3)

    @make_dynamo_test
    def test_to_set(self):
        set1 = frozenset(self.thetype({"apple", "banana", "cherry"}))
        self.assertIsInstance(set1, frozenset)
        self.assertEqual(len(set1), 3)


class _SetBase(_FrozensetBase):
    # Set Methods
    # + add
    # + clear
    # - copy (inherited from frozenset)
    # - difference (inherited from frozenset)
    # + difference_update
    # + discard
    # - intersection (inherited from frozenset)
    # + intersection_update
    # - isdisjoint (inherited from frozenset)
    # - issubset (inherited from frozenset)
    # - issuperset (inherited from frozenset)
    # + pop
    # + remove
    # - symmetric_difference (inherited from frozenset)
    # + symmetric_difference_update
    # - union (inherited from frozenset)
    # + update

    @make_dynamo_test
    def test_add(self):
        p = self.thetype("abc")
        p.add("d")
        self.assertEqual(p, {"a", "b", "c", "d"})
        p.add("a")
        self.assertEqual(p, {"a", "b", "c", "d"})
        self.assertRaises(TypeError, p.add, ["ab"])
        self.assertRaises(TypeError, p.add)
        self.thetype.add(p, "e")
        self.assertEqual(p, {"a", "b", "c", "d", "e"})

    @make_dynamo_test
    def test_clear(self):
        p = self.thetype("abc")
        p.clear()
        self.assertEqual(p, set())
        p = self.thetype("abc")
        self.thetype.clear(p)
        self.assertEqual(len(p), 0)

    @make_dynamo_test
    def test_remove(self):
        p = self.thetype("abc")
        self.assertEqual(p.remove("a"), None)
        self.assertEqual(p, {"b", "c"})
        self.assertRaises(KeyError, p.remove, "a")
        p = self.thetype("abc")
        self.thetype.remove(p, "b")
        self.assertEqual(p, self.thetype({"a", "c"}))

    @make_dynamo_test
    def test_intersection_update(self):
        set1 = self.thetype({"apple", "banana", "cherry"})
        set2 = self.thetype({"google", "microsoft", "apple"})
        set3 = self.thetype({"shoes", "flipflops", "apple"})
        self.assertIsNone(set1.intersection_update(set2, set3))
        self.assertEqual(set1, {"apple"})
        self.assertRaises(TypeError, set1.intersection_update, [[]])
        p, q = map(self.thetype, ["abc", "bef"])
        self.thetype.intersection_update(p, q)
        self.assertEqual(p, {"b"})

    @make_dynamo_test
    def test_difference_update(self):
        set1 = self.thetype({"apple", "banana", "cherry"})
        set2 = self.thetype({"google", "microsoft", "apple"})
        set3 = self.thetype({"shoes", "flipflops", "sneakers"})
        self.assertIsNone(set1.difference_update(set2, set3))
        self.assertEqual(set1, {"banana", "cherry"})
        self.assertRaises(TypeError, set1.difference_update, [[]])
        p, q = map(self.thetype, ["abc", "bef"])
        self.thetype.difference_update(p, q)
        self.assertEqual(p, {"a", "c"})

    @make_dynamo_test
    def test_symmetric_difference_update(self):
        set1 = self.thetype({"apple", "banana", "cherry"})
        set2 = self.thetype({"google", "microsoft", "apple"})
        self.assertIsNone(set1.symmetric_difference_update(set2))
        self.assertEqual(set1, {"banana", "cherry", "google", "microsoft"})
        self.assertRaises(TypeError, set1.symmetric_difference_update)
        self.assertRaises(TypeError, set1.symmetric_difference_update, [[]])
        p, q = map(self.thetype, ["abc", "bef"])
        self.thetype.symmetric_difference_update(p, q)
        self.assertEqual(p, {"a", "c", "e", "f"})

    @make_dynamo_test
    def test_pop(self):
        set1 = self.thetype({"apple", "banana", "cherry"})
        e = set1.pop()
        self.assertNotIn(e, set1)
        s = self.thetype()
        self.assertRaises(KeyError, s.pop)
        p = self.thetype("a")
        self.assertEqual(self.thetype.pop(p), "a")

    @make_dynamo_test
    def test_update(self):
        p, q, r = map(self.thetype, ["abc", "bc", "bef"])
        p.update(q, r)
        self.assertEqual(p, {"a", "b", "c", "e", "f"})
        self.assertRaises(TypeError, p.update, [[]])
        self.thetype.update(q, r)
        self.assertEqual(q, {"b", "c", "e", "f"})

    @make_dynamo_test
    def test_discard(self):
        set1 = self.thetype({"apple", "banana", "cherry"})
        set2 = self.thetype({"google", "microsoft", "apple"})
        set1.discard("banana")
        set2.discard("cherry")
        self.assertEqual(set1, {"apple", "cherry"})
        self.assertEqual(set2, {"google", "microsoft", "apple"})
        p = self.thetype("abc")
        self.thetype.discard(p, "a")
        self.assertEqual(p, {"b", "c"})

    @make_dynamo_test
    def test_remove_discard_unhashable(self):
        # remove/discard hash the key before the membership check, so an
        # unhashable element raises TypeError rather than KeyError (remove) or
        # silently succeeding (discard). Mirrors CPython set_discard_key.
        self.assertRaises(TypeError, self.thetype("abc").remove, [])
        self.assertRaises(TypeError, self.thetype("abc").discard, [])


class FrozensetTests(_FrozensetBase, _BaseSetTests):
    thetype = frozenset

    @make_dynamo_test
    def test_copy_preserves_identity(self):
        p = frozenset("abc")
        self.assertTrue(id(p) == id(p.copy()))
        self.assertTrue(id(p) == id(frozenset.copy(p)))


class _SetKeyCoercionMixin:
    # set/frozenset allow an (unhashable) set key for remove/discard by
    # coercing it to a frozenset for the lookup, mirroring the set-key
    # fallback in CPython set_remove_impl / set_discard_impl.
    @make_dynamo_test
    def test_remove_set_key(self):
        s = self.thetype([frozenset("ab")])
        s.remove(set("ab"))
        self.assertEqual(len(s), 0)
        self.assertRaises(KeyError, self.thetype([frozenset("ab")]).remove, set("z"))

    @make_dynamo_test
    def test_discard_set_key(self):
        s = self.thetype([frozenset("ab")])
        s.discard(set("ab"))
        self.assertEqual(len(s), 0)
        # A second discard of a missing key is a no-op, not an error.
        s.discard(set("ab"))
        self.assertEqual(len(s), 0)


class SetTests(_SetBase, _SetKeyCoercionMixin, _BaseSetTests):
    thetype = set

    def test_in_frozenset(self):
        super().test_in_frozenset()


class UserDefinedSetTests(_SetBase, _SetKeyCoercionMixin, _BaseSetTests):
    class CustomSet(set):
        pass

    thetype = CustomSet

    def test_in_frozenset(self):
        super().test_in_frozenset()

    def test_equality(self):
        super().test_equality()


class UserDefinedFrozensetTests(_FrozensetBase, _BaseSetTests):
    class CustomFrozenset(frozenset):
        pass

    thetype = CustomFrozenset

    @make_dynamo_test
    def test_copy_returns_base_frozenset(self):
        p = self.thetype("abc")
        result = p.copy()
        self.assertTrue(type(result) is frozenset)
        self.assertTrue(id(result) != id(p))

        result = frozenset.copy(p)
        self.assertTrue(type(result) is frozenset)
        self.assertTrue(id(result) != id(p))

    def test_in_frozenset(self):
        super().test_in_frozenset()


class OrderedSetTests(_SetBase, _BaseSetTests):
    from torch.utils._ordered_set import OrderedSet

    thetype = OrderedSet

    def test_in_frozenset(self):
        # We aren't equal w/ other sets due to ordering
        pass

    def test_equality(self):
        super().test_equality()

    @make_dynamo_test
    def test_maintains_order(self):
        # Test that OrderedSet maintains insertion order
        s = self.thetype(["c", "b", "a"])
        items = list(s)
        self.assertEqual(items, ["c", "b", "a"])

    @make_dynamo_test
    def test_intersection_maintains_order(self):
        # Test that intersection maintains order from first set
        s1 = self.thetype(["a", "b", "c", "d"])
        s2 = self.thetype(["d", "c", "b"])
        result = s1.intersection(s2)
        self.assertIsInstance(result, self.thetype)
        self.assertEqual(list(result), ["b", "c", "d"])

    @make_dynamo_test
    def test_union_maintains_order(self):
        # Test that union maintains order (first set order, then second set new items)
        s1 = self.thetype(["a", "b", "c"])
        s2 = self.thetype(["c", "d", "e"])
        result = s1.union(s2)
        self.assertIsInstance(result, self.thetype)
        self.assertEqual(list(result), ["a", "b", "c", "d", "e"])

    @make_dynamo_test
    def test_difference_maintains_order(self):
        # Test that difference maintains order from first set
        s1 = self.thetype(["a", "b", "c", "d"])
        s2 = self.thetype(["b", "d"])
        result = s1.difference(s2)
        self.assertIsInstance(result, self.thetype)
        self.assertEqual(list(result), ["a", "c"])

    @make_dynamo_test
    def test_symmetric_difference_maintains_order(self):
        # Test that symmetric_difference maintains order
        s1 = self.thetype(["a", "b", "c"])
        s2 = self.thetype(["c", "d", "e"])
        result = s1.symmetric_difference(s2)
        self.assertIsInstance(result, self.thetype)
        # Should have items from s1 not in s2, then items from s2 not in s1
        self.assertEqual(set(result), {"a", "b", "d", "e"})

    @make_dynamo_test
    def test_copy_preserves_type(self):
        # Test that copy returns an OrderedSet
        s = self.thetype(["a", "b", "c"])
        s_copy = s.copy()
        self.assertIsInstance(s_copy, self.thetype)
        self.assertEqual(list(s_copy), ["a", "b", "c"])

    @make_dynamo_test
    def test_binop_preserves_type(self):
        # Test that binary operations preserve OrderedSet type
        s1 = self.thetype(["a", "b", "c"])
        s2 = self.thetype(["b", "c", "d"])

        # Test |
        result = s1 | s2
        self.assertIsInstance(result, self.thetype)

        # Test &
        result = s1 & s2
        self.assertIsInstance(result, self.thetype)

        # Test -
        result = s1 - s2
        self.assertIsInstance(result, self.thetype)

        # Test ^
        result = s1 ^ s2
        self.assertIsInstance(result, self.thetype)

    @make_dynamo_test
    def test_construct_from_generator(self):
        s = self.thetype(x.upper() for x in ["a", "b", "c"])
        self.assertEqual(list(s), ["A", "B", "C"])

    @make_dynamo_test
    def test_construct_from_map(self):
        s = self.thetype(map(str, [1, 2, 3]))
        self.assertEqual(list(s), ["1", "2", "3"])

    @make_dynamo_test
    def test_construct_from_range(self):
        s = self.thetype(range(4))
        self.assertEqual(list(s), [0, 1, 2, 3])


class FrozensetHierarchyTests(_BaseSetTests):
    """frozenset must not be a subclass of set (CPython parity). Part of #192874."""

    def test_frozenset_not_a_set_variable(self):
        from torch._dynamo.variables.sets import (
            BaseSetVariable,
            FrozensetVariable,
            SetVariable,
        )

        self.assertFalse(issubclass(FrozensetVariable, SetVariable))
        self.assertTrue(issubclass(FrozensetVariable, BaseSetVariable))
        self.assertTrue(issubclass(SetVariable, BaseSetVariable))
        # Matches real CPython.
        self.assertFalse(issubclass(frozenset, set))

    def test_frozenset_has_no_mutating_methods(self):
        # Before the VT split, FrozensetVariable inherited SetVariable's
        # named methods via the tp_methods MRO-merge, so eight of the nine
        # below were reachable on a traced frozenset even though real
        # frozenset doesn't have them. `update` is the exception: it already
        # returned early on `not self.is_mutable()`, so it degraded correctly.
        for name, args in [
            ("add", (1,)),
            ("pop", ()),
            ("remove", (1,)),
            ("discard", (1,)),
            ("clear", ()),
            ("update", ({1},)),
            ("intersection_update", ({1},)),
            ("difference_update", ({1},)),
            ("symmetric_difference_update", ({1},)),
        ]:
            with self.subTest(name=name):
                self.assertFalse(hasattr(frozenset(), name))

                @torch.compile(backend="eager", fullgraph=True)
                def fn(fs, _name=name, _args=args):
                    return getattr(fs, _name)(*_args)

                with self.assertRaises(Unsupported):
                    fn(frozenset({1, 2, 3}))

    def test_frozenset_mutating_method_graph_breaks(self):
        # With fullgraph=False a frozenset mutation must graph break and let
        # eager raise the real AttributeError. Before the split it surfaced an
        # internal "mutation_type is None for FrozensetVariable() in
        # check_allowed_side_effect" AssertionError instead.
        @torch.compile(backend="eager")
        def fn(fs):
            fs.add(1)
            return fs

        with self.assertRaises(AttributeError):
            fn(frozenset({1, 2, 3}))

    @make_dynamo_test
    def test_frozenset_inplace_operators_rebind_not_mutate(self):
        """Not a regression test: this also passes before the split.

        Real frozenset defines no __ior__/__iand__/__ixor__/__isub__, so
        `fs |= other` rebinds the name to a new frozenset built by __or__.
        FrozensetVariable used to inherit SetVariable's nb_inplace_* handlers,
        but binary_iop1 gates on the real CPython type's nb slot bits (see
        object_protocol.binary_iop1) and frozenset sets none of them, so the
        inherited handlers were never reachable. Kept as a guard that the
        split does not change this.
        """
        fs = frozenset({1, 2, 3})
        other = frozenset({3, 4, 5})

        fs_or = fs
        fs_or |= other
        self.assertEqual(fs_or, frozenset({1, 2, 3, 4, 5}))

        fs_and = fs
        fs_and &= other
        self.assertEqual(fs_and, frozenset({3}))

        fs_xor = fs
        fs_xor ^= other
        self.assertEqual(fs_xor, frozenset({1, 2, 4, 5}))

    @make_dynamo_test
    def test_frozenset_readonly_ops_still_work(self):
        fs = frozenset({1, 2, 3})
        other = frozenset({3, 4, 5})
        self.assertEqual(fs | other, frozenset({1, 2, 3, 4, 5}))
        self.assertEqual(fs & other, frozenset({3}))
        self.assertEqual(fs - other, frozenset({1, 2}))
        self.assertEqual(fs ^ other, frozenset({1, 2, 4, 5}))
        self.assertEqual(fs.union(other), frozenset({1, 2, 3, 4, 5}))
        self.assertEqual(fs.intersection(other), frozenset({3}))
        # Equal keys can be distinct objects. On a tie, CPython keeps the right key.
        left = frozenset({1.0})
        self.assertIs(type(next(iter(left.intersection({1})))), int)
        self.assertIs(type(next(iter(left & {1, 2}))), float)
        self.assertEqual(fs.difference(other), frozenset({1, 2}))
        self.assertEqual(fs.symmetric_difference(other), frozenset({1, 2, 4, 5}))
        self.assertTrue(fs.isdisjoint(frozenset({7, 8})))
        self.assertTrue(frozenset({1, 2}).issubset(fs))
        self.assertTrue(fs.issuperset(frozenset({1, 2})))
        self.assertEqual(fs.copy(), fs)
        self.assertEqual(len(fs), 3)
        self.assertTrue(3 in fs)

    @make_dynamo_test
    def test_regular_set_mutations_unaffected(self):
        # The mutable-set path must be completely unaffected by the split.
        s = {1, 2, 3}
        s.add(4)
        s.discard(1)
        s |= {10}
        self.assertEqual(s, {2, 3, 4, 10})


class OrderedSetHierarchyTests(torch._dynamo.test_case.TestCase):
    """``OrderedSet`` is a ``MutableSet``, not a ``set``. Part of #192874.

    ``torch.utils._ordered_set.OrderedSet`` has ``set``'s whole named-method
    surface, so unlike the frozenset and dict_keys rows nothing is removed
    here. What differs is that insertion order is observable and that the
    in-place operators are ``collections.abc.MutableSet``'s.
    """

    # Deliberately not in hash order. A result that comes back as [1, 2, 3]
    # was rebuilt from a set, not from the OrderedSet's own order.
    BASE = [3, 1, 2]
    OTHER = [5, 4, 9]

    @staticmethod
    def _snapshot(value):
        # OrderedSet.__eq__ ignores order (it compares the backing dicts), so
        # order has to be checked through list().
        from torch.utils._ordered_set import OrderedSet

        if isinstance(value, OrderedSet):
            return ("OrderedSet", list(value))
        if isinstance(value, tuple):
            return tuple(OrderedSetHierarchyTests._snapshot(v) for v in value)
        return value

    def _assert_matches_eager(self, fn, *args, fullgraph=True):
        expected = self._snapshot(fn(*args))
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="eager", fullgraph=fullgraph)
        self.assertEqual(self._snapshot(compiled(*args)), expected)

    def test_ordered_set_is_not_a_set_variable(self):
        """Structural guard against the classes being merged again."""
        from collections.abc import MutableSet

        from torch._dynamo.variables.sets import (
            BaseSetVariable,
            OrderedSetVariable,
            SetVariable,
        )
        from torch.utils._ordered_set import OrderedSet

        self.assertFalse(issubclass(OrderedSetVariable, SetVariable))
        self.assertTrue(issubclass(OrderedSetVariable, BaseSetVariable))
        # Matches real CPython.
        self.assertFalse(issubclass(OrderedSet, set))
        self.assertTrue(issubclass(OrderedSet, MutableSet))

    def test_named_methods_match_eager(self):
        """All 17 named set methods trace and agree with eager, order included."""
        from torch.utils._ordered_set import OrderedSet

        base, other = list(self.BASE), list(self.OTHER)
        calls = {
            "isdisjoint": (other,),
            "intersection": ([2, 1, 9],),
            "union": (other,),
            "difference": ([1],),
            "symmetric_difference": (other,),
            "issubset": ([3, 1, 2, 9],),
            "issuperset": ([1],),
            "copy": (),
            "add": (9,),
            "pop": (),
            "remove": (1,),
            "discard": (1,),
            "clear": (),
            "update": (other,),
            "intersection_update": ([2, 1, 9],),
            "difference_update": ([1],),
            "symmetric_difference_update": (other,),
        }
        self.assertEqual(
            sorted(calls), sorted(n for n in dir(set) if not n.startswith("_"))
        )
        for name, args in calls.items():
            with self.subTest(method=name):

                def fn(_name=name, _args=args):
                    s = OrderedSet(base)
                    r = getattr(s, _name)(*_args)
                    return r, s

                self._assert_matches_eager(fn)

    def test_pop_is_lifo(self):
        """OrderedSet.pop is dict.popitem: the most recently inserted element."""
        from torch.utils._ordered_set import OrderedSet

        def fn():
            s = OrderedSet([3, 1, 2])
            a = s.pop()
            b = s.pop()
            return a, b, list(s)

        self.assertEqual(fn(), (2, 1, [3]))
        self._assert_matches_eager(fn)

    def test_reconstruction_preserves_insertion_order(self):
        """An OrderedSet leaving the compiled region keeps its order."""
        from torch.utils._ordered_set import OrderedSet

        def fn():
            s = OrderedSet([3, 1, 2])
            return (
                s,
                repr(s),
                s.copy(),
                OrderedSet(s),
                s | [9, 0],
                OrderedSet([7, 0, 3]),
            )

        self.assertEqual(
            self._snapshot(fn())[0:2],
            (("OrderedSet", [3, 1, 2]), "OrderedSet([3, 1, 2])"),
        )
        self._assert_matches_eager(fn)

    def test_inplace_operators_mutate_in_place(self):
        """MutableSet's in-place operators take any iterable and keep identity.

        set's slots return NotImplemented for a non-set operand, which falls
        back to the binary operator and rebinds the name to a new object.
        """
        from torch.utils._ordered_set import OrderedSet

        base, other = list(self.BASE), list(self.OTHER)

        def ior(ctor):
            s = OrderedSet(base)
            alias = s
            s |= ctor(other)
            return s is alias, s

        def iand(ctor):
            s = OrderedSet(base)
            alias = s
            s &= ctor([2, 1, 9])
            return s is alias, s

        def isub(ctor):
            s = OrderedSet(base)
            alias = s
            s -= ctor([1])
            return s is alias, s

        def ixor(ctor):
            s = OrderedSet(base)
            alias = s
            s ^= ctor(other)
            return s is alias, s

        for fn in (ior, iand, isub, ixor):
            for ctor in (OrderedSet, list, tuple):
                with self.subTest(op=fn.__name__, operand=ctor.__name__):
                    self.assertTrue(fn(ctor)[0])
                    self._assert_matches_eager(fn, ctor)

        # set operands as literals: CPython folds a literal of constants into
        # one frozenset constant, so eager and Dynamo iterate it in the same
        # order. set([5, 4, 9]) would not: Dynamo keeps the list's order.
        def with_set_operands():
            s = OrderedSet(base)
            alias = s
            s |= {4, 5, 9}
            a = s is alias
            s &= {1, 2, 4}
            b = s is alias
            s -= {1}
            c = s is alias
            s ^= {2, 7}
            d = s is alias
            return (a, b, c, d), s

        self.assertEqual(
            self._snapshot(with_set_operands()),
            ((True, True, True, True), ("OrderedSet", [4, 7])),
        )
        self._assert_matches_eager(with_set_operands)

    def test_binary_operators_match_eager(self):
        """Set's operators accept any iterable, on either side, and build an
        OrderedSet (Set._from_iterable) even when the OrderedSet is the right
        operand."""
        from torch.utils._ordered_set import OrderedSet

        base, other = list(self.BASE), list(self.OTHER)

        def forward(ctor):
            s = OrderedSet(base)
            o = ctor(other)
            return s | o, s & o, s - o, s ^ o

        def reflected(ctor):
            s = OrderedSet(base)
            o = ctor(other)
            return o | s, o & s, o - s, o ^ s

        for fn in (forward, reflected):
            for ctor in (OrderedSet, list, tuple):
                with self.subTest(op=fn.__name__, operand=ctor.__name__):
                    for r in fn(ctor):
                        self.assertIs(type(r), OrderedSet)
                    self._assert_matches_eager(fn, ctor)

        def reflected_from_set():
            s = OrderedSet(base)
            r = {5, 4, 9} - s
            return type(r), r

        self._assert_matches_eager(reflected_from_set)

    def test_unbound_class_method_calls(self):
        """OrderedSet.method(obj, ...) is dispatched only for an OrderedSet obj."""
        from torch.utils._ordered_set import OrderedSet

        base = list(self.BASE)

        def on_ordered_set():
            s = OrderedSet(base)
            OrderedSet.add(s, 9)
            popped = OrderedSet.pop(s)
            return OrderedSet.union(s, [4]), popped, s

        self._assert_matches_eager(on_ordered_set)

        # With a plain set as the receiver the pure-Python method bodies run
        # against a set and raise in eager. Before the split Dynamo routed
        # these to SetVariable and returned a value instead.
        def add_on_set():
            s = {3, 1, 2}
            OrderedSet.add(s, 9)
            return s

        def union_on_set():
            return OrderedSet.union({3, 1, 2}, [4])

        for fn, exc in ((add_on_set, AttributeError), (union_on_set, TypeError)):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(exc):
                    fn()
                torch._dynamo.reset()
                with self.assertRaises(exc):
                    torch.compile(fn, backend="eager", fullgraph=False)()
                torch._dynamo.reset()
                with self.assertRaises(Unsupported):
                    torch.compile(fn, backend="eager", fullgraph=True)()

    def test_unbound_calls_with_unknown_name_or_no_receiver(self):
        """Names set lacks, or a missing receiver, fall through instead of
        escaping as IndexError / InternalTorchDynamoError."""
        from torch.utils._ordered_set import OrderedSet

        def no_receiver():
            return OrderedSet.union()

        def private_name():
            return OrderedSet._wrap_iter_in_set(OrderedSet([3, 1, 2]), [1])

        for fn in (no_receiver, private_name):
            with self.subTest(fn=fn.__name__):
                # fullgraph=False: graph break, eager semantics (TypeError for
                # the first two, [2, 1, 3] for the third).
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="eager", fullgraph=False)
                try:
                    expected = fn()
                except TypeError as e:
                    with self.assertRaises(TypeError) as cm:
                        compiled()
                    self.assertEqual(str(cm.exception), str(e))
                else:
                    self.assertEqual(compiled(), expected)
                torch._dynamo.reset()
                with self.assertRaises(Unsupported):
                    torch.compile(fn, backend="eager", fullgraph=True)()

    def test_passed_in_ordered_set_reads(self):
        """Membership and iteration on an OrderedSet argument, and the guards
        that go with them.

        VariableBuilder guards the argument through ``_dict`` (DICT_KEYS_MATCH
        with key order). The per-key SET_CONTAINS guard evaluated
        ``set.__contains__`` on the OrderedSet and failed on the frame that
        created it, and registering the object's own source for key-order
        guarding hit ``Expected dict`` in the guard manager.
        """
        from torch._dynamo.testing import CompileCounter
        from torch.utils._ordered_set import OrderedSet

        def fn(x, s):
            out = []
            for v in s:  # the iteration protocol itself is under test
                out.append(v)  # noqa: PERF402
            return 2 in s, 9 in s, out, list(s), s.union([9]), x + 1

        cnt = CompileCounter()
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.ones(1)
        # Same content twice, then a different order, different contents and
        # an empty one: every distinct input must recompile and agree with
        # eager, including iteration order.
        inputs = [[3, 1, 2], [3, 1, 2], [2, 1, 3], [3, 1], [3, 1, 2, 9], []]
        for items in inputs:
            self.assertEqual(
                self._snapshot(compiled(x, OrderedSet(items))),
                self._snapshot(fn(x, OrderedSet(items))),
            )
        self.assertEqual(cnt.frame_count, 5)

    def test_passed_in_ordered_set_mutations_reach_caller(self):
        """Mutating an OrderedSet argument must mutate the caller's object.

        The builder registered a passed-in OrderedSet with
        ``track_object_existing`` (AttributeMutationExisting), which
        ``SideEffects.mutation`` never flags, so every mutation was traced
        and then dropped. A literal ``set`` argument goes through
        ``wrap_literal`` and ``track_mutable`` instead, which is why sets
        appeared to work.
        """
        from torch.utils._ordered_set import OrderedSet

        base = list(self.BASE)

        def add(s):
            s.add(9)

        def discard(s):
            s.discard(1)

        def remove(s):
            s.remove(1)

        def pop(s):
            return s.pop()

        def clear(s):
            s.clear()

        def update(s):
            s.update([9, 8])

        def intersection_update(s):
            s.intersection_update([2, 1, 9])

        def difference_update(s):
            s.difference_update([1])

        def symmetric_difference_update(s):
            s.symmetric_difference_update([1, 9])

        def ior(s):
            s |= [9, 8]

        def iand(s):
            s &= [2, 1, 9]

        def isub(s):
            s -= [1]

        def ixor(s):
            s ^= [1, 9]

        def unbound_add(s):
            OrderedSet.add(s, 9)

        def chain(s):
            s.add(9)
            s.discard(3)
            s |= [7]
            return s.pop()

        for mutate in (
            add,
            discard,
            remove,
            pop,
            clear,
            update,
            intersection_update,
            difference_update,
            symmetric_difference_update,
            ior,
            iand,
            isub,
            ixor,
            unbound_add,
            chain,
        ):
            for fullgraph in (True, False):
                with self.subTest(op=mutate.__name__, fullgraph=fullgraph):

                    def fn(x, s):
                        r = mutate(s)
                        return r, x + 1

                    eager_s = OrderedSet(base)
                    expected = fn(torch.ones(1), eager_s)
                    torch._dynamo.reset()
                    compiled_s = OrderedSet(base)
                    got = torch.compile(fn, backend="eager", fullgraph=fullgraph)(
                        torch.ones(1), compiled_s
                    )
                    self.assertEqual(self._snapshot(got), self._snapshot(expected))
                    self.assertEqual(list(compiled_s), list(eager_s))

    def test_passed_in_non_literal_set_mutation_reaches_caller(self):
        """Same builder branch as OrderedSet: a set whose elements are not all
        literals was also registered for attribute mutation and lost its
        mutations. A literal set never hit it."""

        class Key:
            # Hashable on every supported Python (a slice is not, below 3.12)
            # and not a dynamo literal, so the set takes the non-literal
            # builder branch. One shared instance: the eager and compiled
            # sets below must compare equal.
            pass

        key = Key()

        def add_discard(s):
            s.add(9)
            s.discard(key)

        def isub(s):
            # Removal-only: nothing new is added, so this is the case the
            # mutation replay used to skip entirely.
            s -= {3}

        def ior(s):
            s |= {9, 8}

        def iand(s):
            s &= {key, 9}

        def ixor(s):
            s ^= {key, 9}

        for mutate in (add_discard, isub, ior, iand, ixor):
            for make in (lambda: {key, 3}, lambda: {3, 1, 2}):
                for fullgraph in (True, False):
                    with self.subTest(
                        op=mutate.__name__,
                        literal=all(isinstance(v, int) for v in make()),
                        fullgraph=fullgraph,
                    ):

                        def fn(x, s):
                            mutate(s)
                            return x + 1

                        eager_s = make()
                        fn(torch.ones(1), eager_s)
                        torch._dynamo.reset()
                        compiled_s = make()
                        torch.compile(fn, backend="eager", fullgraph=fullgraph)(
                            torch.ones(1), compiled_s
                        )
                        self.assertEqual(compiled_s, eager_s)

    def test_explicit_dunder_init_matches_eager(self):
        """OrderedSet.__init__(s, ...) re-initializes in place, like set's.

        Only the unbound form is covered: the bound form (``s.__init__(...)``)
        inlines OrderedSet's Python body and graph-breaks on the ``_dict``
        store, the same way ``set``'s bound ``__init__`` is not modelled.
        """
        from torch.utils._ordered_set import OrderedSet

        def unbound():
            s = OrderedSet([3, 1, 2])
            alias = s
            OrderedSet.__init__(s, [9, 4])
            return s is alias, s

        def kwarg():
            s = OrderedSet([3, 1, 2])
            alias = s
            OrderedSet.__init__(s, iterable=[9, 4])
            return s is alias, s

        def none():
            s = OrderedSet([3, 1, 2])
            alias = s
            OrderedSet.__init__(s, None)
            return s is alias, s

        def no_arg():
            s = OrderedSet([3, 1, 2])
            alias = s
            OrderedSet.__init__(s)
            return s is alias, s

        for fn in (unbound, kwarg, none, no_arg):
            with self.subTest(fn=fn.__name__):
                self._assert_matches_eager(fn)

        # Argument errors match eager, and a failing __init__ leaves the set
        # unchanged (eager hashes every element before touching _dict).
        def two_args():
            return OrderedSet([1], [2])

        def bad_kwarg():
            return OrderedSet(items=[1])

        def unhashable_reinit():
            s = OrderedSet([3, 1, 2])
            try:
                OrderedSet.__init__(s, [[1], 2])
            except TypeError:
                pass
            return s

        for fn, exc in ((two_args, TypeError), (bad_kwarg, TypeError)):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(exc):
                    fn()
                torch._dynamo.reset()
                with self.assertRaises(exc):
                    torch.compile(fn, backend="eager", fullgraph=False)()
        self._assert_matches_eager(unhashable_reinit)

    def test_constructor_none_and_iterables(self):
        """OrderedSet(None) is the documented empty constructor."""
        from torch.utils._ordered_set import OrderedSet

        def fn():
            return (
                OrderedSet(None),
                OrderedSet(),
                OrderedSet(iterable=[3, 1]),
                OrderedSet("cab"),
                OrderedSet(range(3, 0, -1)),
                OrderedSet(v * 2 for v in [3, 1, 2]),
            )

        self._assert_matches_eager(fn)

    def test_dict_attribute_reads(self):
        """``s._dict`` exposes the backing dict so inlined OrderedSet methods
        that read it (e.g. ``elem in self._dict``) trace instead of graph
        breaking on an unmodeled attribute."""
        from torch.utils._ordered_set import OrderedSet

        def reads(x, s):
            return 3 in s._dict, 9 in s._dict, list(s._dict), len(s._dict), x + 1

        self._assert_matches_eager(reads, torch.ones(1), OrderedSet([3, 1, 2]))

    def test_reversed_matches_eager(self):
        """OrderedSet.__reversed__ gives reverse insertion order; set has none."""
        from torch.utils._ordered_set import OrderedSet

        def in_region():
            return list(reversed(OrderedSet([3, 1, 2])))

        def unbound():
            return list(OrderedSet.__reversed__(OrderedSet([3, 1, 2])))

        self.assertEqual(in_region(), [2, 1, 3])
        self._assert_matches_eager(in_region)
        self._assert_matches_eager(unbound)

        def passed_in(x, s):
            return list(reversed(s)), x + 1

        x = torch.ones(1)
        self.assertEqual(
            self._snapshot(passed_in(x, OrderedSet([3, 1, 2]))),
            self._snapshot(
                torch.compile(passed_in, backend="eager", fullgraph=True)(
                    x, OrderedSet([3, 1, 2])
                )
            ),
        )

    def test_is_unhashable(self):
        from torch.utils._ordered_set import OrderedSet

        def fn():
            return hash(OrderedSet([1]))

        with self.assertRaises(TypeError):
            fn()
        torch._dynamo.reset()
        with self.assertRaises(TypeError):
            torch.compile(fn, backend="eager", fullgraph=False)()

    def test_regular_set_behaviour_unaffected(self):
        def fn(s):
            s.add(4)
            s |= {10}
            return (
                s.union({3}),
                s.pop() in {1, 2, 4, 10},
                s == {1, 2},
                s.isdisjoint({9}),
            )

        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled({1, 2}), fn({1, 2}))


class DictKeySetHierarchyTests(torch._dynamo.test_case.TestCase):
    """`dict_keys` is not a `set`.

    A `dict_keys` passed into the compiled region is traced as a
    `DictKeysVariable` over its owning dict. Its CPython surface is the
    `collections.abc.Set` one, `isdisjoint` plus the operator slots, not
    `set`'s named methods.
    """

    # dir(set) - dir(dict.keys()), i.e. everything a dict_keys must not have.
    SET_ONLY_METHODS = (
        "union",
        "intersection",
        "difference",
        "symmetric_difference",
        "issubset",
        "issuperset",
        "copy",
        "add",
        "pop",
        "remove",
        "discard",
        "clear",
        "update",
        "intersection_update",
        "difference_update",
        "symmetric_difference_update",
    )

    @staticmethod
    def keys():
        return {1: 0, 2: 0}.keys()

    @staticmethod
    def caller(name):
        if name in ("copy", "clear", "pop"):
            return lambda k: getattr(k, name)()
        return lambda k: getattr(k, name)({1})

    def test_set_only_methods_raise_attribute_error(self):
        """Compiled behaviour matches eager: AttributeError, not a value."""
        for name in self.SET_ONLY_METHODS:
            with self.subTest(method=name):
                fn = self.caller(name)
                with self.assertRaises(AttributeError):
                    fn(self.keys())
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="eager", fullgraph=False)
                with self.assertRaises(AttributeError):
                    compiled(self.keys())

    def test_set_only_methods_are_untraceable(self):
        """Under fullgraph there is no graph break, so it must be Unsupported."""
        for name in self.SET_ONLY_METHODS:
            with self.subTest(method=name):
                torch._dynamo.reset()
                compiled = torch.compile(
                    self.caller(name), backend="eager", fullgraph=True
                )
                with self.assertRaises(Unsupported):
                    compiled(self.keys())

    def test_binary_ops_match_eager(self):
        """dictview_or and friends accept any iterable, unlike set's slots."""
        ops = {
            "or_set": lambda k: k | {3},
            "and_set": lambda k: k & {1},
            "sub_set": lambda k: k - {1},
            "xor_set": lambda k: k ^ {1},
            "or_list": lambda k: k | [3],
            "and_list": lambda k: k & [1],
            "sub_list": lambda k: k - [1],
            "xor_list": lambda k: k ^ [1],
            "reflected_or": lambda k: {3} | k,
        }
        for name, fn in ops.items():
            with self.subTest(op=name):
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(compiled(self.keys()), fn(self.keys()))

    def test_binary_op_with_non_iterable_raises(self):
        fn = lambda k: k | 5  # noqa: E731
        with self.assertRaises(TypeError):
            fn(self.keys())
        torch._dynamo.reset()
        with self.assertRaises((TypeError, Unsupported)):
            torch.compile(fn, backend="eager", fullgraph=True)(self.keys())

    def test_comparisons_match_eager(self):
        cmps = {
            "eq_set": lambda k: k == {1, 2},
            "eq_frozenset": lambda k: k == frozenset({1, 2}),
            "eq_list": lambda k: k == [1, 2],
            "ne_set": lambda k: k != {1, 2},
            "le_set": lambda k: k <= {1, 2, 3},
            "lt_set": lambda k: k < {1, 2, 3},
            "ge_set": lambda k: k >= {1},
            "gt_set": lambda k: k > {1},
        }
        for name, fn in cmps.items():
            with self.subTest(cmp=name):
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(compiled(self.keys()), fn(self.keys()))

    def test_ordering_against_non_set_raises(self):
        fn = lambda k: k <= [1, 2, 3]  # noqa: E731
        with self.assertRaises(TypeError):
            fn(self.keys())
        torch._dynamo.reset()
        with self.assertRaises((TypeError, Unsupported)):
            torch.compile(fn, backend="eager", fullgraph=True)(self.keys())

    def test_set_abc_surface_still_works(self):
        """isdisjoint, len, containment and iteration are unaffected."""
        ops = {
            "isdisjoint_set": lambda k: k.isdisjoint({9}),
            "isdisjoint_list": lambda k: k.isdisjoint([9]),
            "isdisjoint_false": lambda k: k.isdisjoint({1}),
            "len": lambda k: len(k),
            "contains": lambda k: 1 in k,
            "iter": lambda k: set(k),
            "mapping": lambda k: dict(k.mapping),
        }
        for name, fn in ops.items():
            with self.subTest(op=name):
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(compiled(self.keys()), fn(self.keys()))

    def test_dict_view_operands_match_eager(self):
        """Operands that are dict views built inside the region."""
        ops = {
            "eq_keys": lambda k: k == {1: 9, 2: 9}.keys(),
            "le_keys": lambda k: k <= {1: 9, 2: 9, 3: 0}.keys(),
            "or_keys": lambda k: k | {3: 0}.keys(),
            "and_keys": lambda k: k & {1: 0}.keys(),
            "eq_items": lambda k: k == {1: 9}.items(),
            "eq_dict": lambda k: k == {1: 0, 2: 0},
            "isdisjoint_keys": lambda k: k.isdisjoint({9: 0}.keys()),
        }
        for name, fn in ops.items():
            with self.subTest(op=name):
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(compiled(self.keys()), fn(self.keys()))

    def test_owning_dict_mutation_is_visible(self):
        d = {1: 0}
        k = d.keys()

        def fn(x):
            d[2] = 0
            return x + 1, list(k)

        x = torch.ones(1)
        got = torch.compile(fn, backend="eager", fullgraph=True)(x)
        del d[2]
        self.assertEqual(got, fn(x))

    def test_identity_of_distinct_dict_keys(self):
        ops = {
            "is": lambda x, a, b: (x + 1, a is b),
            "is_not": lambda x, a, b: (x + 1, a is not b),
        }
        d = {1: 0}
        a, b = d.keys(), d.keys()
        x = torch.ones(1)
        for name, fn in ops.items():
            with self.subTest(op=name):
                compiled = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(compiled(x, a, b), fn(x, a, b))

    def test_dict_keys_is_not_a_set_variable(self):
        """Structural guard against the classes being merged again."""
        from torch._dynamo.variables.sets import (
            BaseSetVariable,
            DictKeySetVariable,
            SetVariable,
        )

        self.assertFalse(issubclass(DictKeySetVariable, SetVariable))
        self.assertTrue(issubclass(DictKeySetVariable, BaseSetVariable))

    def test_regular_set_behaviour_unaffected(self):
        def fn(s):
            return s.union({3}), s | {4}, s == {1, 2}, s.isdisjoint({9})

        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled({1, 2}), fn({1, 2}))


class SetSubclassSideEffectTests(torch._dynamo.test_case.TestCase):
    def test_set_subclass_input_mutation(self):
        def fn(s, x):
            s.add(9)
            s.discard(1)
            s.attr = len(s)
            return x * len(s)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        ref, res = SetSubclass([1, 2]), SetSubclass([1, 2])
        self.assertEqual(fn(ref, x), opt_fn(res, x))
        self.assertEqual(ref, res)
        self.assertEqual(sorted(res), [2, 9])
        self.assertEqual(res.attr, ref.attr)

    def test_set_subclass_replay_skips_overridden_methods(self):
        # The replay must reach the builtin set slots, not whatever the subclass
        # put in front of them.
        calls = []

        class LoudSet(set):
            def update(self, *args):
                calls.append("update")
                return super().update(*args)

            def clear(self):
                calls.append("clear")
                return super().clear()

        def fn(s, x):
            s.add(9)
            return x * len(s)

        x = torch.randn(4)
        res = LoudSet([1, 2])
        torch.compile(fn, backend="eager", fullgraph=True)(res, x)
        self.assertEqual(sorted(res), [1, 2, 9])
        self.assertEqual(calls, [])


_REMOVAL_ONLY_MUTATIONS = {
    "discard": lambda s: s.discard(2),
    "remove": lambda s: s.remove(2),
    "pop": lambda s: s.pop(),
    "clear": lambda s: s.clear(),
    "difference_update": lambda s: s.difference_update([2]),
    "intersection_update": lambda s: s.intersection_update([1]),
    "isub": lambda s: s.__isub__({2}),
}


@instantiate_parametrized_tests
class SetInputMutationReplayTests(torch._dynamo.test_case.TestCase):
    def _check(self, make, mutate):
        def fn(s, x):
            mutate(s)
            return x + 1

        ref, res = make(), make()
        fn(ref, torch.ones(1))
        torch.compile(fn, backend="eager", fullgraph=True)(res, torch.ones(1))
        self.assertEqual(list(ref), list(res))

    def test_explicit_init_removes_elements(self):
        self._check(lambda: {1, 2, 3}, lambda s: s.__init__([1]))

    def test_pop_does_not_rehash_or_compare_input_keys(self):
        def fn(x, members):
            return x + 1, members.pop()

        keys = [_CountingKey() for _ in range(6)]
        x = torch.ones(1)
        reference = set(keys)
        expected = reference.pop()
        for run in (fn, torch.compile(fn, backend="eager", fullgraph=True)):
            members = set(keys)
            for key in keys:
                key.hashes = key.comparisons = 0
            result, popped = run(x, members)
            self.assertEqual(result, x + 1)
            self.assertEqual(len(members), 5)
            self.assertIs(popped, expected)
            self.assertEqual(list(map(id, members)), list(map(id, reference)))
            self.assertEqual(sum(key.hashes for key in keys), 0)
            self.assertEqual(sum(key.comparisons for key in keys), 0)

    def test_pop_after_caller_reinserts_member(self):
        def fn(x, members):
            return x + 1, members.pop(), tuple(members)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for reinsert in (False, True):
            members, reference = {0, 1, 2}, {0, 1, 2}
            if reinsert:
                # A copy would reset the cursor. Replay the same history instead.
                members.add(members.pop())
                reference.add(reference.pop())
            result, popped, remaining = compiled(torch.ones(1), members)
            self.assertEqual(result, torch.tensor([2.0]))
            self.assertEqual(popped, reference.pop())
            self.assertEqual(remaining, tuple(reference))
            self.assertEqual(members, reference)

    def test_unused_pop_result_reuses_graph(self):
        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(x, members):
            members.pop()
            return x + len(members)

        members = {0, 1, 2}
        for _ in range(3):
            self.assertEqual(fn(torch.tensor(1), members), torch.tensor(3))
            self.assertEqual(len(members), 2)
            members.update({0, 1, 2} - members)
        self.assertEqual(counter.frame_count, 1)

    def test_changing_popped_integer_is_a_graph_input(self):
        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(x, members, restore=False):
            member = members.pop()
            if restore:
                members.add(member)
            return x + member, members

        x = torch.tensor(1)
        members, reference = set(range(12)), set(range(12))
        for _ in range(12):
            expected = reference.pop()
            result, alias = fn(x, members)
            self.assertEqual(result, x + expected)
            self.assertIs(alias, members)
            self.assertEqual(members, reference)
            members.add(expected)
            reference.add(expected)
        self.assertLessEqual(counter.frame_count, 2)

        # Restoring inside the graph must advance the caller's next pop as well.
        for _ in range(3):
            expected = reference.pop()
            reference.add(expected)
            result, alias = fn(x, members, restore=True)
            self.assertEqual(result, x + expected)
            self.assertIs(alias, members)
            self.assertEqual(members, reference)

    @parametrize("larger", [False, True])
    def test_intersection_update_replaces_equal_member(self, larger):
        def fn(x, members, other):
            members.intersection_update(other if larger else {True})
            return x + len(members), next(iter(members)) is True

        x = torch.ones(1)
        other = frozenset((True, 2))
        reference, actual = {1}, {1}
        expected = fn(x, reference, other)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, actual, other), expected)
        # Set equality alone cannot distinguish {1} from {True}.
        self.assertEqual(actual, reference)
        self.assertIs(next(iter(actual)), next(iter(reference)))

    def test_order_of_input_and_copy_after_mutations(self):
        def fn(x, members, other):
            members.symmetric_difference_update(other)
            copy = members.copy()
            members.discard(50)
            return x + 1, list(copy), copy, list(members)

        def run(f):
            members = {2, 10, 18, 26, 34, 42}
            members.add(members.pop())
            result, before, copy, after = f(x, members, {2, 10, 42, 50})
            self.assertEqual(result, x + 1)
            self.assertEqual(before, list(copy))
            self.assertEqual(after, list(members))
            self.assertEqual(copy, {18, 26, 34, 50})
            self.assertEqual(members, {18, 26, 34})
            return before, after

        x = torch.ones(1)
        expected = run(fn)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for _ in range(2):
            self.assertEqual(run(compiled), expected)

    def test_sparse_set_order_in_frozenset_and_xor(self):
        def fn(x, members, other):
            frozen = frozenset(members)
            return (
                x + len(frozen),
                tuple(frozen),
                tuple(members ^ other),
                tuple(frozen ^ other),
            )

        members = set(range(1, 82, 8))
        for key in (17, 25, 33, 41, 49, 57, 73):
            members.remove(key)
        args = (torch.ones(1), members, {81, 1, 89, 97})
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(*args), fn(*args))

    def test_caught_update_keeps_successful_insertions(self):
        def fn(x, members):
            try:
                members.update([2, 3, []])
            except TypeError:
                return x + len(members)
            return x

        members = {1, 8, 17}
        reference = {1, 8, 17}
        expected = fn(torch.ones(1), reference)
        result = torch.compile(fn, backend="eager", fullgraph=True)(
            torch.ones(1), members
        )
        self.assertEqual(members, {1, 2, 3, 8, 17})
        self.assertEqual(list(members), list(reference))
        self.assertEqual(result, expected)
        self.assertEqual(result, torch.ones(1) + 5)

    def test_intersection_update_self_does_not_compare_keys(self):
        def fn(s, other, x):
            s.intersection_update(other)
            return x + len(s)

        first, second = _CollidingKey(), _CollidingKey()
        s = {first, second}
        first.armed = second.armed = True
        x = torch.ones(1)
        result = torch.compile(fn, backend="eager", fullgraph=True)(s, s, x)
        self.assertEqual(result, x + 2)
        self.assertEqual({id(key) for key in s}, {id(first), id(second)})

    @parametrize("op", sorted(_REMOVAL_ONLY_MUTATIONS))
    def test_removal_only_mutations(self, op):
        self._check(lambda: {1, 2, 3}, _REMOVAL_ONLY_MUTATIONS[op])

    def test_ordered_set_reinsert_moves_to_end(self):
        def mutate(s):
            s.discard(1)
            s.add(1)

        from torch.utils._ordered_set import OrderedSet

        self._check(lambda: OrderedSet([1, 2, 3]), mutate)

    def test_unchanged_contents_skip_replay(self):
        def fn(s, x):
            s.add(1)
            return x + 1

        s = {1, 2}
        torch.compile(fn, backend="eager", fullgraph=True)(s, torch.ones(1))
        self.assertEqual(s, {1, 2})
        (entry,) = _debug_get_cache_entry_list(fn.__code__)
        self.assertNotIn("update", entry.code.co_names)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
