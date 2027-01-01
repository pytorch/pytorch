# Owner(s): ["module: dynamo"]

from collections import defaultdict, OrderedDict

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.exc import Unsupported
from torch._dynamo.variables.lazy import LazyVariableTracker
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class OrderedDictDefaultDictTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_ordered_dict_input_move_preserves_writeback_order(self):
        def fn(x, mapping):
            mapping["c"], mapping["d"] = 1, 2
            mapping.move_to_end("c")
            return x + 1

        actual, expected, x = OrderedDict(a=0), OrderedDict(a=0), torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x, actual), fn(x, expected))
        self.assertEqual(tuple(actual), tuple(expected))
        self.assertEqual(tuple(dict.items(actual)), tuple(dict.items(expected)))

    def test_move_to_end_last_flag_with_non_constant_key(self):
        # move_to_end(key, last) must honor the flag even when the key is not
        # a python constant; the guard used to check args[0] (the key) while
        # reading args[1] (the flag)
        def fn(key):
            od = OrderedDict([("a", 1), (key, 2), ("z", 3)])
            od.move_to_end(key, False)
            return list(od.keys())

        key = torch.tensor(1.0)
        expected = fn(key)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(key), expected
        )

    @parametrize("as_kwarg", [False, True])
    def test_move_to_end_non_constant_last_flag_graph_breaks(self, as_kwarg):
        # A non-constant `last` cannot be resolved at trace time; it must
        # graph break instead of silently defaulting to True.
        def fn(flag):
            od = OrderedDict([("a", 1), ("b", 2)])
            if as_kwarg:
                od.move_to_end("b", last=flag)
            else:
                od.move_to_end("b", flag)
            return list(od.keys())

        with self.assertRaisesRegex(Unsupported, "non-constant last"):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(False))

    def test_move_to_end_non_constant_last_flag_matches_eager(self):
        # After the graph break, the resume section runs move_to_end eagerly
        # and must agree with eager execution on the resulting key order.
        def fn(flag):
            od = OrderedDict([("a", 1), ("b", 2)])
            od.move_to_end("b", flag)
            return list(od.keys())

        flag = torch.tensor(False)
        self.assertEqual(torch.compile(fn, backend="eager")(flag), fn(flag))

    @parametrize("size", [4, 2])
    def test_move_to_end_symbool_last_flag_specializes(self, size):
        # A SymBool `last` is guarded and specialized instead of graph breaking.
        def fn(x):
            od = OrderedDict([("a", 1), ("b", 2)])
            od.move_to_end("b", x.size(0) > 3)
            return list(od.keys())

        x = torch.ones(size)
        torch._dynamo.mark_dynamic(x, 0)
        expected = fn(x)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    @parametrize("as_kwarg", [False, True])
    def test_popitem_non_constant_last_flag_graph_breaks(self, as_kwarg):
        def fn(flag):
            od = OrderedDict([("a", 1), ("b", 2)])
            if as_kwarg:
                return od.popitem(last=flag)
            return od.popitem(flag)

        with self.assertRaisesRegex(Unsupported, "non-constant last"):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.tensor(False))

    def test_popitem_non_constant_last_flag_matches_eager(self):
        def fn(flag):
            od = OrderedDict([("a", 1), ("b", 2)])
            return od.popitem(flag)

        flag = torch.tensor(False)
        self.assertEqual(torch.compile(fn, backend="eager")(flag), fn(flag))

    @parametrize("size", [4, 2])
    def test_popitem_symbool_last_flag_specializes(self, size):
        # A SymBool `last` is guarded and specialized instead of graph breaking.
        def fn(x):
            od = OrderedDict([("a", 1), ("b", 2)])
            od.popitem(x.size(0) > 3)
            return list(od.keys())

        x = torch.ones(size)
        torch._dynamo.mark_dynamic(x, 0)
        expected = fn(x)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    @parametrize("flag", [0, 1, "", "x", None, ()])
    def test_move_to_end_non_bool_constant_last_matches_eager(self, flag):
        # CPython resolves `last` with PyObject_IsTrue, so non-bool constants
        # must follow their truthiness, not the raw value.
        def fn(flag):
            od = OrderedDict([("a", 1), ("b", 2)])
            od.move_to_end("b", flag)
            return list(od.keys())

        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(flag), fn(flag)
        )

    def test_dict_repr_uses_ordered_dict_storage(self):
        def fn(x, mapping):
            return x + 1, dict.__repr__(mapping)

        mapping = OrderedDict(a=1, b=2)
        mapping.move_to_end("a")
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for _ in range(2):
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
            mapping.move_to_end(next(iter(mapping)))
        self.assertEqual(counter.frame_count, 1)

    def test_reordered_input_does_not_call_key_equality(self):
        class Key:
            calls = 0

            def __hash__(self):
                return 42

            def __eq__(self, other):
                self.calls += 1
                return self is other

        def fn(x, mapping, first, second):
            return x + len(mapping) + (first.calls > second.calls)

        first, second = Key(), Key()
        mapping = OrderedDict([(first, 1), (second, 2)])
        mapping.move_to_end(first)
        first.calls = second.calls = 0
        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager")(x, mapping, first, second), x + 2
        )
        self.assertEqual((first.calls, second.calls), (0, 0))
        torch._dynamo.reset()
        with self.assertRaisesRegex(Unsupported, "Reordered OrderedDict input"):
            torch.compile(fn, backend="eager", fullgraph=True)(
                x, mapping, first, second
            )
        self.assertEqual((first.calls, second.calls), (0, 0))

    @parametrize("nested", [False, True])
    def test_reordered_input_skips_key_metaclass_callbacks(self, nested):
        events = []

        class Meta(type):
            def __getattribute__(cls, name):
                if name == "__dict__":
                    events.append(name)
                return super().__getattribute__(name)

            def __hash__(cls):
                events.append("hash")
                return type.__hash__(cls)

            def __eq__(cls, other):
                events.append("eq")
                return cls is other

        class Key(metaclass=Meta):
            pass

        def fn(x, mapping):
            return x + len(mapping)

        key = (Key(),) if nested else Key()
        mapping = OrderedDict([(key, 1), ("other", 2)])
        mapping.move_to_end(key)
        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager")
        events.clear()
        self.assertEqual(compiled(x, mapping), x + 2)
        self.assertEqual(events, [])
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        events.clear()
        with self.assertRaisesRegex(Unsupported, "Reordered OrderedDict input"):
            compiled(x, mapping)
        self.assertEqual(events, [])

    def test_ordered_input_rechecks_linked_order_before_reuse(self):
        class Key:
            def __hash__(self):
                return 42

        def fn(x, mapping):
            return x + len(mapping)

        first, second = Key(), Key()
        mapping = OrderedDict([(first, 1), (second, 2)])
        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, mapping), x + 2)
        mapping.move_to_end(first)
        with self.assertRaisesRegex(Unsupported, "Reordered OrderedDict input"):
            compiled(x, mapping)

    def test_ordered_dict_repr_guards_linked_order(self):
        def fn(x, mapping):
            return x + 1, repr(mapping)

        mapping = OrderedDict(a=1, b=2)
        mapping.move_to_end("a")
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for _ in range(2):
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
            mapping.move_to_end(next(iter(mapping)))
        self.assertEqual(counter.frame_count, 2)

    def test_realize_all_preserves_ordered_dict_storage(self):
        mapping = OrderedDict(a=object(), b=object())
        mapping.move_to_end("a")
        actual = LazyVariableTracker.realize_all(mapping)
        self.assertIs(type(actual), OrderedDict)
        self.assertEqual(list(actual), ["b", "a"])
        self.assertEqual(list(dict.keys(actual)), ["a", "b"])
        for key, value in dict.items(mapping):
            self.assertIs(actual[key], value)

    def test_empty_defaultdict_factory_guard(self):
        def fn(x, mapping):
            # Iteration exercises child guards on an empty `DictGuardManager`.
            return x + len(mapping.default_factory((1, 1))), tuple(mapping)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for factory in (list, set, list):
            mapping = defaultdict(factory)
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("present", [False, True])
    def test_ordered_dict_subclass_setdefault_dispatch(self, present):
        class Mapping(OrderedDict):
            def __contains__(self, key):
                self.calls.append("contains")
                return present

            def __getitem__(self, key):
                self.calls.append("getitem")
                return 17

            def __setitem__(self, key, value):
                self.calls.append("setitem")
                super().__setitem__(key, value + 1)

        def fn(x):
            mapping = Mapping()
            mapping.calls = []
            result = mapping.setdefault("key", 3)
            return x + result, mapping.calls, list(mapping.items())

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_ordered_dict_subclass_setdefault_lookup_error(self):
        class Mapping(OrderedDict):
            pass

        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                return 7

            def __eq__(self, other):
                self.calls += 1
                if self.calls == 2:
                    raise ValueError("second lookup")
                return True

        def fn(x):
            stored, probe = Key(), Key()
            mapping = Mapping()
            mapping[stored] = 2
            try:
                value = mapping.setdefault(probe, 3)
            except ValueError:
                return x + 10
            return x + value

        x = torch.ones(1)
        self.assertEqual(fn(x), x + 10)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_ordered_dict_subclass_fromkeys(self):
        class MyOrderedDict(OrderedDict):
            pass

        def fn(x):
            return (
                MyOrderedDict.fromkeys("ab", x + 1),
                MyOrderedDict.fromkeys("cd", value=x + 2),
                MyOrderedDict.fromkeys(iterable="ef", value=x + 3),
                OrderedDict.fromkeys(iterable="gh", value=x + 4),
            )

        x = torch.randn(2)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual([type(d) for d in actual], [MyOrderedDict] * 3 + [OrderedDict])
        self.assertEqual(actual, expected)

    def test_defaultdict_subclass_construct(self):
        class MyDefaultDict(defaultdict):
            pass

        def fn(x):
            d = MyDefaultDict(list)
            d["a"].append(x + 1)
            d["b"]
            d.tag = "t"
            return d

        x = torch.randn(2)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(actual), MyDefaultDict)
        self.assertIs(actual.default_factory, list)
        self.assertEqual(actual, expected)
        self.assertEqual(vars(actual), vars(expected))

    def test_unbound_dict_getitem_calls_missing(self):
        # dict_subscript calls type(self).__missing__ for a dict subclass.
        class Missing(dict):
            def __missing__(self, key):
                return key * 2

        def fn():
            dd = defaultdict(int)
            return dict.__getitem__(dd, "a"), dict(dd), dict.__getitem__(Missing(), 3)

        self.assertEqual(fn(), torch.compile(fn, backend="eager", fullgraph=True)())

    def test_missing_raises_keyerror_called_once(self):
        calls = []

        class M(dict):
            def __missing__(self, k):
                calls.append(k)
                raise KeyError(k)

        def fn(d):
            try:
                d["x"]
            except KeyError:
                pass
            return len(calls)

        self.assertEqual(fn(M()), 1)
        calls.clear()
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(M()), 1)

    def test_defaultdict_subclass_construct_custom_init_missing(self):
        class CountingDefaultDict(defaultdict):
            def __init__(self, scale):
                super().__init__(int)
                self.scale = scale
                self.misses = 0

            def __missing__(self, key):
                self.misses += 1
                return super().__missing__(key) + self.scale

        def fn(x):
            d = CountingDefaultDict(3)
            d["a"] += 1
            d["b"]
            return d, x + d["a"]

        x = torch.randn(2)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(actual[0]), CountingDefaultDict)
        self.assertIs(actual[0].default_factory, int)
        self.assertEqual(actual, expected)
        self.assertEqual(vars(actual[0]), vars(expected[0]))

    def test_defaultdict_input_key_mutation(self):
        # A defaultdict input is a DefaultDictVariable, built on a different
        # path than the dict-subclass one, so it needs the same replay.
        def fn(d, x):
            d["a"] += 1
            return x * len(d)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        d1, d2 = defaultdict(int), defaultdict(int)

        self.assertEqual(fn(d1, x), opt_fn(d2, x))
        self.assertEqual(d1, d2)
        self.assertEqual(dict(d2), {"a": 1})

    def test_ordered_dict_reordered_keys(self):
        d = OrderedDict()
        d[2] = 4
        d[3] = 5
        d.move_to_end(2)

        cnts = torch._dynamo.testing.CompileCounter()

        def fn(x, d):
            y = 0
            for idx, value in enumerate(d.values()):
                if idx == 0:
                    y += torch.sin(x * value)
                else:
                    y += torch.cos(x * value)
            return y

        opt_fn = torch.compile(fn, backend=cnts)
        x = torch.randn(4)
        self.assertEqual(opt_fn(x, d), fn(x, d))

    def test_ordered_dict_subclass_reordered_keys(self):
        class ODSubclass(OrderedDict):
            def keys(self):
                return super().keys()

        d = ODSubclass()
        d[2] = 4
        d[3] = 5
        d.move_to_end(2)

        cnts = torch._dynamo.testing.CompileCounter()

        def fn(x, d):
            y = 0
            for idx, value in enumerate(d.values()):
                if idx == 0:
                    y += torch.sin(x * value)
                else:
                    y += torch.cos(x * value)
            return y

        opt_fn = torch.compile(fn, backend=cnts)
        x = torch.randn(4)
        self.assertEqual(opt_fn(x, d), fn(x, d))

    def test_move_to_end(self):
        def fn(x):
            d = OrderedDict({"a": torch.cos(x), "b": 3, "c": 5})
            d.move_to_end("a")
            return d

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(["b", "c", "a"], list(opt_fn(x).keys()))
        self.assertEqual(fn(x), opt_fn(x))

    def test_defaultdict_inplace_union_preserves_factory(self):
        def f():
            d = defaultdict(int, {1: 1, 2: 2})
            d |= [(0, "zero"), (1, "one")]
            result = d.__ior__({3: "three"})
            return (
                result is d,
                d.default_factory is int,
                type(d) is defaultdict,
                dict(d),
                list(d),
                d[4],
            )

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        self.assertEqual(f(), opt_f())

    def test_defaultdict_shallow_copy_preserves_factory(self):
        # defaultdict.copy(), dd.__copy__(), and copy.copy(dd) all produce a
        # new defaultdict with the same default_factory and a shallow copy of
        # the contents. The copies are consumed in-graph because reconstructing
        # an escaping sourceless defaultdict is a separate unsupported case.
        import copy

        def f():
            d = defaultdict(list, {1: 1, 2: 2})
            c1 = d.copy()
            c2 = d.__copy__()
            c3 = copy.copy(d)
            return (
                c1.default_factory is list,
                c2.default_factory is list,
                c3.default_factory is list,
                dict(c1),
                dict(c2),
                dict(c3),
                c1 == d,
                c3 == d,
                c1[5],
            )

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        self.assertEqual(f(), opt_f())

    def test_newly_constructed_default_dict(self):
        def f(x):
            d = defaultdict(list)
            d[0] = [
                42,
            ]
            return x + 1, d

        x = torch.ones(2)
        ref = f(x)
        res = torch.compile(f, backend="eager", fullgraph=True)(x)

        self.assertEqual(ref, res)

    def test_newly_constructed_default_dict_no_default_factory(self):
        def f1(x):
            d = defaultdict()
            try:
                d[1] += 42
            except KeyError:
                d[1] = 1
            return x + 1, d

        x = torch.ones(2)
        ref = f1(x)
        res = torch.compile(f1, backend="eager", fullgraph=True)(x)

        self.assertEqual(ref, res)

        def f2(x):
            d = defaultdict(None)
            try:
                d[1] += 42
            except KeyError:
                d[1] = 1
            return x + 1, d

        ref = f2(x)
        res = torch.compile(f2, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)

        def f3(x):
            d = defaultdict(None, {1: 10})
            d[1] += 42
            try:
                d[2] += 24
            except KeyError:
                d[2] = 1
            return x + 1, d

        ref = f3(x)
        res = torch.compile(f3, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)

    def test_newly_constructed_default_dict_with_dict(self):
        def f(x):
            d = dict([("a", 1), ("b", 2)], c=3)
            dd = defaultdict(list, d, d=4, e=5)
            dd["x"].append(42)
            return x + 1, d, dd

        x = torch.ones(2)
        ref = f(x)
        res = torch.compile(f, backend="eager", fullgraph=True)(x)

        self.assertEqual(ref, res)

    def test_iter_default_dict(self):
        def f(x):
            d = defaultdict(list)
            d[0] = 42
            for k in d:
                d[k] += 1
            return x + 1, d

        x = torch.ones(2)
        ref = f(x)
        res = torch.compile(f, backend="eager", fullgraph=True)(x)

        self.assertEqual(ref, res)

    def test_ordered_dict_repr(self):
        """repr() on OrderedDictVariable should not graph break."""

        def f(x):
            od = OrderedDict(a=1, b=2)
            r = repr(od)
            # Just verify repr doesn't graph break and returns a string
            return x + (1 if isinstance(r, str) else 0)

        x = torch.ones(2)
        ref = f(x)
        res = torch.compile(f, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)

    def test_c_new_init_args_ignored_for_dict(self):
        """C-level __new__ for dict/set passes init_args=[] since they
        ignore extra args. This ensures generators passed to OrderedDict()
        don't end up in reconstruction."""

        def whoo(t):
            yield 1, t + 1
            yield 2, t + 2

        def f(t):
            return OrderedDict(whoo(t))

        t = torch.randn(2)
        ref = f(t)
        res = torch.compile(f, backend="eager", fullgraph=True)(t)
        self.assertEqual(ref, res)

    def test_ordered_dict_as_python_constant_preserves_type(self):
        """as_python_constant should return OrderedDict, not plain dict."""

        def f(x):
            od = OrderedDict(a=1, b=2)
            # Enum functional API calls as_python_constant on the OrderedDict
            import enum

            E = enum.Enum("E", od)
            return x + E.a.value

        x = torch.ones(2)
        ref = f(x)
        res = torch.compile(f, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)

    def test_default_dict_as_python_constant_preserves_type(self):
        """as_python_constant should return defaultdict, not plain dict."""

        def f(x):
            dd = defaultdict(int, a=1, b=2)
            # isinstance triggers as_python_constant internally for
            # constant folding the type check
            assert isinstance(dd, defaultdict)  # noqa: S101
            return x + dd["a"]

        x = torch.ones(2)
        ref = f(x)
        res = torch.compile(f, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)


instantiate_parametrized_tests(OrderedDictDefaultDictTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
