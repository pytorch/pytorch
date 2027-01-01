# Owner(s): ["module: dynamo"]

import unittest
from collections import defaultdict, OrderedDict, UserDict
from collections.abc import MutableMapping
from typing import Any
from unittest.mock import patch

import torch
import torch._dynamo.side_effects
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.testing import same
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)


class SimpleDict(dict):
    pass


class DummyUserDict(UserDict):
    pass


class FakeMapping:
    def __init__(self, value: Any) -> None:
        self._value = value
        self.keys = lambda: ["a", "b", "c"]  # not required to be a method

    def __getitem__(self, key: str) -> Any:
        return self._value


class DictSubclassTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_dict_repr_custom_new_input(self):
        class Mapping(dict):
            def __new__(cls, *args, **kwargs):
                return super().__new__(cls)

        def fn(x, mapping):
            return x + 1, dict.__repr__(mapping)

        mapping, x = Mapping(a=1), torch.ones(1)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, mapping), fn(x, mapping))

    @parametrize("reported_type", [set, frozenset, type({}.keys())])
    def test_dict_input_spoofed_set_class(self, reported_type):
        class Mapping(dict):
            @property
            def __class__(self):
                return reported_type

        def fn(x, mapping):
            return x + mapping["a"]

        x, mapping = torch.ones(1), Mapping(a=2)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    @parametrize("reported_type", [OrderedDict, defaultdict])
    def test_input_object_reporting_mapping_class(self, reported_type):
        class Mapping(dict):
            @property
            def __class__(self):
                return reported_type

        def fn(x, obj):
            return x + len(obj), type(obj), list(obj)

        x = torch.ones(1)
        obj = Mapping(a=2)
        self.assertIsInstance(obj, reported_type)
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        self.assertEqual(compiled(x, obj), fn(x, obj))
        actual = reported_type(a=2)
        self.assertEqual(compiled(x, actual), fn(x, actual))
        actual["b"] = 3
        self.assertEqual(compiled(x, actual), fn(x, actual))
        self.assertEqual(counter.frame_count, 3)

    def test_dict_subclass_instantiation(self):
        def fn(x):
            sd = SimpleDict(x=5)
            return sd["x"] * x

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_subclass_local_mutation(self):
        def fn(x):
            sd = SimpleDict(x=5)
            z = sd["x"] * x
            sd["x"] = 10
            return z * sd["x"]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_subclass_local_with_non_dict_method(self):
        # Checks that add_1 method is inlined
        class MethodDict(dict):
            def add_1(self, x):
                return x + 1

        def fn(x):
            sd = MethodDict(x=5)
            z = sd["x"] * x
            sd["x"] = 10
            return sd.add_1(z * sd["x"])

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_subclass_methods_fallback_readonly(self):
        sd = SimpleDict()
        sd[2] = 5
        sd[4] = 10
        # check that regular attr accesses work well
        sd.attr = 4

        def fn(x):
            for value in sd.values():
                x = x * value
            for key in sd:
                x = x * key
            for k, v in sd.items():
                x = x * k
                x = x * v
            # for k in sd:
            #     x = x * k

            if 1 in sd:
                x = x * 2
            else:
                x = x * 3

            x = x * sd.get(2, 0)
            x = x * sd.get(3, 4)
            x = len(sd) * x
            x = x * sd.attr
            return x

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

        # Ensure a recompilation
        sd[6] = 15
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_subclass_instantiation_return(self):
        def fn(x):
            sd = SimpleDict(x=5 * x)
            sd["y"] = 10
            return sd

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(type(ref), type(res))
        self.assertEqual(ref["x"], res["x"])
        self.assertEqual(ref["y"], res["y"])

    @parametrize(
        "variant",
        [
            subtest("plain", name="plain"),
            subtest("bound", name="bound"),
            subtest("setitem", name="setitem"),
            subtest("repeated", name="repeated"),
            subtest("init", name="init"),
            subtest("new", name="new"),
            subtest("super", name="super"),
            subtest("defaultdict", name="defaultdict"),
        ],
    )
    def test_dict_subclass_fromkeys(self, variant):
        class PrefixDict(dict):
            def __setitem__(self, key, value):
                dict.__setitem__(self, f"key_{key}", value)

        class RecordingDict(dict):
            def __init__(self):
                self.calls = []

            def __setitem__(self, key, value):
                self.calls.append(key)
                dict.__setitem__(self, key, value)

        class InitDict(dict):
            def __init__(self):
                dict.__init__(self, initial=1)

        class NewDict(dict):
            def __new__(cls):
                result = dict.__new__(cls)
                result.created = True
                return result

        class SuperDict(dict):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.inited = True

            def __setitem__(self, key, value):
                super().__setitem__(key.upper(), value)

        class MyDefaultDict(defaultdict):
            pass

        cases = {
            "plain": (SimpleDict, ("a", "b"), False),
            "bound": (SimpleDict, ("a", "b"), True),
            "setitem": (PrefixDict, ("a", "b"), False),
            "repeated": (RecordingDict, ("a", "a", "b"), False),
            "init": (InitDict, ("a", "b"), False),
            "new": (NewDict, ("a",), False),
            "super": (SuperDict, "ab", False),
            "defaultdict": (MyDefaultDict, "ab", False),
        }
        dict_cls, keys, bound = cases[variant]

        def fn(x):
            target = dict_cls() if bound else dict_cls
            return target.fromkeys(keys, x + 1)

        x = torch.randn(2)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(actual), dict_cls)
        self.assertEqual(actual, expected)
        self.assertEqual(vars(actual), vars(expected))
        if isinstance(expected, defaultdict):
            self.assertIs(actual.default_factory, expected.default_factory)

    def test_dict_subclass_fromkeys_setitem_raises(self):
        class ErrorDict(dict):
            def __setitem__(self, key, value):
                raise ValueError("rejected")

        def fn(x):
            try:
                ErrorDict.fromkeys(("a",), x + 1)
            except ValueError:
                return x + 2
            return x + 3

        x = torch.randn(2)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_dict_subclass_fromkeys_input(self):
        class OtherDict(dict):
            pass

        def fn(cls, d, x):
            y = x + 1
            return cls.fromkeys("a", y), d.fromkeys("b", y), type(d).fromkeys("c", y)

        x = torch.randn(2)
        cnts = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=cnts, fullgraph=True)
        for cls in (SimpleDict, OtherDict):
            expected = fn(cls, cls(), x)
            actual = compiled(cls, cls(), x)
            self.assertEqual([type(d) for d in actual], [cls] * 3)
            self.assertEqual(actual, expected)
        self.assertEqual(cnts.frame_count, 2)

    @parametrize(
        "cls",
        [dict, SimpleDict, defaultdict]
        + ([torch._frozendict] if torch._has_frozendict else []),
    )
    def test_dict_fromkeys_bad_args(self, cls):
        def fn(x):
            msgs = []
            for args, kwargs in (((), {}), (([1], x, x), {}), (([1],), {"value": x})):
                try:
                    cls.fromkeys(*args, **kwargs)
                except TypeError as e:
                    msgs.append(str(e))
            return msgs

        x = torch.randn(2)
        expected = fn(x)
        self.assertEqual(len(expected), 3)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    def test_dict_fromkeys_iterable_subclass_iter(self):
        class ReversedSet(set):
            def __iter__(self):
                return iter(sorted(super().__iter__(), reverse=True))

        class KeysDict(dict):
            def __iter__(self):
                return iter(["z"])

        def fn(x):
            return (
                dict.fromkeys(ReversedSet({1, 2, 3}), x),
                dict.fromkeys(KeysDict(a=1, b=2), x),
            )

        x = torch.randn(2)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual([list(d) for d in actual], [list(d) for d in expected])
        self.assertEqual(actual, expected)

    def test_dict_subclass_methods_fallback_mutation(self):
        def fn(sd, x):
            for value in sd.values():
                x = x * value
            sd[6] = 14
            for key in sd:
                x = x * key
            for k, v in sd.items():
                x = x * k
                x = x * v
            # for k in sd:
            #     x = x * k

            if 1 in sd:
                x = x * 2
            else:
                x = x * 3

            x = x * sd.get(2, 0)
            x = x * sd.get(3, 4)
            x = len(sd) * x
            return x

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        sd1 = SimpleDict()
        sd1[2] = 5
        sd1[4] = 10

        sd2 = SimpleDict()
        sd2[2] = 5
        sd2[4] = 10
        self.assertTrue(sd1 == sd2)

        self.assertEqual(fn(sd1, x), opt_fn(sd2, x))
        self.assertTrue(sd1 == sd2)

    def test_dict_subclass_input_key_removal(self):
        # Removals cannot be replayed by dict.update alone, so the replay has
        # to clear the original dict first.
        def fn(sd, x):
            sd.pop(2)
            del sd[4]
            sd[9] = 3
            return x * len(sd)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        sd1 = SimpleDict({2: 5, 4: 10, 6: 15})
        sd2 = SimpleDict({2: 5, 4: 10, 6: 15})

        self.assertEqual(fn(sd1, x), opt_fn(sd2, x))
        self.assertEqual(sd1, sd2)
        self.assertEqual(dict(sd2), {6: 15, 9: 3})

    def test_dict_subclass_setitem(self):
        class SetItemDict(dict):
            def __setitem__(self, key, value):
                super().__setitem__(key, value + 1)

        def fn(x):
            sd = SetItemDict(x=5 * x)
            sd["y"] = 10
            return sd

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        ref = fn(x)
        res = opt_fn(x)
        self.assertEqual(type(ref), type(res))
        self.assertEqual(ref["x"], res["x"])
        self.assertEqual(ref["y"], res["y"])

    def test_custom_iter_dict(self):
        class ReversedDict(dict):
            def __iter__(self):
                return reversed(list(self.keys()))

        d = {
            "foo": 1,
            "bar": 2,
        }

        d = ReversedDict(d)

        @torch.compile(backend="eager")
        def fn(x, d):
            # Forces side effects attribute reapplication logic
            d.sample = 1
            d["baz"] = 4
            return x * d["foo"] * d["bar"]

        fn(torch.randn(4), d)
        # This is intentional because the dict is mutated, so we will have a recompilation.
        fn(torch.randn(4), d)
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            fn(torch.randn(4), d)

    def test_custom_keys_iter_dict(self):
        class ReversedDict(dict):
            def keys(self):
                return ["bar", "foo"]

        d = {
            "foo": 1,
            "bar": 2,
        }

        d = ReversedDict(d)

        @torch.compile(backend="eager")
        def fn(x, d):
            return x * d["foo"] * d["bar"]

        fn(torch.randn(4), d)
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            fn(torch.randn(4), d)

    def test_dict_subclass_get_method(self):
        class dotdict(dict):
            """dot.notation access to dictionary attributes"""

            __getattr__ = dict.get
            __setattr__ = dict.__setitem__
            __delattr__ = dict.__delitem__

        config = dotdict({"a": 1, "b": 2})

        def fn(x):
            x2 = x * 2  # noqa: F841
            x3 = x * config.get("a", 3)
            return x3

        x = torch.randn(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_mutable_mapping_subclass_custom_new(self):
        # A custom __new__ must not stop Dynamo from treating this as a dict.
        # dict.get must not dispatch to the overridden __getitem__.
        class D(dict, MutableMapping):
            def __new__(cls, *args, **kwargs):
                return super().__new__(cls, *args, **kwargs)

            def __getitem__(self, key):
                return 100

        def fn(x, d):
            r = x * d.get("a", 3) + len(d) + ("a" in d)
            return r * d.setdefault("b", 4) * d.pop("a")

        x = torch.randn(2)
        d_eager, d_compiled = D({"a": 2}), D({"a": 2})
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, d_eager), opt_fn(x, d_compiled))
        self.assertEqual(dict.copy(d_eager), dict.copy(d_compiled))

    # FIXME: see comment in torch/_dynamo/polyfills/__init__.py:mutable_mapping_update
    @unittest.expectedFailure
    def test_dict_construct_from_mapping_like(self):
        def fn(x):
            fm = FakeMapping(x)
            d = dict(fm, x=x)
            return d

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_subclass_initialization_in_graph(self):
        for super_class in (
            OrderedDict,
            dict,
        ):

            class CustomDict(super_class):
                def __new__(cls, *args, **kwargs):
                    return super().__new__(cls, *args, **kwargs)

                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)

            def fn(x):
                c = CustomDict()
                c["key"] = x
                assert "key" in c  # noqa: S101
                return c["key"] + 1

            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

            x = torch.rand(4)
            self.assertEqual(fn(x), opt_fn(x))

    def test_dict_subclass_new_multilevel_mro_no_override(self):
        # No class between the leaf subclass and dict/OrderedDict overrides
        # __new__ anywhere in the chain -- tp_new must resolve the owner by
        # walking the MRO, not by checking self.value.__new__ identity for
        # a fixed list of known base types.
        for base in (dict, OrderedDict):

            class Level1(base):
                pass

            class Level2(Level1):
                pass

            def fn(x):
                d = Level2(a=x, b=x + 1)
                d2 = Level2.__new__(Level2, a=1, b=2)
                return d["a"], d["b"], len(d2)

            x = torch.ones(2)
            opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(fn(x), opt_fn(x))

    def test_dict_subclass_new_multilevel_mro_stores_no_init_args(self):
        # Regression test: dict.__new__ ignores its extra args, so
        # UserDefinedClassVariable.tp_new_impl must not thread them through
        # to track_new_user_defined_object as init_args, even when reached
        # through a 2+-level MRO chain with no override in between.
        class Level1(dict):
            pass

        class Level2(Level1):
            pass

        def fn(x):
            return Level2(a=x), x + 1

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
            d, _ = opt_fn(torch.ones(2))

        self.assertEqual(d["a"], torch.ones(2))
        self.assertTrue(len(seen_init_args) >= 1)
        for init_args in seen_init_args:
            self.assertEqual(init_args, [])

    def test_dict_subclass_contains(self):
        # pattern from huggingface
        class ClassInstantier(OrderedDict):
            pass

        @torch.compile(fullgraph=True, backend="eager")
        def f(x, d):
            if "key1" in d:
                x = x + 2
            if "key2" in d:
                x = x + 4
            x = x + 8
            return x

        result = f(torch.ones(8), ClassInstantier({"key1": torch.ones(8)}))
        self.assertTrue(same(result, torch.full([8], 11.0)))

        result = f(torch.ones(8), ClassInstantier({"key2": torch.ones(8)}))
        self.assertTrue(same(result, torch.full([8], 13.0)))

    def test_udf_dict_reconstruction(self):
        class MyDict(dict):
            pass

        def fn(x, klass):
            x = x * 2
            sc_dict = dict.__new__(klass)
            sc_dict["x"] = x
            if isinstance(sc_dict, MyDict):
                sc_dict.attr = 3
            return sc_dict

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        ref = fn(x, MyDict)
        res = opt_fn(x, MyDict)
        self.assertEqual(ref, res)
        self.assertTrue(isinstance(res, MyDict))
        self.assertEqual(ref.attr, res.attr)

        ref = fn(x, dict)
        res = opt_fn(x, dict)
        self.assertEqual(ref, res)
        self.assertTrue(isinstance(res, dict))

    def test_construct_user_dict_and_return(self):
        def fn(x):
            return DummyUserDict({"a": x + 1})

        x = torch.randn(4)
        res = fn(x)
        self.assertEqual(res["a"], x + 1)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(res["a"], opt_fn(x)["a"])

    def test_overridden_get_item(self):
        class MyDict(dict):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.calls = 0

            def __getitem__(self, key):
                self.calls += 1
                return super().__getitem__(key) + 1

        def fn(x, d):
            d["d"] = 4
            return x * d["a"] + d["b"] + d["c"] + d["d"]

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        d1 = MyDict({"a": 2, "b": 3, "c": 5})
        ref = fn(x, d1)

        d2 = MyDict({"a": 2, "b": 3, "c": 5})
        res = opt_fn(x, d2)
        self.assertEqual(ref, res)
        self.assertEqual(d1.calls, d2.calls)

    def test_dict_new_ignores_extra_args(self):
        """dict.__new__ ignores extra args (CPython behavior).

        This matters for instantiate_user_defined_class_object which calls
        cls.__new__(cls, *args, **kwargs) — dict.__new__ should not fail
        on the extra args.
        """

        def f(x):
            od = OrderedDict(a=1, b=2)
            return x + od["a"]

        x = torch.ones(2)
        ref = f(x)
        res = torch.compile(f, backend="eager", fullgraph=True)(x)
        self.assertEqual(ref, res)


instantiate_parametrized_tests(DictSubclassTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
