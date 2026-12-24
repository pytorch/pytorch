# Owner(s): ["module: dynamo"]

import operator
import sys
import unittest
from collections import defaultdict, deque, namedtuple, OrderedDict

import torch
import torch._dynamo.test_case
import torch.utils._pytree as pytree
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)


if torch._has_frozendict:
    from builtins import frozendict
    from functools import partial, Placeholder

    Box = namedtuple("Box", "value")


parametrize_mapping_type = parametrize(
    "mapping_type",
    [dict, frozendict] if torch._has_frozendict else [dict],
    name_fn=lambda cls: cls.__name__,
)


@unittest.skipUnless(torch._has_frozendict, "requires builtins.frozendict")
@instantiate_parametrized_tests
class FrozenDictTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def assert_frozen_items(self, result, expected):
        self.assertIs(type(result), frozendict)
        self.assertEqual(list(result.items()), list(expected))

    def assert_fallback(self, fn, *args):
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported frozendict operation"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(*args)
        result = torch.compile(fn, backend="eager")(*args)
        self.assertEqual(result, fn(*args))
        return result

    def test_partial_bound_get(self):
        def fn(x, get):
            try:
                return x + get("a")
            except TypeError:
                return x - 1

        x = torch.ones(1)
        self.assert_fallback(fn, x, partial(frozendict(a=x).get, Placeholder, 0))
        get = partial(frozendict.get, frozendict(a=x), Placeholder, 0)
        self.assert_fallback(fn, x, get)

    def test_mapping_global_alias(self):
        global _frozen_mapping
        x, member = torch.ones(1), torch.ones(1)
        _frozen_mapping = frozendict(a=member)
        self.addCleanup(globals().pop, "_frozen_mapping")

        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x, mapping):
            return x + (mapping is _frozen_mapping)

        self.assertEqual(fn(x, _frozen_mapping), x + 1)
        self.assertEqual(counter.frame_count, 1)
        self.assertEqual(fn(x, frozendict(a=member)), x)

    @parametrize(
        "values",
        [
            subtest(lambda d: (d["a"],), name="read"),
            subtest(lambda d: tuple(d.values()), name="tuple"),
            subtest(lambda d: list(d.values()), name="list"),
        ],
    )
    def test_tensor_membership(self, values):
        def fn(d, probe):
            try:
                return probe + 1, probe in values(d)
            except RuntimeError:
                return probe - 1, False

        x = torch.ones(2)
        d = frozendict(a=x)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        for probe in (x, x.clone()):
            result, found = compiled(d, probe)
            expected, present = fn(d, probe)
            self.assertEqual(result, expected)
            self.assertIs(found, present)
            if probe is x:
                self.assertEqual(counter.frame_count, 1)

    def test_member_global_alias(self):
        global _frozen_tensor
        _frozen_tensor = torch.ones(1)
        self.addCleanup(globals().pop, "_frozen_tensor")

        def fn(x):
            return x + (frozendict(a=x)["a"] is _frozen_tensor)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for x in (_frozen_tensor, _frozen_tensor.clone()):
            self.assertEqual(compiled(x), fn(x))
        self.assertEqual(counter.frame_count, 2)

    def test_construction_and_reads(self):
        def fn(x):
            d = frozendict([("a", x), (3, x + 1), ("a", x + 2)], b=x)
            lookups = d["a"] + d.get(3), d.get("missing", x), d.get("missing")
            membership = "a" in d, "missing" in d
            copies = d.copy() is d, frozendict(d) is d
            return d, tuple(d), lookups, membership, len(d), bool(frozendict()), copies

        x = torch.randn(3)
        result, *reads = torch.compile(fn, backend="eager", fullgraph=True)(x)
        expected, *expected_reads = fn(x)
        self.assert_frozen_items(result, expected.items())
        self.assertIs(result["b"], x)
        self.assertEqual(reads, expected_reads)

    def test_explicit_call(self):
        def fn(d):
            result = frozendict.__call__(d)
            return result["x"] + 1, result, result is d

        d = frozendict(x=torch.ones(1))
        _, result, _ = self.assert_fallback(fn, d)
        self.assertIsNot(result, d)

    def test_reconstruct_after_builtin_rebind(self):
        make = frozendict
        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(x):
            return make(a=x + 1)

        x = torch.ones(1)
        self.assertIs(type(fn(x)), make)
        with unittest.mock.patch("builtins.frozendict", dict):
            self.assert_frozen_items(fn(x), [("a", x + 1)])
        self.assertEqual(counter.frame_count, 1)

    @parametrize_mapping_type
    def test_snapshot_guards(self, mapping_type):
        def fn(mapping):
            d = frozendict(mapping)
            value = d.__getitem__("x") + d.__len__()
            return d, value, d.get("b"), d.__contains__("b"), list(d.__iter__())

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for keys in ("x", "xb", "xb", "bx", "xc", "x"):
            mapping = mapping_type((key, torch.randn(2)) for key in keys)
            result, *reads = compiled(mapping)
            expected, *expected_reads = fn(mapping)
            self.assert_frozen_items(result, expected.items())
            self.assertIs(result["x"], mapping["x"])
            self.assertEqual(reads, expected_reads)
        self.assertEqual(counter.frame_count, 4)

    @torch._dynamo.config.patch(raise_on_ctx_manager_usage=False)
    def test_tensor_in_frame_ignores_unused_scalars(self):
        def fn(d):
            return d["x"] + 1

        counter = CompileCounter()
        x = torch.ones(1)
        with torch._dynamo.optimize_assert(counter, dynamic=False):
            first = fn(frozendict(x=x, unused=2))
            second = fn(frozendict(x=x, unused=3))
            self.assertEqual(counter.frame_count, 1)
            third = fn(frozendict(x=x.double(), unused=3))
        self.assertEqual((first, second), (x + 1, x + 1))
        self.assertEqual(third, x.double() + 1)
        self.assertEqual(counter.frame_count, 2)

    @torch._dynamo.config.patch(raise_on_ctx_manager_usage=False)
    def test_tensor_in_frame_skips_user_hooks(self):
        class Meta(type):
            def __eq__(cls, other):
                raise AssertionError("unexpected type comparison")

        class Unused(metaclass=Meta):
            @property
            def __class__(self):
                raise AssertionError("unexpected __class__ lookup")

        def fn(d):
            return d["x"] + 1

        d = frozendict(unused=Unused(), x=torch.ones(1))
        counter = CompileCounter()
        with torch._dynamo.optimize(counter, dynamic=False):
            result = fn(d)
        self.assertEqual(result, fn(d))
        self.assertEqual(counter.frame_count, 0)

    @parametrize(
        "select",
        [
            subtest(lambda d: d, name="mapping"),
            subtest(lambda d: next(iter(d)), name="key"),
            subtest(lambda d: d["a"], name="value"),
        ],
    )
    def test_constant_result_id(self, select):
        mapping = frozendict(a=123456)

        @torch._dynamo.assume_constant_result
        def getter():
            return mapping

        def fn(x):
            return x + 1, id(select(getter()))

        self.assert_fallback(fn, torch.ones(1))

    def test_guard_snapshot_key(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, d):
            key = next(iter(frozendict(d)))
            return x + 1, id(key), type(key)

        x = torch.ones(1)
        for _ in range(2):
            key = "".join(["first", "key"])
            self.assertEqual(fn(x, {key: x}), (x + 1, id(key), str))

    def test_local_mapping_keys(self):
        def fn(x):
            return frozendict({"a": x + 1}), frozendict(OrderedDict([("b", x)]))

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_parameter_key_identity(self):
        mod = torch.nn.Linear(2, 2)

        @torch.compile(backend="eager")
        def fn(x):
            return x + 1, frozendict(OrderedDict(mod.named_parameters()))

        x = torch.ones(1)
        fn(x)
        mod._parameters = {k.encode().decode(): v for k, v in mod._parameters.items()}
        _, result = fn(x)
        for actual, expected in zip(result, mod._parameters, strict=True):
            self.assertIs(actual, expected)

    @parametrize("via", ["dict", "copy", "unpack", "kwargs"])
    def test_copied_key_identity(self, via):
        def freeze(**kw):
            return frozendict(kw)

        @torch.compile(backend="eager")
        def fn(x, d):
            if via == "kwargs":
                return x + 1, freeze(**d)
            if via == "dict":
                return x + 1, frozendict(dict(d))
            return x + 1, frozendict(d.copy() if via == "copy" else {**d})

        x = torch.ones(1)
        for _ in range(2):
            key = "".join(["first", "key"])
            _, result = fn(x, {key: x})
            self.assertIs(next(iter(result)), key)

    def test_reconstruct_dict_keys_in_one_pass(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, d):
            return x + 1, frozendict(d)

        x = torch.ones(1)
        fn(x, dict.fromkeys(range(1000, 1008), x))
        d = dict.fromkeys(range(1000, 1008), x)
        utils = torch._dynamo.utils
        with unittest.mock.patch.object(
            utils, "dict_key_list", wraps=utils.dict_key_list
        ) as snapshot:
            _, result = fn(x, d)
        snapshot.assert_called_once()
        for actual, expected in zip(result, d, strict=True):
            self.assertIs(actual, expected)

    @parametrize_mapping_type
    def test_key_identity(self, mapping_type):
        def fn(mapping):
            d = frozendict(mapping)
            return d[123456] + 1, next(iter(d)), tuple(d), d

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            key = int("123456")
            x = torch.ones(1)
            result, first, keys, d = compiled(mapping_type({key: x}))
            self.assertEqual(result, x + 1)
            self.assertIs(keys[0], key)
            self.assertIs(first, key)
            self.assertIs(next(iter(d)), key)
        self.assertEqual(counter.frame_count, 1)

    def test_graph_break_reconstruction(self):
        def fn(x):
            mapping = frozendict(a=x + 1)
            view = mapping.values()
            torch._dynamo.graph_break()
            return mapping, view, next(iter(view)) * 2

        x = torch.randn(3)
        counter = CompileCounter()
        mapping, view, value = torch.compile(fn, backend=counter)(x)
        self.assertEqual(counter.frame_count, 2)
        self.assertIs(type(mapping), frozendict)
        self.assertIs(next(iter(view)), mapping["a"])
        self.assertEqual(value, (x + 1) * 2)

    def test_missing_key(self):
        def fn(x):
            try:
                return frozendict(a=x)["missing"]
            except KeyError as error:
                return x + 1, error.args

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize(
        "mutate",
        [
            subtest(lambda d, x: operator.setitem(d, "a", x + 1), name="setitem"),
            subtest(lambda d, x: operator.delitem(d, "a"), name="delitem"),
        ],
    )
    def test_immutable(self, mutate):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            d = frozendict(a=x)
            try:
                mutate(d, x)
            except TypeError:
                return d["a"] + 2

        x = torch.randn(3)
        self.assertEqual(fn(x), x + 2)

    @parametrize("on_type", [False, True])
    def test_update_missing(self, on_type):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, d):
            target = type(d) if on_type else d
            try:
                target.update(a=x)
            except AttributeError as e:
                return x + 1, e.name, e.obj is target

        x = torch.randn(2)
        self.assertEqual(fn(x, frozendict()), (x + 1, "update", True))

    def test_dict_fromkeys_frozen_result(self):
        class Mapping(dict):
            def __new__(cls, data=(("seed", 0),)):
                return frozendict(data)

        def fn(x):
            try:
                return Mapping.fromkeys(["b", "a", "b"], x + 1)
            except (TypeError, NotImplementedError):
                return None

        result = self.assert_fallback(fn, torch.ones(1))
        self.assertIs(type(result), frozendict)
        self.assertEqual(list(result), ["seed", "b", "a"])
        self.assertIs(result["b"], result["a"])

    def test_iterable_fallback(self):
        def fn(x, pairs):
            return x + frozendict(pairs)["x"]

        seen = []

        def pairs():
            seen.append("x")
            yield "x", 3

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x, pairs()), x + 3)
        self.assertEqual(seen, ["x"])

    def test_zip_error_order(self):
        def fn(x):
            try:
                frozendict(zip([[], "a"], [x], strict=True))
            except TypeError:
                return x + 1
            except ValueError:
                return x - 1

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    @parametrize("target", ["constructor", "call", "nested", "copy", "fromkeys"])
    def test_partial_call_override(self, target):
        class Factory(partial):
            def __call__(self):
                return frozendict(a=torch.tensor(7), b=torch.tensor(8))

        def fn(x, make):
            return x + len(make())

        make = {
            "constructor": Factory(frozendict),
            "call": Factory(frozendict.__call__),
            "nested": Factory(frozendict.__call__.__call__),
            "copy": Factory(frozendict(a=1).copy),
            "fromkeys": Factory(frozendict.fromkeys, ["a"], 1),
        }[target]
        self.assert_fallback(fn, torch.ones(1), make)

    def test_partial_unbound_method(self):
        def fn(x, get):
            try:
                return x + get(frozendict(a=x))
            except TypeError:
                return x - 1

        get = partial(frozendict.get, Placeholder, "a")
        self.assert_fallback(fn, torch.ones(1), get)

    def test_fromkeys_partial_placeholder(self):
        def fn(x, make):
            try:
                return x + make(["a"])["a"]
            except TypeError:
                return x - 1

        make = partial(frozendict.fromkeys, Placeholder, 1)
        self.assert_fallback(fn, torch.ones(1), make)

    @parametrize(
        "wrapper", ["call", "dict", "user", "copy", "fromkeys", "fromkeys_copy"]
    )
    def test_partial_keywords(self, wrapper):
        class Factory:
            def __new__(cls, **kw):
                return frozendict(kw)

        def fn(x, make):
            mapping = make.keywords.copy() if wrapper.endswith("copy") else make()
            if wrapper.startswith("fromkeys"):
                return x + 1, next(iter(frozendict.fromkeys(mapping)))
            return x + 1, next(iter(frozendict(mapping)))

        target = {"call": frozendict.__call__, "user": Factory}.get(wrapper, dict)
        compiled = torch.compile(fn, backend="eager")
        for _ in range(2):
            key = "".join(["partial", "key"])
            _, actual = compiled(torch.ones(1), partial(target, **{key: 1}))
            self.assertIs(actual, key)

    @parametrize("factory", ["direct", "call", "partial", "wrapped", "dict"])
    def test_duplicate_proxy_keyword(self, factory):
        make = {
            "dict": dict,
            "direct": frozendict,
            "call": frozendict.__call__,
            "partial": partial(frozendict),
            "wrapped": partial(frozendict).__call__,
        }[factory]

        def fn(x, d):
            try:
                return make(a=x + 1, **d.keys().mapping)["a"]
            except TypeError:
                return x - 1

        x = torch.ones(1)
        mapping = frozendict if make is dict else dict
        self.assert_fallback(fn, x, mapping(a=x))

    @parametrize(
        "factory",
        [
            list,
            tuple,
            subtest(lambda keys: {key: [] for key in keys}, name="dict"),
            subtest(lambda keys: dict.fromkeys(keys).keys(), name="keys_view"),
            subtest(lambda keys: frozendict.fromkeys(keys), name="frozendict"),
        ],
        name_fn=lambda factory: factory.__name__,
    )
    def test_fromkeys(self, factory):
        def fn(x, keys):
            d = frozendict.fromkeys(keys, x + 1)
            bound_fromkeys = d.fromkeys
            return d, bound_fromkeys(d.keys())

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for duplicate, frames in ((True, 1), (True, 1), (False, 2)):
            key = "".join(["first", "key"])
            last = "".join(["first", "key"]) if duplicate else "other"
            keys = factory([key, 3, last])
            x = torch.randn(2)
            result, default = compiled(x, keys)
            for actual, expected in zip((result, default), fn(x, keys), strict=True):
                self.assert_frozen_items(actual, expected.items())
                self.assertIs(next(iter(actual)), key)
            self.assertIs(result[key], result[3])
            self.assertEqual(counter.frame_count, frames)

    def test_fromkeys_local_ordered_dict(self):
        def fn(x, key):
            return frozendict.fromkeys(OrderedDict([(key, 0)]), x + 1)

        key = "".join(["first", "key"])
        x = torch.ones(1)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x, key)
        self.assert_frozen_items(result, [(key, x + 1)])
        self.assertIs(next(iter(result)), key)

    def test_fromkeys_custom_iterable(self):
        class Keys:
            def __init__(self):
                self.calls = []

            @property
            def __class__(self):
                self.calls.append("class")
                return type(self)

            def __iter__(self):
                self.calls.append("iter")
                return iter(["a"])

        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x, keys):
            return frozendict.fromkeys(keys, x + 1)

        x = torch.ones(1)
        for _ in range(2):
            keys = Keys()
            self.assert_frozen_items(fn(x, keys), [("a", x + 1)])
            self.assertEqual(keys.calls, ["iter"])
        self.assertEqual(counter.frame_count, 0)
        self.assert_frozen_items(fn(x, ["b"]), [("b", x + 1)])
        self.assertEqual(counter.frame_count, 1)

    def test_fromkeys_view_type(self):
        counter = CompileCounter()

        @torch.compile(backend=counter)
        def fn(x, view):
            return x + 1, frozendict.fromkeys(view, 1)

        d = {"a": "b"}
        x = torch.ones(1)
        self.assert_frozen_items(fn(x, d.keys())[1], [("a", 1)])
        self.assertEqual(counter.frame_count, 1)
        for view in (d.values(), d.items()):
            self.assert_frozen_items(fn(x, view)[1], [(k, 1) for k in view])

    @parametrize("kind", ["class", "instance", "view"])
    def test_fromkeys_dict_callbacks(self, kind):
        calls = []

        class Meta(type):
            def __hash__(cls):
                calls.append("hash")
                return 17

        class Key(metaclass=Meta):
            def __hash__(self):
                calls.append("hash")
                return 42

            @property
            def __class__(self):
                raise AssertionError("unexpected __class__ lookup")

        def fn(x, d):
            try:
                return x + len(frozendict.fromkeys(d, x))
            except ValueError:
                return x - 1

        d = {Key if kind == "class" else Key(): 0}
        keys = d.keys() if kind == "view" else d
        x = torch.ones(1)
        calls.clear()
        expected = fn(x, keys)
        eager_calls = calls.copy()
        calls.clear()
        self.assertEqual(torch.compile(fn, backend="eager")(x, keys), expected)
        self.assertEqual(calls, eager_calls)

    def test_fromkeys_keys_owner(self):
        class Mapping(dict):
            @property
            def __class__(self):
                raise RuntimeError("unexpected owner inspection")

        def fn(x, keys):
            try:
                return x + len(frozendict.fromkeys(keys, x))
            except ValueError:
                return x - 1

        self.assert_fallback(fn, torch.ones(1), Mapping(a=1).keys())

    @parametrize("keys", [range(3), set(range(3)), deque(range(3))])
    def test_fromkeys_fallback_allows_child_compilation(self, keys):
        def child(x):
            return x.cos() + 3

        def fn(x, keys):
            return frozendict.fromkeys(keys), child(x)

        counter = CompileCounter()
        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend=counter)(x, keys), fn(x, keys))
        self.assertEqual(counter.frame_count, 1)
        self.assertEqual(counter.op_count, 2)

    def test_fromkeys_fallback(self):
        def fn(x, keys):
            return frozendict.fromkeys(keys, x + 1)

        x = torch.ones(1)
        latin = torch.compile(fn, backend="eager", fullgraph=True)(x, "\xffa\xff")
        self.assert_frozen_items(latin, [("\xff", x + 1), ("a", x + 1)])
        compiled = torch.compile(fn, backend="eager")
        # Non-Latin-1 characters are allocated afresh on each iteration.
        first = compiled(x, "\u0100")
        second = compiled(x, "\u0100")
        self.assertIsNot(next(iter(first)), next(iter(second)))
        self.assert_fallback(fn, x, [("tuple",)])
        keys = iter(["b", "a", "b"])
        actual = compiled(x, keys)
        self.assert_frozen_items(actual, [("b", x + 1), ("a", x + 1)])
        self.assertEqual(list(keys), [])

    def test_views(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            d = frozendict(a=x + 1)
            keys, items = d.keys(), d.items()
            return d, keys, d.values(), items, "a" in keys, ("a", d["a"]) in items

        x = torch.randn(2)
        d, keys, values, items, has_key, has_item = fn(x)
        self.assertIs(has_key, True)
        self.assertIs(has_item, True)
        self.assertEqual(list(keys), ["a"])
        self.assertIs(next(iter(values)), d["a"])
        self.assertIs(next(iter(items))[1], d["a"])
        self.assertIs(keys.mapping["a"], d["a"])
        self.assertEqual(d["a"], x + 1)

    @parametrize("view", [None, "items", "values"])
    def test_repr_digit_limit(self, view):
        self.addCleanup(sys.set_int_max_str_digits, sys.get_int_max_str_digits())
        threshold = sys.int_info.str_digits_check_threshold

        def fn(x):
            try:
                d = frozendict(a=10**threshold)
                return x + 1, repr(d if view is None else getattr(d, view)())
            except ValueError:
                return x - 1, "too large"

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager")
        for limit in (threshold + 1, threshold):
            sys.set_int_max_str_digits(limit)
            self.assertEqual(compiled(x), fn(x))

    def test_member_reflected_comparison(self):
        class Probe:
            def __eq__(self, other):
                return other is None

        def fn(x, probe):
            d = frozendict(a=None)
            value = d["a"]
            return (
                x + 1,
                value in (probe,),
                [probe] == [value],
                ("a", probe) in d.items(),
            )

        args = torch.ones(1), Probe()
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(*args), fn(*args)
        )

    def test_items_contains_tensor(self):
        x = torch.ones(2)

        class Probe:
            def __eq__(self, other):
                return x == other

        def fn(d, value):
            return x + 1, ("a", value) in d.items()

        d = frozendict(a=x)
        fullgraph = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertIs(fullgraph(d, x)[1], True)
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "tensor comparison"):
            fullgraph(d, x.clone())
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "tensor comparison"):
            torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)(
                frozendict(a=1), Probe()
            )

        compiled = torch.compile(fn, backend="eager")
        self.assertIs(compiled(frozendict(a=torch.ones(1)), torch.zeros(1))[1], False)
        for mapping, probe in ((d, x.clone()), (frozendict(a=1), Probe())):
            with self.assertRaisesRegex(RuntimeError, "Tensor .* is ambiguous"):
                compiled(mapping, probe)

    def test_items_contains_global_tensor(self):
        global _frozen_mapping
        x, y = torch.ones(1), torch.zeros(1)
        _frozen_mapping = frozendict(a=x)
        self.addCleanup(globals().pop, "_frozen_mapping")

        def fn(d, probe):
            pair = ("a", probe)
            return probe + 1, pair in _frozen_mapping.items(), pair in d.items()

        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(_frozen_mapping, x)[1:], (True, True))
        self.assertEqual(compiled(_frozen_mapping, y)[1:], (False, False))
        self.assertEqual(compiled(frozendict(a=y), x)[1:], (True, False))

    @parametrize("lazy", [False, True])
    def test_items_contains_preexisting_alias(self, lazy):
        global _frozen_tensor
        _frozen_tensor = torch.ones(1)
        self.addCleanup(globals().pop, "_frozen_tensor")

        def fn(x, d):
            items = d.items() if lazy else None
            if x.shape != _frozen_tensor.shape:
                return x
            if items is not None:
                return x + (("a", _frozen_tensor) in items)
            return x + (("a", x) in frozendict(a=_frozen_tensor).items())

        compiled = torch.compile(fn, backend="eager")
        for x in (_frozen_tensor, torch.zeros(1)):
            d = frozendict(a=x)
            self.assertEqual(compiled(x, d), fn(x, d))

    @parametrize_mapping_type
    def test_lazy_member_alias(self, mapping_type):
        global _frozen_tensor
        _frozen_tensor = torch.ones(1)
        self.addCleanup(globals().pop, "_frozen_tensor")

        def fn(x, d):
            if x.shape != d["a"].shape:
                return x
            return x + (frozendict(d)["a"] is _frozen_tensor)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for x in (_frozen_tensor, torch.zeros(1)):
            d = mapping_type(a=x)
            self.assertEqual(compiled(x, d), fn(x, d))

    @parametrize(
        "entries",
        [
            "assign",
            "setdefault",
            "init",
            "init_items",
            subtest(lambda d: d, name="direct"),
            subtest(lambda d: d.items(), name="items"),
            subtest(lambda d: d.keys().mapping, name="proxy"),
            subtest(lambda d: iter(d.items()), name="iterator"),
            subtest(lambda d: list(d.items()), name="list"),
            subtest(lambda d: zip(d, d.values()), name="zip"),
            subtest(lambda d: zip(d, [d[123456]]), name="keys"),
        ],
    )
    def test_update_retained_key_identity(self, entries):
        def fn(dst, src, probe):
            if entries == "assign":
                dst[next(iter(src))] = src[123456]
            elif entries == "setdefault":
                dst.setdefault(next(iter(src)), src[123456])
            elif entries == "init":
                dst.__init__(src)
            elif entries == "init_items":
                dst.__init__(src.items())
            else:
                dst.update(entries(src))
            first = next(iter(dst))
            return src[123456] + (first is probe), first

        src = frozendict({123456: torch.ones(1)})
        compiled = torch.compile(fn, backend="eager")
        for shared in (False, True):
            key = int("123456")
            probe = key if shared else int("123456")
            dst = {key: 0}
            value, first = compiled(dst, src, probe)
            self.assertEqual(value, src[key] + shared)
            self.assertIs(first, key)
            self.assertIs(next(iter(dst)), key)
            self.assertIs(dst[key], 0 if entries == "setdefault" else src[key])

    @parametrize(
        "entries",
        [
            subtest(lambda d: {next(iter(d)): d[123456]}, name="literal"),
            subtest(lambda d: dict(zip(d, [d[123456]])), name="zip"),
            subtest(dict, name="dict"),
            subtest(lambda d: dict(d.items()), name="items"),
            subtest(lambda d: {} | d, name="union"),
            subtest(lambda d: {**d}, name="unpack"),
        ],
    )
    def test_update_materialized_keys(self, entries):
        def fn(dst, src):
            dst.update(entries(src))
            return dst[123456] + 1, next(iter(dst))

        src = frozendict({123456: torch.ones(1)})
        compiled = torch.compile(fn, backend="eager")
        for _ in range(2):
            key = int("123456")
            dst = {key: 0}
            value, first = compiled(dst, src)
            self.assertEqual(value, src[key] + 1)
            self.assertIs(first, key)
            self.assertIs(next(iter(dst)), key)
            self.assertIs(dst[key], src[key])

    def test_member_reflected_tensor(self):
        class Probe:
            def __eq__(self, other):
                return torch.ones(2) == other

        def fn(x, probe):
            try:
                return x + 1, probe in [frozendict(a=1)["a"]]
            except RuntimeError:
                return x - 1, False

        self.assert_fallback(fn, torch.ones(1), Probe())

    def test_nan_slice_hashed_before_construction(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, member, probe):
            keys = {slice(slice(probe))}
            keys.add(slice(slice(frozendict(a=member)["a"])))
            return x + len(keys)

        x, member = torch.ones(1), float("nan")
        self.assertEqual(fn(x, member, float("nan")), x + 2)
        self.assertEqual(fn(x, member, member), x + 1)

    @parametrize("wrapped", [False, True])
    def test_nan_lookup_miss_then_hit(self, wrapped):
        def fn(x, d, key):
            if wrapped:
                return x + {(key,): 5}.get((d["a"],), 0)
            return x + {key: 5}.get(d["a"], 0)

        x, d = torch.ones(1), frozendict(a=float("nan"))
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for key in (float("nan"), d["a"]):
            self.assertEqual(compiled(x, d, key), fn(x, d, key))

    @parametrize("in_slice", [False, True])
    def test_nan_member_hash(self, in_slice):
        def fn(x, d):
            value = d["a"]
            return x + 1, hash(slice(value) if in_slice else value)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for value in (float("nan"), float("nan")):
            d = frozendict(a=value)
            self.assertEqual(compiled(x, d), fn(x, d))

    @parametrize(
        "check",
        [
            subtest(lambda d, v: (d["a"],) == (v,), name="tuple_eq"),
            subtest(lambda d, v: v in [d["a"]], name="contains"),
            subtest(lambda d, v: Box(v) in [Box(d["a"])], name="namedtuple"),
            subtest(lambda d, v: [d["a"], v].index(v), name="index"),
            subtest(lambda d, v: [d["a"]].count(v), name="count"),
            subtest(lambda d, v: [v] in [[d["a"]]], name="nested_contains"),
            subtest(lambda d, v: [[d["a"]], [v]].index([v]), name="nested_index"),
            subtest(lambda d, v: [[d["a"]]].count([v]), name="nested_count"),
            subtest(lambda d, v: [{"k": d["a"]}].count({"k": v}), name="dict_count"),
            subtest(lambda d, v: {"k": v} in [{"k": d["a"]}], name="dict_contains"),
            subtest(lambda d, v: len({slice(v), slice(d["a"])}), name="slices"),
            subtest(lambda d, v: d["a"] in {v}, name="set_contains"),
            subtest(lambda d, v: len({v, d["a"]}), name="set_size"),
            subtest(lambda d, v: len({v: 0, d["a"]: 1}), name="dict_size"),
            subtest(lambda d, v: [{d["a"]}].count({v}), name="set_count"),
            subtest(lambda d, v: [{d["a"]}, {v}].index({v}), name="set_index"),
            subtest(
                lambda d, v: frozenset([v]) in [frozenset([d["a"]])],
                name="frozenset_contains",
            ),
            subtest(lambda d, v: ("a", v) in d.items(), name="items_contains"),
            subtest(lambda d, v: v in list(d.values()), name="values_contains"),
            subtest(lambda d, v: [*d.values(), v].index(v), name="values_index"),
            subtest(
                lambda d, v: [*d.items(), ("a", v)].index(("a", v)), name="items_index"
            ),
            subtest(
                lambda d, v: [*d.items(), ("a", v)].count(("a", v)), name="items_count"
            ),
            subtest(
                lambda d, v: tuple(d.values()) == tuple(frozendict(a=v).values()),
                name="values_eq",
            ),
        ],
    )
    def test_nan_identity(self, check):
        def fn(x, d, value):
            return x + check(d, value)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        a, b = float("nan"), float("nan")
        x = torch.ones(1)
        for stored, probe in ((a, a), (a, b), (b, a), (b, b)):
            d = frozendict(a=stored)
            self.assertEqual(compiled(x, d, probe), fn(x, d, probe))
        self.assertEqual(counter.frame_count, 4)

    def test_constant_result(self):
        x, nan = torch.ones(1), float("nan")
        mapping = frozendict(t=x, n=nan)

        @torch._dynamo.assume_constant_result
        def get_mapping():
            return mapping

        def fn(t, probe, other):
            d = get_mapping()
            return t + d["t"], ("n", probe) in d.items(), d is other

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        for t, probe in ((x, nan), (x, float("nan")), (torch.zeros(1), nan)):
            self.assertEqual(compiled(t, probe, mapping), fn(t, probe, mapping))
        self.assertEqual(counter.frame_count, 3)

        # A distinct mapping can trigger eager fallback. Exercise it last.
        other = frozendict(t=x, n=nan)
        self.assertEqual(compiled(x, nan, other), fn(x, nan, other))

    @parametrize_mapping_type
    @parametrize("compare_key", [False, True])
    def test_scalar_identity(self, mapping_type, compare_key):
        def fn(x, mapping, other):
            d = frozendict(mapping)
            if compare_key:
                return x + (next(iter(d)) is other)
            return x + (d[other] is not other)

        compiled = torch.compile(fn, backend="eager")
        for shared in (False, True):
            key = "".join(["equal", "key"])
            other = key if shared else "".join(["equal", "key"])
            args = (torch.ones(1), mapping_type({key: key}), other)
            self.assertEqual(compiled(*args), fn(*args))

    def test_dynamic_scalar_identity(self):
        def fn(x, d, value):
            return x + (d["a"] is value)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, dynamic=True)
        x = torch.ones(1)
        for value in (123456, 1.5):
            other = type(value)(str(value))
            self.assertIsNot(value, other)
            d = frozendict(a=value)
            for probe in (value, other):
                self.assertEqual(compiled(x, d, probe), fn(x, d, probe))
        self.assertEqual(counter.frame_count, 0)

    @parametrize("fromkeys", [False, True])
    def test_interned_key_identity(self, fromkeys):
        @torch.compile(backend="eager")
        def fn(x, s):
            if fromkeys:
                return x + 1, frozendict.fromkeys([s + ""], x)
            return x + 1, frozendict([(s + "", x)])

        key = sys.intern("firstkey")
        other = key.encode().decode()
        self.assertIsNot(key, other)
        for name in (key, other):
            _, result = fn(torch.ones(1), name)
            self.assertIs(next(iter(result)), name)

    def test_computed_value_identity(self):
        @torch.compile(backend="eager")
        def fn(x, s):
            return x + 1, frozendict(a=float(s))

        x = torch.ones(1)
        a, b = (fn(x, "nan")[1] for _ in range(2))
        self.assertIsNot(a["a"], b["a"])
        self.assertFalse(a == b)

    @parametrize("fromkeys", [False, True])
    def test_folded_key_identity(self, fromkeys):
        @torch.compile(backend="eager")
        def fn(x, s):
            if fromkeys:
                return x + 1, next(iter(frozendict.fromkeys(list(s))))
            return x + 1, next(iter(frozendict([(s[0], x)])))

        x = torch.ones(1)
        self.assertIsNot(fn(x, chr(256))[1], fn(x, chr(256))[1])

    def test_literal_key_identity(self):
        def fn(x, key):
            return x + (next(iter(frozendict(dynamic_key=x))) is key)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager")
        for key in ("".join(["dynamic", "_key"]), "dynamic_key"):
            self.assertEqual(compiled(x, key), fn(x, key))

    def test_realized_value_identity(self):
        def fn(x, value, probe):
            return x + len(value) + (frozendict(a=value)["a"] is probe)

        x, value = torch.ones(1), bytes([1, 2])
        compiled = torch.compile(fn, backend="eager")
        for probe in (bytes([1, 2]), value):
            self.assertEqual(compiled(x, value, probe), fn(x, value, probe))

    @parametrize("tensor_is_key", [True, False])
    def test_tensor_key_collision(self, tensor_is_key):
        x, y = torch.ones(2, 1, dtype=torch.int64).unbind()
        # Only y matches the integer key in both hash and value.
        key = hash(y)
        y.fill_(key)

        def fn(t):
            if tensor_is_key:
                return t + (key in frozendict({t: 1}))
            return t + (t in frozendict({key: 1}))

        compiled = torch.compile(fn, backend="eager")
        for t in (x, y, x):
            self.assertEqual(compiled(t), fn(t))

    def test_custom_key_not_rehashed(self):
        class Key:
            calls = 0

            def __hash__(self):
                self.calls += 1
                return 1

        x, key = torch.ones(1), Key()
        mapping = frozendict({key: 1})
        keys = frozenset([key])
        key.calls = 0
        self.assert_fallback(lambda x, d: x + len(d), x, mapping)
        self.assertEqual(key.calls, 0)

        for fn in (
            lambda d, k: (d["a"] + 1, d.__eq__(k)),
            lambda d, k: (d["a"] + 1, d.__or__(k)),
            lambda d, k: (d["a"] + 1, d.__ror__(k)),
        ):
            counter = CompileCounter()
            result = torch.compile(fn, backend=counter)(frozendict(a=x), keys)
            self.assertEqual(result, (x + 1, NotImplemented))
            self.assertEqual(key.calls, 0)
            self.assertEqual(counter.frame_count, 0)

        def order(d, k):
            try:
                return d["a"] + 1, d < k
            except TypeError:
                return d["a"] + 2

        result = torch.compile(order, backend="eager")(frozendict(a=x), keys)
        self.assertEqual(result, x + 2)
        self.assertEqual(key.calls, 0)

        # Reject an unsupported iterable and an unsupported element independently.
        for arg in (keys, [keys]):
            self.assert_fallback(lambda x, k: x + len(frozendict.fromkeys(k)), x, arg)
            self.assertEqual(key.calls, 0)

    def test_mutable_alias(self):
        def fn(x, d):
            d["a"].append(2)
            return x + len(d["b"])

        compiled = torch.compile(fn, backend="eager")
        x = torch.ones(1)
        for shared in (False, True):
            a = []
            d = frozendict(a=a, b=a if shared else [])
            self.assertEqual(compiled(x, d), x + int(shared))
            self.assertEqual(a, [2])

    def test_equality(self):
        def fn(x, d, other):
            comparisons = d.__eq__(other), other.__eq__(d), d != other
            return x + 1, comparisons, d.__eq__(None) is NotImplemented

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(2)
        d = frozendict(a=x, b=2)
        for other in ({"b": 2, "a": x}, {"b": 3, "a": x}, frozendict(a=x, c=2), d):
            self.assertEqual(compiled(x, d, other), fn(x, d, other))

        nan = float("nan")
        d = frozendict(a=nan)
        for value in (nan, float("nan")):
            other = {"a": value}
            self.assertEqual(compiled(x, d, other), fn(x, d, other))

        with self.assertRaisesRegex(RuntimeError, "must match the size") as error:
            torch.compile(fn, backend="eager")(x, frozendict(a=x), {"a": torch.ones(3)})
        self.assertIs(type(error.exception), RuntimeError)

    def test_hash_and_repr(self):
        def fn(x, d):
            nested = frozendict(child=d)
            return x + 1, hash(nested), repr(nested), d.__hash__(), d.__repr__()

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for items in ({}, {"a": 2, 1: "b"}, {1: "b", "a": 2}, {1: "b", "a": 3}):
            d = frozendict(items)
            self.assertEqual(compiled(x, d), fn(x, d))

    def test_hash_shared_children(self):
        def fn(x):
            d = frozendict(v=1)
            for _ in range(3):
                d = frozendict(a=d, b=d)
            return x + 1, hash(d)

        x = torch.ones(1)
        tracker = torch._dynamo.variables.FrozenDictVariable
        with unittest.mock.patch.object(
            tracker,
            "_literal_snapshot",
            autospec=True,
            side_effect=tracker._literal_snapshot,
        ) as snapshot:
            result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(result, fn(x))
        self.assertGreater(snapshot.call_count, 0)
        self.assertLessEqual(snapshot.call_count, 4)

    def test_repr_signed_zero(self):
        def fn(x, d):
            return x + 1, repr(d)

        compiled = torch.compile(fn, backend="eager")
        x = torch.ones(1)
        for value in (1.0, -0.0, 0.0):
            d = frozendict(v=value)
            self.assertEqual(compiled(x, d), fn(x, d))

    def test_hash_aot_unsupported(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return x + hash(frozendict(a=1)) % 17

        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "frozendict hash"):
            fn.aot_compile(((torch.ones(1),), {}))

    @parametrize_mapping_type
    def test_union(self, mapping_type):
        def fn(d, other):
            unions = d | other, other | d, d.__or__(other), d.__ror__(other)
            return d["a"] + 1, d.copy(), unions

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        d = frozendict(a=torch.ones(2), b=2)
        for keys in ("bc", "cb"):
            other = mapping_type.fromkeys(keys, torch.randn(2))
            result, copy, unions = compiled(d, other)
            _, _, expected_unions = fn(d, other)
            self.assertEqual(result, d["a"] + 1)
            self.assertIs(copy, d)
            for actual, expected in zip(unions, expected_unions, strict=True):
                self.assertIs(type(actual), type(expected))
                self.assertEqual(list(actual.items()), list(expected.items()))
                self.assertIs(actual["c"], other["c"])

    @parametrize("op", ["union", "union_copy", "update_copy"])
    def test_merge_key_sources(self, op):
        def fn(x, d):
            if op == "update_copy":
                result = d.copy()
                result.update(frozendict(extra=x))
            else:
                result = frozendict() | (d.copy() if op == "union_copy" else d)
            return x + result[next(iter(result))], tuple(result)

        compiled = torch.compile(fn, backend="eager", fullgraph=op == "union")
        x = torch.ones(1)
        for reverse in (False, True, True):
            key = int("123456")
            d = {"b": x + 4, key: x} if reverse else {key: x, "b": x + 4}
            value, keys = compiled(x, d)
            self.assertEqual((value, keys), fn(x, d))
            for actual, expected in zip(keys[: len(d)], d, strict=True):
                self.assertIs(actual, expected)

    def test_empty_union(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(d):
            return d["a"] + 1, d | {}, frozendict() | d, dict.__ror__({}, d)

        d = frozendict(a=torch.ones(2))
        _, left, right, fresh = fn(d)
        self.assertIs(left, d)
        self.assertIs(right, d)
        self.assertIsNot(fresh, d)
        self.assertIs(type(fresh), frozendict)
        self.assertIs(fresh["a"], d["a"])

    def test_union_fallback(self):
        d = frozendict(a=torch.ones(2))
        self.assert_fallback(lambda d: (d["a"] + 1, d | {("b",): 1}), d)

    @parametrize(
        "mapping_type", [OrderedDict, defaultdict], name_fn=lambda cls: cls.__name__
    )
    @parametrize("method", ["__or__", "__ror__"], name_fn=lambda name: name.strip("_"))
    def test_union_subclass_fallback(self, mapping_type, method):
        def fn(d, other):
            return d["a"] + 1, getattr(other, method)(d)

        self.assert_fallback(fn, frozendict(a=torch.ones(2)), mapping_type())

    @parametrize(
        "entries",
        [
            subtest(lambda d: d, name="direct"),
            subtest(lambda d: d.items(), name="items"),
            subtest(lambda d: d.keys().mapping, name="proxy"),
            subtest(None, name="inplace_union"),
        ],
    )
    def test_dict_update(self, entries):
        def fn(dst, src):
            if entries is None:
                dst |= src
                result = None
            else:
                result = dst.update(entries(src), extra=src[123456] + 1)
            # Iterating dst here would mask a missing writeback order guard.
            return result, dst[123456] + 1

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.randn(2)
        src = frozendict({123456: x, "b": 2, "extra": 0})
        for reverse, frames in ((False, 1), (False, 1), (True, 2), (True, 2)):
            key = int("123456")
            dst = {"keep": 1, key: 0} if reverse else {key: 0, "keep": 1}
            expected = [*dst, "b", "extra"]
            result, value = compiled(dst, src)
            self.assertIsNone(result)
            keys = list(dst)
            self.assertEqual(keys, expected)
            self.assertIs(keys[expected.index(key)], key)
            self.assertEqual(value, x + 1)
            self.assertIs(dst[key], x)
            self.assertEqual(dst["extra"], 0 if entries is None else x + 1)
            self.assertEqual(src["extra"], 0)
            self.assertEqual(counter.frame_count, frames)

    class FrozenSet(frozenset):
        pass

    @parametrize(
        "snapshot",
        [
            subtest(tuple, name="iteration"),
            subtest(lambda d: d.copy(), name="copy"),
            subtest(lambda d: d | {}, name="union"),
            subtest(lambda d: frozendict(d), name="freeze"),
            subtest(dict.fromkeys, name="fromkeys"),
            subtest(lambda d: [*d], name="unpack"),
            subtest(FrozenSet, name="subclass"),
        ],
    )
    def test_update_after_snapshot(self, snapshot):
        @torch.compile(backend="eager")
        def fn(dst, src):
            before = snapshot(dst)
            dst.update(src)
            return dst[123456] + 1, next(iter(before)), next(iter(dst))

        src = frozendict({123456: torch.ones(1)})
        for _ in range(2):
            key = int("123456")
            value, before, after = fn({key: 0}, src)
            self.assertEqual(value, src[key] + 1)
            self.assertIs(before, after)
            self.assertIs(after, key)

    def test_update_expanded_keywords(self):
        @torch.compile(backend="eager")
        def fn(dst, src, kwargs):
            dst.update(src, **kwargs)
            return dst["a"] + 1

        x = torch.ones(1)
        for _ in range(2):
            key = "".join(["dynamic", "key"])
            dst = {}
            self.assertEqual(fn(dst, frozendict(a=x), {key: x}), x + 1)
            self.assertIs(list(dst)[-1], key)

    def test_unpack_update(self):
        def fn(x, dst, src):
            return x + 1, {**dst, **src}

        compiled = torch.compile(fn, backend="eager")
        for _ in range(2):
            key = int("123456")
            _, result = compiled(torch.ones(1), {key: 1}, frozendict({123456: 2}))
            self.assertIs(next(iter(result)), key)
            self.assertEqual(result[key], 2)

    @parametrize(
        "op",
        [
            hash,
            repr,
            set,
            frozenset,
            subtest(lambda d: tuple(reversed(d)), name="reversed"),
            subtest(lambda d: type(reversed(d.keys())), name="reversed_keys"),
        ],
        name_fn=lambda op: op.__name__,
    )
    def test_unsupported_operations(self, op):
        d = frozendict(a=torch.ones(2), b=2)
        self.assert_fallback(lambda x, d: (x + 1, op(d)), torch.ones(1), d)

    def test_subclass_fallback(self):
        class Mapping(frozendict):
            def __getitem__(self, key):
                return 7

        self.assert_fallback(lambda x, d: x + d["x"], torch.ones(1), Mapping(x=1))

    def test_pytree(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(tree):
            return pytree.tree_map(torch.neg, tree)

        x = torch.randn(3)
        result = fn(frozendict(b=x, a=x + 1))
        self.assert_frozen_items(result, [("b", -x), ("a", -(x + 1))])

    def test_tree_map_with_path(self):
        def fn(x):
            return pytree.tree_map_with_path(
                lambda path, value: x + len(path), [frozendict(a=x)]
            )

        self.assert_fallback(fn, torch.ones(1))

    @unittest.skipUnless(pytree._cxx_pytree_dynamo_traceable, "requires optree")
    def test_cxx_pytree(self):
        import torch.utils._cxx_pytree as cxx_pytree

        def fn(x):
            d = frozendict(b=x + 1, a=x + 2)
            return cxx_pytree.tree_leaves(d), cxx_pytree.tree_flatten(d)[0]

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))


if __name__ == "__main__":
    torch._dynamo.test_case.run_tests()
