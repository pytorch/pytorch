# Owner(s): ["module: dynamo"]

import operator
import sys
import types
import unittest
from collections import defaultdict, deque, namedtuple, OrderedDict

import torch
import torch._dynamo.test_case
import torch.utils._pytree as pytree
from torch._dynamo._has_tensor_in_frame import has_tensor_in_frame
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

    def assert_unsupported(self, fn, *args, reason):
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported frozendict operation"
        ) as error:
            torch.compile(fn, backend="eager", fullgraph=True)(*args)
        if reason is not None:
            self.assertIn(f"Developer debug context: {reason}", str(error.exception))

    def assert_fallback(self, fn, *args, reason=None):
        self.assert_unsupported(fn, *args, reason=reason)
        result = torch.compile(fn, backend="eager")(*args)
        self.assertEqual(result, fn(*args))
        return result

    @parametrize("local", [True, False])
    def test_autograd_function(self, local):
        class Scale(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, d):
                return x * d["w"]

            @staticmethod
            def backward(ctx, grad):
                return grad, None

        def fn(x, arg):
            return Scale.apply(x, frozendict(w=arg) if local else arg)

        w = torch.randn(3, requires_grad=True)
        arg = w if local else frozendict(w=w)
        result = self.assert_fallback(
            fn,
            torch.ones(3),
            arg,
            reason="autograd.Function.apply with frozendict input",
        )
        self.assertFalse(result.requires_grad)
        with self.assertRaisesRegex(RuntimeError, "does not require grad"):
            result.sum().backward()
        self.assertIsNone(w.grad)

    def test_autograd_function_batched_jvp(self):
        class Scale(torch.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(x, d):
                return x * d["w"]

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def jvp(ctx, dx, dd):
                return torch.zeros_like(dx)

        def fn(x, d):
            return Scale.apply(x, d)

        x, w = torch.ones(3), torch.randn(2, 3)

        def run(f):
            batched = torch.vmap(lambda row: f(x, frozendict(w=row)))
            return torch.func.jvp(batched, (w,), (torch.ones_like(w),))

        expected = run(fn)
        self.assertEqual(expected[1], torch.zeros_like(w))
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            r"autograd\.Function\.apply with frozendict input",
        ):
            run(torch.compile(fn, backend="eager", fullgraph=True))
        self.assertEqual(run(torch.compile(fn, backend="eager")), expected)

    def test_partial_bound_get(self):
        def fn(x, get):
            try:
                return x + get("a")
            except TypeError:
                return x - 1

        x = torch.ones(1)
        self.assert_fallback(
            fn,
            x,
            partial(frozendict(a=x).get, Placeholder, 0),
            reason="partial of frozendict method",
        )
        get = partial(frozendict.get, frozendict(a=x), Placeholder, 0)
        self.assert_fallback(fn, x, get, reason="partial of frozendict descriptor")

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

    @parametrize_mapping_type
    @parametrize(
        "values",
        [
            subtest(lambda d: (d["a"],), name="read"),
            subtest(lambda d: tuple(d.values()), name="tuple"),
            subtest(lambda d: list(d.values()), name="list"),
        ],
    )
    def test_tensor_membership(self, mapping_type, values):
        def fn(d, probe):
            d = frozendict(d)
            try:
                return probe + 1, probe in values(d)
            except RuntimeError:
                return probe - 1, False

        x = torch.ones(2)
        d = mapping_type(a=x)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        for probe in (x, x.clone()):
            result, found = compiled(d, probe)
            expected, present = fn(d, probe)
            self.assertEqual(result, expected)
            self.assertIs(found, present)
            if probe is x:
                self.assertEqual(counter.frame_count, 1)

    @parametrize("op", [min, max], name_fn=lambda op: op.__name__)
    def test_tensor_min_max(self, op):
        def fn(x, y):
            d = frozendict(a=x, b=y)
            try:
                return op(d["a"], d["b"]) + 1
            except RuntimeError:
                return x - 1

        self.assert_fallback(
            fn, torch.ones(2), torch.zeros(2), reason="frozendict tensor comparison"
        )

    def test_proxy_method(self):
        def fn(x):
            try:
                types.MappingProxyType(frozendict(a=x)).get("a", default=0)
            except TypeError as e:
                return x + 1, e.args

        self.assert_fallback(fn, torch.ones(1), reason="frozendict proxy method")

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

    @parametrize_mapping_type
    def test_explicit_call(self, mapping_type):
        def fn(d):
            d = frozendict(d)
            result = frozendict.__call__(d)
            return result["x"] + 1, result, result is d

        d = mapping_type(x=torch.ones(1))
        _, result, same = self.assert_fallback(fn, d, reason="frozendict.__call__")
        self.assertFalse(same)
        self.assertIsNot(result, d)

    def test_reconstruct_after_builtin_rebind(self):
        make = frozendict
        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(x):
            return make(a=x + 1)

        x = torch.ones(1)
        self.assertIs(type(fn(x)), make)
        with (
            unittest.mock.patch("builtins.frozendict", dict),
            unittest.mock.patch.dict(globals(), frozendict=dict),
        ):
            result = fn(x)
        self.assert_frozen_items(result, [("a", x + 1)])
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
    def test_tensor_in_frame_guards_only_used_members(self):
        def fn(d):
            return d["x"] + 1

        counter = CompileCounter()
        x = torch.ones(1)
        failures = []
        with torch._dynamo.optimize(
            counter, nopython=True, dynamic=False, guard_fail_fn=failures.append
        ):
            for unused in ([1, 2], [], 2, 3):
                self.assertEqual(fn(frozendict(x=x, unused=unused)), x + 1)
                self.assertEqual(counter.frame_count, 1)
            changed = fn(frozendict(x=x.double(), unused=3))
        self.assertEqual(changed.dtype, torch.double)
        self.assertEqual(changed, x.double() + 1)
        self.assertEqual(counter.frame_count, 2)
        self.assertEqual(len(failures), 1)
        self.assertRegex(failures[0].reason, r"frozendict_items.*dtype")

    def test_return_input_with_unused_metadata(self):
        def fn(d):
            return d["x"] + 1, d

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for unused in ([1], (2, 3), torch.float32, torch.device("cpu"), {}):
            d = frozendict(x=torch.randn(2), cfg=unused)
            result, returned = compiled(d)
            self.assertEqual(result, d["x"] + 1)
            self.assertIs(returned, d)
        self.assertEqual(counter.frame_count, 1)

    def test_input_key_type(self):
        def fn(x, d):
            return x + (1 in d)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, frozendict({1: x})), x + 1)
        self.assertEqual(compiled(x, frozendict({2: x})), x)
        other = frozendict({True: x})
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "frozendict input key"
        ):
            compiled(x, other)
        self.assertEqual(torch.compile(fn, backend="eager")(x, other), x + 1)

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

        def preflight(d):
            return has_tensor_in_frame(sys._getframe())

        d = frozendict(unused=Unused(), x=torch.ones(1))
        self.assertTrue(preflight(d))
        self.assert_fallback(fn, d, reason="frozendict value")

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

        self.assert_fallback(
            fn, torch.ones(1), reason="id() on a constant frozendict result"
        )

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
        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(x, d):
            return x + 1, list(d), frozendict(d)

        x = torch.ones(1)
        fn(x, dict.fromkeys(range(10000, 10008), x))
        d = dict.fromkeys(range(10000, 10008), x)
        utils = torch._dynamo.utils
        with unittest.mock.patch.object(
            utils, "dict_key_list", wraps=utils.dict_key_list
        ) as snapshot:
            _, keys, result = fn(x, d)
        self.assertEqual(counter.frame_count, 1)
        snapshot.assert_called_once()
        for alias, actual, expected in zip(keys, result, d, strict=True):
            self.assertIs(alias, actual)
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

    @parametrize_mapping_type
    def test_extremal_key_identity(self, mapping_type):
        def fn(x, d):
            fd = frozendict(d)
            return x + 1, min(fd), max(fd)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            low, high = int("123456"), int("654321")
            x = torch.ones(1)
            value, first, last = compiled(x, mapping_type({high: x, low: x}))
            self.assertEqual(value, x + 1)
            self.assertIs(first, low)
            self.assertIs(last, high)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("wrap", [iter, list], name_fn=lambda f: f.__name__)
    @parametrize("inplace", [False, True])
    @parametrize_mapping_type
    def test_intersection_key_identity(self, mapping_type, wrap, inplace):
        def fn(x, d, probe):
            keys = wrap(frozendict(d))
            result = {probe}
            if inplace:
                result.intersection_update(keys)
            else:
                result = result.intersection(keys)
            return x + 1, next(iter(result))

        key, probe = int("123456"), int("123456")
        self.assertIsNot(key, probe)
        x = torch.ones(1)
        _, result = self.assert_fallback(
            fn, x, mapping_type({key: x}), probe, reason="set operation on a frozendict"
        )
        self.assertIs(result, key)

    def test_unrelated_set_union(self):
        def fn(x, y):
            d = frozendict(a=x, b=1000, c=None)
            return d["a"] + len({x}.union([y])) + len({1000}.union([2]))

        x, y = torch.ones(1), torch.zeros(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, y), fn(x, y)
        )

    def test_set_union_ignores_dict_values(self):
        def fn(x, d):
            fd = frozendict(d)
            return x * fd["a"] + len({"b"}.union(d))

        x, d = torch.ones(1), {"a": 2}
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, d), fn(x, d)
        )

    def test_unrelated_intersection(self):
        def fn(x):
            d = frozendict(a=x)
            try:
                item = next(iter({1}.intersection([True, []])))
                return d["a"] + (item is True)
            except TypeError:
                return x - 1

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("op", [min, max], name_fn=lambda op: op.__name__)
    def test_lazy_extreme(self, op):
        def fn(x, values, probe):
            best = op(frozendict(values)["a"], probe)
            return x + (best in [probe]), best

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x, a, b = torch.ones(1), float("nan"), float("nan")
        for value, probe in ((a, b), (a, a), (b, a)):
            args = (x, {"a": value}, probe)
            result, best = compiled(*args)
            self.assertEqual(result, fn(*args)[0])
            self.assertIs(best, value)

    @parametrize("value", [123456, 1.25, "some text"])
    def test_member_conversion(self, value):
        def fn(x, d):
            v = frozendict(d)["a"]
            return x + 1, type(v)(v)

        compiled = torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)
        for _ in range(2):
            current = type(value)(str(value).encode().decode())
            _, result = compiled(torch.ones(1), {"a": current})
            self.assertIs(result, current)

    def test_scalar_read(self):
        def fn(x, d):
            return x + frozendict(d)["a"]

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=False)
        x = torch.ones(1)
        for v, frames in ((1, 1), (2, 2), (2, 2)):
            self.assertEqual(compiled(x, {"a": v}), x + v)
            self.assertEqual(counter.frame_count, frames)

    def test_mapping_fallback(self):
        def fn(x, d):
            if type(d) is dict:
                d["a"] = x
            return x + 1, frozendict(d)

        x = torch.ones(1)
        self.assert_fallback(fn, x, {}, reason="modified dictionary")
        self.assert_fallback(
            fn, x, OrderedDict(a=x), reason="cannot snapshot keys of this mapping"
        )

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
    @parametrize_mapping_type
    def test_update_missing(self, mapping_type, on_type):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x, d):
            d = frozendict(d)
            target = type(d) if on_type else d
            try:
                target.update(a=x)
            except AttributeError as e:
                return x + 1, e.name, e.obj is target

        x = torch.randn(2)
        self.assertEqual(fn(x, mapping_type()), (x + 1, "update", True))

    def test_dict_fromkeys_frozen_result(self):
        class Mapping(dict):
            def __new__(cls, data=(("seed", 0),)):
                return frozendict(data)

        def fn(x):
            try:
                return Mapping.fromkeys(["b", "a", "b"], x + 1)
            except (TypeError, NotImplementedError):
                return None

        result = self.assert_fallback(
            fn, torch.ones(1), reason="frozen dict.fromkeys result"
        )
        self.assertIs(type(result), frozendict)
        self.assertEqual(list(result), ["seed", "b", "a"])
        self.assertIs(result["b"], result["a"])

    def test_custom_pairs_fallback(self):
        class Pairs:
            @property
            def __class__(self):
                raise AssertionError("unexpected __class__ lookup")

            def __iter__(self):
                return iter([("a", 3)])

        class Context:
            def __enter__(self):
                pass

            def __exit__(self, *args):
                pass

        def fn(x, pairs):
            with Context():
                return x + frozendict(pairs)["a"]

        self.assert_fallback(fn, torch.ones(1), Pairs(), reason="frozendict iterable")

    def test_nested_input_callbacks(self):
        class Pair(tuple):
            __slots__ = ()

            @property
            def __class__(self):
                raise AssertionError("unexpected __class__ lookup")

        def fn(x, arg):
            return x + len(frozendict(arg))

        x, pair = torch.ones(1), Pair(("a", 1))
        self.assert_fallback(fn, x, [pair], reason="frozendict pair")
        self.assert_fallback(fn, x, {pair: 1}, reason="frozendict key")

        class Key(Pair):
            def __iter__(self):
                return super().__iter__()

        self.assert_fallback(fn, x, {Key(pair): 1}.keys(), reason="frozendict iterable")
        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x, reversed([Key(pair)])), x + 1)

    @parametrize(
        "factory",
        [
            reversed,
            subtest(lambda seq: dict.fromkeys(seq).keys(), name="keys"),
            subtest(lambda seq: iter(dict.fromkeys(seq)), name="dict_iter"),
            subtest(lambda seq: enumerate([1]), name="enumerate"),
            subtest(lambda seq: zip("a", [1]), name="zip"),
            subtest(lambda seq: map(tuple, seq), name="map"),
            subtest(lambda seq: (item for item in seq), name="generator"),
        ],
    )
    def test_constructor_fallback_allows_child_compilation(self, factory):
        def child(x):
            return x.cos() + 3

        def fn(x, pairs):
            return x + 1, frozendict(pairs), child(x)

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        pairs = [("a", 1)]
        for _ in range(2):
            self.assertEqual(compiled(x, factory(pairs)), fn(x, factory(pairs)))
        self.assertEqual(counter.frame_count, 1)
        self.assertEqual(counter.op_count, 2)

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
        self.assert_fallback(
            fn,
            torch.ones(1),
            make,
            reason="partial subclass wrapping frozendict"
            if target == "constructor"
            else "partial of frozendict method",
        )

    def test_partial_unbound_method(self):
        def fn(x, get):
            try:
                return x + get(frozendict(a=x))
            except TypeError:
                return x - 1

        get = partial(frozendict.get, Placeholder, "a")
        self.assert_fallback(
            fn, torch.ones(1), get, reason="partial of frozendict descriptor"
        )

    def test_fromkeys_partial_placeholder(self):
        def fn(x, make):
            try:
                return x + make(["a"])["a"]
            except TypeError:
                return x - 1

        make = partial(frozendict.fromkeys, Placeholder, 1)
        self.assert_fallback(
            fn, torch.ones(1), make, reason="partial of frozendict method"
        )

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
        reason = (
            "partial of frozendict method"
            if wrapper == "call"
            else "computed frozendict member"
        )
        for _ in range(2):
            key = "".join(["partial", "key"])
            make = partial(target, **{key: 1})
            _, actual = self.assert_fallback(fn, torch.ones(1), make, reason=reason)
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
        reason = (
            "expanding frozendict entries"
            if make is dict
            else "keyword names without a runtime key source"
        )
        self.assert_fallback(fn, x, mapping(a=x), reason=reason)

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

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            key = "".join(["first", "key"])
            result = compiled(x, key)
            self.assert_frozen_items(result, [(key, x + 1)])
            self.assertIs(next(iter(result)), key)
        self.assertEqual(counter.frame_count, 1)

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
        self.assertEqual(counter.frame_count, 1)

    @parametrize("kind", ["class", "instance", "view", "ordered_view"])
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
        if kind == "ordered_view":
            keys = OrderedDict(d).keys()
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

        self.assert_fallback(
            fn,
            torch.ones(1),
            Mapping(a=1).keys(),
            reason="frozendict.fromkeys iterable",
        )

    class PlainDict(dict):
        pass

    @parametrize(
        "factory",
        [
            set,
            frozenset,
            deque,
            iter,
            subtest(lambda seq: range(len(seq)), name="range"),
            subtest(lambda seq: dict(enumerate(seq)).values(), name="values"),
            subtest(OrderedDict.fromkeys, name="ordered_dict"),
            subtest(PlainDict.fromkeys, name="inherited"),
            subtest(
                lambda seq: dict.fromkeys([torch.float32, 1j, int, frozenset(seq)]),
                name="builtin_keys",
            ),
            subtest(lambda seq: {torch.float32: 1}.keys(), name="dtype_view"),
            subtest(
                lambda seq: OrderedDict.fromkeys(seq).values(), name="ordered_values"
            ),
            subtest(
                lambda seq: OrderedDict.fromkeys(seq).items(), name="ordered_items"
            ),
            subtest(lambda seq: iter(set(seq)), name="set_iter"),
            subtest(lambda seq: iter(dict.fromkeys(seq)), name="dict_iter"),
            subtest(lambda seq: iter("\xff"), name="latin1_iter"),
            subtest(lambda seq: {tuple(seq): 1}, name="tuple_key"),
            subtest(lambda seq: {tuple(seq): 1}.keys(), name="tuple_key_view"),
            subtest(lambda seq: OrderedDict.fromkeys(seq).keys(), name="ordered_keys"),
            bytes,
            subtest(lambda seq: iter("ab"), name="str_iter"),
        ],
        name_fn=lambda factory: factory.__name__,
    )
    def test_fromkeys_fallback_allows_child_compilation(self, factory):
        def child(x):
            return x.cos() + 3

        def fn(x, keys):
            return x + 1, frozendict.fromkeys(keys), child(x)

        counter = CompileCounter()
        x = torch.ones(1)
        compiled = torch.compile(fn, backend=counter)
        for _ in range(2):
            self.assertEqual(compiled(x, factory([0, 1])), fn(x, factory([0, 1])))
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
        self.assert_fallback(fn, x, [("tuple",)], reason="frozendict key")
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

        def fn(x, d):
            try:
                return x + 1, repr(d if view is None else getattr(d, view)())
            except ValueError:
                return x - 1, "too large"

        x, d = torch.ones(1), frozendict(a=10**threshold)
        reason = (
            "frozendict view repr" if view else "frozendict repr with large integers"
        )
        for limit in (threshold + 1, threshold):
            sys.set_int_max_str_digits(limit)
            self.assert_fallback(fn, x, d, reason=reason)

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

    def test_items_contains_symbolic_value(self):
        class Probe:
            def __eq__(self, other):
                return other == 3

        def fn(x, probe):
            return x + (("a", probe) in frozendict(a=x.shape[0]).items())

        args = torch.ones(3), Probe()
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "symbolic value comparison"
        ):
            torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)(*args)
        compiled = torch.compile(fn, backend="eager", dynamic=True)
        self.assertEqual(compiled(*args), fn(*args))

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

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            self.assertEqual(compiled(_frozen_mapping, x)[1:], (True, True))
        fallback = torch.compile(fn, backend=counter)
        for d, probe in ((_frozen_mapping, y), (frozendict(a=y), x)):
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "frozendict tensor comparison"
            ):
                compiled(d, probe)
            self.assertEqual(fallback(d, probe), fn(d, probe))
        self.assertEqual(counter.frame_count, 1)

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

        for x in (_frozen_tensor, torch.zeros(1)):
            reason = (
                "frozendict with an unguarded tensor alias"
                if x is _frozen_tensor
                else "frozendict tensor comparison"
            )
            self.assert_fallback(fn, x, frozendict(a=x), reason=reason)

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

    @parametrize_mapping_type
    @parametrize(
        "entries",
        [
            "assign",
            "setdefault",
            "init",
            "init_items",
            "direct",
            "items",
            "proxy",
            subtest(lambda d: iter(d.items()), name="iterator"),
            subtest(lambda d: list(d.items()), name="list"),
            subtest(lambda d: zip(d, d.values()), name="zip"),
            subtest(lambda d: zip(d, [d[123456]]), name="keys"),
        ],
    )
    def test_update_retained_key_identity(self, mapping_type, entries):
        def fn(dst, src, probe):
            src = frozendict(src)
            if entries == "assign":
                dst[next(iter(src))] = src[123456]
            elif entries == "setdefault":
                dst.setdefault(next(iter(src)), src[123456])
            elif entries == "init":
                dst.__init__(src)
            elif entries == "init_items":
                dst.__init__(src.items())
            elif entries == "direct":
                dst.update(src)
            elif entries == "items":
                dst.update(src.items())
            elif entries == "proxy":
                dst.update(src.keys().mapping)
            else:
                dst.update(entries(src))
            first = next(iter(dst))
            return src[123456] + (first is probe), first

        src = mapping_type({123456: torch.ones(1)})
        reason = {
            "assign": "dict assignment from a frozen key",
            "setdefault": "dict.setdefault with a frozen key",
            "direct": "scalar identity",
            "items": "scalar identity",
            "proxy": "scalar identity",
        }.get(entries, "dict merge from frozen keys")
        self.assert_unsupported(fn, {123456: 0}, src, 123456, reason=reason)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        for shared in (False, True):
            key = int("123456")
            probe = key if shared else int("123456")
            dst = {key: 0}
            value, first = compiled(dst, src, probe)
            self.assertEqual(value, src[key] + shared)
            self.assertIs(first, key)
            self.assertIs(next(iter(dst)), key)
            self.assertIs(dst[key], 0 if entries == "setdefault" else src[key])
        self.assertEqual(counter.frame_count, 0)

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
    @parametrize_mapping_type
    def test_update_materialized_keys(self, mapping_type, entries):
        def fn(dst, src):
            src = frozendict(src)
            dst.update(entries(src))
            return dst[123456] + 1, next(iter(dst))

        src = mapping_type({123456: torch.ones(1)})
        self.assert_unsupported(
            fn, {123456: 0}, src, reason="dict merge from frozen keys"
        )
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        for _ in range(2):
            key = int("123456")
            dst = {key: 0}
            value, first = compiled(dst, src)
            self.assertEqual(value, src[key] + 1)
            self.assertIs(first, key)
            self.assertIs(next(iter(dst)), key)
            self.assertIs(dst[key], src[key])
        self.assertEqual(counter.frame_count, 0)

    @parametrize(
        "entries",
        [
            dict,
            subtest(lambda d: list(d.items()), name="list"),
            subtest(lambda d: zip(d, d.values()), name="zip"),
        ],
    )
    def test_update_empty_destination(self, entries):
        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(dst, src):
            dst.update(entries(src))
            return dst[123456] + 1

        for _ in range(2):
            key = int("123456")
            dst, src = {}, frozendict({key: torch.ones(1), "b": 2})
            self.assertEqual(fn(dst, src), src[key] + 1)
            self.assertEqual(list(dst), [key, "b"])
            self.assertIs(next(iter(dst)), key)
            self.assertIs(dst[key], src[key])
        self.assertEqual(counter.frame_count, 1)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "dict merge from frozen keys"
        ):
            fn({int("123456"): 0}, src)

    def test_init_after_unrelated_frozendict(self):
        counter = CompileCounter()

        @torch.compile(backend=counter, fullgraph=True)
        def fn(x, dst):
            frozen = frozendict({"a": x})
            dst.__init__({"a": 1})
            return frozen["a"] + 1

        x = torch.ones(1)
        for initial in ({}, {"z": 2}):
            for _ in range(2):
                dst = initial.copy()
                self.assertEqual(fn(x, dst), x + 1)
                self.assertEqual(dst, {**initial, "a": 1})
        self.assertEqual(counter.frame_count, 2)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "dict merge from frozen keys"
        ):
            fn(x, dst)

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

    def test_unrelated_nan_hash_reuses_graph(self):
        def fn(x, a, b):
            before = a in {0.0, 1.0}
            d = frozendict(a=x)
            return d["a"] + before + (slice(b) in {slice(0), slice(1)})

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for _ in range(3):
            self.assertEqual(compiled(x, float("nan"), float("nan")), x)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("mixed", [False, True])
    def test_nan_probe_around_member_hash(self, mixed):
        def fn(x, d, probe):
            before = probe in {1.0, "other"}
            size = len({frozendict(d)["a"]})
            after = probe in {1.0, "other"} if mixed else probe in {1.0, 2.0}
            return x + size + before + after

        x, d = torch.ones(1), {"a": float("nan")}
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for probe in [float("nan") for _ in range(3)]:
            self.assertEqual(compiled(x, d, probe), x + 1)
        self.assertEqual(counter.frame_count, 1)

    def test_nan_return_reuses_graph(self):
        def fn(x, v):
            return x + 1, frozendict(a=v)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for v in (float("nan"), float("nan")):
            _, d = compiled(torch.ones(1), v)
            self.assertIs(d["a"], v)
        self.assertEqual(counter.frame_count, 1)

    def test_nan_search_reuses_list(self):
        def fn(x, items, v):
            probe = frozendict(a=v)["a"]
            return x + items.count(probe) + items.index(probe)

        v = float("nan")
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for items in ([v], [v]):
            self.assertEqual(compiled(x, items, v), x + 1)
        self.assertEqual(counter.frame_count, 1)

    def test_nan_ordered_dict_pop(self):
        def fn(x, d, key):
            mapping = OrderedDict()
            mapping.update({key: 5})
            return x + mapping.pop(frozendict(d)["a"], 0)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x, d = torch.ones(1), {"a": float("nan")}
        for key, frames in ((float("nan"), 1), (d["a"], 2), (d["a"], 2)):
            self.assertEqual(compiled(x, d, key), fn(x, d, key))
            self.assertEqual(counter.frame_count, frames)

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
    @parametrize_mapping_type
    def test_nan_lookup_miss_then_hit(self, mapping_type, wrapped):
        def fn(x, d, key):
            d = frozendict(d)
            if wrapped:
                return x + {(key,): 5}.get((d["a"],), 0)
            return x + {key: 5}.get(d["a"], 0)

        x, d = torch.ones(1), mapping_type(a=float("nan"))
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for key in (float("nan"), d["a"]):
            self.assertEqual(compiled(x, d, key), fn(x, d, key))

    @parametrize("in_slice", [False, True])
    @parametrize_mapping_type
    def test_nan_member_hash(self, mapping_type, in_slice):
        def fn(x, d):
            value = frozendict(d)["a"]
            return x + 1, hash(slice(value) if in_slice else value)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for value in (float("nan"), float("nan")):
            d = mapping_type(a=value)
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
            subtest(
                lambda d, v: len({slice(Box(v)), slice(Box(d["a"]))}),
                name="boxed_slices",
            ),
            subtest(lambda d, v: d["a"] in {v}, name="set_contains"),
            subtest(lambda d, v: v in frozenset([d["a"], "other"]), name="mixed_set"),
            subtest(lambda d, v: len({d["a"], v}), name="member_first"),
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
    @parametrize_mapping_type
    def test_nan_identity(self, mapping_type, check):
        def fn(x, d, value):
            return x + check(frozendict(d), value)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        a, b = float("nan"), float("nan")
        x = torch.ones(1)
        for stored, probe in ((a, a), (a, b), (b, a), (b, b), (a, a)):
            d = mapping_type(a=stored)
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

        # A distinct mapping falls back instead of reusing the alias.
        other = frozendict(t=x, n=nan)
        self.assertEqual(compiled(x, nan, other), fn(x, nan, other))
        self.assertEqual(counter.frame_count, 3)

    @parametrize_mapping_type
    @parametrize("compare_key", [False, True])
    def test_scalar_identity(self, mapping_type, compare_key):
        def fn(x, mapping, other):
            d = frozendict(mapping)
            if compare_key:
                return x + (next(iter(d)) is other)
            return x + (d[other] is not other)

        for shared in (False, True):
            key = "".join(["equal", "key"])
            other = key if shared else "".join(["equal", "key"])
            args = (torch.ones(1), mapping_type({key: key}), other)
            self.assert_fallback(fn, *args, reason="scalar identity")

    @parametrize_mapping_type
    def test_dynamic_scalar_identity(self, mapping_type):
        def fn(x, d, value):
            return x + (frozendict(d)["a"] is value)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, dynamic=True)
        x = torch.ones(1)
        for value in (123456, 1.5):
            other = type(value)(str(value))
            self.assertIsNot(value, other)
            d = mapping_type(a=value)
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "scalar identity"
            ):
                torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)(
                    x, d, other
                )
            for probe in (value, other):
                self.assertEqual(compiled(x, d, probe), fn(x, d, probe))
        self.assertEqual(counter.frame_count, 0)

    @parametrize("fromkeys", [False, True])
    def test_interned_key_identity(self, fromkeys):
        def fn(x, s):
            if fromkeys:
                return x + 1, frozendict.fromkeys([s + ""], x)
            return x + 1, frozendict([(s + "", x)])

        key = sys.intern("firstkey")
        other = key.encode().decode()
        self.assertIsNot(key, other)
        for name in (key, other):
            _, result = self.assert_fallback(
                fn, torch.ones(1), name, reason="computed frozendict member"
            )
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
        def fn(x, s):
            if fromkeys:
                return x + 1, next(iter(frozendict.fromkeys(list(s))))
            return x + 1, next(iter(frozendict([(s[0], x)])))

        x = torch.ones(1)
        first, second = (
            self.assert_fallback(fn, x, chr(256), reason="computed frozendict member")
            for _ in range(2)
        )
        self.assertIsNot(first[1], second[1])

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
        self.assert_fallback(
            lambda x, d: x + len(d), x, mapping, reason="frozendict input key"
        )
        self.assertEqual(key.calls, 0)

        for fn in (
            lambda d, k: (d["a"] + 1, d.__eq__(k)),
            lambda d, k: (d["a"] + 1, d.__or__(k)),
            lambda d, k: (d["a"] + 1, d.__ror__(k)),
        ):
            d = frozendict(a=x)
            self.assert_unsupported(
                fn, d, keys, reason="frozendict operation with a set"
            )
            counter = CompileCounter()
            result = torch.compile(fn, backend=counter)(d, keys)
            self.assertEqual(counter.frame_count, 0)
            self.assertEqual(result, (x + 1, NotImplemented))
            self.assertEqual(key.calls, 0)

        def order(d, k):
            try:
                return d["a"] + 1, d < k
            except TypeError:
                return d["a"] + 2

        result = torch.compile(order, backend="eager")(frozendict(a=x), keys)
        self.assertEqual(result, x + 2)
        self.assertEqual(key.calls, 0)

        for arg, reason in (
            (keys, "frozendict.fromkeys iterable"),
            ([keys], "frozendict key"),
        ):
            self.assert_fallback(
                lambda x, k: x + len(frozendict.fromkeys(k)), x, arg, reason=reason
            )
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
            self.assert_unsupported(
                fn, x, d, reason="unsupported frozendict input value"
            )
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

        args = x, frozendict(a=x), {"a": torch.ones(3)}
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "frozendict tensor comparison"
        ):
            compiled(*args)
        with self.assertRaisesRegex(RuntimeError, "must match the size") as error:
            torch.compile(fn, backend="eager")(*args)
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

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for value in (-0.0, 0.0, -0.0):
            d = frozendict(v=value)
            self.assertEqual(compiled(x, d), fn(x, d))
        self.assertEqual(counter.frame_count, 2)

    def test_hash_aot_unsupported(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(x):
            return x + hash(frozendict(a=1)) % 17

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "process-dependent frozendict hash"
        ):
            fn.aot_compile(((torch.ones(1),), {}))

    @parametrize_mapping_type
    def test_union(self, mapping_type):
        def fn(d, other):
            unions = d | other, other | d, d.__or__(other), d.__ror__(other)
            return d["a"] + 1, d.copy(), list(other), unions

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for reverse, frames in ((False, 1), (False, 1), (True, 2)):
            left, right = int("123456"), int("123456")
            self.assertIsNot(left, right)
            d = frozendict({"a": torch.ones(2), left: 2})
            keys = ("c", right) if reverse else (right, "c")
            other = mapping_type({key: torch.randn(2) for key in keys})
            result, copy, aliases, unions = compiled(d, other)
            _, _, _, expected_unions = fn(d, other)
            self.assertEqual(result, d["a"] + 1)
            self.assertIs(copy, d)
            for alias, key in zip(aliases, other, strict=True):
                self.assertIs(alias, key)
            for actual, expected in zip(unions, expected_unions, strict=True):
                self.assertIs(type(actual), type(expected))
                self.assertEqual(list(actual.items()), list(expected.items()))
                # Equal keys retain the left object and the right value.
                for key, ref in zip(actual, expected, strict=True):
                    self.assertIs(key, ref)
                    self.assertIs(actual[key], expected[ref])
            self.assertEqual(counter.frame_count, frames)

    @parametrize("op", ["union", "union_copy", "update_copy"])
    def test_merge_key_sources(self, op):
        def fn(x, d):
            if op == "update_copy":
                result = d.copy()
                result.update(frozendict(extra=x))
            else:
                result = frozendict() | (d.copy() if op == "union_copy" else d)
            return x + result[next(iter(result))], tuple(result)

        x = torch.ones(1)
        if op != "union":
            reason = (
                "dict.update cannot recover local key identities"
                if op == "update_copy"
                else "frozendict union cannot recover local key identities"
            )
            self.assert_unsupported(fn, x, {123456: x}, reason=reason)
        compiled = torch.compile(fn, backend="eager", fullgraph=op == "union")
        for reverse in (False, True, True):
            key = int("123456")
            d = {"b": x + 4, key: x} if reverse else {key: x, "b": x + 4}
            value, keys = compiled(x, d)
            self.assertEqual((value, keys), fn(x, d))
            for actual, expected in zip(keys[: len(d)], d, strict=True):
                self.assertIs(actual, expected)

    def test_empty_union(self):
        def fn(d):
            return d["a"] + 1, d | {}, frozendict() | d, dict.__ror__({}, d)

        d = frozendict(a=torch.ones(2))
        result = torch.compile(fn, backend="eager", fullgraph=True)(d)
        eager = fn(d)
        self.assertEqual(result, eager)
        for actual, expected in zip(result[1:], eager[1:], strict=True):
            self.assertIs(type(actual), type(expected))
            self.assertIs(actual is d, expected is d)
            self.assertIs(actual["a"], d["a"])

    def test_union_fallback(self):
        d = frozendict(a=torch.ones(2))

        def fn(d, other):
            return d["a"] + 1, d | other

        self.assert_fallback(fn, d, {("b",): 1}, reason="frozendict key")
        self.assert_fallback(
            lambda d: (d["a"] + 1, d | {"b": 1}),
            d,
            reason="frozendict union cannot recover local key identities",
        )

    @parametrize(
        "mapping_type", [OrderedDict, defaultdict], name_fn=lambda cls: cls.__name__
    )
    @parametrize("method", ["__or__", "__ror__"], name_fn=lambda name: name.strip("_"))
    def test_union_subclass_fallback(self, mapping_type, method):
        def fn(d, other):
            return d["a"] + 1, getattr(other, method)(d)

        d, other = frozendict(a=torch.ones(2)), mapping_type()
        self.assert_fallback(
            fn, d, other, reason=f"{mapping_type.__name__} union with frozendict"
        )
        self.assert_fallback(
            lambda d, other: (d["a"] + 1, getattr(d, method)(other)),
            d,
            other,
            reason="frozendict union with a dict subclass",
        )

    @parametrize(
        "mapping_type", [OrderedDict, defaultdict], name_fn=lambda cls: cls.__name__
    )
    def test_inplace_union_subclass(self, mapping_type):
        def fn(dst, src):
            dst |= src
            return dst, dst["a"] + 1

        dst, src = mapping_type(), frozendict(a=torch.ones(2))
        self.assert_unsupported(fn, dst, src, reason="merging into a dict subclass")
        self.assertFalse(dst)
        counter = CompileCounter()
        result, value = torch.compile(fn, backend=counter)(dst, src)
        self.assertEqual(counter.frame_count, 0)
        self.assertIs(result, dst)
        self.assertIs(dst["a"], src["a"])
        self.assertEqual(value, src["a"] + 1)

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
            subtest(lambda d: d | defaultdict(int, b=1), name="defaultdict_union"),
            subtest(lambda d: frozendict(d), name="freeze"),
            subtest(dict.fromkeys, name="fromkeys"),
            subtest(lambda d: [*d], name="unpack"),
            subtest(FrozenSet, name="subclass"),
        ],
    )
    def test_update_after_snapshot(self, snapshot):
        def fn(dst, src):
            before = snapshot(dst)
            dst.update(src)
            return dst[123456] + 1, next(iter(before)), next(iter(dst))

        src = frozendict({123456: torch.ones(1)})
        compiled = torch.compile(fn, backend="eager")
        for _ in range(2):
            key = int("123456")
            value, before, after = compiled({key: 0}, src)
            self.assertEqual(value, src[key] + 1)
            self.assertIs(before, after)
            self.assertIs(after, key)
        self.assert_unsupported(
            fn,
            {123456: 0},
            src,
            reason="dict.update after copying keys or guarding their order",
        )

    def test_update_expanded_keywords(self):
        def fn(dst, src, kwargs):
            dst.update(src, **kwargs)
            return dst["a"] + 1

        x = torch.ones(1)
        src = frozendict(a=x)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "dict.update with expanded keywords"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)({}, src, {"b": x})
        compiled = torch.compile(fn, backend="eager")
        for _ in range(2):
            key = "".join(["dynamic", "key"])
            dst = {}
            self.assertEqual(compiled(dst, src, {key: x}), x + 1)
            self.assertIs(list(dst)[-1], key)

    @parametrize("unpack", [False, True])
    def test_unpack_update(self, unpack):
        def fn(x, dst, src):
            if unpack:
                return x + 1, {**dst, **src}
            result = dst.copy()
            result.update(src)
            return x + 1, result

        x, src = torch.ones(1), frozendict({123456: 2})
        reason = (
            "expanding frozendict entries"
            if unpack
            else "dict.update cannot recover local key identities"
        )
        for _ in range(2):
            key = int("123456")
            _, result = self.assert_fallback(fn, x, {key: 1}, src, reason=reason)
            self.assertIs(next(iter(result)), key)
            self.assertEqual(result[key], 2)

    @parametrize(
        "op,reason",
        [
            subtest((hash, "non-literal frozendict hash or repr"), name="hash"),
            subtest((repr, "non-literal frozendict hash or repr"), name="repr"),
            subtest((set, "set operation on a frozendict"), name="set"),
            subtest((frozenset, "set operation on a frozendict"), name="frozenset"),
            subtest((lambda d: tuple(reversed(d)), "__reversed__"), name="reversed"),
            subtest(
                (lambda d: type(reversed(d.keys())), "reversed frozendict view"),
                name="reversed_keys",
            ),
        ],
    )
    @parametrize_mapping_type
    def test_unsupported_operations(self, mapping_type, op, reason):
        d = mapping_type(a=torch.ones(2), b=2)
        self.assert_fallback(
            lambda x, d: (x + 1, op(frozendict(d))), torch.ones(1), d, reason=reason
        )

    def test_subclass_fallback(self):
        class Mapping(frozendict):
            def __getitem__(self, key):
                return 7

        self.assert_fallback(
            lambda x, d: x + d["x"],
            torch.ones(1),
            Mapping(x=1),
            reason="frozendict subclass",
        )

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

        self.assert_fallback(
            fn, torch.ones(1), reason="tree_map_with_path on frozendict"
        )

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
