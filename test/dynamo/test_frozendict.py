# Owner(s): ["module: dynamo"]

import unittest

import torch
import torch._dynamo.test_case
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

    def test_tensor_membership(self):
        def fn(d, probe):
            try:
                return probe + 1, probe in (d["a"],)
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

    def test_snapshot_guards(self):
        def fn(d):
            value = d.__getitem__("x") + d.__len__()
            return d, value, d.get("b"), d.__contains__("b"), list(d.__iter__())

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for keys in ("x", "xb", "xb", "bx", "xc", "x"):
            mapping = frozendict((key, torch.randn(2)) for key in keys)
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

    def test_key_identity(self):
        def fn(d):
            return d[123456] + 1, next(iter(d)), tuple(d), d

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            key = int("123456")
            x = torch.ones(1)
            result, first, keys, d = compiled(frozendict({key: x}))
            self.assertEqual(result, x + 1)
            self.assertIs(keys[0], key)
            self.assertIs(first, key)
            self.assertIs(next(iter(d)), key)
        self.assertEqual(counter.frame_count, 1)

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

    def test_lazy_member_alias(self):
        global _frozen_tensor
        _frozen_tensor = torch.ones(1)
        self.addCleanup(globals().pop, "_frozen_tensor")

        def fn(x, d):
            if x.shape != d["a"].shape:
                return x
            return x + (d["a"] is _frozen_tensor)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for x in (_frozen_tensor, torch.zeros(1)):
            d = frozendict(a=x)
            self.assertEqual(compiled(x, d), fn(x, d))

    @parametrize("assign", [False, True])
    def test_update_retained_key_identity(self, assign):
        def fn(dst, src, probe):
            if assign:
                dst[next(iter(src))] = src[123456]
            else:
                dst.update(zip(src, [src[123456]]))
            first = next(iter(dst))
            return dst[123456] + (first is probe), first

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
            self.assertIs(dst[key], src[key])

    @parametrize(
        "entries",
        [
            subtest(lambda d: {next(iter(d)): d[123456]}, name="literal"),
            subtest(lambda d: dict(zip(d, [d[123456]])), name="zip"),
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
            subtest(lambda d, v: [d["a"], v].index(v), name="index"),
            subtest(lambda d, v: [d["a"]].count(v), name="count"),
            subtest(lambda d, v: [v] in [[d["a"]]], name="nested_contains"),
            subtest(lambda d, v: [[d["a"]], [v]].index([v]), name="nested_index"),
            subtest(lambda d, v: [[d["a"]]].count([v]), name="nested_count"),
            subtest(lambda d, v: d["a"] in {v}, name="set_contains"),
            subtest(lambda d, v: len({v, d["a"]}), name="set_size"),
            subtest(lambda d, v: len({v: 0, d["a"]: 1}), name="dict_size"),
            subtest(lambda d, v: [{d["a"]}].count({v}), name="set_count"),
            subtest(lambda d, v: [{d["a"]}, {v}].index({v}), name="set_index"),
            subtest(
                lambda d, v: frozenset([v]) in [frozenset([d["a"]])],
                name="frozenset_contains",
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

    @parametrize("compare_key", [False, True])
    def test_scalar_identity(self, compare_key):
        def fn(x, d, other):
            if compare_key:
                return x + (next(iter(d)) is other)
            return x + (d[other] is not other)

        compiled = torch.compile(fn, backend="eager")
        for shared in (False, True):
            key = "".join(["equal", "key"])
            other = key if shared else "".join(["equal", "key"])
            args = (torch.ones(1), frozendict({key: key}), other)
            self.assertEqual(compiled(*args), fn(*args))

    def test_dynamic_scalar_identity(self):
        def fn(x, d, value):
            return x + (d["a"] is value)

        compiled = torch.compile(fn, backend="eager", dynamic=True)
        for value in (123456, 1.5):
            args = torch.ones(1), frozendict(a=value), value
            self.assertEqual(compiled(*args), fn(*args))

    def test_custom_key_not_rehashed(self):
        class Key:
            calls = 0

            def __hash__(self):
                self.calls += 1
                return 1

        x, key = torch.ones(1), Key()
        mapping = frozendict({key: 1})
        key.calls = 0
        self.assert_fallback(lambda x, d: x + len(d), x, mapping)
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

    @parametrize(
        "op",
        [
            hash,
            repr,
            set,
            frozenset,
            subtest(lambda d: tuple(reversed(d)), name="reversed"),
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


if __name__ == "__main__":
    torch._dynamo.test_case.run_tests()
