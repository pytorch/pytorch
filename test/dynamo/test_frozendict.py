# Owner(s): ["module: dynamo"]

import operator
import types
import unittest
from collections import defaultdict, OrderedDict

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

    def assert_fallback(self, fn, *args, reason=None):
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported frozendict operation"
        ) as error:
            torch.compile(fn, backend="eager", fullgraph=True)(*args)
        if reason is not None:
            self.assertIn(f"Developer debug context: {reason}", str(error.exception))
        result = torch.compile(fn, backend="eager")(*args)
        self.assertEqual(result, fn(*args))
        return result

    def test_autograd_function(self):
        class Scale(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, d):
                return x * d["w"]

            @staticmethod
            def backward(ctx, grad):
                return grad, None

        def fn(x, w):
            return Scale.apply(x, frozendict(w=w))

        w = torch.randn(3, requires_grad=True)
        x = torch.ones(3)
        result = torch.compile(fn, backend="eager")(x, w)
        self.assertEqual(result, fn(x, w))
        self.assertFalse(result.requires_grad)
        with self.assertRaisesRegex(RuntimeError, "does not require grad"):
            result.sum().backward()
        self.assertIsNone(w.grad)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "autograd.Function.apply with frozendict input",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x, w)

    def test_tensor_membership(self):
        def fn(tensor, probe):
            d = frozendict(a=tensor)
            try:
                return probe + 1, probe in (d["a"],)
            except RuntimeError:
                return probe - 1, False

        x = torch.ones(2)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        for probe in (x, x.clone()):
            result, found = compiled(x, probe)
            expected, present = fn(x, probe)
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

    @parametrize("two_locals", [False, True])
    def test_member_global_alias(self, two_locals):
        global _frozen_tensor
        _frozen_tensor = torch.ones(1)
        self.addCleanup(globals().pop, "_frozen_tensor")

        def fn(x, y=None):
            if two_locals:
                # Realize x before the lazy member y resolves to the same tracker.
                return x + 1, frozendict(a=y)["a"] is _frozen_tensor
            return x + (frozendict(a=x)["a"] is _frozen_tensor)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for x in (_frozen_tensor, _frozen_tensor.clone()):
            args = (x, x) if two_locals else (x,)
            self.assertEqual(compiled(*args), fn(*args))
        self.assertEqual(counter.frame_count, 2)

    @parametrize(
        "mapping_type",
        [dict, OrderedDict, defaultdict],
        name_fn=lambda cls: cls.__name__,
    )
    @parametrize("method", ["__eq__", "__or__"], name_fn=lambda name: name.strip("_"))
    def test_direct_dict_dunder(self, mapping_type, method):
        def fn(x):
            # Direct calls cannot fall back to the reflected operator.
            return x + 1, getattr(mapping_type(), method)(frozendict(a=x))

        x = torch.ones(1)
        result = torch.compile(fn, backend="eager")(x)
        expected = fn(x)
        self.assertIs(type(result[1]), type(expected[1]))
        self.assertEqual(result, expected)

    def test_construction_and_reads(self):
        def fn(x):
            d = frozendict(a=x + 1, b=x)
            lookups = d["a"] + d.get("b"), d.get("missing", x), d.get("missing")
            membership = "a" in d, "missing" in d
            return d, lookups, membership, len(d), bool(frozendict())

        x = torch.randn(3)
        result, *reads = torch.compile(fn, backend="eager", fullgraph=True)(x)
        expected, *expected_reads = fn(x)
        self.assert_frozen_items(result, expected.items())
        self.assertIs(result["b"], x)
        self.assertEqual(reads, expected_reads)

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
        def fn(x):
            d = frozendict()
            target = type(d) if on_type else d
            try:
                target.update(a=x)
            except AttributeError as e:
                return x + 1, e.name, e.obj is target

        x = torch.randn(2)
        self.assertEqual(fn(x), (x + 1, "update", True))

    def test_dict_fromkeys_frozen_result(self):
        class Mapping(dict):
            def __new__(cls, data=None):
                return frozendict() if data is None else frozendict(data)

        def fn(x):
            try:
                return Mapping.fromkeys(["b", "a", "b"], x + 1)
            except (TypeError, NotImplementedError):
                return None

        result = self.assert_fallback(
            fn, torch.ones(1), reason="frozen dict.fromkeys result"
        )
        self.assertIs(type(result), frozendict)
        self.assertEqual(list(result), ["b", "a"])
        self.assertIs(result["b"], result["a"])

    def test_returned_partial_keyword_identity(self):
        def fn(x, kwargs):
            return x + 1, partial(frozendict, **kwargs)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager")
        for _ in range(2):
            key = "".join(["runtime", "_key"])
            value, make = compiled(x, {key: x})
            self.assertEqual(value, x + 1)
            self.assertIs(next(iter(make.keywords)), key)
            self.assertIs(make.keywords[key], x)

    def test_partial_call_override(self):
        class Factory(partial):
            def __call__(self):
                return frozendict(a=torch.tensor(7))

        self.assert_fallback(
            lambda x, make: x + len(make()),
            torch.ones(1),
            Factory(frozendict),
            reason="partial of frozendict",
        )

    def test_partial_unbound_method(self):
        def fn(x, get):
            try:
                return x + get(frozendict(a=x))
            except TypeError:
                return x - 1

        get = partial(frozendict.get, Placeholder, "a")
        self.assert_fallback(fn, torch.ones(1), get, reason="partial of frozendict")

    @parametrize("via_partial", [False, True])
    def test_unrelated_keywords(self, via_partial):
        def fn(x, cfg):
            norm = torch.nn.functional.layer_norm
            if via_partial:
                y = partial(norm, weight=cfg["weight"])(x, (3,))
            else:
                y = norm(x, (3,), **cfg)
            return frozendict(weight=y)["weight"] + 1

        args = torch.randn(3), {"weight": torch.randn(3)}
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(*args), fn(*args))

    def test_inlined_literal_keywords(self):
        def make(y):
            return frozendict(a=y)

        def fn(x):
            return make(x + 1)["a"] + 1

        x = torch.ones(1)
        counter = CompileCounter()
        self.assertEqual(torch.compile(fn, backend=counter, fullgraph=True)(x), fn(x))
        self.assertEqual(counter.frame_count, 1)

    def test_inlined_expanded_keywords(self):
        def make(d):
            return frozendict(**d)

        def fn(x, d):
            return x + 1, make(d)

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter)
        for _ in range(2):
            key = "".join(["runtime", "_key"])
            value, result = compiled(x, {key: x})
            self.assertEqual(value, x + 1)
            self.assertIs(next(iter(result)), key)
            self.assertIs(result[key], x)
        self.assertEqual(counter.frame_count, 0)

    def test_expanded_proxy_keyword_fallback(self):
        def fn(x, d):
            return frozendict(a=x + 1, **d.keys().mapping)

        x = torch.ones(1)
        result = self.assert_fallback(
            fn, x, dict(b=x), reason="keyword names without a runtime key source"
        )
        self.assertIs(result["b"], x)
        with self.assertRaisesRegex(
            TypeError, "multiple values for keyword argument 'a'"
        ):
            torch.compile(fn, backend="eager")(x, dict(a=x))

    @parametrize(
        "op,reason",
        [
            subtest((hash, "hash"), name="hash"),
            subtest((repr, "repr"), name="repr"),
            subtest((set, "iteration"), name="set"),
            subtest((frozenset, "iteration"), name="frozenset"),
            subtest((lambda d: tuple(reversed(d)), "__reversed__"), name="reversed"),
        ],
    )
    def test_unsupported_operations(self, op, reason):
        self.assert_fallback(
            lambda x: (x + 1, op(frozendict(a=x))), torch.ones(1), reason=reason
        )

    def test_input_fallback(self):
        x = torch.ones(1)
        self.assert_fallback(
            lambda x, d: x + d["a"], x, frozendict(a=x), reason="frozendict input"
        )


if __name__ == "__main__":
    torch._dynamo.test_case.run_tests()
