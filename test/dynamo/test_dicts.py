# Owner(s): ["module: dynamo"]


import enum
import itertools
import operator
import sys
import types
import weakref
from collections import defaultdict, OrderedDict
from functools import partial
from typing import Any
from unittest.mock import patch

import torch
import torch._dynamo.side_effects
import torch._dynamo.test_case
import torch._dynamo.testing
import torch._functorch.config
import torch.nn
import torch.utils.checkpoint
from torch._dynamo.exc import UncapturedHigherOrderOpError, Unsupported
from torch._dynamo.testing import same
from torch.fx.experimental.proxy_tensor import _ModuleStackTracer
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class DictTests(torch._dynamo.test_case.TestCase):
    def test_keyword_expansion_preserves_mapping_protocol(self):
        class Mapping(dict):
            def __iter__(self):
                return super().__iter__()

            def keys(self):
                self.calls.append("keys")
                return ["a"]

            def __getitem__(self, key):
                self.calls.append(("getitem", key))
                return 2

        def target(x, a=0, b=0):
            return x + 10 * a + b

        def fn(x, mapping):
            return target(x, **mapping)

        x = torch.ones(1)
        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            mapping = Mapping(a=1, b=3)
            mapping.calls = []
            self.assertEqual(compiled(x, mapping), x + 20)
            self.assertEqual(mapping.calls, ["keys", ("getitem", "a")])
        self.assertEqual(counter.frame_count, 1)

    @parametrize("case", ["duplicate", "bound", "pending"])
    def test_keyword_mapping_exceptional_fallback(self, case):
        class Mapping(dict):
            def __iter__(self):
                return dict.__iter__(self)

            def keys(self):
                return (
                    ["b"]
                    if case == "pending"
                    else ["a", "a"]
                    if case == "duplicate"
                    else ["a"]
                )

            def __getitem__(self, key):
                self.calls += 1
                return 2

        def target(x, a=0, b=0):
            return x + 10 * a + b

        def fn(x, mapping):
            if case == "pending":
                type(mapping).__iter__ = dict.__iter__
            try:
                result = (
                    target(x, a=3, **mapping)
                    if case == "bound"
                    else target(x, **mapping)
                )
                return result, mapping.calls
            except TypeError:
                return x + 1, mapping.calls

        x, mapping = torch.ones(1), Mapping(a=1)
        mapping.calls = 0
        original_iter = Mapping.__iter__
        expected = fn(x, mapping)
        Mapping.__iter__, mapping.calls = original_iter, 0
        self.assertEqual(torch.compile(fn, backend="eager")(x, mapping), expected)
        torch._dynamo.reset()
        Mapping.__iter__, mapping.calls = original_iter, 0
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        if case == "pending":
            message = "iteration slot mutation"
            with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, message):
                compiled(x, mapping)
        else:
            self.assertEqual(compiled(x, mapping), expected)

    def test_keyword_mapping_duplicate_key_type_error(self):
        def target(**kwargs):
            return kwargs

        class C:
            def method(self, **kwargs):
                return kwargs

        x, first, second = torch.ones(1), {"a": 1}, {"a": 2}
        cases = {
            "two_mappings": lambda: target(**first, **second),
            "keyword_then_mapping": lambda: target(a=1, **second),
            "method": lambda: C().method(**first, **second),
            "builtin": lambda: dict(**first, **second),
            "torch_function": lambda: torch.add(x, 1, **first, **second),
            "non_str_key": lambda: target(**{1: 1}, **{1: 2}),
        }
        for name, case in cases.items():

            def fn(x, case=case):
                try:
                    return case()
                except TypeError as e:
                    return str(e)

            with self.subTest(name):
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="eager", fullgraph=True)
                self.assertEqual(compiled(x), fn(x))

        # The dict display merges with DICT_UPDATE, which lets later keys win.
        def display(x):
            return {**first, **second}

        opt = torch.compile(display, backend="eager", fullgraph=True)
        self.assertEqual(opt(x), {"a": 2})

    hw_classification = HardwareClassification.GENERIC

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize(
        "observe_order, callee_kind",
        [(False, "python"), (True, "python"), (True, "partial"), (True, "builtin")],
    )
    def test_forwarded_mapping_keyword_order_guard(
        self, mapping_type, observe_order, callee_kind
    ):
        def fixed(x, a, b):
            return x + a + b

        def ordered(x, **kwargs):
            return x + sum(kwargs.values()), tuple(kwargs)

        callee = ordered if observe_order else fixed
        if callee_kind == "partial":
            callee = partial(callee)

        def fn(x, mapping):
            if callee_kind == "builtin":
                result = dict(**mapping)
                return x + sum(result.values()), tuple(result)
            return callee(x, **mapping)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for mapping in (mapping_type(a=1, b=2), mapping_type(b=2, a=1)):
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 2 if observe_order else 1)

    @parametrize("kind", ["fixed", "ordered", "invalid", "duplicate", "starargs"])
    @parametrize("wrapped", [False, True])
    def test_forwarded_keyword_order_guard(self, kind, wrapped):
        def fixed(x, a=0, b=0):
            return x + 10 * a + b

        def starargs(x, *args, a=0, b=0):
            return x + 10 * a + b

        def ordered(x, **kwargs):
            return x + sum(kwargs.values()), tuple(kwargs)

        callee = {"ordered": ordered, "starargs": starargs}.get(kind, fixed)
        bound = (10, 20) if kind in ("duplicate", "starargs") else ()
        if wrapped:
            callee = partial(callee, *bound)

        def fn(x, **kwargs):
            try:
                return x + 1, callee(x, *(() if wrapped else bound), **kwargs)
            except TypeError as exc:
                return x + 1, str(exc)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        if kind in ("invalid", "duplicate"):
            keys = ("extra_a", "extra_b") if kind == "invalid" else ("a", "b")
            kwargs = dict(zip(keys, (1, 2)))
            reversed_kwargs = dict(reversed(kwargs.items()))
            for kw in (kwargs, reversed_kwargs):
                error_key = compiled(x, **kw)[1].split("'")[1]
                self.assertEqual(error_key, fn(x, **kw)[1].split("'")[1])
        else:
            self.assertEqual(compiled(x, a=1, b=2), fn(x, a=1, b=2))
            self.assertEqual(compiled(x, b=2, a=1), fn(x, b=2, a=1))
        frames = 1 if kind in ("fixed", "starargs") else 2
        self.assertEqual(counter.frame_count, frames)

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize("subclass", [False, True])
    @parametrize("valid", [False, True])
    def test_keyword_expansion_mapping(self, mapping_type, subclass, valid):
        class Mapping(mapping_type):
            pass

        actual_type = Mapping if subclass else mapping_type

        def fn(x, mapping):
            def target(a=0, b=0):
                return x + 10 * a + b

            try:
                return target(**mapping)
            except TypeError as exc:
                return x - 1, str(exc)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for pairs in (
            [("a", 1), ("b", 2)],
            [("a", 1), ("b", 2)],
            [("b", 2), ("a", 1)],
        ):
            if not valid:
                pairs = [(1, 2)]
            mapping = (
                actual_type(None, pairs)
                if mapping_type is defaultdict
                else actual_type(pairs)
            )
            if not valid:
                self.assertEqual(fn(x, mapping)[1], "keywords must be strings")
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        # Subclass keys retain positional guards; exact builtin keys bind by name.
        self.assertEqual(counter.frame_count, 2 if subclass and valid else 1)

    @parametrize("mapping_type", [dict, OrderedDict])
    def test_extend_constant_mapping(self, mapping_type):
        @torch._dynamo.assume_constant_result
        def constant_mapping():
            return mapping_type(a=1, b=2)

        def fn(x):
            result = []
            result.extend(constant_mapping())
            return x + 1, result

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize(
        "operation",
        ["getitem", "contains", "get", "setdefault", "pop"],
    )
    def test_discarded_dict_lookup_keeps_value_lazy(self, operation):
        def fn(x, mapping):
            if operation == "getitem":
                mapping["unused"]
            elif operation == "contains":
                _ = "unused" in mapping
            else:
                getattr(mapping, operation)("unused")
            return x + 1

        x = torch.ones(1)
        # Realizing a set of tensors graph-breaks in fullgraph mode, so this
        # value detects accidental realization even when the lookup is discarded.
        mapping = {"unused": {torch.ones(1)}}
        expected = fn(x, mapping.copy())
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping), expected
        )

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize(
        "operation",
        ["contains", "items_contains", "get", "pop", "delitem", "setdefault"],
    )
    @parametrize("present", [False, True])
    def test_input_dict_lookup_comparison_count(self, mapping_type, operation, present):
        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                return 42

            def __eq__(self, other):
                self.calls += 1
                return present

        def fn(x, mapping, stored, probe):
            stored.calls = 0
            if operation == "contains":
                result = probe in mapping
            elif operation == "items_contains":
                result = (probe, 7) in mapping.items()
            elif operation == "delitem":
                try:
                    mapping.__delitem__(probe)
                    result = True
                except KeyError:
                    result = False
            else:
                result = getattr(mapping, operation)(probe, 11)
            return x + stored.calls, result

        x = torch.ones(1)
        stored, probe = Key(), Key()
        eager_mapping, compiled_mapping = mapping_type(), mapping_type()
        eager_mapping[stored] = compiled_mapping[stored] = 7
        expected = fn(x, eager_mapping, stored, probe)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(
            x, compiled_mapping, stored, probe
        )
        self.assertEqual(actual, expected)
        self.assertEqual(len(compiled_mapping), len(eager_mapping))

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize("with_default", [False, True])
    def test_missing_dict_pop_in_hop(self, mapping_type, with_default):
        def fn(x, mapping):
            def body(x):
                try:
                    value = (
                        mapping.pop("missing", 2)
                        if with_default
                        else mapping.pop("missing")
                    )
                except KeyError:
                    value = 2
                return x + value

            return torch.cond(x.sum() > 0, body, body, (x,))

        x = torch.ones(2)
        mapping = mapping_type()
        mapping["present"] = 1
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping), x + 2
        )
        self.assertEqual(list(mapping.items()), [("present", 1)])

    def test_rejected_dict_pop_preserves_tracked_items(self):
        from torch._dynamo.side_effects import SideEffects
        from torch._dynamo.variables.dicts import ConstDictVariable

        original_check = SideEffects.check_allowed_side_effect
        rejected_sizes = []

        def check(side_effects, variable):
            try:
                return original_check(side_effects, variable)
            except Unsupported:
                if isinstance(variable, ConstDictVariable):
                    rejected_sizes.append(len(variable.items))
                raise

        def fn(x, mapping):
            def body(x):
                return x + mapping.pop("a")

            return torch.cond(x.sum() > 0, body, body, (x,))

        with patch.object(SideEffects, "check_allowed_side_effect", check):
            with self.assertRaises(UncapturedHigherOrderOpError):
                torch.compile(fn, backend="eager", fullgraph=True)(
                    torch.ones(2), {"a": 1}
                )
        self.assertEqual(rejected_sizes, [1])

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    def test_subscription_compares_key_once(self, mapping_type):
        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                return 42

            def __eq__(self, other):
                self.calls += 1
                return True

        def fn(x):
            stored, probe = Key(), Key()
            mapping = mapping_type()
            mapping[stored] = x
            return mapping[probe] + 1, stored.calls

        x = torch.ones(1)
        self.assertEqual(fn(x), (x + 1, 1))
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize("operation", ["pop", "setdefault", "setitem", "delitem"])
    @parametrize("state", ["empty", "missing", "present"])
    def test_dict_mutation_key_hashes(self, mapping_type, operation, state):
        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                self.calls += 1
                return 7

        def fn(x):
            key = Key()
            mapping = mapping_type()
            if state == "present":
                mapping[key] = 1
            if state != "empty":
                mapping["other"] = 2
            calls = key.calls
            try:
                if operation == "pop":
                    result = mapping.pop(key, 3)
                elif operation == "setdefault":
                    result = mapping.setdefault(key, 3)
                elif operation == "setitem":
                    result = mapping.__setitem__(key, 3)
                else:
                    result = mapping.__delitem__(key)
            except KeyError:
                result = "missing"
            return x + len(mapping), key.calls - calls, result

        x = torch.randn(3)
        expected = fn(x)
        hashes = 1
        if operation == "pop" and state == "empty" and mapping_type is not OrderedDict:
            hashes = 0
        elif (
            operation == "setdefault"
            and state != "present"
            and mapping_type is OrderedDict
        ):
            hashes = 2
        self.assertEqual(expected[1], hashes)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize("operation", ["pop", "setdefault", "setitem", "delitem"])
    @parametrize("custom_hash", [False, True])
    def test_dict_mutation_key_errors(self, mapping_type, operation, custom_hash):
        class Key:
            def __hash__(self):
                raise TypeError("custom hash failed")

        def fn(x):
            mapping = mapping_type(a=1)
            key = Key() if custom_hash else []
            try:
                if operation == "pop":
                    mapping.pop(key)
                elif operation == "setdefault":
                    mapping.setdefault(key, 3)
                elif operation == "setitem":
                    mapping[key] = 3
                else:
                    del mapping[key]
            except TypeError as error:
                return x + 1, str(error)
            return x - 1, "missing error"

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize(
        "mapping_type",
        [dict, OrderedDict, defaultdict],
    )
    @parametrize("present", [False, True])
    def test_get_hashes_key_once(self, mapping_type, present):
        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                self.calls += 1
                return 7

        def fn(x):
            key = Key()
            data = {key: 2} if present else {}
            mapping = (
                defaultdict(None, data)
                if mapping_type is defaultdict
                else mapping_type(data)
            )
            calls = key.calls
            value = mapping.get(key, 0)
            return x + value, key.calls - calls

        x = torch.randn(3)
        expected = fn(x)
        self.assertEqual(expected[1], 1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    def test_dict_contains_enum(self):
        class TensorDim(str, enum.Enum):
            DDP = "ddp"
            FSDP = "fsdp"
            CP = "cp"
            TP = "tp"

        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                val = x.sin()
                if TensorDim.DDP == "ddp":
                    val += x.cos()
                if "ddp" == TensorDim.DDP:
                    val += x.cos()
                return val

        inp = torch.randn(4, 4)
        mod = Foo()
        opt_f = torch.compile(mod, backend="eager", fullgraph=True)
        self.assertEqual(mod(inp), opt_f(inp))

    def test_dict_torch_size_dynamic_key(self):
        class DynamicShapeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_configs = {
                    torch.Size([32, 64]): torch.nn.Linear(32, 64),
                    torch.Size([64, 128]): torch.nn.Linear(64, 128),
                    torch.Size([128, 256]): torch.nn.Linear(128, 256),
                }
                self.activation_functions = {
                    torch.Size([32]): torch.nn.ReLU(),
                    torch.Size([64]): torch.nn.Tanh(),
                    torch.Size([128]): torch.nn.Sigmoid(),
                }

            def forward(self, x):
                current_shape = torch.tensor(x.shape[1:])
                shape_key = torch.Size([current_shape[0], 64])
                if shape_key in self.layer_configs:
                    x = self.layer_configs[shape_key](x)

                activation_shape = torch.Size([x.shape[1]])
                if activation_shape in self.activation_functions:
                    x = self.activation_functions[activation_shape](x)
                return x

        model = DynamicShapeModel().eval()

        for features in (32, 64, 128, 16):
            x = torch.randn(4, features)
            with torch.no_grad():
                eager_out = model(x)

            torch._dynamo.reset()
            compiled_model = torch.compile(model, backend="eager")
            with torch.no_grad():
                compiled_out = compiled_model(x)

            self.assertTrue(same(eager_out, compiled_out))

    def test_dict_mutation_side_effect(self):
        def fn(d):
            d["c"] = d["a"] + d.pop("b")
            return d

        args1 = {"a": torch.randn(10), "b": torch.randn(10)}
        args2 = dict(args1)
        if fn(args1) is not args1:
            raise AssertionError("Expected fn(args1) to be args1")
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        self.assertIs(opt_fn(args2), args2)
        self.assertTrue(same(args1, args2))
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 1)

    def test_dict_copy_alias(self):
        @torch.compile(backend="eager", fullgraph=True)
        def run(x, d0):
            d1 = d0.copy()
            d1[0] = 1
            return x + 1, d1

        d0 = {}
        res, d1 = run(torch.zeros(1), d0)
        self.assertTrue(same(res, torch.ones(1)))
        self.assertEqual(d0, {})
        self.assertEqual(d1, {0: 1})

    def test_dict_reconstruct_keeps_original_order(self):
        def fn():
            modules = OrderedDict([("act", torch.nn.ReLU())])
            module_dict = torch.nn.ModuleDict(modules)

            next_modules = {"fc4": torch.nn.Linear(5, 6), "act3": torch.nn.Sigmoid()}
            modules.update(next_modules.items())
            module_dict.update(next_modules)
            return modules, module_dict

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        modules, module_dict = opt_fn()

        self.assertEqual(len(module_dict), len(modules))
        for k1, m2 in zip(modules, module_dict.children()):
            self.assertTrue(modules[k1] is m2)

    def test_dict_update_no_args(self):
        def fn(x):
            d = {"a": x}
            result = d.update()
            return d["a"], result is None, len(d)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_update_from_mapping_like(self):
        class MappingLike:
            def __init__(self, x):
                self.d = {"a": x, "b": x + 1}

            def keys(self):
                return self.d.keys()

            def __getitem__(self, key):
                return self.d[key]

        def fn(x):
            d = {"a": x - 1}
            result = d.update(MappingLike(x))
            return d["a"], d["b"], result is None

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_update_from_mapping_proxy(self):
        def fn(x):
            source = {"a": x, "b": x + 1}
            d = {"a": x - 1}
            d.update(types.MappingProxyType(source))
            return d["a"], d["b"]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_dict_update_rejects_bad_sequence_element_length(self):
        def fn():
            try:
                {}.update([(1, 2, 3)])
            except ValueError as exc:
                return "length 3; 2 is required" in str(exc)
            return False

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(), opt_fn())

    def test_dict_update_rejects_too_many_args(self):
        def fn():
            try:
                {}.update({}, {})
            except TypeError:
                return True
            return False

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(), opt_fn())

    def test_dict_list_values(self):
        def inner_fn(args):
            return [x[1].shape for x in args]

        @torch.compile(backend="eager")
        def fn(tensors):
            return inner_fn(zip(itertools.count(), tensors["args"]))

        fn({"args": [torch.ones(5, 5), torch.ones(5, 6), torch.ones(5, 7)]})
        fn({"args": [torch.ones(5, 5)]})

    def test_dict_iter(self):
        class MyMod(torch.nn.Module):
            def forward(self, x):
                z = {"my": 1, "const": 2, "dict": 3, "variable": 4}
                tot = 0
                for key in z:
                    tot += z[key]

                return tot

        x = torch.tensor([0])
        model = MyMod()
        opt_model = torch.compile(model, backend="eager", fullgraph=True)
        y = opt_model(x)

        self.assertEqual(y, 10)

    def test_weakref_dict(self):
        states = weakref.WeakKeyDictionary()

        mod1 = torch.nn.Module()
        mod2 = torch.nn.Module()

        states[mod1] = 2
        states[mod2] = 3

        def fn(x):
            if mod1 in states:
                x = torch.sin(x)
            if mod2 in states:
                x = torch.cos(x)
            return x

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(x), opt_fn(x))

    def test_weakkeydict_attr_proxy_key(self):
        class Child(torch.nn.Module):
            def forward(self, x):
                return x.sin()

        class Root(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = Child()

        root = Root()
        tracer = _ModuleStackTracer(root)
        proxy = tracer.proxy_type(root.child, "child")
        states = weakref.WeakKeyDictionary({proxy: 1})

        def fn(d, key, x):
            offset = d[key]
            return key(x) + offset

        backend = torch._dynamo.testing.EagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        x = torch.randn(4)
        self.assertEqual(fn(states, proxy, x), opt_fn(states, proxy, x))

        sin_node = next(
            node for node in backend.graphs[0].graph.nodes if node.name == "sin"
        )
        module_paths = [path for path, _ in sin_node.meta["nn_module_stack"].values()]
        key_source = (
            "L['args'][1]"
            if torch._dynamo.config.debug_force_nested_calls
            else "L['key']"
        )
        self.assertEqual(module_paths, [f"{key_source}.get_base()"])

    def test_attr_proxy_cross_scope_reuse_guard(self):
        class Cell(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.tensor(-1.0)

        first = Cell()
        second = Cell()
        tracer = _ModuleStackTracer(torch.nn.Module())
        local_proxy = tracer.proxy_type(first, "local")
        global_proxy = tracer.proxy_type(first, "global")
        other_global_proxy = tracer.proxy_type(second, "other")

        def local_proxy_first(proxy, x):
            proxy.value = x
            return _attr_proxy_global.value + 1  # noqa: F821

        counter = torch._dynamo.testing.CompileCounter()
        reasons = []
        with patch.dict(
            local_proxy_first.__globals__, {"_attr_proxy_global": global_proxy}
        ):
            opt_fn = torch._dynamo.optimize(
                counter,
                nopython=True,
                guard_fail_fn=lambda failure: reasons.append(failure.reason),
            )(local_proxy_first)

            self.assertEqual(opt_fn(local_proxy, torch.tensor(2.0)), torch.tensor(3.0))
            self.assertEqual(counter.frame_count, 1)

            local_proxy_first.__globals__["_attr_proxy_global"] = other_global_proxy
            first.value = torch.tensor(-1.0)
            second.value = torch.tensor(-1.0)

            self.assertEqual(opt_fn(local_proxy, torch.tensor(5.0)), torch.tensor(0.0))
            self.assertEqual(counter.frame_count, 2)
            self.assertTrue(
                any(
                    "Dynamo reused one tracked value for" in reason
                    for reason in reasons
                )
            )
            self.assertTrue(
                any(
                    "keep both source expressions in the same scope" in reason
                    for reason in reasons
                )
            )

        def global_proxy_first(module, x):
            _attr_proxy_global.value = x  # noqa: F821
            return module.value + 1

        counter = torch._dynamo.testing.CompileCounter()
        with patch.dict(
            global_proxy_first.__globals__, {"_attr_proxy_global": global_proxy}
        ):
            opt_fn = torch.compile(global_proxy_first, backend=counter, fullgraph=True)

            self.assertEqual(opt_fn(first, torch.tensor(2.0)), torch.tensor(3.0))
            self.assertEqual(counter.frame_count, 1)

            first.value = torch.tensor(-1.0)
            second.value = torch.tensor(-1.0)

            self.assertEqual(opt_fn(second, torch.tensor(5.0)), torch.tensor(0.0))
            self.assertEqual(counter.frame_count, 2)

    def test_builtin_or_with_invalid_types(self):
        args = (
            1,  # int
            1.0,  # float
            "a",  # str
            (1, 2),  # tuple
            [1, 2],  # list
        )

        @torch.compile(backend="eager", fullgraph=True)
        def fn(b: Any):
            a = {"one": torch.ones(1)}
            return a | b

        for arg in args:
            with self.assertRaises(Unsupported):
                _ = fn(arg)

    def test_builtin_or_with_diff_keys(self):
        def f():
            a = {"one": torch.ones(1)}
            b = {"two": torch.ones(2)}
            return a, b, a | b, b | a, a.__or__(b), b.__or__(a)

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        self.assertEqual(f(), opt_f())

    def test_builtin_or_with_same_keys(self):
        def f():
            a = {"one": torch.ones(1), "two": torch.ones(2)}
            b = {"one": torch.ones(1), "three": torch.ones(3)}
            return a, b, a | b, b | a, a.__or__(b), b.__or__(a)

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        self.assertEqual(f(), opt_f())

    def test_builtin_ior_(self):
        def f():
            a = {"one": torch.ones(1)}
            b = {"two": torch.ones(2)}
            a |= b
            return a, b

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        self.assertEqual(f(), opt_f())

    def test_dict_union_result_type(self):
        def_dict = defaultdict(int, {1: 1, 2: 2})
        ord_dict = OrderedDict({3: 3, 4: 4})
        base_dict = {5: 5, 6: 6}

        exp_def = def_dict | ord_dict
        self.assertIsInstance(exp_def, defaultdict)

        exp_def_2 = def_dict | base_dict
        self.assertIsInstance(exp_def_2, defaultdict)

        exp_def_3 = base_dict | def_dict
        self.assertIsInstance(exp_def_3, defaultdict)

        exp_ord = ord_dict | def_dict
        self.assertIsInstance(exp_ord, OrderedDict)

        exp_ord_2 = base_dict | ord_dict
        self.assertIsInstance(exp_ord_2, OrderedDict)

        exp_base = base_dict | base_dict
        self.assertIsInstance(exp_base, dict)

    def test_range_as_dict_key(self):
        def fn(x):
            d = {range(5): x * 2, range(10, 15): x * 3}
            return d[range(0, 5, 1)] + d[range(10, 15)]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_tuple_as_dict_key(self):
        def fn(x):
            d = {(1, 2): x * 2, (3, 4, 5): x * 3}
            return d[(1, 2)] + d[(3, 4, 5)]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_enum_as_dict_key(self):
        class Color(enum.Enum):
            RED = 1
            GREEN = 2
            BLUE = 3

        def fn(x):
            d = {Color.RED: x * 2, Color.GREEN: x * 3, Color.BLUE: x * 4}
            return d[Color.RED] + d[Color.GREEN] + d[Color.BLUE]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_intenum_as_dict_key(self):
        class Priority(enum.IntEnum):
            LOW = 1
            MEDIUM = 2
            HIGH = 3

        def fn(x):
            d = {Priority.LOW: x * 2, Priority.MEDIUM: x * 3, Priority.HIGH: x * 4}
            return d[Priority.LOW] + d[Priority.MEDIUM] + d[Priority.HIGH]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_frozenset_as_dict_key(self):
        def fn(x):
            d = {frozenset([1, 2]): x * 2, frozenset([3, 4, 5]): x * 3}
            return d[frozenset([1, 2])] + d[frozenset([3, 4, 5])]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_typing_union_as_dict_key(self):
        from typing import Union

        def fn(x):
            d = {Union[int, str]: x * 2, Union[float, bool]: x * 3}  # noqa: UP007
            return d[Union[int, str]] + d[Union[float, bool]]  # noqa: UP007

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_numpy_dtype_as_dict_key(self):
        import numpy as np

        def fn(x):
            d = {np.float32: x * 2, np.int64: x * 3, np.bool_: x * 4}
            return d[np.float32] + d[np.int64] + d[np.bool_]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_method_wrapper_as_dict_key(self):
        add_method = list.__add__
        mul_method = list.__mul__

        def fn(x):
            # Method wrappers are the type of bound methods on built-in types
            d = {add_method: x * 2, mul_method: x * 3}
            return d[add_method] + d[mul_method]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_torch_builtin_function_as_dict_key(self):
        def fn(x, y):
            # Using torch built-in functions as dictionary keys
            d = {torch.add: x * 2, torch.mul: y * 3, torch.sub: x + y}
            return d[torch.add] + d[torch.mul] + d[torch.sub]

        x = torch.randn(4)
        y = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, y), opt_fn(x, y))

    def test_frozen_dataclass_as_dict_key(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Point:
            x: int
            y: int

        def fn(tensor):
            p1 = Point(1, 2)
            p2 = Point(3, 4)
            d = {p1: tensor * 2, p2: tensor * 3}
            return d[Point(1, 2)] + d[Point(3, 4)]

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_list_as_dict_key_raises_typeerror(self):
        def fn(x):
            d = {[1, 2, 3]: x * 2}
            return d[[1, 2, 3]]

        x = torch.randn(4)

        # First check that eager execution raises TypeError
        with self.assertRaises(TypeError):
            fn(x)

        # Also check that compiled version raises TypeError
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(Unsupported, "Observed exception"):
            opt_fn(x)

    def test_get_default_nowrap_functions_as_dict_key(self):
        def fn(x):
            # Get the set of default nowrap functions
            nowrap_funcs = torch.overrides.get_default_nowrap_functions()
            # Use the set as a dict key and search for Tensor.grad.__get__ in it
            d = {frozenset(nowrap_funcs): x * 2}
            # Check if Tensor.grad.__get__ is in the set
            if torch.Tensor.grad.__get__ in nowrap_funcs:
                return d[frozenset(nowrap_funcs)] + x
            return x

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x), opt_fn(x))

    def test_custom_bool(self):
        class CustomBoolDict:
            def __init__(self, bool_result: bool):
                super().__init__()
                self._bool_result = bool_result

            def __bool__(self):
                return self._bool_result

        def fn(t: torch.Tensor, d, apply_not: bool):
            if apply_not:
                return t.sin(), bool(not d)
            else:
                return t.sin(), bool(d)

        x = torch.randn(4)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)

        t = CustomBoolDict(True)
        self.assertTrue(
            opt_fn(x, t, False)[1],
            "CustomBoolDict(True) should evaluate to True in boolean context",
        )
        self.assertFalse(
            opt_fn(x, t, True)[1],
            "not CustomBoolDict(True) should evaluate to False in boolean context",
        )

        f = CustomBoolDict(False)
        self.assertFalse(
            opt_fn(x, f, False)[1],
            "CustomBoolDict(False) should evaluate to False in boolean context",
        )
        self.assertTrue(
            opt_fn(x, f, True)[1],
            "not CustomBoolDict(False) should evaluate to True in boolean context",
        )

    @parametrize(
        "operation",
        [
            operator.getitem,
            operator.contains,
            lambda d, k: d.get(k),
            lambda d, k: operator.contains(d.keys(), k),
            lambda d, k: (k, 1) in d.items(),
        ],
    )
    @parametrize("custom_hash", [False, True])
    @parametrize(
        "mapping_type",
        [dict, OrderedDict, defaultdict],
    )
    def test_lookup_type_errors(self, operation, custom_hash, mapping_type):
        class Key:
            def __hash__(self):
                raise TypeError("custom hash failed")

        def fn(x):
            mapping = mapping_type(a=x)
            key = Key() if custom_hash else []
            try:
                operation(mapping, key)
            except TypeError as error:
                return x + 1, str(error)
            return x - 1, "missing error"

        x = torch.randn(3)
        expected = fn(x)
        if sys.version_info >= (3, 14):
            self.assertIn("cannot use", expected[1])
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )


instantiate_parametrized_tests(DictTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
