# Owner(s): ["module: dynamo"]

import builtins
import enum
import gc
import io
import operator
import time
import types
import unittest
from collections import defaultdict, namedtuple, OrderedDict
from dataclasses import dataclass, field, fields
from functools import partial
from unittest.mock import Mock, patch

import torch
import torch._dynamo.test_case
import torch.utils._pytree as python_pytree
from torch._dynamo.symbolic_convert import InstructionTranslator
from torch._dynamo.testing import CompileCounter
from torch._dynamo.variables import dicts
from torch._dynamo.variables.builder import SourcelessBuilder
from torch._dynamo.variables.hashable import BuiltinMethodKeyTracker
from torch._dynamo.variables.lazy import LazyCache
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    runWithoutCompiledAutograd,
    subtest,
)


pytree_modules = {"python": python_pytree}
if python_pytree._cxx_pytree_dynamo_traceable:
    import torch.utils._cxx_pytree as cxx_pytree

    pytree_modules["cxx"] = cxx_pytree
    pytree_modules["native_optree"] = cxx_pytree.optree

parametrize_pytree_module = parametrize(
    "pytree",
    [subtest(module, name=name) for name, module in pytree_modules.items()],
)


_Point = namedtuple("_Point", ["x", "y"])


@dataclass(frozen=True)
class _FrozenHashBox:
    value: object


@dataclass(frozen=True)
class _HashFields:
    value: int
    note: object = field(hash=False)
    ignored: object = field(compare=False)
    tag: int = field(compare=False, hash=True)


class _PropertyHashBox(_FrozenHashBox):
    @property
    def derived(self):
        return hash("process-local-salt")

    def __hash__(self):
        return hash((self.derived,))


class _ClassHashBox(_FrozenHashBox):
    salt = hash("process-local-salt")

    def __hash__(self):
        return hash((self.salt,))


class _ChangingHashKey:
    def __init__(self):
        self.value = 1
        self.calls = 0

    def __hash__(self):
        self.calls += 1
        return self.value


@unittest.skipIf(not torch._has_frozendict, "requires builtins.frozendict")
@instantiate_parametrized_tests
class FrozenDictTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_frozen_hook_registry_storage_order(self):
        def fn(x, module):
            hooks = module._forward_hooks
            storage = builtins.frozendict(dict.items(hooks))
            linked = builtins.frozendict(hooks.items())
            return x + len(linked), tuple(storage), tuple(linked)

        x = torch.ones(1)
        module = torch.nn.Identity()
        hooks = OrderedDict(((2, None), (9, None)))
        module._forward_hooks = hooks
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for key in (2, 9, 2):
            hooks.move_to_end(key)
            result = compiled(x, module)
            self.assertEqual(result, fn(x, module))
            self.assertEqual(result[1], (2, 9))

    @parametrize("base", [dict, getattr(builtins, "frozendict", dict)])
    @parametrize("operation", ["update", "copy", "frozendict"])
    def test_merge_cross_owner_iteration_descriptor(self, base, operation):
        class Mapping(base):
            __iter__ = builtins.frozendict.__iter__ if base is dict else dict.__iter__

            def keys(self):
                return ["b"]

            def __getitem__(self, key):
                return 2

        def fn(x, mapping):
            if operation == "update":
                result = {}
                result.update(mapping)
            elif operation == "copy":
                result = base.copy(mapping)
            else:
                result = builtins.frozendict(mapping)
            return x + 1, result

        x, mapping = torch.ones(1), Mapping(a=1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    def test_input_keys_view_owners(self):
        class Mapping(builtins.frozendict):
            pass

        def fn(x, view):
            return x + len(view), bool(view), not view, tuple(view)

        x, view = torch.ones(1), Mapping(a=2).keys()
        strict = torch.compile(fn, backend="eager", fullgraph=True)
        for keys in ((), ("a",), ("a", "b"), ("b", "a"), ("c", "d")):
            exact = builtins.frozendict.fromkeys(keys).keys()
            self.assertEqual(strict(x, exact), fn(x, exact))
        self.assertEqual(strict(x, view), fn(x, view))

    @parametrize("explicit", [False, True])
    def test_input_subclass_inherited_get(self, explicit):
        class Mapping(builtins.frozendict):
            pass

        def fn(x, mapping):
            if explicit:
                return x + builtins.frozendict.get(mapping, "a", 0)
            return x + mapping.get("a", 0)

        x, mapping = torch.ones(1), Mapping(a=2)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 1)

    @parametrize("key_type", [float, complex, tuple, frozenset])
    def test_input_nan_key_identity_guard(self, key_type):
        def make_key():
            value = float("nan")
            return (
                key_type([value]) if key_type in (tuple, frozenset) else key_type(value)
            )

        key = make_key()

        def fn(x, mapping):
            return x + mapping.get(key, 0)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for stored_key in (key, make_key(), key):
            mapping = builtins.frozendict({stored_key: 10})
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 2)

    def test_input_attribute_write_exception(self):
        def fn(x, mapping):
            try:
                mapping.extra = 1
            except AttributeError:
                return x - 1
            return x + 1

        x = torch.ones(1)
        mapping = builtins.frozendict(a=1)
        self.assertEqual(torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping))

    @parametrize("construct", [False, True])
    @parametrize("empty", [False, True])
    def test_repr_and_str(self, construct, empty):
        def fn(x, mapping):
            if construct:
                mapping = builtins.frozendict(mapping)
            return x + 1, repr(mapping), str(mapping), mapping.__repr__()

        contents = {} if empty else {"b": [1, 2], 3: "a'b\\c"}
        mapping = contents if construct else builtins.frozendict(contents)
        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    @parametrize("construct", [False, True])
    def test_repr_recursive(self, construct):
        def fn(x, mapping):
            if construct:
                values = []
                mapping = builtins.frozendict(a=values)
                values.append(mapping)
            return x + 1, repr(mapping), str(mapping)

        values = []
        mapping = builtins.frozendict(a=values)
        values.append(mapping)
        x = torch.ones(1)
        expected = fn(x, mapping)
        self.assertEqual(expected[1], "frozendict({'a': [frozendict({...})]})")
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping), expected
        )

    def test_repr_custom_children(self):
        class Child:
            def __repr__(self):
                return "child"

        def fn(x):
            child = Child()
            mapping = builtins.frozendict({child: builtins.frozendict(a=child)})
            return x + 1, repr(mapping), str(mapping)

        x = torch.ones(1)
        expected = fn(x)
        self.assertEqual(expected[1], "frozendict({child: frozendict({'a': child})})")
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    def test_repr_child_returns_str_subclass(self):
        class Text(str):
            __slots__ = ()

            def __format__(self, spec):
                raise AssertionError("unexpected __format__")

        class Child:
            def __init__(self, text):
                self.text = text

            def __repr__(self):
                return self.text

        def fn(x, mapping):
            return x + 1, repr(mapping)

        child = Child(Text("example"))
        mapping = builtins.frozendict(a=child)
        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    @parametrize("operation", ["mapping", "pairs", "fromkeys"])
    @parametrize("key_error", ["unhashable", "custom", "subclass"])
    def test_constructor_and_fromkeys_key_type_errors(self, operation, key_error):
        class KeyTypeError(TypeError):
            pass

        class Key:
            def __hash__(self):
                if key_error == "subclass":
                    raise KeyTypeError("custom hash failed", 17)
                raise TypeError("custom hash failed")

        class Mapping:
            def __init__(self, key, value):
                self.key = key
                self.value = value

            def keys(self):
                return [self.key]

            def __getitem__(self, key):
                return self.value

        def fn(x):
            key = [] if key_error == "unhashable" else Key()
            try:
                if operation == "mapping":
                    builtins.frozendict(Mapping(key, x))
                elif operation == "pairs":
                    builtins.frozendict([(key, x)])
                else:
                    builtins.frozendict.fromkeys([key], x)
            except TypeError as error:
                return x + 1, type(error), error.args
            return x - 1, None, ()

        x = torch.randn(3)
        expected = fn(x)
        if key_error == "subclass":
            self.assertIs(expected[1], KeyTypeError)
            self.assertEqual(expected[2], ("custom hash failed", 17))
        else:
            self.assertIs(expected[1], TypeError)
            self.assertIn("as a frozendict key", expected[2][0])
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

    @parametrize(
        "operation, explicit_new, streaming",
        [
            ("construct", new, stream)
            for new in (False, True)
            for stream in (False, True)
        ]
        + [("subscribe", False, False)],
    )
    def test_key_comparisons(self, operation, explicit_new, streaming):
        class Key:
            calls = 0

            if operation == "subscribe":

                def __init__(self):
                    self.calls = 0

            def __hash__(self):
                return 42

            def __eq__(self, other):
                self.calls += 1
                return operation == "subscribe" or self.calls > 1

        def fn(x):
            first, second = Key(), Key()
            if operation == "subscribe":
                mapping = builtins.frozendict([(first, x)])
                return mapping[second] + 1, first.calls

            def pairs():
                yield first, x
                yield second, x + 1
                first.calls = 0

            data = pairs() if streaming else [(first, x), (second, x + 1)]
            if explicit_new:
                mapping = builtins.frozendict.__new__(builtins.frozendict, data)
            else:
                mapping = builtins.frozendict(data)
            return x + len(mapping), first.calls

        x = torch.randn(3)
        expected = (
            (x + 1, 1) if operation == "subscribe" else (x + 2, 0 if streaming else 1)
        )
        self.assertEqual(fn(x), expected)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("backend", ["eager", "aot_eager", "export"])
    @parametrize("construct", [False, True])
    def test_allowed_function_argument(self, backend, construct):
        @torch.compiler.allow_in_graph
        def consume(mapping):
            if type(mapping) is not builtins.frozendict:
                raise AssertionError("expected frozendict")
            if type(mapping["nested"]) is not builtins.frozendict:
                raise AssertionError("expected nested frozendict")
            return mapping["x"] + mapping["nested"]["y"]

        def fn(x, mapping):
            if construct:
                mapping = builtins.frozendict(x=x, nested=builtins.frozendict(y=x * 2))
            return consume(mapping)

        class Module(torch.nn.Module):
            def forward(self, x, mapping):
                return fn(x, mapping)

        inputs = [
            (x, builtins.frozendict(x=x + 1, nested=builtins.frozendict(y=x * 2)))
            for x in (torch.ones(2), torch.full((2,), 3.0))
        ]
        try:
            if backend == "export":
                exported = torch.export.export(Module(), inputs[0], strict=True)
                buffer = io.BytesIO()
                torch.export.save(exported, buffer)
                buffer.seek(0)
                compiled = torch.export.load(buffer).module()
            else:
                compiled = torch.compile(fn, backend=backend, fullgraph=True)
            for args in inputs:
                self.assertEqual(compiled(*args), fn(*args))
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))
        self.assertFalse(torch._dynamo.trace_rules.is_callable_disallowed(consume))

    @parametrize("outer", [dict, list, tuple])
    def test_allowed_function_outer_alias(self, outer):
        @torch.compiler.allow_in_graph
        def consume(x, direct, left, *, right):
            return (
                x
                + (left is right)
                + 2 * (direct is left[1])
                + 4 * (left[0] is right[0])
            )

        def fn(x, direct, left, right):
            return consume(x, direct, left, right=right)

        x, direct = torch.ones(1), []
        frozen = builtins.frozendict(value=x)

        def envelope():
            return {0: frozen, 1: direct} if outer is dict else outer((frozen, direct))

        left = envelope()
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        try:
            for shared in (True, False, True):
                right = left if shared else envelope()
                args = (x, direct, left, right)
                self.assertEqual(compiled(*args), fn(*args))
            self.assertEqual(counter.frame_count, 2)
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    def test_allowed_function_slice_and_sibling_aliases(self):
        @torch.compiler.allow_in_graph
        def consume(x, left, right, *, first, second):
            return (
                x
                + (left is right)
                + 2 * (left[0] is first.stop)
                + 4 * (first is second)
                + 8 * (first.start is second.start)
                + 16 * (first.step is x)
            )

        self.addCleanup(
            torch._dynamo.trace_rules._allowed_callable_ids.remove, id(consume)
        )

        def fn(x, left, right, first, second):
            return consume(x, left, right, first=first, second=second)

        x, shared = torch.ones(1), []
        frozen = builtins.frozendict(value=x)
        left, first = [shared], slice(frozen, shared, x)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for lists, slices in [
            (False, False),
            (True, False),
            (True, True),
            (False, False),
        ]:
            right = left if lists else [shared]
            second = first if slices else slice(frozen, shared, x)
            args = (x, left, right, first, second)
            self.assertEqual(compiled(*args), fn(*args))
        self.assertEqual(counter.frame_count, 3)

    def test_allowed_function_argument_identity(self):
        @torch.compiler.allow_in_graph
        def consume(x, left, *, nested):
            return x + (left is nested["right"])

        def fn(x, left, right):
            return consume(x, left, nested=builtins.frozendict(right=right))

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        try:
            for shared in (False, True, False, True):
                left = builtins.frozendict(a=1)
                right = left if shared else builtins.frozendict(a=1)
                self.assertEqual(compiled(x, left, right), fn(x, left, right))
            self.assertEqual(counter.frame_count, 2)
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    @parametrize("child_type", [list, dict, tuple, range, slice])
    def test_allowed_function_shared_value(self, child_type):
        @torch.compiler.allow_in_graph
        def consume(x, direct, left, *, right, tail):
            return (
                x
                + (left["a"] is left["b"])
                + 2 * (left["a"] is right["a"])
                + 4 * (left["a"] is direct)
                + 8 * (left["a"] is tail)
            )

        def fn(x, direct, left, right):
            return consume(x, direct, left, right=right, tail=direct)

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        try:
            for shared in (False, True, False, True):
                values = {0: x} if child_type is dict else [x]
                if child_type in (range, slice):
                    values = 3
                first = child_type(values)
                other = first if shared else child_type(values)
                left = builtins.frozendict(a=first, b=other)
                right = builtins.frozendict(a=other)
                self.assertEqual(
                    compiled(x, other, left, right), fn(x, other, left, right)
                )
            self.assertEqual(counter.frame_count, 2)
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    @parametrize(
        "child_type",
        [
            subtest(_Point, name="namedtuple"),
            subtest(torch.Size, name="size"),
            subtest(torch.return_types.max, name="structseq"),
        ],
    )
    def test_allowed_function_typed_tuple_alias(self, child_type):
        @torch.compiler.allow_in_graph
        def consume(x, direct, mapping):
            left, right = mapping["left"], mapping["right"]
            return (
                x + (left is right),
                x + (direct is right),
                x + (type(left) is child_type),
            )

        def fn(x, direct, mapping):
            return consume(x, direct, mapping)

        def make_child():
            if child_type is torch.return_types.max:
                return child_type((x, x))
            return _Point(2, 3) if child_type is _Point else torch.Size((2, 3))

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        try:
            for shared in (False, True, False, True):
                left = make_child()
                right = left if shared else make_child()
                mapping = builtins.frozendict(left=left, right=right)
                self.assertEqual(compiled(x, right, mapping), fn(x, right, mapping))
            self.assertEqual(counter.frame_count, 2)
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    def test_allowed_function_namedtuple_field_override(self):
        class Point(_Point):
            __slots__ = ()

            @property
            def x(self):
                return tuple.__getitem__(self, 0) + 5

            def __getitem__(self, index):
                return tuple.__getitem__(self, index) + 20

        @torch.compiler.allow_in_graph
        def read(x, mapping):
            p = mapping["point"]
            return x + tuple.__getitem__(p, 0), x + p.x, x + p[0]

        self.addCleanup(
            torch._dynamo.trace_rules._allowed_callable_ids.remove, id(read)
        )

        def fn(x, mapping):
            return read(x, mapping)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for value in (2, 4):
            mapping = builtins.frozendict(point=Point(x + value, 3))
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 1)

    @parametrize("spoof_layout", [False, True])
    def test_allowed_function_stateful_namedtuple(self, spoof_layout):
        class Meta(type):
            @property
            def __dictoffset__(cls):
                return 0

        class PointWithState(_Point, metaclass=Meta if spoof_layout else type):
            pass

        @torch.compiler.allow_in_graph
        def consume(x, mapping):
            return x + getattr(mapping["child"], "offset", 0)

        def fn(x, mapping):
            return consume(x, mapping)

        point = PointWithState(2, 3)
        point.offset = 7
        x, mapping = torch.ones(1), builtins.frozendict(child=point)
        try:
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "Namedtuple with instance storage"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x, mapping)
            self.assertEqual(
                torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping)
            )
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    def test_allowed_function_independent_stateful_tuple(self):
        class PointWithState(_Point):
            pass

        @torch.compiler.allow_in_graph
        def read(x, mapping, point, other):
            return x + mapping["value"] + point.x + other[0]

        self.addCleanup(
            torch._dynamo.trace_rules._allowed_callable_ids.remove, id(read)
        )
        x = torch.ones(1)
        point = PointWithState(2, 3)
        point.tag = 7
        strict = torch.compile(
            lambda *args: read(*args), backend="eager", fullgraph=True
        )
        args = (x, builtins.frozendict(value=x), point, PointWithState(4, 5))
        self.assertEqual(strict(*args), read(*args))

    def test_allowed_function_nested_dict_order(self):
        @torch.compiler.allow_in_graph
        def consume(x, mapping):
            return x + (next(iter(mapping["child"])) == "a")

        def fn(x, mapping):
            return consume(x, mapping)

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        try:
            for keys in ("ab", "ba", "ab"):
                mapping = builtins.frozendict(child=dict.fromkeys(keys, x))
                self.assertEqual(compiled(x, mapping), fn(x, mapping))
            self.assertEqual(counter.frame_count, 2)
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    @parametrize("child_type", [OrderedDict, defaultdict])
    @parametrize("outer", [False, True])
    def test_allowed_function_nested_dict_subclass(self, child_type, outer):
        @torch.compiler.allow_in_graph
        def consume(x, mapping):
            child = mapping if outer else mapping["child"]
            if outer and type(child["a"]) is not builtins.frozendict:
                raise AssertionError("expected nested frozendict")
            if type(child) is OrderedDict:
                return (
                    x
                    + getattr(child, "offset", 2)
                    + (tuple(child) == tuple(dict.keys(child)))
                )
            if type(child) is defaultdict:
                return x + (child.default_factory is list)
            return x

        def make_child(x):
            if outer:
                x = builtins.frozendict(value=x)
            if child_type is OrderedDict:
                return OrderedDict(a=x, b=x)
            return defaultdict(list, a=x)

        def fn(x, mapping=None):
            if mapping is None:
                mapping = builtins.frozendict(child=make_child(x))
            return consume(x, mapping)

        x = torch.ones(1)
        strict = torch.compile(fn, backend="eager", fullgraph=True)
        try:
            if not outer:
                self.assertEqual(strict(x), fn(x))
            child = make_child(x)
            mapping = child if outer else builtins.frozendict(child=child)
            self.assertEqual(strict(x, mapping), fn(x, mapping))
            if child_type is OrderedDict:
                child.move_to_end("a")
                self.assertEqual(strict(x, mapping), fn(x, mapping))
                child.offset = 5
            else:
                child.default_factory = int
                self.assertEqual(strict(x, mapping), fn(x, mapping))
                child.default_factory = lambda: None
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "Nested dictionary subclass"
            ):
                strict(x, mapping)
            self.assertEqual(
                torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping)
            )
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    def test_allowed_function_cyclic_value(self):
        @torch.compiler.allow_in_graph
        def consume(x, mapping):
            return x + (mapping is mapping["link"][0])

        def fn(x, mapping):
            return consume(x, mapping)

        link = []
        mapping = builtins.frozendict(link=link)
        link.append(mapping)
        x = torch.ones(1)
        try:
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "Cyclic frozendict"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x, mapping)
            self.assertEqual(
                torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping)
            )
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    def test_allowed_function_argument_mutable_value(self):
        @torch.compiler.allow_in_graph
        def consume(mapping):
            return mapping["items"][-1]

        def fn(x):
            items = [x]
            mapping = builtins.frozendict(items=items)
            first = consume(mapping)
            items.append(x + 1)
            return first + consume(mapping)

        x = torch.ones(1)
        try:
            self.assertEqual(
                torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x)
            )
        finally:
            torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    @parametrize("instance", [False, True])
    def test_sourceless_custom_key_hash(self, instance):
        class Meta(type):
            hash_value = 1
            calls = 0

            def __hash__(cls):
                Meta.calls += 1
                return Meta.hash_value

        class Key(metaclass=Meta):
            pass

        mapping = builtins.frozendict({Key() if instance else Key: 5})
        Meta.hash_value = 2
        calls = Meta.calls
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Preexisting frozendict key"
        ):
            SourcelessBuilder.create(Mock(), mapping)
        self.assertEqual(Meta.calls, calls)
        literal = builtins.frozendict(a=5)
        tx = Mock()
        tx.output.builtin_method_keys = BuiltinMethodKeyTracker()
        with InstructionTranslator.set_current_tx(tx):
            self.assertEqual(
                SourcelessBuilder.create(tx, literal).as_python_constant(), literal
            )

    @parametrize("allowed", [False, True])
    def test_constructed_metaclass_key_reconstruction(self, allowed):
        class Meta(type):
            def __hash__(cls):
                return cls.hash_value

        class Key(metaclass=Meta):
            hash_value = 1

        def consume(mapping):
            return mapping

        if allowed:
            torch.compiler.allow_in_graph(consume)

        def fn(x):
            Key.hash_value = 1
            mapping = builtins.frozendict([(Key, x)])
            Key.hash_value = 2
            return x + 1, consume(mapping) if allowed else mapping

        try:
            x, counter = torch.ones(1), CompileCounter()
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "stored key hashes"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x)
            result, mapping = torch.compile(fn, backend=counter)(x)
            self.assertEqual(result, x + 1)
            self.assertEqual(list(mapping.items()), [(Key, x)])
            self.assertNotIn(Key, mapping)
            self.assertEqual(counter.frame_count, 0)
        finally:
            if allowed:
                torch._dynamo.trace_rules._allowed_callable_ids.remove(id(consume))

    def test_class_getitem(self):
        def fn(x):
            return x + 1, builtins.frozendict.__class_getitem__((str, int))

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("kind", ["instance", "class", "constant_class"])
    def test_new_diagnostic_tracks_type_rename(self, kind):
        class Other:
            pass

        @torch.compiler.assume_constant_result
        def get_cls():
            return Other

        def fn(x, receiver, cls, rename):
            if kind == "constant_class":
                receiver = get_cls()
            if rename:
                cls.__name__ = "DuringCall"
            try:
                builtins.frozendict.__new__(receiver)
            except TypeError as error:
                return x + 1, str(error)
            return x - 1, None

        x = torch.ones(1)
        receiver = Other() if kind == "instance" else Other
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for name, rename in (("Before", False), ("After", False), ("Before", True)):
            Other.__name__ = name
            expected = fn(x, receiver, Other, rename)
            Other.__name__ = name
            self.assertEqual(compiled(x, receiver, Other, rename), expected)

    def test_new_diagnostic_uses_raw_type_name(self):
        reads = []

        class Meta(type):
            @property
            def __name__(cls):
                reads.append("read")
                return "spoofed"

        class Other(metaclass=Meta):
            pass

        def fn(x, receiver):
            try:
                builtins.frozendict.__new__(receiver)
            except TypeError as error:
                return x + 1, str(error)
            return x - 1, None

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for receiver in (Other, OrderedDict()):
            self.assertEqual(compiled(x, receiver), fn(x, receiver))
            self.assertEqual(reads, [])

    @parametrize(
        "name,args",
        [
            subtest(("__new__", ()), name="new_missing"),
            subtest(("__new__", (object(),)), name="new_object"),
            subtest(("__new__", (dict,)), name="new_unrelated"),
            subtest(
                ("__new__", (getattr(builtins, "frozendict", dict), {}, {})),
                name="new_extra",
            ),
            ("copy", ({},)),
            ("get", ()),
            ("keys", ()),
            ("keys", ({},)),
            ("__len__", ({},)),
            ("__len__", ()),
        ],
    )
    def test_descriptor_type_errors(self, name, args):
        def fn(x):
            try:
                if name == "__new__":
                    builtins.frozendict.__new__(*args)
                else:
                    getattr(builtins.frozendict, name)(*args)
            except TypeError as error:
                return x + 1, str(error)
            return x - 1, None

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("construct", [False, True])
    @parametrize("name", ["get", "keys", "values", "items", "__getitem__", "__len__"])
    def test_dict_descriptor_rejects_frozen_receiver(self, construct, name):
        args = ("a",) if name in ("get", "__getitem__") else ()

        def fn(x, mapping):
            if construct:
                mapping = builtins.frozendict(a=x)
            try:
                getattr(dict, name)(mapping, *args)
            except TypeError as error:
                return x + 1, str(error)
            return x - 1, "missing error"

        x = torch.ones(1)
        mapping = builtins.frozendict(a=x)
        expected = fn(x, mapping)
        self.assertEqual(expected[0], x + 1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping), expected
        )

    @parametrize("construct", [False, True])
    def test_reads_and_reconstruction(self, construct):
        def fn(x, mapping):
            if construct:
                mapping = builtins.frozendict(mapping, c=x + 1)
            result = builtins.frozendict((k, v * 2) for k, v in mapping.items())
            return (
                result,
                list(mapping),
                list(reversed(mapping)),
                mapping.get("missing", x),
                "a" in mapping,
            )

        x = torch.randn(3)
        mapping = builtins.frozendict(a=x, b=x + 2)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x, mapping)
        self.assertEqual(result, fn(x, mapping))
        self.assertIs(type(result[0]), builtins.frozendict)

    @parametrize("construct", [False, True])
    def test_arbitrary_keys_and_guards(self, construct):
        counter = CompileCounter()

        def fn(mapping, key):
            if construct:
                mapping = builtins.frozendict(mapping)
            return mapping[key] + next(iter(mapping.values()))

        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for key in (None, (1, "a"), torch.randn(2), object()):
            items = [(key, torch.randn(3)), ("last", torch.randn(3))]
            mapping = dict(items) if construct else builtins.frozendict(items)
            if isinstance(key, torch.Tensor) and not construct:
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported, "stored key hash"
                ):
                    compiled(mapping, key)
            else:
                self.assertEqual(compiled(mapping, key), fn(mapping, key))
        self.assertGreater(counter.frame_count, 1)

    @parametrize(
        "wrap",
        [
            lambda key: key,
            lambda key: (key,),
            lambda key: frozenset([key]),
            python_pytree.MappingKey,
            python_pytree.SequenceKey,
            python_pytree.GetAttrKey,
        ],
    )
    def test_preexisting_custom_key_hash(self, wrap):
        key = _ChangingHashKey()
        wrapped = wrap(key)
        mapping = builtins.frozendict([(wrapped, 1)])
        key.value = 2
        calls = key.calls

        def fn(x, mapping):
            return x + len(mapping)

        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "stored key hash"):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1), mapping)
        self.assertEqual(key.calls, calls)
        self.assertEqual(torch.compile(fn, backend="eager")(torch.ones(1), mapping), 2)
        self.assertEqual(key.calls, calls)

    @parametrize("base", [types.ModuleType, torch.Tensor])
    def test_constructed_cached_hash_class_change(self, base):
        class Changed(base):
            def __hash__(self):
                return object.__hash__(self) + 1

        value = (
            types.ModuleType(__name__) if base is types.ModuleType else torch.ones(1)
        )

        def fn(x, value):
            mapping = builtins.frozendict(value=value)
            hash(mapping)
            return x + 1, mapping

        x = torch.ones(1)
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "stored key hashes"):
            torch.compile(fn, backend="eager", fullgraph=True)(x, value)
        actual = torch.compile(fn, backend="eager")(x, value)
        expected = fn(x, value)
        self.assertEqual(actual[0], expected[0])
        value.__class__ = Changed
        self.assertEqual(hash(actual[1]), hash(expected[1]))

    @parametrize("base", [object, type, types.ModuleType, torch.Tensor])
    def test_cached_hash_restored_identity_hash(self, base):
        class Key(base):
            def __hash__(self):
                return object.__hash__(self) + 1

        if base is type:
            key = Key("Key", (), {})
        elif base is types.ModuleType:
            key = Key(__name__)
        else:
            key = Key()
        mapping = builtins.frozendict(value=key)
        cached_hash = hash(mapping)
        if base is type or base is object:
            Key.__hash__ = object.__hash__
        else:
            key.__class__ = base

        def fn(x, mapping):
            return x + (hash(mapping) == cached_hash)

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping))
        torch._dynamo.reset()
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "cached a hash"):
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping)

    @parametrize(
        "key_type, field",
        [
            (python_pytree.MappingKey, "key"),
            (python_pytree.SequenceKey, "idx"),
            (python_pytree.GetAttrKey, "name"),
            (enum.Enum, "_name_"),
        ]
        + [(kind, None) for kind in (object, type, types.ModuleType, torch.Tensor)],
    )
    def test_preexisting_changed_key_hash(self, key_type, field):
        if key_type is enum.Enum:
            key = enum.Enum("Key", ["before"]).before
        elif field:
            key = key_type("a" if field == "name" else 0)
        else:

            class Key(key_type):
                def __hash__(self):
                    return object.__hash__(self) + 1

            key = (
                Key("Key", (), {})
                if key_type is type
                else Key(__name__)
                if key_type is types.ModuleType
                else Key()
            )
        mapping = builtins.frozendict([(key, 7)])
        if field:
            changed = "b" if field in ("name", "_name_") else 1
            object.__setattr__(key, field, changed)
            while field == "_name_" and key in mapping:
                key._name_ += "_"
        elif key_type is type or key_type is object:
            Key.__hash__ = object.__hash__
        else:
            key.__class__ = key_type

        def fn(x, mapping):
            return x + (mapping.get(key, 0) if field else key in mapping)

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping))
        torch._dynamo.reset()
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "stored key hash"):
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping)

    def test_tuple_key_reuses_cached_hash(self):
        def fn(x):
            key = _ChangingHashKey()
            shared = (key,)
            mapping = builtins.frozendict([(shared, x)])
            key.value += 1
            return mapping[shared], shared in mapping, key.calls

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("set_type", [set, frozenset])
    def test_set_from_frozendict_uses_mapping_layout(self, set_type):
        def fn(x, mapping):
            keys = tuple(dict.fromkeys(set_type(mapping)))
            return x + keys[0], keys

        mapping = builtins.frozendict.fromkeys((7, 2, 9, 17, 81))
        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    def test_frozenset_union_uses_frozendict_key_layout(self):
        class Keys(frozenset):
            pass

        def fn(x, keys, mapping):
            result = keys.union(mapping)
            return x + len(result), tuple(result), result

        args = (torch.ones(1), Keys((0,)), builtins.frozendict.fromkeys((1, 7, 8, 17)))
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(*args), fn(*args))

    def test_frozenset_subclass_new_mapping_layout(self):
        class Keys(frozenset):
            pass

        def fn(x, mapping):
            keys = frozenset.__new__(Keys, mapping)
            return x + next(iter(keys)), tuple(keys), keys

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for key_order in ((38, 88, 444, 428), (428, 444, 88, 38)):
            mapping = builtins.frozendict.fromkeys(key_order)
            actual, expected = compiled(x, mapping), fn(x, mapping)
            self.assertEqual(actual[:2], expected[:2])
            self.assertIs(type(actual[2]), Keys)
            self.assertEqual(tuple(actual[2]), tuple(expected[2]))

    @parametrize("prehash", [False, True])
    @parametrize("subclass", [False, True])
    def test_sourced_tuple_key_cached_hash(self, prehash, subclass):
        class Keys(tuple):
            __slots__ = ()

        def fn(x, key):
            mapping = builtins.frozendict([(key, x)])
            return mapping[key] + key[0].calls

        key = (Keys if subclass else tuple)([_ChangingHashKey()])
        if prehash:
            hash(key)
        x = torch.ones(1)
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "cached hash"):
            torch.compile(fn, backend="eager", fullgraph=True)(x, key)
        self.assertEqual(key[0].calls, int(prehash))
        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x, key), x + 1)
        self.assertEqual(compiled(x, key), x + 1)
        hash(key)
        self.assertEqual(key[0].calls, 1)

    def test_sourced_tuple_key_with_hash_override(self):
        class Keys(tuple):
            __slots__ = ()

            def __hash__(self):
                return 42

        def fn(x, key):
            mapping = builtins.frozendict([(key, x)])
            return mapping[key] + key[0].calls

        x, key = torch.ones(1), Keys([_ChangingHashKey()])
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x, key), x)
        self.assertEqual(key[0].calls, 0)

    @parametrize("subclass", [False, True])
    def test_explicit_frozenset_new_reuses_stored_key_hash(self, subclass):
        class Frozen(frozenset):
            pass

        cls = Frozen if subclass else frozenset

        def fn(x, key):
            mapping = builtins.frozendict([(key, x)])
            keys = frozenset.__new__(cls, mapping)
            return x + len(keys) + key.calls

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            key = _ChangingHashKey()
            self.assertEqual(compiled(x, key), fn(x, _ChangingHashKey()))
            self.assertEqual(key.calls, 1)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("set_type", [set, frozenset])
    def test_set_conversion_observable_order(self, set_type):
        def fn(x, mapping):
            keys = set_type(mapping)
            return x + next(iter(keys)), tuple(keys), keys

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for value in (1, 2):
            mapping = builtins.frozendict.fromkeys((38, 88, 444, 428), value)
            actual, expected = compiled(x, mapping), fn(x, mapping)
            self.assertEqual(actual[:2], expected[:2])
            self.assertIs(type(actual[2]), set_type)
            self.assertEqual(tuple(actual[2]), tuple(expected[2]))
        self.assertEqual(counter.frame_count, 1)

    @parametrize("nested", [None, tuple, frozenset])
    def test_observe_frozenset_key(self, nested):
        def fn(x, mapping):
            key = next(iter(mapping))
            item = next(iter(key))
            if nested is not None:
                item = next(iter(item))
            return x + 1, type(item).__name__, repr(item), repr(key)

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for members in ((True,), (1,), (1.0,), (-1, -2), (-2, -1), (True,), (-1, -2)):
            key = frozenset(members if nested is None else [nested(members)])
            mapping = builtins.frozendict.fromkeys([key])
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 5)

    def test_lookup_nested_frozenset_key_ignores_iteration_order(self):
        lookup = frozenset([frozenset([-1, -2])])

        def fn(x, mapping):
            return x + (lookup in mapping)

        x, counter = torch.ones(1), CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for members in ((-1, -2), (-2, -1), (-1, -2)):
            mapping = builtins.frozendict.fromkeys([frozenset([frozenset(members)])])
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 1)

    def test_explicit_frozenset_new_escaping_layout(self):
        def fn(x):
            mapping = builtins.frozendict(dict.fromkeys((38, 88, 444, 428), x))
            return x + 1, frozenset.__new__(frozenset, mapping)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        _, first = compiled(x)
        _, second = compiled(x)
        self.assertIsNot(first, second)
        self.assertEqual(tuple(first), tuple(fn(x)[1]))

    def test_explicit_frozenset_new_escaping_stored_key_hash(self):
        def fn(x, key):
            key.value = 2
            mapping = builtins.frozendict([(key, x)])
            key.value = 3
            return x + 1, frozenset.__new__(frozenset, mapping)

        x, key = torch.ones(1), _ChangingHashKey()
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "stored key hashes"):
            torch.compile(fn, backend="eager", fullgraph=True)(x, key)
        self.assertEqual(key.calls, 0)
        compiled = torch.compile(fn, backend="eager")
        for _ in range(2):
            key = _ChangingHashKey()
            result, keys = compiled(x, key)
            self.assertEqual(result, x + 1)
            self.assertIs(next(iter(keys)), key)
            self.assertEqual(key.calls, 1)
            self.assertEqual(hash(keys), hash(frozenset([2])))

    def test_construct_shared_tuple_key(self):
        def fn(x, key):
            return x + len(builtins.frozendict([(key, 1)]))

        depth = 8
        key = (1,)
        for _ in range(depth):
            key = (key, key)
        x = torch.ones(1)
        with patch.object(
            LazyCache, "realize", autospec=True, side_effect=LazyCache.realize
        ) as realize:
            compiled = torch.compile(fn, backend="eager", fullgraph=True)
            self.assertEqual(compiled(x, key), fn(x, key))
        self.assertLess(realize.call_count, 8 * depth)
        # A previously shared branch can now contain a key that runs user code.
        other = _ChangingHashKey()
        changed = (key[0], (other,))
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "cached hash"):
            compiled(x, changed)
        self.assertEqual(other.calls, 0)

    def test_tuple_key_reconstruction_preserves_cached_hash(self):
        def fn(x, key):
            shared = (key,)
            mapping = builtins.frozendict([(shared, x)])
            return x + len(mapping), shared

        x = torch.ones(1)
        key = _ChangingHashKey()
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "cached hash"):
            torch.compile(fn, backend="eager", fullgraph=True)(x, key)
        self.assertEqual(key.calls, 0)
        result, shared = torch.compile(fn, backend="eager")(x, key)
        self.assertEqual(result, x + 1)
        self.assertIs(shared[0], key)
        self.assertEqual(key.calls, 1)
        key.value += 1
        self.assertEqual(hash(shared), hash((1,)))
        self.assertEqual(key.calls, 1)

    def test_shared_tuple_input_key(self):
        key = 1
        for _ in range(25):
            key = (key, key)

        def fn(x, mapping):
            return x + len(mapping)

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        other = (*key,)
        for current in (key, other, "different"):
            mapping = builtins.frozendict([(current, 1)])
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 1)

    def test_equal_nested_input_key_identity(self):
        def fn(x, mapping):
            return x + len(mapping), next(iter(mapping))

        x = torch.ones(1)
        key = ((1, 2),)
        other = (*key,)
        self.assertIsNot(key, other)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for current in (key, other, key):
            mapping = builtins.frozendict([(current, None)])
            result, stored = compiled(x, mapping)
            self.assertEqual(result, x + 1)
            self.assertIs(stored, current)
        self.assertEqual(counter.frame_count, 1)

    def test_constructed_custom_keys(self):
        class Key:
            def __hash__(self):
                return 42

        def fn(x):
            first, second = Key(), Key()
            mapping = builtins.frozendict([(first, x), (second, x + 1)])
            return mapping[first] + mapping[second], list(mapping.values())

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("with_kwargs", [False, True])
    def test_conversion_preserves_stored_key_hashes(self, with_kwargs):
        def fn(x):
            key = _ChangingHashKey()
            mapping = builtins.frozendict([(key, x)])
            key.value = 2
            copied = dict(mapping, extra=x + 1) if with_kwargs else dict(mapping)
            fromkeys = dict.fromkeys(mapping, x)
            unpacked = {**mapping}
            rebuilt = builtins.frozendict(mapping, extra=x + 1)
            return (
                next(iter(copied.values())),
                next(iter(unpacked.values())),
                next(iter(rebuilt.values())),
                rebuilt["extra"],
                key.calls,
                next(iter(fromkeys.values())),
                key in fromkeys,
            )

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_constructor_identity(self):
        def fn(x):
            mapping = builtins.frozendict(a=x)
            rebuilt = builtins.frozendict(mapping)
            allocated = builtins.frozendict.__new__(builtins.frozendict, mapping)
            return x + 1, rebuilt is mapping, allocated is mapping

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(result, fn(x))
        self.assertEqual(result[1:], (True, False))

    def test_explicit_subclass_allocation(self):
        class Frozen(builtins.frozendict):
            pass

        def fn(x):
            try:
                mapping = builtins.frozendict.__new__(Frozen, a=x)
            except TypeError:
                return x - 1
            return mapping["a"] + 1

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @torch._dynamo.config.patch(specialize_int=False, specialize_float=False)
    @parametrize("key_type", [str, int, float])
    def test_guard_invalidation(self, key_type):
        counter = CompileCounter()

        def fn(mapping):
            return next(iter(mapping.values())) + len(mapping), list(mapping)

        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for keys in ((3,), (3,), (4,), (3, 4), (4, 3)):
            mapping = builtins.frozendict((key_type(k), torch.randn(3)) for k in keys)
            self.assertEqual(compiled(mapping), fn(mapping))
        self.assertEqual(counter.frame_count, 4)

    @parametrize("view", [None, "keys", "values", "items"])
    @parametrize("iterate", [iter, reversed])
    def test_iterator_type_owner_and_position(self, view, iterate):
        mapping = builtins.frozendict(a=1, b=2, c=3)
        source = mapping if view is None else getattr(mapping, view)()
        iterator_type = type(iterate(source))

        def fn(x, mapping):
            source = mapping if view is None else getattr(mapping, view)()
            fresh, advanced = iterate(source), iterate(source)
            next(advanced)
            y = x + 1 if isinstance(advanced, iterator_type) else x - 1
            return y, fresh, advanced

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        expected, *eager_iters = fn(x, mapping)
        result, *compiled_iters = compiled(x, mapping)
        self.assertEqual(result, expected)
        for actual, eager in zip(compiled_iters, eager_iters):
            self.assertIs(type(actual), type(eager))
            self.assertTrue(any(owner is mapping for owner in gc.get_referents(actual)))
            self.assertEqual(list(actual), list(eager))

    def test_views_and_aliases(self):
        def fn(x):
            values = [x]
            mapping = builtins.frozendict(a=values)
            values.append(x + 1)
            return (
                mapping,
                mapping.keys(),
                mapping.values(),
                mapping.items(),
                mapping.keys().mapping,
            )

        x = torch.randn(3)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        mapping, keys, values, items, proxy = compiled(x)
        self.assertEqual(mapping["a"], [x, x + 1])
        self.assertEqual(list(keys), ["a"])
        self.assertIs(next(iter(values)), mapping["a"])
        self.assertIs(next(iter(items))[1], mapping["a"])
        self.assertIs(proxy["a"], mapping["a"])
        with self.assertRaisesRegex(TypeError, "does not support item assignment"):
            proxy["a"] = x

    @parametrize("base_type", [dict, OrderedDict, defaultdict])
    @parametrize("iterable_type", [list, dict, set, frozenset])
    def test_fromkeys_dict_constructor_returns_frozendict(
        self, base_type, iterable_type
    ):
        class Mapping(base_type):
            def __new__(cls, data=(("seed", 5),)):
                return builtins.frozendict(data)

        def fn(x, keys):
            return Mapping.fromkeys(keys, x + 1)

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.randn(3)
        for keys in ([-1, -2, -1], [-2, -1, -1]):
            if iterable_type is dict:
                keys = dict.fromkeys(keys)
            else:
                keys = iterable_type(keys)
            result = compiled(x, keys)
            self.assertIs(type(result), builtins.frozendict)
            self.assertEqual(list(result), ["seed", *dict.fromkeys(keys)])
            self.assertEqual(result, fn(x, keys))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize("name", ["__eq__", "__ne__", "__or__", "__ror__"])
    def test_dict_descriptors(self, mapping_type, name):
        def fn(x):
            op = getattr(mapping_type, name)
            return (
                x + 1,
                op(mapping_type(a=x), builtins.frozendict(a=x)),
                op(mapping_type(a=x), builtins.frozendict(b=x)),
                op(mapping_type(a=x), builtins.frozendict(b=x + 1)),
            )

        x = torch.randn(3)
        expected = fn(x)
        actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(actual, expected)
        if mapping_type is not dict and name in ("__or__", "__ror__"):
            self.assertIs(type(actual[-1]), mapping_type)
            self.assertEqual(list(actual[-1].items()), list(expected[-1].items()))

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize("name", ["__eq__", "__ne__", "__or__", "__ror__"])
    def test_dict_descriptors_frozen_subclass(self, mapping_type, name):
        class Mapping(builtins.frozendict):
            pass

        def fn(x, mapping):
            return x + 1, getattr(mapping_type, name)(mapping_type(a=x), mapping)

        x = torch.randn(3)
        mapping = Mapping(a=x)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    @parametrize("operation", [operator.setitem, operator.delitem])
    def test_immutable(self, operation):
        def fn(x):
            mapping = builtins.frozendict(a=x)
            try:
                if operation is operator.setitem:
                    operation(mapping, "a", x + 1)
                else:
                    operation(mapping, "a")
            except TypeError:
                return mapping["a"] + 2
            return x - 100

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_graph_break_reconstruction(self):
        def fn(x):
            mapping = builtins.frozendict(a=x + 1)
            view = mapping.values()
            torch._dynamo.graph_break()
            return mapping, view, next(iter(view)) * 2

        x = torch.randn(3)
        mapping, view, value = torch.compile(fn, backend="eager")(x)
        self.assertIs(type(mapping), builtins.frozendict)
        self.assertIs(next(iter(view)), mapping["a"])
        self.assertEqual(value, (x + 1) * 2)

    @parametrize_pytree_module
    def test_pytree_roundtrip(self, pytree):
        def fn(x):
            tree = builtins.frozendict(b=[x + 1], a=x * 2)
            kwargs = {"namespace": "torch"} if pytree.__name__ == "optree" else {}
            leaves, spec = pytree.tree_flatten(tree, **kwargs)
            leaves = [v.sin() for v in leaves]
            if pytree.__name__ == "optree":
                return pytree.tree_unflatten(spec, leaves)
            return pytree.tree_unflatten(leaves, spec)

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(result), builtins.frozendict)
        self.assertEqual(result, fn(x))
        self.assertEqual(list(result), ["b", "a"])

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    @parametrize("construct, backward", [(False, False), (True, False), (True, True)])
    def test_autograd(self, construct, backward):
        def fn(x, y, inputs):
            if construct:
                inputs = builtins.frozendict(y=y, x=x)
            output = x * x if backward else x * x + 3 * y
            grad = torch.autograd.grad(output.sum(), inputs, allow_unused=backward)
            if backward:
                (x * x + 3 * y).sum().backward(inputs=inputs)
            return grad

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3, requires_grad=True)
        inputs = builtins.frozendict(y=y, x=x)
        if not backward:
            expected = fn(x, y, inputs)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x, y, inputs)
        self.assertIs(type(result), dict)
        self.assertEqual(list(result), ["y", "x"])
        self.assertEqual(result["x"], 2 * x)
        if backward:
            self.assertIsNone(result["y"])
            self.assertEqual(x.grad, 2 * x)
            self.assertEqual(y.grad, torch.full_like(y, 3))
        else:
            self.assertEqual(result, expected)
            self.assertEqual(result["y"], torch.full_like(y, 3))

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    @runWithoutCompiledAutograd("Test external GradientEdge validation")
    def test_empty_and_invalid_autograd_inputs(self):
        x = torch.randn(3, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "cannot be empty"):
            torch.autograd.grad(x.sum(), builtins.frozendict())
        edge = torch.autograd.graph.get_gradient_edge(x)
        self.assertEqual(
            torch.autograd.grad((x * x).sum(), builtins.frozendict(x=edge))["x"],
            2 * x,
        )

        def fn(x, inputs):
            return torch.autograd.grad((x * x).sum(), inputs)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "external GradientEdge"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(
                x, builtins.frozendict(x=edge)
            )

    def test_dunder_dict_union(self):
        class Holder:
            def __init__(self, x):
                self.a = x
                self.b = x + 1

        def fn(obj, x):
            return obj.__dict__ | builtins.frozendict(b=x + 2, c=x)

        x = torch.randn(3)
        obj = Holder(x)
        result = torch.compile(fn, backend="eager", fullgraph=True)(obj, x)
        self.assertEqual(result, fn(obj, x))
        self.assertIs(type(result), dict)
        self.assertEqual(list(result), ["a", "b", "c"])
        self.assertIs(result["a"], obj.a)
        self.assertIs(result["c"], x)

    def test_missing_key_exception(self):
        def fn(x):
            mapping = builtins.frozendict(a=x)
            try:
                return mapping["missing"]
            except KeyError as error:
                return x + 1, error.args

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_constructed_hash_membership(self):
        def fn(x):
            return x + 1, builtins.frozendict(a=1) in {builtins.frozendict(a=1)}

        x = torch.ones(1)
        counter = CompileCounter()
        self.assertEqual(
            torch.compile(fn, backend=counter, fullgraph=True)(x), (x + 1, True)
        )
        self.assertEqual(counter.frame_count, 1)

    @parametrize("other_type", [dict, getattr(builtins, "frozendict", dict)])
    def test_equality_unequal_values(self, other_type):
        def fn(x):
            left = builtins.frozendict(a=1, b=2)
            right = other_type(a=1, b=3)
            return x + 1, left == right, right == left, left != right, right != left

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize(
        "iterable_type", [dict, getattr(builtins, "frozendict", dict), set, frozenset]
    )
    def test_fromkeys_container_inputs(self, iterable_type):
        def fn(x, keys):
            result = builtins.frozendict.fromkeys(keys, x + 1)
            return result, list(result)

        x = torch.randn(3)
        keys = iterable_type({"b": 0, "a": 1})
        result = torch.compile(fn, backend="eager", fullgraph=True)(x, keys)
        self.assertEqual(result, fn(x, keys))
        self.assertIs(type(result[0]), builtins.frozendict)
        self.assertIs(result[0]["a"], result[0]["b"])

    def test_fromkeys_mutated_set(self):
        def fn(x, keys):
            keys.add(1)
            keys.add(2)
            result = builtins.frozendict.fromkeys(keys)
            return x + next(iter(result)), tuple(result)

        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, {7}),
            fn(x, {7}),
        )

    @torch._dynamo.config.patch(allow_unspec_int_on_nn_module=True)
    def test_fromkeys_observes_hook_keys(self):
        def fn(x, module):
            detached = builtins.frozendict.fromkeys(module._forward_hooks)
            return x + (9 in detached)

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        for key in (2, 9, 2):
            module = torch.nn.Identity()
            module._forward_hooks = {key: lambda mod, args, output: output}
            self.assertEqual(compiled(x, module), fn(x, module))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("seeded", [False, True])
    def test_fromkeys_presizes_for_colliding_keys(self, seeded):
        class Key:
            def __init__(self, index, hash_value, calls):
                self.index = index
                self.hash_value = hash_value
                self.calls = calls

            def __hash__(self):
                return self.hash_value

            def __eq__(self, other):
                if isinstance(other, Key):
                    self.calls.append((self.index, other.index))
                return False

        class Mapping(dict):
            def __new__(cls, data=((-1, 0),)):
                return builtins.frozendict(data)

        def fn(x):
            calls = []
            keys = [Key(i, h, calls) for i, h in enumerate((2, 42, 42, 42, 16, 42))]
            source = dict.fromkeys(keys)
            calls.clear()
            cls = Mapping if seeded else builtins.frozendict
            result = cls.fromkeys(source)
            return x + len(result), tuple(calls)

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_fromkeys_after_bulk_set_update(self):
        def fn(x, keys, other):
            keys.update(other)
            result = builtins.frozendict.fromkeys(keys)
            return x + next(iter(result)), tuple(result)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager")
        self.assertEqual(compiled(x, {0, 1}, {0, 2, 16}), fn(x, {0, 1}, {0, 2, 16}))

    def test_fromkeys_does_not_compare_iterable_type(self):
        class Meta(type):
            def __eq__(cls, other):
                if other is builtins.frozendict:
                    raise RuntimeError("fromkeys must not compare types")
                return cls is other

            __hash__ = type.__hash__

        class Keys(list, metaclass=Meta):
            pass

        def fn(x, keys):
            return builtins.frozendict.fromkeys(keys, x + 1)

        x = torch.randn(3)
        keys = Keys(["b", "a"])
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, keys), fn(x, keys)
        )

    @parametrize("dict_constructor", [False, True])
    def test_fromkeys_streams_key_hashes(self, dict_constructor):
        class Mapping(dict):
            def __new__(cls, data=()):
                return builtins.frozendict(data)

        class Key:
            value = 1

            def __hash__(self):
                return self.value

        def fn(x):
            key = Key()

            def keys():
                yield key
                key.value = 2

            cls = Mapping if dict_constructor else builtins.frozendict
            result = cls.fromkeys(keys(), 7)
            return x + (key in result), key.value

        x = torch.ones(1)
        self.assertEqual(fn(x), (x, 2))
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_fromkeys_preserves_iterator_position(self):
        class Key:
            def __hash__(self):
                next(self.iterator, None)
                return 1

        def fn(x):
            key = Key()
            key.iterator = iter([key, "skipped"])
            mapping = builtins.frozendict.fromkeys(key.iterator, 7)
            return x + len(mapping)

        x = torch.ones(1)
        self.assertEqual(fn(x), x + 1)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_copy_and_fromkeys(self):
        def fn(x):
            mapping = builtins.frozendict(a=x)
            fromkeys = mapping.fromkeys(["b", "a", "b"], x + 1)
            return mapping.copy() is mapping, fromkeys

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(result, fn(x))
        self.assertTrue(result[0])
        self.assertEqual(list(result[1]), ["b", "a"])
        self.assertIs(result[1]["a"], result[1]["b"])

    def test_union_empty_hook_registry_identity(self):
        frozen = builtins.frozendict(v=1)

        def fn(x, module):
            result = frozen | module._forward_hooks
            return x + 1, result, result is frozen

        counter = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for kind in (dict, OrderedDict, dict):
            module = torch.nn.Identity()
            module._forward_hooks = kind()
            actual = compiled(x, module)
            self.assertEqual(actual, fn(x, module))
            self.assertIs(actual[1] is frozen, kind is dict)
        self.assertEqual(counter.frame_count, 2)

    @parametrize("mapping_type", [OrderedDict, defaultdict])
    @parametrize("reverse", [False, True])
    @parametrize("direct", [False, True])
    def test_union_preserves_mutable_mapping_type(self, mapping_type, reverse, direct):
        def fn(x):
            mapping = (
                defaultdict(int, a=x)
                if mapping_type is defaultdict
                else mapping_type(a=x)
            )
            frozen = builtins.frozendict(a=x + 1, b=x + 2)
            if direct:
                return mapping.__ror__(frozen) if reverse else mapping.__or__(frozen)
            return frozen | mapping if reverse else mapping | frozen

        x = torch.randn(3)
        expected = fn(x)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(result), type(expected))
        self.assertEqual(list(result), list(expected))
        self.assertEqual(result, expected)
        if isinstance(expected, defaultdict):
            self.assertIs(result.default_factory, int)

    def test_defaultdict_union_bypasses_update_override(self):
        class Mapping(defaultdict):
            def update(self, *args, **kwargs):
                raise RuntimeError("union must not call update override")

        def fn(x):
            return Mapping(int, a=x) | builtins.frozendict(b=x + 1)

        x = torch.randn(3)
        expected = fn(x)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(result), Mapping)
        self.assertIs(result.default_factory, int)
        self.assertEqual(result, expected)

    @parametrize("operation", [operator.eq, operator.or_])
    def test_input_dict_with_custom_new(self, operation):
        class Mapping(dict):
            def __new__(cls, *args, **kwargs):
                return super().__new__(cls)

        def fn(x, mapping):
            frozen = builtins.frozendict(a=x)
            return x + 1, operation(frozen, mapping)

        x = torch.randn(3)
        mapping = Mapping(a=x)
        self.assertEqual(torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping))

    def test_union_and_rebinding(self):
        def fn(x):
            left = builtins.frozendict(b=x, a=x + 1)
            right = {"a": x + 2, "c": x + 3}
            alias = left
            left |= right
            return (
                left,
                right | alias,
                alias,
                alias | {},
                builtins.frozendict() | alias,
                dict.__ror__({}, alias),
            )

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(result, fn(x))
        self.assertIs(type(result[0]), builtins.frozendict)
        self.assertIs(type(result[1]), dict)
        self.assertEqual(list(result[0]), ["b", "a", "c"])
        self.assertIs(result[2], result[3])
        self.assertIs(result[2], result[4])
        self.assertIsNot(result[0], result[2])
        self.assertIs(type(result[5]), builtins.frozendict)
        self.assertIsNot(result[5], result[2])

    @parametrize(
        "operation",
        [
            lambda d: d | builtins.frozendict(),
            lambda d: builtins.frozendict(a=0) | d,
            lambda d: builtins.frozendict.fromkeys(d),
        ],
    )
    def test_dict_key_guard_invalidation(self, operation):
        def fn(x, mapping):
            result = operation(mapping)
            return x + len(result), tuple(result)

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.randn(3)
        for mapping in ({}, {"a": 1}, {"a": 2}, {"a": 1, "b": 2}, {"c": 1, "d": 2}):
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 4)

    def test_union_preserves_key_comparisons(self):
        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                return 42

            def __eq__(self, other):
                self.calls += 1
                return self.calls > 1

        def fn(x):
            first, second = Key(), Key()
            mapping = builtins.frozendict([(first, x), (second, x + 1)])
            mapping = mapping | {"tail": x}
            return x + len(mapping), first.calls

        x = torch.ones(1)
        self.assertEqual(fn(x), (x + 3, 1))
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_equality_and_reflection(self):
        class Reflected:
            def __eq__(self, other):
                return len(other) == 2

        def fn(x):
            mapping = builtins.frozendict(a=x, b=1)
            same = {"b": 1, "a": x}
            return (
                x + (mapping == same),
                same == mapping,
                mapping != {"a": x},
                mapping == Reflected(),
            )

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("dict_side", [None, "left", "right"])
    @parametrize("change_hash", [False, True])
    def test_equality_preserves_stored_key_hashes(self, dict_side, change_hash):
        class Key:
            def __init__(self):
                self.value = 1
                self.calls = 0

            def __hash__(self):
                self.calls += 1
                return self.value

        def fn(x):
            key = Key()
            left = {key: 1} if dict_side == "left" else builtins.frozendict([(key, 1)])
            right = (
                {key: 1} if dict_side == "right" else builtins.frozendict([(key, 1)])
            )
            before = key.calls
            if change_hash:
                key.value = 2
            equal, unequal = left == right, left != right
            return x + 1, equal, unequal, key.calls - before

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(result, fn(x))
        self.assertEqual(result[1:], (True, False, 0))

    @parametrize("dict_side", [None, "left", "right"])
    def test_equality_looks_up_each_key_once(self, dict_side):
        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                return 42

            def __eq__(self, other):
                self.calls += 1
                return True

        def fn(x):
            first, second = Key(), Key()
            left = (
                {first: 1} if dict_side == "left" else builtins.frozendict([(first, 1)])
            )
            right = (
                {second: 1}
                if dict_side == "right"
                else builtins.frozendict([(second, 1)])
            )
            equal, unequal = left == right, left != right
            return x + 1, equal, unequal, first.calls + second.calls

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(result, fn(x))
        self.assertEqual(result[1:], (True, False, 2))

    @parametrize("wrap", [None, tuple, frozenset])
    def test_converted_mapping_method_key_hash_cannot_escape(self, wrap):
        def fn(x, mapping):
            return x + 1, hash(builtins.frozendict(mapping))

        key = time.time if wrap is None else wrap((time.time,))
        mapping = {key: 1}
        x = torch.ones(1)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Conversion of compile-time-only hash value"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping)
        torch._dynamo.reset()
        self.assertEqual(torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping))

    def test_converted_method_key_hash_ignores_receiver_contents(self):
        def fn(x, mapping):
            return x + 1, hash(builtins.frozendict(mapping))

        receiver = {"unrelated": object()}
        mapping = {receiver.get: 1}
        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    @parametrize("wrap", [tuple, frozenset])
    def test_builtin_method_hash_in_frozen_values_cannot_escape(self, wrap):
        def fn(x):
            return x + 1, hash(builtins.frozendict(a=wrap((time.time,))))

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Conversion of compile-time-only hash value"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1))

    @parametrize(
        "access",
        [
            "hash",
            "bound",
            "descriptor",
            "tuple",
            "proxy",
            "set",
            "slice",
            "dataclass",
            "cached",
        ],
    )
    def test_aot_process_dependent_hash(self, access):
        def fn(x):
            mapping = builtins.frozendict({(b"a",): 1})
            if access == "bound":
                value = mapping.__hash__()
            elif access == "descriptor":
                value = builtins.frozendict.__hash__(mapping)
            elif access == "tuple":
                value = hash((mapping,))
            elif access == "proxy":
                value = hash(mapping.keys().mapping)
            elif access == "set":
                value = hash(frozenset((mapping,)))
            elif access == "slice":
                value = hash(slice(mapping))
            elif access == "dataclass":
                value = hash(_FrozenHashBox(mapping))
            elif access == "cached":
                lookup = {mapping: 0}
                value = hash(mapping) + lookup[mapping]
            else:
                value = hash(mapping)
            return x + value % 4093

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
        ):
            compiled.aot_compile(((x,), {}))

    @parametrize("base", [tuple, frozenset, getattr(builtins, "frozendict", dict)])
    def test_aot_container_hash_override(self, base):
        class Key(base):
            def __hash__(self):
                return hash("process-local-salt")

        def fn(x, key):
            return x + hash(builtins.frozendict({1: key})) % 4093

        args = (torch.tensor(0), Key({1: 1}))
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(*args), fn(*args))
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
        ):
            compiled.aot_compile((args, {}))

    def test_aot_process_dependent_hash_comparison(self):
        def fn(x):
            first = hash(builtins.frozendict(a=time.time)) % 17
            second = hash(builtins.frozendict(b=time.time)) % 17
            return x + (first == second)

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
        ):
            compiled.aot_compile(((torch.tensor(0),), {}))

    def test_aot_frozen_hash_of_computed_integer(self):
        def fn(x):
            value = hash("process-local-salt")
            return x + hash(builtins.frozendict({1: value})) % 4093

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
        ):
            compiled.aot_compile(((x,), {}))

    @parametrize("portable", [False, True])
    def test_dataclass_hash_field_selection(self, portable):
        def fn(x):
            salted = builtins.frozendict(a=1)
            return x + hash(_HashFields(2, salted, salted, 7)) % 4093

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        if portable:
            compiled = compiled.aot_compile(((x,), {}))
        self.assertEqual(compiled(x), fn(x))

    @parametrize("salted", [False, True])
    def test_aot_frozen_hash_of_dataclass(self, salted):
        def fn(x):
            key = _FrozenHashBox("a" if salted else 1)
            return x + hash(builtins.frozendict({1: key})) % 4093

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        if salted:
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
            ):
                compiled.aot_compile(((x,), {}))
        else:
            self.assertEqual(compiled.aot_compile(((x,), {}))(x), fn(x))

    @parametrize("construct", [False, True])
    def test_aot_dataclass_hash_reads_property(self, construct):
        def fn(x, key):
            if construct:
                key = _PropertyHashBox(1)
            return x + hash(builtins.frozendict({1: key})) % 4093

        args = (torch.tensor(0), _PropertyHashBox(1))
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(*args), fn(*args))
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
        ):
            compiled.aot_compile((args, {}))

    @parametrize("shadow", [False, True])
    def test_aot_dataclass_hash_class_attribute(self, shadow):
        def fn(x):
            key = _ClassHashBox(1)
            if shadow:
                object.__setattr__(key, "salt", 7)
            return x + hash(builtins.frozendict({1: key})) % 4093

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x), fn(x))
        if shadow:
            self.assertEqual(compiled.aot_compile(((x,), {}))(x), fn(x))
        else:
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
            ):
                compiled.aot_compile(((x,), {}))

    @parametrize("origin", ["input", "computed", "nested_computed"])
    def test_aot_dataclass_hash_field_origin(self, origin):
        def fn(x, key):
            if origin != "input":
                value = hash("process-local-salt")
                key = _FrozenHashBox((value,) if origin == "nested_computed" else value)
            return x + hash(builtins.frozendict({1: key})) % 4093

        args = (torch.tensor(0), _FrozenHashBox(1))
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(*args), fn(*args))
        if origin == "input":
            self.assertEqual(compiled.aot_compile((args, {}))(*args), fn(*args))
        else:
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
            ):
                compiled.aot_compile((args, {}))

    @parametrize("conditional", [False, True])
    def test_aot_custom_dataclass_hash(self, conditional):
        class Conditional(_FrozenHashBox):
            def __hash__(self):
                if hash("salt") % 2:
                    return super().__hash__()
                return hash((self.value,))

        class Arithmetic(_FrozenHashBox):
            def __hash__(self):
                return super().__hash__() + hash("salt") % 2

        def fn(x, key):
            return x + hash(builtins.frozendict({1: key})) % 4093

        key = Conditional(1) if conditional else Arithmetic(1)
        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(compiled(x, key), fn(x, key))
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Process-dependent frozendict hash"
        ):
            compiled.aot_compile(((x, key), {}))

    @parametrize("case", ["inherited", "metadata", "identity"])
    def test_selected_dataclass_hash(self, case):
        @dataclass(frozen=True)
        class Base:
            value: int
            note: int = field(hash=False)

        @dataclass(frozen=True, eq=False)
        class Derived(Base):
            extra: int

        @dataclass(frozen=True)
        class Identity:
            value: int
            __hash__ = object.__hash__

        def fn(x, key):
            return x + 1, hash(key), hash(builtins.frozendict({1: key}))

        if case == "inherited":
            keys = (Derived(3, 4, 9),)
        elif case == "metadata":
            fields(Base)[1].hash = True
            keys = (Base(3, 4),)
        else:
            first, second = Identity(3), Identity(3)
            keys = (first, second, first)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        for key in keys:
            self.assertEqual(compiled(x, key), fn(x, key))
        if case == "identity":
            Identity.__hash__ = lambda self: 47
            self.assertEqual(compiled(x, first), fn(x, first))

    def test_aot_stable_hash_and_internal_key_hash(self):
        def fn(x):
            lookup = {builtins.frozendict(a=1): 2}
            value = hash(builtins.frozendict({(1, 2): 3.5}))
            return x + lookup[builtins.frozendict(a=1)] + value % 4093

        x = torch.tensor(0)
        compiled = torch.compile(fn, backend="eager", fullgraph=True).aot_compile(
            ((x,), {})
        )
        data = compiled.serialize(compiled).serialized_data
        restored = torch.compiler.load_compiled_function(io.BytesIO(data))
        self.assertEqual(restored(x), fn(x))

    def test_hash_and_container_keys(self):
        def fn(x):
            left = builtins.frozendict(a=1, b=(2, 3))
            right = builtins.frozendict(b=(2, 3), a=1)
            table = {left: x + 1}
            members = {left}
            return (
                hash(left),
                hash(right),
                table[right],
                right in members,
                hash(left.keys().mapping),
            )

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("value_type", [float, complex, tuple, frozenset])
    @parametrize("use_key", [False, True])
    def test_hash_nan_identity_guards(self, value_type, use_key):
        def make_mapping():
            value = float("nan")
            value = (
                value_type([value])
                if value_type in (tuple, frozenset)
                else value_type(value)
            )
            return builtins.frozendict({value: 1} if use_key else {"a": value})

        def fn(x, mapping):
            return x + 1, hash(mapping)

        first, second = make_mapping(), make_mapping()
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.ones(1)
        for mapping in (first, second, first):
            self.assertEqual(compiled(x, mapping), fn(x, mapping))
        self.assertEqual(counter.frame_count, 2)

    def test_failed_hash_retries_values_in_order(self):
        calls = []

        class Value:
            def __init__(self, name):
                self.name = name

            def __hash__(self):
                calls.append(self.name)
                if len(calls) == 2:
                    raise ValueError("second value")
                return 7

        def fn(x):
            mapping = builtins.frozendict(a=Value("a"), b=Value("b"))
            try:
                hash(mapping)
            except ValueError as error:
                message = str(error)
            return x + 1, message, hash(mapping), hash(mapping)

        x = torch.ones(1)
        expected = fn(x)
        self.assertEqual(calls, ["a", "b", "a", "b"])
        calls.clear()
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )
        self.assertEqual(calls, ["a", "b", "a", "b"])

    @parametrize(
        "alias",
        [
            subtest(lambda t: t, name="direct"),
            subtest(lambda t: t[:], name="full_slice"),
            subtest(lambda t: t + (), name="concat_empty"),
            subtest(lambda t: t * 1, name="repeat_once"),
            subtest(lambda t: (t[0],), name="distinct"),
        ],
    )
    def test_hash_shared_tuple_value(self, alias):
        def fn(x):
            key = _ChangingHashKey()
            shared = (key,)
            first = hash(builtins.frozendict(a=shared))
            second = hash(builtins.frozendict(a=alias(shared)))
            return x + key.calls, first, second

        x = torch.ones(1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        expected = fn(x)
        for _ in range(2):
            self.assertEqual(compiled(x), expected)
        self.assertEqual(counter.frame_count, 1)

    def test_hash_shared_tuple_key(self):
        depth = 8

        def fn(x):
            key = (0.5,)
            for _ in range(depth):
                key = (key, key)
            return x + 1, hash(builtins.frozendict([(key, 3)]))

        x = torch.ones(1)
        with patch.object(dicts, "mro_lookup", wraps=dicts.mro_lookup) as lookup:
            result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(result, fn(x))
        visits = sum(call.args == (tuple, "__hash__") for call in lookup.call_args_list)
        self.assertLessEqual(visits, 2 * (depth + 1))

    def test_hash_preexisting_tuple_value(self):
        def fn(x, shared):
            return x + 1, hash(builtins.frozendict(a=(shared,)))

        key = _ChangingHashKey()
        shared = (key,)
        hash(shared)
        compiled = torch.compile(fn, backend="eager")
        x = torch.ones(1)
        self.assertEqual(compiled(x, shared), fn(x, shared))
        self.assertEqual(key.calls, 1)

    def test_hash_collisions_and_cache(self):
        class Key:
            def __hash__(self):
                return 42

        class Value:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                self.calls += 1
                return 7

        def fn(x):
            value = Value()
            mapping = builtins.frozendict([(Key(), value), (Key(), value)])
            first = hash(mapping)
            second = hash(mapping)
            return x + value.calls, first, second

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_preexisting_custom_hash_cache(self):
        class Value:
            def __init__(self):
                self.value = 1

            def __hash__(self):
                return self.value

        value = Value()
        mapping = builtins.frozendict(a=value)
        original_hash = hash(mapping)
        value.value = 2

        def fn(x, mapping):
            return x + hash(mapping)

        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "cached a hash"):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.ones(1), mapping)
        self.assertEqual(hash(mapping), original_hash)

    @parametrize("use_key", [False, True])
    @parametrize("graph_break", [False, True])
    @parametrize("subclass", [False, True])
    @parametrize("metaclass", [False, True])
    def test_custom_hash_reconstruction(
        self, use_key, graph_break, subclass, metaclass
    ):
        class FrozenMapping(builtins.frozendict):
            pass

        mapping_type = FrozenMapping if subclass else builtins.frozendict

        class Value:
            def __init__(self):
                self.value = 1

            def __hash__(self):
                return self.value

        class Meta(type):
            def __hash__(cls):
                return cls.value

        class ClassValue(metaclass=Meta):
            value = 1

        def fn(x):
            value = ClassValue if metaclass else Value()
            value.value = 1
            mapping = mapping_type([(value, 1)] if use_key else [("a", value)])
            saved_hash = hash(mapping)
            value.value = 2
            if graph_break:
                torch._dynamo.graph_break()
            return x + 1, mapping, saved_hash

        x = torch.randn(3)
        if not graph_break:
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported, "stored key hashes"
            ):
                torch.compile(fn, backend="eager", fullgraph=True)(x)
        result, mapping, saved_hash = torch.compile(fn, backend="eager")(x)
        self.assertIs(type(mapping), mapping_type)
        self.assertEqual(result, x + 1)
        self.assertEqual(hash(mapping), saved_hash)

    @parametrize("operation", [lambda d: d | [], lambda d: d < {}, lambda d: hash(d)])
    def test_operator_errors(self, operation):
        def fn(x):
            mapping = builtins.frozendict(a=[])
            try:
                operation(mapping)
            except TypeError:
                return x + 1
            return x - 1

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))


@unittest.skipIf(not torch._has_frozendict, "requires builtins.frozendict")
@instantiate_parametrized_tests
class FrozenDictSubclassTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("override", [False, True])
    @parametrize("empty", [False, True])
    def test_repr_and_str(self, override, empty):
        class Frozen(builtins.frozendict):
            pass

        class Custom(Frozen):
            def __repr__(self):
                return "custom:" + super().__repr__()

            def __str__(self):
                return "custom str"

        def fn(x, mapping):
            return (
                x + 1,
                repr(mapping),
                str(mapping),
                builtins.frozendict.__repr__(mapping),
            )

        cls = Custom if override else Frozen
        mapping = cls({} if empty else {"a": 1})
        x = torch.ones(1)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    def test_repr_child_renames_frozen_subclass(self):
        class Frozen(builtins.frozendict):
            pass

        class Rename:
            def __repr__(self):
                Frozen.__name__ = "Changed"
                return "value"

        def fn(x, mapping):
            return x + 1, repr(mapping)

        x = torch.ones(1)
        mapping = Frozen(a=Rename())
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        expected = fn(x, mapping)
        for _ in range(2):
            Frozen.__name__ = "Frozen"
            self.assertEqual(compiled(x, mapping), expected)
            self.assertEqual(Frozen.__name__, "Changed")
        self.assertEqual(counter.frame_count, 1)

    def test_repr_uses_native_type_name(self):
        class Meta(type):
            @property
            def __name__(cls):
                return "spoof"

        class Frozen(builtins.frozendict, metaclass=Meta):
            pass

        def fn(x, mapping):
            return x + 1, repr(mapping), builtins.frozendict.__repr__(mapping)

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        for mapping in (Frozen(), Frozen(a=1)):
            for name in ("Frozen", "Changed", "Frozen"):
                type.__dict__["__name__"].__set__(Frozen, name)
                self.assertEqual(compiled(x, mapping), fn(x, mapping))

    @parametrize("copy", [False, True])
    def test_constructor_preserves_key_comparisons(self, copy):
        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                return 42

            def __eq__(self, other):
                self.calls += 1
                return self.calls > 1

        class Frozen(builtins.frozendict):
            pass

        def fn(x):
            first, second = Key(), Key()
            mapping = Frozen([(first, x), (second, x + 1)])
            if copy:
                mapping = mapping.copy()
            return x + len(mapping), first.calls

        x = torch.ones(1)
        self.assertEqual(fn(x), (x + 2, 1))
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_subclass_type_guard(self):
        class FrozenMapping(builtins.frozendict):
            def __getitem__(self, key):
                return super().__getitem__(key) + 1

        def fn(mapping):
            return mapping["a"] * 2

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x = torch.randn(3)
        for mapping_type in (builtins.frozendict, FrozenMapping):
            mapping = mapping_type(a=x)
            self.assertEqual(compiled(mapping), fn(mapping))
        self.assertEqual(counter.frame_count, 2)

    def test_subclass_attribute_guard(self):
        class FrozenMapping(builtins.frozendict):
            pass

        def fn(mapping):
            if mapping.tag == "first":
                return mapping["a"] + 1
            return mapping["a"] + 2

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        mapping = FrozenMapping(a=torch.randn(3))
        for tag in ("first", "second"):
            mapping.tag = tag
            self.assertEqual(compiled(mapping), fn(mapping))
        self.assertEqual(counter.frame_count, 2)

    def test_fromkeys_seed_mapping_overrides(self):
        class Seeded(builtins.frozendict):
            def __new__(cls, data=None):
                return super().__new__(cls, {"seed": 5} if data is None else data)

            def __iter__(self):
                return iter(self.keys())

            def keys(self):
                return ["virtual"]

            def __getitem__(self, key):
                return 7

        def fn(x):
            result = Seeded.fromkeys(["b", "a", "b"], x)
            return result, list(builtins.frozendict.items(result))

        x = torch.randn(3)
        result, items = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(result), Seeded)
        self.assertEqual(items, [("virtual", 7), ("b", x), ("a", x)])
        self.assertEqual(items, fn(x)[1])

    def test_construction_attributes_and_reconstruction(self):
        class FrozenMapping(builtins.frozendict):
            def __new__(cls, value):
                return super().__new__(cls, value=value)

            def __init__(self, value):
                self.tag = "initial"

        def fn(x):
            mapping = FrozenMapping(x + 1)
            mapping.tag = "updated"
            return mapping, mapping.copy(), mapping.keys().mapping

        x = torch.randn(3)
        result, copied, proxy = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(result), FrozenMapping)
        self.assertEqual(result["value"], x + 1)
        self.assertEqual(result.tag, "updated")
        self.assertIs(type(copied), builtins.frozendict)
        self.assertIs(proxy["value"], result["value"])

    @parametrize("bound", [False, True])
    @parametrize("custom_meta", [False, True])
    def test_base_descriptor_overridden_arity(self, bound, custom_meta):
        calls = []

        class BaseMeta(type):
            @property
            def display_name(cls):
                calls.append("property")
                return type.__getattribute__(cls, "__qualname__") + ".Visible"

        class Meta(BaseMeta):
            def __getattribute__(cls, name):
                if name == "__qualname__":
                    calls.append("lookup")
                    name = "display_name"
                return type.__getattribute__(cls, name)

        class Mapping(builtins.frozendict, metaclass=Meta if custom_meta else type):
            def __getitem__(self, key):
                return -1

        def fn(x, owner):
            try:
                if bound:
                    builtins.frozendict.__getitem__.__get__(owner)("a", "b")
                else:
                    builtins.frozendict.__getitem__(owner, "a", "b")
            except TypeError as error:
                return x + 1, str(error)
            return x - 1, ""

        x, owner = torch.ones(1), Mapping(a=1)
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        lookup = Meta.__getattribute__
        for name, intercept in (
            ("Before", False),
            ("Before", True),
            ("After", True),
            ("Before", True),
        ):
            if custom_meta:
                Meta.__getattribute__ = lookup if intercept else type.__getattribute__
            Mapping.__qualname__ = name
            calls.clear()
            expected = fn(x, owner)
            expected_calls = calls.copy()
            calls.clear()
            self.assertEqual(compiled(x, owner), expected)
            self.assertEqual(calls, expected_calls)
        expected_frames = 2 + int(custom_meta) if bound else 1
        self.assertEqual(counter.frame_count, expected_frames)

    @parametrize(
        "lookup", ["descriptor", "class_descriptor", "fallback", "fallback_raises"]
    )
    def test_bound_arity_metaclass_lookup(self, lookup):
        calls = []

        class DisplayName:
            def __get__(self, obj, owner):
                calls.append("class" if obj is None else "metaclass")
                return f"Visible{len(calls)}"

        class Meta(type):
            if lookup != "class_descriptor":
                display = DisplayName()

            def __getattribute__(cls, name):
                if name == "__qualname__":
                    calls.append("primary")
                    if lookup in ("descriptor", "class_descriptor"):
                        return type.__getattribute__(cls, "display")
                    raise AttributeError(name)
                return type.__getattribute__(cls, name)

            def __getattr__(cls, name):
                if name == "__qualname__":
                    calls.append("fallback")
                    if lookup == "fallback":
                        return type.__getattribute__(cls, "display")
                raise AttributeError(f"missing {name}")

        class Mapping(builtins.frozendict, metaclass=Meta):
            if lookup == "class_descriptor":
                display = DisplayName()

            def __getitem__(self, key):
                return 0

        def fn(x, obj):
            try:
                builtins.frozendict.__getitem__.__get__(obj)(1, 2)
            except TypeError as error:
                return x + 1, str(error)
            except AttributeError as error:
                return x + 2, str(error)

        x, obj = torch.zeros(1), Mapping()
        expected = fn(x, obj)
        expected_calls = calls.copy()
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            calls.clear()
            self.assertEqual(compiled(x, obj), expected)
            self.assertEqual(calls, expected_calls)
        self.assertEqual(counter.frame_count, 1)
        if lookup == "class_descriptor":

            class MetaDisplay(DisplayName):
                def __set__(self, instance, value):
                    raise AssertionError

            Meta.display = MetaDisplay()
            for data_descriptor in (True, False):
                if not data_descriptor:
                    del MetaDisplay.__set__
                calls.clear()
                expected = fn(x, obj)
                expected_calls = calls.copy()
                calls.clear()
                self.assertEqual(compiled(x, obj), expected)
                self.assertEqual(calls, expected_calls)

    def test_bound_arity_qualname_string_callback(self):
        calls = []

        class Name(str):
            __slots__ = ()

            def __str__(self):
                calls.append("str")
                return "Visible"

        name = Name("stored")

        class Meta(type):
            def __getattribute__(cls, attr):
                if attr == "__qualname__":
                    return name
                return type.__getattribute__(cls, attr)

        class Mapping(builtins.frozendict, metaclass=Meta):
            def __getitem__(self, key):
                return 0

        def fn(x, obj):
            try:
                builtins.frozendict.__getitem__.__get__(obj)(1, 2)
            except TypeError as error:
                return x + 1, str(error)

        x, obj = torch.ones(1), Mapping()
        expected = fn(x, obj)
        self.assertEqual(calls, ["str"])
        calls.clear()
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "qualified name with custom string conversion",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x, obj)
        self.assertEqual(calls, [])
        compiled = torch.compile(fn, backend="eager")
        for _ in range(2):
            calls.clear()
            self.assertEqual(compiled(x, obj), expected)
            self.assertEqual(calls, ["str"])

    def test_bound_arity_raw_type_name(self):
        class Meta(type):
            def __getattribute__(cls, name):
                if name == "__name__":
                    return "spoofed"
                if name == "__qualname__":
                    return type.__getattribute__(cls, "__name__")
                return type.__getattribute__(cls, name)

        class Mapping(builtins.frozendict, metaclass=Meta):
            def __getitem__(self, key):
                return 0

        def fn(x, obj):
            try:
                builtins.frozendict.__getitem__.__get__(obj)(1, 2)
            except TypeError as error:
                return x + 1, str(error)

        x, obj = torch.ones(1), Mapping()
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for name in ("Before", "After", "Before"):
            Mapping.__name__ = name
            self.assertEqual(compiled(x, obj), fn(x, obj))
        self.assertEqual(counter.frame_count, 2)

    @parametrize(
        "kind",
        [
            "meta_property",
            "class_property",
            "stored_fget",
            "missing_fget",
            "descriptor",
        ],
    )
    def test_bound_arity_descriptor_slots(self, kind):
        calls = []

        class DisplayProperty(property):
            def __get__(self, obj, owner):
                calls.append("get")
                return "Visible"

        class ShadowProperty(property):
            @property
            def fget(self):
                return lambda cls: "Shadow"

        def stored(cls):
            calls.append("get")
            return "Visible"

        class DescriptorMeta(type):
            def __hash__(cls):
                calls.append("hash")
                return type.__hash__(cls)

        class DisplayDescriptor(metaclass=DescriptorMeta):
            def __get__(self, obj, owner):
                calls.append("get")
                return "Visible"

        class Meta(type):
            if kind == "meta_property":
                display = DisplayProperty(lambda cls: "fget")
            elif kind == "stored_fget":
                display = ShadowProperty(stored)
            elif kind == "missing_fget":
                display = property()
            elif kind == "descriptor":
                display = DisplayDescriptor()

            def __getattribute__(cls, name):
                if name == "__qualname__":
                    try:
                        return type.__getattribute__(cls, "display")
                    except AttributeError as error:
                        calls.append(str(error))
                        raise
                return type.__getattribute__(cls, name)

        class Mapping(builtins.frozendict, metaclass=Meta):
            if kind == "class_property":
                display = DisplayProperty()

            def __getitem__(self, key):
                return 0

        prop = Meta.__dict__.get("display")

        def fn(x, obj, rename=False):
            if rename:
                prop.__name__ = "inside"
                Meta.__qualname__ = "RenamedMeta"
            try:
                builtins.frozendict.__getitem__.__get__(obj)(1, 2)
            except TypeError as error:
                return x + 1, str(error)

        x, obj = torch.ones(1), Mapping()
        expected = fn(x, obj)
        expected_calls = calls.copy()
        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for _ in range(2):
            calls.clear()
            self.assertEqual(compiled(x, obj), expected)
            self.assertEqual(calls, expected_calls)
        self.assertEqual(counter.frame_count, 1)
        if kind == "missing_fget":
            other = Mapping()
            for receiver, name in ((other, "display"), (other, "renamed")):
                Meta.__dict__["display"].__name__ = name
                calls.clear()
                expected = fn(x, receiver)
                expected_calls = calls.copy()
                calls.clear()
                self.assertEqual(compiled(x, receiver), expected)
                self.assertEqual(calls, expected_calls)
            self.assertEqual(counter.frame_count, 3)
            calls.clear()
            actual = compiled(x, other, True)
            self.assertEqual(
                calls, ["property 'inside' of 'RenamedMeta' object has no getter"]
            )
            self.assertEqual(actual, fn(x, other, True))
            del prop.__name__
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported,
                "Missing property getter with unguardable metadata",
            ):
                compiled(x, other)
            self.assertEqual(torch.compile(fn, backend="eager")(x, other), fn(x, other))
        if kind == "stored_fget":
            property.__init__(Meta.__dict__["display"], lambda cls: "Replaced")
            self.assertEqual(compiled(x, obj), fn(x, obj))
            self.assertEqual(counter.frame_count, 2)

    def test_overrides_and_base_descriptors(self):
        class FrozenMapping(builtins.frozendict):
            def __getitem__(self, key):
                return super().__getitem__(key) + 1

            def __len__(self):
                return 10

            def __contains__(self, key):
                return False

            def __missing__(self, key):
                return 99

            def __ror__(self, other):
                return "reflected"

        def fn(x, mapping):
            return (
                "a" in mapping,
                builtins.frozendict.__contains__(mapping, "a"),
                mapping["a"],
                builtins.frozendict.__getitem__(mapping, "a"),
                mapping["missing"],
                len(mapping),
                {} | mapping,
                x + 1,
            )

        x = torch.randn(3)
        mapping = FrozenMapping(a=x)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    @parametrize("construct", [False, True])
    @parametrize("override_iter", [False, True])
    def test_constructor_mapping_overrides(self, construct, override_iter):
        class FrozenMapping(builtins.frozendict):
            def keys(self):
                return ["virtual"]

            def __getitem__(self, key):
                return builtins.frozendict.__getitem__(self, "a") + 1

        if override_iter:
            FrozenMapping.__iter__ = lambda self: iter(["virtual"])

        def fn(x, source):
            if construct:
                source = FrozenMapping(a=x)
            return (
                builtins.frozendict(source),
                builtins.frozendict(b=x) | source,
                source.copy(),
                source | {},
                dict(source),
            )

        x = torch.randn(3)
        source = FrozenMapping(a=x)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x, source)
        self.assertEqual(result, fn(x, source))
        self.assertIs(type(result[4]), dict)
        for index in (0, 2, 3):
            self.assertIs(type(result[index]), builtins.frozendict)
            self.assertEqual(
                list(result[index]), ["virtual"] if override_iter else ["a"]
            )

    def test_empty_subclass_copy(self):
        class FrozenMapping(builtins.frozendict):
            def __iter__(self):
                return iter(["virtual"])

            def keys(self):
                raise RuntimeError("empty copies must not call keys")

        def fn(x):
            mapping = FrozenMapping()
            return x + 1, mapping.copy(), mapping | {}

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    @parametrize("construct", [False, True])
    def test_missing_uses_special_lookup(self, construct):
        class FrozenMapping(builtins.frozendict):
            def __missing__(self, key):
                return 99

            def __getattribute__(self, name):
                if name == "__missing__":
                    raise RuntimeError("instance lookup must not run")
                return super().__getattribute__(name)

        def fn(x, mapping):
            if construct:
                mapping = builtins.frozendict.__new__(FrozenMapping, a=x)
            return x + mapping["missing"]

        x = torch.randn(3)
        mapping = FrozenMapping(a=x)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping),
            fn(x, mapping),
        )

    @parametrize("name", ["keys", "values", "items"])
    def test_base_view_reconstruction(self, name):
        class FrozenMapping(builtins.frozendict):
            def keys(self):
                return ["override"]

            values = items = keys

        def fn(x):
            mapping = FrozenMapping(a=x + 1)
            return mapping, getattr(builtins.frozendict, name)(mapping)

        x = torch.randn(3)
        mapping, view = torch.compile(fn, backend="eager", fullgraph=True)(x)
        expected = getattr(builtins.frozendict, name)(mapping)
        self.assertIs(type(view), type(expected))
        self.assertEqual(list(view), list(expected))
        self.assertIs(view.mapping["a"], mapping["a"])

    def test_fromkeys_non_frozen_constructor_result(self):
        class Mapping(builtins.frozendict):
            def __new__(cls):
                return {}

        def fn(x):
            return Mapping.fromkeys(iter(["b", "a", "b"]), x + 1)

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(result), dict)
        self.assertEqual(list(result), ["b", "a"])
        self.assertEqual(result, fn(x))

    def test_fromkeys_preserves_initial_contents(self):
        class Seeded(builtins.frozendict):
            def __new__(cls, data=()):
                return super().__new__(cls, {"seed": 5} | dict(data))

        def fn(x):
            return Seeded.fromkeys(["b", "a", "b"], x)

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(result), Seeded)
        self.assertEqual(list(result), ["seed", "b", "a"])
        self.assertEqual(result, fn(x))

    def _check_seeded_fromkeys(self, cls, run, x):
        def fn(x):
            return run(x, cls.fromkeys)

        expected = fn(x)
        polyfill = partial(torch._dynamo.polyfills.frozendict_fromkeys, cls)
        self.assertEqual(run(x, polyfill), expected)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )
        return expected

    @parametrize(
        "iterable_type",
        [list, iter, dict, getattr(builtins, "frozendict", dict), set, frozenset],
    )
    def test_fromkeys_seed_comparison_order(self, iterable_type):
        state = {"seed_seen": False}

        class Key:
            def __init__(self, name):
                self.name = name

            def __hash__(self):
                return 42

            def __eq__(self, other):
                if self.name == "seed":
                    state["seed_seen"] = True
                return self.name == "a" and other.name == "b" and not state["seed_seen"]

        class Seeded(builtins.frozendict):
            def __new__(cls, data=None):
                if data is None:
                    data = [(Key("seed"), 0)]
                return super().__new__(cls, data)

        def run(x, fromkeys):
            state["seed_seen"] = True
            keys = iterable_type({Key("a"): 0, Key("b"): 0})
            state["seed_seen"] = False
            result = fromkeys(keys, x)
            return x + len(result), [key.name for key in result]

        x = torch.randn(3)
        result = self._check_seeded_fromkeys(Seeded, run, x)
        self.assertEqual(result, (x + 3, ["seed", "a", "b"]))

    @parametrize(
        "iterable_type", [dict, getattr(builtins, "frozendict", dict), set, frozenset]
    )
    def test_fromkeys_seed_preserves_key_hashes(self, iterable_type):
        class Key:
            def __init__(self):
                self.calls = 0

            def __hash__(self):
                self.calls += 1
                return 7

        class Seeded(builtins.frozendict):
            def __new__(cls, data=None):
                return super().__new__(cls, {"seed": 5} if data is None else data)

        def run(x, fromkeys):
            key = Key()
            keys = iterable_type({key: 1})
            calls = key.calls
            result = fromkeys(keys, x)
            return x + len(result), key.calls - calls

        x = torch.randn(3)
        result = self._check_seeded_fromkeys(Seeded, run, x)
        self.assertEqual(result, (x + 2, 0))

    @parametrize(
        "iterable_type",
        [list, iter, dict, getattr(builtins, "frozendict", dict), set, frozenset],
    )
    def test_fromkeys_seed_comparison_error(self, iterable_type):
        class Key:
            def __hash__(self):
                return 42

            def __eq__(self, other):
                raise RuntimeError("seed collision")

        class Seeded(builtins.frozendict):
            def __new__(cls, data=None):
                return super().__new__(cls, {Key(): 5} if data is None else data)

        def run(x, fromkeys):
            keys = iterable_type({Key(): 0})
            try:
                fromkeys(keys, x)
            except RuntimeError as error:
                return x + 1, error.args
            return x - 1, ()

        x = torch.randn(3)
        result = self._check_seeded_fromkeys(Seeded, run, x)
        self.assertEqual(result, (x + 1, ("seed collision",)))

    @parametrize("custom_error", [False, True])
    def test_fromkeys_seed_hash_error_context(self, custom_error):
        class HashError(TypeError):
            pass

        error_type = HashError if custom_error else TypeError

        class Key:
            def __hash__(self):
                raise error_type("bad hash")

        class Seeded(builtins.frozendict):
            def __new__(cls, data=None):
                return super().__new__(cls, {"seed": 5} if data is None else data)

        def run(x, fromkeys):
            try:
                fromkeys(iter([Key()]), x)
            except TypeError as error:
                return x + 1, error.args, type(error) is error_type
            return x - 1, (), False

        x = torch.randn(3)
        result = self._check_seeded_fromkeys(Seeded, run, x)
        self.assertEqual(result[0], x + 1)
        self.assertTrue(result[2])
        if custom_error:
            self.assertEqual(result[1], ("bad hash",))
        else:
            self.assertIn("as a frozendict key (bad hash)", result[1][0])

    @parametrize("instance", [False, True])
    def test_fromkeys_inherited_new_init_calls(self, instance):
        class FrozenMapping(builtins.frozendict):
            calls = []

            def __init__(self, *args):
                self.calls.append(len(args))

        receiver = FrozenMapping({"seed": 1}) if instance else FrozenMapping
        FrozenMapping.calls.clear()

        def fn(x):
            return receiver.fromkeys(["b", "a", "b"], x + 1)

        x = torch.randn(3)
        expected = fn(x)
        self.assertEqual(FrozenMapping.calls, [0, 1])
        FrozenMapping.calls.clear()
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(FrozenMapping.calls, [0, 1])
        self.assertIs(type(result), FrozenMapping)
        self.assertEqual(result, expected)

    def test_fromkeys_inherited_new_zero_arg_init(self):
        class FrozenMapping(builtins.frozendict):
            calls = []

            def __init__(self):
                self.calls.append(0)

        def fn(x):
            try:
                FrozenMapping.fromkeys(["a"], x)
            except TypeError:
                return x + 1
            return x - 1

        x = torch.randn(3)
        expected = fn(x)
        self.assertEqual(expected, x + 1)
        self.assertEqual(FrozenMapping.calls, [0])
        FrozenMapping.calls.clear()
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )
        self.assertEqual(FrozenMapping.calls, [0])

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    @parametrize("construct", [False, True])
    def test_autograd_items_override(self, construct):
        class FrozenMapping(builtins.frozendict):
            def items(self):
                return [("right", self["y"]), ("left", self["x"])]

        def fn(x, y, inputs):
            if construct:
                inputs = FrozenMapping(x=x, y=y)
            return torch.autograd.grad((x * x + 3 * y).sum(), inputs)

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3, requires_grad=True)
        inputs = FrozenMapping(x=x, y=y)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x, y, inputs)
        self.assertIs(type(result), dict)
        self.assertEqual(list(result), ["right", "left"])
        self.assertEqual(result, fn(x, y, inputs))
        self.assertEqual(result["right"], torch.full_like(y, 3))
        self.assertEqual(result["left"], 2 * x)

    @torch._dynamo.config.patch(trace_autograd_ops=True)
    @parametrize("construct", [False, True])
    @parametrize("override", ["items", "values", "both"])
    def test_backward_mapping_overrides(self, construct, override):
        class FrozenMapping(builtins.frozendict):
            def items(self):
                if override in ("items", "both"):
                    return [("x", self["x"])]
                return super().items()

            def values(self):
                if override in ("values", "both"):
                    return [self["y"]]
                return super().values()

        def fn(x, y, inputs):
            if construct:
                inputs = FrozenMapping(x=x, y=y)
            (x * x + 3 * y).sum().backward(inputs=inputs)
            return x.grad, y.grad

        def run(fn):
            x = torch.randn(3, requires_grad=True)
            y = torch.randn(3, requires_grad=True)
            result = fn(x, y, FrozenMapping(x=x, y=y))
            expected_x = 2 * x if override == "items" else None
            self.assertEqual(result, (expected_x, torch.full_like(y, 3)))

        run(fn)
        run(torch.compile(fn, backend="eager", fullgraph=True))

    @parametrize_pytree_module
    def test_registered_pytree_subclass(self, pytree):
        class FrozenMapping(builtins.frozendict):
            pass

        python_pytree.register_pytree_node(
            FrozenMapping,
            lambda d: (list(d.values()), list(d.keys())),
            lambda values, keys: FrozenMapping(zip(keys, values)),
        )
        self.addCleanup(python_pytree._deregister_pytree_node, FrozenMapping)

        def fn(x):
            mapping = FrozenMapping(b=x + 1, a=x * 2)
            kwargs = {"namespace": "torch"} if pytree.__name__ == "optree" else {}
            leaves, spec = pytree.tree_flatten(mapping, **kwargs)
            leaves = [value.sin() for value in leaves]
            if pytree.__name__ == "optree":
                return pytree.tree_unflatten(spec, leaves)
            return pytree.tree_unflatten(leaves, spec)

        x = torch.randn(3)
        result = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertIs(type(result), FrozenMapping)
        self.assertEqual(result, fn(x))
        self.assertEqual(list(result), ["b", "a"])


if __name__ == "__main__":
    torch._dynamo.test_case.run_tests()
