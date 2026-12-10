# Owner(s): ["module: dynamo"]

import builtins
import enum
import gc
import io
import operator
import types
import unittest
from collections import defaultdict, namedtuple, OrderedDict
from unittest.mock import Mock, patch

import torch
import torch._dynamo.test_case
import torch.utils._pytree as python_pytree
from torch._dynamo.symbolic_convert import InstructionTranslator
from torch._dynamo.testing import CompileCounter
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

    @parametrize("operation", ["update", "copy", "frozendict"])
    def test_merge_cross_owner_iteration_descriptor(self, operation):
        class Mapping(dict):
            __iter__ = builtins.frozendict.__iter__

            def keys(self):
                return ["b"]

            def __getitem__(self, key):
                return 2

        def fn(x, mapping):
            if operation == "update":
                result = {}
                result.update(mapping)
            elif operation == "copy":
                result = dict.copy(mapping)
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
        self.assertEqual(torch.compile(fn, backend="eager")(x, view), fn(x, view))
        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported dictionary view owner"
        ):
            strict(x, view)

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

    def test_unmodeled_subclass_base_descriptor(self):
        class Mapping(builtins.frozendict):
            pass

        def fn(x, owner):
            return x + builtins.frozendict.get(owner, "a")

        x, owner = torch.ones(1), Mapping(a=4)
        self.assertEqual(torch.compile(fn, backend="eager")(x, owner), fn(x, owner))
        torch._dynamo.reset()
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(fn, backend="eager", fullgraph=True)(x, owner)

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

    @parametrize("mapping_input", [False, True])
    @parametrize("key_error", ["unhashable", "custom", "subclass"])
    def test_constructor_key_type_errors(self, mapping_input, key_error):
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
            source = Mapping(key, x) if mapping_input else [(key, x)]
            try:
                builtins.frozendict(source)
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
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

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

    @parametrize("mapping_type", [dict, OrderedDict, defaultdict])
    @parametrize("name", ["__eq__", "__ne__", "__or__", "__ror__"])
    @parametrize("subclass", [False, True])
    def test_dict_descriptors(self, mapping_type, name, subclass):
        class Mapping(builtins.frozendict):
            pass

        def fn(x, mapping):
            return x + 1, getattr(mapping_type, name)(mapping_type(a=x), mapping)

        x = torch.randn(3)
        mapping = (Mapping if subclass else builtins.frozendict)(a=x)
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "frozendict"):
            torch.compile(fn, backend="eager", fullgraph=True)(x, mapping)
        self.assertEqual(torch.compile(fn, backend="eager")(x, mapping), fn(x, mapping))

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

    def test_missing_key_exception(self):
        def fn(x):
            mapping = builtins.frozendict(a=x)
            try:
                return mapping["missing"]
            except KeyError as error:
                return x + 1, error.args

        x = torch.randn(3)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_constructed_hash_requires_operators(self):
        def fn(x):
            return x + 1, builtins.frozendict(a=1) in {builtins.frozendict(a=1)}

        x = torch.ones(1)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "frozendict operators"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    @parametrize("base_type", [dict, OrderedDict, defaultdict])
    def test_fromkeys_dict_constructor_returns_frozendict(self, base_type):
        class Mapping(base_type):
            def __new__(cls, data=()):
                return builtins.frozendict(data)

        def fn(x):
            return Mapping.fromkeys("ab", x)

        x = torch.ones(1)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "_frozendict_fromkeys"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        result = torch.compile(fn, backend="eager")(x)
        self.assertIs(type(result), builtins.frozendict)
        self.assertEqual(result, fn(x))


if __name__ == "__main__":
    torch._dynamo.test_case.run_tests()
