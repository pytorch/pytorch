# Owner(s): ["module: dynamo"]

from unittest import mock

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch.nn as nn
from torch._dynamo.source import (
    AttrSource,
    DictViewSource,
    FrozenDictItemsSource,
    GetItemSource,
    GlobalSource,
    is_from_local_source,
    LocalSource,
    TypeDictSource,
    TypeMROSource,
)
from torch._dynamo.testing import CompileCounter
from torch.testing._internal.common_utils import HardwareClassification


class CausalLMOutputWithPast:
    value = 5


class _SlotsStats:
    __slots__ = ("steps",)
    scale = 3

    @property
    def offset(self):
        return self.steps + 2

    def __init__(self):
        self.steps = 0


_const_stats = _SlotsStats()
_global_stats = _SlotsStats()


@torch._dynamo.assume_constant_result
def _get_const_stats():
    return _const_stats


class SourceTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_constant_result_slot_write(self):
        def fn(x):
            _get_const_stats().steps = 1
            return x * 2

        x = torch.ones(1)
        with mock.patch.object(_const_stats, "steps", 0):
            self.assertEqual(
                torch.compile(fn, backend="eager", fullgraph=True)(x), x * 2
            )
            self.assertEqual(_const_stats.steps, 1)

    def test_constant_result_property_then_global_alias(self):
        def fn(x):
            return x * _get_const_stats().offset + _const_stats.offset

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_constant_result_property_and_local_alias(self):
        def constant_first(x, obj):
            return x * _get_const_stats().offset + obj.offset

        def local_first(x, obj):
            return x * obj.offset + _get_const_stats().offset

        x, other = torch.tensor(3), _SlotsStats()
        other.steps = 7
        for fn, fullgraph in ((constant_first, False), (local_first, True)):
            compiled = torch.compile(fn, backend="eager", fullgraph=fullgraph)
            for obj in (_const_stats, other, _const_stats):
                self.assertEqual(compiled(x, obj), fn(x, obj))

    def test_constant_result_inherited_staticmethod(self):
        class Base:
            @staticmethod
            def offset(x):
                return x + 5

        class Child(Base):
            pass

        @torch._dynamo.assume_constant_result
        def get_cls():
            return Child

        def fn(x):
            return get_cls().offset(x)

        x = torch.ones(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    def test_constant_result_and_global_read_same_class_attr(self):
        def fn(x):
            return x + _get_const_stats().scale + _global_stats.scale

        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with mock.patch.object(_SlotsStats, "scale", x + 2):
            self.assertEqual(compiled(x), fn(x))
            _SlotsStats.scale = x + 8
            self.assertEqual(compiled(x), fn(x))

    def test_constant_result_in_reuse_hash_fn(self):
        def hash_fn(x):
            ordinary = _global_stats.scale
            constant = _get_const_stats().scale
            return int(ordinary is None or constant is None)

        @torch.compiler.nested_compile_region(reuse_hash_fn=hash_fn)
        def region(x):
            return x * 2

        def fn(x, obj):
            return region(x) + obj.scale

        obj = _SlotsStats()
        x = torch.ones(1)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with mock.patch.object(_SlotsStats, "scale", 3):
            self.assertEqual(compiled(x, obj), fn(x, obj))
            _SlotsStats.scale = 9
            self.assertEqual(compiled(x, obj), fn(x, obj))

    def test_property_setter_guards_replacement(self):
        class Box:
            @property
            def value(self):
                return self._value

            @value.setter
            def value(self, value):
                self._value = value

        def fn(x, box):
            box.value = 3
            return x + box.value

        counter = CompileCounter()
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        x, box = torch.ones(1), Box()
        self.assertEqual(compiled(x, box), x + 3)
        self.assertEqual(box.value, 3)
        self.assertEqual(counter.frame_count, 1)

        def replacement(self, value):
            self._value = value + 4

        Box.value = Box.value.setter(replacement)
        self.assertEqual(compiled(x, box), x + 7)
        self.assertEqual(box.value, 7)
        self.assertEqual(counter.frame_count, 2)

    def test_raw_and_visible_mro_guard_names(self):
        class Meta(type):
            __mro__ = ("shadow",)

        class Child(metaclass=Meta):
            pass

        base = LocalSource("cls")
        scope = {"L": {"cls": Child}}
        visible = AttrSource(base, "__mro__")
        raw = TypeMROSource(base)
        # Guard managers use these expressions as cache keys.
        self.assertNotEqual(visible.name, raw.name)
        self.assertEqual(visible.get_value(scope, {}, {}), ("shadow",))
        self.assertEqual(raw.get_value(scope, {}, {}), (Child, object))

    def test_dict_keys_snapshot_cannot_create_guards(self):
        source = DictViewSource(LocalSource("mapping"), "keys")
        with self.assertRaisesRegex(NotImplementedError, "codegen-only"):
            source.make_guard(lambda _: None)

    def test_type_dict_source_bypasses_metaclass_getattribute(self):
        class Meta(type):
            def __getattribute__(cls, name):
                if name == "__dict__":
                    raise AssertionError("type dictionary lookup must bypass metaclass")
                return type.__getattribute__(cls, name)

        class Key(metaclass=Meta):
            value = object()

        source = TypeDictSource(LocalSource("cls"))
        cache = {}
        scope = {"L": {"cls": Key}}
        namespace = source.get_value(scope, {}, cache)
        self.assertIs(type(namespace), dict)
        self.assertIs(namespace["value"], Key.value)
        self.assertIs(source.get_value(scope, {}, cache), namespace)

    def test_frozendict_items_source(self):
        mapping, key, value = object(), object(), torch.randn(2)
        source = FrozenDictItemsSource(LocalSource("mapping"))
        globals = {"L": {"mapping": mapping}}
        cache = {}
        # Exercise source resolution on Python versions without frozendict.
        with mock.patch(
            "torch._dynamo.source.utils.frozendict_items", return_value=[(key, value)]
        ):
            item_source = GetItemSource(source, 0)
            self.assertIs(
                GetItemSource(item_source, 0).get_value(globals, {}, cache), key
            )
            self.assertIs(
                GetItemSource(item_source, 1).get_value(globals, {}, cache), value
            )
            self.assertIs(source.get_value(globals, {}, cache), cache[source])

    def test_is_local(self):
        x_src = LocalSource("x")
        y_src = GlobalSource("y")

        attr_x_a = AttrSource(x_src, "a")
        attr_y_b = AttrSource(y_src, "b")

        self.assertTrue(is_from_local_source(attr_x_a))
        self.assertEqual(is_from_local_source(attr_y_b), False)

    def test_property_closure(self):
        def external_property():
            closed_value = 7

            def internal_function(self):
                return closed_value

            return internal_function

        class Elements:
            myprop = property(external_property())

        def func(elements):
            if not elements.myprop:
                return torch.tensor([1, 2, 3])
            else:
                return torch.tensor([4, 5, 6])

        e = Elements()
        a = func(e)
        b = torch.compile(func, backend="eager", fullgraph=True)(e)
        self.assertEqual(a, b)

    def test_supported_nodes(self):
        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.x = torch.randn(10, 10)

            def forward(self):
                if (
                    torch.utils._pytree.SUPPORTED_NODES[CausalLMOutputWithPast].type
                    is int
                ):
                    x = torch.sin(self.x)
                else:
                    x = torch.cos(self.x)
                return x

        torch.utils._pytree.register_pytree_node(
            CausalLMOutputWithPast,
            lambda x: ((), None),
            lambda x, _: CausalLMOutputWithPast(),
        )

        torch.export.export(Model(), (), strict=True)


if __name__ == "__main__":
    torch._dynamo.test_case.run_tests()
