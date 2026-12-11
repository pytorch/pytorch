# Owner(s): ["module: dynamo"]

import types

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch.nn as nn
from torch._dynamo.source import (
    AttrSource,
    GetItemSource,
    GlobalSource,
    is_from_local_source,
    LocalSource,
    TypeDictSource,
    TypeSource,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


class CausalLMOutputWithPast:
    value = 5


@instantiate_parametrized_tests
class SourceTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_is_local(self):
        x_src = LocalSource("x")
        y_src = GlobalSource("y")

        attr_x_a = AttrSource(x_src, "a")
        attr_y_b = AttrSource(y_src, "b")

        self.assertTrue(is_from_local_source(attr_x_a))
        self.assertEqual(is_from_local_source(attr_y_b), False)

    def test_getitem_reconstruct_pycode(self):
        for items, index in (
            ([3, 5, 7], -1),
            ({"entry": 11}, "entry"),
            ([3, 5, 7, 9], slice(1, None, 2)),
            ([3, 5, 7, 9], slice(None, None, -1)),
        ):
            with self.subTest(index=index):
                source = GetItemSource(LocalSource("items"), index)
                expression = source.reconstruct_pycode(None)
                self.assertEqual(
                    eval(expression, {}, {"items": items, "slice": None}),
                    items[index],
                )

    def test_type_reconstruct_pycode_shadowed_builtin(self):
        source = TypeSource(LocalSource("obj"))
        expression = source.reconstruct_pycode(None)
        self.assertIs(eval(expression, {}, {"obj": 7, "type": None}), int)

    @parametrize("override", ["property", "getattribute"])
    def test_type_dict_source_bypasses_metaclass(self, override):
        calls = []

        class PropertyMeta(type):
            @property
            def __dict__(cls):
                calls.append("property")
                return {"spoofed": 7}

        class GetattributeMeta(type):
            def __getattribute__(cls, name):
                if name == "__dict__":
                    calls.append("getattribute")
                    return {"spoofed": 7}
                return super().__getattribute__(name)

        meta = PropertyMeta if override == "property" else GetattributeMeta
        payload = []

        class C(metaclass=meta):
            value = payload

        source = TypeDictSource(LocalSource("cls"))
        expected = type.__dict__["__dict__"].__get__(C)
        named = eval(source.name, {"L": {"cls": C}})
        resolved = source.get_value({"L": {"cls": C}}, {}, {})
        reconstructed = eval(
            source.reconstruct_pycode(None),
            {},
            {"cls": C, "dict": None, "type": None},
        )
        self.assertIs(type(named), dict)
        self.assertIs(type(resolved), dict)
        self.assertIs(type(reconstructed), types.MappingProxyType)
        self.assertEqual(named, expected)
        self.assertEqual(resolved, expected)
        self.assertEqual(reconstructed, expected)
        self.assertIs(reconstructed["value"], payload)
        self.assertEqual(calls, [])

    def test_type_dict_item_reconstruction_bypasses_metaclass(self):
        calls = []

        class Meta(type):
            @property
            def __dict__(cls):
                calls.append("override")
                return {"value": "spoofed"}

        payload = []

        class C(metaclass=Meta):
            value = payload

        def fn(x, cls):
            namespace = type.__dict__["__dict__"].__get__(cls)
            return x + 1, namespace["value"]

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(1)
        result = compiled(x, C)
        self.assertEqual(result[0], x + 1)
        self.assertIs(result[1], payload)
        replacement = []
        C.value = replacement
        result = compiled(x, C)
        self.assertEqual(result[0], x + 1)
        self.assertIs(result[1], replacement)
        self.assertEqual(calls, [])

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
