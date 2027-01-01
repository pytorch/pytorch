# Owner(s): ["module: dynamo"]

from unittest import mock

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch.nn as nn
from torch._dynamo.source import (
    AttrSource,
    FrozenDictItemsSource,
    GetItemSource,
    GlobalSource,
    is_from_local_source,
    ListGetItemSource,
    LocalSource,
)
from torch._guards import _compile_expression
from torch.testing._internal.common_utils import HardwareClassification


class CausalLMOutputWithPast:
    value = 5


class SourceTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_frozendict_items_source(self):
        mapping, key, value = object(), object(), torch.randn(2)
        source = FrozenDictItemsSource(LocalSource("mapping"))
        globals = {"L": {"mapping": mapping}}
        cache = {}
        # Exercise source resolution on Python versions without frozendict.
        with mock.patch(
            "torch._dynamo.source.utils.frozendict_items",
            return_value=[(key, None), ("second", value)],
        ) as snapshot:
            first = ListGetItemSource(source, 0)
            second = ListGetItemSource(source, 1)
            self.assertIs(GetItemSource(first, 0).get_value(globals, {}, cache), key)
            self.assertIs(GetItemSource(second, 1).get_value(globals, {}, cache), value)
            snapshot.assert_called_once_with(mapping)

    def test_is_local(self):
        x_src = LocalSource("x")
        y_src = GlobalSource("y")

        attr_x_a = AttrSource(x_src, "a")
        attr_y_b = AttrSource(y_src, "b")

        self.assertTrue(is_from_local_source(attr_x_a))
        self.assertEqual(is_from_local_source(attr_y_b), False)

    def test_get_value_compiles_each_expression_once(self):
        _compile_expression.cache_clear()
        source = AttrSource(AttrSource(LocalSource("mod"), "linear"), "weight")
        for _ in range(3):
            mod = nn.ModuleDict({"linear": nn.Linear(1, 1)})
            value = source.get_value({"L": {"mod": mod}}, {}, {})
            self.assertIs(value, mod.linear.weight)
        self.assertEqual(_compile_expression.cache_info().misses, 2)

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
