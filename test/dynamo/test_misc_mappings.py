# Owner(s): ["module: dynamo"]
import collections
import collections.abc
import unittest

import torch
import torch._dynamo.testing
import torch._inductor.test_case
from torch._dynamo.testing import same
from torch.testing._internal.common_utils import HardwareClassification


class MappingTests(torch._inductor.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_tensor_dict1(self):
        def fn(inputs):
            return inputs["a"] - inputs["b"] * 1.5

        v1 = torch.Tensor([100])
        v2 = torch.Tensor([200])
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        self.assertEqual(opt_fn({"a": v1, "b": v2})[0], -200)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

    def test_tensor_dict3(self):
        def fn(inputs_a, inputs_b):
            total = torch.zeros(1)
            input_keys = inputs_a.keys() | inputs_b.keys()
            for k in input_keys:
                if k in inputs_a:
                    total += inputs_a[k]
                if k in inputs_b:
                    total += inputs_b[k]
            return total

        v1 = torch.Tensor([100])
        v2 = torch.Tensor([200])
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts, fullgraph=True)
        self.assertEqual(
            opt_fn({"a": v1, "b": v2}, {"b": v1, "c": v2}),
            fn({"a": v1, "b": v2}, {"b": v1, "c": v2}),
        )
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 5)

    def test_dictcomp(self):
        def fn1(inputs):
            return {k: v + 1 for k, v in inputs.items()}

        v1 = torch.Tensor([100])
        v2 = torch.Tensor([200])
        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn1 = torch.compile(fn1, backend=cnts)
        self.assertEqual(opt_fn1({"a": v1, "b": v2})["a"], 101)
        self.assertEqual(opt_fn1({"a": v1, "b": v2})["b"], 201)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 2)

    def test_mutable_mapping_dict_update(self):
        """Test that MutableMapping subclasses handle __dict__ updates correctly."""
        from collections import OrderedDict

        class CustomMapping(OrderedDict):
            pass

        @torch.compile(fullgraph=True, backend="eager")
        def fn(mapping):
            mapping.__dict__["custom_attr"] = 42
            return mapping.__dict__["custom_attr"]

        mapping = CustomMapping()
        out = fn(mapping)
        self.assertEqual(out, 42)
        self.assertIn("custom_attr", mapping.__dict__)
        self.assertEqual(mapping.__dict__["custom_attr"], 42)

    def test_mutable_mapping_dict_access_pattern(self):
        """Test accessing attributes through __dict__ on MutableMapping subclasses."""
        from collections import OrderedDict

        class TrackedDict(OrderedDict):
            pass

        @torch.compile(fullgraph=True, backend="eager")
        def fn(d):
            # Pattern: check if attribute exists in __dict__
            if "tracker" not in d.__dict__:
                d.__dict__["tracker"] = []
            d.__dict__["tracker"].append(1)
            return len(d.__dict__["tracker"])

        d = TrackedDict()
        out = fn(d)
        self.assertEqual(out, 1)
        self.assertIn("tracker", d.__dict__)
        self.assertEqual(d.__dict__["tracker"], [1])

    def test_mutable_mapping_dict_with_property_setter(self):
        """Test MutableMapping with property setters that access __dict__."""
        from collections import OrderedDict

        class PropertyMapping(OrderedDict):
            def __init__(self):
                super().__init__()
                self.__dict__["_value"] = 0

            @property
            def value(self):
                return self.__dict__.get("_value", 0)

            @value.setter
            def value(self, v):
                self.__dict__["_value"] = v

        @torch.compile(fullgraph=True, backend="eager")
        def fn(m):
            m.value = 100
            return m.value

        m = PropertyMapping()
        out = fn(m)
        self.assertEqual(out, 100)
        self.assertIn("_value", m.__dict__)
        self.assertEqual(m.__dict__["_value"], 100)

    def test_mutable_mapping_dict_multiple_accesses(self):
        """Test multiple accesses and mutations to MutableMapping __dict__."""
        from collections import OrderedDict

        class MultiAccessMapping(OrderedDict):
            pass

        @torch.compile(fullgraph=True, backend="eager")
        def fn(mapping):
            # Multiple accesses to __dict__
            mapping.__dict__["a"] = 1
            mapping.__dict__["b"] = mapping.__dict__["a"] + 1
            mapping.__dict__["c"] = mapping.__dict__["b"] + 1
            return mapping.__dict__["a"] + mapping.__dict__["b"] + mapping.__dict__["c"]

        m = MultiAccessMapping()
        out = fn(m)
        self.assertEqual(out, 6)  # 1 + 2 + 3
        self.assertIn("a", m.__dict__)
        self.assertIn("b", m.__dict__)
        self.assertIn("c", m.__dict__)
        self.assertEqual(m.__dict__["a"], 1)
        self.assertEqual(m.__dict__["b"], 2)
        self.assertEqual(m.__dict__["c"], 3)

    def test_const_dict_variable_python_type(self):
        def fn(x):
            d = {"a": 1, "b": 2}
            od = collections.OrderedDict([("x", 3), ("y", 4)])
            return x + d["a"] + od["x"]

        eager_result = fn(torch.ones(3))
        compiled_result = torch.compile(fn, backend="eager", fullgraph=True)(
            torch.ones(3)
        )
        self.assertEqual(eager_result, compiled_result)

    def test_inline_dict_function(self):
        def _result_type_dict(dtype):
            return {bool: torch.float32}[dtype]

        @torch.compile(backend="eager")
        def f():
            return torch.ones(3, dtype=_result_type_dict(bool))

        self.assertEqual(f(), torch.ones(3, dtype=torch.float32))

    def test_inline_dict_function_passed_as_arg(self):
        @torch.compile(backend="eager")
        def fn(d, x, y):
            if d[x] is torch.float32:
                return y.cos()
            else:
                return y.sin()

        dd = {bool: torch.float32, int: torch.int64}
        self.assertEqual(fn(dd, bool, torch.ones(4)), torch.ones(4).cos())
        self.assertEqual(fn(dd, int, torch.ones(4)), torch.ones(4).sin())

    def test_torch_objects_as_keys(self):
        remap = {torch.float16: torch.float32}

        def fn():
            return torch.randn(3, dtype=remap[torch.float16])

        opt = torch.compile(fn, backend="eager")
        opt()

    def test_return_dict_with_graph_break_and_update(self):
        def create():
            torch._dynamo.graph_break()
            return {0: torch.tensor(3)}

        def fn():
            return {**create()}

        opt_fn = torch.compile(backend="eager")(fn)
        result = opt_fn()
        self.assertIn(0, result)
        self.assertTrue(same(result[0], torch.tensor(3)))

    def test_ordered_dict_move_to_end(self):
        d = {
            "foo": 1,
            "bar": 2,
        }

        d = collections.OrderedDict(d)
        d.move_to_end("foo")

        @torch.compile(backend="eager")
        def fn(x, d):
            return x * d["foo"] * d["bar"]

        fn(torch.randn(4), d)
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            fn(torch.randn(4), d)

    def test_defaultdict(self):
        d = collections.defaultdict()
        d["foo"] = 1
        d["bar"] = 2

        @torch.compile(backend="eager")
        def fn(x, d):
            return x * d["foo"] * d["bar"]

        fn(torch.randn(4), d)
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            fn(torch.randn(4), d)

    def test_custom_dict(self):
        class MyDict(dict):
            pass

        d = {
            "foo": 1,
            "bar": 2,
        }

        d = MyDict(d)

        @torch.compile(backend="eager")
        def fn(x, d):
            return x * d["foo"] * d["bar"]

        fn(torch.randn(4), d)
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            fn(torch.randn(4), d)

    def test_module_hooks_dict_reconstructed_as_ordered_dict(self):
        """Empty hooks dicts on nn.Module must be reconstructed as OrderedDict,
        not plain dict, so that weakref.ref() works in RemovableHandle.
        """

        def fn():
            m = torch.nn.Linear(5, 7)
            torch.nn.utils.spectral_norm(m)
            return m(torch.randn(3, 5))

        opt = torch.compile(fn, backend="eager")
        result = opt()
        self.assertEqual(result.shape, (3, 7))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
