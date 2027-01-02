# Owner(s): ["module: dynamo"]
"""Tests for generic_getitem: CPython PyObject_GetItem dispatch in Dynamo.

Tests are organized by dispatch branch:
  - Branch 1 (mp_subscript): list, tuple, range, size, dict, defaultdict, tensor, etc.
  - Branch 2 (sq_item via pysequence_getitem): deque (natural), reversed str/bytes
  - Branch 3 (__class_getitem__): type subscript
  - Explicit __getitem__ dunder calls

See TODO(follow-up) comments on each mp_subscript_impl override for remaining
CPython behavioral gaps.
"""

import collections
import operator
import sys
import types
import typing
import unittest

import numpy as np

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.variables.base import VariableTracker
from torch._dynamo.variables.constant import BytesConstantVariable, StrConstantVariable
from torch._dynamo.variables.deques import DequeVariable
from torch._dynamo.variables.lists import ListVariable
from torch._dynamo.variables.ranges import RangeVariable
from torch._dynamo.variables.tuples import TupleVariable
from torch._library.opaque_object import (
    CustomClassBase,
    MemberType,
    register_custom_class,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils._triton import has_triton


class GetItemTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _compile(self, fn, *args):
        return torch.compile(fn, backend="eager", fullgraph=True)(*args)

    # --- ListVariable ---

    def test_list_int_index(self):
        def fn(x):
            items = [x, x + 1, x + 2]
            return (
                operator.getitem(items, 0),
                operator.getitem(items, 1),
                operator.getitem(items, 2),
            )

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_list_getitem_compiled_directly(self):
        compiled = torch.compile(operator.getitem, backend="eager", fullgraph=True)
        items = [10, 20, 30]
        self.assertEqual(compiled(items, 0), 10)
        self.assertEqual(compiled(items, 2), 30)

    def test_list_slice(self):
        def fn(x):
            items = [x, x + 1, x + 2]
            full = operator.getitem(items, slice(None))
            partial = operator.getitem(items, slice(0, 2))
            single = operator.getitem(items, slice(1, 2))
            return full, partial, single

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_list_negative_index(self):
        def fn(x):
            items = [x, x + 1, x + 2]
            return operator.getitem(items, -1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_list_bool_index(self):
        def fn(x):
            items = [x, x + 1, x + 2]
            return (
                operator.getitem(items, False),
                operator.getitem(items, True),
            )

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_list_invalid_index_type(self):
        def fn(x):
            items = [x, x + 1, x + 2]
            return operator.getitem(items, "a")

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            self._compile(fn, x)

    def test_list_index_via_index_dunder(self):
        """Custom __index__ object used as list index — _PyIndex_Check + nb_index_impl."""

        class Idx:
            def __index__(self):
                return 2

        def fn(x):
            items = [x, x + 1, x + 2]
            return operator.getitem(items, Idx())

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- TupleVariable ---

    def test_tuple_int_index(self):
        def fn(x):
            items = (x, x + 1, x + 2)
            return operator.getitem(items, 0)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tuple_negative_index(self):
        def fn(x):
            items = (x, x + 1, x + 2)
            return operator.getitem(items, -1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tuple_slice(self):
        def fn(x):
            items = (x, x + 1, x + 2)
            full = operator.getitem(items, slice(None))
            partial = operator.getitem(items, slice(0, 2))
            single = operator.getitem(items, slice(1, 2))
            return full, partial, single

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tuple_bool_index(self):
        def fn(x):
            items = (x, x + 1, x + 2)
            return operator.getitem(items, False)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tuple_invalid_index_type(self):
        def fn(x):
            items = (x, x + 1, x + 2)
            return operator.getitem(items, "a")

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            self._compile(fn, x)

    def test_tuple_index_via_index_dunder(self):
        class Idx:
            def __index__(self):
                return 2

        def fn(x):
            items = (x, x + 1, x + 2)
            return operator.getitem(items, Idx())

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- RangeVariable ---

    def test_range_int_index(self):
        def fn(x):
            r = range(0, 10, 2)
            return x + operator.getitem(r, 3)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_range_negative_index(self):
        def fn(x):
            r = range(0, 10, 2)
            return x + operator.getitem(r, -1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_range_slice(self):
        def fn(x):
            r = range(0, 10, 2)
            result = operator.getitem(r, slice(1, 3))
            return x + result[0]

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_range_bool_index(self):
        def fn(x):
            r = range(0, 10, 2)
            return x + operator.getitem(r, True)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_range_index_via_index_dunder(self):
        class Idx:
            def __index__(self):
                return 2

        def fn(x):
            r = range(0, 10, 2)
            return x + operator.getitem(r, Idx())

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_range_invalid_index_type(self):
        def fn(x):
            r = range(0, 10, 2)
            return x + operator.getitem(r, "a")

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            self._compile(fn, x)

    # --- SizeVariable ---

    def test_size_int_index(self):
        def fn(x):
            s = x.size()
            return x + operator.getitem(s, 0)

        x = torch.randn(4, 8)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_size_negative_index(self):
        def fn(x):
            s = x.size()
            return x + operator.getitem(s, -1)

        x = torch.randn(4, 8)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_size_slice(self):
        def fn(x):
            s = x.size()
            result = operator.getitem(s, slice(0, 1))
            return x + result[0]

        x = torch.randn(4, 8)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_size_bool_index(self):
        def fn(x):
            s = x.size()
            return x + operator.getitem(s, False)

        x = torch.randn(4, 8)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_size_index_via_index_dunder(self):
        class Idx:
            def __index__(self):
                return 1

        def fn(x):
            s = x.size()
            return x + operator.getitem(s, Idx())

        x = torch.randn(4, 8)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_size_invalid_index_type(self):
        def fn(x):
            s = x.size()
            return x + operator.getitem(s, "a")

        x = torch.randn(4, 8)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            self._compile(fn, x)

    # --- ConstDictVariable ---

    def test_dict_str_key(self):
        def fn(x):
            d = {"a": x, "b": x + 1}
            return operator.getitem(d, "a")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_dict_int_key(self):
        def fn(x):
            d = {0: x, 1: x + 1}
            return operator.getitem(d, 1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_dict_missing_key(self):
        def fn(x):
            d = {"a": x}
            return operator.getitem(d, "missing")

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            self._compile(fn, x)

    # --- DefaultDictVariable ---

    def test_defaultdict_existing_key(self):
        def fn(x):
            d = collections.defaultdict(lambda: x + 99)
            d["a"] = x
            return operator.getitem(d, "a")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_defaultdict_missing_key(self):
        def fn(x):
            d = collections.defaultdict(list)
            operator.getitem(d, "new")
            return x

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- TensorVariable ---

    def test_tensor_int_index(self):
        def fn(x):
            return operator.getitem(x, 0)

        x = torch.randn(4, 4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tensor_slice(self):
        def fn(x):
            return operator.getitem(x, slice(0, 2))

        x = torch.randn(4, 4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tensor_tuple_index(self):
        def fn(x):
            return operator.getitem(x, (0, slice(1, 3)))

        x = torch.randn(4, 4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tensor_getitem_torch_function_mode(self):
        """TorchFunctionMode intercepts tensor __getitem__ and can modify behavior."""

        class AddOneMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if func is torch.Tensor.__getitem__:
                    return result + 1
                return result

        def fn(x):
            with AddOneMode():
                return operator.getitem(x, 0)

        x = torch.randn(4, 4)
        expected = fn(x)
        compiled = torch.compile(fn, backend="eager")(x)
        self.assertEqual(expected, compiled)

    def test_tensor_getitem_torch_function_subclass(self):
        """Tensor subclass with __torch_function__ intercepts __getitem__."""

        class ScaledTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                result = super().__torch_function__(func, types, args, kwargs or {})
                if func is torch.Tensor.__getitem__:
                    return result * 2
                return result

        def fn(x):
            return operator.getitem(x, 0)

        x = ScaledTensor(torch.randn(4, 4))
        expected = fn(x)
        compiled = torch.compile(fn, backend="eager")(x)
        self.assertEqual(expected, compiled)

    def test_tensor_negative_index(self):
        def fn(x):
            return operator.getitem(x, -1)

        x = torch.randn(4, 4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tensor_bool_index(self):
        def fn(x):
            return operator.getitem(x, True)

        x = torch.randn(4, 4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tensor_ellipsis_index(self):
        def fn(x):
            return operator.getitem(x, ...)

        x = torch.randn(4, 4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- NamedTupleVariable (via UserDefinedTupleVariable) ---

    def test_namedtuple_int_index(self):
        def fn(x):
            result = torch.topk(x, 2)
            return operator.getitem(result, 1)

        x = torch.randn(10)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_namedtuple_values_index(self):
        def fn(x):
            result = torch.topk(x, 2)
            return operator.getitem(result, 0)

        x = torch.randn(10)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- TypingVariable ---

    def test_typing_subscript(self):
        def fn(x):
            t = list[int]  # noqa: F841
            return x + 1

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_typing_subscript_dict(self):
        def fn(x):
            operator.getitem(typing.Dict, (str, int))  # noqa: UP006
            return x + 1

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_typing_subscript_non_constant(self):
        """Subscripting a typing construct with a traced (non-constant) value should graph break."""

        def fn(x):
            return operator.getitem(list, x)

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            self._compile(fn, x)

    # --- MappingProxyVariable ---

    def test_mappingproxy_getitem(self):
        def fn(x):
            d = {"a": 1, "b": 2}
            proxy = types.MappingProxyType(d)
            return x + operator.getitem(proxy, "a")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- NNModuleVariable (ModuleList) ---

    def test_nn_module_list_int_index(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Linear(4, 4) for _ in range(3)]
                )

            def forward(self, x):
                return operator.getitem(self.layers, 1)(x)

        model = Model()
        x = torch.randn(4)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        self.assertEqual(model(x), compiled(x))

    # --- NNModuleVariable (ModuleDict) ---

    def test_nn_module_dict_str_key(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleDict({"fc": torch.nn.Linear(4, 4)})

            def forward(self, x):
                return operator.getitem(self.layers, "fc")(x)

        model = Model()
        x = torch.randn(4)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        self.assertEqual(model(x), compiled(x))

    # --- NNModuleVariable (Sequential) ---

    def test_nn_sequential_int_index(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seq = torch.nn.Sequential(
                    torch.nn.Linear(4, 4),
                    torch.nn.ReLU(),
                )

            def forward(self, x):
                return operator.getitem(self.seq, 0)(x)

        model = Model()
        x = torch.randn(4)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        self.assertEqual(model(x), compiled(x))

    def test_nn_module_list_negative_index(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Linear(4, 4) for _ in range(3)]
                )

            def forward(self, x):
                return operator.getitem(self.layers, -1)(x)

        model = Model()
        x = torch.randn(4)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        self.assertEqual(model(x), compiled(x))

    def test_nn_sequential_slice(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seq = torch.nn.Sequential(
                    torch.nn.Linear(4, 4),
                    torch.nn.ReLU(),
                    torch.nn.Linear(4, 4),
                )

            def forward(self, x):
                sub = operator.getitem(self.seq, slice(0, 2))
                return sub(x)

        model = Model()
        x = torch.randn(4)
        # Slice on nn.Module triggers convert_to_unspecialized → RestartAnalysis,
        # so don't use fullgraph=True.
        cnt = torch._dynamo.testing.CompileCounter()
        compiled = torch.compile(model, backend=cnt)
        self.assertEqual(model(x), compiled(x))
        self.assertGreaterEqual(cnt.frame_count, 1)

    def test_nn_module_dict_missing_key(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleDict({"fc": torch.nn.Linear(4, 4)})

            def forward(self, x):
                return operator.getitem(self.layers, "nonexistent")(x)

        model = Model()
        x = torch.randn(4)
        # ModuleDict["nonexistent"] raises KeyError at trace time, which
        # surfaces as Unsupported (observed exception, no handler in compiled fn).
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            torch.compile(model, backend="eager", fullgraph=True)(x)

    # --- UserDefinedObjectVariable ---

    def test_user_defined_object_getitem(self):
        class Container:
            def __init__(self, items):
                self.items = items

            def __getitem__(self, key):
                return self.items[key]

        def fn(x):
            c = Container([x, x + 1])
            return operator.getitem(c, 0)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_object_without_getitem(self):
        class NoGetItem:
            pass

        def fn(x):
            obj = NoGetItem()
            return operator.getitem(obj, 0)

        x = torch.randn(4)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            self._compile(fn, x)

    # --- UserDefinedListVariable ---

    def test_user_defined_list_getitem(self):
        class MyList(list):
            pass

        def fn(x):
            items = MyList([x, x + 1, x + 2])
            return operator.getitem(items, 1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- UserDefinedTupleVariable ---

    def test_user_defined_tuple_getitem(self):
        class MyTuple(tuple):  # noqa: SLOT001
            pass

        def fn(x):
            items = MyTuple((x, x + 1, x + 2))
            return operator.getitem(items, 1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- UserDefinedDictVariable ---

    def test_user_defined_dict_getitem(self):
        class MyDict(dict):
            pass

        def fn(x):
            d = MyDict(a=x, b=x + 1)
            return operator.getitem(d, "a")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_user_defined_dict_missing(self):
        class MyDict(dict):
            def __missing__(self, key):
                return 42

        def fn(x):
            d = MyDict(a=1)
            return x + operator.getitem(d, "b")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_user_defined_dict_custom_missing(self):
        class DefaultDict(dict):
            def __missing__(self, key):
                self[key] = len(self)
                return self[key]

        def fn(x):
            d = DefaultDict()
            d["a"] = 1
            val = operator.getitem(d, "b")
            return x + val

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_collections_counter_getitem(self):
        def fn(x):
            c = collections.Counter({"a": 1, "b": 2})
            return x + operator.getitem(c, "a")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- UserDefined* with overridden __getitem__ ---

    def test_user_defined_dict_overridden_getitem(self):
        """Dict subclass with custom __getitem__ should NOT delegate to _base_vt."""

        class MyDict(dict):
            def __getitem__(self, key):
                return super().__getitem__(key) + 100

        def fn(x):
            d = MyDict(a=1, b=2)
            return x + operator.getitem(d, "a")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_user_defined_list_overridden_getitem(self):
        """List subclass with custom __getitem__ should NOT delegate to _base_vt."""

        class MyList(list):
            def __getitem__(self, key):
                return super().__getitem__(key) * 2

        def fn(x):
            items = MyList([x, x + 1, x + 2])
            return operator.getitem(items, 1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_counter_missing_key(self):
        """Counter.__missing__ returns 0 for missing keys."""

        def fn(x):
            c = collections.Counter({"a": 1, "b": 2})
            return x + operator.getitem(c, "missing")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_getattr_dict_subscript(self):
        """obj.__dict__["key"] → GetAttrVariable → DunderDictVariable."""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.__dict__["_modules"]["linear"](x)

        model = Model()
        x = torch.randn(4)
        compiled = torch.compile(model, backend="eager")
        self.assertEqual(model(x), compiled(x))

    # --- CustomClassObjectVariable ---

    def test_opaque_object_getitem(self):
        class OpaqueScaler(CustomClassBase):
            def __init__(self, scale):
                self.scale = scale

            def apply(self, x):
                return x * self.scale

        class OpaqueContainer(CustomClassBase):
            def __init__(self, items):
                self.items = items

            def __getitem__(self, idx):
                return self.items[idx]

        register_custom_class(
            OpaqueScaler,
            typ="symbolic",
            members={
                "scale": MemberType.USE_REAL,
                "apply": MemberType.INLINED,
            },
        )
        register_custom_class(
            OpaqueContainer,
            typ="symbolic",
            members={
                "items": MemberType.USE_REAL,
                "__getitem__": MemberType.INLINED,
            },
        )

        def fn(x, c):
            scaler = operator.getitem(c, 0)
            return scaler.apply(x)

        x = torch.randn(4)
        c = OpaqueContainer([OpaqueScaler(2.0), OpaqueScaler(3.0)])
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, c), compiled(x, c))

    # ===================================================================
    # CPython behavioral gaps — expectedFailure until implemented
    # ===================================================================

    # GAP 2: dict_subscript calls _PyObject_HashFast → TypeError for unhashable keys.
    # TODO: ConstDictVariable.mp_subscript_impl should check tp_hash and raise TypeError
    # for unhashable keys, matching CPython's dict_subscript (Objects/dictobject.c:3680).
    @unittest.expectedFailure
    def test_dict_unhashable_key(self):
        """dict[unhashable] should raise TypeError, not KeyError or silent failure."""

        def fn(x):
            d = {0: x, 1: x + 1}
            return operator.getitem(d, [0])

        x = torch.randn(4)
        with self.assertRaises(TypeError):
            self._compile(fn, x)

    # ===================================================================
    # Branch 1 (mp_subscript): str/bytes
    # ConstantVariable.mp_subscript_impl for str/bytes.
    # CPython: Objects/unicodeobject.c:13809 (unicode_subscript)
    # CPython: Objects/bytesobject.c (bytes_subscript)
    # ===================================================================

    def test_str_subscript(self):
        def fn(x):
            s = "hello"
            c = operator.getitem(s, 0)
            return x + len(c)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_bytes_subscript(self):
        def fn(x):
            b = b"hello"
            val = operator.getitem(b, 0)
            return x + val

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_str_subscript_symbolic_index(self):
        # Like list indexing, a data-dependent key is specialized by
        # PyNumber_AsSsize_t rather than leaking AsPythonConstantNotImplementedError.
        def fn(t):
            i = t.item()
            torch._check(i >= 0)
            torch._check(i < 3)
            return "abc"[i]

        for i in range(3):
            self.assertEqual(self._compile(fn, torch.tensor(i)), fn(torch.tensor(i)))

    def test_str_bytes_subscript_index_dunder(self):
        class Idx:
            def __init__(self, value):
                self.value = value

            def __index__(self):
                return self.value

        class NoIndex:
            pass

        cases = {
            "str_index": lambda: "abc"[Idx(1)],
            "str_negative": lambda: "abc"[Idx(-1)],
            "str_slice": lambda: "abcdef"[Idx(1) : Idx(5) : Idx(2)],
            "str_out_of_range": lambda: "abc"[Idx(3)],
            "str_overflow": lambda: "abc"[Idx(2**70)],
            "str_bad_key": lambda: "abc"[NoIndex()],
            "str_bad_slice": lambda: "abc"[NoIndex() :],
            "str_zero_step": lambda: "abc"[:: Idx(0)],
            "str_dunder": lambda: "abc".__getitem__(Idx(2)),
            "bytes_index": lambda: b"abc"[Idx(1)],
            "bytes_slice": lambda: b"abcdef"[Idx(1) :],
            "bytes_overflow": lambda: b"abc"[Idx(-(2**70))],
            "bytes_bad_key": lambda: b"abc"[NoIndex()],
        }
        for name, case in cases.items():

            def fn(x, case=case):
                try:
                    return case()
                except (IndexError, TypeError, ValueError) as e:
                    return type(e), str(e)

            with self.subTest(name):
                torch._dynamo.reset()
                self.assertEqual(self._compile(fn, torch.zeros(1)), fn(None))

    # ===================================================================
    # Explicit __getitem__ dunder call path tests
    # Exercises: obj.__getitem__(key) → LOAD_ATTR + CALL, which may
    # route through call_method → mp_subscript_impl rather than
    # generic_getitem → mp_subscript_impl.
    # ===================================================================

    def test_list_dunder_getitem(self):
        def fn(x):
            items = [x, x + 1, x + 2]
            return items.__getitem__(1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_dict_dunder_getitem(self):
        def fn(x):
            d = {"a": x, "b": x + 1}
            return d.__getitem__("a")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_user_defined_dict_missing_dunder_getitem(self):
        """__missing__ fallback must work via __getitem__ method call, not just operator.getitem."""

        class MyDict(dict):
            def __missing__(self, key):
                return 42

        def fn(x):
            d = MyDict(a=1)
            return x + d.__getitem__("b")

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # ===================================================================
    # Branch 3: __class_getitem__ (type subscript)
    # Exercises: MyClass[int] → type.__getitem__ → __class_getitem__
    # In Python 3.10+, type.__getitem__ sets mp_subscript on type objects,
    # so this goes through Branch 1 of generic_getitem.
    # ===================================================================

    def test_class_getitem_builtin(self):
        """list[int] → GenericAlias via type.__getitem__."""

        def fn(x):
            alias = list[int]
            return x + len(alias.__args__)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_class_getitem_custom(self):
        """Custom class with __class_getitem__."""

        class MyGeneric:
            def __class_getitem__(cls, item):
                return item

        def fn(x):
            result = MyGeneric[int]
            return x + (1 if result is int else 0)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_not_subscriptable(self):
        """Non-subscriptable object should raise TypeError."""

        def fn(x):
            return operator.getitem(42, 0)

        x = torch.randn(4)
        with self.assertRaises(TypeError):
            torch.compile(fn, backend="eager")(x)

    # ===================================================================
    # Branch 2: sq_item via pysequence_getitem
    #
    # CPython's PyObject_GetItem branch 2: types with sq_item but no
    # mp_subscript go through _PyIndex_Check → PySequence_GetItem → sq_item.
    #
    # Sub-sections:
    #   (a) Natural dispatch — deque (only sq_item, no mp_subscript)
    #   (b) reversed() → sq_item — str/bytes lack __reversed__, so
    #       reversed() falls back to pysequence_getitem naturally
    # ===================================================================

    # --- (a) Natural dispatch: deque ---
    # CPython's deque only has sq_item (Modules/_collectionsmodule.c:1888),
    # not mp_subscript. generic_getitem dispatches to sq_item_impl directly.

    def test_deque_int_index(self):
        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return operator.getitem(d, 1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_deque_negative_index(self):
        """pysequence_getitem wraps negative indices via sq_length before sq_item."""

        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return operator.getitem(d, -1)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_deque_bool_index(self):
        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return operator.getitem(d, True)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_deque_index_via_index_dunder(self):
        class Idx:
            def __index__(self):
                return 2

        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return operator.getitem(d, Idx())

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_deque_slice_should_reject(self):
        """deque[0:2] → TypeError — sq_item does not accept slices."""

        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return operator.getitem(d, slice(0, 2))

        x = torch.randn(4)
        with self.assertRaises(TypeError):
            torch.compile(fn, backend="eager")(x)

    def test_deque_invalid_index_type(self):
        """deque['a'] → TypeError, matching CPython's branch 2 _PyIndex_Check."""

        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return operator.getitem(d, "a")

        x = torch.randn(4)
        with self.assertRaises(TypeError):
            torch.compile(fn, backend="eager")(x)

    def test_deque_out_of_range(self):
        """deque[100] → IndexError('deque index out of range')."""

        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return operator.getitem(d, 100)

        x = torch.randn(4)
        with self.assertRaises(IndexError):
            torch.compile(fn, backend="eager")(x)

    def test_deque_reversed(self):
        """reversed(deque) uses __reversed__ (deque has it since 3.8)."""

        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            items = list(reversed(d))
            return items[0]

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- (b) iter/list/tuple/reversed on deque ---
    # deque has __iter__, so these go through the normal iteration path
    # (unpack_var_sequence), not the sq_item fallback in builtin.py.

    def test_iter_deque(self):
        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return list(iter(d))

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_list_deque(self):
        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return list(d)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tuple_deque(self):
        def fn(x):
            d = collections.deque([x, x + 1, x + 2])
            return tuple(d)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- (d) generic_getiter sequence protocol fallback ---
    # User-defined class with __getitem__ + __len__ but no __iter__:
    # CPython gives it both mp_subscript and sq_item via slot wrappers.
    # generic_getiter (#178462) detects no tp_iter, falls back to
    # pysequence_check → sequence_iterator polyfill → __getitem__.

    def test_iter_seqonly(self):
        """iter(SeqOnly) → generic_getiter → sequence_iterator → __getitem__."""

        class SeqOnly:
            def __init__(self, items):
                self.items = items

            def __getitem__(self, i):
                return self.items[i]

            def __len__(self):
                return len(self.items)

        def fn(x):
            s = SeqOnly([1, 2, 3])
            total = 0
            for item in s:
                total += item
            return x + total

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_list_seqonly(self):
        """list(SeqOnly) → generic_getiter → sequence_iterator → __getitem__."""

        class SeqOnly:
            def __init__(self, items):
                self.items = items

            def __getitem__(self, i):
                return self.items[i]

            def __len__(self):
                return len(self.items)

        def fn(x):
            s = SeqOnly([1, 2, 3])
            return x + sum(list(s))

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_list_constructor_rejects_next_only(self):
        class IterNextOnly:
            def __init__(self, items):
                self.items = items
                self.index = 0

            def __next__(self):
                if self.index >= len(self.items):
                    raise StopIteration
                item = self.items[self.index]
                self.index += 1
                return item

        def fn():
            try:
                list(IterNextOnly([1, 2, 3]))
            except TypeError as exc:
                return "object is not iterable" in str(exc)
            return False

        self.assertEqual(fn(), self._compile(fn))

    def test_list_constructor_rejects_iter_without_next(self):
        class IterNoNext:
            def __iter__(self):
                return self

        def fn():
            try:
                list(IterNoNext())
            except TypeError as exc:
                return str(exc)

        out = self._compile(fn)
        self.assertTrue(type(out) is str)
        self.assertEqual(fn(), out)

    def test_list_constructor_rejects_keywords(self):
        def fn():
            try:
                list(unsupported_arg=[])
            except TypeError as exc:
                return "list() takes no keyword" in str(exc)
            return False

        self.assertEqual(fn(), self._compile(fn))

    def test_list_constructor_rejects_too_many_args(self):
        def fn():
            try:
                list([], [])
            except TypeError as exc:
                return "expected at most 1 argument" in str(exc)
            return False

        self.assertEqual(fn(), self._compile(fn))

    def test_tuple_constructor_preserves_exact_tuple_identity(self):
        def fn(x):
            items = (x, x + 1)
            return tuple(items) is items

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_tuple_constructor_converts_torch_size_to_tuple(self):
        def fn():
            size = torch.Size([2, 3])
            result = tuple(size)
            return type(result) is tuple and result == (2, 3) and result is not size

        self.assertEqual(fn(), self._compile(fn))

    def test_tuple_constructor_rejects_next_only(self):
        class IterNextOnly:
            def __init__(self, items):
                self.items = items
                self.index = 0

            def __next__(self):
                if self.index >= len(self.items):
                    raise StopIteration
                item = self.items[self.index]
                self.index += 1
                return item

        def fn():
            try:
                tuple(IterNextOnly([1, 2, 3]))
            except TypeError as exc:
                return "object is not iterable" in str(exc)
            return False

        self.assertEqual(fn(), self._compile(fn))

    def test_tuple_constructor_rejects_iter_without_next(self):
        class IterNoNext:
            def __iter__(self):
                return self

        def fn():
            try:
                tuple(IterNoNext())
            except TypeError as exc:
                return str(exc)
            return False

        out = self._compile(fn)
        self.assertTrue(type(out) is str)
        self.assertEqual(fn(), out)

    def test_tuple_constructor_rejects_keywords(self):
        def fn():
            try:
                tuple(unsupported_arg=[])
            except TypeError as exc:
                return "tuple() takes no keyword" in str(exc)
            return False

        self.assertEqual(fn(), self._compile(fn))

    def test_tuple_constructor_rejects_too_many_args(self):
        def fn():
            try:
                tuple([], [])
            except TypeError as exc:
                return "expected at most 1 argument" in str(exc)
            return False

        self.assertEqual(fn(), self._compile(fn))

    def test_tuple_seqonly(self):
        """tuple(SeqOnly) → generic_getiter → sequence_iterator → __getitem__."""

        class SeqOnly:
            def __init__(self, items):
                self.items = items

            def __getitem__(self, i):
                return self.items[i]

            def __len__(self):
                return len(self.items)

        def fn(x):
            s = SeqOnly([1, 2, 3])
            return x + sum(tuple(s))

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # --- (e) Sequence protocol fallback (in operator) ---
    # A user-defined class with __getitem__ + __len__ but no __iter__
    # exercises the sequence protocol in CPython and the __getitem__
    # fallback in Dynamo's CONTAINS_OP polyfill.

    def test_contains_getitem_fallback(self):
        """'in' operator works on types with __getitem__ but no __iter__."""

        class SeqOnly:
            def __init__(self, items):
                self.items = items

            def __getitem__(self, i):
                return self.items[i]

            def __len__(self):
                return len(self.items)

        def fn(x):
            s = SeqOnly([1, 2, 3])
            return x + (10 if 2 in s else 0)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    def test_contains_getitem_fallback_missing(self):
        """'in' returns False when item is not found via __getitem__ iteration."""

        class SeqOnly:
            def __init__(self, items):
                self.items = items

            def __getitem__(self, i):
                return self.items[i]

            def __len__(self):
                return len(self.items)

        def fn(x):
            s = SeqOnly([1, 2, 3])
            return x + (10 if 99 in s else 0)

        x = torch.randn(4)
        self.assertEqual(fn(x), self._compile(fn, x))

    # ===================================================================
    # sq_item_impl override checks
    # These types have mp_subscript so Branch 1 always wins at runtime.
    # Verify the defensive sq_item_impl overrides exist and aren't the
    # base class fallback (which calls unimplemented).
    # ===================================================================

    def test_sq_item_impl_overrides(self):
        """All sequence types override sq_item_impl from the base class."""
        base = VariableTracker.sq_item_impl
        for cls in (
            ListVariable,
            TupleVariable,
            RangeVariable,
            StrConstantVariable,
            BytesConstantVariable,
            DequeVariable,
        ):
            self.assertIsNot(
                cls.sq_item_impl,
                base,
                lambda msg: f"{msg}\n{cls.__name__} must override sq_item_impl",
            )

    # tests for python_qualified_name (exposed via __iter__ error messages in python 3.15+)
    @unittest.skipIf(
        sys.version_info < (3, 15), "Error messages in < 3.15 don't have module name"
    )
    def test_qualname_custom_mod(self):
        class IterNoNext:
            def __iter__(self):
                return self

            __module__ = "test_mod"

        def fn():
            try:
                list(IterNoNext())
            except TypeError as exc:
                return str(exc)

        self.assertEqual(
            self._compile(fn),
            "test_mod.GetItemTests.test_qualname_custom_mod.<locals>.IterNoNext.__iter__() must return an iterator, not test_mod.GetItemTests.test_qualname_custom_mod.<locals>.IterNoNext",
        )

    @unittest.skipIf(
        sys.version_info < (3, 15), "Error messages in < 3.15 don't have module name"
    )
    def test_qualname_custom_mod_builtins(self):
        class IterNoNext:
            def __iter__(self):
                return self

            __module__ = "builtins"

        def fn():
            try:
                list(IterNoNext())
            except TypeError as exc:
                return str(exc)

        self.assertEqual(
            self._compile(fn),
            "GetItemTests.test_qualname_custom_mod_builtins.<locals>.IterNoNext.__iter__() must return an iterator, not GetItemTests.test_qualname_custom_mod_builtins.<locals>.IterNoNext",
        )

    @unittest.skipIf(
        sys.version_info < (3, 15), "Error messages in < 3.15 don't have module name"
    )
    def test_qualname_custom_mod_main(self):
        class IterNoNext:
            def __iter__(self):
                return self

            __module__ = "__main__"

        def fn():
            try:
                list(IterNoNext())
            except TypeError as exc:
                return str(exc)

        self.assertEqual(
            self._compile(fn),
            "GetItemTests.test_qualname_custom_mod_main.<locals>.IterNoNext.__iter__() must return an iterator, not GetItemTests.test_qualname_custom_mod_main.<locals>.IterNoNext",
        )


class SetDelItemTests(torch._dynamo.test_case.TestCase):
    """Tests for call_setitem / call_delitem: operator.setitem / operator.delitem
    dispatch (also the STORE_SUBSCR / DELETE_SUBSCR bytecode paths)."""

    hw_classification = HardwareClassification.GENERIC

    def _compile(self, fn, *args):
        return torch.compile(fn, backend="eager", fullgraph=True)(*args)

    def test_list_setitem(self):
        def fn(x):
            lst = [1, 2, 3]
            lst[0] = 99  # STORE_SUBSCR
            operator.setitem(lst, 2, 7)
            return lst, x + 1

        self.assertEqual(self._compile(fn, torch.zeros(1)), fn(torch.zeros(1)))

    def test_list_delitem(self):
        def fn(x):
            lst = [1, 2, 3, 4]
            del lst[0]  # DELETE_SUBSCR
            operator.delitem(lst, 1)
            return lst, x + 1

        self.assertEqual(self._compile(fn, torch.zeros(1)), fn(torch.zeros(1)))

    def test_dict_setitem_delitem(self):
        def fn(x):
            d = {"a": 1}
            d["b"] = 2  # STORE_SUBSCR
            operator.setitem(d, "c", 3)
            del d["a"]  # DELETE_SUBSCR
            operator.delitem(d, "b")
            return d, x + 1

        self.assertEqual(self._compile(fn, torch.zeros(1)), fn(torch.zeros(1)))

    def test_delitem_unsupported_type_error(self):
        class A:
            pass

        def fn(x, o, key):
            try:
                del o[key]
            except TypeError as e:
                return x, str(e)
            return x, "no error"

        # PyObject_DelItem takes the sequence path only for types with a
        # tp_as_sequence struct, and PySequence_DelItem words its error
        # differently ("doesn't" vs "does not").
        cases = [
            (3, 0),
            (object(), "k"),
            (A(), 0),
            (A(), "k"),
            ((1,), 0),
            ("ab", "k"),
            (types.MappingProxyType({}), 0),
            (types.MappingProxyType({}), "k"),
            (collections.deque([1]), "k"),
        ]
        for o, key in cases:
            with self.subTest(o=o, key=key):
                torch._dynamo.reset()
                x = torch.zeros(1)
                self.assertEqual(self._compile(fn, x, o, key), fn(x, o, key))

    def test_tensor_setitem(self):
        def fn(t):
            t = t.clone()
            t[0] = 5.0  # STORE_SUBSCR
            operator.setitem(t, 1, 9.0)
            return t

        self.assertEqual(self._compile(fn, torch.arange(3.0)), fn(torch.arange(3.0)))

    def test_tensor_delitem_raises(self):
        # Tensor.mp_ass_subscript_impl rejects deletion (value is None).
        def fn(t):
            try:
                del t[0]
                return "no error"
            except TypeError as e:
                return str(e)

        result = self._compile(fn, torch.arange(3.0))
        self.assertIn("Tensor does not support deleting items", result)

    def test_tensor_setitem_torch_function_subclass(self):
        class ReplaceWithSevenTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.Tensor.__setitem__:
                    with torch._C.DisableTorchFunctionSubclass():
                        x, key, value = args
                        torch.Tensor.__setitem__(x, key, value * 0 + 7)
                        return 123
                return super().__torch_function__(func, types, args, kwargs or {})

        def fn_created(t):
            x = t.clone().as_subclass(ReplaceWithSevenTensor)
            x[0] = 1.0
            ret = operator.setitem(x, slice(1, 3), 2.0)
            return x, ret

        def fn_input(x):
            x[0] = 1.0
            return x

        for backend in ("eager", "aot_eager"):
            torch._dynamo.reset()
            t = torch.zeros(4)
            expected, expected_ret = fn_created(t)
            compiled, compiled_ret = torch.compile(
                fn_created, backend=backend, fullgraph=True
            )(t)
            self.assertEqual(compiled, expected)
            self.assertIsNone(expected_ret)
            self.assertIsNone(compiled_ret)

            torch._dynamo.reset()
            x_ref = torch.zeros(3).as_subclass(ReplaceWithSevenTensor)
            x_cmp = torch.zeros(3).as_subclass(ReplaceWithSevenTensor)
            self.assertEqual(
                torch.compile(fn_input, backend=backend, fullgraph=True)(x_cmp),
                fn_input(x_ref),
            )

        # Verify super().__torch_function__ passthrough runs once (not 0x or 2x).
        class AddOneOnSetItemTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is torch.Tensor.__setitem__:
                    x, key, value = args
                    args = (x, key, value + 1.0)
                return super().__torch_function__(func, types, args, kwargs)

        def fn_super(t):
            x = t.clone().as_subclass(AddOneOnSetItemTensor)
            x[0] = 1.0
            return x

        for backend in ("eager", "aot_eager"):
            torch._dynamo.reset()
            t = torch.zeros(3)
            out = torch.compile(fn_super, backend=backend, fullgraph=True)(t)
            self.assertEqual(out, fn_super(t))
            self.assertEqual(out[0].item(), 2.0)

    def test_tensor_setitem_torch_function_subclass_arg_and_tuple_key(self):
        class InterceptTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.Tensor.__setitem__:
                    with torch._C.DisableTorchFunctionSubclass():
                        x, key, value = args
                        return torch.Tensor.__setitem__(x, key, value * 0 + 9)
                if func is torch.Tensor.__getitem__:
                    with torch._C.DisableTorchFunctionSubclass():
                        x, key = args
                        return torch.Tensor.__getitem__(x, key) + 5
                return super().__torch_function__(func, types, args, kwargs or {})

        class SubA(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.Tensor.__setitem__:
                    with torch._C.DisableTorchFunctionSubclass():
                        x, key, value = args
                        return torch.Tensor.__setitem__(x, key, value * 0 + 11)
                return super().__torch_function__(func, types, args, kwargs or {})

        class SubB(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.Tensor.__setitem__:
                    with torch._C.DisableTorchFunctionSubclass():
                        x, key, value = args
                        return torch.Tensor.__setitem__(x, key, value * 0 + 22)
                return super().__torch_function__(func, types, args, kwargs or {})

        def fn_sub_val(x, val):
            y = x.clone()
            y[0] = val
            return y

        def fn_sub_key(x, idx):
            y = x.clone()
            y[idx] = 1.0
            return y

        def fn_sub_tuple_key(x, idx):
            y = x.clone()
            y[idx, 0] = 1.0
            return y, y[idx, 0]

        def fn_sub_tuple_precedence(x, idx_a, val_b):
            y = x.clone()
            y[idx_a, 0] = val_b
            return y

        for backend in ("eager", "aot_eager"):
            torch._dynamo.reset()
            x1 = torch.zeros(3)
            v = torch.tensor(1.0).as_subclass(InterceptTensor)
            self.assertEqual(
                torch.compile(fn_sub_val, backend=backend, fullgraph=True)(x1, v),
                fn_sub_val(x1, v),
            )

            torch._dynamo.reset()
            idx = torch.tensor([0, 2]).as_subclass(InterceptTensor)
            self.assertEqual(
                torch.compile(fn_sub_key, backend=backend, fullgraph=True)(x1, idx),
                fn_sub_key(x1, idx),
            )

            torch._dynamo.reset()
            x2 = torch.zeros(4, 2)
            self.assertEqual(
                torch.compile(fn_sub_tuple_key, backend=backend, fullgraph=True)(
                    x2, idx
                ),
                fn_sub_tuple_key(x2, idx),
            )

            # Left-to-right overload precedence: SubA in tuple key precedes SubB value.
            torch._dynamo.reset()
            idx_a = torch.tensor([0, 2]).as_subclass(SubA)
            val_b = torch.tensor(1.0).as_subclass(SubB)
            expected_prec = fn_sub_tuple_precedence(x2, idx_a, val_b)
            compiled_prec = torch.compile(
                fn_sub_tuple_precedence, backend=backend, fullgraph=True
            )(x2, idx_a, val_b)
            self.assertEqual(compiled_prec, expected_prec)
            self.assertEqual(compiled_prec[0, 0].item(), 11.0)

    def test_tensor_setitem_torch_function_mode(self):
        class ReplaceWithFiveMode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is torch.Tensor.__setitem__:
                    x, key, value = args
                    return func(x, key, value * 0 + 5)
                return func(*args, **kwargs)

        def fn(t):
            with ReplaceWithFiveMode():
                x = t.clone()
                x[0] = 1.0
                operator.setitem(x, 2, 3.0)
                return x

        for backend in ("eager", "aot_eager"):
            torch._dynamo.reset()
            t = torch.zeros(4)
            self.assertEqual(
                torch.compile(fn, backend=backend, fullgraph=True)(t), fn(t)
            )

    def test_tensor_setitem_overridden_with_torch_function(self):
        class CustomSetItemWithTF(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return super().__torch_function__(func, types, args, kwargs or {})

            def __setitem__(self, key, value):
                super().__setitem__(key, value * 0 + 9)

        def fn(x):
            x[0] = 1.0
            return x

        torch._dynamo.reset()
        x_fg = torch.zeros(3).as_subclass(CustomSetItemWithTF)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Tensor subclass overridden method call"
        ):
            torch.compile(fn, backend="aot_eager", fullgraph=True)(x_fg)

        torch._dynamo.reset()
        x_ref = torch.zeros(3).as_subclass(CustomSetItemWithTF)
        x_cmp = torch.zeros(3).as_subclass(CustomSetItemWithTF)
        self.assertEqual(
            torch.compile(fn, backend="aot_eager")(x_cmp), fn(x_ref)
        )

    def test_tensor_delitem_subclass_skips_torch_function(self):
        calls = []

        class RecordingTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.Tensor.__setitem__:
                    calls.append(func)
                return super().__torch_function__(func, types, args, kwargs or {})

        def fn(x):
            try:
                del x[0]
                return "no error"
            except TypeError as e:
                return str(e)

        x = torch.zeros(3).as_subclass(RecordingTensor)
        result = self._compile(fn, x)
        self.assertIn("Tensor does not support deleting items", result)
        self.assertEqual(calls, [])

    def test_numpy_setitem_sequence_rhs(self):
        # Regression: numpy setitem with a Python sequence RHS. numpy broadcasts
        # the sequence; the tensor setitem path rejects it ("can't assign a
        # tuple/list to a torch.LongTensor"). Mirrors scipy _broadcast_shapes.
        def fn(x):
            a = np.ones((2, 2), dtype=int)
            for row in a:
                row[1:] = (7,)  # STORE_SUBSCR, tuple RHS
            a[0] = [3, 4]  # list RHS
            operator.setitem(a, 1, (5, 6))  # operator.setitem, tuple RHS
            return a, x + 1

        self.assertEqual(self._compile(fn, torch.zeros(1)), fn(torch.zeros(1)))

    def test_missing_half_of_mp_ass_subscript(self):
        # __setitem__ and __delitem__ share mp_ass_subscript, so a type that
        # implements only one still reaches slot_mp_ass_subscript for the other.
        # vectorcall_method then fails the lookup with a bare AttributeError.
        class SetItemOnly:
            def __setitem__(self, k, v):
                pass

        class DelItemOnly:
            def __delitem__(self, k):
                pass

        def fn(x):
            out = []
            try:
                del SetItemOnly()[1]
            except AttributeError as e:
                out.append(str(e))
            try:
                DelItemOnly()[1] = 2
            except AttributeError as e:
                out.append(str(e))
            return out

        self.assertEqual(self._compile(fn, torch.zeros(1)), fn(torch.zeros(1)))

    def test_numpy_delitem_raises(self):
        # NumpyNdarrayVariable.mp_ass_subscript_impl rejects deletion with the
        # same ValueError numpy raises eagerly.
        def fn(x):
            a = np.ones(3, dtype=int)
            try:
                del a[0]
                return "no error"
            except ValueError as e:
                return str(e)

        result = self._compile(fn, torch.zeros(1))
        self.assertIn("cannot delete array elements", result)


class GetItemAcceleratorTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @unittest.skipUnless(has_triton(), "Triton not available")
    @onlyAccelerator
    def test_triton_kernel_getitem_grid(self, device):
        from torch.testing._internal.triton_utils import add_kernel

        def fn(x, y):
            output = torch.zeros_like(x)
            n_elements = output.numel()
            grid = (n_elements // 256,)
            bound = operator.getitem(add_kernel, grid)
            bound(x, y, output, n_elements, BLOCK_SIZE=256)
            return output

        x = torch.randn(256, device=device)
        y = torch.randn(256, device=device)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(fn(x, y), compiled(x, y))


instantiate_device_type_tests(GetItemAcceleratorTests, globals())


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
