# Owner(s): ["module: dynamo"]
import abc

import torch
import torch._dynamo.test_case
from torch.testing._internal.common_utils import (
    HardwareClassification,
    make_dynamo_test,
)


# Tests for the issubclass() builtin
# Mirrors CPython's object_issubclass algorithm in Objects/abstract.c.


class _IssubclassBase:
    pass


class _IssubclassSub(_IssubclassBase):
    pass


class _IssubclassSubSub(_IssubclassSub):
    pass


class _IssubclassOther:
    pass


# Records every __subclasscheck__ call made on _IssubclassMetaWithCheck so
# tests can verify the metaclass method was actually traced (not silently
# constant-folded by generic_issubclass).
_issubclass_metacheck_calls: list = []


class _IssubclassMetaWithCheck(type):
    def __subclasscheck__(cls, subclass):
        _issubclass_metacheck_calls.append(subclass)
        return True


class _IssubclassClassWithMeta(metaclass=_IssubclassMetaWithCheck):
    pass


class _IssubclassMetaNonBool(type):
    def __subclasscheck__(cls, subclass):
        # Non-bool return; CPython coerces via PyObject_IsTrue.
        return 42


class _IssubclassClassWithNonBoolMeta(metaclass=_IssubclassMetaNonBool):
    pass


class _IssubclassMyABC(metaclass=abc.ABCMeta):  # noqa: B024
    pass


class _IssubclassRegisteredViaABC:
    pass


_IssubclassMyABC.register(_IssubclassRegisteredViaABC)


@torch._dynamo.config.patch(enable_trace_unittest=True)
class TestIssubclass(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # --- Built-in types ---

    @make_dynamo_test
    def test_int_is_int(self):
        self.assertTrue(issubclass(int, int))

    @make_dynamo_test
    def test_bool_is_int(self):
        self.assertTrue(issubclass(bool, int))

    @make_dynamo_test
    def test_int_not_str(self):
        self.assertFalse(issubclass(int, str))

    @make_dynamo_test
    def test_object_supertype(self):
        self.assertTrue(issubclass(int, object))
        self.assertTrue(issubclass(str, object))

    # --- User-defined classes ---

    @make_dynamo_test
    def test_sub_of_base(self):
        self.assertTrue(issubclass(_IssubclassSub, _IssubclassBase))

    @make_dynamo_test
    def test_subsub_of_base(self):
        self.assertTrue(issubclass(_IssubclassSubSub, _IssubclassBase))

    @make_dynamo_test
    def test_subsub_of_sub(self):
        self.assertTrue(issubclass(_IssubclassSubSub, _IssubclassSub))

    @make_dynamo_test
    def test_base_not_sub(self):
        self.assertFalse(issubclass(_IssubclassBase, _IssubclassSub))

    @make_dynamo_test
    def test_unrelated_classes(self):
        self.assertFalse(issubclass(_IssubclassSub, _IssubclassOther))
        self.assertFalse(issubclass(_IssubclassOther, _IssubclassSub))

    # --- Tuple of classes ---

    @make_dynamo_test
    def test_tuple_hit_first(self):
        self.assertTrue(issubclass(int, (int, str)))

    @make_dynamo_test
    def test_tuple_hit_second(self):
        self.assertTrue(issubclass(int, (str, int)))

    @make_dynamo_test
    def test_tuple_miss(self):
        self.assertFalse(issubclass(int, (str, float)))

    @make_dynamo_test
    def test_tuple_empty(self):
        self.assertFalse(issubclass(int, ()))

    @make_dynamo_test
    def test_tuple_with_user_classes(self):
        self.assertTrue(issubclass(_IssubclassSub, (_IssubclassOther, _IssubclassBase)))
        self.assertFalse(
            issubclass(_IssubclassOther, (_IssubclassBase, _IssubclassSub))
        )

    # --- PEP 604 Union (X | Y) ---

    @make_dynamo_test
    def test_union_hit(self):
        self.assertTrue(issubclass(int, int | str))

    @make_dynamo_test
    def test_union_miss(self):
        self.assertFalse(issubclass(int, str | bytes))

    @make_dynamo_test
    def test_union_with_user_classes(self):
        self.assertTrue(issubclass(_IssubclassSub, _IssubclassOther | _IssubclassBase))

    # --- Metaclass with __subclasscheck__ ---

    def test_custom_metaclass_subclasscheck(self):
        _issubclass_metacheck_calls.clear()

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            return (
                issubclass(int, _IssubclassClassWithMeta),
                issubclass(str, _IssubclassClassWithMeta),
            )

        self.assertEqual(fn(), (True, True))
        self.assertEqual(_issubclass_metacheck_calls, [int, str])

    @make_dynamo_test
    def test_custom_metaclass_subclasscheck_non_bool(self):
        # __subclasscheck__ returning a non-bool should be coerced via
        # PyObject_IsTrue (abstract.c L2812) — exercises the generic_is_true
        # branch at the bottom of generic_issubclass.
        result = issubclass(int, _IssubclassClassWithNonBoolMeta)
        self.assertIs(result, True)

    # --- abc.ABCMeta ---
    # ABCMeta.__subclasscheck__ lives in <frozen abc> which Dynamo skips; we
    # constant-fold via Python's issubclass when both args are concrete.

    @make_dynamo_test
    def test_abc_register(self):
        self.assertTrue(issubclass(_IssubclassRegisteredViaABC, _IssubclassMyABC))

    @make_dynamo_test
    def test_abc_not_registered(self):
        self.assertFalse(issubclass(_IssubclassOther, _IssubclassMyABC))

    # --- TypeError cases ---

    @make_dynamo_test
    def test_non_class_arg2_doesnt_raise(self):
        self.assertTrue(issubclass(int, (int, 1)))

    @make_dynamo_test
    def test_non_class_arg1_raises(self):
        with self.assertRaisesRegex(TypeError, r"issubclass\(\) arg 1 must be a class"):
            issubclass(1, int)

    @make_dynamo_test
    def test_non_class_arg2_raises(self):
        with self.assertRaisesRegex(
            TypeError,
            r"issubclass\(\) arg 2 must be a class, a tuple of classes, or a union",
        ):
            issubclass(int, 1)

    @make_dynamo_test
    def test_non_class_in_tuple_raises(self):
        # CPython: TypeError when a tuple element isn't a class.
        with self.assertRaises(TypeError):
            issubclass(int, (1, str))

    # --- Identity ---

    @make_dynamo_test
    def test_class_is_subclass_of_itself(self):
        self.assertTrue(issubclass(_IssubclassSub, _IssubclassSub))

    # --- Graph break path ---

    def test_invalid_args_graph_break(self):
        @torch.compile(backend="eager", fullgraph=True)
        def fn(t):
            return issubclass(t, int)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "issubclass.*unsupported",
        ):
            fn(torch.randn(3))

    def test_wrapper_subclass_vmap_compile(self):
        class TransparentTensor(torch.Tensor):
            __torch_function__ = torch._C._disabled_torch_function_impl

            @staticmethod
            def __new__(cls, data):
                if isinstance(data, cls):
                    return data
                if not isinstance(data, torch.Tensor):
                    data = torch.as_tensor(data)
                kwargs = {}
                if data.layout == torch.strided:
                    kwargs["strides"] = data.stride()
                    kwargs["storage_offset"] = data.storage_offset()
                r = torch.Tensor._make_wrapper_subclass(
                    cls,
                    data.shape,
                    dtype=data.dtype,
                    layout=data.layout,
                    device=data.device,
                    requires_grad=data.requires_grad,
                    **kwargs,
                )
                r._data = data
                return r

            def __tensor_flatten__(self):
                return ["_data"], {}

            @classmethod
            def __tensor_unflatten__(
                cls, inner_tensors, metadata, outer_size, outer_stride
            ):
                return cls(inner_tensors["_data"])

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                if kwargs is None:
                    kwargs = {}

                def unwrap(x):
                    if isinstance(x, TransparentTensor):
                        return x._data
                    if isinstance(x, (list, tuple)):
                        return type(x)(unwrap(a) for a in x)
                    return x

                result = func(*unwrap(args), **unwrap(kwargs))
                if isinstance(result, torch.Tensor):
                    return cls(result)
                if isinstance(result, (tuple, list)):
                    return type(result)(
                        cls(r) if isinstance(r, torch.Tensor) else r for r in result
                    )
                return result

        def fn(x, tag):
            return x + tag

        vmapped = torch.vmap(fn, in_dims=(0, None))

        x = torch.randn(8, 4)
        tag = TransparentTensor(torch.tensor([1.0, 2.0, 3.0, 4.0]))

        result_eager = vmapped(x, tag)

        compiled = torch.compile(vmapped, backend="eager", fullgraph=True)
        result_compiled = compiled(x, tag)
        self.assertEqual(result_eager, result_compiled)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
