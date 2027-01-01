# Owner(s): ["module: dynamo"]
import unittest

import torch
import torch._dynamo.test_case
import torch.utils._pytree as pytree
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.two_tensor import TwoTensor
from torch.utils._python_dispatch import return_and_correct_aliasing


class OptionalScaledTensor(torch.Tensor):
    def __new__(
        cls,
        data,
        scale,
        *,
        constant: int = 0,
    ):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            data.size(),
            strides=data.stride(),
            storage_offset=data.storage_offset(),
            dtype=data.dtype,
            layout=data.layout,
            requires_grad=data.requires_grad,
            device=data.device,
        )

    def __init__(self, data: torch.Tensor, scale, constant: int = 0):
        self._data = data
        self._scale = scale
        self._constant = constant

    def __tensor_flatten__(self):
        ctx = {"_constant": self._constant}
        if self._scale is not None:
            return ["_data", "_scale"], ctx
        else:
            return ["_data"], ctx

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        return OptionalScaledTensor(
            inner_tensors["_data"],
            inner_tensors.get("_scale", None),
            constant=metadata["_constant"],
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        scaled_tensor = args[0]
        out = func(scaled_tensor._data, *args[1:], **kwargs)
        if scaled_tensor._scale is not None:
            out = out * scaled_tensor._scale
        return OptionalScaledTensor(
            out, scaled_tensor._scale, constant=scaled_tensor._constant
        )

    def __repr__(self):
        return (
            f"OptionalScaledTensor({self._data.__repr__()}\n{self._scale.__repr__()})"
        )


class CtxSubclassTensor(torch.Tensor):
    """
    Class used to verify guarding on the subclass metadata
    """

    @staticmethod
    def __new__(cls, a, constant):
        shape = a.shape
        kwargs = {}
        kwargs["strides"] = a.stride()
        kwargs["storage_offset"] = a.storage_offset()
        kwargs["device"] = a.device
        kwargs["layout"] = a.layout
        kwargs["requires_grad"] = a.requires_grad
        kwargs["dtype"] = a.dtype
        out = torch.Tensor._make_wrapper_subclass(cls, shape, **kwargs)
        return out

    def __init__(self, a, constant):
        self.a = a
        self.constant = constant

    def __repr__(self):
        a_repr = repr(self.a)
        return f"CtxSubclassTensor({a_repr})"

    def __tensor_flatten__(self):
        return ["a"], (self.constant,)

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, sizes, strides):
        constant = meta[0]
        a = inner_tensors["a"]
        return CtxSubclassTensor(a, constant)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs):
        if kwargs is None:
            kwargs = {}
        biggest_constant = max(
            [
                x.constant
                for x in pytree.tree_flatten(args)[0]
                if isinstance(x, CtxSubclassTensor)
            ]
        )
        args_a = pytree.tree_map(
            lambda x: x.a if isinstance(x, CtxSubclassTensor) else x, args
        )
        kwargs_a = pytree.tree_map(
            lambda x: x.a if isinstance(x, CtxSubclassTensor) else x, kwargs
        )
        out_a = func(*args_a, **kwargs_a)
        out = pytree.tree_map(
            lambda x: (
                CtxSubclassTensor(x, biggest_constant)
                if isinstance(x, torch.Tensor)
                else x
            ),
            out_a,
        )

        if func == torch.ops.aten.mul.Tensor:
            out = out + out.constant

        return return_and_correct_aliasing(func, args, kwargs, out)


class TensorMetadataSubclass(torch.Tensor):
    @staticmethod
    def __new__(cls, data, weights):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            data.shape,
            dtype=data.dtype,
            device=data.device,
            requires_grad=data.requires_grad,
        )

    def __init__(self, data, weights):
        self._data = data
        self._weights = weights

    def __tensor_flatten__(self):
        return ["_data"], {"weights": self._weights}

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, meta, outer_size, outer_stride):
        return cls(inner_tensors["_data"], meta["weights"])

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        def unwrap(t):
            return t._data if isinstance(t, TensorMetadataSubclass) else t

        unwrapped_args = pytree.tree_map(unwrap, args)
        unwrapped_kwargs = pytree.tree_map(unwrap, kwargs)
        out = func(*unwrapped_args, **unwrapped_kwargs)

        if not isinstance(out, torch.Tensor):
            return out

        first_subclass_arg = next(
            t for t in pytree.tree_leaves(args) if isinstance(t, TensorMetadataSubclass)
        )
        return cls(out, first_subclass_arg._weights)


class TensorMetadataSubclassWithCustomGuard(TensorMetadataSubclass):
    @classmethod
    def __metadata_guard__(cls, original_metadata, current_metadata):
        return torch.equal(original_metadata["weights"], current_metadata["weights"])


# Returns True if the function recompiles between inputs1 and inputs2 with the
# specified dynamic setting.
def _recompiles_for_inputs(fn, inputs1, inputs2, dynamic=True):
    compile_count = [0]

    def counter(gm, example_inputs):
        compile_count[0] += 1
        return gm

    compiled_f = torch.compile(fn, fullgraph=True, backend=counter, dynamic=dynamic)
    compiled_f(*inputs1)
    compiled_f(*inputs2)
    return compile_count[0] > 1


def _check_recompiles(self, fn, inputs1, inputs2, expected_recompiles):
    actual_recompiles = _recompiles_for_inputs(fn, inputs1, inputs2)
    self.assertEqual(actual_recompiles, expected_recompiles)


class SubclassGuardTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_wrapper_subclass_guards_on_inner_tensor(self):
        # Holds an inner tensor, that has a distinct shape from the outer wrapper tensor.
        # Also adds additional guards on the inner tensor's sizes.
        # When the first input to an op has x.shape[0] > 5, we insert an extra add node.
        class DoubleSizeMaybeAddGeThreeTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, inner):
                # Double the outer-most dimension
                outer_shape = (inner.shape[0] * 2,) + inner.shape[1:]
                return torch.Tensor._make_wrapper_subclass(
                    # TODO: right now, _make_wrapper_subclass's dynamic shape interaction is not great.
                    # Calling the overload that has kwargs causes us to go down the first overload path,
                    # which will **always** specialize sizes.
                    # We should probably eventually fix this so that the first overload can just handle dynamic shapes.
                    cls,
                    outer_shape,
                    inner.stride(),
                    None,
                    None,
                    inner.dtype,
                    inner.layout,
                    inner.device,
                    False,
                    inner.requires_grad,
                )

            def __init__(self, inner):
                self.inner_elem = inner

            def __tensor_flatten__(self):
                return ["inner_elem"], None

            @staticmethod
            def __tensor_unflatten__(inner_tensors, _, outer_size, outer_stride):
                return DoubleSizeMaybeAddGeThreeTensor(inner_tensors["inner_elem"])

            def __repr__(self):
                return f"DoubleSizeMayberAddGeThreeTensor({repr(self.inner_elem)})"

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                if kwargs is None:
                    kwargs = {}

                args_inner = torch.utils._pytree.tree_map_only(
                    DoubleSizeMaybeAddGeThreeTensor, lambda x: x.inner_elem, args
                )
                out_inner = func(*args_inner, **kwargs)

                # Add guards on the  inner tensor's sizes
                if args_inner[0].shape[0] > 3:
                    out_inner += 2

                return DoubleSizeMaybeAddGeThreeTensor(out_inner)

        curr_var_to_val = None
        curr_var_to_sources = None
        guards = None

        def backend(gm, args):
            context = torch._guards.TracingContext.get()

            # Grab info on sources and guards from the shapeenv
            nonlocal curr_var_to_val
            nonlocal curr_var_to_sources
            nonlocal guards

            guards = [str(g.expr) for g in context.fake_mode.shape_env.guards]
            curr_var_to_val = {
                str(k): v
                for k, v in context.fake_mode.shape_env.backed_var_to_val.items()
            }
            curr_var_to_sources = {
                str(k): v[0].name
                for k, v in context.fake_mode.shape_env.var_to_sources.items()
            }
            return gm

        @torch.compile(backend=backend)
        def fn(x):
            if x.shape[0] < 13:
                return torch.mul(x, x)
            else:
                return torch.div(x, x)

        inp = torch.ones(4, 4)

        x = DoubleSizeMaybeAddGeThreeTensor(inp)
        torch._dynamo.mark_dynamic(x, 0)
        res = fn(x)  # noqa: F841
        # During fakeifying, we end up allocating a separate symint
        # for the outer and inner tensor (in this test, s0 is unused).
        expected_var_to_val = {
            "s50": 4,
            "s77": 8,
        }
        expected_var_to_sources = {
            "s50": "L['x'].inner_elem.size()[0]",
            "s77": "L['x'].size()[0]",
        }
        self.assertEqual(curr_var_to_val, expected_var_to_val)
        self.assertEqual(curr_var_to_sources, expected_var_to_sources)
        self.assertExpectedInline(
            "\n".join(guards),
            """\
Eq(2*s50, s77)
2*s50 < 13
s50 > 3""",
        )

    def test_recompiles_with_optional_inner_tensor(self):
        def f(x):
            return x + 1

        # sub1 does not have the optional tensor specified while sub2 does
        sub1 = OptionalScaledTensor(torch.randn(2, 4), None)
        sub2 = OptionalScaledTensor(torch.randn(2, 4), torch.randn(2, 4))

        # sanity check; don't recompile for same input
        self.assertFalse(_recompiles_for_inputs(f, (sub1,), (sub1,), dynamic=True))
        self.assertFalse(_recompiles_for_inputs(f, (sub2,), (sub2,), dynamic=True))

        # these should recompile; optional tensor changes between specified and unspecified
        self.assertTrue(_recompiles_for_inputs(f, (sub1,), (sub2,), dynamic=True))
        self.assertTrue(_recompiles_for_inputs(f, (sub2,), (sub1,), dynamic=True))

        f_compiled = torch.compile(f, backend="aot_eager")
        self.assertEqual(f(sub1)._data, f_compiled(sub1)._data)
        self.assertEqual(f(sub2)._data, f_compiled(sub2)._data)

    def test_torch_dispatch_subclass_guard_recompile(self):
        x = torch.ones(2, 2)
        x_two = TwoTensor(x.clone(), x.clone())

        def fn(w):
            return torch.add(w, 1.0)

        fn_opt = torch.compile(backend="eager")(fn)

        ref = fn(x_two)
        res = fn_opt(x_two)
        self.assertEqual(ref, res)

        # ensure no recompilation on same input type
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            fn_opt(TwoTensor(x + 1, x + 2))

        # recompile!
        ref = fn(x)
        res = fn_opt(x)
        self.assertEqual(ref, res)

    def test_tensor_subclass_ctx_guards(self):
        x = CtxSubclassTensor(torch.ones(2), 3)
        x2 = CtxSubclassTensor(torch.ones(2), 3)
        x3 = CtxSubclassTensor(torch.ones(2), 4)
        _check_recompiles(self, lambda x: x * x, (x,), (x2,), False)
        _check_recompiles(self, lambda x: x * x, (x,), (x3,), True)

    @parametrize("custom_guard", [False, True])
    def test_tensor_subclass_metadata_recompile_hint(self, custom_guard):
        class CustomGuardTensor(CtxSubclassTensor):
            @classmethod
            def __metadata_guard__(cls, original, current):
                return original == current

        tensor_type = CustomGuardTensor if custom_guard else CtxSubclassTensor
        failures = []
        compiled = torch._dynamo.optimize(
            backend="eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(lambda x: x * x)

        compiled(tensor_type(torch.ones(2), 3))
        compiled(tensor_type(torch.ones(2), 3))
        self.assertEqual(failures, [])
        compiled(tensor_type(torch.ones(2), 2))

        self.assertEqual(len(failures), 1)
        class_name = f"{tensor_type.__module__}.{tensor_type.__qualname__}"
        if custom_guard:
            expected_hint = (
                f"(HINT: {class_name}.__metadata_guard__() rejected the metadata "
                "for x. Keep the metadata stable or change the check "
                "if this difference is safe.)"
            )
        else:
            expected_hint = (
                f"(HINT: Metadata from {class_name}.__tensor_flatten__() for "
                "x no longer matches what Dynamo saw during compilation. "
                "This metadata can affect tensor subclass behavior; keep it stable "
                "or define __metadata_guard__() if some differences are safe.)"
            )
        self.assertIn("___check_metadata_", failures[0])
        self.assertIn(expected_hint, failures[0])

    def test_tensor_subclass_ctx_recursive_guards(self):
        x0 = torch.ones(2, 2)
        x1 = CtxSubclassTensor(x0.clone(), 2)
        x2 = CtxSubclassTensor(x0.clone(), 3)
        tt0 = TwoTensor(x0.clone(), x1)
        tt1 = TwoTensor(x0.clone(), x2)

        _check_recompiles(self, lambda x: x * x, (tt0,), (tt1,), True)

    def test_tensor_subclass_ctx_custom_guards_override(self):
        class CtxSubclassTensorCustomGuardFn(CtxSubclassTensor):
            @classmethod
            def __metadata_guard__(cls, orig_data, other):
                return orig_data[0] <= other[0]

        x = CtxSubclassTensorCustomGuardFn(torch.ones(2), 2)
        x2 = CtxSubclassTensorCustomGuardFn(torch.ones(2), 3)
        x3 = CtxSubclassTensorCustomGuardFn(torch.ones(2), 1)
        _check_recompiles(self, lambda x: x * x, (x,), (x2,), False)
        _check_recompiles(self, lambda x: x * x, (x,), (x3,), True)

    def test_tensor_subclass_ctx_custom_guards_error_arg_num(self):
        import torch._dynamo.exc

        class CtxSubclassTensorCustomGuardFn(CtxSubclassTensor):
            @classmethod
            def __metadata_guard__(cls, y):
                # Shouldn't reach here
                return False

        x = CtxSubclassTensorCustomGuardFn(torch.ones(2), 3)
        self.assertRaisesRegex(
            torch._dynamo.exc.InternalTorchDynamoError,
            "Tensor subclass method __metadata_guard__ must take exactly two subclass metadata arguments",
            lambda: torch.compile(lambda x: x * x, backend="eager")(x),
        )

    def test_tensor_subclass_ctx_custom_guards_error_not_classmethod(self):
        import torch._dynamo.exc

        class CtxSubclassTensorCustomGuardFn(CtxSubclassTensor):
            def __metadata_guard__(self, x, y):
                return False

        x = CtxSubclassTensorCustomGuardFn(torch.ones(2), 3)
        self.assertRaisesRegex(
            torch._dynamo.exc.InternalTorchDynamoError,
            "Tensor subclass method __metadata_guard__ must be a classmethod",
            lambda: torch.compile(lambda x: x * x, backend="eager")(x),
        )

    def test_tensor_subclass_tensor_metadata_requires_custom_guard(self):
        import torch._dynamo.exc

        x = TensorMetadataSubclass(torch.randn(4), torch.randn(5))
        with self.assertRaisesRegex(
            torch._dynamo.exc.InternalTorchDynamoError,
            "returned Tensor metadata.*does not define __metadata_guard__",
        ) as cm:
            torch.compile(lambda x: x * 2, backend="eager")(x)

        self.assertNotIn("Guard failed on the same frame", str(cm.exception))

    def test_tensor_subclass_tensor_metadata_custom_guard(self):
        x = TensorMetadataSubclassWithCustomGuard(torch.randn(4), torch.randn(5))
        same_metadata = TensorMetadataSubclassWithCustomGuard(
            torch.randn(4), x._weights.clone()
        )
        different_metadata = TensorMetadataSubclassWithCustomGuard(
            torch.randn(4), torch.randn(5)
        )

        def fn(x):
            return x * 2

        _check_recompiles(self, fn, (x,), (same_metadata,), False)
        _check_recompiles(self, fn, (x,), (different_metadata,), True)

    def test_tensor_subclass_registered_pytree_metadata_without_key_flatten(self):
        class MetadataWithoutKeyFlatten:
            def __init__(self, value):
                self.value = value

            def __eq__(self, other):
                return (
                    isinstance(other, MetadataWithoutKeyFlatten)
                    and self.value == other.value
                )

        pytree.register_pytree_node(
            MetadataWithoutKeyFlatten,
            lambda x: ([x.value], None),
            lambda values, _: MetadataWithoutKeyFlatten(values[0]),
        )

        try:
            x = TensorMetadataSubclass(torch.randn(4), MetadataWithoutKeyFlatten(5))
            same_metadata = TensorMetadataSubclass(
                torch.randn(4), MetadataWithoutKeyFlatten(5)
            )
            different_metadata = TensorMetadataSubclass(
                torch.randn(4), MetadataWithoutKeyFlatten(6)
            )

            def fn(x):
                return x * 2

            _check_recompiles(self, fn, (x,), (same_metadata,), False)
            _check_recompiles(self, fn, (x,), (different_metadata,), True)
        finally:
            pytree._deregister_pytree_node(MetadataWithoutKeyFlatten)

    def test_tensor_subclass_metadata_with_symint(self):
        # TENSOR_SUBCLASS_METADATA_MATCH replaces SymInts in metadata with
        # _AnyCompare sentinels so that (a) deepcopy doesn't pull in the
        # ShapeEnv, (b) dynamic dims aren't over-guarded, and (c) unbacked
        # SymInts don't cause errors.
        from torch._subclasses.fake_tensor import FakeTensorMode

        shape_env = ShapeEnv()
        fake_mode = FakeTensorMode(shape_env=shape_env)
        sym_ctx = StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC],
        )
        fake_t = fake_mode.from_tensor(torch.randn(8), symbolic_context=sym_ctx)
        sym_int = fake_t.shape[0]  # SymInt with hint 8

        # Construct a real tensor whose metadata contains a SymInt.
        x1 = CtxSubclassTensor(torch.randn(8, 8), sym_int)

        @torch.compile(backend="eager", dynamic=True, fullgraph=True)
        def f(x):
            return x * x

        f(x1)

        # Without the fix, the guard stores the SymInt's hint value (8)
        # and recompiles when it sees a different constant. With the fix,
        # the SymInt position is replaced by _AnyCompare so the guard
        # passes for any constant value.
        x2 = CtxSubclassTensor(torch.randn(8, 8), 3)
        _check_recompiles(self, f, (x1,), (x2,), False)


instantiate_parametrized_tests(SubclassGuardTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
