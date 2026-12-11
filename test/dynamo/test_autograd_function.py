# Owner(s): ["module: dynamo"]
import contextlib
import copy
import math
import types
import unittest
from dataclasses import dataclass
from unittest import mock

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch._dynamo.utils
import torch.autograd.forward_ad as fwAD
from torch._dynamo.testing import AotEagerAndRecordGraphs
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    skipIfCppFakeTensor,
)
from torch.testing._internal.triton_utils import HAS_GPU, requires_gpu
from torch.testing._internal.two_tensor import TwoTensor
from torch.utils._debug_mode import DebugMode


device_type = (
    acc.type if (acc := torch.accelerator.current_accelerator(True)) else "cpu"
)

if HAS_GPU:
    import triton

    from torch.testing._internal.triton_utils import add_kernel


class CustomFunc1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, foo):
        return foo + foo

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class CustomFunc3(torch.autograd.Function):
    # Test there is graph break in forward function
    @staticmethod
    def forward(ctx, foo):
        result = foo + foo
        torch._dynamo.graph_break()
        result = result + foo
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (result,) = ctx.saved_tensors
        return grad_output * math.sqrt(result.numel())


class Module1(torch.nn.Module):
    def forward(self, foo):
        return CustomFunc1().apply(foo)


class Module2(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fn = CustomFunc1.apply

    def forward(self, foo):
        return self.fn(foo)


class Module3(torch.nn.Module):
    def forward(self, foo):
        return CustomFunc1().apply(foo)


class Module4(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fn = CustomFunc1.apply

    def forward(self, foo):
        return self.fn(foo)


class Module5(torch.nn.Module):
    def forward(self, foo):
        return CustomFunc3().apply(foo)


class Module6(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fn = CustomFunc3.apply

    def forward(self, foo):
        return self.fn(foo)


class LinearFunction(torch.autograd.Function):
    # Note that forward, setup_context, and backward are @staticmethods
    @staticmethod
    def forward(input, weight, bias):
        output = input.mm(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        return output

    @staticmethod
    # inputs is a Tuple of all of the inputs passed to forward.
    # output is the output of the forward().
    def setup_context(ctx, inputs, output):
        input, weight, bias = inputs
        ctx.save_for_backward(input, weight, bias)

    # This function has only a single output, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_input = grad_output.mm(weight)
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().mm(input)
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0)

        return grad_input, grad_weight, grad_bias


class ModuleLinear(torch.nn.Module):
    def forward(self, input, weight, bias=None):
        return LinearFunction.apply(input, weight, bias)


class MaterializingGradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.set_materialize_grads(False)
        return x.clone(), x.clone()

    @staticmethod
    def backward(ctx, grad_out1, grad_out2):
        return grad_out1, grad_out2


class MaterializingGradModule(torch.nn.Module):
    def forward(self, x):
        return MaterializingGradFunction.apply(x)


class CustomFuncBwdPrintGraphBreak(torch.autograd.Function):
    @staticmethod
    def forward(ctx, foo):
        return torch.add(foo, foo)

    @staticmethod
    def backward(ctx, grad_output):
        print("graph break!")
        return grad_output


class CustomFuncBwdPrintModule(torch.nn.Module):
    def forward(self, x):
        return CustomFuncBwdPrintGraphBreak.apply(x)


class CustomFuncStrideBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, foo):
        return torch.add(foo, foo)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * grad_output.stride()[-1]


class CustomFuncStrideModule(torch.nn.Module):
    def forward(self, x):
        return CustomFuncStrideBwd.apply(x)


class CustomFuncSaveForBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, foo):
        result = foo + foo
        result = result + foo
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (result,) = ctx.saved_tensors
        return grad_output * math.sqrt(result.numel())


class SaveForBwdModule(torch.nn.Module):
    def forward(self, foo):
        return CustomFuncSaveForBwd().apply(foo)


class ContextSaveAndMark(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        with torch.no_grad():
            ctx.save_for_backward(x)
            ctx.mark_non_differentiable(x)
            return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class ContextMarkAndSave(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        with torch.no_grad():
            ctx.mark_non_differentiable(x)
            ctx.save_for_backward(x)
            return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class InplaceDouble(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.mark_dirty(x)
        x.mul_(2)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad * 2


class ModuleWithGradFunc(torch.nn.Module):
    def __init__(self, func):
        super().__init__()
        self.f = func.apply

    def forward(self, x):
        return self.f(x)


class AutogradFunctionTests(torch._dynamo.test_case.TestCase):
    # Sound behaviors, tested for working capture
    def test_function_ctx_does_not_instantiate_function(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.scale = 3
                return x.sin()

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * ctx.scale

        def fn(x):
            return Foo.apply(x)

        x = torch.randn(3, requires_grad=True)
        ref = fn(x)
        with mock.patch.object(
            torch.autograd.Function,
            "__init__",
            side_effect=AssertionError("deprecated Function instantiated"),
        ):
            res = torch.compile(fn, backend="eager", fullgraph=True)(x)

        self.assertEqual(res, ref)

    def test_autograd_function_equivalence(self):
        for grad in [True, False]:
            for i in range(1, 5):
                torch._dynamo.reset()
                model = globals()[f"Module{i}"]()
                opt_model = torch.compile(model, backend="eager")
                self.assertTrue(
                    torch.allclose(
                        opt_model(torch.ones(2, 3, requires_grad=grad)),
                        torch.tensor([2.0], requires_grad=grad),
                    )
                )

    def test_autograd_function_has_graph_break(self):
        for grad in [True, False]:
            x = torch.randn(10, requires_grad=grad)
            for model in [Module5(), Module6()]:
                torch._dynamo.reset()
                cnts = torch._dynamo.testing.CompileCounter()
                opt_model = torch.compile(model, backend=cnts)
                for _ in range(3):
                    ref = model(x)
                    res = opt_model(x)
                    self.assertTrue(torch.allclose(ref, res))
                self.assertEqual(cnts.frame_count, 2)

    def test_linear_setup_context(self):
        model = ModuleLinear()
        opt_model = torch.compile(model, backend="eager", fullgraph=True)
        input = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
        weight = torch.randn(3, 2, dtype=torch.double, requires_grad=True)
        eager_result = model(input, weight)
        optim_result = opt_model(input, weight)
        self.assertEqual(optim_result, eager_result)

    def test_is_setup_context_defined_compiles(self):
        from torch.autograd.function import _is_setup_context_defined

        class InheritedSetupContext(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.sin()

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        class OverrideSetupContext(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x.cos()

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        def fn(x):
            y = InheritedSetupContext.apply(x)
            if _is_setup_context_defined(InheritedSetupContext.setup_context):
                y = y + 1
            else:
                y = y + 2
            if _is_setup_context_defined(OverrideSetupContext.setup_context):
                y = y + 4
            else:
                y = y + 8
            return y

        x = torch.randn(2, 2, requires_grad=True)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))
        self.assertEqual(cnt.frame_count, 1)

    @parametrize("requires_grad", (False, True))
    @parametrize("use_instance", (False, True))
    def test_apply_recompiles_after_setup_context_replacement(
        self, requires_grad, use_instance
    ):
        class Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx_or_x, x=None):
                if x is None:
                    return ctx_or_x + 1
                return x + 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        def fn(x):
            target = Function() if use_instance else Function
            return target.apply(x)

        x = torch.randn(2, requires_grad=requires_grad)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), x + 2)
        self.assertEqual(cnt.frame_count, 1)

        def setup_context(ctx, inputs, output):
            pass

        Function.setup_context = staticmethod(setup_context)
        self.assertEqual(fn(x), x + 1)
        self.assertEqual(opt_fn(x), x + 1)
        self.assertEqual(cnt.frame_count, 2)

    @parametrize(
        "overridden,expected_call",
        (
            (False, "uses the inherited setup_context"),
            (True, "uses a custom setup_context"),
        ),
    )
    @parametrize("grad_enabled", (False, True))
    def test_apply_guards_setup_context_identity(
        self, overridden, expected_call, grad_enabled
    ):
        class Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx_or_x, x=None):
                return (ctx_or_x if x is None else x) + 1

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        if overridden:

            def setup_context(ctx, inputs, output):
                pass

            Function.setup_context = staticmethod(setup_context)

        def fn(x):
            return Function.apply(x)

        x = torch.randn(2, requires_grad=True)
        failures = []
        opt_fn = torch._dynamo.optimize(
            "eager",
            nopython=True,
            guard_fail_fn=lambda failure: failures.append(failure.reason),
        )(fn)
        with torch.set_grad_enabled(grad_enabled):
            self.assertEqual(opt_fn(x), x + 1)

            original = Function.setup_context
            replacement = types.FunctionType(original.__code__, original.__globals__)
            Function.setup_context = staticmethod(replacement)
            with torch._dynamo.config.patch(error_on_recompile=True):
                with self.assertRaisesRegex(
                    torch._dynamo.exc.RecompileError, "setup_context"
                ):
                    opt_fn(x)
        self.assertEqual(len(failures), 1)
        self.assertIn("___check_obj_id(Function.setup_context", failures[0])
        self.assertIn(
            "(HINT: This torch.autograd.Function.apply call",
            failures[0],
        )
        self.assertIn("torch.autograd.function.FunctionCtx", failures[0])
        self.assertIn(expected_call, failures[0])
        self.assertIn("torch.no_grad()", failures[0])

    def test_apply_override_not_routed_to_autograd_function(self):
        class Function(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x + 1

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        def replacement(cls, x):
            return x + 10

        Function.apply = classmethod(replacement)
        target = Function.apply

        def fn(target, x):
            return target(x)

        x = torch.randn(2)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(target, x), x + 10
        )

    def test_classmethod_descriptor_binds_autograd_function(self):
        class Double(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        raw = torch._C._FunctionBase.__dict__["apply"]

        def fn(x):
            return raw.__get__(None, Double)(x)

        x = torch.randn(3, requires_grad=True)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_bound_builtin_apply_stored_alias_guarded(self):
        class Function(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x + 1

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        class Holder:
            pass

        holder = Holder()
        holder.target = Function.apply

        def fn(x):
            return holder.target(x)

        x = torch.randn(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), x + 1)

        replacement = Function.__subclasshook__
        self.assertIs(replacement.__self__, Function)
        holder.target = replacement
        with torch._dynamo.config.patch(error_on_recompile=True):
            with self.assertRaisesRegex(
                torch._dynamo.exc.RecompileError, "holder.*target"
            ):
                opt_fn(x)

    def test_apply_uses_setup_context_identity(self):
        class EqualToEverything:
            def __eq__(self, other):
                return True

            def __ne__(self, other):
                return False

            def __call__(self, ctx, inputs, output):
                pass

        class Function(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x + 1

            setup_context = staticmethod(EqualToEverything())

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        def fn(x):
            return Function.apply(x)

        x = torch.randn(2)
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(x), fn(x))

    def test_classmethod_recompiles_after_replacement(self):
        class Function(torch.autograd.Function):
            @classmethod
            def add(cls, x):
                return x + 1

        def fn(x):
            return Function.add(x)

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(2)
        self.assertEqual(opt_fn(x), x + 1)
        self.assertEqual(opt_fn(x), x + 1)
        self.assertEqual(cnt.frame_count, 1)

        def add_two(cls, x):
            return x + 2

        Function.add = classmethod(add_two)
        self.assertEqual(opt_fn(x), x + 2)
        self.assertEqual(cnt.frame_count, 2)

        def add_three(cls, x):
            return x + 3

        Function.add.__func__.__code__ = add_three.__code__
        self.assertEqual(opt_fn(x), x + 3)
        self.assertEqual(cnt.frame_count, 3)

        saved = Function.add

        def compare(x):
            return x + (1 if Function.add == saved else 2)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unresolved GetAttrVariable comparison"
        ):
            torch.compile(compare, backend="eager", fullgraph=True)(x)

    def test_sourceless_static_and_class_methods_compile(self):
        class Function(torch.autograd.Function):
            @staticmethod
            def add(x):
                return x + 1

            @classmethod
            def multiply(cls, x):
                return x * 2

        def fn(x):
            obj = Function()
            return obj.add(x) + obj.multiply(x)

        x = torch.randn(2)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), x * 3 + 1)
        self.assertEqual(opt_fn(x), x * 3 + 1)
        self.assertEqual(cnt.frame_count, 1)

        Function.add = staticmethod(lambda x: x + 3)
        Function.multiply = classmethod(lambda cls, x: x * 4)
        self.assertEqual(opt_fn(x), x * 5 + 3)
        self.assertEqual(cnt.frame_count, 2)

        def multiply_five(cls, x):
            return x * 5

        Function.multiply.__func__.__code__ = multiply_five.__code__
        self.assertEqual(opt_fn(x), x * 6 + 3)
        self.assertEqual(cnt.frame_count, 3)

    def test_staticmethod_recompiles_after_descriptor_kind_change(self):
        class Base(torch.autograd.Function):
            @staticmethod
            def add(*args):
                return args[-1] + (1 if len(args) == 1 else 100)

        class Function(Base):
            pass

        raw = Base.__dict__["add"].__func__

        def fn(x):
            return Function().add(x)

        x = torch.randn(2)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), x + 1)
        self.assertEqual(cnt.frame_count, 1)

        Function.add = raw
        self.assertEqual(fn(x), x + 100)
        with torch._dynamo.config.patch(error_on_recompile=True):
            with self.assertRaisesRegex(
                torch._dynamo.exc.RecompileError, "Function.*add"
            ):
                opt_fn(x)

    def test_classmethod_recompiles_after_binding_change(self):
        class Other:
            pass

        class Function(torch.autograd.Function):
            @classmethod
            def add(cls, x):
                return x + (1 if cls is Function else 100)

        raw = Function.__dict__["add"].__func__

        def fn(x):
            return Function.add(x)

        x = torch.randn(2)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), x + 1)
        self.assertEqual(cnt.frame_count, 1)

        Function.add = types.MethodType(raw, Other)
        self.assertEqual(fn(x), x + 100)
        with torch._dynamo.config.patch(error_on_recompile=True):
            with self.assertRaisesRegex(
                torch._dynamo.exc.RecompileError, "Function.*add"
            ):
                opt_fn(x)

    def test_classmethod_shared_descriptor_guards_owner(self):
        def add(cls, x):
            return x + 1

        shared = classmethod(add)

        class Base1(torch.autograd.Function):
            pass

        class Base2(torch.autograd.Function):
            pass

        Base1.add = shared
        Base2.add = shared

        class Function1(Base1):
            pass

        class Function2(Base2):
            pass

        def fn(x):
            return Function1.add(x), Function2.add(x)

        x = torch.randn(2)
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        self.assertEqual(opt_fn(x), (x + 1, x + 1))
        self.assertEqual(cnt.frame_count, 1)

        Base2.add = classmethod(lambda cls, x: x + 200)
        self.assertEqual(fn(x), (x + 1, x + 200))
        self.assertEqual(opt_fn(x), (x + 1, x + 200))
        self.assertEqual(cnt.frame_count, 2)

    def test_staticmethod_identity_recompiles_after_replacement(self):
        from torch.autograd.function import _is_setup_context_defined

        class Function(torch.autograd.Function):
            pass

        def fn(x):
            if _is_setup_context_defined(Function.setup_context):
                return x + 1
            return x + 2

        def instance_fn(x):
            obj = Function()
            if _is_setup_context_defined(obj.setup_context):
                return x + 1
            return x + 2

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(2)
        self.assertEqual(opt_fn(x), x + 2)
        self.assertEqual(opt_fn(x), x + 2)
        self.assertEqual(cnt.frame_count, 1)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unresolved GetAttrVariable comparison"
        ):
            torch.compile(instance_fn, backend="eager", fullgraph=True)(x)

        setup_context = Function.setup_context
        replacement = types.FunctionType(
            setup_context.__code__, setup_context.__globals__
        )
        Function.setup_context = staticmethod(replacement)
        self.assertEqual(opt_fn(x), x + 1)
        self.assertEqual(cnt.frame_count, 2)

    def test_apply_reference_does_not_recompile(self):
        class MyFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        def fn(x):
            f = MyFn.apply
            return f(x)

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(2)

        self.assertEqual(opt_fn(x), x * 2)
        self.assertEqual(opt_fn(x), x * 2)

        self.assertEqual(cnt.frame_count, 1)

    def test_backward_reference_still_uses_staticmethod_path(self):
        class MyFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        def fn(ctx, g):
            f = MyFn.backward
            return f(ctx, g)

        compiled_fn = torch.compile(fn, fullgraph=True, backend="eager")

        class FakeCtx:
            pass

        ctx = FakeCtx()
        g = torch.randn(2)
        result = compiled_fn(ctx, g)

        self.assertEqual(result, g * 2)

    def test_missing_attribute_graph_breaks(self):
        class Function(torch.autograd.Function):
            pass

        def fn(x):
            return x + Function.missing

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Missing attribute on torch.autograd.Function subclass",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(2))

    def test_missing_attribute_hasattr(self):
        class Function(torch.autograd.Function):
            pass

        def fn(x):
            return x + 1, hasattr(Function, "missing")

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        x = torch.randn(2)
        self.assertEqual(opt_fn(x), (x + 1, False))
        self.assertEqual(cnt.frame_count, 1)
        Function.missing = 1
        self.assertEqual(opt_fn(x), (x + 1, True))
        self.assertEqual(cnt.frame_count, 2)

    def test_class_protocols_distinguish_instances(self):
        class Function(torch.autograd.Function):
            __hash__ = object.__hash__

        registry = {Function}

        def fn(x):
            instance = Function()
            return (
                x + 1,
                issubclass(Function, torch.autograd.Function),
                Function in registry,
                instance is Function,
                instance in registry,
            )

        x = torch.randn(2)
        expected = fn(x)
        opt_fn = torch.compile(fn, backend="eager")
        self.assertEqual(opt_fn(x), expected)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x), expected
        )

        def hash_fn():
            instance = Function()
            return hash(instance) == hash(Function)

        self.assertEqual(hash_fn(), False)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Comparison on compile-time-only id or hash value",
        ):
            torch.compile(hash_fn, backend="eager", fullgraph=True)()

        Function.__hash__ = int.__hash__
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported autograd.Function method"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)
        for test_fn in (fn, opt_fn):
            with self.assertRaisesRegex(TypeError, "descriptor '__hash__'"):
                test_fn(x)

    def test_instance_hash_with_unguardable_class_source(self):
        class Function(torch.autograd.Function):
            pass

        @torch._dynamo.assume_constant_result
        def get_cls():
            return Function

        def class_fn(x):
            return x + 1, get_cls() in {Function}

        def instance_fn(x):
            return x + 1, get_cls()() in {0}

        x = torch.randn(2)
        self.assertEqual(
            torch.compile(class_fn, backend="eager", fullgraph=True)(x), class_fn(x)
        )
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported, "Unsupported autograd.Function method"
        ):
            torch.compile(instance_fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(torch.compile(instance_fn, backend="eager")(x), instance_fn(x))

    @parametrize("name", ("__name__", "__bases__"))
    def test_dunder_attribute_uses_generic_getattr(self, name):
        class Function(torch.autograd.Function):
            pass

        def fn(x):
            return x, getattr(Function, name)

        x = torch.randn(2)
        self.assertEqual(
            torch.compile(fn, backend="eager", fullgraph=True)(x),
            fn(x),
        )

    def test_unhashable_staticmethod_graph_breaks(self):
        class UnhashableCallable:
            __hash__ = None

            def __call__(self, x):
                return x + 1

        class Function(torch.autograd.Function):
            add = staticmethod(UnhashableCallable())

        def fn(x):
            return Function.add(x)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Unsupported callable in torch.autograd.Function staticmethod",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(2))

    def test_descriptor_getter_does_not_run_during_tracing(self):
        calls = []

        class Descriptor:
            def __get__(self, obj, owner):
                calls.append(None)
                return len(calls)

        class Function(torch.autograd.Function):
            value = Descriptor()

        def fn(x):
            return x, Function.value

        x = torch.randn(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), (x, 1))
        self.assertEqual(opt_fn(x), (x, 2))
        self.assertEqual(calls, [None, None])

    def test_staticmethod_subclass_getter_does_not_run_during_tracing(self):
        calls = []

        class CustomStaticmethod(staticmethod):
            def __get__(self, obj, owner):
                calls.append(None)
                return super().__get__(obj, owner)

        class Function(torch.autograd.Function):
            add = CustomStaticmethod(lambda x: x + 1)

        def fn(x):
            return Function.add(x)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Unsupported autograd.Function method",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(torch.randn(2))
        self.assertEqual(calls, [])

    def test_materialize_grad(self):
        model = MaterializingGradModule()
        opt_model = torch.compile(model, backend="eager")
        x = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
        optim_result = opt_model(x)
        eager_result = model(x)
        self.assertEqual(optim_result, eager_result)

    def test_print_in_bwd(self):
        model = CustomFuncBwdPrintModule()
        opt_model = torch.compile(model, backend="eager", fullgraph=True)
        x = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Dynamo does not know how to trace builtin operator `print`",
        ):
            opt_model(x)

    def test_stride_in_bwd(self):
        torch._dynamo.utils.counters.clear()
        cnt = torch._dynamo.testing.CompileCounter()
        model = CustomFuncStrideModule()
        opt_model = torch.compile(backend=cnt, fullgraph=True)(model)
        x1 = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
        x2 = copy.deepcopy(x1)
        ref = model(x1)
        ref.backward(x1.clone().detach())
        res = opt_model(x2)
        res.backward(x2.clone().detach())

        self.assertEqual(ref, res)
        self.assertEqual(x1.grad, x2.grad)
        self.assertEqual(cnt.frame_count, 1)

    def test_enum_arg(self):
        from enum import Enum

        class SomeEnum(Enum):
            A = 0
            B = 1

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, e):
                if e is SomeEnum.A:
                    return x.sin()
                else:
                    return x.cos()

            @staticmethod
            def backward(ctx, g):
                return g

        @torch.compile(backend="eager", fullgraph=True)
        def f(x, enum):
            output = Foo.apply(
                x,
                enum,
            )
            return output

        x = torch.tensor([[1.0, 2, 3], [4, 5, 6]], requires_grad=True)
        y = f(x, SomeEnum.A)
        self.assertEqual(y, x.sin())

    def test_save_for_bwd(self):
        model = SaveForBwdModule()
        opt_model = torch.compile(model, backend="eager", fullgraph=True)
        x = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
        opt_model(x)

    def test_allow_in_graph(self):
        torch._dynamo.utils.counters.clear()
        cnt = torch._dynamo.testing.CompileCounter()

        @torch._dynamo.allow_in_graph
        class AllowInGraphFunc(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                torch._dynamo.graph_break()
                ctx.x0 = x.size(0)
                return x * 2

            @staticmethod
            def backward(ctx, grad_out):
                return grad_out * ctx.x0

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x):
            return AllowInGraphFunc.apply(x)

        x = torch.rand(2, 3, requires_grad=True)
        result = fn(x)

        self.assertEqual(result, AllowInGraphFunc.apply(x))
        self.assertEqual(cnt.frame_count, 1)

    def test_once_differentiable(self):
        from torch.autograd.function import once_differentiable

        torch._dynamo.utils.counters.clear()
        cnt = torch._dynamo.testing.CompileCounter()

        class ScaleGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            @once_differentiable
            def backward(ctx, grad):
                return grad * 0.5

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x):
            return ScaleGradient.apply(x)

        x = torch.randn(3, requires_grad=True)
        result = fn(x)

        self.assertEqual(result, ScaleGradient.apply(x))
        self.assertEqual(cnt.frame_count, 1)

    def test_classmethod(self):
        class Shake(torch.autograd.Function):
            @classmethod
            def forward(cls, ctx, foo):
                return foo + foo

            @classmethod
            def backward(cls, ctx, grad_output):
                return grad_output

        def f(x):
            return Shake.apply(x)

        x = torch.randn(4, 4, 4, 4, requires_grad=True)
        opt_m = torch.compile(backend="eager")(f)
        opt_m(x)

    def test_function_context_save_and_mark(self):
        mod = ModuleWithGradFunc(ContextSaveAndMark)
        args, kwargs = ([torch.rand([1])], {})
        before = mod(*args, **kwargs)

        torch._dynamo.reset()
        compiled_model = torch.compile(mod, backend="eager")
        after = compiled_model(*args, **kwargs)
        self.assertEqual(before, after)

    def test_function_context_mark_and_save(self):
        mod = ModuleWithGradFunc(ContextMarkAndSave)
        args, kwargs = ([torch.rand([1])], {})
        before = mod(*args, **kwargs)

        torch._dynamo.reset()
        compiled_model = torch.compile(mod, backend="eager")
        after = compiled_model(*args, **kwargs)
        self.assertEqual(before, after)

    def test_mark_dirty_discarded_output_grad(self):
        class TimesThreeInplace(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                x.mul_(3)
                ctx.mark_dirty(x)
                return x

            @staticmethod
            def backward(ctx, grad):
                return grad * 3

        def fn(w):
            y = torch.ones(2, 2) @ w
            TimesThreeInplace.apply(y)
            return y.sum()

        def grad_for(compiled):
            torch._dynamo.reset()
            w = torch.eye(2, requires_grad=True)
            f = torch.compile(fn, backend="eager", fullgraph=True) if compiled else fn
            loss = f(w)
            loss.backward()
            return loss.detach(), w.grad

        eager_loss, eager_grad = grad_for(compiled=False)
        compiled_loss, compiled_grad = grad_for(compiled=True)

        self.assertEqual(eager_loss, compiled_loss)
        self.assertEqual(eager_grad, compiled_grad)

    def test_mark_dirty_on_view_preserves_error(self):
        class Inplace(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                x.add_(1)
                ctx.mark_dirty(x)
                return x

            @staticmethod
            def backward(ctx, grad):
                return grad

        def fn(x):
            return Inplace.apply(x.view_as(x))

        x = torch.randn(2, requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError, "a view of a leaf Variable that requires grad"
        ):
            torch.compile(fn, backend="eager")(x)

        torch._dynamo.reset()
        x = torch.randn(2, requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError, "a view of a leaf Variable that requires grad"
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

    # apply() inlines forward() when grad mode is off or no input requires grad.
    @parametrize("backend", ("eager", "aot_eager", "inductor"))
    @parametrize("grad_mode", ("no_grad", "inference_mode", "enable_grad"))
    def test_mark_dirty_without_grad(self, backend, grad_mode):
        def fn(x, weight):
            for _ in range(3):
                x = InplaceDouble.apply(x)
            # fairscale's RowParallelLinear all_reduces its linear output in place.
            return x, InplaceDouble.apply(torch.nn.functional.linear(x, weight))

        x, weight = torch.randn(4), torch.randn(3, 4)
        cnt = torch._dynamo.testing.CompileCounterWithBackend(backend)
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)
        with getattr(torch, grad_mode)():
            ref = fn(x.clone(), weight)
            res = opt_fn(x, weight)
        self.assertEqual(res, ref)
        self.assertIs(res[0], x)
        self.assertEqual(cnt.frame_count, 1)

    @parametrize("backend", ("eager", "aot_eager", "inductor"))
    def test_mark_dirty_without_grad_parameter(self, backend):
        def fn(param):
            with torch.no_grad():
                InplaceDouble.apply(param)

        param = torch.nn.Parameter(torch.ones(4))
        cnt = torch._dynamo.testing.CompileCounterWithBackend(backend)
        torch.compile(fn, backend=cnt, fullgraph=True)(param)
        self.assertEqual(param, torch.full((4,), 2.0))
        self.assertEqual(cnt.frame_count, 1)

    def test_mark_dirty_without_grad_export(self):
        class Mod(torch.nn.Module):
            def forward(self, x):
                return InplaceDouble.apply(x.sin())

        x = torch.randn(4)
        ep = torch.export.export(Mod(), (x,), strict=True)
        self.assertEqual(ep.module()(x), Mod()(x))

    @parametrize("requires_grad", (False, True))
    def test_mark_dirty_live_ctx_graph_breaks(self, requires_grad):
        class Inplace(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                torch._dynamo.graph_break()
                ctx.mark_dirty(x)
                x.mul_(2)
                return x

            @staticmethod
            def backward(ctx, grad):
                return grad * 2

        def fn(x):
            y = x.clone()
            return y, Inplace.apply(y)

        x = torch.ones(4, requires_grad=requires_grad)
        torch._dynamo.utils.counters.clear()
        y, out = torch.compile(fn, backend="eager")(x)
        # The break makes apply() run eagerly, so the resumed forward() gets the
        # live C++ ctx, which only CPython can mark dirty.
        self.assertIs(out, y)
        breaks = torch._dynamo.utils.counters["graph_break"]
        self.assertTrue(any("context `mark_dirty`" in gb for gb in breaks))

    def test_multi_output(self):
        torch._dynamo.utils.counters.clear()
        cnt = torch._dynamo.testing.CompileCounter()

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone(), x.clone()

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad1 + grad2

        @torch.compile(backend=cnt, fullgraph=True)
        def f(x):
            return Foo.apply(x)

        x = torch.randn(3, requires_grad=True)
        result = f(x)

        self.assertEqual(result, Foo.apply(x))
        self.assertEqual(cnt.frame_count, 1)

    def test_data_in_bwd(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input_tensor):
                ctx.save_for_backward(input_tensor)
                return input_tensor * 3

            @staticmethod
            def backward(ctx, grad_output):
                (input_tensor,) = ctx.saved_tensors

                # Modify gradient using .data (Dangerous: Breaks autograd tracking!)
                modified_grad = grad_output.clone()
                modified_grad.data[input_tensor.data < 0] = (
                    0  # Zero-out gradients for negative inputs
                )

                return modified_grad * 3

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x):
            return Foo.apply(x)

        x = torch.tensor([-2.0, 1.0, 3.0], requires_grad=True)
        res = fn(x)
        self.assertEqual(res, Foo.apply(x))
        res.sum().backward()
        self.assertEqual(x.grad, torch.tensor([0.0, 3.0, 3.0]))

    def test_requires_grad_in_bwd(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return torch.sin(x + 1)

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                if grad_output.requires_grad:
                    return grad_output * torch.sin(
                        x + 1
                    )  # Wrong gradient, we should never get here.
                else:
                    return grad_output * torch.cos(x + 1)

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x):
            return Foo.apply(x)

        x = torch.tensor([1.0, 3.0], requires_grad=True)
        res = fn(x)
        self.assertEqual(res, Foo.apply(x))
        res.sum().backward()
        self.assertEqual(x.grad, torch.cos(x + 1))

    def test_amp_custom_fwd_bwd(self):
        torch._dynamo.utils.counters.clear()
        cnt = torch._dynamo.testing.CompileCounter()

        class MyMM(torch.autograd.Function):
            @staticmethod
            @torch.amp.custom_fwd(device_type=device_type)
            def forward(ctx, a, b):
                ctx.save_for_backward(a, b)
                return a.mm(b)

            @staticmethod
            @torch.amp.custom_bwd(device_type=device_type)
            def backward(ctx, grad):
                a, b = ctx.saved_tensors
                return grad.mm(b.t()), a.t().mm(grad)

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(a, b):
            return MyMM.apply(a, b)

        a = torch.randn([64, 64], dtype=torch.float32, requires_grad=True)
        b = torch.randn([64, 64], dtype=torch.float32, requires_grad=True)
        res = fn(a, b)
        grad = torch.randn_like(res)
        res.backward(grad)

        self.assertEqual(res, MyMM.apply(a, b))
        self.assertEqual(cnt.frame_count, 1)

    def test_set_materialize_grads_no_graph_break(self):
        class MulY(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.set_materialize_grads(True)
                return x * 3

            @staticmethod
            def backward(ctx, grad_out):
                return grad_out * 3

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            return MulY.apply(x)

        x = torch.tensor(2.0, requires_grad=True)
        result = f(x)
        result.sum().backward()
        self.assertEqual(result, MulY.apply(x))
        self.assertEqual(x.grad, 3.0)

    def test_user_defined_object_as_input(self):
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        @dataclass
        class Weird:
            x: int
            b: torch.Tensor
            c: torch.Tensor

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x: torch.Tensor, weird: Weird, z: torch.Tensor):
                ctx.save_for_backward(weird.b, weird.c)
                return weird.b * weird.c * x.clone()

            @staticmethod
            def backward(ctx, grad):
                b, c = ctx.saved_tensors
                return grad * b * c, None, grad * 2

        @torch.compile(backend=cnt, fullgraph=True)
        def f(x, weird, z):
            return Foo.apply(x, weird, z)

        x = torch.tensor(2.0, requires_grad=True)
        weird = Weird(1.2, torch.tensor(2.5, requires_grad=True), torch.tensor(3.5))
        z = torch.tensor(3.0, requires_grad=True)

        result = f(x, weird, z)
        result.sum().backward()

        self.assertEqual(result, Foo.apply(x, weird, z))
        self.assertEqual(x.grad, 2.5 * 3.5)
        self.assertEqual(z.grad, 2.0)
        self.assertEqual(weird.b.grad, None)

        # check Dynamo captured graph is correct!
        actual_graph = torch._dynamo.testing.normalize_gm(
            cnt.graphs[0].print_readable(print_output=False)
        )
        self.assertExpectedInline(
            actual_graph,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_weird_b: "f32[]", L_weird_c: "f32[]", L_x_: "f32[]", L_z_: "f32[]"):
        l_weird_b = L_weird_b
        l_weird_c = L_weird_c
        l_x_ = L_x_
        l_z_ = L_z_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_weird_b, l_weird_c, l_x_, l_z_, non_differentiable_idx = [], saved_for_backward_idx = [0, 1]);  fwd_body_0 = bwd_body_0 = l_weird_b = l_weird_c = l_x_ = l_z_ = None
        getitem: "f32[]" = autograd_function_apply[0];  autograd_function_apply = None
        return (getitem,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad_outs: "f32[]", intermediate_l_weird_b: "f32[]", intermediate_l_weird_c: "f32[]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            mul: "f32[]" = grad_outs * intermediate_l_weird_b;  intermediate_l_weird_b = None
            mul_1: "f32[]" = mul * intermediate_l_weird_c;  mul = intermediate_l_weird_c = None
            mul_2: "f32[]" = grad_outs * 2;  grad_outs = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (None, None, mul_1, mul_2)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_weird_b: "f32[]", l_weird_c: "f32[]", l_x_: "f32[]", l_z_: "f32[]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            mul: "f32[]" = l_weird_b * l_weird_c
            clone: "f32[]" = l_x_.clone();  l_x_ = None
            outs: "f32[]" = mul * clone;  mul = clone = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((outs,), (l_weird_b, l_weird_c))
""",
        )

    def test_tensor_list_as_input(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, tl):
                ctx.save_for_backward(tl[0], tl[1])
                return x.clone() * (tl[0] + tl[1])

            @staticmethod
            def backward(ctx, grad):
                tl0, tl1 = ctx.saved_tensors
                return grad * (tl0 + tl1), None

        @torch.compile(backend="aot_eager", fullgraph=True)
        def f(x, tl):
            return Foo.apply(x, tl)

        x = torch.tensor(2.0, requires_grad=True)
        tl = [
            torch.tensor(3.0, requires_grad=True),
            torch.tensor(4.0, requires_grad=True),
        ]

        result = f(x, tl)
        result.sum().backward()

        self.assertEqual(result, Foo.apply(x, tl))
        self.assertEqual(x.grad, 7.0)
        self.assertEqual(tl[0].grad, None)
        self.assertEqual(tl[1].grad, None)

    def test_multiple_different_non_tensor_inputs(self):
        @dataclass
        class Weird:
            x: int
            b: torch.Tensor
            c: torch.Tensor

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weird, z, tl):
                ctx.save_for_backward(weird.b, weird.c, tl[0], tl[1])
                return x.clone() * weird.b * weird.c * tl[0]

            @staticmethod
            def backward(ctx, grad):
                b, c, tl0, _ = ctx.saved_tensors
                return grad * b * c * tl0, None, grad * 2, None

        @torch.compile(backend="aot_eager", fullgraph=True)
        def f(x, weird, z, tl):
            return Foo.apply(x, weird, z, tl)

        x = torch.tensor(2.0, requires_grad=True)
        weird = Weird(
            1.2,
            torch.tensor(2.5, requires_grad=True),
            torch.tensor(3.5, requires_grad=True),
        )
        z = torch.tensor(3.0, requires_grad=True)
        tl = [
            torch.tensor(0.5, requires_grad=True),
            torch.tensor(0.6, requires_grad=True),
        ]

        result = f(x, weird, z, tl)
        result.sum().backward()

        self.assertEqual(result, Foo.apply(x, weird, z, tl))
        self.assertEqual(x.grad, 2.5 * 3.5 * 0.5)
        self.assertEqual(z.grad, 2.0)
        self.assertEqual(weird.b.grad, None)
        self.assertEqual(weird.c.grad, None)
        self.assertEqual(tl[0].grad, None)
        self.assertEqual(tl[1].grad, None)

    def test_backward_returns_none_for_tensor_input(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                ctx.save_for_backward(y)
                return x.clone() * y

            @staticmethod
            def backward(ctx, grad):
                (y,) = ctx.saved_tensors
                return grad * y, None

        @torch.compile(backend="aot_eager", fullgraph=True)
        def f(x, y):
            return Foo.apply(x, y)

        x = torch.tensor(2.0, requires_grad=True)
        y = torch.tensor(3.0, requires_grad=True)

        result = f(x, y)
        result.sum().backward()

        self.assertEqual(result, Foo.apply(x, y))
        self.assertEqual(x.grad, 3.0)
        self.assertEqual(y.grad, None)

    def test_function_with_bound_free_variable(self):
        class LowerBound(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inputs, bound):
                ctx.save_for_backward(inputs, inputs.new_ones(1) * bound)
                return inputs.clamp(min=bound)

            @staticmethod
            def backward(ctx, grad_output):
                inputs, bound = ctx.saved_tensors
                return (inputs >= bound) * grad_output, None

        class MyMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gamma = torch.nn.Parameter(torch.rand([4, 128, 32, 32]))

            def forward(self, x):
                gamma = LowerBound.apply(self.gamma, 1)
                return x + gamma

        mod = MyMod()
        args, kwargs = ([torch.rand([4, 128, 32, 32])], {})
        before = mod(*args, **kwargs)

        compiled_model = torch.compile(mod, backend="eager")
        after = compiled_model(*args, **kwargs)
        self.assertEqual(before, after)

    def test_forward_returns_constant(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x, [1, 2, 3]  # Tensor and list of integers

            @staticmethod
            def backward(ctx, grad_output1, grad_output2):
                return grad_output1

        @torch.compile(backend="aot_eager", fullgraph=True)
        def f(x):
            return Foo.apply(x)

        x = torch.tensor(2.0, requires_grad=True)
        result = f(x)
        result[0].sum().backward()

        self.assertEqual(result, Foo.apply(x))

    # I pulled all of these test cases from test_autograd.py
    # In the future, we should make the Dynamo test suite actually
    # run on test_autograd.py (it's disabled right now) and delete these.
    def test_smoke_from_test_autograd(self):
        def mult1(x):
            return x.prod(dim=-1).prod(dim=-1)

        class Mult(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = mult1(x)
                ctx.save_for_backward(x, y)
                return y

            @staticmethod
            def backward(ctx, grad_output):
                x, y = ctx.saved_tensors
                return (grad_output * y)[:, None, None] / x

        mult2 = Mult.apply

        class Double(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = x**2
                ctx.save_for_backward(x, y)
                return y

            @staticmethod
            def backward(ctx, grad_output):
                x, _ = ctx.saved_tensors
                return grad_output * 2 * x

        # this is equivalent, but uses the output of .forward() in .backward()
        class Double2(Double):
            @staticmethod
            def backward(ctx, grad_output):
                x, y = ctx.saved_tensors
                return grad_output * 2 * y / x

        double = Double.apply
        double2 = Double2.apply

        class Identity(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                return a, a + b

            @staticmethod
            def backward(ctx, grad_a, grad_b):
                return grad_a + grad_b, grad_b

        class MyFunc2(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                return inp.clone()

            @staticmethod
            def backward(ctx, gO):
                return torch.tensor(float("nan")).expand(10, 10)

        def run_fn(a):
            out = MyFunc2.apply(a)
            return out.sum()

        class MyFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                return inp.view_as(inp)

            @staticmethod
            def backward(ctx, grad):
                return grad

        class MyAdder(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                a.add_(b)
                ctx.mark_dirty(a)
                return a

            @staticmethod
            def backward(ctx, grad):
                return grad, grad

        class InplaceMul(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                result = x.mul_(2)
                ctx.mark_dirty(result)
                return result

            @staticmethod
            def backward(ctx, grad_output):
                pass

            @staticmethod
            def jvp(ctx, x_t):
                if jvp_err:  # noqa: F821
                    return x_t
                else:
                    return x_t.mul_(2)

        class MyFn2(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                return x + y, x

            @staticmethod
            def vjp(ctx, gO1, gO2):
                return gO1 + gO2, gO1

            @staticmethod
            def jvp(ctx, x_t, y_t):
                return x_t + y_t, fn(x_t)  # noqa: F821

        class MyFn3(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp, inplace):
                view = inp.clone()[:3]
                if inplace:
                    view += 2
                return view

            @staticmethod
            def backward(ctx, grad):
                return grad, None

        def test():
            x = torch.ones(2, 4, 4).requires_grad_()
            mult2(x)

            x = torch.tensor(2).double().requires_grad_()
            double(x)
            double2(x)

            x = torch.randn(5, 5, requires_grad=True)
            y = torch.randn(5, 5, requires_grad=True)
            Identity.apply(x, y)

            a = torch.rand(1, 2)
            b = torch.rand(1, requires_grad=True)
            MyFn.apply(a)

            a = torch.ones(2, requires_grad=True)
            b = torch.ones(2, requires_grad=True)
            c = MyAdder.apply(a.clone(), b)
            c.sum().backward()

            z = torch.tensor(1.0, requires_grad=True)
            x = z.clone()
            y = InplaceMul.apply(x)

            a = torch.tensor(1.0, dtype=torch.double, requires_grad=True)
            b = torch.tensor(1.0, dtype=torch.double, requires_grad=True)
            c = torch.tensor(1.0, dtype=torch.double)
            d = torch.tensor(1.0, dtype=torch.double)
            MyFn2.apply(a, b)
            MyFn2.apply(c, d)

            base = torch.rand(10, requires_grad=True)
            MyFn3.apply(base, False)

        test()
        opt_test = torch.compile(test, backend="eager")
        opt_test()

    def test_tensor_subclass_intermediary_input(self):
        class FooTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data, config, scale):
                self = torch.Tensor._make_wrapper_subclass(
                    cls,
                    config[0],
                    strides=config[1],
                    storage_offset=config[2],
                    dtype=config[3],
                    layout=config[4],
                    requires_grad=config[5],
                    device=data.device,
                )
                self._data = data
                self._config = config
                self._scale = scale
                return self

            def __repr__(self):
                return "FooTensor"

            def __tensor_flatten__(self):
                return ("_data", "_scale"), (self._config,)

            @staticmethod
            def __tensor_unflatten__(tensors, metadatas, outer_size, outer_stride):
                return FooTensor(tensors["_data"], metadatas[0], tensors["_scale"])

            @classmethod
            def __torch_dispatch__(cls, func, types, args, kwargs=None):
                # handling clone and view is so dynamo fakefication passes, it's not
                # intended to be handling user code
                if func == torch.ops.aten.clone.default:
                    return FooTensor(
                        args[0]._data.clone(), args[0]._config, args[0]._scale
                    )
                elif func == torch.ops.aten.view.default:
                    new_data = args[0]._data.view(*args[1:])
                    return FooTensor(new_data, args[0]._config, args[0]._scale)

                raise NotImplementedError

        class foo_autograd_fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                # access some data from `x`, where `x` is a tensor subclass
                x2 = x._data + 1.0
                # create and return a tensor subclass from within a torch.autograd.Function
                x3 = FooTensor(x2, x._config, x._scale)
                return x3._data

            @staticmethod
            def backward(ctx, g):
                return g

        x_ref = torch.randn(4, 4).requires_grad_(True)
        x = copy.deepcopy(x_ref)
        scale = torch.tensor(1.0)
        # Weird that this is needed, but not having this breaks a lot of things
        torch._dynamo.allow_in_graph(FooTensor)

        def foo(x, scale):
            config = (
                x.size(),
                x.stride(),
                x.storage_offset(),
                x.dtype,
                x.layout,
                x.requires_grad,
            )
            x = FooTensor(x, config, scale)
            x = foo_autograd_fn.apply(x)
            return x

        y_ref = foo(x_ref, scale)
        y_ref.sum().backward()

        foo_opt = torch.compile(foo, backend="eager")
        y = foo_opt(x, scale)
        y.sum().backward()

        self.assertEqual(y, y_ref)
        self.assertEqual(x.grad, x_ref.grad)

    def test_assert_is_contiguous_after_matmul(self):
        class LinearFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight):
                ctx.save_for_backward(x, weight)
                y = x.matmul(weight.t())
                return y

            @staticmethod
            def backward(ctx, grad_output):
                x, weight = ctx.saved_tensors
                grad_x = grad_output.matmul(weight)
                assert grad_x.is_contiguous()  # noqa: S101
                grad_weight = grad_output.transpose(0, 1).matmul(x)

                return grad_x, grad_weight

        def fn(x, weight):
            return LinearFunction.apply(x, weight)

        x1 = torch.randn(5, 3, requires_grad=True)
        x2 = copy.deepcopy(x1)
        W1 = torch.randn(4, 3, requires_grad=True)
        W2 = copy.deepcopy(W1)

        y1 = fn(x1, W1)
        y1.sum().backward()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        y2 = opt_fn(x2, W2)
        y2.sum().backward()

        self.assertEqual(y1, y2)
        self.assertEqual(x1.grad, x2.grad)
        self.assertEqual(W1.grad, W2.grad)
        self.assertEqual(cnts.frame_count, 1)

    def test_assert_is_contiguous_on_grad_output_directly(self):
        class LinearFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight):
                ctx.save_for_backward(x, weight)
                y = x.matmul(weight.t())
                return y

            @staticmethod
            def backward(ctx, grad_output):
                assert grad_output.is_contiguous()  # noqa: S101
                x, weight = ctx.saved_tensors
                grad_x = grad_output.matmul(weight)
                grad_weight = grad_output.transpose(0, 1).matmul(x)

                return grad_x, grad_weight

        def fn(x, weight):
            return LinearFunction.apply(x, weight)

        x1 = torch.randn(5, 3, requires_grad=True)
        x2 = copy.deepcopy(x1)
        W1 = torch.randn(4, 3, requires_grad=True)
        W2 = copy.deepcopy(W1)

        y1 = fn(x1, W1)
        y1.backward(y1.clone().detach().requires_grad_(True))

        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        opt_fn = torch.compile(fn, backend=cnt)
        y2 = opt_fn(x2, W2)
        y2.backward(y2.clone().detach().requires_grad_(True))

        self.assertEqual(y1, y2)
        self.assertEqual(x1.grad, x2.grad)
        self.assertEqual(W1.grad, W2.grad)

        # Check the inserted .contiguous() call is there!
        actual_graph = torch._dynamo.testing.normalize_gm(
            cnt.graphs[0].print_readable(print_output=False)
        )
        self.assertExpectedInline(
            actual_graph,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_weight_: "f32[4, 3]", L_x_: "f32[5, 3]"):
        l_weight_ = L_weight_
        l_x_ = L_x_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_weight_, l_x_, non_differentiable_idx = [], saved_for_backward_idx = [0, 1]);  fwd_body_0 = bwd_body_0 = l_weight_ = l_x_ = None
        getitem: "f32[5, 4]" = autograd_function_apply[0];  autograd_function_apply = None
        return (getitem,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad_y: "f32[5, 4]", intermediate_l_weight_: "f32[4, 3]", intermediate_l_x_: "f32[5, 3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            contiguous: "f32[5, 4]" = grad_y.contiguous();  grad_y = None

            grad_x: "f32[5, 3]" = contiguous.matmul(intermediate_l_weight_);  intermediate_l_weight_ = None

            transpose: "f32[4, 5]" = contiguous.transpose(0, 1);  contiguous = None
            grad_weight: "f32[4, 3]" = transpose.matmul(intermediate_l_x_);  transpose = intermediate_l_x_ = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (grad_weight, grad_x)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_weight_: "f32[4, 3]", l_x_: "f32[5, 3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            t: "f32[3, 4]" = l_weight_.t()
            y: "f32[5, 4]" = l_x_.matmul(t);  t = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((y,), (l_weight_, l_x_))
""",
        )

    def test_smuggle_symint_issue_111031(self):
        from torch.autograd import Function

        class Foo(Function):
            @staticmethod
            def forward(ctx, x):
                ctx.x0 = x.size(0)
                return x * 2

            @staticmethod
            def backward(ctx, grad_out):
                return grad_out * ctx.x0

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True, dynamic=True)
        def foo(x):
            return Foo.apply(x)

        foo(torch.randn(2, requires_grad=True))
        self.assertEqual(cnts.frame_count, 1)

    def test_needs_input_grad(self):
        cnt = torch._dynamo.testing.CompileCounter()

        class NeedsInputGradFunc(torch.autograd.Function):
            @staticmethod
            def forward(ctx, foo):
                result = foo + foo
                ctx.save_for_backward(result)
                return result

            @staticmethod
            @torch.compile(backend=cnt, fullgraph=True)
            def backward(ctx, grad_output):
                (result,) = ctx.saved_tensors
                if ctx.needs_input_grad[0]:
                    return grad_output * result.sin()
                return None

        x = torch.randn(10, requires_grad=True)
        NeedsInputGradFunc.apply(x).sum().backward()
        self.assertEqual(x.grad.shape, x.shape)
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(cnt.op_count, 2)

    def test_needs_input_grad_setter_roundtrip(self):
        # When backward is traced by Dynamo, a store to ctx.needs_input_grad
        # must be honored on subsequent reads. Regression test for the read
        # short-circuiting to the construction-time value and dropping the store.
        sentinel = ([False, True],)
        seen = {}

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                return x + y

            @staticmethod
            @torch.compile(backend="eager", fullgraph=True)
            def backward(ctx, grad_output):
                seen["original"] = ctx.needs_input_grad
                ctx.needs_input_grad = sentinel
                seen["after_set"] = ctx.needs_input_grad
                ctx.needs_input_grad = None
                seen["after_none"] = ctx.needs_input_grad
                ctx.needs_input_grad = seen["original"]
                seen["after_restore"] = ctx.needs_input_grad
                del ctx.needs_input_grad
                seen["after_del"] = ctx.needs_input_grad
                return grad_output, None

        x = torch.randn(3, requires_grad=True)
        Foo.apply(x, torch.randn(3)).sum().backward()
        self.assertEqual(seen["original"], (True, False))
        self.assertIs(seen["after_set"], sentinel)
        self.assertIsNone(seen["after_none"])
        self.assertIs(seen["after_restore"], seen["original"])
        self.assertIsNone(seen["after_del"])
        self.assertEqual(x.grad, torch.ones_like(x))

    def test_repeated_save_for_backward_calls(self):
        from torch.autograd import Function

        class Foo(Function):
            @staticmethod
            def forward(ctx, x, y):
                ctx.save_for_backward(x)
                ctx.save_for_backward(x, y)
                return x * y

            @staticmethod
            def backward(ctx, grad_out):
                x, y = ctx.saved_tensors
                return grad_out * x, grad_out * y

        cnts = torch._dynamo.testing.CompileCounter()

        def foo(x, y):
            return Foo.apply(x, y)

        x_ref = torch.randn(2, requires_grad=True)
        y_ref = torch.randn(2, requires_grad=True)
        x_test = x_ref.detach().clone().requires_grad_()
        y_test = y_ref.detach().clone().requires_grad_()

        out_ref = foo(x_ref, y_ref)
        out_ref.sum().backward()

        out_test = torch.compile(foo, backend=cnts)(x_test, y_test)
        out_test.sum().backward()

        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(out_ref, out_test)
        self.assertEqual(x_ref.grad, x_test.grad)
        self.assertEqual(y_ref.grad, y_test.grad)

    def test_smuggle_tensor_and_complex_structures(self):
        from torch.autograd import Function

        class Foo(Function):
            @staticmethod
            def forward(ctx, x):
                ctx.x0 = x
                ctx.x1 = [1, 2, 3]
                return x * 2

            @staticmethod
            def backward(ctx, grad_out):
                x0mul = grad_out * ctx.x0
                for i in ctx.x1:
                    x0mul = (x0mul * i) + x0mul
                return x0mul

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, fullgraph=True, dynamic=True)
        def foo(x):
            return Foo.apply(x)

        foo(torch.randn(2, requires_grad=True)).sum().backward()
        self.assertEqual(cnts.frame_count, 1)

    def test_int_output(self):
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x, y):
                out1 = x.sin()
                out2 = out1.to(dtype=torch.int)
                return out1, out2

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad1.cos(), grad1 * 0.0

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x, y):
            return MyFunction.apply(x, y)

        x = torch.tensor(10.0, requires_grad=True)
        y = torch.tensor(20.0, requires_grad=True)
        ref1, ref2 = MyFunction.apply(x, y)
        res1, res2 = fn(x, y)
        self.assertEqual(ref1, res1)
        self.assertEqual(ref2, res2)
        # Ensure out1 requires gradients, out2 does not.
        self.assertTrue(ref1.requires_grad)
        self.assertTrue(res1.requires_grad)
        self.assertFalse(ref2.requires_grad)
        self.assertFalse(res2.requires_grad)

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    @torch._functorch.config.patch(guess_tangent_strides_as_outputs=True)
    def test_set_output_grad_dtype(self):
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        class ToBFloat16(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.set_output_grad_dtype(torch.float32)
                return x.to(torch.bfloat16)

            @staticmethod
            def backward(ctx, grad):
                return grad

        def fn(x, y):
            # fp32 * bf16 sends an fp32 gradient into ToBFloat16's bf16 output.
            return ToBFloat16.apply(x) * y

        x = torch.ones(4, requires_grad=True)
        # 1 + 2**-9 is exact in fp32 but rounds to 1 in bf16.
        y = torch.full((4,), 1 + 2**-9)
        fn(x, y).sum().backward()
        ref_grad, x.grad = x.grad, None
        out = torch.compile(fn, backend=cnt, fullgraph=True)(x, y).sum()
        with DebugMode() as debug_mode:
            out.backward()
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(x.grad, ref_grad, atol=0, rtol=0)
        # The gradient stays fp32: no cast to bf16 and back.
        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    aten::ones_like(t: f32[], pin_memory=False, memory_format=torch.preserve_format)  ->  t: f32[]
    aten::expand(t: f32[], [4])  ->  t: f32[4]
    aten::empty_strided([4], [1], dtype=torch.float32, layout=torch.strided, device=cpu, pin_memory=False)  ->  t: f32[4]
    aten::copy_(t: f32[4], t: f32[4])  ->  t: f32[4]
    aten::mul.Tensor(t: f32[4], t: f32[4])  ->  t: f32[4]
    aten::detach(t: f32[4])  ->  t: f32[4]""",
        )

    @unittest.skipIf(not torch.distributed.is_available(), "requires distributed")
    @torch._functorch.config.patch(guess_tangent_strides_as_outputs=True)
    def test_set_output_grad_dtype_non_tensor_output(self):
        # The traced autograd.Function drops the non-tensor output, so the
        # declarations must be remapped to its remaining outputs.
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        class ToBFloat16(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                ctx.set_output_grad_dtype(None, torch.bfloat16, torch.float32)
                return 2, x.to(torch.bfloat16), y.to(torch.bfloat16)

            @staticmethod
            def backward(ctx, grad_n, grad_x, grad_y):
                return grad_x, grad_y

        def fn(x, y, z):
            # fp32 * bf16 sends fp32 gradients into both bf16 outputs.
            n, x_bf16, y_bf16 = ToBFloat16.apply(x, y)
            return (x_bf16 * z + y_bf16 * z) * n

        x = torch.ones(4, requires_grad=True)
        y = torch.ones(4, requires_grad=True)
        # 1 + 2**-9 is exact in fp32 but rounds to 1 in bf16.
        z = torch.full((4,), 1 + 2**-9)
        fn(x, y, z).sum().backward()
        ref_grads, x.grad, y.grad = (x.grad, y.grad), None, None
        out = torch.compile(fn, backend=cnt, fullgraph=True)(x, y, z).sum()
        with DebugMode() as debug_mode:
            out.backward()
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual((x.grad, y.grad), ref_grads, atol=0, rtol=0)
        # Only x's gradient, declared bf16, is cast to bf16 and back; y's,
        # declared fp32, stays fp32.
        self.assertExpectedInline(
            debug_mode.debug_string(),
            """\
    aten::ones_like(t: f32[], pin_memory=False, memory_format=torch.preserve_format)  ->  t: f32[]
    aten::expand(t: f32[], [4])  ->  t: f32[4]
    aten::empty_strided([4], [1], dtype=torch.float32, layout=torch.strided, device=cpu, pin_memory=False)  ->  t: f32[4]
    aten::copy_(t: f32[4], t: f32[4])  ->  t: f32[4]
    aten::mul.Tensor(t: f32[4], 2)  ->  t: f32[4]
    aten::mul.Tensor(t: f32[4], t: f32[4])  ->  t: f32[4]
    aten::mul.Tensor(t: f32[4], t: f32[4])  ->  t: f32[4]
    aten::_to_copy(t: f32[4], dtype=torch.bfloat16)  ->  t: bf16[4]
    aten::_to_copy(t: bf16[4], dtype=torch.float32)  ->  t: f32[4]
    aten::detach(t: f32[4])  ->  t: f32[4]
    aten::detach(t: f32[4])  ->  t: f32[4]""",
        )

    def test_set_output_grad_dtype_invalid_declarations(self):
        # Invalid declarations graph break, so eager raises its error.
        cases = {
            "too few": ((), False, "number of declarations"),
            "too many": (
                (torch.float32, torch.float32),
                False,
                "number of declarations",
            ),
            "dtype on non-tensor output": (
                (torch.float32, torch.float32),
                True,
                "not a differentiable tensor",
            ),
        }
        for name, (dtypes, non_tensor_output, eager_error) in cases.items():

            class ToBFloat16(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    ctx.set_output_grad_dtype(*dtypes)
                    out = x.to(torch.bfloat16)
                    return (2, out) if non_tensor_output else out

                @staticmethod
                def backward(ctx, *grads):
                    return grads[-1]

            def fn(x):
                return ToBFloat16.apply(x)

            x = torch.ones(4, requires_grad=True)
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, eager_error):
                    fn(x)
                torch._dynamo.reset()
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported, "invalid set_output_grad_dtype"
                ):
                    torch.compile(fn, backend="eager", fullgraph=True)(x)
                torch._dynamo.reset()
                with self.assertRaisesRegex(RuntimeError, eager_error):
                    torch.compile(fn, backend="eager")(x)

    def test_mark_non_differentiable(self):
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x, y):
                out1 = x.sin()
                out2 = y * 2
                ctx.mark_non_differentiable(out2)
                return out1, out2

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad1.cos(), grad2 * 0.0

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x, y):
            return MyFunction.apply(x, y)

        x = torch.tensor(10.0, requires_grad=True)
        y = torch.tensor(20.0, requires_grad=True)
        ref1, ref2 = MyFunction.apply(x, y)
        res1, res2 = fn(x, y)
        self.assertEqual(ref1, res1)
        self.assertEqual(ref2, res2)
        # Ensure out1 requires gradients, out2 does not.
        self.assertTrue(ref1.requires_grad)
        self.assertTrue(res1.requires_grad)
        self.assertFalse(ref2.requires_grad)
        self.assertFalse(res2.requires_grad)
        res1.sum().backward()

        # check Dynamo captured graph is correct!
        actual_graph = torch._dynamo.testing.normalize_gm(
            cnt.graphs[0].print_readable(print_output=False)
        )
        self.assertExpectedInline(
            actual_graph,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[]", L_y_: "f32[]"):
        l_x_ = L_x_
        l_y_ = L_y_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, l_y_, non_differentiable_idx = [1], saved_for_backward_idx = []);  fwd_body_0 = bwd_body_0 = l_x_ = l_y_ = None
        getitem: "f32[]" = autograd_function_apply[0]
        getitem_1: "f32[]" = autograd_function_apply[1];  autograd_function_apply = None
        return (getitem, getitem_1)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad_out1: "f32[]", grad_out2: "f32[]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            cos: "f32[]" = grad_out1.cos();  grad_out1 = None
            mul: "f32[]" = grad_out2 * 0.0;  grad_out2 = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (cos, mul)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_x_: "f32[]", l_y_: "f32[]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            out1: "f32[]" = l_x_.sin();  l_x_ = None

            out2: "f32[]" = l_y_ * 2;  l_y_ = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((out1, out2), ())
""",
        )

    def test_mark_multi_output_non_differentiable(self):
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x, y, z):
                out1 = x.sin()
                out2 = y * 2
                out3 = z + 3
                ctx.mark_non_differentiable(out2, out3)
                return out1, out2, out3

            @staticmethod
            def backward(ctx, grad1, grad2, grad3):
                return grad1.cos(), grad2, grad3

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x, y, z):
            return MyFunction.apply(x, y, z)

        x = torch.tensor(10.0, requires_grad=True)
        y = torch.tensor(20.0, requires_grad=True)
        z = torch.tensor(30.0, requires_grad=True)
        ref1, ref2, ref3 = MyFunction.apply(x, y, z)
        res1, res2, res3 = fn(x, y, z)
        self.assertEqual(ref1, res1)
        self.assertEqual(ref2, res2)
        self.assertEqual(ref3, res3)
        # Ensure out1 requires gradients, out2 does not.
        self.assertTrue(ref1.requires_grad)
        self.assertTrue(res1.requires_grad)
        self.assertFalse(ref2.requires_grad)
        self.assertFalse(res2.requires_grad)
        self.assertFalse(ref3.requires_grad)
        self.assertFalse(res3.requires_grad)
        res1.sum().backward()

    def _check_marks_match_eager(self, func_cls):
        # Runs func_cls.apply in eager and compiled, compares outputs,
        # requires_grad, grad_fn presence, whether each output is a view and
        # input gradients, and returns the eager outputs and the Dynamo graph.
        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")

        @torch.compile(backend=cnt, fullgraph=True)
        def fn(x):
            return func_cls.apply(x)

        x_ref = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        x_res = x_ref.detach().clone().requires_grad_(True)
        refs = func_cls.apply(x_ref)
        ress = fn(x_res)
        self.assertEqual(type(refs), type(ress))
        if not isinstance(refs, tuple):
            refs, ress = (refs,), (ress,)
        self.assertEqual(len(refs), len(ress))
        for ref, res in zip(refs, ress):
            self.assertEqual(ref, res)
            if isinstance(ref, torch.Tensor):
                self.assertEqual(ref.requires_grad, res.requires_grad)
                self.assertEqual(ref.grad_fn is None, res.grad_fn is None)
                self.assertEqual(ref._is_view(), res._is_view())
        for x, outs in ((x_ref, refs), (x_res, ress)):
            diff_outs = [
                o for o in outs if isinstance(o, torch.Tensor) and o.requires_grad
            ]
            if diff_outs:
                sum(o.sum() for o in diff_outs).backward()
        self.assertEqual(x_ref.grad, x_res.grad)
        self.assertEqual(cnt.frame_count, 1)
        graph = torch._dynamo.testing.normalize_gm(
            cnt.graphs[0].print_readable(print_output=False)
        )
        return refs, graph

    def test_mark_single_output_non_differentiable(self):
        # https://github.com/pytorch/pytorch/issues/205009
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x):
                out = x * 2
                ctx.mark_non_differentiable(out)
                return out

            @staticmethod
            def backward(ctx, grad):
                return None

        (ref,), actual_graph = self._check_marks_match_eager(MyFunction)
        self.assertFalse(ref.requires_grad)
        self.assertExpectedInline(
            actual_graph,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3]"):
        l_x_ = L_x_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, non_differentiable_idx = [0], saved_for_backward_idx = []);  fwd_body_0 = bwd_body_0 = l_x_ = None
        getitem: "f32[3]" = autograd_function_apply[0];  autograd_function_apply = None
        return (getitem,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (None,)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_x_: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            out: "f32[3]" = l_x_ * 2;  l_x_ = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((out,), ())
""",
        )

    def test_mark_non_differentiable_in_backward_single_output(self):
        # https://github.com/pytorch/pytorch/issues/205009
        # A single-tensor output, with ctx.mark_non_differentiable called only
        # in backward, where it has no effect in eager.
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                out = grad * 2
                ctx.mark_non_differentiable(out)
                return out

        (ref,), actual_graph = self._check_marks_match_eager(MyFunction)
        self.assertTrue(ref.requires_grad)
        self.assertIn("non_differentiable_idx = []", actual_graph)

    def test_mark_non_differentiable_in_forward_and_backward(self):
        # A mark made in backward must not replace the marks made in forward.
        from torch.autograd import Function

        class SingleOutput(Function):
            @staticmethod
            def forward(ctx, x):
                out = x * 2
                ctx.mark_non_differentiable(out)
                return out

            @staticmethod
            def backward(ctx, grad):
                out = grad * 2
                ctx.mark_non_differentiable(out)
                return out

        class MultiOutput(Function):
            @staticmethod
            def forward(ctx, x):
                out1 = x * 2
                out2 = x * 3
                ctx.mark_non_differentiable(out1)
                return out1, out2

            @staticmethod
            def backward(ctx, grad1, grad2):
                out = grad2 * 3
                ctx.mark_non_differentiable(out)
                return out

        (ref,), actual_graph = self._check_marks_match_eager(SingleOutput)
        self.assertFalse(ref.requires_grad)
        self.assertExpectedInline(
            actual_graph,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3]"):
        l_x_ = L_x_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, non_differentiable_idx = [0], saved_for_backward_idx = []);  fwd_body_0 = bwd_body_0 = l_x_ = None
        getitem: "f32[3]" = autograd_function_apply[0];  autograd_function_apply = None
        return (getitem,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            out: "f32[3]" = grad * 2;  grad = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (out,)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_x_: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            out: "f32[3]" = l_x_ * 2;  l_x_ = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((out,), ())
""",
        )

        (ref1, ref2), actual_graph = self._check_marks_match_eager(MultiOutput)
        self.assertFalse(ref1.requires_grad)
        self.assertTrue(ref2.requires_grad)
        self.assertIn("non_differentiable_idx = [0]", actual_graph)

    def test_mark_saved_tensor_non_differentiable_in_backward(self):
        # Forward saves its output without marking it. Marking the saved tensor
        # in backward must not make the forward output non-differentiable.
        from torch.autograd import Function

        class SingleOutput(Function):
            @staticmethod
            def forward(ctx, x):
                out = x * 2
                ctx.save_for_backward(out)
                return out

            @staticmethod
            def backward(ctx, grad):
                ctx.mark_non_differentiable(*ctx.saved_tensors)
                return grad * 2

        class MultiOutput(Function):
            @staticmethod
            def forward(ctx, x):
                out1 = x * 2
                out2 = x * 3
                ctx.save_for_backward(out1)
                return out1, out2

            @staticmethod
            def backward(ctx, grad1, grad2):
                ctx.mark_non_differentiable(*ctx.saved_tensors)
                return grad1 * 2 + grad2 * 3

        (ref,), actual_graph = self._check_marks_match_eager(SingleOutput)
        self.assertTrue(ref.requires_grad)
        self.assertExpectedInline(
            actual_graph,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3]"):
        l_x_ = L_x_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, non_differentiable_idx = [], saved_for_backward_idx = []);  fwd_body_0 = bwd_body_0 = l_x_ = None
        getitem: "f32[3]" = autograd_function_apply[0];  autograd_function_apply = None
        return (getitem,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            mul: "f32[3]" = grad * 2;  grad = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (mul,)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_x_: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            out: "f32[3]" = l_x_ * 2;  l_x_ = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((out,), ())
""",
        )

        (ref1, ref2), actual_graph = self._check_marks_match_eager(MultiOutput)
        self.assertTrue(ref1.requires_grad)
        self.assertTrue(ref2.requires_grad)
        self.assertIn("non_differentiable_idx = []", actual_graph)

    def test_mark_returned_input_non_differentiable(self):
        # A returned input is replaced by an alias in the traced forward. The
        # mark on the input has to follow it.
        from torch.autograd import Function

        class SingleOutput(Function):
            @staticmethod
            def forward(ctx, x):
                ctx.mark_non_differentiable(x)
                return x

            @staticmethod
            def backward(ctx, grad):
                return grad

        class MultiOutput(Function):
            @staticmethod
            def forward(ctx, x):
                ctx.mark_non_differentiable(x)
                return x * 2, x

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad1 * 2

        (ref,), actual_graph = self._check_marks_match_eager(SingleOutput)
        self.assertFalse(ref.requires_grad)
        self.assertExpectedInline(
            actual_graph,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3]"):
        l_x_ = L_x_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, non_differentiable_idx = [0], saved_for_backward_idx = []);  fwd_body_0 = bwd_body_0 = l_x_ = None
        getitem: "f32[3]" = autograd_function_apply[0];  autograd_function_apply = None
        return (getitem,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (grad,)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_x_: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None

            alias: "f32[3]" = l_x_.detach();  l_x_ = None
            return ((alias,), ())
""",
        )

        (ref1, ref2), actual_graph = self._check_marks_match_eager(MultiOutput)
        self.assertTrue(ref1.requires_grad)
        self.assertFalse(ref2.requires_grad)
        self.assertExpectedInline(
            actual_graph,
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[3]"):
        l_x_ = L_x_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, non_differentiable_idx = [1], saved_for_backward_idx = []);  fwd_body_0 = bwd_body_0 = l_x_ = None
        getitem: "f32[3]" = autograd_function_apply[0]
        getitem_1: "f32[3]" = autograd_function_apply[1];  autograd_function_apply = None
        return (getitem, getitem_1)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad1: "f32[3]", grad2: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            mul: "f32[3]" = grad1 * 2;  grad1 = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (mul,)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_x_: "f32[3]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            out: "f32[3]" = l_x_ * 2

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None

            alias: "f32[3]" = l_x_.detach();  l_x_ = None
            return ((out, alias), ())
""",
        )

    def test_mark_non_differentiable_after_non_tensor_output(self):
        # non_differentiable_idx indexes the traced forward's tensor outputs,
        # which skip the non-tensor output.
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x):
                out1 = x * 2
                out2 = x * 3
                ctx.mark_non_differentiable(out2)
                return 5, out1, out2

            @staticmethod
            def backward(ctx, grad0, grad1, grad2):
                return grad1 * 2

        (ref0, ref1, ref2), actual_graph = self._check_marks_match_eager(MyFunction)
        self.assertEqual(ref0, 5)
        self.assertTrue(ref1.requires_grad)
        self.assertFalse(ref2.requires_grad)
        self.assertIn("non_differentiable_idx = [1]", actual_graph)

    def test_mark_dirty_after_non_tensor_output(self):
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x):
                x.mul_(2)
                ctx.mark_dirty(x)
                return 5, x

            @staticmethod
            def backward(ctx, grad0, grad1):
                return grad1 * 2

        def fn(x):
            y = x.clone()
            n, out = MyFunction.apply(y)
            return n, out, y

        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(fn, backend=cnt, fullgraph=True)
        x_ref = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        x_res = x_ref.detach().clone().requires_grad_(True)
        ref, res = fn(x_ref), compiled(x_res)
        self.assertEqual(ref, res)
        ref[2].sum().backward()
        res[2].sum().backward()
        self.assertEqual(x_ref.grad, x_res.grad)
        graph = torch._dynamo.testing.normalize_gm(
            cnt.graphs[0].print_readable(print_output=False)
        )
        self.assertIn("dirty_idx = [0]", graph)

    def test_mark_dirty_returned_through_inplace_op(self):
        # A dirty input returned through another in-place op graph breaks, so
        # the input's requires_grad and grad_fn afterwards match eager.
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, a, b):
                ctx.mark_dirty(a)
                return a.add_(b)

            @staticmethod
            def backward(ctx, grad):
                return grad, grad

        def fn(x, y):
            out = MyFunction.apply(x, y)
            return out, x.requires_grad, x.grad_fn is not None

        y = torch.randn(3, requires_grad=True)
        x_ref, x_res = torch.randn(3), torch.randn(3)
        x_res.copy_(x_ref)
        ref = fn(x_ref, y)
        res = torch.compile(fn, backend="aot_eager")(x_res, y)
        self.assertEqual(ref, res)
        self.assertEqual(ref[1:], (True, True))
        torch._dynamo.reset()
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "mark_dirty input returned through an in-place op",
        ):
            torch.compile(fn, backend="aot_eager", fullgraph=True)(torch.randn(3), y)

    def test_mark_non_differentiable_through_inplace_output(self):
        # A marked tensor returned through an in-place op is still the marked
        # tensor, so the output is non-differentiable.
        from torch.autograd import Function

        class SingleOutput(Function):
            @staticmethod
            def forward(ctx, x):
                out = x * 2
                ctx.mark_non_differentiable(out)
                return out.mul_(3)

            @staticmethod
            def backward(ctx, grad):
                return grad

        class MultiOutput(Function):
            @staticmethod
            def forward(ctx, x):
                out = x * 2
                ctx.mark_non_differentiable(out)
                return out.mul_(3), x * 4

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad2 * 4

        (ref,), actual_graph = self._check_marks_match_eager(SingleOutput)
        self.assertFalse(ref.requires_grad)
        self.assertIn("non_differentiable_idx = [0]", actual_graph)

        (ref1, ref2), actual_graph = self._check_marks_match_eager(MultiOutput)
        self.assertFalse(ref1.requires_grad)
        self.assertTrue(ref2.requires_grad)
        self.assertIn("non_differentiable_idx = [0]", actual_graph)

    def test_mark_non_differentiable_aliased_intermediate(self):
        # The marked intermediate is not an output, only a view of it is, so
        # no output is marked, as in eager. The append is an outside side
        # effect, which makes Dynamo filter the aliasing intermediate out of
        # the forward graph's outputs.
        from torch.autograd import Function

        appended = []

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x):
                idx = x * 2
                ctx.mark_non_differentiable(idx)
                appended.append(1)
                return idx.view(-1), x * 3

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad2 * 3

        (ref1, ref2), actual_graph = self._check_marks_match_eager(MyFunction)
        self.assertTrue(ref1.requires_grad)
        self.assertTrue(ref2.requires_grad)
        self.assertIn("non_differentiable_idx = []", actual_graph)

    def test_mark_non_tensor_argument(self):
        # Eager raises for a non-tensor argument, and fullgraph=True reports
        # the graph break.
        from torch.autograd import Function

        class NonDifferentiable(Function):
            @staticmethod
            def forward(ctx, x):
                ctx.mark_non_differentiable(5)
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                return grad * 2

        class Dirty(Function):
            @staticmethod
            def forward(ctx, x):
                ctx.mark_dirty(5)
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                return grad * 2

        cases = [
            (NonDifferentiable, "mark_non_differentiable only accepts variable"),
            (Dirty, "mark_dirty can only accept variables"),
        ]
        for func_cls, msg in cases:
            with self.subTest(func_cls.__name__):
                torch._dynamo.reset()
                x = torch.randn(3, requires_grad=True)
                with self.assertRaisesRegex(RuntimeError, msg):
                    func_cls.apply(x)
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported, "non-tensor argument"
                ):
                    torch.compile(
                        lambda x: func_cls.apply(x), backend="eager", fullgraph=True
                    )(x)

    def test_mark_non_tensor_argument_not_in_final_marks(self):
        # Eager checks only the marks left at the end of forward, so a
        # non-tensor argument to a replaced mark or to a mark made in backward
        # is not an error, and fullgraph=True compiles.
        from torch.autograd import Function

        class NonDifferentiableReplaced(Function):
            @staticmethod
            def forward(ctx, x):
                out = x * 2
                ctx.mark_non_differentiable(5)
                ctx.mark_non_differentiable(out)
                return out, x * 3

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad2 * 3

        class DirtyReplaced(Function):
            @staticmethod
            def forward(ctx, x):
                x.mul_(2)
                ctx.mark_dirty(5)
                ctx.mark_dirty(x)
                return x, x * 3

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad1 * 2 + grad2 * 3

        class MarkedInBackward(Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2, x * 3

            @staticmethod
            def backward(ctx, grad1, grad2):
                ctx.mark_non_differentiable(5)
                ctx.mark_dirty(5)
                return grad1 * 2 + grad2 * 3

        for func_cls in (NonDifferentiableReplaced, DirtyReplaced, MarkedInBackward):
            with self.subTest(func_cls.__name__):
                torch._dynamo.reset()

                def fn(x):
                    return func_cls.apply(x.clone())

                compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
                x_ref = torch.randn(3, requires_grad=True)
                x_res = x_ref.detach().clone().requires_grad_(True)
                ref, res = fn(x_ref), compiled(x_res)
                self.assertEqual(ref, res)
                for r, c in zip(ref, res):
                    self.assertEqual(r.requires_grad, c.requires_grad)
                torch.autograd.backward([t.sum() for t in ref if t.requires_grad])
                torch.autograd.backward([t.sum() for t in res if t.requires_grad])
                self.assertEqual(x_ref.grad, x_res.grad)

    def test_mark_non_differentiable_without_grad(self):
        # Without grad, Dynamo inlines forward instead of tracing the
        # autograd.Function, and the mark still compiles: for inputs that do
        # not require grad, under no_grad and inference_mode, and for a
        # Function applied inside another Function's forward.
        from torch.autograd import Function

        class Inner(Function):
            @staticmethod
            def forward(ctx, x):
                idx = x.argmax()
                ctx.mark_non_differentiable(idx)
                return x * 2, idx

            @staticmethod
            def backward(ctx, grad, grad_idx):
                return grad * 2

        class Outer(Function):
            @staticmethod
            def forward(ctx, x):
                out, idx = Inner.apply(x)
                return out * 3, idx

            @staticmethod
            def backward(ctx, grad, grad_idx):
                return grad * 6

        cases = [
            ("no_grad_inputs", Inner, False, contextlib.nullcontext),
            ("no_grad", Inner, True, torch.no_grad),
            ("inference_mode", Inner, True, torch.inference_mode),
            ("nested", Outer, True, contextlib.nullcontext),
        ]
        for name, func_cls, requires_grad, mode in cases:
            with self.subTest(name):
                torch._dynamo.reset()
                cnt = torch._dynamo.testing.CompileCounter()

                def fn(x):
                    return func_cls.apply(x)

                compiled = torch.compile(fn, backend=cnt, fullgraph=True)
                x = torch.randn(3, requires_grad=requires_grad)
                with mode():
                    ref, res = fn(x), compiled(x)
                self.assertEqual(ref, res)
                self.assertEqual(
                    [t.requires_grad for t in ref], [t.requires_grad for t in res]
                )
                self.assertEqual(cnt.frame_count, 1)

    def test_mark_returned_input_without_grad_non_differentiable(self):
        # A returned marked input that does not require grad comes back as a
        # view of the input, not as a detached alias.
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x, y):
                ctx.mark_non_differentiable(y)
                return x * 2, y

            @staticmethod
            def backward(ctx, grad1, grad2):
                return grad1 * 2, None

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x, y):
            return MyFunction.apply(x, y)

        x = torch.randn(3, requires_grad=True)
        y = torch.randn(3)
        ref = MyFunction.apply(x, y)[1]
        res = fn(x, y)[1]
        self.assertEqual(ref, res)
        self.assertFalse(ref.requires_grad)
        self.assertFalse(res.requires_grad)
        self.assertTrue(ref._is_view())
        self.assertTrue(res._is_view())

    def test_marks_cleared_in_backward(self):
        # Eager clears ctx.non_differentiable and ctx.dirty_tensors after
        # forward, so backward reads None.
        from torch.autograd import Function

        class MyFunction(Function):
            @staticmethod
            def forward(ctx, x):
                out = x * 2
                ctx.mark_non_differentiable(out)
                return out, x * 3

            @staticmethod
            def backward(ctx, grad1, grad2):
                if ctx.non_differentiable is not None or ctx.dirty_tensors is not None:
                    raise AssertionError("marks are still set in backward")
                return grad2 * 3

        (ref1, ref2), _ = self._check_marks_match_eager(MyFunction)
        self.assertFalse(ref1.requires_grad)
        self.assertTrue(ref2.requires_grad)

        class Dirty(Function):
            @staticmethod
            def forward(ctx, x):
                x.mul_(2)
                ctx.mark_dirty(x)
                return x

            @staticmethod
            def backward(ctx, grad):
                if ctx.dirty_tensors is not None:
                    raise AssertionError("dirty_tensors is still set in backward")
                return grad * 2

        def fn(x):
            return Dirty.apply(x.clone())

        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x_ref = torch.randn(3, requires_grad=True)
        x_res = x_ref.detach().clone().requires_grad_(True)
        fn(x_ref).sum().backward()
        compiled(x_res).sum().backward()
        self.assertEqual(x_ref.grad, x_res.grad)

    def test_default_values(self):
        from torch.autograd import Function

        class Foo(Function):
            @staticmethod
            def forward(ctx, x, alpha=0.99):
                return x

            @staticmethod
            def backward(ctx, grad_out):
                return grad_out

        @torch.compile(backend="eager")
        def foo(x):
            return Foo.apply(x)

        # Make sure guards for default values do not crash
        foo(torch.randn(2))
        foo(torch.randn(2, requires_grad=True))

    def test_fwd_no_grad(self):
        # autograd.Function.forward should be traced and called under no_grad mode.
        # torch.exp with out=... arguments don't support automatic differentiation,
        # so can't be traced/called under grad mode (throwing RuntimeError),
        # therefore this unit test ensures fwd is under no_grad mode.
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inputs):
                torch.exp(inputs, out=inputs)
                return inputs

            @staticmethod
            def backward(ctx, grad_output):
                return None

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            return Foo.apply(x)

        x1 = torch.randn(2, 3, requires_grad=True)
        x2 = x1.clone()
        self.assertEqual(f(x1), Foo.apply(x2))

    # https://github.com/pytorch/pytorch/issues/129963
    def test_fwd_propogation_correctness(self):
        class MyCube(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                result = x**3
                dx = 3 * x**2
                ctx.save_for_backward(x, dx)
                return result, dx

            @staticmethod
            def backward(ctx, grad_output, grad_dx):
                x, dx = ctx.saved_tensors
                result = grad_output * dx + grad_dx * 6 * x
                # Intentionally return a wrong value to test if the backward is triggered twice.
                # Since if the first MyCube.apply returns values w/o requires_grad=True,
                # this backward would be only triggered once (the first MyCube.apply call),
                # as the second MyCube.apply is inlined by Dynamo and the corresponding backward
                # would be generated by autograd engine.
                return result * 0.5

        @torch.compile(backend="aot_eager", fullgraph=True)
        def fn(x):
            x, _ = MyCube.apply(x)
            x, _ = MyCube.apply(x)
            return x

        inp = torch.ones(2, requires_grad=True)
        out = fn(inp)
        out.sum().backward()
        self.assertEqual(out, inp**3)
        self.assertEqual(inp.grad, torch.tensor([2.25, 2.25]))

    def test_tuple_arg(self):
        cnt = torch._dynamo.testing.CompileCounter()

        class TupleArgFunc(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, shape):
                ctx.save_for_backward(torch.randn(shape))
                return x + 1

            @staticmethod
            def backward(ctx, grad_output):
                (result,) = ctx.saved_tensors
                return result, None

        @torch.compile(backend=cnt, fullgraph=True)
        def fn():
            return TupleArgFunc.apply(x, shape)

        shape = (10, 10)
        x = torch.randn(shape, requires_grad=True)
        out = fn()
        out.sum().backward()
        self.assertEqual(out, x + 1)
        self.assertEqual(x.grad.shape, shape)
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(cnt.op_count, 2)

    @requires_gpu
    def test_triton_kernel_basic(self):
        class Add(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                ctx.save_for_backward(x, y)
                output = torch.zeros_like(x)
                n_elements = output.numel()
                grid = lambda meta: (  # noqa: E731
                    triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
                )
                add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=16)
                return output

            @staticmethod
            def backward(ctx, grad_output):
                x, y = ctx.saved_tensors
                return x * grad_output, y * grad_output

        @torch.compile(fullgraph=True, backend="inductor")
        def f(x, y):
            z = Add.apply(x, y)
            return z

        x = torch.randn(10, device=device_type, requires_grad=True)
        y = torch.randn(10, device=device_type, requires_grad=True)
        z = f(x, y)
        loss = z.sum()
        loss.backward()
        self.assertEqual(x + y, z)

    @requires_gpu
    def test_triton_kernel_multiple_out(self):
        class Add(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                ctx.save_for_backward(x, y)
                ctx.t1 = x
                ctx.t2 = y
                output = torch.zeros_like(x)
                n_elements = output.numel()
                grid = lambda meta: (  # noqa: E731
                    triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
                )
                add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=16)
                return output, x

            @staticmethod
            def backward(ctx, grad_output, old_x):
                x, y = ctx.saved_tensors
                x1 = ctx.t1
                y1 = ctx.t2
                return old_x * x * x1 * grad_output, y * y1 * grad_output

        @torch.compile(fullgraph=True, backend="inductor")
        def f(x, y):
            z = Add.apply(x, y)
            return z

        x = torch.randn(10, device=device_type, requires_grad=True)
        y = torch.randn(10, device=device_type, requires_grad=True)
        z, _ = f(x, y)
        loss = z.sum()
        loss.backward()
        self.assertEqual(x + y, z)

    @requires_gpu
    def test_triton_kernel_backward_mutation_with_aliased_output(self):
        """Test autograd function where backward triton kernel mutates a buffer
        that is also returned as a forward output aliasing an input.

        This triggers a specific partitioner case where a forward output depends
        on backward nodes (the mutation) but should be replaced with the original
        input.
        """
        import triton.language as tl

        @triton.jit
        def mul_and_mutate_kernel(
            grad_out_ptr,
            x_ptr,
            grad_x_ptr,
            buffer_ptr,
            n_elements,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            grad_out = tl.load(grad_out_ptr + offsets, mask=mask)
            tl.store(grad_x_ptr + offsets, grad_out, mask=mask)
            buf = tl.load(buffer_ptr + offsets, mask=mask)
            tl.store(buffer_ptr + offsets, buf + grad_out, mask=mask)

        class TritonAddWithBuffer(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                n_elements = x.numel()
                out = torch.empty_like(x)
                buffer = x

                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
                add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)

                ctx.save_for_backward(x, buffer)
                ctx.n_elements = n_elements
                return out, buffer

            @staticmethod
            def backward(ctx, grad_out, grad_buffer):
                x, buffer = ctx.saved_tensors
                n_elements = ctx.n_elements
                grad_x = torch.empty_like(x)

                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
                mul_and_mutate_kernel[grid](
                    grad_out, x, grad_x, buffer, n_elements, BLOCK_SIZE=1024
                )

                return grad_x, grad_x.clone()

        @torch.compile(backend="aot_eager")
        def compiled_f(x, y):
            return TritonAddWithBuffer.apply(x, y)

        x = torch.randn(1024, device=device_type, requires_grad=False)
        y = torch.randn(1024, device=device_type, requires_grad=True)

        out_compiled, buffer_compiled = compiled_f(x, y)
        loss_compiled = out_compiled.sum()
        loss_compiled.backward()

    @requires_gpu
    def test_triton_kernel_backward_readonly_passthrough_output(self):
        """Test autograd function where backward triton kernel takes a read-only
        tensor (e.g. seq_offsets) that is also a forward output.

        The functional wrapper for capture_triton returns all kwargs as outputs
        including read-only ones. When the wrapper is backward-only, a getitem
        extracting the read-only tensor is invalid in the forward graph but still
        listed as a forward output. The partitioner must replace it with the
        original input node.
        """
        import triton.language as tl

        @triton.jit
        def bwd_kernel(
            grad_out_ptr,
            offsets_ptr,
            grad_x_ptr,
            n_elements,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            block_start = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = block_start < n_elements
            grad_out = tl.load(grad_out_ptr + block_start, mask=mask)
            # Read offsets (read-only, not written back)
            _offsets_val = tl.load(offsets_ptr + 0)
            tl.store(grad_x_ptr + block_start, grad_out, mask=mask)

        class FnWithReadOnlyBwdInput(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, offsets):
                ctx.save_for_backward(offsets)
                ctx.n_elements = x.numel()
                return x.clone(), offsets

            @staticmethod
            def backward(ctx, grad_out, grad_offsets):
                (offsets,) = ctx.saved_tensors
                n_elements = ctx.n_elements
                grad_x = torch.empty_like(grad_out)

                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
                bwd_kernel[grid](grad_out, offsets, grad_x, n_elements, BLOCK_SIZE=1024)

                return grad_x, None

        @torch.compile(backend="aot_eager")
        def compiled_f(x, offsets):
            return FnWithReadOnlyBwdInput.apply(x, offsets)

        x = torch.randn(1024, device=device_type, requires_grad=True)
        offsets = torch.tensor([0, 512, 1024], device=device_type)

        out, offsets_out = compiled_f(x, offsets)
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

    def test_nonlocal_list_mutation_in_autograd_function(self):
        """Test that nonlocal list mutation in autograd.Function forward is handled correctly."""

        class SimpleAutogradFunc(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, z):
                # Simple computation
                o = torch.matmul(x, x) @ x
                out = x.sin()
                # Mutate the nonlocal list
                z.append(out)
                return torch.cos(torch.sin(o)), torch.sin(x)

            @staticmethod
            def backward(ctx, grad_output1, grad_output2):
                # Simple backward
                return grad_output1 + grad_output2, None

        def fn(x):
            z = []

            outs = SimpleAutogradFunc.apply(x, z)
            out1 = outs[0]
            # Check that the extra output pytree handling is done properly
            out2 = outs[-1]

            return out1 + out2, z[0]

        x = torch.randn(4, 4, requires_grad=True)
        ref = fn(x)

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(ref[0], res[0])
        self.assertEqual(ref[1], res[1])

    def test_rewired_bwd_output(self):
        class Add(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                a = torch.sin(x)
                b = torch.cos(y)
                result = a * b
                # Save input, output and intermediate to test all cases
                ctx.save_for_backward(a, x, result)
                return result, a + b

            @staticmethod
            def backward(ctx, grad_a, grad_b):
                (a, x, result) = ctx.saved_tensors
                return a * grad_b * 2 + x, result + grad_a * 3

        def fn(x, y):
            z = Add.apply(torch.cos(x), torch.cos(y))
            return z[0] + z[1]

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, fullgraph=True, backend=backend)
        x = torch.randn(8, 8, requires_grad=True)
        y = torch.randn(8, 8, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)
        torch._dynamo.mark_dynamic(x_clone, 0)
        torch._dynamo.mark_dynamic(y_clone, 0)

        ref = fn(x, y)
        res = opt_fn(x_clone, y_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        self.assertExpectedInline(
            torch._dynamo.testing.normalize_gm(
                backend.graphs[0].print_readable(print_output=False)
            ),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[s17, 8]", s77: "Sym(s17)", L_y_: "f32[s17, 8]", s17: "Sym(s17)"):
        l_x_ = L_x_
        l_y_ = L_y_

        cos: "f32[s17, 8]" = torch.cos(l_x_);  l_x_ = None
        cos_1: "f32[s17, 8]" = torch.cos(l_y_);  l_y_ = None
        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, s77, cos, s17, cos_1, non_differentiable_idx = [], saved_for_backward_idx = [1, 2, 3]);  fwd_body_0 = bwd_body_0 = s77 = cos = s17 = cos_1 = None
        getitem: "f32[s17, 8]" = autograd_function_apply[0]
        getitem_1: "f32[s17, 8]" = autograd_function_apply[1];  autograd_function_apply = None

        add: "f32[s17, 8]" = getitem + getitem_1;  getitem = getitem_1 = None
        return (add,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad_result: "f32[s17, 8]", grad_out: "f32[s17, 8]", intermediate_s17: "Sym(s17)", intermediate_a: "f32[s17, 8]", intermediate_arg: "f32[s17, 8]", intermediate_result: "f32[s17, 8]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            mul: "f32[s17, 8]" = intermediate_a * grad_out;  intermediate_a = grad_out = None
            mul_1: "f32[s17, 8]" = mul * 2;  mul = None
            add: "f32[s17, 8]" = mul_1 + intermediate_arg;  mul_1 = intermediate_arg = None
            mul_2: "f32[s17, 8]" = grad_result * 3;  grad_result = None
            add_1: "f32[s17, 8]" = intermediate_result + mul_2;  intermediate_result = mul_2 = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (None, add, None, add_1)

    class fwd_body_0(torch.nn.Module):
        def forward(self, s77: "Sym(s17)", cos: "f32[s17, 8]", s17: "Sym(s17)", cos_1: "f32[s17, 8]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            a: "f32[s17, 8]" = torch.sin(cos)

            b: "f32[s17, 8]" = torch.cos(cos_1);  cos_1 = None

            result: "f32[s17, 8]" = a * b

            out: "f32[s17, 8]" = a + b;  b = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((result, out), (s17, a, cos, result))
""",
        )

    def test_duplicate_input_accumulates_grad(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                ctx.save_for_backward(a, b)
                return a * b + a + b

            @staticmethod
            def backward(ctx, grad_output):
                a, b = ctx.saved_tensors
                return grad_output * (b + 1), grad_output * (a + 1)

        def fn(x):
            return Foo.apply(x, x).sum()

        def check_fallback():
            x = torch.tensor([0.7, -1.3, 2.1, 0.05, -0.5], requires_grad=True)

            x_ref = x.detach().clone().requires_grad_(True)
            ref = fn(x_ref)
            ref.backward()

            torch._dynamo.reset()
            x_compiled = x.detach().clone().requires_grad_(True)
            res = torch.compile(fn, backend="eager", fullgraph=False)(x_compiled)
            res.backward()

            self.assertEqual(ref, res)
            self.assertEqual(x_ref.grad, x_compiled.grad)

        check_fallback()

        torch._dynamo.reset()
        x = torch.randn(5, requires_grad=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "duplicate tensor input",
        ):
            out = torch.compile(fn, backend="eager", fullgraph=True)(x)
            out.backward()

    def test_udf_output(self):
        class Foo:
            def __init__(self, a, b):
                self.a = a
                self.b = b

        class Add(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, y):
                a = torch.sin(x)
                b = torch.cos(y)
                ctx.save_for_backward(a)
                return Foo(a, b), x * y

            @staticmethod
            def backward(ctx, grad_a, grad_b):
                (a,) = ctx.saved_tensors
                return grad_b * 2, a * grad_b * 3

        def fn(x, y):
            z = Add.apply(x, y)
            return z[0].a + z[0].b + z[1]

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, fullgraph=True, backend=backend)
        x = torch.randn(8, 8, requires_grad=True)
        y = torch.randn(8, 8, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)
        y_clone = y.detach().clone().requires_grad_(True)

        ref = fn(x, y)
        res = opt_fn(x_clone, y_clone)

        ref.sum().backward()
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

        self.assertExpectedInline(
            torch._dynamo.testing.normalize_gm(
                backend.graphs[0].print_readable(print_output=False)
            ),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8, 8]", L_y_: "f32[8, 8]"):
        l_x_ = L_x_
        l_y_ = L_y_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, l_y_, non_differentiable_idx = [], saved_for_backward_idx = [0]);  fwd_body_0 = bwd_body_0 = l_x_ = l_y_ = None
        getitem: "f32[8, 8]" = autograd_function_apply[0]
        getitem_1: "f32[8, 8]" = autograd_function_apply[1]

        add: "f32[8, 8]" = getitem + getitem_1;  getitem = getitem_1 = None

        getitem_2: "f32[8, 8]" = autograd_function_apply[2];  autograd_function_apply = None

        add_1: "f32[8, 8]" = add + getitem_2;  add = getitem_2 = None
        return (add_1,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad_a, grad_b, grad_out: "f32[8, 8]", intermediate_a: "f32[8, 8]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            mul: "f32[8, 8]" = grad_out * 2
            mul_1: "f32[8, 8]" = intermediate_a * grad_out;  intermediate_a = grad_out = None
            mul_2: "f32[8, 8]" = mul_1 * 3;  mul_1 = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (mul, mul_2)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]", l_y_: "f32[8, 8]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            a: "f32[8, 8]" = torch.sin(l_x_)

            b: "f32[8, 8]" = torch.cos(l_y_)

            out: "f32[8, 8]" = l_x_ * l_y_;  l_x_ = l_y_ = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((a, b, out), (a,))
""",
        )

    def test_aliasing_output(self):
        class Add(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            def backward(ctx, grad_out):
                return grad_out

        def fn(x):
            y = Add.apply(x)
            if y is x:
                return torch.cos(y)
            return torch.sin(y)

        x = torch.randn(8, 8, requires_grad=True)

        ref = fn(x)
        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, fullgraph=True, backend=backend)
        res = opt_fn(x)
        self.assertEqual(ref, res)

        # Must have `view_as`
        self.assertTrue(
            "view_as" in backend.graphs[0].print_readable(print_output=False)
        )
        self.assertExpectedInline(
            torch._dynamo.testing.normalize_gm(
                backend.graphs[0].print_readable(print_output=False)
            ),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8, 8]"):
        l_x_ = L_x_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_x_, non_differentiable_idx = [], saved_for_backward_idx = []);  fwd_body_0 = bwd_body_0 = l_x_ = None
        getitem: "f32[8, 8]" = autograd_function_apply[0];  autograd_function_apply = None

        sin: "f32[8, 8]" = torch.sin(getitem);  getitem = None
        return (sin,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad_view_as: "f32[8, 8]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (grad_view_as,)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_x_: "f32[8, 8]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None

            view_as: "f32[8, 8]" = l_x_.view_as(l_x_);  l_x_ = None
            return ((view_as,), ())
""",
        )

    def test_nn_module_dataclasses_as_inputs(self):
        @dataclass
        class InputData:
            count: int
            values: torch.Tensor

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = 4
                self.b = torch.randn(4, 4)

        module = Mod()

        # Create input dataclass
        input_data = InputData(count=5, values=torch.randn(4, 4))

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx,
                module: torch.nn.Module,
                input_data: InputData,
                x: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                # Extract inputs
                count = input_data.count
                values = input_data.values

                output_tensor = module.a + module.b * count * values

                return output_tensor + x, values + x

            @staticmethod
            def backward(ctx, grad_output, output_data):
                return grad_output * 4, None, grad_output * 2

        def fn(input_data, x):
            y, y_data = Foo.apply(module, input_data, x)
            return x + y + y_data + y_data

        # Call the function
        x = torch.randn(4, 4, requires_grad=True)
        ref = fn(input_data, x)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, fullgraph=True, backend=backend)
        res = opt_fn(input_data, x)
        self.assertEqual(ref, res)

        # Must have `view_as`
        self.assertExpectedInline(
            torch._dynamo.testing.normalize_gm(
                backend.graphs[0].print_readable(print_output=False)
            ),
            """\
class GraphModule(torch.nn.Module):
    def forward(self, L_input_data_values: "f32[4, 4]", L_module_b: "f32[4, 4]", L_x_: "f32[4, 4]"):
        l_input_data_values = L_input_data_values
        l_module_b = L_module_b
        l_x_ = L_x_

        bwd_body_0 = self.bwd_body_0
        fwd_body_0 = self.fwd_body_0
        autograd_function_apply = torch.ops.higher_order.autograd_function_apply(fwd_body_0, bwd_body_0, l_module_b, l_input_data_values, l_x_, non_differentiable_idx = [], saved_for_backward_idx = []);  fwd_body_0 = bwd_body_0 = l_module_b = l_input_data_values = None
        getitem: "f32[4, 4]" = autograd_function_apply[0]

        add: "f32[4, 4]" = l_x_ + getitem;  l_x_ = getitem = None

        getitem_1: "f32[4, 4]" = autograd_function_apply[1];  autograd_function_apply = None

        add_1: "f32[4, 4]" = add + getitem_1;  add = None
        add_2: "f32[4, 4]" = add_1 + getitem_1;  add_1 = getitem_1 = None
        return (add_2,)

    class bwd_body_0(torch.nn.Module):
        def forward(self, grad_out: "f32[4, 4]", grad_out_1: "f32[4, 4]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            mul: "f32[4, 4]" = grad_out * 4;  mul = None
            mul_1: "f32[4, 4]" = grad_out * 2;  grad_out = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return (None, None, mul_1)

    class fwd_body_0(torch.nn.Module):
        def forward(self, l_module_b: "f32[4, 4]", l_input_data_values: "f32[4, 4]", l_x_: "f32[4, 4]"):
            _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None

            mul: "f32[4, 4]" = l_module_b * 5;  l_module_b = None
            mul_1: "f32[4, 4]" = mul * l_input_data_values;  mul = None
            output_tensor: "f32[4, 4]" = 4 + mul_1;  mul_1 = None

            out: "f32[4, 4]" = output_tensor + l_x_;  output_tensor = None
            out_1: "f32[4, 4]" = l_input_data_values + l_x_;  l_input_data_values = l_x_ = None

            _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
            return ((out, out_1), ())
""",
        )

    def test_nn_module_dataclasses_as_io(self):
        @dataclass
        class InputData:
            count: int
            values: torch.Tensor

        @dataclass
        class OutputData:
            result1: torch.Tensor
            result2: torch.Tensor

        # Create a simple linear module

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = 4
                self.b = torch.randn(4, 4)

        module = Mod()

        # Create input dataclass
        input_data = InputData(count=5, values=torch.randn(4, 4))

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx,
                module: torch.nn.Module,
                input_data: InputData,
                x: torch.Tensor,
            ) -> tuple[torch.Tensor, OutputData]:
                # Extract inputs
                count = input_data.count
                values = input_data.values

                output_tensor = module.a + module.b * count * values

                output_data = OutputData(
                    result1=output_tensor + count, result2=output_tensor * (count + 1)
                )

                return output_tensor + x, output_data

            @staticmethod
            def backward(ctx, grad_output, output_data):
                return grad_output * 4, None, grad_output * 2

        def fn(input_data, x):
            y, y_data = Foo.apply(module, input_data, x)
            return x + y + y_data.result1 + y_data.result2

        # Call the function
        x = torch.randn(4, 4, requires_grad=True)
        ref = fn(input_data, x)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, fullgraph=True, backend=backend)
        res = opt_fn(input_data, x)
        self.assertEqual(ref, res)

    def test_inplace_op_with_side_effect_wrong_grad(self):
        # Repro for https://github.com/pytorch/pytorch/issues/180642
        # In-place op inside autograd.Function.forward combined with a side
        # effect (list append) causes collect_intermediate_outputs to add a
        # pre-mutation alias as an extra subgraph output. Because the alias
        # shares the same TensorImpl as the real return value,
        # set_gradient_edge overwrites output_nr, routing the backward
        # gradient to the wrong slot and producing zero gradients.
        captured = []

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                intermediate = torch.sin(x)
                captured.append(intermediate)
                loss = torch.tensor(0.0, device=x.device)
                loss += x.sum()
                return loss

            @staticmethod
            def backward(ctx, grad):
                return grad.expand(8)

        def fn(x):
            return Foo.apply(x)

        x = torch.randn(8, device="cpu", requires_grad=True)

        # Eager reference
        x_ref = x.detach().clone().requires_grad_(True)
        captured.clear()
        out_ref = fn(x_ref)
        out_ref.backward()

        # Compiled
        torch._dynamo.reset()
        captured.clear()
        x_c = x.detach().clone().requires_grad_(True)
        out_c = torch.compile(fn, backend="eager", fullgraph=True)(x_c)
        out_c.backward()

        self.assertEqual(x_ref.grad, x_c.grad)

    def test_aliased_intermediate_captured_by_side_effect(self):
        # An intermediate that aliases an input is captured via side effect
        # and used by the outer graph. filter_aliased_intermediates drops it
        # from the subgraph outputs, but the outer graph still needs it.
        # We should get a clear error telling the user to clone.
        captured = []

        class Bar(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                view = x.view(-1)
                captured.append(view)
                return x.sum()

            @staticmethod
            def backward(ctx, grad):
                return grad.expand(8)

        def fn(x):
            out = Bar.apply(x)
            return out + captured[0].sum()

        x = torch.randn(8, requires_grad=True)
        captured.clear()
        with self.assertRaisesRegex(
            RuntimeError,
            "aliases an input or output.*clone",
        ):
            torch.compile(fn, backend="eager", fullgraph=True)(x)

    def test_nullified_ctx_manager_side_effect_in_backward(self):
        # A context manager that flips a boolean attribute on enter and
        # restores it on exit has no net side effect. Dynamo defers the
        # check and validates nullification after tracing.
        import contextlib

        class State:
            def __init__(self):
                self.enabled = False

        state = State()

        @contextlib.contextmanager
        def toggle_flag():
            old = state.enabled
            state.enabled = True
            try:
                yield
            finally:
                state.enabled = old

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                with toggle_flag():
                    return grad.clone()

        def fn(x):
            return Foo.apply(x).sum()

        x = torch.randn(8, requires_grad=True)

        # Eager reference
        x_ref = x.detach().clone().requires_grad_(True)
        out_ref = fn(x_ref)
        out_ref.backward()

        # Compiled
        torch._dynamo.reset()
        x_c = x.detach().clone().requires_grad_(True)
        out_c = torch.compile(fn, backend="eager", fullgraph=True)(x_c)
        out_c.backward()

        self.assertEqual(x_ref.grad, x_c.grad)

    def test_non_nullified_side_effect_in_backward_fails(self):
        # A backward that mutates an outer-scope attribute without restoring
        # it should still fail, even with deferred side-effect checking.
        class State:
            def __init__(self):
                self.enabled = False

        state = State()

        class Bad(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                state.enabled = True
                return grad.clone()

        def fn(x):
            return Bad.apply(x).sum()

        x = torch.randn(8, requires_grad=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            out = torch.compile(fn, backend="eager", fullgraph=True)(x)
            out.backward()

    def test_nullified_dict_attr_side_effect_in_backward(self):
        # Attribute that holds a dict is swapped and restored — nullified.
        class Config:
            def __init__(self):
                self.options = {"mode": "fast", "level": 3}

        cfg = Config()

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                old = cfg.options
                cfg.options = {"mode": "slow", "level": 1}
                cfg.options = old
                return grad.clone()

        def fn(x):
            return Foo.apply(x).sum()

        x = torch.randn(8, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        out_ref = fn(x_ref)
        out_ref.backward()

        torch._dynamo.reset()
        x_c = x.detach().clone().requires_grad_(True)
        out_c = torch.compile(fn, backend="eager", fullgraph=True)(x_c)
        out_c.backward()
        self.assertEqual(x_ref.grad, x_c.grad)

    def test_non_nullified_dict_attr_side_effect_in_backward_fails(self):
        # Attribute that holds a dict is swapped but NOT restored.
        class Config:
            def __init__(self):
                self.options = {"mode": "fast", "level": 3}

        cfg = Config()

        class Bad(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                cfg.options = {"mode": "slow", "level": 1}
                return grad.clone()

        def fn(x):
            return Bad.apply(x).sum()

        x = torch.randn(8, requires_grad=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            out = torch.compile(fn, backend="eager", fullgraph=True)(x)
            out.backward()

    def test_nullified_integer_counter_in_backward(self):
        # Integer attribute incremented then decremented — nullified.
        class Counter:
            def __init__(self):
                self.depth = 0

        counter = Counter()

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                counter.depth += 1
                result = grad.clone()
                counter.depth -= 1
                return result

        def fn(x):
            return Foo.apply(x).sum()

        x = torch.randn(8, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        out_ref = fn(x_ref)
        out_ref.backward()

        torch._dynamo.reset()
        x_c = x.detach().clone().requires_grad_(True)
        out_c = torch.compile(fn, backend="eager", fullgraph=True)(x_c)
        out_c.backward()
        self.assertEqual(x_ref.grad, x_c.grad)

    def test_read_after_mutate_in_backward(self):
        # Code inside the backward reads the flipped value, confirming
        # the traced mutation is visible during tracing.
        import contextlib

        class State:
            def __init__(self):
                self.mode = "default"

        state = State()

        @contextlib.contextmanager
        def set_mode(mode):
            old = state.mode
            state.mode = mode
            try:
                yield
            finally:
                state.mode = old

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                with set_mode("special"):
                    if state.mode == "special":
                        return grad * 2.0
                    return grad

        def fn(x):
            return Foo.apply(x).sum()

        x = torch.randn(8, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        out_ref = fn(x_ref)
        out_ref.backward()

        torch._dynamo.reset()
        x_c = x.detach().clone().requires_grad_(True)
        out_c = torch.compile(fn, backend="eager", fullgraph=True)(x_c)
        out_c.backward()
        self.assertEqual(x_ref.grad, x_c.grad)

    def test_property_with_side_effect_in_backward_fails(self):
        # A property setter that has a real side effect (incrementing a
        # counter) is NOT a nullified mutation even if the value is restored.
        # Dynamo traces through the setter and sees the non-nullified
        # set_count increment.
        import contextlib

        class State:
            def __init__(self):
                self._enabled = False
                self.set_count = 0

            @property
            def enabled(self):
                return self._enabled

            @enabled.setter
            def enabled(self, val):
                self.set_count += 1
                self._enabled = val

        state = State()

        @contextlib.contextmanager
        def toggle():
            old = state.enabled
            state.enabled = True
            try:
                yield
            finally:
                state.enabled = old

        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                with toggle():
                    return grad.clone()

        def fn(x):
            return Foo.apply(x).sum()

        x = torch.randn(8, requires_grad=True)
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            out = torch.compile(fn, backend="eager", fullgraph=True)(x)
            out.backward()

    def test_apply_kwargs_old_style(self):
        class MySin(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input, factor=1):
                ctx.save_for_backward(input)
                ctx.factor = factor
                return factor * torch.sin(input)

            @staticmethod
            def backward(ctx, grad_output):
                (input,) = ctx.saved_tensors
                return grad_output * ctx.factor * torch.cos(input), None

        def fn(x):
            return MySin.apply(x, factor=6)

        x = torch.tensor([0.812], requires_grad=True)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

        ref.backward()
        grad_ref = x.grad.clone()
        x.grad = None
        res.backward()
        self.assertEqual(x.grad, grad_ref)

    def test_apply_kwargs_setup_context(self):
        class MyScale(torch.autograd.Function):
            @staticmethod
            def forward(x, factor=1):
                return factor * x

            @staticmethod
            def setup_context(ctx, inputs, output):
                x, factor = inputs
                ctx.save_for_backward(x)
                ctx.factor = factor

            @staticmethod
            def backward(ctx, gO):
                return gO * ctx.factor, None

        def fn(x):
            return MyScale.apply(x, factor=3)

        x = torch.tensor([2.0], requires_grad=True)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

        ref.backward()
        grad_ref = x.grad.clone()
        x.grad = None
        res.backward()
        self.assertEqual(x.grad, grad_ref)

    def test_apply_kwargs_all_kwargs(self):
        class Add(torch.autograd.Function):
            @staticmethod
            def forward(x, y):
                return x + y

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output, grad_output

        def fn(x, y):
            return Add.apply(y=y, x=x)

        x = torch.tensor([2.0], requires_grad=True)
        y = torch.tensor([3.0], requires_grad=True)
        ref = fn(x, y)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x, y)
        self.assertEqual(res, ref)

    def test_apply_kwargs_inference(self):
        class MySin(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input, factor=1):
                return factor * torch.sin(input)

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output, None

        def fn(x):
            return MySin.apply(x, factor=6)

        x = torch.tensor([0.812])
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

    def test_apply_kwargs_with_custom_signature(self):
        # __signature__ is ignored; resolution uses __code__ (matching C++ behavior)
        class MySin(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input, factor=1):
                ctx.save_for_backward(input)
                ctx.factor = factor
                return factor * torch.sin(input)

            @staticmethod
            def backward(ctx, grad_output):
                (input,) = ctx.saved_tensors
                return grad_output * ctx.factor * torch.cos(input), None

        # Set a __signature__ with different param names
        import inspect as _inspect

        MySin.forward.__signature__ = _inspect.Signature(
            [
                _inspect.Parameter("ctx", _inspect.Parameter.POSITIONAL_OR_KEYWORD),
                _inspect.Parameter("x", _inspect.Parameter.POSITIONAL_OR_KEYWORD),
                _inspect.Parameter(
                    "scale",
                    _inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=1,
                ),
            ]
        )

        def fn(x):
            # "factor" matches __code__, not __signature__
            return MySin.apply(x, factor=6)

        x = torch.tensor([0.812], requires_grad=True)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)

    def test_apply_kwargs_with_wrapped(self):
        # __wrapped__ is ignored; resolution uses __code__ of the wrapper
        import functools

        def my_decorator(f):
            @functools.wraps(f)
            def wrapper(ctx, input, factor=1):
                return f(ctx, input, factor)

            return wrapper

        class MySin(torch.autograd.Function):
            @staticmethod
            @my_decorator
            def forward(ctx, input, multiplier=1):
                ctx.save_for_backward(input)
                ctx.factor = multiplier
                return multiplier * torch.sin(input)

            @staticmethod
            def backward(ctx, grad_output):
                (input,) = ctx.saved_tensors
                return grad_output * ctx.factor * torch.cos(input), None

        def fn(x):
            # "factor" matches the wrapper's __code__, not the wrapped fn
            return MySin.apply(x, factor=6)

        x = torch.tensor([0.812], requires_grad=True)
        ref = fn(x)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        res = opt_fn(x)
        self.assertEqual(res, ref)


class SinWithZeroJvp(torch.autograd.Function):
    """Custom rules deliberately return zeros so that dropping one is visible."""

    @staticmethod
    def forward(x):
        return torch.sin(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_forward(*inputs)
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, grad):
        return torch.zeros_like(grad)

    @staticmethod
    def jvp(ctx, dx):
        return torch.zeros_like(dx)


class AutogradFunctionFunctorchTests(torch._dynamo.test_case.TestCase):
    """Tests for autograd.Function compatibility with torch.func transforms.

    See https://github.com/pytorch/pytorch/issues/174067
    """

    def test_vmap_generate_rule_compiled(self):
        class Double(torch.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(x):
                return x * 2

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def backward(ctx, grad):
                return grad * 2

        def fn(x):
            return torch.vmap(Double.apply)(x)

        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        opt_fn = torch.compile(fn, backend=cnt, fullgraph=True)

        x1 = torch.randn(2, 3, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)

        expected = fn(x1)
        expected.sum().backward()

        actual = opt_fn(x2)
        actual.sum().backward()

        self.assertEqual(actual, expected)
        self.assertEqual(x2.grad, x1.grad)
        self.assertEqual(cnt.frame_count, 1)

    def test_vmap_custom_rule_error_falls_back_to_eager(self):
        class BadVmap(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return torch.zeros(x.shape, device=x.device)

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def vmap(info, in_dims, x):
                return torch.zeros(x.shape[1:], device=x.device), (None,)

        def fn(x):
            return torch.vmap(BadVmap.apply)(x)

        opt_fn = torch.compile(fn, backend="eager")

        with self.assertRaisesRegex(RuntimeError, "returned an incompatible"):
            opt_fn(torch.randn(2, 3))

    def test_new_style_autograd_function_with_grad_no_compile(self):
        """Baseline: new-style autograd.Function works with torch.func.grad."""

        class NewStyleOp(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x * 2

            @staticmethod
            def setup_context(ctx, inputs, output):
                (x,) = inputs
                ctx.save_for_backward(x)

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        def fn(x):
            return NewStyleOp.apply(x).sum()

        x = torch.tensor([1.0, 2.0], requires_grad=True)
        result = torch.func.grad(fn)(x)
        self.assertEqual(result, torch.tensor([2.0, 2.0]))

    def test_old_style_autograd_function_with_grad_no_compile(self):
        """Baseline: old-style autograd.Function fails with torch.func.grad."""

        class OldStyleOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        def fn(x):
            return OldStyleOp.apply(x).sum()

        x = torch.tensor([1.0, 2.0], requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError, "must override the setup_context staticmethod"
        ):
            torch.func.grad(fn)(x)

    def test_new_style_autograd_function_with_grad_compiled(self):
        """New-style autograd.Function compiled should work with torch.func.grad.

        This is the main bug from https://github.com/pytorch/pytorch/issues/174067.
        torch.compile wraps autograd.Function in ApplyTemplate which lacks
        setup_context, breaking torch.func compatibility.
        """

        class NewStyleOp(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x * 2

            @staticmethod
            def setup_context(ctx, inputs, output):
                (x,) = inputs
                ctx.save_for_backward(x)

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        def fn(x):
            return NewStyleOp.apply(x)

        compiled_fn = torch.compile(fn, backend="eager")

        def loss_fn(x):
            return compiled_fn(x).sum()

        x = torch.tensor([1.0, 2.0], requires_grad=True)
        result = torch.func.grad(loss_fn)(x)
        self.assertEqual(result, torch.tensor([2.0, 2.0]))

    def test_old_style_autograd_function_with_grad_compiled(self):
        """Old-style autograd.Function compiled should work with torch.func.grad.

        Even though the original function is old-style, the compiled version
        (ApplyTemplate) can support torch.func transforms because it uses
        traced graphs.
        """

        class OldStyleOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output * 2

        def fn(x):
            return OldStyleOp.apply(x)

        compiled_fn = torch.compile(fn, backend="eager")

        def loss_fn(x):
            return compiled_fn(x).sum()

        x = torch.tensor([1.0, 2.0], requires_grad=True)
        result = torch.func.grad(loss_fn)(x)
        self.assertEqual(result, torch.tensor([2.0, 2.0]))

    def test_reverse_mode_custom_backward_compiled(self):
        """The custom backward must survive compiling a torch.func reverse-mode
        transform. https://github.com/pytorch/pytorch/issues/193279
        """

        class SinWithZeroBackward(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return torch.sin(x)

            @staticmethod
            def setup_context(ctx, inputs, output):
                ctx.save_for_backward(*inputs)

            @staticmethod
            def backward(ctx, grad):
                return torch.zeros_like(grad)

        def loss(x):
            return SinWithZeroBackward.apply(x).sum()

        def vjp_fn(x):
            return torch.func.vjp(loss, x)[1](torch.ones(()))[0]

        x = torch.randn(4)
        for fn, expected in (
            (torch.func.grad(loss), torch.zeros(4)),
            (vjp_fn, torch.zeros(4)),
            (torch.func.jacrev(SinWithZeroBackward.apply), torch.zeros(4, 4)),
        ):
            torch._dynamo.reset()
            self.assertEqual(fn(x), expected)
            opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
            self.assertEqual(opt_fn(x), expected)

    @parametrize("backend", ["eager", "aot_eager"])
    def test_jvp_custom_rule_matches_eager(self, backend):
        """https://github.com/pytorch/pytorch/issues/192985

        The custom jvp returns zeros rather than the true derivative of sin, so
        dropping it is directly observable in the tangent.
        """

        def fn(x, dx):
            return torch.func.jvp(SinWithZeroJvp.apply, (x,), (dx,))[1]

        x, dx = torch.randn(4), torch.randn(4)
        expected = fn(x, dx)
        self.assertEqual(expected, torch.zeros(4))

        torch._dynamo.utils.counters.clear()
        actual = torch.compile(fn, backend=backend)(x, dx)

        self.assertEqual(actual, expected)
        # The value is only right because apply() broke; assert the mechanism
        # so a silently-inlined forward() cannot pass this test.
        breaks = torch._dynamo.utils.counters["graph_break"]
        self.assertTrue(any("custom `jvp`" in gb for gb in breaks))

    def test_jvp_custom_rule_fullgraph_raises(self):
        """A dropped custom jvp must be loud, never a silently wrong tangent."""

        def fn(x, dx):
            return torch.func.jvp(SinWithZeroJvp.apply, (x,), (dx,))[1]

        opt_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "custom `jvp`"):
            opt_fn(torch.randn(4), torch.randn(4))

    def test_dual_level_custom_jvp_matches_eager(self):
        """Same drop via bare forward_ad.dual_level(), with no functorch layer."""

        def fn(x, dx):
            with fwAD.dual_level():
                out = SinWithZeroJvp.apply(fwAD.make_dual(x, dx))
                return fwAD.unpack_dual(out).tangent

        x, dx = torch.randn(4), torch.randn(4)
        expected = fn(x, dx)
        self.assertEqual(expected, torch.zeros(4))

        actual = torch.compile(fn, backend="aot_eager")(x, dx)
        self.assertEqual(actual, expected)

    def test_custom_jvp_without_forward_ad_does_not_graph_break(self):
        """A custom jvp is irrelevant without forward AD, so it must not break."""

        def fn(x):
            return SinWithZeroJvp.apply(x) * 2

        cnt = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
        x = torch.randn(4)
        actual = torch.compile(fn, backend=cnt, fullgraph=True)(x)

        self.assertEqual(actual, torch.sin(x) * 2)
        self.assertEqual(cnt.frame_count, 1)

    def test_custom_jvp_under_func_grad_uses_custom_backward(self):
        """Reverse mode never consults jvp, so the custom backward must win."""

        def fn(x):
            return SinWithZeroJvp.apply(x).sum()

        opt_fn = torch.compile(torch.func.grad(fn), backend="aot_eager")
        self.assertEqual(opt_fn(torch.randn(4)), torch.zeros(4))

    def test_custom_jvp_recompiles_when_dual_level_entered_later(self):
        """A graph compiled without forward AD must not be reused under it.

        The break decision reads ambient forward-AD state, so the artifact from
        the first call would otherwise still inline forward() and drop the jvp.
        """

        def fn(x):
            return SinWithZeroJvp.apply(x)

        opt_fn = torch.compile(fn, backend="aot_eager")
        x, dx = torch.randn(4), torch.randn(4)
        opt_fn(x)

        with fwAD.dual_level():
            actual = fwAD.unpack_dual(opt_fn(fwAD.make_dual(x, dx))).tangent
            expected = fwAD.unpack_dual(fn(fwAD.make_dual(x, dx))).tangent

        self.assertEqual(expected, torch.zeros(4))
        self.assertEqual(actual, expected)

    def test_custom_jvp_plain_input_under_dual_level_does_not_graph_break(self):
        """A dual level live at frame entry must not break when no input is dual."""

        def fn(x):
            return SinWithZeroJvp.apply(x) * 2

        x = torch.ones(4)
        with fwAD.dual_level():
            actual = torch.compile(fn, backend="eager", fullgraph=True)(x)
        self.assertEqual(actual, fn(x))

    def test_custom_jvp_recompiles_when_input_becomes_dual(self):
        """A graph traced with a plain input under a live level must not be
        reused for a dual input at that same level."""

        def fn(x):
            return SinWithZeroJvp.apply(x)

        opt_fn = torch.compile(fn, backend="aot_eager")
        x, dx = torch.randn(4), torch.randn(4)

        with fwAD.dual_level():
            opt_fn(x)
            actual = fwAD.unpack_dual(opt_fn(fwAD.make_dual(x, dx))).tangent

        self.assertEqual(actual, torch.zeros(4))

    def test_enter_dual_level_custom_jvp_matches_eager(self):
        """Dynamo inlines enter_dual_level(), so the global level stays -1."""

        def fn(x, dx):
            fwAD.enter_dual_level()
            out = fwAD.unpack_dual(SinWithZeroJvp.apply(fwAD.make_dual(x, dx)))
            fwAD.exit_dual_level()
            return out.tangent.clone()

        x, dx = torch.randn(4), torch.randn(4)
        expected = fn(x, dx)
        self.assertEqual(expected, torch.zeros(4))

        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "custom `jvp`"):
            torch.compile(fn, backend="eager", fullgraph=True)(x, dx)
        self.assertEqual(torch.compile(fn, backend="eager")(x, dx), expected)

    def test_custom_jvp_on_non_dual_input_does_not_graph_break(self):
        """A live dual level alone must not break when no tangent reaches apply."""

        c = torch.randn(4)

        def f(x):
            return x.cos() + SinWithZeroJvp.apply(c)

        def fn(x, dx):
            return torch.func.jvp(f, (x,), (dx,))

        x, dx = torch.randn(4), torch.randn(4)
        actual = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, dx)
        self.assertEqual(actual, fn(x, dx))

    def test_custom_jvp_with_forward_grad_disabled_does_not_graph_break(self):
        """With forward grad off, make_dual is a no-op, so no tangent reaches apply."""

        def fn(x, dx):
            with fwAD.dual_level(), fwAD._set_fwd_grad_enabled(False):
                out = SinWithZeroJvp.apply(fwAD.make_dual(x, dx))
                return fwAD.unpack_dual(out).primal

        x, dx = torch.randn(4), torch.randn(4)
        actual = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, dx)
        self.assertEqual(actual, torch.sin(x))

    def test_custom_jvp_under_vmap(self):
        """The tangent check must not dispatch _unpack_dual on a BatchedTensor."""

        class F(SinWithZeroJvp):
            generate_vmap_rule = True

        x, dx = torch.randn(3, 4), torch.randn(3, 4)
        opt_fn = torch.compile(torch.vmap(F.apply), backend="aot_eager", fullgraph=True)
        self.assertEqual(opt_fn(x), torch.sin(x))

        def fn(x, dx):
            return torch.func.jvp(torch.vmap(F.apply), (x,), (dx,))[1]

        self.assertEqual(fn(x, dx), torch.zeros(3, 4))
        self.assertEqual(torch.compile(fn, backend="aot_eager")(x, dx), fn(x, dx))

    @skipIfCppFakeTensor("no nested tensor support")
    def test_custom_jvp_on_subclass_without_alias(self):
        """A tensor that cannot be unpacked cannot hold a tangent, so it neither
        crashes the tangent check nor fails its own guard."""

        def nested():
            return torch.nested.nested_tensor(
                [torch.randn(2, 3), torch.randn(1, 3)], layout=torch.jagged
            )

        def fn(t):
            return SinWithZeroJvp.apply(t) * 2

        njt = nested()
        actual = torch.compile(fn, backend="eager", fullgraph=True)(njt)
        self.assertEqual(actual, fn(njt))

        def g(n, t):
            return SinWithZeroJvp.apply(t) * 2, n * 2

        n, t = nested(), torch.ones(2)
        with fwAD.dual_level():
            actual = torch.compile(g, backend="eager")(n, t)
        self.assertEqual(actual, g(n, t))

    def test_custom_jvp_on_subclass_rejecting_alias(self):
        """Unpacking dispatches aten.alias, which a subclass may reject with
        any exception, not only RuntimeError."""

        class NoAlias(TwoTensor):
            @staticmethod
            def __tensor_unflatten__(inner, meta, outer_size, outer_stride):
                return NoAlias(inner["a"], inner["b"], outer_size, outer_stride)

            @classmethod
            def __torch_dispatch__(cls, func, types, args, kwargs):
                if func is torch.ops.aten.alias.default:
                    raise KeyError(func)
                return super().__torch_dispatch__(func, types, args, kwargs)

        def fn(t):
            return SinWithZeroJvp.apply(t) * 2

        t = NoAlias(torch.randn(4), torch.randn(4))
        self.assertEqual(torch.compile(fn, backend="eager", fullgraph=True)(t), fn(t))

    def test_custom_jvp_vmap_of_compiled_under_dual_level(self):
        """The guard must unwrap a BatchedTensor input the same way the trace
        check does, and see a tangent on a layer under it."""

        class F(SinWithZeroJvp):
            generate_vmap_rule = True

        def fn(x):
            return F.apply(x) * 2

        x, dx = torch.randn(3, 4), torch.randn(3, 4)
        with fwAD.dual_level():
            actual = torch.vmap(torch.compile(fn, backend="eager"))(x)
        self.assertEqual(actual, fn(x))

        opt_fn = torch.compile(fn, backend="eager")
        actual = torch.func.jvp(torch.vmap(opt_fn), (x,), (dx,))[1]
        self.assertEqual(actual, torch.zeros(3, 4))

    def test_custom_jvp_after_forward_grad_re_enabled_at_same_level(self):
        """Re-enabling forward grad at an unchanged dual level must stay correct.

        The dual level guard passes across both calls, and no guard covers
        forward grad mode, so had the predicate consulted that flag the warm-up
        would have cached a graph with forward() inlined and the second call
        would have returned cos(x)*dx instead of the custom rule's zeros.
        """

        def fn(x):
            return SinWithZeroJvp.apply(x)

        opt_fn = torch.compile(fn, backend="aot_eager")
        x, dx = torch.randn(4), torch.randn(4)

        with fwAD.dual_level():
            with fwAD._set_fwd_grad_enabled(False):
                opt_fn(x)
            actual = fwAD.unpack_dual(opt_fn(fwAD.make_dual(x, dx))).tangent
            expected = fwAD.unpack_dual(fn(fwAD.make_dual(x, dx))).tangent

        self.assertEqual(expected, torch.zeros(4))
        self.assertEqual(actual, expected)

    def test_custom_jvp_backward_mode_still_uses_custom_backward(self):
        """The reverse-mode path must be untouched by the forward-AD fix.

        A custom jvp already graph breaks when inputs require grad, so this
        falls back to eager; what matters is that the custom backward wins.
        """

        def fn(t):
            return SinWithZeroJvp.apply(t).sum()

        xg = torch.randn(4).requires_grad_()
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, "custom `jvp`"):
            torch.compile(fn, backend="aot_eager", fullgraph=True)(xg)

        torch.compile(fn, backend="aot_eager")(xg).backward()
        self.assertEqual(xg.grad, torch.zeros(4))


instantiate_parametrized_tests(AutogradFunctionTests)
instantiate_parametrized_tests(AutogradFunctionFunctorchTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
