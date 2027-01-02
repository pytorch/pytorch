# Owner(s): ["oncall: pt2"]

import unittest
from types import SimpleNamespace

from common_utils import capture_codegen_source

import torch
from functorch.compile import aot_function, nop
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
    xfailIfTorchDynamo,
)


def _make_effectful_op(name):
    @torch.library.custom_op(f"test::{name}", mutates_args=())
    def op(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    @op.register_fake
    def _(x):
        return torch.empty_like(x)

    return op


class TestRuntimeWrapperCodegen(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _make_wrapper_via_post_compile(self, compiled_fn, num_tokens):
        from torch._functorch._aot_autograd.runtime_wrappers import EffectTokensWrapper

        mock_meta = SimpleNamespace(tokens=dict.fromkeys(range(num_tokens)))
        mock_aot_config = SimpleNamespace()
        return EffectTokensWrapper().post_compile(
            compiled_fn, mock_aot_config, runtime_metadata=mock_meta
        )

    def test_effect_tokens_codegen_single(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_single_effect")
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:
            with capture_codegen_source("effect_tokens_wrapper") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.ops.test.codegen_single_effect(x)

                x = torch.randn(4)
                out = f(x)

            self.assertEqual(out, x)
            self.assertEqual(
                len(captured),
                1,
                "Expected effect_tokens_wrapper codegen artifact to be emitted",
            )
            source = captured[0]
            self.assertIn("None", source)
            self.assertIn("outs[1:]", source)
        finally:
            handle.destroy()

    def test_effect_tokens_no_codegen_when_zero(self):
        with capture_codegen_source("effect_tokens_wrapper") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4)
            out = f(x)

        self.assertEqual(out, x * 2)
        self.assertEqual(
            len(captured),
            0,
            "No codegen artifact should be emitted when there are no effect tokens",
        )

    def test_effect_tokens_codegen_correctness(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_correctness_effect")
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.codegen_correctness_effect(x)
                return y + 1

            x = torch.randn(3, 3)
            out = f(x)
            self.assertEqual(out, x + 1)
        finally:
            handle.destroy()

    def test_effect_tokens_codegen_with_mutation(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_mutation_effect")
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.codegen_mutation_effect(x)
                x.add_(1)
                return y

            x = torch.randn(4)
            x_ref = x.clone()
            out = f(x)

            self.assertEqual(out, x_ref)
            self.assertEqual(x, x_ref + 1)
        finally:
            handle.destroy()

    def test_effect_tokens_codegen_multiple_outputs(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_multi_out_effect")
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.codegen_multi_out_effect(x)
                return y, x * 2, x + 1

            x = torch.randn(4)
            out1, out2, out3 = f(x)

            self.assertEqual(out1, x)
            self.assertEqual(out2, x * 2)
            self.assertEqual(out3, x + 1)
        finally:
            handle.destroy()

    def test_effect_tokens_codegen_training_path(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        op = _make_effectful_op("codegen_training_effect")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return grad

        op.register_autograd(backward, setup_context=setup_context)
        handle = _register_effectful_op(op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.codegen_training_effect(x)
                return y * 2

            x = torch.randn(3, requires_grad=True)
            out = f(x)
            out.sum().backward()

            self.assertEqual(out, x * 2)
            self.assertEqual(x.grad, torch.full((3,), 2.0))
        finally:
            handle.destroy()

    def test_effect_tokens_codegen_multiple_tokens(self):
        call_log = []

        def mock_compiled_fn(args):
            call_log.append(list(args))
            return list(range(len(args)))

        wrapper = self._make_wrapper_via_post_compile(mock_compiled_fn, num_tokens=2)

        args = [10, 20, 30]
        result = wrapper(args)
        self.assertEqual(len(call_log), 1)
        self.assertEqual(call_log[0], [None, None, 10, 20, 30])
        self.assertEqual(args, [])
        self.assertEqual(list(result), [2, 3, 4])

    def test_effect_tokens_codegen_none_output(self):
        def mock_compiled_fn(args):
            return None

        wrapper = self._make_wrapper_via_post_compile(mock_compiled_fn, num_tokens=2)

        result = wrapper([10, 20])
        self.assertIsNone(result)

    # --- FunctionalizedRngRuntimeWrapper codegen tests ---

    def _make_rng_wrapper_via_post_compile(
        self, compiled_fn, *, return_new_outs=True, num_forward_returns=1
    ):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            FunctionalizedRngRuntimeWrapper,
        )

        mock_meta = SimpleNamespace(
            is_rng_op_functionalized=True,
            num_forward_returns=num_forward_returns,
            num_outputs_rng_offset=1,
        )
        mock_aot_config = SimpleNamespace()
        return FunctionalizedRngRuntimeWrapper(
            return_new_outs=return_new_outs
        ).post_compile(compiled_fn, mock_aot_config, runtime_metadata=mock_meta)

    def test_functionalized_rng_no_codegen(self):
        with capture_codegen_source("functionalized_rng_wrapper") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(
            len(captured),
            0,
            "No codegen should be emitted when RNG is not functionalized",
        )

    def test_functionalized_rng_no_codegen_returns_same_fn(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            FunctionalizedRngRuntimeWrapper,
        )

        sentinel = lambda args: args  # noqa: E731
        mock_meta = SimpleNamespace(
            is_rng_op_functionalized=False,
            num_forward_returns=1,
        )
        result = FunctionalizedRngRuntimeWrapper().post_compile(
            sentinel, SimpleNamespace(), runtime_metadata=mock_meta
        )
        self.assertIs(result, sentinel)

    def test_functionalized_rng_codegen_unit_return_new_outs(self):
        set_offset_log = []

        def mock_get_rng_state():
            return ("seed", "offset")

        def mock_set_offset(val):
            set_offset_log.append(val)

        def mock_compiled_fn(args):
            return [f"out_{i}" for i in range(len(args))]

        from unittest.mock import patch as mock_patch

        with (
            mock_patch(
                "torch._prims_common.CUDARngStateHelper.get_torch_state_as_tuple",
                mock_get_rng_state,
            ),
            mock_patch(
                "torch._prims_common.CUDARngStateHelper.set_new_offset",
                mock_set_offset,
            ),
        ):
            wrapper = self._make_rng_wrapper_via_post_compile(
                mock_compiled_fn, return_new_outs=True, num_forward_returns=2
            )
            result = wrapper(["a", "b"])

        self.assertEqual(set_offset_log, ["out_2"])
        self.assertEqual(result, ["out_0", "out_1", "out_3"])

    def test_functionalized_rng_codegen_unit_no_return_new_outs(self):
        set_offset_log = []

        def mock_get_rng_state():
            return ("seed", "offset")

        def mock_set_offset(val):
            set_offset_log.append(val)

        def mock_compiled_fn(args):
            return [f"out_{i}" for i in range(len(args))]

        from unittest.mock import patch as mock_patch

        with (
            mock_patch(
                "torch._prims_common.CUDARngStateHelper.get_torch_state_as_tuple",
                mock_get_rng_state,
            ),
            mock_patch(
                "torch._prims_common.CUDARngStateHelper.set_new_offset",
                mock_set_offset,
            ),
        ):
            wrapper = self._make_rng_wrapper_via_post_compile(
                mock_compiled_fn, return_new_outs=False, num_forward_returns=2
            )
            result = wrapper(["a", "b"])

        self.assertEqual(set_offset_log, ["out_2"])
        self.assertEqual(result, ["out_0", "out_1", "out_2", "out_3"])

    # --- Backward prologue codegen tests ---

    def test_backward_prologue_codegen_emitted(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            out = f(x)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _backward_prologue(", source)
        self.assertIn("torch._C._functorch.peek_interpreter_stack()", source)

    def test_backward_prologue_no_codegen_for_inference(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    def test_backward_prologue_baked_arity(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x + 1, x * 2, x - 1

            x = torch.randn(4, requires_grad=True)
            out1, out2, out3 = f(x)
            (out1 + out2 + out3).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("if len(flat_args) != 3:", source)

    def test_backward_prologue_tangent_filtering(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2, x.view(-1)

            x = torch.randn(2, 3, requires_grad=True)
            out1, out2 = f(x)
            out1.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_bw_grads = [flat_args[0]]", source)

    def test_backward_prologue_correctness_multi_output(self):
        @torch.compile(backend="aot_eager")
        def f(x, y):
            return x * y, x + y

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        o1, o2 = f(x, y)
        (o1.sum() + o2.sum()).backward()
        self.assertEqual(x.grad, y + 1)
        self.assertEqual(y.grad, x + 1)

    def test_backward_prologue_correctness_with_alias(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2, x.view(-1)

        x = torch.randn(2, 3, requires_grad=True)
        out1, out2 = f(x)
        out1.sum().backward()
        self.assertEqual(x.grad, torch.full((2, 3), 2.0))

    @xfailIfTorchDynamo
    def test_backward_prologue_correctness_with_mutation(self):
        from functorch.compile import nop
        from torch._functorch.aot_autograd import aot_function

        def f(x, y):
            x.add_(1)
            return y * 2

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        compiled_f = aot_function(f, nop)
        out = compiled_f(x, y)
        out.sum().backward()
        self.assertEqual(y.grad, torch.full((4,), 2.0))

    def test_backward_prologue_no_deterministic_check_when_true(self):
        prev = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            with capture_codegen_source("backward_prologue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return x * 2

                x = torch.randn(4, requires_grad=True)
                out = f(x)
                out.sum().backward()
        finally:
            torch.use_deterministic_algorithms(prev)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("are_deterministic_algorithms_enabled", source)

    def test_backward_prologue_elides_tokens_when_zero(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("[None]", source)

    def test_backward_prologue_deterministic_check_when_false(self):
        with capture_codegen_source("backward_prologue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("are_deterministic_algorithms_enabled", source)

    def test_backward_prologue_correctness_with_subclass(self):
        from torch.testing._internal.two_tensor import TwoTensor

        def f(x):
            return x * 2

        a_ref = torch.randn(4, requires_grad=True)
        b_ref = torch.randn(4, requires_grad=True)
        tt_ref = TwoTensor(a_ref, b_ref)
        out_ref = f(tt_ref)
        out_ref.sum().backward()

        a = a_ref.clone().detach().requires_grad_(True)
        b = b_ref.clone().detach().requires_grad_(True)
        tt = TwoTensor(a, b)
        compiled_f = torch.compile(f, backend="aot_eager")
        out = compiled_f(tt)
        out.sum().backward()

        self.assertEqual(tt.grad.a, tt_ref.grad.a)
        self.assertEqual(tt.grad.b, tt_ref.grad.b)

    def test_backward_prologue_includes_tokens_when_nonzero(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op = _make_effectful_op("bw_prologue_token_bwd")
        fwd_op = _make_effectful_op("bw_prologue_token_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_prologue_token_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:
            with capture_codegen_source("backward_prologue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.ops.test.bw_prologue_token_fwd(x) * 2

                x = torch.randn(4, requires_grad=True)
                out = f(x)
                out.sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[None]", source)
        finally:
            h1.destroy()
            h2.destroy()

    def test_backward_prologue_create_graph_mutation_codegen(self):
        @torch.library.custom_op("test::_bw_prologue_clone_mutate", mutates_args={})
        def clone_op(x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @clone_op.register_fake
        def _(x, x1):
            return torch.empty_like(x)

        def backward(ctx, grad):
            with torch.no_grad():
                ctx.x1.zero_()
            return grad * 2, None

        def setup_context(ctx, inputs, output):
            (x, x1) = inputs
            ctx.x1 = x1

        clone_op.register_autograd(backward, setup_context=setup_context)

        with capture_codegen_source("backward_prologue") as captured:

            def fn(x, x1):
                return torch.ops.test._bw_prologue_clone_mutate(x, x1)

            x = torch.randn(3, requires_grad=True)
            x1 = torch.randn(3, requires_grad=True)
            compiled_f = aot_function(fn, nop)
            out = compiled_f(x, x1)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("create_graph=True", source)

    def test_backward_prologue_create_graph_mutation_raises(self):
        @torch.library.custom_op("test::_bw_prologue_clone_mutate2", mutates_args={})
        def clone_op(x: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @clone_op.register_fake
        def _(x, x1):
            return torch.empty_like(x)

        def backward(ctx, grad):
            with torch.no_grad():
                ctx.x1.zero_()
            return grad * 2, None

        def setup_context(ctx, inputs, output):
            (x, x1) = inputs
            ctx.x1 = x1

        clone_op.register_autograd(backward, setup_context=setup_context)

        def fn(x, x1):
            return torch.ops.test._bw_prologue_clone_mutate2(x, x1)

        x = torch.randn(3, requires_grad=True)
        x1 = torch.randn(3, requires_grad=True)
        compiled_f = aot_function(fn, nop)
        out = compiled_f(x, x1)
        loss = out.sum()
        with self.assertRaisesRegex(
            RuntimeError,
            "aot_autograd does not support input mutations with "
            "requires_grad in backward for create_graph=True",
        ):
            torch.autograd.grad(loss, x, create_graph=True)

    # --- CompiledFunction.forward codegen tests ---

    def test_compiled_forward_codegen_emitted(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _compiled_forward(", source)
        self.assertIn("if isinstance(fw_outs, tuple):", source)
        self.assertIn("elif not isinstance(fw_outs, list):", source)

    def test_compiled_forward_elides_backward_state(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("BackwardState", source)

    def test_compiled_forward_elides_amp(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("DisableAutocast", source)

    def test_compiled_forward_includes_amp_when_active(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            with torch.autocast("cpu"):
                x = torch.randn(4, requires_grad=True)
                f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_DisableAutocast_", source)

    def test_compiled_forward_no_codegen_for_inference(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    def test_compiled_forward_elides_rng_when_off(self):
        with capture_codegen_source("compiled_function_forward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("_rng_add_(ctx, args)", source)

    def test_compiled_forward_correctness(self):
        @torch.compile(backend="aot_eager")
        def f(x, y):
            return x * y, x + y

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        o1, o2 = f(x, y)
        (o1.sum() + o2.sum()).backward()
        self.assertEqual(x.grad, y + 1)
        self.assertEqual(y.grad, x + 1)

    # --- CompiledFunction.backward codegen tests ---

    def test_compiled_backward_codegen_emitted(self):
        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _compiled_backward(", source)

    def test_compiled_backward_no_codegen_for_inference(self):
        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    def test_compiled_backward_elides_rng(self):
        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("_rng_add_(_ctx_", source)

    def test_compiled_backward_elides_vc_check(self):
        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("_tensors_no_vc_check", source)

    def test_compiled_backward_correctness(self):
        @torch.compile(backend="aot_eager")
        def f(x, y):
            return x * y + 1

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        out = f(x, y)
        out.sum().backward()
        self.assertEqual(x.grad, y)
        self.assertEqual(y.grad, x)

    def test_compiled_backward_vc_check_codegen(self):
        class VcCheckFn(torch.autograd.Function):
            @staticmethod
            def forward(x):
                return x * 2

            @staticmethod
            def setup_context(ctx, inputs, output):
                ctx.out = output

            @staticmethod
            def backward(ctx, grad):
                return grad * ctx.out

        with capture_codegen_source("compiled_function_backward") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return VcCheckFn.apply(x)

            x = torch.randn(4, requires_grad=True)
            out = f(x)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_tensors_no_vc_check", source)
        self.assertEqual(x.grad, 2 * x)

    def test_compiled_backward_double_backward(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * x

        x = torch.randn(4, requires_grad=True)
        out = f(x)
        (grad_x,) = torch.autograd.grad(out.sum(), x, create_graph=True)
        self.assertEqual(grad_x, 2 * x)
        self.assertTrue(grad_x.requires_grad)
        self.assertIsNotNone(grad_x.grad_fn)
        with self.assertRaisesRegex(
            RuntimeError, "does not currently support double backward"
        ):
            grad_x.sum().backward()

    def test_compiled_backward_multiple_outputs(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2, x * x, x + 1

        x = torch.randn(4, requires_grad=True)
        a, b, c = f(x)
        (a + b + c).sum().backward()
        self.assertEqual(x.grad, 2 + 2 * x + 1)

    def test_compiled_backward_dynamic_shapes(self):
        @torch.compile(backend="aot_eager", dynamic=True)
        def f(x):
            return x * x

        for n in [4, 8, 16]:
            x = torch.randn(n, requires_grad=True)
            f(x).sum().backward()
            self.assertEqual(x.grad, 2 * x)

    def test_compiled_backward_rejects_non_list_args(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_compiled_backward,
        )

        bwd_fn = _codegen_compiled_backward(
            num_rng=0, num_tensors_no_vc_check=None, inputs_require_grad=False
        )

        def noop(*a, **kw):
            return None

        with self.assertRaisesRegex(AssertionError, "single mutable list"):
            bwd_fn(
                (torch.tensor(1.0),),
                None,
                noop,
                noop,
                noop,
                noop,
                noop,
            )
        with self.assertRaisesRegex(AssertionError, "single mutable list"):
            bwd_fn(
                (torch.tensor(1.0), torch.tensor(2.0)),
                None,
                noop,
                noop,
                noop,
                noop,
                noop,
            )

    # --- Backward epilogue codegen tests ---

    def test_backward_epilogue_codegen_emitted(self):
        with capture_codegen_source("backward_epilogue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("def _backward_epilogue(", source)
        self.assertIn("tuple(out)", source)

    def test_backward_epilogue_no_codegen_for_inference(self):
        with capture_codegen_source("backward_epilogue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            f(torch.randn(4))

        self.assertEqual(len(captured), 0)

    def test_backward_epilogue_elides_rng_when_off(self):
        with capture_codegen_source("backward_epilogue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("_set_offset_", source)

    def test_backward_epilogue_elides_tokens_when_zero(self):
        with capture_codegen_source("backward_epilogue") as captured:

            @torch.compile(backend="aot_eager")
            def f(x):
                return x * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("[:-", source)

    def test_backward_epilogue_correctness(self):
        @torch.compile(backend="aot_eager")
        def f(x, y):
            return x * y + 1

        x = torch.randn(4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        out = f(x, y)
        out.sum().backward()
        self.assertEqual(x.grad, y)
        self.assertEqual(y.grad, x)

    def test_backward_epilogue_correctness_multi_output(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2, x * 3

        x = torch.randn(4, requires_grad=True)
        a, b = f(x)
        (a.sum() + b.sum()).backward()
        self.assertEqual(x.grad, torch.full((4,), 5.0))

    def test_backward_epilogue_correctness_with_subclass(self):
        from torch.testing._internal.two_tensor import TwoTensor

        def f(x):
            return x * 2

        a_ref = torch.randn(4, requires_grad=True)
        b_ref = torch.randn(4, requires_grad=True)
        tt_ref = TwoTensor(a_ref, b_ref)
        out_ref = f(tt_ref)
        out_ref.sum().backward()

        a = a_ref.clone().detach().requires_grad_(True)
        b = b_ref.clone().detach().requires_grad_(True)
        tt = TwoTensor(a, b)
        compiled_f = torch.compile(f, backend="aot_eager")
        out = compiled_f(tt)
        out.sum().backward()

        self.assertEqual(tt.grad.a, tt_ref.grad.a)
        self.assertEqual(tt.grad.b, tt_ref.grad.b)

    def test_backward_epilogue_subclass_emits_wrap(self):
        from torch.testing._internal.two_tensor import TwoTensor

        with capture_codegen_source("backward_epilogue") as captured:

            def f(x):
                return x * 2

            a = torch.randn(4, requires_grad=True)
            b = torch.randn(4, requires_grad=True)
            tt = TwoTensor(a, b)
            compiled_f = torch.compile(f, backend="aot_eager")
            out = compiled_f(tt)
            out.sum().backward()

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_wrap_", source)

    def test_backward_epilogue_includes_tokens_when_nonzero(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op = _make_effectful_op("bw_epilogue_token_bwd")
        fwd_op = _make_effectful_op("bw_epilogue_token_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epilogue_token_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:
            with capture_codegen_source("backward_epilogue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    return torch.ops.test.bw_epilogue_token_fwd(x) * 2

                x = torch.randn(4, requires_grad=True)
                out = f(x)
                out.sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[:-", source)
        finally:
            h1.destroy()
            h2.destroy()

    def test_backward_epilogue_tokens_correctness(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op = _make_effectful_op("bw_epilogue_tok_corr_bwd")
        fwd_op = _make_effectful_op("bw_epilogue_tok_corr_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epilogue_tok_corr_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                return torch.ops.test.bw_epilogue_tok_corr_fwd(x) * 2

            x = torch.randn(4, requires_grad=True)
            out = f(x)
            out.sum().backward()

            self.assertEqual(x.grad, torch.full((4,), 2.0))
        finally:
            h1.destroy()
            h2.destroy()

    def test_backward_epilogue_create_graph(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * x

        x = torch.randn(4, requires_grad=True)
        out = f(x)
        (grad_x,) = torch.autograd.grad(out.sum(), x, create_graph=True)
        self.assertEqual(grad_x, 2 * x)

    def test_backward_epilogue_subclass_and_tokens_codegen(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType
        from torch.testing._internal.two_tensor import TwoTensor

        bwd_op = _make_effectful_op("bw_epi_sub_tok_bwd")
        fwd_op = _make_effectful_op("bw_epi_sub_tok_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epi_sub_tok_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:
            with capture_codegen_source("backward_epilogue") as captured:

                def f(x):
                    return torch.ops.test.bw_epi_sub_tok_fwd(x) * 2

                a = torch.randn(4, requires_grad=True)
                b = torch.randn(4, requires_grad=True)
                tt = TwoTensor(a, b)
                compiled_f = torch.compile(f, backend="aot_eager")
                out = compiled_f(tt)
                out.sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[:-", source)
            self.assertIn("_wrap_", source)
        finally:
            h1.destroy()
            h2.destroy()

    @unittest.skip(
        "TwoTensor + effectful tokens backward interaction not yet supported"
    )
    def test_backward_epilogue_subclass_and_tokens_correctness(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType
        from torch.testing._internal.two_tensor import TwoTensor

        bwd_op = _make_effectful_op("bw_epi_sub_tok_c_bwd")
        fwd_op = _make_effectful_op("bw_epi_sub_tok_c_fwd")

        def setup_context(ctx, inputs, output):
            pass

        def backward(ctx, grad):
            return torch.ops.test.bw_epi_sub_tok_c_bwd(grad)

        fwd_op.register_autograd(backward, setup_context=setup_context)
        h1 = _register_effectful_op(fwd_op, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op, EffectType.ORDERED)
        try:

            def f(x):
                return torch.ops.test.bw_epi_sub_tok_c_fwd(x) * 2

            a = torch.randn(4, requires_grad=True)
            b = torch.randn(4, requires_grad=True)
            tt = TwoTensor(a, b)
            compiled_f = torch.compile(f, backend="aot_eager")
            out = compiled_f(tt)
            out.sum().backward()

            self.assertEqual(a.grad, torch.full((4,), 2.0))
            self.assertEqual(b.grad, torch.full((4,), 2.0))
        finally:
            h1.destroy()
            h2.destroy()

    def test_backward_epilogue_multi_token_codegen(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op1 = _make_effectful_op("bw_epi_mt_bwd1")
        fwd_op1 = _make_effectful_op("bw_epi_mt_fwd1")
        bwd_op2 = _make_effectful_op("bw_epi_mt_bwd2")
        fwd_op2 = _make_effectful_op("bw_epi_mt_fwd2")

        def setup_context1(ctx, inputs, output):
            pass

        def backward1(ctx, grad):
            return torch.ops.test.bw_epi_mt_bwd1(grad)

        def setup_context2(ctx, inputs, output):
            pass

        def backward2(ctx, grad):
            return torch.ops.test.bw_epi_mt_bwd2(grad)

        fwd_op1.register_autograd(backward1, setup_context=setup_context1)
        fwd_op2.register_autograd(backward2, setup_context=setup_context2)
        h1 = _register_effectful_op(fwd_op1, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op1, EffectType.ORDERED)
        h3 = _register_effectful_op(fwd_op2, EffectType.ORDERED)
        h4 = _register_effectful_op(bwd_op2, EffectType.ORDERED)
        try:
            with capture_codegen_source("backward_epilogue") as captured:

                @torch.compile(backend="aot_eager")
                def f(x):
                    y = torch.ops.test.bw_epi_mt_fwd1(x)
                    return torch.ops.test.bw_epi_mt_fwd2(y) * 2

                x = torch.randn(4, requires_grad=True)
                f(x).sum().backward()

            self.assertEqual(len(captured), 1)
            source = captured[0]
            self.assertIn("[:-1]", source)
        finally:
            h1.destroy()
            h2.destroy()
            h3.destroy()
            h4.destroy()

    def test_backward_epilogue_multi_token_correctness(self):
        from torch._higher_order_ops.effects import _register_effectful_op
        from torch._library.effects import EffectType

        bwd_op1 = _make_effectful_op("bw_epi_mtc_bwd1")
        fwd_op1 = _make_effectful_op("bw_epi_mtc_fwd1")
        bwd_op2 = _make_effectful_op("bw_epi_mtc_bwd2")
        fwd_op2 = _make_effectful_op("bw_epi_mtc_fwd2")

        def setup_context1(ctx, inputs, output):
            pass

        def backward1(ctx, grad):
            return torch.ops.test.bw_epi_mtc_bwd1(grad)

        def setup_context2(ctx, inputs, output):
            pass

        def backward2(ctx, grad):
            return torch.ops.test.bw_epi_mtc_bwd2(grad)

        fwd_op1.register_autograd(backward1, setup_context=setup_context1)
        fwd_op2.register_autograd(backward2, setup_context=setup_context2)
        h1 = _register_effectful_op(fwd_op1, EffectType.ORDERED)
        h2 = _register_effectful_op(bwd_op1, EffectType.ORDERED)
        h3 = _register_effectful_op(fwd_op2, EffectType.ORDERED)
        h4 = _register_effectful_op(bwd_op2, EffectType.ORDERED)
        try:

            @torch.compile(backend="aot_eager")
            def f(x):
                y = torch.ops.test.bw_epi_mtc_fwd1(x)
                return torch.ops.test.bw_epi_mtc_fwd2(y) * 2

            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()

            self.assertEqual(x.grad, torch.full((4,), 2.0))
        finally:
            h1.destroy()
            h2.destroy()
            h3.destroy()
            h4.destroy()

    def test_backward_epilogue_subclass_and_rng_codegen(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=True,
            num_outputs_rng_offset=1,
        )

        def dummy_wrap(out):
            return out

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(
                fw_metadata, SimpleNamespace(grad_input_metas=[]), dummy_wrap
            )

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_set_offset_", source)
        self.assertIn("_wrap_", source)
        self.assertNotIn("[:-", source)

    def test_backward_epilogue_subclass_tokens_and_rng_codegen(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=2,
            is_rng_op_functionalized=True,
            num_outputs_rng_offset=1,
        )

        def dummy_wrap(out):
            return out

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(
                fw_metadata, SimpleNamespace(grad_input_metas=[]), dummy_wrap
            )

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("[:-2]", source)
        self.assertIn("_set_offset_", source)
        self.assertIn("_wrap_", source)
        token_pos = source.index("[:-2]")
        rng_pos = source.index("_set_offset_")
        wrap_pos = source.index("_wrap_")
        self.assertLess(token_pos, rng_pos)
        self.assertLess(rng_pos, wrap_pos)

    def test_backward_epilogue_subclass_fallback_codegen(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=[])

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(fw_metadata, subclass_meta, None)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("_wrap_subclasses_", source)
        self.assertNotIn("_wrap_(", source)

    def test_backward_epilogue_subclass_fallback_none_metas_raises(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=None)

        with self.assertRaises(AssertionError):
            _codegen_backward_epilogue(fw_metadata, subclass_meta, None)

    def test_backward_epilogue_make_subclass_override_codegen(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=[])

        def dummy_wrap(out):
            return out

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(fw_metadata, subclass_meta, dummy_wrap)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertIn("make_subclass_override", source)
        self.assertIn("_wrap_(", source)
        self.assertIn("_wrap_subclasses_(", source)

    def test_backward_epilogue_make_subclass_override_fast_path(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=[])

        call_log = []

        def fast_wrap(out):
            call_log.append("fast")
            return out

        fn = _codegen_backward_epilogue(fw_metadata, subclass_meta, fast_wrap)
        fn([1, 2, 3])
        self.assertEqual(call_log, ["fast"])

    def test_backward_epilogue_make_subclass_override_slow_path(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )
        subclass_meta = SimpleNamespace(grad_input_metas=[])

        call_log = []

        def fast_wrap(out):
            call_log.append("fast")
            return out

        def override(meta, is_runtime, args):
            call_log.append("override")
            return args[0]

        fn = _codegen_backward_epilogue(fw_metadata, subclass_meta, fast_wrap)
        fn([], make_subclass_override=override)
        self.assertNotIn("fast", call_log)

    def test_backward_epilogue_no_subclass_no_override_param(self):
        from torch._functorch._aot_autograd.runtime_wrappers import (
            _codegen_backward_epilogue,
        )

        fw_metadata = SimpleNamespace(
            num_backward_tokens=0,
            is_rng_op_functionalized=False,
        )

        with capture_codegen_source("backward_epilogue") as captured:
            _codegen_backward_epilogue(fw_metadata, None, None)

        self.assertEqual(len(captured), 1)
        source = captured[0]
        self.assertNotIn("make_subclass_override", source)

    # --- Compiled autograd + backward epilogue integration tests ---

    def _run_with_compiled_autograd(self, fn, compiler_fn=None):
        from torch._dynamo import compiled_autograd

        if compiler_fn is None:

            def compiler_fn(gm):
                return torch.compile(
                    gm, backend="aot_eager", fullgraph=True, dynamic=True
                )

        torch._dynamo.reset()
        with (
            compiled_autograd._enable(compiler_fn),
            torch.autograd.set_multithreading_enabled(False),
        ):
            return fn()

    def test_backward_epilogue_compiled_autograd_basic(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2

        def run():
            x = torch.randn(4, requires_grad=True)
            f(x).sum().backward()
            return x.grad

        expected = run()
        torch._dynamo.reset()
        actual = self._run_with_compiled_autograd(run)
        self.assertEqual(actual, expected)

    def test_backward_epilogue_compiled_autograd_multi_output(self):
        @torch.compile(backend="aot_eager")
        def f(x):
            return x * 2, x * 3

        def run():
            x = torch.randn(4, requires_grad=True)
            a, b = f(x)
            (a.sum() + b.sum()).backward()
            return x.grad

        expected = run()
        torch._dynamo.reset()
        actual = self._run_with_compiled_autograd(run)
        self.assertEqual(actual, expected)

    def test_backward_epilogue_compiled_autograd_subclass(self):
        from torch.testing._internal.two_tensor import TwoTensor

        def f(x):
            return x * 2

        compiled_f = torch.compile(f, backend="aot_eager")

        def run():
            a = torch.randn(4, requires_grad=True)
            b = torch.randn(4, requires_grad=True)
            tt = TwoTensor(a, b)
            out = compiled_f(tt)
            out.sum().backward()
            return a.grad, b.grad

        expected = run()
        torch._dynamo.reset()
        actual = self._run_with_compiled_autograd(run)
        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])


if __name__ == "__main__":
    run_tests()
