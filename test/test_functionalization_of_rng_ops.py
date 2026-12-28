# Owner(s): ["oncall: pt2"]
import functools
import sys
import unittest
from unittest.mock import patch

import torch
import torch._dynamo
import torch._inductor.config
import torch.utils.checkpoint
from functorch.compile import aot_function, min_cut_rematerialization_partition, nop

from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)

from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_CI,
    IS_WINDOWS,
    parametrize,
    run_tests,
    subtest,
    TestCase,
)
from torch.testing._internal.inductor_utils import requires_triton

if IS_WINDOWS and IS_CI:
    sys.stderr.write("torch.compile not supported on windows")
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("torch.compile not supported on windows")


def count_philox_rand(gm, args, freq):
    count = [node.target for node in gm.graph.nodes].count(
        torch.ops.rngprims.philox_rand.default
    )
    if count != freq:
        raise AssertionError(f"expected {freq} philox_rand ops, got {count}")
    return gm


class TestFunctionalizationRngOps(TestCase):
    hw_classification = HardwareClassification.CUDA

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_rand_like(self, dtype, device):
        def fn(x):
            a = torch.rand_like(x) * x
            a = torch.rand_like(x) * a
            return a

        x = torch.rand(10, device=device, dtype=dtype)

        for seed in range(10):
            torch.cuda.manual_seed(seed)
            ref = fn(x)

            torch.cuda.manual_seed(seed)
            aot_fn = aot_function(fn, functools.partial(count_philox_rand, freq=2))
            res = aot_fn(x)

            self.assertEqual(ref, res)

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_rand_like_dynamic(self, dtype, device):
        def fn(x):
            a = torch.rand_like(x) * x
            a = torch.rand_like(x) * a
            return a

        for seed in range(1, 10):
            shape = (seed, seed)
            x = torch.rand(shape, device=device, dtype=dtype)
            torch.cuda.manual_seed(seed)
            ref = fn(x)

            torch.cuda.manual_seed(seed)
            opt_fn = torch.compile(fn, backend="aot_eager", dynamic=True)
            res = opt_fn(x)

            self.assertEqual(ref, res)

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_rand_like_dynamic_bwd(self, dtype, device):
        def fn(x):
            a = torch.rand_like(x) * x
            a = torch.rand_like(x) * a
            return a

        for seed in range(1, 10):
            shape = (seed, seed)
            x = torch.rand(shape, device=device, dtype=dtype, requires_grad=True)
            torch.cuda.manual_seed(seed)
            ref = fn(x)
            ref.sum().backward()

            torch.cuda.manual_seed(seed)
            opt_fn = torch.compile(fn, backend="aot_eager", dynamic=True)
            res = opt_fn(x)
            res.sum().backward()

            self.assertEqual(ref, res)

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_rand(self, dtype, device):
        shape = (10,)

        def fn(x):
            a = torch.rand(*shape, device=device, dtype=dtype) * x
            a = torch.rand(*shape, device=device, dtype=dtype) * a
            return a

        x = torch.rand(*shape, device=device, dtype=dtype)

        for seed in range(10):
            torch.cuda.manual_seed(seed)
            ref = fn(x)

            torch.cuda.manual_seed(seed)
            aot_fn = aot_function(fn, functools.partial(count_philox_rand, freq=2))
            res = aot_fn(x)

            self.assertEqual(ref, res)

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_autograd_function(self, dtype, device):
        shape = (16, 16)

        class Custom(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                a = torch.rand_like(x) * x
                a = torch.rand_like(x) * a
                return a

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * torch.rand_like(grad_out) * torch.cos(x)

        custom = Custom.apply

        x = torch.rand(*shape, device=device, dtype=dtype, requires_grad=True)

        x_clone = x.detach().clone().requires_grad_(True)

        torch.cuda.manual_seed(123)
        ref = custom(x)
        ref.sum().backward()

        torch.cuda.manual_seed(123)
        fwd_compiler = functools.partial(count_philox_rand, freq=2)
        bwd_compiler = functools.partial(count_philox_rand, freq=1)
        aot_custom = aot_function(custom, fwd_compiler, bwd_compiler)
        res = aot_custom(x_clone)
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_multiple_subgraphs(self, dtype, device):
        # Checks that rng state is maintained when there are multiple aot traced
        # graphs.
        shape = (16, 16)

        class CustomOp1(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                a = torch.rand_like(x) * x
                a = torch.rand_like(x) * a
                return a

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * torch.rand_like(grad_out) * torch.cos(x)

        class CustomOp2(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                a = torch.rand_like(x) * x
                return a

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * torch.rand_like(grad_out) * torch.rand_like(x)

        custom_op1 = CustomOp1.apply
        custom_op2 = CustomOp2.apply

        def fn(x):
            a = custom_op1(x)
            b = a.sin()
            return custom_op2(b)

        fwd_compiler = functools.partial(count_philox_rand, freq=2)
        bwd_compiler = functools.partial(count_philox_rand, freq=1)
        aot_custom_op1 = aot_function(custom_op1, fwd_compiler, bwd_compiler)
        fwd_compiler = functools.partial(count_philox_rand, freq=1)
        bwd_compiler = functools.partial(count_philox_rand, freq=2)
        aot_custom_op2 = aot_function(custom_op2, fwd_compiler, bwd_compiler)

        def aot_fn(x):
            a = aot_custom_op1(x)
            b = a.sin()
            return aot_custom_op2(b)

        for seed in range(10):
            torch.cuda.manual_seed(seed)
            x = torch.rand(*shape, device=device, dtype=dtype, requires_grad=True)
            x_clone = x.detach().clone().requires_grad_(True)

            torch.cuda.manual_seed(seed)
            ref = fn(x)
            ref.sum().backward()

            torch.cuda.manual_seed(seed)
            res = aot_fn(x_clone)
            res.sum().backward()

            self.assertEqual(ref, res)
            self.assertEqual(x.grad, x_clone.grad)

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_set_get_rng_state(self, dtype, device):
        def fn(x):
            a = torch.rand_like(x) * x
            state = torch.cuda.get_rng_state()
            a = torch.rand_like(x) * a
            torch.cuda.set_rng_state(state)
            a = torch.rand_like(x) * a
            return a

        x = torch.rand(10, device=device, dtype=dtype)

        for seed in range(10):
            torch.cuda.manual_seed(seed)
            ref = fn(x)

            torch.cuda.manual_seed(seed)
            fwd_compiler = functools.partial(count_philox_rand, freq=3)
            aot_fn = aot_function(fn, fwd_compiler)
            res = aot_fn(x)

            self.assertEqual(ref, res)

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_min_cut_partitioner(self, dtype, device):
        # Checks that the calling convention is maintained
        shape = (16, 16)

        def fn(x):
            a = torch.rand_like(x) * x
            a = torch.rand_like(x) * a
            a = torch.sin(a)
            a = torch.sin(a)
            a = torch.sin(a)
            return a

        x = torch.rand(*shape, device=device, dtype=dtype, requires_grad=True)

        x_clone = x.detach().clone().requires_grad_(True)

        torch.cuda.manual_seed(123)
        ref = fn(x)
        ref.sum().backward()

        torch.cuda.manual_seed(123)
        fwd_compiler = functools.partial(count_philox_rand, freq=2)
        bwd_compiler = functools.partial(count_philox_rand, freq=0)
        aot_custom = aot_function(
            fn,
            fwd_compiler,
            bwd_compiler,
            partition_fn=min_cut_rematerialization_partition,
        )
        # aot_custom = aot_function(fn, fwd_compiler, bwd_compiler)
        res = aot_custom(x_clone)
        res.sum().backward()

        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

    # TODO - Dropout needs more work because of offset calculation
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    @dtypes(torch.float32)
    def test_checkpoint(self, dtype, device):
        def g(x, y):
            return torch.nn.functional.dropout(x, 0.6)

        def fn(x, y):
            return torch.utils.checkpoint.checkpoint(g, x, y, use_reentrant=False)

        # x = torch.rand(2, 2, device="cuda", requires_grad=True)
        x = torch.ones(2, 2, device="cuda", requires_grad=True)
        y = torch.rand(2, 2, device="cuda", requires_grad=True)
        torch.cuda.manual_seed(123)
        fn(x, y)

        # With checkpointing we should recompute dropout in bwd, and philox_rand is passed from fwd
        fwd_compiler = functools.partial(count_philox_rand, freq=1)
        bwd_compiler = functools.partial(count_philox_rand, freq=0)
        aot_fn = aot_function(fn, fwd_compiler, bwd_compiler)
        # We can't check accuracy here because rand_like generated different rand numbers than dropout
        res = aot_fn(x, y)
        res.sum().backward()

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_dropout_decomp(self, dtype, device):
        def fn(x):
            return torch.nn.functional.dropout(x, 0.6) * x

        x = torch.rand(10, device=device, dtype=dtype)

        # Ensure the decomp is happening
        aot_fn = aot_function(fn, functools.partial(count_philox_rand, freq=1))
        # We can't check accuracy here because rand_like generated different rand numbers than dropout
        aot_fn(x)

    @dtypes(torch.float32)
    def test_checkpoint_with_unused_rng_in_backward(self, dtype, device):
        # Test that RNG ops in checkpointed regions that are not needed for
        # backward computation don't cause KeyError in functionalize_rng_ops.
        #
        # This reproduces a bug where rand is used in an additive way:
        #   rand = torch.rand(...)
        #   result = x + rand * scale
        #
        # The gradient of addition doesn't depend on the VALUE of rand,
        # only on its shape. So backward doesn't need to recompute rand,
        # and it gets eliminated from the backward graph by DCE.
        # But functionalize_rng_ops was assuming all recomputable RNG ops
        # exist in both forward and backward graphs.

        def g(x):
            # rand used additively - NOT needed in backward
            # (gradient of add doesn't depend on the value)
            # This pattern matches real-world jitter/noise augmentation
            noise = torch.rand(x.shape[0], 1, device=x.device, dtype=x.dtype)
            x = x + noise * 1.0
            return x

        def fn(x):
            return torch.utils.checkpoint.checkpoint(g, x, use_reentrant=False)

        x = torch.ones(2, 4, device=device, dtype=dtype, requires_grad=True)
        x_clone = x.detach().clone().requires_grad_(True)

        # Use torch.compile to trigger the same code path as the original error
        ref_fn = torch.compile(g, backend="aot_eager")
        torch.manual_seed(123)
        ref = ref_fn(x_clone)
        ref.sum().backward()

        torch.manual_seed(123)
        compiled_fn = torch.compile(fn, backend="aot_eager")
        res = compiled_fn(x)
        # This should not raise KeyError: 'rand' in functionalize_rng_ops
        res.sum().backward()

        # check results match the non-checkpoint case
        self.assertEqual(ref, res)
        self.assertEqual(x.grad, x_clone.grad)

    @dtypes(torch.float32)
    @parametrize(
        "backend", ["aot_eager", subtest("inductor", decorators=[requires_triton()])]
    )
    @parametrize("op", ["randperm", "multinomial", "randn"])
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    @patch.object(torch._inductor.config, "fallback_random", True)
    def test_unfunctionalized_rng_op_matches_eager(self, dtype, device, op, backend):
        # These ops have no philox decomposition and draw from the live generator,
        # so the compiled calls must advance it exactly like eager. fallback_random
        # makes Inductor call aten.randn rather than its own kernel.
        fn = {
            "randperm": lambda x: torch.randperm(x.numel(), device=x.device),
            "multinomial": lambda x: torch.multinomial(x, x.numel()),
            "randn": lambda x: torch.randn(x.shape, device=x.device),
        }[op]
        x = torch.ones(64, device=device, dtype=dtype)

        torch.cuda.manual_seed(123)
        ref = [fn(x) for _ in range(4)]
        ref_state = torch.cuda.get_rng_state()
        self.assertNotEqual(ref[0], ref[1])

        torch._dynamo.reset()
        opt_fn = torch.compile(fn, backend=backend)
        for _ in range(2):
            torch.cuda.manual_seed(123)
            self.assertEqual(ref, [opt_fn(x) for _ in range(4)])
            self.assertEqual(ref_state, torch.cuda.get_rng_state())

    @dtypes(torch.float32)
    @parametrize(
        "backend", ["aot_eager", subtest("inductor", decorators=[requires_triton()])]
    )
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_randn_reseed_reproduces_advancing_sequence(self, dtype, device, backend):
        # Inductor draws the seeds for its randn kernel from the live generator.
        def fn(x):
            return torch.randn(x.shape, device=x.device, dtype=x.dtype)

        x = torch.empty(16, device=device, dtype=dtype)
        torch._dynamo.reset()
        opt_fn = torch.compile(fn, backend=backend)
        runs = []
        for _ in range(2):
            torch.cuda.manual_seed(0)
            runs.append([opt_fn(x) for _ in range(3)])

        self.assertEqual(runs[0], runs[1])
        self.assertNotEqual(runs[0][0], runs[0][1])
        self.assertNotEqual(runs[0][1], runs[0][2])

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_mixed_functionalized_and_unfunctionalized_rng_ops(self, dtype, device):
        def fn(x):
            return torch.rand_like(x), torch.randperm(1024, device=x.device)

        x = torch.rand(4, device=device, dtype=dtype)

        torch.cuda.manual_seed(0)
        ref = torch.rand_like(x)
        rand_offset = torch.cuda._get_rng_state_offset()
        torch.cuda.manual_seed(0)
        torch.randperm(1024, device=device)
        randperm_offset = torch.cuda._get_rng_state_offset()

        aot_fn = aot_function(fn, functools.partial(count_philox_rand, freq=1))
        torch.cuda.manual_seed(0)
        res, _ = aot_fn(x)

        self.assertEqual(ref, res)
        # The next call must start past everything either op drew in this one.
        offset = torch.cuda._get_rng_state_offset()
        self.assertGreaterEqual(offset, rand_offset)
        self.assertGreaterEqual(offset, randperm_offset)

    @dtypes(torch.float32)
    @parametrize(
        "backend", ["aot_eager", subtest("inductor", decorators=[requires_triton()])]
    )
    @parametrize(
        "partitioner_config",
        [
            subtest({"activation_memory_budget": 0.0}, name="budget_0"),
            subtest({"activation_memory_budget": 0.5}, name="budget_half"),
            subtest({"aggressive_recomputation": True}, name="aggressive"),
        ],
    )
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    @patch.object(torch._inductor.config, "fallback_random", True)
    def test_unfunctionalized_rng_op_grad_uses_forward_noise(
        self, dtype, device, backend, partitioner_config
    ):
        # randn has no philox decomposition, so a copy recomputed in the backward
        # would draw new noise.
        def fn(x):
            return (x.sin() * torch.randn(x.shape, device=x.device, dtype=x.dtype)).sum()

        x = torch.linspace(0, 1, 1024, device=device, dtype=dtype, requires_grad=True)
        torch._dynamo.reset()
        state = torch.cuda.get_rng_state()
        with torch._functorch.config.patch(partitioner_config):
            torch.compile(fn, backend=backend)(x).backward()
        torch.cuda.set_rng_state(state)
        noise = torch.randn(x.shape, device=device, dtype=dtype)
        self.assertEqual(x.grad, x.detach().cos() * noise)

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_unfunctionalized_rng_op_in_backward(self, dtype, device):
        class Shuffle(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad_out):
                # Reading grad_out keeps the op in the backward graph.
                idx = torch.multinomial(grad_out.abs() + 1, grad_out.numel())
                return grad_out[idx]

        weight = torch.arange(64, device=device, dtype=dtype)

        def grads(fn):
            torch.cuda.manual_seed(0)
            out = []
            for _ in range(3):
                x = torch.ones(64, device=device, dtype=dtype, requires_grad=True)
                (fn(x) * weight).sum().backward()
                out.append(x.grad)
            return out

        ref = grads(Shuffle.apply)
        self.assertNotEqual(ref[0], ref[1])
        self.assertEqual(ref, grads(aot_function(Shuffle.apply, nop)))


instantiate_device_type_tests(TestFunctionalizationRngOps, globals(), only_for="cuda")


class NegativeTest(TestCase):
    hw_classification = HardwareClassification.CPU

    @dtypes(torch.float32)
    @patch.object(torch._functorch.config, "functionalize_rng_ops", True)
    def test_on_cpu(self, dtype, device):
        def fn(x):
            a = torch.rand_like(x) * x
            a = torch.rand_like(x) * a
            return a

        x = torch.rand(10, device=device, dtype=dtype)

        aot_fn = aot_function(fn, nop)
        with self.assertRaises(RuntimeError):
            aot_fn(x)


instantiate_device_type_tests(NegativeTest, globals(), only_for="cpu")

if __name__ == "__main__":
    run_tests()
