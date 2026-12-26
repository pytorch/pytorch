# Owner(s): ["module: unknown"]


import threading

import torch
from torch.amp.autocast_mode import _get_autocast_dtypes
from torch.testing._internal.autocast_test_lists import (
    AutocastCPUTestLists,
    TestAutocast,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
    skipCPUIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
)
from torch.utils._python_dispatch import TorchDispatchMode


class TestAutocastCPU(TestAutocast):
    hw_classification = HardwareClassification.CPU

    def setUp(self):
        super().setUp()
        self.autocast_lists = AutocastCPUTestLists(torch.device("cpu"))

    def tearDown(self):
        del self.autocast_lists
        super().tearDown()

    @skipIfTorchDynamo()
    def test_autocast_torch_expect_builtin_promote(self):
        for (
            op,
            args1,
            args2,
            out_type,
        ) in self.autocast_lists.torch_expect_builtin_promote:
            self._run_autocast_outofplace(
                op, args1, torch.float32, device="cpu", out_type=out_type
            )
            self._run_autocast_outofplace(
                op,
                args2,
                torch.float32,
                device="cpu",
                out_type=out_type,
                amp_dtype=torch.float16,
            )

    @skipIfTorchDynamo()
    def test_autocast_methods_expect_builtin_promote(self):
        for (
            op,
            args1,
            args2,
            out_type,
        ) in self.autocast_lists.methods_expect_builtin_promote:
            self._run_autocast_outofplace(
                op, args1, torch.float32, device="cpu", module=None, out_type=out_type
            )
            self._run_autocast_outofplace(
                op,
                args2,
                torch.float32,
                device="cpu",
                module=None,
                out_type=out_type,
                amp_dtype=torch.float16,
            )

    @skipIfTorchDynamo()
    def test_autocast_torch_16(self):
        for op_with_args in self.autocast_lists.torch_16:
            op, args, maybe_kwargs = self.args_maybe_kwargs(op_with_args)
            self._run_autocast_outofplace(
                op, args, torch.bfloat16, device="cpu", add_kwargs=maybe_kwargs
            )
            self._run_autocast_outofplace(
                op,
                args,
                torch.float16,
                device="cpu",
                add_kwargs=maybe_kwargs,
                amp_dtype=torch.float16,
            )

    @skipIfTorchDynamo()
    def test_autocast_nn_16(self):
        for op_with_args in self.autocast_lists.nn_16:
            op, args, maybe_kwargs = self.args_maybe_kwargs(op_with_args)
            self._run_autocast_outofplace(
                op,
                args,
                torch.bfloat16,
                device="cpu",
                module=torch._C._nn,
                add_kwargs=maybe_kwargs,
            )
            self._run_autocast_outofplace(
                op,
                args,
                torch.float16,
                device="cpu",
                module=torch._C._nn,
                add_kwargs=maybe_kwargs,
                amp_dtype=torch.float16,
            )

    @skipIfTorchDynamo()
    def test_autocast_torch_fp32(self):
        for op_with_args in self.autocast_lists.torch_fp32:
            op, args, maybe_kwargs = self.args_maybe_kwargs(op_with_args)
            self._run_autocast_outofplace(
                op, args, torch.float32, device="cpu", add_kwargs=maybe_kwargs
            )
            self._run_autocast_outofplace(
                op,
                args,
                torch.float32,
                device="cpu",
                add_kwargs=maybe_kwargs,
                amp_dtype=torch.float16,
            )

    @skipIfTorchDynamo()
    def test_autocast_nn_fp32(self):
        for op_with_args in self.autocast_lists.nn_fp32:
            op, args, maybe_kwargs = self.args_maybe_kwargs(op_with_args)
            self._run_autocast_outofplace(
                op,
                args,
                torch.float32,
                device="cpu",
                module=torch._C._nn,
                add_kwargs=maybe_kwargs,
            )
            self._run_autocast_outofplace(
                op,
                args,
                torch.float32,
                device="cpu",
                module=torch._C._nn,
                add_kwargs=maybe_kwargs,
                amp_dtype=torch.float16,
            )

    @skipIfTorchDynamo()
    def test_autocast_torch_need_autocast_promote(self):
        for op, args1, args2 in self.autocast_lists.torch_need_autocast_promote:
            self._run_autocast_outofplace(op, args1, torch.float32, device="cpu")
            self._run_autocast_outofplace(
                op, args2, torch.float32, device="cpu", amp_dtype=torch.float16
            )

    def test_autocast_disabled_with_fp32_dtype(self):
        with torch.autocast(device_type="cpu", dtype=torch.float32, enabled=False):
            _ = torch.ones(10)

    def test_generic_autocast(self):
        for op_with_args in self.autocast_lists.torch_16:
            op, args, maybe_kwargs = self.args_maybe_kwargs(op_with_args)
            with torch.amp.autocast(device_type="cpu"):
                generic_autocast_output = getattr(torch, op)(*args, **maybe_kwargs)
            with torch.amp.autocast(device_type="cpu"):
                cpu_autocast_output = getattr(torch, op)(*args, **maybe_kwargs)
            self.assertEqual(generic_autocast_output, cpu_autocast_output)

    def test_cpu_autocast_deprecated_warning(self):
        with self.assertWarnsRegex(
            FutureWarning,
            r"`torch.cpu.amp.autocast\(args...\)` is deprecated. Please use `torch.amp.autocast\('cpu', args...\)` instead.",
        ):
            with torch.cpu.amp.autocast():
                _ = torch.ones(10)


class CustomLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_t):
        ctx.save_for_backward(x, w_t)
        return torch.nn.functional.linear(x, w_t)

    @staticmethod
    def backward(ctx, grad_output):
        x, w_t = ctx.saved_tensors
        with torch.autocast(device_type=x.device.type):
            dL_dX = torch.matmul(grad_output, w_t)
            dL_dW = torch.matmul(x.transpose(0, 1), grad_output).transpose(0, 1)
        return dL_dX, dL_dW


class WeightDTypeCastCounterMode(TorchDispatchMode):
    def __init__(self, weight):
        super().__init__()
        self.dtype_cast_counter = 0
        self.weight = weight

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            func is torch.ops.aten._to_copy.default
            and args[0] is self.weight
            and kwargs["dtype"] is torch.float16
        ):
            self.dtype_cast_counter += 1
        return func(*args, **kwargs)

    def __enter__(self):
        self.old_clear_cache = torch.clear_autocast_cache
        torch.clear_autocast_cache = lambda: None
        return super().__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        torch.clear_autocast_cache = self.old_clear_cache
        return super().__exit__(exc_type, exc_val, exc_tb)


class TestAutocastDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @onlyAccelerator
    def test_cast_cache_is_global(self, device):
        """
        Verifies that the autocast cache is global. This is done by
        mocking out cache clearing at the end of the forward pass,
        running forward+backward with an explicit call to autocast in the
        backward, and verifying that the weight only get cast to float16 once.
        """

        data = torch.randn(2, 3).to(device)
        weight = torch.nn.Parameter(torch.randn(4, 3).to(device))

        with WeightDTypeCastCounterMode(weight) as mode:
            with torch.autocast(device_type=device):
                output = CustomLinear.apply(data, weight)
                s = output.sum()
            s.backward()

        self.assertEqual(mode.dtype_cast_counter, 1)

    @onlyAccelerator
    def test_cache_disabled(self, device):
        data = torch.randn(2, 3).to(device)
        weight = torch.nn.Parameter(torch.randn(4, 3).to(device))

        try:
            torch._C._set_cached_tensors_enabled(True)
            torch._C._add_cached_tensor(weight)

            with WeightDTypeCastCounterMode(weight) as mode:
                with torch.autocast(device_type=device):
                    output = CustomLinear.apply(data, weight)
                    s = output.sum()
                s.backward()

            # we should not have cached the conversion of the weight
            self.assertEqual(mode.dtype_cast_counter, 2)

        finally:
            torch._C._set_cached_tensors_enabled(False)

    def test_autocast_dtype_in_backward(self, device):
        device_type = torch.device(device).type
        original = _get_autocast_dtypes()
        dtype = original[device_type]
        other = torch.float16 if dtype == torch.bfloat16 else torch.bfloat16
        expected = {**original, device_type: other}
        seen = []

        def record_dtypes(grad):
            seen.append(_get_autocast_dtypes())
            # The engine must undo changes made by the hook.
            torch.set_autocast_dtype(device_type, dtype)

        x = torch.ones((), device=device, requires_grad=True)
        x.register_hook(record_dtypes)
        # The dtype is part of TLS even when casting is disabled.
        with torch.autocast(device_type, dtype=other, enabled=False):
            x.square().backward()
            self.assertEqual(_get_autocast_dtypes(), expected)
            with torch.autocast(device_type, dtype=dtype):
                x.square().backward()
            x.square().backward()
        self.assertEqual(seen, [expected, original, expected])
        self.assertEqual(_get_autocast_dtypes(), original)

    # index_put under AMP follows a cast policy called "promote",
    # https://github.com/pytorch/pytorch/blob/4fcd15a667df5b80e81db6563d8d3123a0cbd051/aten/src/ATen/autocast_mode.h#L205-L230
    # That means:
    #   (1) double precision is ignored,
    #   (2) if any argument is float, then all arguments are promoted to float,
    #   (3) if all arguments are of lower precision dtype, then all dtypes must be equal to the same amp autocast dtype.
    # Since AMP autocast dtype is thread-local, it is not preserved across thread boundaries during autograd execution,
    # and due to the multi-threaded nature of the autograd, the forward pass is being run in bfloat16, while the backward
    # pass defaults to float16. The dtype mismatch leads to the error in the policy, as the criteria (3) is not satisfied.
    # For more info see https://github.com/pytorch/pytorch/issues/132715.
    @onlyAccelerator
    def test_autocast_prioritize(self, device):
        dtype = torch.bfloat16

        with torch.autocast(device_type=device, enabled=True, dtype=dtype):
            t = torch.randn([3, 4, 5], dtype=dtype, device=device, requires_grad=True)
            index = torch.randint(
                low=0, high=3, size=[3, 4, 5], dtype=torch.int64, device=device
            )
            val = torch.randn(1, dtype=dtype, device=device)

            res = torch.index_put(t, [index], val)

            loss = res.mean()
            loss.backward()

    @skipCPUIf(
        not torch.backends.mkldnn.is_available()
        or not torch.ops.mkldnn._is_mkldnn_bf16_supported(),
        "need MKLDNN with bfloat16 support",
    )
    def test_autocast_rnn(self, device):
        x = torch.randn(1, 2, 1, device=device)
        hx = torch.randn(2, 2, 1, device=device)
        cx = torch.randn(2, 2, 1, device=device)

        m = torch.nn.LSTM(1, 1, 2, device=device).to(torch.bfloat16)

        # Raise ValueError when autocast is not enabled
        with self.assertRaisesRegex(
            ValueError, r"RNN input dtype .* does not match weight dtype"
        ):
            m(x, (hx, cx))

        # Should be able to run the below case with autocast
        with torch.amp.autocast(device_type=device):
            m(x, (hx, cx))


class TestAutocastMPS(TestCase):
    hw_classification = HardwareClassification.MPS

    def test_mps_autocast_error_message(self, device):
        with self.assertWarnsRegex(
            UserWarning,
            "MPS Autocast only supports dtypes of torch.bfloat16, torch.float16 currently.",
        ):
            with torch.autocast(device_type="mps", dtype=torch.float32):
                _ = torch.ones(10)

    def test_mps_autocast_bfloat16_supported(self, device):
        with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
            x = torch.randn(2, 3, device=device)
            y = torch.randn(3, 3, device=device)
            result = torch.mm(x, y)
            self.assertEqual(result.dtype, torch.bfloat16)


class TestTorchAutocast(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_autocast_fast_dtype(self):
        gpu_fast_dtype = torch.get_autocast_dtype(device_type="cuda")
        cpu_fast_dtype = torch.get_autocast_dtype(device_type="cpu")
        self.assertEqual(gpu_fast_dtype, torch.half)
        self.assertEqual(cpu_fast_dtype, torch.bfloat16)

    def test_invalid_device(self):
        dev = "not a real device"
        msg = f"Invalid device string: '{dev}'"
        with self.assertRaisesRegex(RuntimeError, msg):
            with torch.autocast(device_type=dev):
                _ = torch.tensor(1)
        with self.assertRaisesRegex(RuntimeError, msg):
            if not torch.amp.is_autocast_available(device_type=dev):
                raise AssertionError(f"autocast should be available for {dev}")

    def test_non_string_device(self):
        """Test that `autocast` throws a ValueError when provided a `torch.device` object for `device_type` instead of a string"""
        dev = torch.device("cpu")
        msg = f"Expected `device_type` of type `str`, got: `{type(dev)}`"
        with self.assertRaisesRegex(expected_exception=ValueError, expected_regex=msg):
            torch.autocast(device_type=dev)

    def test_autocast_called_with_non_callable(self):
        """Test that autocast gives a clear error when misused as a function wrapper"""
        x = torch.randn(2, 3)
        msg = r"autocast\(\)\(func\) requires a callable, but got Tensor"
        with self.assertRaisesRegex(TypeError, msg):
            torch.autocast(device_type="cpu")(x)

    def _assert_cpu_autocast_state(self, enabled, dtype, cache_enabled):
        self.assertEqual(torch.is_autocast_enabled("cpu"), enabled)
        self.assertEqual(torch.get_autocast_dtype("cpu"), dtype)
        self.assertEqual(torch.is_autocast_cache_enabled(), cache_enabled)

    def test_autocast_decorator_recursive_restores_state(self):
        # Nested calls reuse the decorator; each must restore the outer state.
        # Regression for https://github.com/pytorch/pytorch/issues/202706
        outer_enabled = torch.is_autocast_enabled("cpu")
        outer_dtype = torch.get_autocast_dtype("cpu")
        outer_cache = torch.is_autocast_cache_enabled()

        @torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)
        def f(n):
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertEqual(torch.get_autocast_dtype("cpu"), torch.bfloat16)
            self.assertFalse(torch.is_autocast_cache_enabled())
            if n > 0:
                f(n - 1)
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertEqual(torch.get_autocast_dtype("cpu"), torch.bfloat16)
            self.assertFalse(torch.is_autocast_cache_enabled())

        self._assert_cpu_autocast_state(outer_enabled, outer_dtype, outer_cache)
        f(2)
        self._assert_cpu_autocast_state(outer_enabled, outer_dtype, outer_cache)

        with torch.autocast(
            "cpu", dtype=torch.float16, enabled=True, cache_enabled=True
        ):
            self._assert_cpu_autocast_state(True, torch.float16, True)
            f(1)
            self._assert_cpu_autocast_state(True, torch.float16, True)

        self._assert_cpu_autocast_state(outer_enabled, outer_dtype, outer_cache)

    def test_autocast_decorator_exception_restores_state(self):
        outer_enabled = torch.is_autocast_enabled("cpu")
        outer_dtype = torch.get_autocast_dtype("cpu")
        outer_cache = torch.is_autocast_cache_enabled()

        @torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)
        def boom(fail_inner):
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            if fail_inner:
                boom(False)
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            boom(False)
        self._assert_cpu_autocast_state(outer_enabled, outer_dtype, outer_cache)

        with self.assertRaisesRegex(RuntimeError, "boom"):
            boom(True)
        self._assert_cpu_autocast_state(outer_enabled, outer_dtype, outer_cache)

        with torch.autocast("cpu", dtype=torch.float16, cache_enabled=True):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                boom(True)
            self._assert_cpu_autocast_state(True, torch.float16, True)

        self._assert_cpu_autocast_state(outer_enabled, outer_dtype, outer_cache)

    def test_autocast_decorator_overlapping_threads_restores_state(self):
        # Same decorated function entered from two threads with different prior
        # autocast states; each thread must restore its own entry state.
        barrier = threading.Barrier(2)
        errors = []

        @torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)
        def decorated():
            barrier.wait()
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertEqual(torch.get_autocast_dtype("cpu"), torch.bfloat16)
            self.assertFalse(torch.is_autocast_cache_enabled())
            barrier.wait()

        def worker(prior_enabled, prior_dtype, prior_cache):
            try:
                with torch.autocast(
                    "cpu",
                    dtype=prior_dtype,
                    enabled=prior_enabled,
                    cache_enabled=prior_cache,
                ):
                    self._assert_cpu_autocast_state(
                        prior_enabled, prior_dtype, prior_cache
                    )
                    decorated()
                    self._assert_cpu_autocast_state(
                        prior_enabled, prior_dtype, prior_cache
                    )
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=worker, args=(True, torch.float16, True))
        t2 = threading.Thread(target=worker, args=(False, torch.bfloat16, True))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(errors, [])


class TestTorchAutocastDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_autocast_nograd_caching_issue_158232(self, device):
        dtype = torch.get_autocast_dtype(device_type=device)
        model = torch.nn.Linear(2, 2).to(device)
        inp = torch.randn(8, 2, device=device)

        with torch.autocast(device, dtype=dtype, enabled=True):
            # First forward pass in no_grad context (e.g., shape inference)
            with torch.no_grad():
                out1 = model(inp)
                self.assertFalse(
                    out1.requires_grad, "Output in no_grad should not require grad"
                )

            # Second forward pass with gradients enabled (e.g., training)
            out2 = model(inp)
            self.assertTrue(
                out2.requires_grad,
                "Output should require gradients after exiting no_grad",
            )
            self.assertIsNotNone(
                out2.grad_fn, "Output should have grad_fn after exiting no_grad"
            )

            # Backward pass should work
            loss = out2.mean()
            loss.backward()

        # Verify gradients were computed
        self.assertIsNotNone(model.weight.grad)
        self.assertIsNotNone(model.bias.grad)

    def test_autocast_inference_mode_interaction(self, device):
        dtype = torch.get_autocast_dtype(device_type=device)
        model = torch.nn.Linear(2, 2).to(device)
        inp = torch.randn(8, 2, device=device)

        # Test 1: inference_mode inside autocast
        with torch.autocast(device, dtype=dtype, enabled=True):
            torch.clear_autocast_cache()
            with torch.inference_mode():
                out1 = model(inp)
                self.assertFalse(out1.requires_grad)
                self.assertEqual(out1.dtype, dtype)

            # After exiting inference_mode, gradients should work
            out2 = model(inp)
            self.assertTrue(out2.requires_grad)
            out2.mean().backward()

        # Test 2: autocast inside inference_mode
        with torch.inference_mode():
            with torch.autocast(device, dtype=dtype, enabled=True):
                out = model(inp)
                self.assertFalse(out.requires_grad)
                self.assertEqual(out.dtype, dtype)

    def test_autocast_caching_still_works_with_gradients(self, device):
        dtype = torch.get_autocast_dtype(device_type=device)
        model = torch.nn.Linear(2, 2).to(device)
        inp = torch.randn(8, 2, device=device)

        with torch.autocast(device, dtype=dtype, enabled=True):
            # Multiple forward passes with gradients enabled
            out1 = model(inp)
            out2 = model(inp)
            out3 = model(inp)

            # All should have gradients
            self.assertTrue(out1.requires_grad)
            self.assertTrue(out2.requires_grad)
            self.assertTrue(out3.requires_grad)

            # All should have grad_fn
            self.assertIsNotNone(out1.grad_fn)
            self.assertIsNotNone(out2.grad_fn)
            self.assertIsNotNone(out3.grad_fn)

            # Backward should work on all
            out1.mean().backward(retain_graph=True)
            out2.mean().backward(retain_graph=True)
            out3.mean().backward()

    def test_autocast_mixed_grad_contexts(self, device):
        dtype = torch.get_autocast_dtype(device_type=device)
        model = torch.nn.Linear(2, 2).to(device)
        inp = torch.randn(8, 2, device=device)

        with torch.autocast(device, dtype=dtype, enabled=True):
            # Pass 1: no_grad
            with torch.no_grad():
                out1 = model(inp)
                self.assertFalse(out1.requires_grad)

            # Pass 2: gradients enabled
            out2 = model(inp)
            self.assertTrue(out2.requires_grad)

            # Pass 3: no_grad again
            with torch.no_grad():
                out3 = model(inp)
                self.assertFalse(out3.requires_grad)

            # Pass 4: gradients enabled again
            out4 = model(inp)
            self.assertTrue(out4.requires_grad)

            # Backward on gradient-enabled outputs
            (out2.mean() + out4.mean()).backward()


instantiate_device_type_tests(
    TestAutocastDevice, globals(), allow_mps=True, allow_xpu=True
)
instantiate_device_type_tests(
    TestAutocastMPS, globals(), only_for="mps", allow_mps=True
)
instantiate_device_type_tests(TestTorchAutocastDevice, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
