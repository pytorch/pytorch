# Owner(s): ["module: cuda"]

import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.testing._internal.common_cuda import (
    _get_torch_rocm_version,
    TEST_CUDA,
    TEST_MULTIGPU,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    NoTest,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TEST_NUMPY,
    TEST_WITH_ROCM,
    TestCase,
)


# NOTE: this needs to be run in a brand new process

if not TEST_CUDA:
    print("CUDA not available, skipping tests", file=sys.stderr)
    TestCase = NoTest


@instantiate_parametrized_tests
@torch.testing._internal.common_utils.markDynamoStrictTest
class TestCudaPrimaryCtx(TestCase):
    CTX_ALREADY_CREATED_ERR_MSG = (
        "Tests defined in test_cuda_primary_ctx.py must be run in a process "
        "where CUDA contexts are never created. Use either run_test.py or add "
        "--subprocess to run each test in a different subprocess."
    )

    def setUp(self):
        super().setUp()
        for device in range(torch.cuda.device_count()):
            # Ensure context has not been created beforehand
            self.assertFalse(
                torch._C._cuda_hasPrimaryContext(device),
                TestCudaPrimaryCtx.CTX_ALREADY_CREATED_ERR_MSG,
            )

    def test_cpu_optimizer_step_does_not_create_cuda_context(self):
        # Use a fresh interpreter to test the guard before CUDA is initialized.
        test_script = """
import torch

param = torch.nn.Parameter(torch.rand(1, device="cpu"))
optimizer = torch.optim.Adam([param])
param.sum().backward()
optimizer.step()
if torch._C._cuda_hasPrimaryContext(0):
    raise AssertionError("CPU optimizer step created a CUDA context")
"""
        proc = subprocess.run(
            [sys.executable, "-c", test_script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_set_device_0(self):
        # In CUDA 12 the behavior of cudaSetDevice has changed. It eagerly creates context on target.
        # The behavior of `torch.cuda.set_device(0)` should also create context on the device 0.
        # Initially, we should not have any context on device 0.
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        torch.cuda.set_device(0)
        if TEST_WITH_ROCM and _get_torch_rocm_version() < (7, 14):
            # hipSetDevice was lazy through ROCm 7.2: the primary context
            # appears on first real use, not on set_device. Probed lazy on 7.2
            # and eager on 7.14; if a version in between proves eager, lower
            # this threshold.
            self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
            torch.empty(1, device="cuda:0")
            self.assertTrue(torch._C._cuda_hasPrimaryContext(0))
        else:
            # Now after the device was set, the context should present in
            # CUDA 12, and in ROCm 7.14+ which matches the eager behavior.
            self.assertTrue(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(
        torch.version.cuda is None or int(torch.version.cuda.split(".")[0]) < 12,
        "requires CUDA 12 or newer",
    )
    def test_exchange_current_device_initializes_context(self):
        device = torch.cuda.current_device()
        self.assertFalse(torch._C._cuda_hasPrimaryContext(device))
        self.assertEqual(torch.cuda._exchange_device(device), device)
        self.assertEqual(torch.cuda.current_device(), device)
        self.assertTrue(torch._C._cuda_hasPrimaryContext(device))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_stream_context_does_not_initialize_previous_device(self):
        stream = torch.Stream(device="cuda:1")
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

        def use_stream():
            self.assertEqual(torch.cuda.current_device(), 0)
            with stream:
                self.assertEqual(torch.cuda.current_device(), 1)
            self.assertEqual(torch.cuda.current_device(), 0)

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(use_stream).result()

        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_str_repr(self):
        x = torch.randn(1, device="cuda:1")

        # We should have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        str(x)
        repr(x)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_copy(self):
        x = torch.randn(1, device="cuda:1")

        # We should have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        y = torch.randn(1, device="cpu")
        y.copy_(x)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_pin_memory(self):
        x = torch.randn(1, device="cuda:1")

        # We should have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        self.assertFalse(x.is_pinned())

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = torch.randn(3, device="cpu").pin_memory()

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        self.assertTrue(x.is_pinned())

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = torch.randn(3, device="cpu", pin_memory=True)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = torch.zeros(3, device="cpu", pin_memory=True)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = torch.empty(3, device="cpu", pin_memory=True)

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        x = x.pin_memory()

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @parametrize("stream_fn", [torch.cuda.current_stream, torch.cuda.default_stream])
    def test_stream_lookup(self, stream_fn):
        # Global stream initialization queries priorities on the current device.
        torch.cuda.current_stream()
        stream = stream_fn(1)
        self.assertEqual(stream.device, torch.device("cuda:1"))
        self.assertFalse(torch.accelerator.current_stream(1).is_capturing())
        self.assertTrue(torch._C._cuda_hasPrimaryContext(0))
        self.assertFalse(torch._C._cuda_hasPrimaryContext(1))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @unittest.skipIf(TEST_WITH_ROCM, "deferred device switching is CUDA-only")
    def test_stream_priority_range(self):
        torch.empty(1, device="cuda:1")

        def worker():
            self.assertEqual(torch.cuda.current_device(), 0)
            priorities = torch.cuda.Stream.priority_range()
            self.assertEqual(torch.cuda.current_device(), 0)
            return priorities

        with ThreadPoolExecutor(max_workers=1) as pool:
            low, high = pool.submit(worker).result()
        self.assertLessEqual(high, low)
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @unittest.skipIf(TEST_WITH_ROCM, "deferred device switching is CUDA-only")
    @parametrize("stream_api", ["generic", "cuda"])
    @parametrize("raise_error", [False, True])
    def test_stream_context_on_new_thread(self, stream_api, raise_error):
        stream_type = torch.Stream if stream_api == "generic" else torch.cuda.Stream
        stream = stream_type(device=torch.device("cuda:1"))

        def worker():
            self.assertEqual(torch.cuda.current_device(), 0)
            previous_stream = torch.accelerator.current_stream(1)
            context = stream if stream_api == "generic" else torch.cuda.stream(stream)
            try:
                with context:
                    self.assertEqual(torch.cuda.current_device(), 1)
                    self.assertEqual(
                        torch.accelerator.current_stream().stream_id, stream.stream_id
                    )
                    if raise_error:
                        raise RuntimeError("staging failed")
            finally:
                self.assertEqual(torch.cuda.current_device(), 0)
                self.assertEqual(torch.accelerator.current_stream(1), previous_stream)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(worker)
            if raise_error:
                with self.assertRaisesRegex(RuntimeError, "staging failed"):
                    future.result()
            else:
                future.result()
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @skipIfTorchDynamo("tests TorchScript device restoration")
    def test_jit_synchronize(self):
        torch.empty(1, device="cuda:1")
        torch.ops.cuda.synchronize(1)
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @unittest.skipIf(TEST_WITH_ROCM or not TEST_NUMPY, "requires CUDA and NumPy")
    def test_cuda_array_interface_on_new_thread(self):
        x = torch.empty(1, device="cuda:1")

        class Array:
            __cuda_array_interface__ = x.__cuda_array_interface__

        with ThreadPoolExecutor(max_workers=1) as pool:
            imported = pool.submit(torch.as_tensor, Array()).result()
        self.assertEqual(imported.device, x.device)
        self.assertEqual(imported.data_ptr(), x.data_ptr())
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @skipIfTorchDynamo("tests Dynamo device cleanup directly")
    def test_compile_device_cleanup(self):
        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            prev = torch.cuda._exchange_device(1)
            result = x.view_as(x)
            torch.cuda._maybe_exchange_device(prev)
            return result

        x = torch.empty(1, device="cuda:1")
        result = f(x)
        self.assertEqual(result.data_ptr(), x.data_ptr())
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    @unittest.skipIf(TEST_WITH_ROCM, "deferred device switching is CUDA-only")
    @parametrize("restore_device", [1, 2])
    def test_maybe_exchange_clears_deferred_device(self, restore_device):
        if restore_device >= torch.cuda.device_count():
            self.skipTest("requires three GPUs")
        torch.empty(1, device=f"cuda:{restore_device}")
        torch.cuda.set_device(1)
        torch.cuda._maybe_exchange_device(0)
        self.assertEqual(torch.cuda.current_device(), 0)
        torch.cuda._maybe_exchange_device(restore_device)
        self.assertEqual(torch.cuda.current_device(), restore_device)
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))

    @unittest.skipIf(not TEST_MULTIGPU, "only one GPU detected")
    def test_event_destroy(self):
        event = torch.Event(device="cuda:1")
        # Initialize streams on device 1 so the priority query uses its context.
        with torch.cuda.device(1):
            stream = torch.cuda.current_stream()
            event.record(stream)

        # We should have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))

        # Destroying the event must restore the lazily-set current device
        # without initializing its context.
        del event

        # We should still have only created context on 'cuda:1'
        self.assertFalse(torch._C._cuda_hasPrimaryContext(0))
        self.assertTrue(torch._C._cuda_hasPrimaryContext(1))


if __name__ == "__main__":
    run_tests()
