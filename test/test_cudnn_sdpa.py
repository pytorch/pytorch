# Owner(s): ["module: sdpa"]

import functools
import os
import re
import subprocess
import sys
import textwrap
import unittest

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.testing._internal.common_cuda import (
    IS_SM90,
    PLATFORM_SUPPORTS_CUDNN_ATTENTION,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)


def _child_env(**overrides):
    env = dict(os.environ, **overrides)
    for key in ("CI", "TEST_SHOWLOCALS", "DISABLED_TESTS_FILE"):
        env.pop(key, None)
    return env


RAGGED_TESTS_SUPPORTED = (
    PLATFORM_SUPPORTS_CUDNN_ATTENTION
    and IS_SM90
    and torch.backends.cudnn.version() >= 92500
)
RAGGED_TESTS_SKIP_REASON = (
    "cuDNN SDPA ragged plan coverage requires SM90 and cuDNN 9.25+"
)


def force_ragged_in_subprocess(fn):
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        if os.environ.get("PYTORCH_CUDNN_SDPA_TEST_CHILD") == "1":
            return fn(self, *args, **kwargs)
        env = _child_env(
            TORCH_CUDNN_SDPA_AVOID_RECOMPILE="1",
            PYTORCH_CUDNN_SDPA_TEST_CHILD="1",
        )
        result = subprocess.run(
            [
                sys.executable,
                __file__,
                f"{type(self).__name__}.{self._testMethodName}",
                "-v",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        stderr = self._remove_ansi_escape(result.stderr)
        if re.search(r"^OK \(skipped=1\)$", stderr, re.MULTILINE):
            self.skipTest(stderr.strip())

    return wrapped


@unittest.skipUnless(PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN attention required")
class TestCudnnSDPA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def check_decode_support(self, device):
        with torch.cuda.device(device):
            if torch._C._is_cudnn_attention_decode_disabled():
                self.skipTest(
                    "cuDNN decode is disabled on this Blackwell/runtime combination"
                )

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("training", [False, True])
    @parametrize("gqa", [False, True])
    @parametrize("sq", [1, 129])
    @force_ragged_in_subprocess
    def test_packed_forward_backward(self, device, dtype, training, gqa, sq):
        major, _ = torch.cuda.get_device_capability(device)
        cudnn_version = torch.backends.cudnn.version()
        dense_training = training and major in (8, 12)
        if cudnn_version < 91801:
            self.skipTest("packed cuDNN SDPA coverage requires cuDNN 9.18.1+")
        if training and not dense_training and not RAGGED_TESTS_SUPPORTED:
            self.skipTest(RAGGED_TESTS_SKIP_REASON)
        if sq == 1:
            self.check_decode_support(device)

        torch.manual_seed(1234)
        forward_tol = 0.025 if dtype == torch.bfloat16 else 0.005
        backward_tol = 0.04 if dtype == torch.bfloat16 else 0.01
        hk = 2 if gqa else 4
        decode = gqa and sq == 1 and not training
        lengths = ((1, 300), (1, 301)) if decode else ((sq, 257), (sq, 258))
        value_dims = (64, 128) if decode else (64,) if dense_training else (128,)
        for value_dim in value_dims:
            for actual_sq, sk in lengths:
                tensors = [
                    torch.randn(2, s, h, d, device=device, dtype=dtype)
                    .transpose(1, 2)
                    .requires_grad_(training)
                    for s, h, d in (
                        (actual_sq, 4, 64),
                        (sk, hk, 64),
                        (sk, hk, value_dim),
                    )
                ]
                refs = [
                    t.detach().float().cpu().requires_grad_(training) for t in tensors
                ]
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    actual = F.scaled_dot_product_attention(*tensors, enable_gqa=gqa)
                expected = F.scaled_dot_product_attention(*refs, enable_gqa=gqa)
                self.assertEqual(
                    actual.float().cpu(), expected, atol=forward_tol, rtol=forward_tol
                )
                if training:
                    grad = torch.randn_like(actual)
                    actual.backward(grad)
                    expected.backward(grad.float().cpu())
                    for tensor, ref in zip(tensors, refs):
                        self.assertEqual(
                            tensor.grad.float().cpu(),
                            ref.grad,
                            atol=backward_tol,
                            rtol=backward_tol,
                        )

    @force_ragged_in_subprocess
    def test_dropout_uses_dense_contract(self, device):
        if 91100 < torch.backends.cudnn.version() < 91400:
            self.skipTest("cuDNN SDPA dropout requires cuDNN <= 9.11.0 or >= 9.14.0")
        q, k, v = [
            torch.randn(2, length, 4, 64, device=device, dtype=torch.float16)
            .transpose(1, 2)
            .requires_grad_()
            for length in (129, 257, 257)
        ]
        op = torch.ops.aten._scaled_dot_product_cudnn_attention.default
        args = (q, k, v, None, True, 0.125, False, False)
        torch.manual_seed(123)
        actual = op(*args)
        torch.manual_seed(123)
        repeated = op(*args)
        self.assertEqual(actual[0], repeated[0], atol=0, rtol=0)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)
        self.assertEqual(actual[1].stride(), fake[1].stride())
        actual[0].sum().backward()
        for tensor in (q, k, v):
            self.assertTrue(torch.isfinite(tensor.grad).all().item())

    def test_failed_build_does_not_poison_cache(self, device):
        code = textwrap.dedent("""
            import sys
            import torch
            q = torch.randn(2, 3, 16, 64, device=sys.argv[1], dtype=torch.float16)
            k = torch.randn(2, 2, 32, 64, device=sys.argv[1], dtype=torch.float16)
            for _ in range(2):
                try:
                    torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, k, None, True)
                except RuntimeError:
                    continue
                raise AssertionError('Invalid GQA head ratio unexpectedly accepted')
        """)
        env = _child_env(
            TORCH_CUDNN_SDPA_CACHE_DEBUG="1",
            TORCH_CUDNN_SDPA_AVOID_RECOMPILE="0",
        )
        result = subprocess.run(
            [sys.executable, "-c", code, device],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("size=0 hits=0 misses=2", result.stderr)

    def _run_three_shapes_then_repeat(self, device, lru_cache_limit):
        # Three distinct s_q shapes, then the last shape again.
        code = textwrap.dedent("""
            import sys
            import torch
            for s_q in (16, 32, 48, 48):
                q = torch.randn(2, 4, s_q, 64, device=sys.argv[1], dtype=torch.float16)
                k = torch.randn(2, 4, 64, 64, device=sys.argv[1], dtype=torch.float16)
                torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, k, None, True)
        """)
        env = dict(
            os.environ,
            TORCH_CUDNN_SDPA_CACHE_DEBUG="1",
            TORCH_CUDNN_SDPA_AVOID_RECOMPILE="0",
            TORCH_CUDNN_SDPA_LRU_CACHE_LIMIT=str(lru_cache_limit),
        )
        result = subprocess.run(
            [sys.executable, "-c", code, device],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stderr

    def test_lru_cache_limit_evicts(self, device):
        stderr = self._run_three_shapes_then_repeat(device, 2)
        self.assertIn("size=2 hits=1 misses=3 evictions=1 limit=2", stderr)

    def test_lru_cache_limit_zero_is_unbounded(self, device):
        stderr = self._run_three_shapes_then_repeat(device, 0)
        self.assertIn("size=3 hits=1 misses=3 evictions=0 limit=0", stderr)

    def test_lru_cache_limit_negative_disables_caching(self, device):
        stderr = self._run_three_shapes_then_repeat(device, -1)
        self.assertIn("size=0 hits=0 misses=4 evictions=0 limit=-1", stderr)


instantiate_device_type_tests(TestCudnnSDPA, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
