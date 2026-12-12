# Owner(s): ["module: sdpa"]

import os
import subprocess
import sys
import textwrap
import unittest

from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_CUDNN_ATTENTION
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


@unittest.skipUnless(PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN attention required")
class TestCudnnSDPA(TestCase):
    hw_classification = HardwareClassification.CUDA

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
        env = dict(
            os.environ,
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
