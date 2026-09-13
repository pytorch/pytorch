# Owner(s): ["module: linear algebra"]
import os
import unittest

import torch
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


@unittest.skipUnless(
    os.getenv("PYTORCH_TEST_WITH_TORQ_TILE") == "1",
    "requires a compatible RISC-V torq-tile build",
)
class TestTorqTile(TestCase):
    hw_classification = HardwareClassification.CPU

    @dtypes(torch.float16)
    @parametrize("shape", [(1, 33, 29), (17, 33, 29), (65, 129, 97)])
    @parametrize("transposed", [False, True])
    def test_mm(self, device, dtype, shape, transposed):
        m, k, n = shape
        torch.manual_seed(17)
        a = torch.randn(m, k, dtype=dtype, device=device)
        b = (
            torch.randn(n, k, dtype=dtype, device=device).t()
            if transposed
            else torch.randn(k, n, dtype=dtype, device=device)
        )
        with torch.autograd.profiler.profile(use_kineto=False) as prof:
            actual = torch.mm(a, b)
        self.assertEqual(
            actual,
            (a.double() @ b.double()).to(dtype),
            atol=0.25 if dtype == torch.bfloat16 else 0.02,
            rtol=0.01,
        )
        self.assertEqual(
            "torq_tile::gemm" in {e.key for e in prof.key_averages()},
            os.getenv("TORCH_TORQ_TILE", "1") != "0",
        )

    @dtypes(torch.float16)
    def test_addmm(self, device, dtype):
        a = torch.randn(17, 33, dtype=dtype, device=device)
        b = torch.randn(33, 29, dtype=dtype, device=device)
        c = torch.randn(17, 29, dtype=dtype, device=device)
        with torch.autograd.profiler.profile(use_kineto=False) as prof:
            actual = torch.addmm(c, a, b, alpha=0.5, beta=0.25)
        self.assertEqual(
            actual,
            (0.5 * (a.double() @ b.double()) + 0.25 * c.double()).to(dtype),
            atol=0.25 if dtype == torch.bfloat16 else 0.02,
            rtol=0.01,
        )
        self.assertEqual(
            "torq_tile::gemm" in {e.key for e in prof.key_averages()}, False
        )


instantiate_device_type_tests(TestTorqTile, globals(), only_for="cpu")

if __name__ == "__main__":
    run_tests()
