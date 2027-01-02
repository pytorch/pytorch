# Owner(s): ["module: inductor"]

import unittest

import torch
import torch.nn.functional as F
from torch._inductor import config as inductor_config
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.inductor_utils import HAS_XPU_AND_TRITON


class TestXPUMXFP8ScaledMmV2(TestCase):
    @unittest.skipIf(not HAS_XPU_AND_TRITON, "XPU and Triton required")
    def test_scaled_mm_v2_mxfp8_dot_scaled_triton(self):
        dev = torch.device("xpu")
        m, k, n = 256, 256, 256
        torch.manual_seed(0)
        a = (torch.randn(m, k, device=dev) * 0.25).to(torch.float8_e4m3fn)
        b = (torch.randn(n, k, device=dev) * 0.25).to(torch.float8_e4m3fn).t()
        scale_a = torch.randint(
            125, 130, (m, k // 32), device=dev, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)
        scale_b = torch.randint(
            125, 130, (n, k // 32), device=dev, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)
        bias = torch.randn(n, device=dev, dtype=torch.bfloat16)

        expected = F.silu(
            F.scaled_mm(
                a,
                b,
                scale_a,
                F.ScalingType.BlockWise1x32,
                scale_b,
                F.ScalingType.BlockWise1x32,
                F.SwizzleType.NO_SWIZZLE,
                F.SwizzleType.NO_SWIZZLE,
                output_dtype=torch.bfloat16,
            )
            + bias
        )

        @torch.compile(fullgraph=True, mode="max-autotune")
        def fn(a_t, b_t, sa_t, sb_t, bias_t):
            out = F.scaled_mm(
                a_t,
                b_t,
                sa_t,
                F.ScalingType.BlockWise1x32,
                sb_t,
                F.ScalingType.BlockWise1x32,
                F.SwizzleType.NO_SWIZZLE,
                F.SwizzleType.NO_SWIZZLE,
                output_dtype=torch.bfloat16,
            )
            return F.silu(out + bias_t)

        with inductor_config.patch(max_autotune_gemm_backends="TRITON"):
            actual, (code,) = run_and_get_code(fn, a, b, scale_a, scale_b, bias)

        self.assertEqual(actual, expected, rtol=0.02, atol=0.1)
        self.assertIn("triton_tem_fused_", code)
        self.assertIn("dot_scaled", code)
        self.assertNotIn("extern_kernels", code)

    @unittest.skipIf(not HAS_XPU_AND_TRITON, "XPU and Triton required")
    def test_scaled_mm_v2_mxfp8_non_aligned_and_fp16(self):
        dev = torch.device("xpu")
        m, k, n = 137, 256, 193
        torch.manual_seed(1)
        a = (torch.randn(m, k, device=dev) * 0.25).to(torch.float8_e4m3fn)
        b = (torch.randn(n, k, device=dev) * 0.25).to(torch.float8_e4m3fn).t()
        scale_a = torch.randint(
            125, 130, (m, k // 32), device=dev, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)
        scale_b = torch.randint(
            125, 130, (n, k // 32), device=dev, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)

        expected = F.scaled_mm(
            a,
            b,
            scale_a,
            F.ScalingType.BlockWise1x32,
            scale_b,
            F.ScalingType.BlockWise1x32,
            F.SwizzleType.NO_SWIZZLE,
            F.SwizzleType.NO_SWIZZLE,
            output_dtype=torch.float16,
        )

        torch._dynamo.reset()

        @torch.compile(fullgraph=True, mode="max-autotune")
        def fn(a_t, b_t, sa_t, sb_t):
            return F.scaled_mm(
                a_t,
                b_t,
                sa_t,
                F.ScalingType.BlockWise1x32,
                sb_t,
                F.ScalingType.BlockWise1x32,
                F.SwizzleType.NO_SWIZZLE,
                F.SwizzleType.NO_SWIZZLE,
                output_dtype=torch.float16,
            )

        with inductor_config.patch(max_autotune_gemm_backends="TRITON"):
            actual, (code,) = run_and_get_code(fn, a, b, scale_a, scale_b)

        self.assertEqual(actual, expected, rtol=0.02, atol=0.1)
        self.assertIn("triton_tem_fused_", code)
        self.assertIn("dot_scaled", code)
        self.assertNotIn("extern_kernels", code)


if __name__ == "__main__":
    run_tests()
