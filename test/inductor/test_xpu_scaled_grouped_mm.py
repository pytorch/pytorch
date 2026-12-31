# Owner(s): ["module: inductor"]

import math
import unittest

import torch
import torch.nn.functional as F
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.inductor_utils import HAS_XPU_AND_TRITON


class TestXPUScaledGroupedMmV2(TestCase):
    @unittest.skipIf(not HAS_XPU_AND_TRITON, "XPU and Triton required")
    def test_scaled_grouped_mm_v2_fp8_triton_fusion(self):
        dev = torch.device("xpu")
        g, m, k, n = 4, 256, 256, 256
        offs = torch.tensor([64, 128, 192, 256], device=dev, dtype=torch.int32)
        torch.manual_seed(0)
        a = (torch.randn(m, k, device=dev) / math.sqrt(k)).to(torch.float8_e4m3fn)
        b = (
            (torch.randn(g, n, k, device=dev) / math.sqrt(k))
            .to(torch.float8_e4m3fn)
            .transpose(-2, -1)
        )
        bias = torch.randn(n, device=dev, dtype=torch.bfloat16)

        def fp32_ref(sa, sb, mode):
            outs = []
            start = 0
            for idx in range(g):
                end = int(offs[idx].item())
                mm = a[start:end].float() @ b[idx].float()
                if mode == "rowwise":
                    mm = mm * sa[start:end, None] * sb[idx][None, :]
                elif mode == "tw_scalar":
                    mm = mm * sa * sb
                else:
                    mm = mm * sa[idx] * sb[idx]
                outs.append(F.silu(mm.to(torch.bfloat16) + bias))
                start = end
            return torch.cat(outs, dim=0)

        cases = [
            (
                "rowwise",
                F.ScalingType.RowWise,
                torch.rand(m, device=dev, dtype=torch.float32) + 0.5,
                torch.rand(g, n, device=dev, dtype=torch.float32) + 0.5,
            ),
            (
                "tw_scalar",
                F.ScalingType.TensorWise,
                torch.tensor(0.75, device=dev, dtype=torch.float32),
                torch.tensor(0.5, device=dev, dtype=torch.float32),
            ),
            (
                "tw_group",
                F.ScalingType.TensorWise,
                torch.rand(g, device=dev, dtype=torch.float32) + 0.5,
                torch.rand(g, device=dev, dtype=torch.float32) + 0.5,
            ),
        ]

        for mode, recipe, sa, sb in cases:
            expected = fp32_ref(sa, sb, mode)
            torch._dynamo.reset()

            @torch.compile(fullgraph=True, mode="max-autotune")
            def fn(a_t, b_t, sa_t, sb_t, offs_t, bias_t):
                out = F.scaled_grouped_mm(
                    a_t,
                    b_t,
                    sa_t,
                    recipe,
                    sb_t,
                    recipe,
                    F.SwizzleType.NO_SWIZZLE,
                    F.SwizzleType.NO_SWIZZLE,
                    offs=offs_t,
                    output_dtype=torch.bfloat16,
                )
                return F.silu(out + bias_t)

            actual, (code,) = run_and_get_code(fn, a, b, sa, sb, offs, bias)
            self.assertEqual(actual, expected, rtol=0.02, atol=0.05)
            self.assertIn("triton_tem_fused_", code)
            self.assertNotIn("triton_poi_fused_", code)

    @unittest.skipIf(not HAS_XPU_AND_TRITON, "XPU and Triton required")
    def test_scaled_grouped_mm_v2_fp8_empty_group_and_e5m2(self):
        dev = torch.device("xpu")
        offs_list = [0, 64, 64, 192, 256]
        g, m, k, n = len(offs_list), 256, 256, 256
        offs = torch.tensor(offs_list, device=dev, dtype=torch.int32)
        torch.manual_seed(1)
        a = (torch.randn(m, k, device=dev) / math.sqrt(k)).to(torch.float8_e5m2)
        b = (
            (torch.randn(g, n, k, device=dev) / math.sqrt(k))
            .to(torch.float8_e5m2)
            .transpose(-2, -1)
        )
        sa = torch.rand(m, device=dev, dtype=torch.float32) + 0.5
        sb = torch.rand(g, n, device=dev, dtype=torch.float32) + 0.5

        outs = []
        start = 0
        for idx in range(g):
            end = offs_list[idx]
            if end > start:
                mm = (
                    a[start:end].float()
                    @ b[idx].float()
                    * sa[start:end, None]
                    * sb[idx][None, :]
                )
                outs.append(mm.to(torch.bfloat16))
            start = end
        expected = torch.cat(outs, dim=0)

        torch._dynamo.reset()

        @torch.compile(fullgraph=True, mode="max-autotune")
        def fn(a_t, b_t, sa_t, sb_t, offs_t):
            return F.scaled_grouped_mm(
                a_t,
                b_t,
                sa_t,
                F.ScalingType.RowWise,
                sb_t,
                F.ScalingType.RowWise,
                F.SwizzleType.NO_SWIZZLE,
                F.SwizzleType.NO_SWIZZLE,
                offs=offs_t,
                output_dtype=torch.bfloat16,
            )

        actual, (code,) = run_and_get_code(fn, a, b, sa, sb, offs)
        self.assertEqual(actual, expected, rtol=0.03, atol=0.05)
        self.assertIn("triton_tem_fused_", code)
        self.assertNotIn("triton_poi_fused_", code)


if __name__ == "__main__":
    run_tests()
