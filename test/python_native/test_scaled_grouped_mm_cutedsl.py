# Owner(s): ["module: dsl-native-ops"]

from unittest import mock

import torch
from torch._native import cutedsl_utils
from torch._native.common_utils import check_native_jit_disabled
from torch._native.ops.scaled_grouped_mm import cutedsl_impl
from torch.backends import python_native
from torch.nn import functional as F
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    skipIfNoCuteDSL,
    TestCase,
)


@skipIfNoCuteDSL
class TestScaledGroupedMMCuTeDSL(TestCase):
    hw_classification = HardwareClassification.CUDA

    @parametrize("fp4", [False, True])
    @parametrize("rows", [19, 99])
    def test_frozen_expert_scale(self, device, fp4, rows):
        if torch.cuda.get_device_capability(device) != (12, 1):
            self.skipTest("requires SM12.1")
        op = "_scaled_grouped_mm_v2"
        if (
            check_native_jit_disabled()
            or not python_native.cutedsl.enabled
            or python_native.is_operation_disabled(op)
        ):
            self.skipTest("CuTeDSL scaled grouped MM override is disabled")
        version = cutedsl_utils.runtime_version()
        min_version = cutedsl_impl._MIN_CUTEDSL_VERSION
        if (
            version is None
            or version < min_version
            or not cutedsl_utils._version_is_ok()
        ):
            self.skipTest(f"requires a supported CuTeDSL version >= {min_version}")
        self.assertIn(op, python_native.get_dsl_operations("cutedsl"))

        from torch._native.ops.scaled_grouped_mm import cutedsl_kernel

        groups, cols, k = 3, 16, 96
        if fp4:
            # Both E2M1 nibbles of 0x22 encode +1.
            a = torch.full((rows, k // 2), 0x22, device=device, dtype=torch.uint8)
            a = a.view(torch.float4_e2m1fn_x2)
            block, scale_dtype = 16, torch.float8_e4m3fn
            recipe = F.ScalingType.BlockWise1x16
        else:
            a = torch.ones((rows, k), device=device).to(torch.float8_e4m3fn)
            block, scale_dtype = 32, torch.float8_e8m0fnu
            recipe = F.ScalingType.BlockWise1x32
        b = a[:1].expand(groups, cols, -1).contiguous().mT
        row_scales = torch.exp2((torch.arange(rows, device=device) % 5).float() - 2)
        scale_k = k // block
        sa = row_scales.to(scale_dtype)[:, None].expand(-1, scale_k).contiguous()
        group_scales = torch.tensor([1, 2, 4], device=device, dtype=torch.float32)
        sb = torch.nn.Parameter(
            group_scales.to(scale_dtype)[:, None, None]
            .expand(-1, cols, scale_k)
            .contiguous(),
            requires_grad=False,
        )
        offs = torch.tensor([2, 2, rows], device=device, dtype=torch.int32)
        expected = torch.full((rows, cols), 4.0 * k, device=device)
        expected[:2] = k
        expected *= row_scales[:, None]

        with self.assertRaisesRegex(ValueError, "requires BFloat16 output"):
            F.scaled_grouped_mm(
                a.to("meta"),
                b.to("meta"),
                sa.to("meta"),
                recipe,
                sb.to("meta"),
                recipe,
                offs=offs.to("meta"),
                output_dtype=torch.float32,
                use_fast_accum=True,
            )

        def grouped_mm():
            return F.scaled_grouped_mm(
                a, b, sa, recipe, sb, recipe, offs=offs, output_dtype=torch.float32
            )

        # Verify dispatch as well as numerics: the override accepts frozen scales.
        with mock.patch.object(
            cutedsl_kernel, "launch", wraps=cutedsl_kernel.launch
        ) as launch:
            self.assertEqual(grouped_mm(), expected, atol=0, rtol=0)
            launch.assert_called_once()


instantiate_device_type_tests(TestScaledGroupedMMCuTeDSL, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
