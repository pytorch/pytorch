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
    def test_ragged_block_scaled_projection(self, device, fp4):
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

        groups, rows, cols, k = 3, 99, 16, 96
        rng = torch.Generator().manual_seed(121)
        if fp4:
            data_dtype = torch.float4_e2m1fn_x2
            block, scale_dtype = 16, torch.float8_e4m3fn
            recipe = F.ScalingType.BlockWise1x16
            magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
            values = torch.cat((magnitudes, -magnitudes))
        else:
            data_dtype = torch.float8_e4m3fn
            block, scale_dtype = 32, torch.float8_e8m0fnu
            recipe = F.ScalingType.BlockWise1x32

        def data(shape):
            if fp4:
                codes = torch.randint(16, shape, generator=rng, dtype=torch.uint8)
                bits = codes[..., ::2] | (codes[..., 1::2] << 4)
                return bits.to(device).view(data_dtype), values[codes.long()]
            decoded = torch.randint(-15, 16, shape, generator=rng).double() / 4
            return decoded.to(device=device, dtype=data_dtype), decoded

        def scales(shape):
            decoded = torch.exp2(torch.randint(-2, 3, shape, generator=rng).double())
            return decoded.to(device=device, dtype=scale_dtype), decoded

        a, a_values = data((rows, k))
        b, b_values = data((groups, cols, k))
        sa, sa_values = scales((rows, k // block))
        sb, sb_values = scales((groups, cols, k // block))
        sb = torch.nn.Parameter(sb, requires_grad=False)
        offs = torch.tensor([2, 2, rows], device=device, dtype=torch.int32)
        a_values *= sa_values.repeat_interleave(block, dim=-1)
        b_values *= sb_values.repeat_interleave(block, dim=-1)
        expected = torch.cat(
            (a_values[:2] @ b_values[0].T, a_values[2:] @ b_values[2].T)
        )

        # Verify dispatch as well as numerics: the override accepts frozen scales.
        with mock.patch.object(
            cutedsl_kernel, "launch", wraps=cutedsl_kernel.launch
        ) as launch:
            for dtype in (None, torch.float32):
                result = F.scaled_grouped_mm(
                    a, b.mT, sa, recipe, sb, recipe, offs=offs, output_dtype=dtype
                )
                self.assertEqual(
                    result.cpu(), expected.to(dtype or torch.bfloat16), atol=0, rtol=0
                )
            self.assertEqual(launch.call_count, 2)


instantiate_device_type_tests(TestScaledGroupedMMCuTeDSL, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
