from typing import assert_type

import torch
import torch.nn.functional as F
from torch import Tensor


x = torch.randn(2, 3, 4)

assert_type(F.normalize(x), Tensor)
assert_type(F.normalize(x, dim=(0, 1)), Tensor)
assert_type(F.normalize(x, dim=[-2, -1]), Tensor)
assert_type(F.normalize(x, eps=None), Tensor)


def check_nvfp4_quantization(input: Tensor, outer_scale: Tensor) -> None:
    assert_type(
        F.quantize_tensor(
            input,
            dim=(-2, -1),
            scaling_type=F.ScalingType.BlockWise1x16,
            qdata_dtype=torch.float4_e2m1fn_x2,
            scaling_algorithm=F.ScalingAlgorithm.NVFP4_E4M3_RN,
            swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
            precalculated_scale=[outer_scale],
        ),
        tuple[Tensor, Tensor],
    )
    assert_type(
        F.quantize_tensor_dual(
            input,
            dim=(-2, -1),
            scaling_type=F.ScalingType.BlockWise1x16,
            qdata_dtype=torch.float4_e2m1fn_x2,
            scaling_algorithm=F.ScalingAlgorithm.NVFP4_E4M3_RN,
            swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
            precalculated_scale=([outer_scale], [outer_scale]),
        ),
        tuple[Tensor, Tensor, Tensor, Tensor],
    )
    assert_type(
        F.quantize_tensor_dual(
            input,
            dim=(-2, -1),
            scaling_type=F.ScalingType.BlockWise1x16,
            qdata_dtype=torch.float4_e2m1fn_x2,
            scaling_algorithm=F.ScalingAlgorithm.NVFP4_E4M3_RN,
            swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
            precalculated_scale=[outer_scale],
        ),
        tuple[Tensor, Tensor, Tensor, Tensor],
    )
