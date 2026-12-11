# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

r"""Helpers for testing NVFP4 reference quantization semantics."""

from dataclasses import dataclass

import torch
from torch.testing._internal.common_quantized import _assert_quantized_semantics


@dataclass(frozen=True)
class NVFP4SemanticCases:
    names: tuple[str, ...]
    inputs: torch.Tensor
    precalculated_scale: torch.Tensor
    expected_data: torch.Tensor
    expected_scales: torch.Tensor


def make_nvfp4_semantic_cases(
    input_dtype: torch.dtype,
    *,
    device: torch.device | str,
) -> NVFP4SemanticCases:
    r"""Create NVFP4 corner cases with one 16-value block per plane."""
    if input_dtype not in (torch.float32, torch.bfloat16):
        raise AssertionError(f"unsupported input dtype: {input_dtype}")

    names = (
        "zero",
        "negative_zero",
        "smallest_normal",
        "negative_smallest_normal",
        "mixed_nan",
        "mixed_inf",
        "mixed_negative_inf",
        "all_nan",
        "all_inf",
        "all_negative_inf",
        "positive_fp4_max",
        "negative_fp4_max",
        "positive_dtype_max",
        "negative_dtype_max",
        "positive_smallest_subnormal",
        "negative_smallest_subnormal",
        "mixed_positive_underflow",
        "mixed_negative_underflow",
        "mixed_saturation_and_underflow",
        "positive_midpoints",
        "negative_midpoints",
        "scale_midpoint_rounds_down",
        "scale_midpoint_rounds_up",
        "fp32_just_above_scale_midpoint",
        "subnormal_scale",
        "minimum_subnormal_scale",
        "positive_scale_rounds_to_zero",
        "negative_scale_rounds_to_zero",
        "minimum_normal_scale_midpoints",
        "maximum_scale",
        "maximum_scale_clamp",
        "positive_satfinite",
        "negative_satfinite",
    )
    if input_dtype == torch.float32:
        names += ("fp32_subnormals", "fp32_realistic_vals")
        # Subnormals near 8.61e-39, 7.14e-39, 4.69e-39, and 4.63e-41.
        subnormal_bits = [6142315, 5096174, 3345704, 33075]
        # Ordinary values near 0.1043, 0.5936, 0.003082, and 0.9689.
        realistic_bits = [1037408064, 1058534842, 994704128, 1064831570]
        realistic_codes = [1, 6, 0, 7]
    else:
        names += ("bf16_subnormals", "bf16_realistic_vals")
        # Subnormals near 9.28e-39, 2.76e-40, 4.32e-39, and 1.10e-38.
        subnormal_bits = [101, 3, 47, 120]
        # Ordinary values 0.87109375, 0.96875, 0.05078125, and 0.20703125.
        realistic_bits = [16223, 16248, 15696, 15956]
        realistic_codes = [7, 7, 1, 3]

    # Each numerical case uses a unit outer decoding scale.
    inputs = torch.full((len(names), 1, 16), 6.0, dtype=input_dtype, device=device)
    precalculated_scale = torch.ones(
        (len(names), 1, 1), dtype=torch.float32, device=device
    )
    expected_scales = torch.full((len(names), 1, 1), 0x38, dtype=torch.uint8)
    expected_codes = torch.full((len(names), 1, 16), 7, dtype=torch.uint8)
    bit_dtype = getattr(torch, f"uint{torch.finfo(input_dtype).bits}")
    smallest_subnormal = torch.tensor([1], dtype=bit_dtype, device=device).view(
        input_dtype
    )

    for idx, name in enumerate(names):
        block = inputs[idx, 0]
        codes = expected_codes[idx, 0]
        if name in ("zero", "negative_zero"):
            # All +0 or -0 uses scale zero and preserves the sign of the FP4 zeros.
            negative = name == "negative_zero"
            block.fill_(-0.0 if negative else 0.0)
            expected_scales[idx, 0, 0] = 0x00
            codes.fill_(8 if negative else 0)

        elif name in ("smallest_normal", "negative_smallest_normal"):
            # +/-2^-126 gives scale zero; the capped reciprocal maps it to +/-4.
            negative = name == "negative_smallest_normal"
            value = torch.finfo(input_dtype).tiny
            block.fill_(-value if negative else value)
            expected_scales[idx, 0, 0] = 0x00
            codes.fill_(14 if negative else 6)

        elif name in ("mixed_nan", "all_nan"):
            # One NaN among sixes, or all NaNs, makes the scale NaN and every FP4 value +6.
            if name == "all_nan":
                block.fill_(float("nan"))
            else:
                block[0] = float("nan")
            expected_scales[idx, 0, 0] = 0x7F
            codes.fill_(7)

        elif name in (
            "mixed_inf",
            "mixed_negative_inf",
            "all_inf",
            "all_negative_inf",
        ):
            # Either infinity sign saturates the block scale to 448 and the FP4 value to +/-6.
            negative = name in ("mixed_negative_inf", "all_negative_inf")
            value = -float("inf") if negative else float("inf")
            expected_scales[idx, 0, 0] = 0x7E
            if name in ("all_inf", "all_negative_inf"):
                # A block filled with the same infinity sign becomes all +6 or all -6.
                block.fill_(value)
                codes.fill_(15 if negative else 7)
            else:
                # The finite ones sharing the infinity's scale round to zero.
                block.fill_(1.0)
                block[0] = value
                codes.fill_(0)
                codes[0] = 15 if negative else 7

        elif name in ("positive_fp4_max", "negative_fp4_max"):
            # FP4's largest magnitudes, +/-6, remain exact with block scale 1.
            negative = name == "negative_fp4_max"
            block.fill_(-6.0 if negative else 6.0)
            codes.fill_(15 if negative else 7)

        elif name in ("positive_dtype_max", "negative_dtype_max"):
            # The largest FP32/BF16 magnitudes exceed scale 448 and saturate to +/-6.
            negative = name == "negative_dtype_max"
            value = torch.finfo(input_dtype).max
            block.fill_(-value if negative else value)
            expected_scales[idx, 0, 0] = 0x7E
            codes.fill_(15 if negative else 7)

        elif name in ("positive_smallest_subnormal", "negative_smallest_subnormal"):
            # +/-2^-149 (FP32) or +/-2^-133 (BF16) still rounds to signed zero after reciprocal capping.
            negative = name == "negative_smallest_subnormal"
            block[:] = -smallest_subnormal if negative else smallest_subnormal
            expected_scales[idx, 0, 0] = 0x00
            codes.fill_(8 if negative else 0)

        elif name in ("mixed_positive_underflow", "mixed_negative_underflow"):
            # Sixes keep scale 1; one tiny positive or negative value underflows to signed zero.
            negative = name == "mixed_negative_underflow"
            block[0] = -smallest_subnormal if negative else smallest_subnormal
            codes[0] = 8 if negative else 0

        elif name == "mixed_saturation_and_underflow":
            # One dtype maximum forces scale 448: it saturates to 6 while neighboring ones become zero.
            block.fill_(1.0)
            block[0] = torch.finfo(input_dtype).max
            expected_scales[idx, 0, 0] = 0x7E
            codes.fill_(0)
            codes[0] = 7

        elif name in (
            "positive_midpoints",
            "negative_midpoints",
            "minimum_normal_scale_midpoints",
        ):
            # FP4 midpoints round to even for both signs: 0.75 and 1.25 both become 1.
            negative = name == "negative_midpoints"
            values = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
            if name == "minimum_normal_scale_midpoints":
                # Divide the midpoint inputs by 64 to check the same ties at scale 1/64.
                values = [
                    0.00390625,
                    0.01171875,
                    0.01953125,
                    0.02734375,
                    0.0390625,
                    0.0546875,
                    0.078125,
                    0.09375,
                ]
                expected_scales[idx, 0, 0] = 0x08
            midpoints = torch.tensor(values, dtype=input_dtype, device=device)
            block.fill_(0.0)
            block[:8] = -midpoints if negative else midpoints
            codes.fill_(0)
            midpoint_codes = (
                [8, 10, 10, 12, 12, 14, 14, 15]
                if negative
                else [0, 2, 2, 4, 4, 6, 6, 7]
            )
            codes[:8] = torch.tensor(midpoint_codes, dtype=torch.uint8)

        elif name in ("scale_midpoint_rounds_down", "scale_midpoint_rounds_up"):
            # 6.375 gives a scale tie at 1.0625, rounding to 1; 7.125 gives 1.1875, rounding to 1.25.
            rounds_up = name == "scale_midpoint_rounds_up"
            block.fill_(7.125 if rounds_up else 6.375)
            expected_scales[idx, 0, 0] = 0x3A if rounds_up else 0x38

        elif name == "fp32_just_above_scale_midpoint":
            # Just above 6.375 selects scale 1.125 in FP32; BF16 rounds the input to 6.375 and scale 1.
            boundary = (
                torch.tensor(0x40CC0001, dtype=torch.uint32, device=device)
                .view(torch.float32)
                .to(input_dtype)
            )
            block.fill_(boundary)
            expected_scales[idx, 0, 0] = 0x39 if input_dtype == torch.float32 else 0x38

        elif name == "subnormal_scale":
            # 0.0625 / 6 rounds to subnormal scale 5/512; the normalized value 6.4 saturates to 6.
            block.fill_(0.0625)
            expected_scales[idx, 0, 0] = 0x05

        elif name == "minimum_subnormal_scale":
            # 6/512 uses the smallest positive E4M3 scale, 1/512, and quantizes exactly to 6.
            block.fill_(0.01171875)
            expected_scales[idx, 0, 0] = 0x01

        elif name in ("positive_scale_rounds_to_zero", "negative_scale_rounds_to_zero"):
            # +/-1/256 gives scale zero; the finite reciprocal cap makes FP4 saturate to +/-6.
            negative = name == "negative_scale_rounds_to_zero"
            block.fill_(-0.00390625 if negative else 0.00390625)
            expected_scales[idx, 0, 0] = 0x00
            codes.fill_(15 if negative else 7)

        elif name in ("maximum_scale", "maximum_scale_clamp"):
            # 2688 uses scale 448 exactly; 2880 requests scale 480, clamped to 448. Both become FP4 6.
            block.fill_(2688.0 if name == "maximum_scale" else 2880.0)
            expected_scales[idx, 0, 0] = 0x7E

        elif name in ("positive_satfinite", "negative_satfinite"):
            # +/-7 selects scale 1.125; normalized magnitude about 6.22 saturates to FP4's +/-6.
            negative = name == "negative_satfinite"
            block.fill_(-7.0 if negative else 7.0)
            expected_scales[idx, 0, 0] = 0x39
            codes.fill_(15 if negative else 7)

        elif name in ("fp32_subnormals", "bf16_subnormals"):
            # Scale zero exercises the capped reciprocal on a range of subnormal inputs.
            # FP32 becomes [3, 2, 1.5, 0]; BF16 becomes [3, 0, 1.5, 4].
            block.fill_(0.0)
            block[:4] = torch.tensor(
                subnormal_bits, dtype=bit_dtype, device=device
            ).view(input_dtype)
            expected_scales[idx, 0, 0] = 0x00
            codes.fill_(0)
            tiny_codes = [5, 4, 3, 0] if input_dtype == torch.float32 else [5, 0, 3, 6]
            codes[:4] = torch.tensor(tiny_codes, dtype=torch.uint8)

        elif name in ("fp32_realistic_vals", "bf16_realistic_vals"):
            # Ordinary inputs select scale 0.15625 and exercise FP4 rounding across magnitudes.
            # FP32 becomes [0.5, 4, 0, 6]; BF16 becomes [6, 6, 0.5, 1.5].
            block.fill_(0.0)
            block[:4] = torch.tensor(
                realistic_bits, dtype=bit_dtype, device=device
            ).view(input_dtype)
            expected_scales[idx, 0, 0] = 0x22
            codes.fill_(0)
            codes[:4] = torch.tensor(realistic_codes, dtype=torch.uint8)

        else:
            raise RuntimeError(f"Bad name: {name}")

    # Pack independently: the first logical value occupies the low nibble.
    expected_data = expected_codes[..., 0::2] | (expected_codes[..., 1::2] << 4)
    return NVFP4SemanticCases(
        names, inputs, precalculated_scale, expected_data, expected_scales
    )


def make_nvfp4_outer_scale_cases(
    input_dtype: torch.dtype,
    *,
    device: torch.device | str,
) -> NVFP4SemanticCases:
    r"""Create outer-scale cases with two 16-value blocks sharing a scale per plane."""
    if input_dtype not in (torch.float32, torch.bfloat16):
        raise AssertionError(f"unsupported input dtype: {input_dtype}")

    names = (
        "zero",
        "zero_with_signed_data",
        "positive_finite",
        "tiny_positive_finite",
        "inf",
        "nan",
        "half",
        "double",
    )
    inputs = torch.full((len(names), 1, 32), 6.0, dtype=input_dtype, device=device)
    expected_scales = torch.full((len(names), 1, 2), 0x7E, dtype=torch.uint8)
    expected_data = torch.full((len(names), 1, 16), 0x77, dtype=torch.uint8)
    for idx, name in enumerate(names):
        if name == "zero":
            # An all-zero plane derives outer scale zero and produces zero block scales and data.
            inputs[idx].zero_()
            expected_scales[idx].zero_()
            expected_data[idx].zero_()
        elif name == "zero_with_signed_data":
            # A supplied zero outer scale preserves the sign of finite values rounded to zero.
            inputs[idx, :, :16] = -1.0
            inputs[idx, :, 16:] = 1.0
            expected_scales[idx].zero_()
            expected_data[idx, :, :8].fill_(0x88)
            expected_data[idx, :, 8:].zero_()
        elif name == "positive_finite":
            # Blocks of sixes and threes share outer scale 1/448 and use block scales 448 and 224.
            # Both blocks quantize to FP4 6, verifying that the shared outer scale is applied.
            inputs[idx, :, 16:] = 3.0
            expected_scales[idx, 0, 1] = 0x76
        elif name == "tiny_positive_finite":
            # A zero block and a block of 2**-120 derive a positive outer scale whose reciprocal overflows.
            # Capping the reciprocal keeps the zero block zero; the tiny block uses scale 44 and FP4 6.
            # Keep the cap to match Transformer Engine and keep the kernel logic simple.
            # The tiny block reconstructs to about 10% of its input. This edge case is outside
            # the backward compatibility guarantee, so we can revisit it in a future PR.
            inputs[idx].zero_()
            inputs[idx, :, 16:] = 2.0**-120
            expected_scales[idx, 0] = torch.tensor([0x00, 0x63], dtype=torch.uint8)
            expected_data[idx, :, :8].zero_()
        elif name == "inf":
            # One infinity makes the shared outer scale infinite, affecting the finite block too.
            # Block scales become NaN and zero respectively; both blocks quantize to FP4 +6.
            inputs[idx, 0, 0] = float("inf")
            # The CUDA reference produces a positive NaN from Inf * reciprocal(Inf).
            expected_scales[idx, 0] = torch.tensor([0x7F, 0x00], dtype=torch.uint8)
        elif name == "nan":
            # One NaN makes the outer scale and both block scales NaN; every FP4 value becomes +6.
            inputs[idx, 0, 0] = float("nan")
            expected_scales[idx].fill_(0x7F)
        elif name in ("half", "double"):
            # Supplied outer scales 0.5 and 2 give block scales 2 and 0.5; sixes remain FP4 6.
            expected_scales[idx].fill_(0x40 if name == "half" else 0x30)
        else:
            raise RuntimeError(f"Bad name: {name}")

    # Both blocks share the outer scale derived from the entire plane.
    precalculated_scale = inputs.float().abs().amax(dim=(-2, -1), keepdim=True) / (
        448 * 6
    )
    for idx, name in enumerate(names):
        if name == "zero_with_signed_data":
            precalculated_scale[idx].zero_()
        elif name in ("half", "double"):
            precalculated_scale[idx].fill_(0.5 if name == "half" else 2.0)

    return NVFP4SemanticCases(
        names, inputs, precalculated_scale, expected_data, expected_scales
    )


def assert_nvfp4_semantics(
    actual_data: torch.Tensor,
    actual_scales: torch.Tensor,
    cases: NVFP4SemanticCases,
) -> None:
    r"""Assert exact packed FP4 and E4M3 scale bytes by semantic case name."""
    _assert_quantized_semantics(
        actual_data,
        actual_scales,
        cases.names,
        cases.expected_data,
        cases.expected_scales,
    )
