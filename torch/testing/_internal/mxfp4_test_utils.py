# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

r"""Helpers for testing MXFP4 reference quantization semantics."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MXFP4SemanticCases:
    names: tuple[str, ...]
    inputs: torch.Tensor
    expected_data: torch.Tensor
    expected_scales: torch.Tensor


def make_mxfp4_semantic_cases(
    input_dtype: torch.dtype,
    *,
    device: torch.device | str,
) -> MXFP4SemanticCases:
    r"""Create MXFP4 corner cases with one 32-value block per case."""
    if input_dtype not in (torch.float32, torch.bfloat16):
        raise AssertionError(f"unsupported input dtype: {input_dtype}")

    names = (
        "zero",
        "smallest_normal",
        "mixed_nan",
        "mixed_inf",
        "mixed_negative_inf",
        "all_nan",
        "positive_fp4_max",
        "negative_fp4_max",
        "positive_dtype_max",
        "negative_dtype_max",
        "positive_smallest_subnormal",
        "negative_smallest_subnormal",
        "mixed_positive_underflow",
        "mixed_negative_underflow",
        "mixed_saturation_and_underflow",
        "rceil_premature_bf16_lowers_scale",
        "fp32_just_below_8",
        "positive_satfinite",
        "negative_satfinite",
        "positive_midpoints",
        "negative_midpoints",
    )
    if input_dtype == torch.float32:
        names += ("fp32_subnormals", "fp32_realistic_vals")
        # Subnormals near 8.61e-39, 7.14e-39, 4.69e-39, and 4.63e-41.
        subnormal_bits = [6142315, 5096174, 3345704, 33075]
        subnormal_codes = [3, 2, 2, 0]
        # Ordinary values near 0.1043, 0.5936, 0.003082, and 0.9689.
        realistic_bits = [1037408064, 1058534842, 994704128, 1064831570]
        realistic_codes = [1, 4, 0, 6]
    else:
        names += ("bf16_subnormals", "bf16_realistic_vals")
        # Subnormals near 9.28e-39, 2.76e-40, 4.32e-39, and 1.10e-38.
        subnormal_bits = [101, 3, 47, 120]
        subnormal_codes = [3, 0, 1, 4]
        # Ordinary values 0.87109375, 0.96875, 0.05078125, and 0.20703125.
        realistic_bits = [16223, 16248, 15696, 15956]
        realistic_codes = [5, 6, 0, 2]

    inputs = torch.ones((len(names), 32), dtype=input_dtype, device=device)
    expected_scales = torch.full((len(names), 1), 125, dtype=torch.uint8)
    expected_codes = torch.full((len(names), 32), 6, dtype=torch.uint8)
    bit_dtype = getattr(torch, f"uint{torch.finfo(input_dtype).bits}")
    smallest_subnormal = torch.tensor([1], dtype=bit_dtype, device=device).view(
        input_dtype
    )

    for idx, name in enumerate(names):
        block = inputs[idx]
        codes = expected_codes[idx]
        if name == "zero":
            # All zeros use the minimum E8M0 scale, 2^-127, and remain FP4 zero.
            block.fill_(0.0)
            expected_scales[idx, 0] = 0
            codes.fill_(0)

        elif name == "smallest_normal":
            # The smallest FP32/BF16 normal, 2^-126, uses scale 2^-127 and becomes FP4 2.
            block.fill_(torch.finfo(input_dtype).tiny)
            expected_scales[idx, 0] = 0
            codes.fill_(4)

        elif name in ("mixed_nan", "mixed_inf", "mixed_negative_inf", "all_nan"):
            # A NaN or either infinity sign makes the shared scale NaN, invalidating the block.
            # FP4 has no NaN, so negative, zero, and positive finite neighbors also become +6.
            if name == "all_nan":
                block.fill_(float("nan"))
            else:
                block.copy_(torch.arange(-16, 16, dtype=input_dtype, device=device))
                block[0] = {
                    "mixed_nan": float("nan"),
                    "mixed_inf": float("inf"),
                    "mixed_negative_inf": -float("inf"),
                }[name]
            expected_scales[idx, 0] = 255
            codes.fill_(7)

        elif name in ("positive_fp4_max", "negative_fp4_max"):
            # FP4's largest magnitudes, +/-6, remain exact with block scale 1.
            negative = name == "negative_fp4_max"
            block.fill_(-6.0 if negative else 6.0)
            expected_scales[idx, 0] = 127
            codes.fill_(15 if negative else 7)

        elif name in ("positive_dtype_max", "negative_dtype_max"):
            # The largest FP32/BF16 magnitudes select scale 2^126 and round to FP4 +/-4.
            negative = name == "negative_dtype_max"
            value = torch.finfo(input_dtype).max
            block.fill_(-value if negative else value)
            expected_scales[idx, 0] = 253
            codes.fill_(14 if negative else 6)

        elif name in ("positive_smallest_subnormal", "negative_smallest_subnormal"):
            # +/-2^-149 (FP32) or +/-2^-133 (BF16) underflows to signed zero at scale 2^-127.
            negative = name == "negative_smallest_subnormal"
            block[:] = -smallest_subnormal if negative else smallest_subnormal
            expected_scales[idx, 0] = 0
            codes.fill_(8 if negative else 0)

        elif name in ("mixed_positive_underflow", "mixed_negative_underflow"):
            # Ones select scale 0.25; one tiny positive or negative value becomes signed zero.
            negative = name == "mixed_negative_underflow"
            block[0] = -smallest_subnormal if negative else smallest_subnormal
            codes[0] = 8 if negative else 0

        elif name == "mixed_saturation_and_underflow":
            # One dtype maximum selects scale 2^126 and becomes 4; its neighboring ones underflow to zero.
            block[0] = torch.finfo(input_dtype).max
            expected_scales[idx, 0] = 253
            codes.fill_(0)
            codes[0] = 6

        elif name == "rceil_premature_bf16_lowers_scale":
            # Just above 6 selects scale 2 and FP4 3; BF16 rounds the input to 6, using scale 1 and FP4 6.
            boundary = (
                torch.tensor(0x40C00001, dtype=torch.uint32, device=device)
                .view(torch.float32)
                .to(input_dtype)
            )
            block.fill_(boundary)
            expected_scales[idx, 0] = 128 if input_dtype == torch.float32 else 127
            codes.fill_(5 if input_dtype == torch.float32 else 7)

        elif name == "fp32_just_below_8":
            # Just below 8 in FP32 becomes 8 in BF16; both select scale 2 and round to FP4 4.
            boundary = (
                torch.tensor(0x40FFFFFF, dtype=torch.uint32, device=device)
                .view(torch.float32)
                .to(input_dtype)
            )
            block.fill_(boundary)
            expected_scales[idx, 0] = 128
            codes.fill_(6)

        elif name in ("positive_satfinite", "negative_satfinite"):
            # +/-7 selects scale 2; normalized +/-3.5 is a midpoint that rounds to even, +/-4.
            negative = name == "negative_satfinite"
            block.fill_(-7.0 if negative else 7.0)
            expected_scales[idx, 0] = 128
            codes.fill_(14 if negative else 6)

        elif name in ("positive_midpoints", "negative_midpoints"):
            # At scale 1, FP4 midpoints round to even for both signs: 0.75 and 1.25 both become 1.
            # The +/-0.25 midpoint rounds to zero while preserving its sign.
            negative = name == "negative_midpoints"
            midpoints = torch.tensor(
                [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0],
                dtype=input_dtype,
                device=device,
            )
            block.fill_(0.0)
            block[:8] = -midpoints if negative else midpoints
            expected_scales[idx, 0] = 127
            codes.fill_(0)
            midpoint_codes = (
                [8, 10, 10, 12, 12, 14, 14, 15]
                if negative
                else [0, 2, 2, 4, 4, 6, 6, 7]
            )
            codes[:8] = torch.tensor(midpoint_codes, dtype=torch.uint8)

        elif name in ("fp32_subnormals", "bf16_subnormals"):
            # Scale 2^-127 exercises FP4 rounding and underflow across several subnormal inputs.
            # FP32 becomes [1.5, 1, 1, 0]; BF16 becomes [1.5, 0, 0.5, 2].
            block.fill_(0.0)
            block[:4] = torch.tensor(
                subnormal_bits, dtype=bit_dtype, device=device
            ).view(input_dtype)
            expected_scales[idx, 0] = 0
            codes.fill_(0)
            codes[:4] = torch.tensor(subnormal_codes, dtype=torch.uint8)

        elif name in ("fp32_realistic_vals", "bf16_realistic_vals"):
            # Ordinary inputs select scale 0.25 and exercise FP4 rounding across magnitudes.
            # FP32 becomes [0.5, 2, 0, 4]; BF16 becomes [3, 4, 0, 1].
            block.fill_(0.0)
            block[:4] = torch.tensor(
                realistic_bits, dtype=bit_dtype, device=device
            ).view(input_dtype)
            codes.fill_(0)
            codes[:4] = torch.tensor(realistic_codes, dtype=torch.uint8)

        else:
            raise RuntimeError(f"Bad name: {name}")

    # Pack independently: the first logical value occupies the low nibble.
    expected_data = expected_codes[:, 0::2] | (expected_codes[:, 1::2] << 4)
    return MXFP4SemanticCases(names, inputs, expected_data, expected_scales)


def assert_mxfp4_semantics(
    actual_data: torch.Tensor,
    actual_scales: torch.Tensor,
    cases: MXFP4SemanticCases,
) -> None:
    r"""Assert exact packed bytes and report mismatches by semantic case name."""
    actual_data = actual_data.view(torch.uint8).cpu()
    actual_scales = actual_scales.view(torch.uint8).cpu()
    if actual_data.shape != cases.expected_data.shape:
        raise AssertionError(
            f"data shape {actual_data.shape} != {cases.expected_data.shape}"
        )
    if actual_scales.shape != cases.expected_scales.shape:
        raise AssertionError(
            f"scale shape {actual_scales.shape} != {cases.expected_scales.shape}"
        )

    errors = []
    for case_idx, case_name in enumerate(cases.names):
        actual_scale = actual_scales[case_idx]
        expected_scale = cases.expected_scales[case_idx]
        if not torch.equal(actual_scale, expected_scale):
            errors.append(
                f"scale mismatch for {case_name}: "
                f"actual={actual_scale.tolist()}, expected={expected_scale.tolist()}"
            )

        actual = actual_data[case_idx]
        expected = cases.expected_data[case_idx]
        if not torch.equal(actual, expected):
            errors.append(
                f"data mismatch for {case_name}: "
                f"actual={actual.tolist()}, expected={expected.tolist()}"
            )

    if errors:
        raise AssertionError("\n" + "\n".join(errors))
