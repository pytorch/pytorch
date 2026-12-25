"""Eligibility check and execution for the SM90 DeepSeek FP8 grouped mm."""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch._native.utils.capability import device_ok, is_traced, on_current_device
from torch._native.utils.tensor import const_data_ptr

from ._common import (
    BLOCKWISE_128X128,
    BLOCKWISE_1X128,
    NO_SWIZZLE,
    scale_values_per_group,
)
from .hopper_deepseek_kernel import select_config


# ATen's limit for these recipes.
_MAX_GROUPS = 1024


class _DeepSeekFormat(NamedTuple):
    name: str
    recipe_a: int
    recipe_b: int

    def matches(self, recipe_a: Sequence[int], recipe_b: Sequence[int]) -> bool:
        return recipe_a[0] == self.recipe_a and recipe_b[0] == self.recipe_b


_DEEPSEEK_FORMATS = {
    fmt.name: fmt
    for fmt in (
        _DeepSeekFormat("1x128_1x128", BLOCKWISE_1X128, BLOCKWISE_1X128),
        _DeepSeekFormat("1x128_128x128", BLOCKWISE_1X128, BLOCKWISE_128X128),
        _DeepSeekFormat("128x128_1x128", BLOCKWISE_128X128, BLOCKWISE_1X128),
    )
}


def _valid_scale(
    scale: torch.Tensor,
    recipe: int,
    operand_dim: int,
    group_count: int,
    outer: int,
    k: int,
) -> bool:
    if not scale.is_contiguous() or const_data_ptr(scale) % 16 != 0:
        return False
    if operand_dim == 2:
        # The size depends on offs, so the metadata kernel checks it on device.
        return scale.dim() == 1
    return scale.shape == (group_count, scale_values_per_group(recipe, outer, k))


def _should_use_cutedsl_scaled_grouped_mm_deepseek(
    self: torch.Tensor,
    mat2: torch.Tensor,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    offs,
    bias,
    out_dtype,
    contraction_dim,
    use_fast_accum,
) -> bool:
    if is_traced(self) or not device_ok(self, (9,)) or not on_current_device(self):
        return False
    # Every DeepSeek format shares these dtypes and differs only in recipes.
    if self.dtype != torch.float8_e4m3fn or mat2.dtype != torch.float8_e4m3fn:
        return False
    if (
        len(scale_a) != 1
        or len(scale_b) != 1
        or len(recipe_a) != 1
        or len(recipe_b) != 1
    ):
        return False
    if scale_a[0].dtype != torch.float32 or scale_b[0].dtype != torch.float32:
        return False
    if not any(fmt.matches(recipe_a, recipe_b) for fmt in _DEEPSEEK_FORMATS.values()):
        return False
    if self.dim() not in (2, 3) or mat2.dim() not in (2, 3):
        return False
    if bias is not None:
        return False
    if out_dtype not in (None, torch.bfloat16):
        return False
    if len(contraction_dim) != 0:
        return False
    if use_fast_accum:
        return False
    a_is_3d = self.dim() == 3
    b_is_3d = mat2.dim() == 3
    # 3d-3d is the only layout without offs; 3d-2d splits N by it.
    if a_is_3d and b_is_3d:
        if offs is not None:
            return False
    elif (
        offs is None
        or offs.dtype != torch.int32
        or offs.dim() != 1
        or offs.device != self.device
        or offs.stride(0) != 1
    ):
        return False
    if any(
        list(swizzle) not in ([], [NO_SWIZZLE]) for swizzle in (swizzle_a, swizzle_b)
    ):
        return False
    scale_a0 = scale_a[0]
    scale_b0 = scale_b[0]
    if (
        mat2.device != self.device
        or scale_a0.device != self.device
        or scale_b0.device != self.device
    ):
        return False
    if const_data_ptr(self) % 16 != 0 or const_data_ptr(mat2) % 16 != 0:
        return False

    m, k = self.shape[-2:]
    k2, n = mat2.shape[-2:]
    group_count = self.size(0) if offs is None else offs.size(0)
    if k2 != k or not 1 <= group_count <= _MAX_GROUPS:
        return False
    if (a_is_3d and self.size(0) != group_count) or (
        b_is_3d and mat2.size(0) != group_count
    ):
        return False
    if self.numel() == 0 or mat2.numel() == 0:
        return False
    if k % 16 != 0 or n % 16 != 0:
        return False
    # cuBLASLt requires it too. When offs splits M it applies per group, and the
    # metadata kernel checks it on device.
    if (a_is_3d or not b_is_3d) and m % 4 != 0:
        return False
    if self.stride(-1) != 1 or self.stride(-2) < k or self.stride(-2) % 16 != 0:
        return False
    if mat2.stride(-2) != 1 or mat2.stride(-1) < k or mat2.stride(-1) % 16 != 0:
        return False
    if any(t.dim() == 3 and t.stride(0) % 16 != 0 for t in (self, mat2)):
        return False
    if not _valid_scale(scale_a0, recipe_a[0], self.dim(), group_count, m, k):
        return False
    if not _valid_scale(scale_b0, recipe_b[0], mat2.dim(), group_count, n, k):
        return False
    # Decline shapes the selector cannot tile, rather than letting the launch
    # path raise after this returned True.
    config = select_config(self, mat2, group_count)
    if config.tile_n > n:
        return False
    # The kernel stages a full tile of B scales, even when offs covers fewer.
    return recipe_b[0] != BLOCKWISE_1X128 or scale_b0.numel() >= config.tile_n
