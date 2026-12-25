"""Shared helpers for DeepSeek grouped mm."""

from torch._meta_registrations import ceil_div, round_up
from torch.nn.functional import ScalingType, SwizzleType


BLOCKWISE_1X128 = ScalingType.BlockWise1x128.value
BLOCKWISE_128X128 = ScalingType.BlockWise128x128.value
NO_SWIZZLE = SwizzleType.NO_SWIZZLE.value


def scale_values_per_group(recipe: int, outer, k):
    """Float32 values one group stores in the layout scaled_grouped_mm documents.

    Works on Python ints and on cutlass Int32 values.
    """
    k_blocks = ceil_div(k, 128)
    if recipe == BLOCKWISE_1X128:
        return outer * k_blocks
    return round_up(k_blocks, 4) * ceil_div(outer, 128)
