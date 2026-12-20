"""
Custom encoder functions

This module provides reusable encoder functions that convert function parameters
into JSON-serializable dictionaries for caching purposes.
"""

from typing_extensions import TypedDict

import torch
from torch import Tensor
from torch._inductor.pattern_matcher import Match
from torch._inductor.runtime.caching.utils import _encode_tensor, EncodedTensor


def get_matmul_precision_for_cache(mat: Tensor) -> str:
    """Return the device-specific FP32 policy used to key matmul decisions."""
    # Non-FP32 matmuls ignore this policy and share one stable cache value.
    if mat.dtype != torch.float32:
        return "not_float32"
    if mat.device.type == "cuda":
        return torch.backends.cuda.matmul.fp32_precision
    return torch.backends.mkldnn.fp32_precision


class ShouldPadEncodedParams(TypedDict):
    """TypedDict for encoded should_pad parameters."""

    device: str
    mat1: EncodedTensor
    mat2: EncodedTensor
    op: str
    input: EncodedTensor | None
    mat1_exclude_padding_time: bool
    mat2_exclude_padding_time: bool
    fp32_precision: str
    deterministic: bool


def should_pad_params_encoder(
    match: Match,
    mat1: Tensor,
    mat2: Tensor,
    op: torch._ops.OpOverloadPacket,
    input: Tensor | None = None,
) -> ShouldPadEncodedParams:
    """Encode parameters for _should_pad into a human-readable dict.

    This encoder extracts only the information needed for caching:
    - The operand device's hardware scope (type plus device name, never the
      ordinal: ranks of the same GPU model share a warm entry, a different
      device does not replay this one)
    - Tensor shape, stride, and dtype (not the actual data)
    - Whether padding time should be excluded for mat1 and mat2
    - The operation as a string

    Args:
        match: The pattern match object
        mat1: First matrix tensor
        mat2: Second matrix tensor
        op: The operation being performed
        input: Optional input tensor for addmm

    Returns:
        A dict containing the encoded parameters in human-readable form
    """
    # Import here to avoid circular dependency
    from torch._inductor import config as inductor_config
    from torch._inductor.fx_passes.pad_mm import (
        _pad_device_key,
        should_exclude_padding_time,
    )

    return ShouldPadEncodedParams(
        device=_pad_device_key(mat1.device),
        mat1=_encode_tensor(mat1),
        mat2=_encode_tensor(mat2),
        op=str(op),
        input=_encode_tensor(input) if input is not None else None,
        mat1_exclude_padding_time=should_exclude_padding_time(match, "mat1"),
        mat2_exclude_padding_time=should_exclude_padding_time(match, "mat2"),
        fp32_precision=get_matmul_precision_for_cache(mat1),
        deterministic=inductor_config.deterministic_mode_enabled(),
    )
