"""CuTeDSL implementations of the MXFP quantization operators."""

import torch
from torch.utils._quantize_tensor_validation import (
    _get_quant_format,
    _quantize_tensor_dual_validate_inputs,
    _quantize_tensor_validate_inputs,
    _TensorQuantFormat,
    _validate_precalculated_scales,
)

from ... import cutedsl_utils as cu
from .blockscaled_tma.blockscaled_tma_layout import _get_quant_block_size
from .utils import _device_capability


def _quantize_tensor_impl(
    input: torch.Tensor,
    dim: list[int],
    scaling_type: int,
    qdata_dtype: torch.dtype,
    scaling_algorithm: int,
    swizzle_type: int,
    scaling_type_use_square_block_size: bool = False,
    precalculated_scale: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    from torch.nn.functional import SwizzleType

    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("quantize_tensor supports only fp16, bf16, and fp32 input")

    quant_format = _get_quant_format(qdata_dtype, scaling_algorithm, scaling_type)
    quant_block_size = _get_quant_block_size(scaling_type)
    if quant_format in tuple(_TensorQuantFormat):
        axes = _quantize_tensor_validate_inputs(
            quant_format,
            input,
            dim,
            swizzle_type,
            scaling_type_use_square_block_size,
        )
    else:
        raise AssertionError(f"Unknown {quant_format=}")

    is_scale_swizzled = swizzle_type == SwizzleType.SWIZZLE_32_4_4.value
    _validate_precalculated_scales(quant_format, input, axes, precalculated_scale)

    if input.device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError("quantize_tensor requires an NVIDIA CUDA tensor")
    if _device_capability(input.get_device()) < (10, 0):
        raise RuntimeError("quantize_tensor requires CUDA capability 10.0 or newer")
    from .blockscaled_tma.blockscaled_tma_impl import _blockscaled_tma_impl

    return list(
        _blockscaled_tma_impl(
            input,
            axes,
            scaling_type_use_square_block_size,
            is_scale_swizzled,
            quant_block_size=quant_block_size,
            qdata_dtype=qdata_dtype,
            scaling_algorithm=scaling_algorithm,
            plane_scales=tuple(precalculated_scale or ()),
        )
    )


def _quantize_tensor_dual_impl(
    input: torch.Tensor,
    dim: list[int],
    scaling_type: int,
    qdata_dtype: torch.dtype,
    scaling_algorithm: int,
    swizzle_type: int,
    scaling_type_use_square_block_size: bool = False,
    precalculated_scale0: list[torch.Tensor] | None = None,
    precalculated_scale1: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("dual quantization supports only fp16, bf16, and fp32 input")

    quant_format = _get_quant_format(qdata_dtype, scaling_algorithm, scaling_type)
    quant_block_size = _get_quant_block_size(scaling_type)
    if quant_format in tuple(_TensorQuantFormat):
        axes = _quantize_tensor_dual_validate_inputs(
            quant_format,
            input,
            dim,
            swizzle_type,
            scaling_type_use_square_block_size,
        )
    else:
        raise AssertionError(f"Unknown {quant_format=}")

    _validate_precalculated_scales(quant_format, input, axes, precalculated_scale0)
    _validate_precalculated_scales(quant_format, input, axes, precalculated_scale1)

    if input.device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError("quantize_tensor_dual requires an NVIDIA CUDA tensor")
    if _device_capability(input.get_device()) < (10, 0):
        raise RuntimeError("dual quantization requires CUDA capability 10.0 or newer")
    from .blockscaled_tma.blockscaled_tma_impl import _blockscaled_tma_impl_dual

    ordered = (min(axes), max(axes))
    plane_scales = (
        *tuple(precalculated_scale0 or ()),
        *tuple(precalculated_scale1 or ()),
    )
    if axes != ordered:
        plane_scales = plane_scales[::-1]
    outputs = _blockscaled_tma_impl_dual(
        input,
        dim=ordered,
        is_square_scaling=scaling_type_use_square_block_size,
        quant_block_size=quant_block_size,
        qdata_dtype=qdata_dtype,
        scaling_algorithm=scaling_algorithm,
        plane_scales=plane_scales,
    )
    return list((*outputs[2:], *outputs[:2]) if axes != ordered else outputs)


def register_to_dispatch() -> None:
    cu.register_op_override(
        "aten",
        "_quantize_tensor",
        "CUDA",
        cond=None,
        impl=_quantize_tensor_impl,
        unconditional_override=True,
    )
    cu.register_op_override(
        "aten",
        "_quantize_tensor_dual",
        "CUDA",
        cond=None,
        impl=_quantize_tensor_dual_impl,
        unconditional_override=True,
    )
