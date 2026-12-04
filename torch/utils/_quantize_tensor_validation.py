from enum import Enum

import torch


class _TensorQuantFormat(Enum):
    # A private enum to help keep quantization validation sane
    # TODO(future PR): also use this for F.scaled_mm and F.scaled_grouped_mm
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"
    NVFP4 = "nvfp4"


def _get_quant_format(
    qdata_dtype: torch.dtype, scaling_algorithm: int, scaling_type: int
) -> _TensorQuantFormat:
    from torch.nn.functional import ScalingAlgorithm, ScalingType

    if (
        qdata_dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2)
        and scaling_algorithm == ScalingAlgorithm.MXFP_E8M0_RU.value
        and scaling_type == ScalingType.BlockWise1x32.value
    ):
        return (
            _TensorQuantFormat.MXFP4
            if qdata_dtype == torch.float4_e2m1fn_x2
            else _TensorQuantFormat.MXFP8
        )
    if (
        qdata_dtype == torch.float4_e2m1fn_x2
        and scaling_algorithm == ScalingAlgorithm.NVFP4_E4M3_RN.value
        and scaling_type == ScalingType.BlockWise1x16.value
    ):
        return _TensorQuantFormat.NVFP4
    raise ValueError(
        "unsupported quantization format for "
        f"qdata_dtype={qdata_dtype}, scaling_algorithm={scaling_algorithm}, "
        f"scaling_type={scaling_type}"
    )


def _validate_mxfp_inputs(
    quant_format: _TensorQuantFormat,
    input: torch.Tensor,
    dim: list[int] | tuple[int, int],
    swizzle_type: int,
    square: bool,
    dual: bool,
) -> tuple[int, int]:
    from torch._native.ops.quantize_tensor.blockscaled_tma.blockscaled_tma_layout import (
        normalize_quantize_dim,
    )
    from torch.nn.functional import SwizzleType

    if quant_format not in tuple(_TensorQuantFormat):
        raise AssertionError(f"Unsupported {quant_format=}")
    if quant_format in (_TensorQuantFormat.MXFP4, _TensorQuantFormat.NVFP4):
        torch._check_value(
            not square,
            lambda: f"{quant_format.value.upper()} does not support square scaling",
        )
    axes = normalize_quantize_dim(dim, input.ndim)
    swizzled = swizzle_type == SwizzleType.SWIZZLE_32_4_4.value
    if dual:
        torch._check_value(
            swizzled,
            lambda: f"dual {quant_format.value} quantization currently requires SWIZZLE_32_4_4",
        )
    else:
        torch._check_value(
            swizzle_type
            in (SwizzleType.NO_SWIZZLE.value, SwizzleType.SWIZZLE_32_4_4.value),
            lambda: "unsupported swizzle type",
        )
    return axes


def _quantize_tensor_validate_inputs(
    quant_format: _TensorQuantFormat,
    input: torch.Tensor,
    dim: list[int] | tuple[int, int],
    swizzle_type: int,
    scaling_type_use_square_block_size: bool,
) -> tuple[int, int]:
    return _validate_mxfp_inputs(
        quant_format,
        input,
        dim,
        swizzle_type,
        scaling_type_use_square_block_size,
        False,
    )


def _quantize_tensor_dual_validate_inputs(
    quant_format: _TensorQuantFormat,
    input: torch.Tensor,
    dim: list[int] | tuple[int, int],
    swizzle_type: int,
    scaling_type_use_square_block_size: bool,
) -> tuple[int, int]:
    return _validate_mxfp_inputs(
        quant_format, input, dim, swizzle_type, scaling_type_use_square_block_size, True
    )


def _validate_precalculated_scales(
    quant_format: _TensorQuantFormat,
    input: torch.Tensor,
    axes: tuple[int, int],
    scales: list[torch.Tensor] | None,
) -> None:
    scales = scales if scales is not None else []
    if quant_format != _TensorQuantFormat.NVFP4:
        torch._check_value(
            not scales, lambda: "MXFP quantization does not use precalculated_scale"
        )
        return
    torch._check_value(
        len(scales) == 1,
        lambda: "NVFP4 requires exactly one precalculated scale per orientation",
    )
    scale = scales[0]
    if not isinstance(scale, torch.Tensor):
        raise ValueError("precalculated scales must be tensors")
    torch._check_value(
        scale.dtype == torch.float32,
        lambda: "precalculated scales must have dtype float32",
    )
    torch._check_value(
        scale.device == input.device,
        lambda: "precalculated scales must be on the input device",
    )
    torch._check_value(
        scale.ndim <= input.ndim,
        lambda: "precalculated scales must be broadcastable to input",
    )
    shape = (1,) * (input.ndim - scale.ndim) + tuple(scale.shape)
    for axis, (size, input_size) in enumerate(zip(shape, input.shape)):
        if axis in axes:
            torch._check_value(
                size == 1,
                lambda: "precalculated scales must be singleton along both quantization axes",
            )
        else:
            torch._check_value(
                (size == 1) | (size == input_size),
                lambda: "precalculated scales must be broadcastable to input",
            )
