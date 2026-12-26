from enum import Enum

import torch
from torch.fx import wrap


class _TensorQuantFormat(Enum):
    # A private enum to help keep quantization validation sane
    # TODO(future PR): also use this for F.scaled_mm and F.scaled_grouped_mm
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"
    NVFP4 = "nvfp4"


def normalize_quantize_dim(dim: object, ndim: int) -> tuple[int, int]:
    if (
        ndim < 2
        or not isinstance(dim, (tuple, list))
        or len(dim) != 2
        or any(type(axis) is not int or axis < -ndim or axis >= ndim for axis in dim)
    ):
        raise ValueError(f"unsupported quantization dim: {dim} for {ndim}D input")
    first, second = (axis % ndim for axis in dim)
    if first == second:
        raise ValueError(f"expected two distinct quantization axes, got {dim}")
    return first, second


def _get_quant_block_size(scaling_type: int) -> tuple[int, int]:
    from torch.nn.functional import ScalingType

    if scaling_type == ScalingType.BlockWise1x32.value:
        return (1, 32)
    if scaling_type == ScalingType.BlockWise1x16.value:
        return (1, 16)
    raise ValueError(f"unsupported quantization scaling type: {scaling_type}")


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


def _validate_quantize_tensor_inputs(
    quant_format: _TensorQuantFormat,
    input: torch.Tensor,
    dim: list[int] | tuple[int, int],
    swizzle_type: int,
    square: bool,
    dual: bool,
    *,
    allowed_swizzles: tuple[int, ...] | None = None,
) -> tuple[int, int]:
    from torch.nn.functional import SwizzleType

    if quant_format in (_TensorQuantFormat.MXFP4, _TensorQuantFormat.NVFP4):
        torch._check_value(
            not square,
            lambda: f"{quant_format.value.upper()} does not support square scaling",
        )
    axes = normalize_quantize_dim(dim, input.ndim)
    if allowed_swizzles is not None:
        torch._check_value(
            swizzle_type in allowed_swizzles,
            lambda: "unsupported swizzle type",
        )
    elif dual:
        torch._check_value(
            swizzle_type == SwizzleType.SWIZZLE_32_4_4.value,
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
    *,
    allowed_swizzles: tuple[int, ...] | None = None,
) -> tuple[int, int]:
    return _validate_quantize_tensor_inputs(
        quant_format,
        input,
        dim,
        swizzle_type,
        scaling_type_use_square_block_size,
        False,
        allowed_swizzles=allowed_swizzles,
    )


def _quantize_tensor_dual_validate_inputs(
    quant_format: _TensorQuantFormat,
    input: torch.Tensor,
    dim: list[int] | tuple[int, int],
    swizzle_type: int,
    scaling_type_use_square_block_size: bool,
    *,
    allowed_swizzles: tuple[int, ...] | None = None,
) -> tuple[int, int]:
    return _validate_quantize_tensor_inputs(
        quant_format,
        input,
        dim,
        swizzle_type,
        scaling_type_use_square_block_size,
        True,
        allowed_swizzles=allowed_swizzles,
    )


@wrap
def _split_precalculated_scales(
    precalculated_scale: (
        list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]] | None
    ),
) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None]:
    if precalculated_scale is None:
        return None, None
    if isinstance(precalculated_scale, list):
        precalculated_scale = (precalculated_scale, precalculated_scale)
    if isinstance(precalculated_scale, tuple) and len(precalculated_scale) == 2:
        for scales in precalculated_scale:
            if not isinstance(scales, list):
                break
            for scale in scales:
                if not isinstance(scale, torch.Tensor):
                    raise ValueError("precalculated_scale lists must contain tensors")
        else:
            return precalculated_scale
    raise ValueError(
        "precalculated_scale must be a single list [scale] shared by both "
        "orientations or a pair of lists ([scale_first], [scale_reverse])"
    )


def _validate_precalculated_scales(
    quant_format: _TensorQuantFormat,
    input: torch.Tensor,
    axes: tuple[int, int],
    scales: list[torch.Tensor] | None,
    *,
    name: str = "precalculated_scale",
) -> None:
    if quant_format != _TensorQuantFormat.NVFP4:
        torch._check_value(
            scales is None, lambda: "MXFP quantization does not use precalculated_scale"
        )
        return
    if scales is None:
        raise ValueError(f"NVFP4 requires {name} to be supplied")
    if len(scales) != 1:
        raise ValueError(
            f"{name} must contain exactly one tensor for NVFP4; got {len(scales)}"
        )
    scale = scales[0]
    if not isinstance(scale, torch.Tensor):
        raise ValueError(f"{name} must contain a tensor")
    torch._check_value(
        scale.dtype == torch.float32,
        lambda: f"{name} must have dtype float32",
    )
    torch._check_value(
        scale.device == input.device,
        lambda: f"{name} must be on the input device",
    )
    torch._check_value(
        scale.ndim <= input.ndim,
        lambda: f"{name} must be broadcastable to input",
    )
    shape = (1,) * (input.ndim - scale.ndim) + tuple(scale.shape)
    for axis, (size, input_size) in enumerate(zip(shape, input.shape)):
        if axis in axes:
            torch._check_value(
                size == 1,
                lambda: f"{name} must be singleton along both quantization axes",
            )
        else:
            torch._check_value(
                (size == 1) | (size == input_size),
                lambda: f"{name} must be broadcastable to input",
            )
