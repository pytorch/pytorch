from enum import Enum

import torch


class _TensorQuantFormat(Enum):
    # A private enum to help keep quantization validation sane
    # TODO(future PR): also use this for F.scaled_mm and F.scaled_grouped_mm
    MXFP8 = "mxfp8"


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


def _get_quant_format(
    qdata_dtype: torch.dtype, scaling_algorithm: int, scaling_type: int
) -> _TensorQuantFormat:
    from torch.nn.functional import ScalingAlgorithm, ScalingType

    if (
        qdata_dtype == torch.float8_e4m3fn
        and scaling_algorithm == ScalingAlgorithm.MXFP_E8M0_RU.value
        and scaling_type == ScalingType.BlockWise1x32.value
    ):
        return _TensorQuantFormat.MXFP8
    raise ValueError(
        "unsupported quantization format for "
        f"qdata_dtype={qdata_dtype}, scaling_algorithm={scaling_algorithm}, "
        f"scaling_type={scaling_type}"
    )


def _validate_mxfp8_inputs(
    quant_format: _TensorQuantFormat,
    input: torch.Tensor,
    dim: list[int] | tuple[int, int],
    swizzle_type: int,
    square: bool,
    dual: bool,
) -> tuple[int, int]:
    from torch.nn.functional import SwizzleType

    if quant_format != _TensorQuantFormat.MXFP8:
        raise AssertionError(f"Unsupported {quant_format=}")
    torch._check_value(
        input.layout == torch.strided,
        lambda: "quantize_tensor requires a strided input",
    )
    axes = normalize_quantize_dim(dim, input.ndim)
    swizzled = swizzle_type == SwizzleType.SWIZZLE_32_4_4.value
    if dual:
        from torch._subclasses.fake_tensor import maybe_get_fake_device

        device = maybe_get_fake_device(input) or input.device
        xpu = device.type == "xpu"
        torch._check_value(
            swizzle_type == SwizzleType.NO_SWIZZLE.value
            if xpu
            else swizzled,
            lambda: (
                "dual mxfp8 quantization on XPU requires NO_SWIZZLE"
                if xpu
                else "dual mxfp8 quantization currently requires SWIZZLE_32_4_4"
            ),
        )
        torch._check_value(
            not square,
            lambda: "dual mxfp8 quantization does not yet support 32x32 MXFP8 scaling",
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
    return _validate_mxfp8_inputs(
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
    return _validate_mxfp8_inputs(
        quant_format,
        input,
        dim,
        swizzle_type,
        scaling_type_use_square_block_size,
        True,
    )
