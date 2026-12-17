import torch
from torch.utils._quantize_tensor_validation import (
    _get_quant_block_size,
    _get_quant_format,
    _quantize_tensor_dual_validate_inputs,
    _quantize_tensor_validate_inputs,
    _TensorQuantFormat,
)

from ... import triton_utils as tu
from .blockscaled_triton.blockscaled_triton_impl import (
    _blockscaled_impl,
    _blockscaled_impl_dual,
)


def _validate_blockscaled_xpu(
    input: torch.Tensor,
    dim: list[int],
    scaling_type: int,
    qdata_dtype: torch.dtype,
    scaling_algorithm: int,
    swizzle_type: int,
    scaling_type_use_square_block_size: bool,
    *,
    dual: bool = False,
    precalculated_scale: list[torch.Tensor] | None = None,
    precalculated_scale_reverse: list[torch.Tensor] | None = None,
) -> tuple[tuple[int, int], tuple[int, int]]:
    from torch.nn.functional import SwizzleType

    op_name = "quantize_tensor_dual" if dual else "quantize_tensor"
    torch._check_value(
        input.dtype in (torch.float16, torch.bfloat16, torch.float32),
        lambda: f"{op_name} supports only fp16, bf16, and fp32 input",
    )
    quant_format = _get_quant_format(qdata_dtype, scaling_algorithm, scaling_type)
    torch._check_value(
        quant_format != _TensorQuantFormat.NVFP4,
        lambda: f"{op_name} on XPU does not support NVFP4",
    )
    torch._check_value(
        precalculated_scale is None and precalculated_scale_reverse is None,
        lambda: "MXFP quantization does not use precalculated_scale",
    )
    torch._check_value(
        input.layout == torch.strided,
        lambda: f"{op_name} requires a strided input",
    )
    outer_block_size, inner_block_size = _get_quant_block_size(scaling_type)
    square = scaling_type_use_square_block_size
    if square:
        outer_block_size = inner_block_size
    torch._check_value(
        swizzle_type == SwizzleType.NO_SWIZZLE.value,
        lambda: f"{op_name} on XPU requires NO_SWIZZLE",
    )
    xpu_swizzles = (SwizzleType.NO_SWIZZLE.value,)
    if dual:
        axes = _quantize_tensor_dual_validate_inputs(
            quant_format,
            input,
            dim,
            swizzle_type,
            square,
            allowed_swizzles=xpu_swizzles,
        )
    else:
        axes = _quantize_tensor_validate_inputs(
            quant_format,
            input,
            dim,
            swizzle_type,
            square,
            allowed_swizzles=xpu_swizzles,
        )
    # Dual uses the inner block size along both axes, one per direction.
    axes_to_check = axes if dual or square else axes[1:]
    for axis in axes_to_check:
        size = input.shape[axis]
        torch._check_value(
            size % inner_block_size == 0,
            lambda: f"quantized axis {axis} must be divisible by {inner_block_size}; got size {size}",
        )
    return axes, (outer_block_size, inner_block_size)


def _quantize_tensor_xpu_impl(
    input: torch.Tensor,
    dim: list[int],
    scaling_type: int,
    qdata_dtype: torch.dtype,
    scaling_algorithm: int,
    swizzle_type: int,
    scaling_type_use_square_block_size: bool = False,
    precalculated_scale: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    axes, block_shape = _validate_blockscaled_xpu(
        input,
        dim,
        scaling_type,
        qdata_dtype,
        scaling_algorithm,
        swizzle_type,
        scaling_type_use_square_block_size,
        precalculated_scale=precalculated_scale,
    )
    return _blockscaled_impl(input, axes, qdata_dtype, block_shape)


def _quantize_tensor_dual_xpu_impl(
    input: torch.Tensor,
    dim: list[int],
    scaling_type: int,
    qdata_dtype: torch.dtype,
    scaling_algorithm: int,
    swizzle_type: int,
    scaling_type_use_square_block_size: bool = False,
    precalculated_scale: list[torch.Tensor] | None = None,
    precalculated_scale_reverse: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    axes, block_shape = _validate_blockscaled_xpu(
        input,
        dim,
        scaling_type,
        qdata_dtype,
        scaling_algorithm,
        swizzle_type,
        scaling_type_use_square_block_size,
        dual=True,
        precalculated_scale=precalculated_scale,
        precalculated_scale_reverse=precalculated_scale_reverse,
    )
    return _blockscaled_impl_dual(input, axes, qdata_dtype, block_shape)


_XPU_TRITON_MIN_VERSION = (3, 9)


def _xpu_triton_version_ok() -> bool:
    if tu.check_native_version_skip():
        return True
    version = tu.runtime_version()
    return (
        version is not None
        and (version.major, version.minor) >= _XPU_TRITON_MIN_VERSION
    )


def register_to_dispatch() -> None:
    if torch.xpu._is_compiled() and _xpu_triton_version_ok():
        for name, impl in (
            ("_quantize_tensor", _quantize_tensor_xpu_impl),
            ("_quantize_tensor_dual", _quantize_tensor_dual_xpu_impl),
        ):
            tu.register_op_override(
                "aten", name, "XPU", cond=None, impl=impl, unconditional_override=True
            )
