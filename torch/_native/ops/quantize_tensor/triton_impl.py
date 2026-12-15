import torch
from torch.utils._quantize_tensor_validation import (
    _get_quant_format,
    _quantize_tensor_dual_validate_inputs,
    _quantize_tensor_validate_inputs,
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
) -> tuple[tuple[int, int], tuple[int, int]]:
    quant_format = _get_quant_format(qdata_dtype, scaling_algorithm, scaling_type)
    torch._check_value(
        input.dtype in (torch.float16, torch.bfloat16, torch.float32),
        lambda: "quantize_tensor supports only fp16, bf16, and fp32 input",
    )
    square = scaling_type_use_square_block_size
    if dual:
        axes = _quantize_tensor_dual_validate_inputs(
            quant_format, input, dim, swizzle_type, square
        )
    else:
        axes = _quantize_tensor_validate_inputs(
            quant_format, input, dim, swizzle_type, square
        )
    # Dual quantizes along both axes, even when each scale covers only 1x32.
    axes_to_check = axes if dual or square else axes[1:]
    for axis in axes_to_check:
        size = input.shape[axis]
        torch._check_value(
            size % 32 == 0,
            lambda: f"quantized axis {axis} must be divisible by 32; got size {size}",
        )
    return axes, (32, 32) if square else (1, 32)


def _quantize_tensor_xpu_impl(
    input: torch.Tensor,
    dim: list[int],
    scaling_type: int,
    qdata_dtype: torch.dtype,
    scaling_algorithm: int,
    swizzle_type: int,
    scaling_type_use_square_block_size: bool = False,
) -> list[torch.Tensor]:
    axes, block_shape = _validate_blockscaled_xpu(
        input,
        dim,
        scaling_type,
        qdata_dtype,
        scaling_algorithm,
        swizzle_type,
        scaling_type_use_square_block_size,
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
    )
    return _blockscaled_impl_dual(input, axes, qdata_dtype, block_shape)


def register_to_dispatch() -> None:
    if torch.xpu._is_compiled():
        for name, impl in (
            ("_quantize_tensor", _quantize_tensor_xpu_impl),
            ("_quantize_tensor_dual", _quantize_tensor_dual_xpu_impl),
        ):
            tu.register_op_override(
                "aten", name, "XPU", cond=None, impl=impl, unconditional_override=True
            )
