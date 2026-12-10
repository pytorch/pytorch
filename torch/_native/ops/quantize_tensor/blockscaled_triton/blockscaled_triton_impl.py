import torch
from torch.utils._quantize_tensor_validation import normalize_quantize_dim


def _prepare_blockscaled(
    input: torch.Tensor,
    dim: list[int],
    qdata_dtype: torch.dtype,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    axes = normalize_quantize_dim(dim, input.ndim)
    batch_axes = tuple(axis for axis in range(input.ndim) if axis not in axes)
    order = (*batch_axes, *axes)
    inverse = tuple(order.index(axis) for axis in range(input.ndim))
    matrix = input.permute(order)
    torch._check_value(
        matrix.shape[-1] % block_size == 0,
        lambda: f"quantized axis {axes[-1]} must be divisible by {block_size}",
    )
    qdata = matrix.new_empty(matrix.shape, dtype=qdata_dtype)
    scales = matrix.new_empty(
        (*matrix.shape[:-1], matrix.shape[-1] // block_size),
        dtype=torch.float8_e8m0fnu,
    )
    return matrix, qdata, scales, inverse


def infer_blockscaled_outputs(
    input: torch.Tensor,
    dim: list[int],
    qdata_dtype: torch.dtype,
    block_size: int,
) -> list[torch.Tensor]:
    _, qdata, scales, inverse = _prepare_blockscaled(input, dim, qdata_dtype, block_size)
    return [qdata.permute(inverse), scales.permute(inverse)]


def _blockscaled_impl(
    input: torch.Tensor,
    dim: list[int],
    qdata_dtype: torch.dtype,
    block_size: int,
) -> list[torch.Tensor]:
    matrix, qdata, scales, inverse = _prepare_blockscaled(
        input, dim, qdata_dtype, block_size
    )
    if matrix.numel():
        from .blockscaled_triton_kernel import quantize_blockscaled

        quantize_blockscaled(matrix.resolve_neg(), qdata, scales, block_size)
    return [qdata.permute(inverse), scales.permute(inverse)]


def _blockscaled_impl_dual(
    input: torch.Tensor,
    dim: list[int],
    qdata_dtype: torch.dtype,
    block_size: int,
) -> list[torch.Tensor]:
    matrix, qdata, scales, inverse = _prepare_blockscaled(
        input, dim, qdata_dtype, block_size
    )
    _, qdata_rev, scales_rev, inverse_rev = _prepare_blockscaled(
        input, dim[::-1], qdata_dtype, block_size
    )
    if matrix.numel():
        from .blockscaled_triton_kernel import quantize_blockscaled_dual

        quantize_blockscaled_dual(
            matrix.resolve_neg(), qdata, scales, qdata_rev, scales_rev, block_size
        )
    return [
        qdata.permute(inverse),
        scales.permute(inverse),
        qdata_rev.permute(inverse_rev),
        scales_rev.permute(inverse_rev),
    ]
