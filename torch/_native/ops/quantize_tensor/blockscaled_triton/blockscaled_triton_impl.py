import torch


def _prepare_blockscaled(
    input: torch.Tensor,
    axes: tuple[int, int],
    qdata_dtype: torch.dtype,
    block_shape: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    _, block_cols = block_shape
    batch_axes = tuple(axis for axis in range(input.ndim) if axis not in axes)
    order = (*batch_axes, *axes)
    inverse = tuple(order.index(axis) for axis in range(input.ndim))
    matrix = input.permute(order)
    for axis, block in zip(axes, block_shape, strict=True):
        torch._check_value(
            input.shape[axis] % block == 0,
            lambda: f"quantized axis {axis} must be divisible by {block}",
        )
    qdata = matrix.new_empty(matrix.shape, dtype=qdata_dtype)
    scales = matrix.new_empty(
        # Expand the outer tile axis so scaled_mm sees one scale per row.
        (*matrix.shape[:-1], matrix.shape[-1] // block_cols),
        dtype=torch.float8_e8m0fnu,
    )
    return matrix, qdata, scales, inverse


def infer_blockscaled_outputs(
    input: torch.Tensor,
    axes: tuple[int, int],
    qdata_dtype: torch.dtype,
    block_shape: tuple[int, int],
) -> list[torch.Tensor]:
    _, qdata, scales, inverse = _prepare_blockscaled(input, axes, qdata_dtype, block_shape)
    return [qdata.permute(inverse), scales.permute(inverse)]


def _blockscaled_impl(
    input: torch.Tensor,
    axes: tuple[int, int],
    qdata_dtype: torch.dtype,
    block_shape: tuple[int, int],
) -> list[torch.Tensor]:
    matrix, qdata, scales, inverse = _prepare_blockscaled(
        input, axes, qdata_dtype, block_shape
    )
    if matrix.numel():
        from .blockscaled_triton_kernel import (
            quantize_blockscaled,
            quantize_blockscaled_tiled,
        )

        if block_shape[0] == 1:
            quantize_blockscaled(matrix.resolve_neg(), qdata, scales, block_shape[1])
        else:
            quantize_blockscaled_tiled(matrix.resolve_neg(), qdata, scales, block_shape)
    return [qdata.permute(inverse), scales.permute(inverse)]


def _blockscaled_impl_dual(
    input: torch.Tensor,
    axes: tuple[int, int],
    qdata_dtype: torch.dtype,
    block_shape: tuple[int, int],
) -> list[torch.Tensor]:
    matrix, qdata, scales, inverse = _prepare_blockscaled(
        input, axes, qdata_dtype, block_shape
    )
    _, qdata_rev, scales_rev, inverse_rev = _prepare_blockscaled(
        input, (axes[1], axes[0]), qdata_dtype, block_shape
    )
    if matrix.numel():
        from .blockscaled_triton_kernel import quantize_blockscaled_tiled

        quantize_blockscaled_tiled(
            matrix.resolve_neg(),
            qdata,
            scales,
            (block_shape[1], block_shape[1]),
            qdata_reverse=qdata_rev,
            scales_reverse=scales_rev,
        )
    return [
        qdata.permute(inverse),
        scales.permute(inverse),
        qdata_rev.permute(inverse_rev),
        scales_rev.permute(inverse_rev),
    ]
