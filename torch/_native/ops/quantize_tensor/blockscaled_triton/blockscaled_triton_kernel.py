import triton
from triton import language as tl

import torch

from ....triton import ConstTensorWrapper


@triton.jit
def _batch_offset(batch, batch_shape, batch_strides):
    offset = 0
    for i in tl.static_range(len(batch_shape) - 1, -1, -1):
        offset += (batch % batch_shape[i]) * batch_strides[i]
        batch //= batch_shape[i]
    return offset


@triton.jit
def _magnitude_bits(values):
    # Unsigned magnitude bits order finite inputs and propagate any NaN or Inf.
    return values.to(tl.uint32, bitcast=True) & 0x7FFFFFFF


@triton.jit
def _to_fp32(values):
    if values.dtype == tl.uint16:
        # BF16 bits occupy the upper half of the equivalent FP32 value.
        return (values.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    else:
        return values.to(tl.float32)


@triton.jit
def _e8m0_scale(amax_bits, PACK_FP4: tl.constexpr):
    max_pos: tl.constexpr = 6.0 if PACK_FP4 else 448.0
    nonfinite = amax_bits >= 0x7F800000
    descale = amax_bits.to(tl.float32, bitcast=True) * (1.0 / max_pos)
    bits = descale.to(tl.uint32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    scale = exponent + tl.where(exponent == 0, mantissa > 0x400000, mantissa != 0)
    reciprocal_bits = (254 - tl.where(nonfinite, 0, scale)) << 23
    # Decode the nonfinite E8M0 reciprocal as NaN before scaling the data.
    reciprocal_bits = tl.where(nonfinite, 0x7FC00000, reciprocal_bits)
    reciprocal = reciprocal_bits.to(tl.float32, bitcast=True)
    return tl.where(nonfinite, 0xFF, scale).to(tl.uint8), reciprocal


@triton.jit
def _pack_fp4(values):
    mag_bits = _magnitude_bits(values)
    mag = mag_bits.to(tl.float32, bitcast=True)
    # Alternate strict and inclusive midpoint comparisons for ties to even.
    lo = tl.where(mag >= 0.75, tl.where(mag > 1.25, 3, 2), mag > 0.25)
    hi = tl.where(mag >= 3.5, tl.where(mag > 5.0, 7, 6), 4 + (mag > 2.5))
    magnitude = tl.where(mag >= 1.75, hi, lo)
    sign = (values.to(tl.uint32, bitcast=True) >> 28) & 8
    nibbles = tl.where(mag_bits > 0x7F800000, 7, magnitude | sign).to(tl.uint8)
    even, odd = tl.split(nibbles.reshape((values.shape[0], values.shape[1] // 2, 2)))
    return even | (odd << 4)


@triton.jit
def _quantize_qbytes(values, reciprocal, PACK_FP4: tl.constexpr):
    scaled = values * reciprocal
    if PACK_FP4:
        return _pack_fp4(scaled)
    else:
        qdata = scaled.to(tl.float8e4nv, fp_downcast_rounding="rtne")
        return qdata.to(tl.uint8, bitcast=True)


@triton.jit
def _quantize_blockscaled_kernel(
    Input,
    QData,
    Scales,
    num_groups,
    rows,
    groups_per_row,
    row_stride,
    quant_stride,
    batch_shape,
    batch_strides,
    BLOCK_SIZE: tl.constexpr,
    GROUPS_PER_PROGRAM: tl.constexpr,
    PACK_FP4: tl.constexpr,
):
    PACK: tl.constexpr = 2 if PACK_FP4 else 1
    group = tl.program_id(0).to(tl.int64) * GROUPS_PER_PROGRAM + tl.arange(
        0, GROUPS_PER_PROGRAM
    )
    row = group // groups_per_row
    col = (group % groups_per_row) * BLOCK_SIZE
    offset = (row % rows) * row_stride + col * quant_stride
    offset += _batch_offset(row // rows, batch_shape, batch_strides)

    lane = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    valid = group < num_groups
    values = tl.load(
        Input + offset[:, None] + lane[None, :] * quant_stride,
        valid[:, None],
        other=0,
    )
    values = _to_fp32(values)

    amax = tl.max(_magnitude_bits(values), axis=1)
    scale, reciprocal = _e8m0_scale(amax, PACK_FP4)
    qbytes = _quantize_qbytes(values, reciprocal[:, None], PACK_FP4)
    byte = (
        group[:, None] * (BLOCK_SIZE // PACK)
        + tl.arange(0, BLOCK_SIZE // PACK)[None, :]
    )
    tl.store(QData + byte, qbytes, valid[:, None])
    tl.store(Scales + group, scale, valid)


@triton.jit
def _quantize_blockscaled_tiled_kernel(
    Input,
    QData,
    Scales,
    QDataReverse,
    ScalesReverse,
    row_tiles,
    col_tiles,
    row_stride,
    col_stride,
    batch_shape,
    batch_strides,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    PACK_FP4: tl.constexpr,
    DUAL: tl.constexpr,
    SQUARE: tl.constexpr,
):
    tl.static_assert(not (SQUARE and PACK_FP4), "MXFP4 does not support square scaling")
    PACK: tl.constexpr = 2 if PACK_FP4 else 1
    row_tiles = tl.full((), row_tiles, tl.int64)
    col_tiles = tl.full((), col_tiles, tl.int64)
    tile = tl.program_id(0).to(tl.int64)
    tile_col = tile % col_tiles
    tile_row = (tile // col_tiles) % row_tiles
    batch = tile // (row_tiles * col_tiles)
    row = tile_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tile_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    offset = _batch_offset(batch, batch_shape, batch_strides)

    values = tl.load(
        Input + offset + row[:, None] * row_stride + col[None, :] * col_stride
    )
    values = _to_fp32(values)
    magnitude = _magnitude_bits(values)
    rows = row_tiles * BLOCK_ROWS
    cols = col_tiles * BLOCK_COLS
    out_row = batch * rows + row
    out_col = batch * cols + col

    row_max = tl.max(magnitude, axis=1)
    if SQUARE:
        scale, reciprocal = _e8m0_scale(tl.max(row_max, axis=0), PACK_FP4)
        qbytes = _quantize_qbytes(values, reciprocal, PACK_FP4)
    else:
        scale, reciprocal = _e8m0_scale(row_max, PACK_FP4)
        qbytes = _quantize_qbytes(values, reciprocal[:, None], PACK_FP4)
    byte_col = tile_col * (BLOCK_COLS // PACK) + tl.arange(0, BLOCK_COLS // PACK)
    tl.store(QData + out_row[:, None] * (cols // PACK) + byte_col[None, :], qbytes)
    tl.store(Scales + out_row * col_tiles + tile_col, scale)

    if DUAL:
        if SQUARE:
            qbytes_reverse = tl.trans(qbytes)
        else:
            scale, reciprocal = _e8m0_scale(tl.max(magnitude, axis=0), PACK_FP4)
            qbytes_reverse = _quantize_qbytes(
                tl.trans(values), reciprocal[:, None], PACK_FP4
            )
        byte_row = tile_row * (BLOCK_ROWS // PACK) + tl.arange(0, BLOCK_ROWS // PACK)
        tl.store(
            QDataReverse + out_col[:, None] * (rows // PACK) + byte_row[None, :],
            qbytes_reverse,
        )
        tl.store(ScalesReverse + out_col * row_tiles + tile_row, scale)


def _input_ptr(input: torch.Tensor) -> ConstTensorWrapper:
    # Use a bitwise widening conversion on targets without native BF16 conversion.
    if input.dtype == torch.bfloat16:
        input = input.view(torch.uint16)
    return ConstTensorWrapper(input)


def quantize_blockscaled(
    input: torch.Tensor, qdata: torch.Tensor, scales: torch.Tensor, block_size: int
) -> None:
    groups_per_program = 4
    groups = scales.numel()
    with torch.get_device_module(input.device).device(input.device):
        _quantize_blockscaled_kernel[(triton.cdiv(groups, groups_per_program),)](
            _input_ptr(input),
            qdata.view(torch.uint8),
            scales.view(torch.uint8),
            groups,
            input.size(-2),
            scales.size(-1),
            input.stride(-2),
            input.stride(-1),
            input.shape[:-2],
            input.stride()[:-2],
            block_size,
            groups_per_program,
            qdata.dtype == torch.float4_e2m1fn_x2,
            enable_fp_fusion=False,
        )


def quantize_blockscaled_tiled(
    input: torch.Tensor,
    qdata: torch.Tensor,
    scales: torch.Tensor,
    tile_shape: tuple[int, int],
    *,
    square: bool,
    qdata_reverse: torch.Tensor | None = None,
    scales_reverse: torch.Tensor | None = None,
) -> None:
    from math import prod

    rows, cols = input.shape[-2:]
    block_rows, block_cols = tile_shape
    row_blocks = rows // block_rows
    col_blocks = cols // block_cols
    batch_shape = input.shape[:-2]
    num_tiles = prod(batch_shape) * row_blocks * col_blocks
    with torch.get_device_module(input.device).device(input.device):
        _quantize_blockscaled_tiled_kernel[(num_tiles,)](
            _input_ptr(input),
            qdata.view(torch.uint8),
            scales.view(torch.uint8),
            qdata_reverse.view(torch.uint8) if qdata_reverse is not None else None,
            scales_reverse.view(torch.uint8) if scales_reverse is not None else None,
            row_blocks,
            col_blocks,
            input.stride(-2),
            input.stride(-1),
            batch_shape,
            input.stride()[:-2],
            block_rows,
            block_cols,
            qdata.dtype == torch.float4_e2m1fn_x2,
            qdata_reverse is not None,
            square,
            enable_fp_fusion=False,
        )
