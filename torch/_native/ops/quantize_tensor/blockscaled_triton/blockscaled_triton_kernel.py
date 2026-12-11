import torch
import triton
from triton import language as tl

from ....triton import ConstTensorWrapper


_QDATA_TYPES = {torch.float8_e4m3fn: tl.float8e4nv}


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
def _e8m0_scale(amax_bits, QDATA_DTYPE: tl.constexpr):
    tl.static_assert(QDATA_DTYPE == tl.float8e4nv, "unsupported quantized dtype")
    nonfinite = amax_bits >= 0x7F800000
    descale = amax_bits.to(tl.float32, bitcast=True) * (1.0 / 448.0)
    bits = descale.to(tl.uint32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    scale = exponent + tl.where(exponent == 0, mantissa > 0x400000, mantissa != 0)
    reciprocal_bits = (254 - tl.where(nonfinite, 0, scale)) << 23
    reciprocal = reciprocal_bits.to(tl.float32, bitcast=True)
    return tl.where(nonfinite, 0xFF, scale), reciprocal, nonfinite


@triton.jit
def _quantize_qbytes(values, reciprocal, nonfinite, QDATA_DTYPE: tl.constexpr):
    qdata = (values * reciprocal).to(QDATA_DTYPE, fp_downcast_rounding="rtne")
    return tl.where(nonfinite, 0x7F, qdata.to(tl.uint8, bitcast=True))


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
    QDATA_DTYPE: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64) * GROUPS_PER_PROGRAM + tl.arange(
        0, GROUPS_PER_PROGRAM
    )
    row = group // groups_per_row
    col = (group % groups_per_row) * BLOCK_SIZE
    offset = (row % rows) * row_stride + col * quant_stride
    offset += _batch_offset(row // rows, batch_shape, batch_strides)

    lane = tl.arange(0, BLOCK_SIZE)
    valid = group < num_groups
    values = tl.load(
        Input + offset[:, None] + lane[None, :] * quant_stride,
        valid[:, None],
        other=0,
    ).to(tl.float32)

    amax = tl.max(_magnitude_bits(values), axis=1)
    scale, reciprocal, nonfinite = _e8m0_scale(amax, QDATA_DTYPE)
    qbytes = _quantize_qbytes(values, reciprocal[:, None], nonfinite[:, None], QDATA_DTYPE)
    tl.store(QData + group[:, None] * BLOCK_SIZE + lane[None, :], qbytes, valid[:, None])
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
    QDATA_DTYPE: tl.constexpr,
    DUAL: tl.constexpr,
):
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
    ).to(tl.float32)
    magnitude = _magnitude_bits(values)
    rows = row_tiles * BLOCK_ROWS
    cols = col_tiles * BLOCK_COLS
    out_row = batch * rows + row
    out_col = batch * cols + col

    row_max = tl.max(magnitude, axis=1)
    if DUAL:
        scale, reciprocal, nonfinite = _e8m0_scale(row_max, QDATA_DTYPE)
        qbytes = _quantize_qbytes(values, reciprocal[:, None], nonfinite[:, None], QDATA_DTYPE)
    else:
        scale, reciprocal, nonfinite = _e8m0_scale(tl.max(row_max, axis=0), QDATA_DTYPE)
        qbytes = _quantize_qbytes(values, reciprocal, nonfinite, QDATA_DTYPE)
    tl.store(QData + out_row[:, None] * cols + col[None, :], qbytes)
    tl.store(Scales + out_row * col_tiles + tile_col, scale)

    if DUAL:
        scale, reciprocal, nonfinite = _e8m0_scale(tl.max(magnitude, axis=0), QDATA_DTYPE)
        qbytes = _quantize_qbytes(values, reciprocal[None, :], nonfinite[None, :], QDATA_DTYPE)
        tl.store(QDataReverse + out_col[None, :] * rows + row[:, None], qbytes)
        tl.store(ScalesReverse + out_col * row_tiles + tile_row, scale)


def quantize_blockscaled(
    input: torch.Tensor, qdata: torch.Tensor, scales: torch.Tensor, block_size: int
) -> None:
    groups_per_program = 4
    groups = scales.numel()
    with torch.get_device_module(input.device).device(input.device):
        _quantize_blockscaled_kernel[(triton.cdiv(groups, groups_per_program),)](
            ConstTensorWrapper(input),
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
            _QDATA_TYPES[qdata.dtype],
            enable_fp_fusion=False,
        )


def quantize_blockscaled_tiled(
    input: torch.Tensor,
    qdata: torch.Tensor,
    scales: torch.Tensor,
    tile_shape: tuple[int, int],
    *,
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
            ConstTensorWrapper(input),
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
            _QDATA_TYPES[qdata.dtype],
            qdata_reverse is not None,
            enable_fp_fusion=False,
        )
