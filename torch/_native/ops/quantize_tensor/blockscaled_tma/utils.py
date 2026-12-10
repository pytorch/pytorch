"""Shared helpers for handwritten CuTe DSL quantization kernels."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, llvm, nvvm, vector
from cutlass.cutlass_dsl import dsl_user_op, T

from torch._vendor.quack.blockscaled.quantize_utils import FLT_MAX, QUANT_DTYPE_MAX

from .blockscaled_tma_plan import _NVFP4_SCALING_ALGORITHM


def _ceil_div(
    num: int | cutlass.Int32 | cutlass.Int64,
    den: int | cutlass.Int32 | cutlass.Int64 | cutlass.Constexpr,
) -> int | cutlass.Int32 | cutlass.Int64:
    # Avoid overflowing a fixed-width numerator close to its maximum value.
    return num // den + (num % den != 0)


@dsl_user_op
def view_as(
    x: cutlass.Numeric,
    dtype: type[cutlass.Numeric],
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Numeric:
    """Bitcast one scalar to another scalar of equal width."""
    if type(x).width != dtype.width:
        raise AssertionError(
            f"expected equal bit widths, got {type(x).width} and {dtype.width}"
        )
    # bitcast wants a signed IR type even for unsigned CUTLASS types.
    dst_type = (
        T.i(dtype.width)
        if ir.IntegerType.isinstance(dtype.mlir_type)
        else dtype.mlir_type
    )
    return dtype(arith.bitcast(dst_type, x.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def unpack(
    x: cutlass.Numeric,
    dtype: type[cutlass.Numeric],
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> tuple[cutlass.Numeric, ...]:
    """Unpack an integer carrier into a tuple of scalar values."""
    x = cute.typing.as_numeric(x)
    carrier_dtype = type(x)
    if not ir.IntegerType.isinstance(carrier_dtype.mlir_type):
        raise AssertionError(f"expected an integer carrier, got {carrier_dtype}")
    if carrier_dtype.width % dtype.width != 0:
        raise AssertionError(
            f"expected carrier width divisible by {dtype.width}, got {carrier_dtype.width}"
        )
    num_lanes = carrier_dtype.width // dtype.width
    # Integer vector lanes avoid a compiler crash with vector<N x FP8> (NVIDIA/cutlass#3342).
    lanes = llvm.bitcast(
        T.vector(num_lanes, T.i(dtype.width)),
        x.ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return tuple(
        view_as(
            cute.typing.as_numeric(
                vector.extract(
                    lanes,
                    dynamic_position=[],
                    static_position=[i],
                    loc=loc,
                    ip=ip,
                )
            ),
            dtype,
            loc=loc,
            ip=ip,
        )
        for i in range(num_lanes)
    )


@dsl_user_op
def pack(
    *values: cutlass.Numeric,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Numeric:
    """Pack same-typed scalar values into an integer carrier."""
    if len(values) == 0:
        raise AssertionError("expected at least one value, got 0")
    lane_dtype = type(values[0])
    if any(type(value) is not lane_dtype for value in values):
        raise AssertionError(
            f"expected all values of type {lane_dtype}, got {tuple(type(value) for value in values)}"
        )
    lane_type = T.i(lane_dtype.width)
    lanes = vector.from_elements(
        T.vector(len(values), lane_type),
        tuple(
            arith.bitcast(
                lane_type,
                value.ir_value(loc=loc, ip=ip),
                loc=loc,
                ip=ip,
            )
            for value in values
        ),
        loc=loc,
        ip=ip,
    )
    packed_width = len(values) * lane_dtype.width
    packed = llvm.bitcast(T.i(packed_width), lanes, loc=loc, ip=ip)
    return cute.typing.as_numeric(packed)


@dsl_user_op
def _cvt_f32_to_ue8m0(
    x: cutlass.Float32,
    *,
    rounding_mode: nvvm.FPRoundingMode,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Float8E8M0FNU:
    """Convert x to a single E8M0 value without saturation (high input 0.0)."""
    packed = nvvm.cvt_packfloat_f32(
        cutlass.Float32(0.0).ir_value(loc=loc, ip=ip),
        cutlass.Float32(x).ir_value(loc=loc, ip=ip),
        cutlass.Int32(0).ir_value(loc=loc, ip=ip),
        nvvm.CVTPackFloatKind.UE8M0x2,
        rnd=rounding_mode,
        sat=nvvm.SaturationModeKind.NONE,
        loc=loc,
        ip=ip,
    )
    return unpack(
        cutlass.Int32(packed),
        cutlass.Float8E8M0FNU,
        loc=loc,
        ip=ip,
    )[0]


@dsl_user_op
def _cvt_ue8m0_to_f32(
    x: cutlass.Float8E8M0FNU,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Float32:
    """Convert one E8M0 value to FP32 through the supported BF16 path."""
    x_e8m0x2 = pack(x, cutlass.Float8E8M0FNU(0), loc=loc, ip=ip)
    x_u32 = llvm.zext(T.i32(), x_e8m0x2.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    bf16x2_bits = nvvm.cvt_packfloat(
        x_u32,
        cutlass.Int32(0).ir_value(loc=loc, ip=ip),
        nvvm.CVTPackFloatKind.UE8M0x2,
        nvvm.CVTPackFloatKind.BF16x2,
        rnd=nvvm.FPRoundingMode.RN,
        sat=nvvm.SaturationModeKind.NONE,
        loc=loc,
        ip=ip,
    )
    low_bf16 = unpack(
        cutlass.Int32(bf16x2_bits),
        cutlass.BFloat16,
        loc=loc,
        ip=ip,
    )[0]
    return low_bf16.to(cutlass.Float32)


@cute.jit
def _reciprocal_scale(
    scale_e8m0: cutlass.Float8E8M0FNU,
) -> cutlass.Float32:
    scale_biased = view_as(scale_e8m0, cutlass.Uint8)
    reciprocal_biased = cutlass.Uint8(254) - scale_biased
    return _cvt_ue8m0_to_f32(view_as(reciprocal_biased, cutlass.Float8E8M0FNU))


@cute.jit
def _e8m0(
    amax: cutlass.Float32, max_pos: cutlass.Constexpr
) -> tuple[cutlass.Float32, cutlass.Uint8]:
    """Return the reciprocal FP32 scale and RCEIL E8M0 scale byte for an amax."""
    descale = amax * cutlass.Float32(1.0 / max_pos)
    scale_e8m0 = _cvt_f32_to_ue8m0(descale, rounding_mode=nvvm.FPRoundingMode.RP)
    rcp = _reciprocal_scale(scale_e8m0)
    return rcp, view_as(scale_e8m0, cutlass.Uint8)


@cute.jit
def _store_scale_bytes_as_uint(
    mScaleLogical: cute.Tensor,
    rScale: cute.Tensor,
    row: cutlass.Int64,
    col: cutlass.Int64,
    count: cutlass.Constexpr,
) -> None:
    r"""Store adjacent one-byte scale values with one naturally sized integer write.

    Args:
        mScaleLogical: Global scale tensor with the logical-to-storage layout.
        rScale: Register tensor holding the E8M0 byte values.
        row: Logical destination row.
        col: First logical destination column, aligned to ``count``.
        count: Compile-time store width in bytes; must be 1, 2, or 4.

    The explicit integer view preserves packed stores when dynamic outer extents
    prevent ``cute.copy`` from proving alignment and vectorizing the write.
    """
    flat = mScaleLogical.layout((row, col))
    # Dynamic outer extents hide this alignment from cute.copy, so use a typed packed view.
    if cutlass.const_expr(count == 1):
        mScaleLogical[(row, col)] = rScale[0]
    elif cutlass.const_expr(count == 2):
        mScalePacked = cute.make_tensor(
            cute.recast_ptr(mScaleLogical.iterator, dtype=cutlass.Uint16),
            cute.make_layout(cute.size(mScaleLogical) // 2),
        )
        rScalePacked = cute.recast_tensor(rScale, dtype=cutlass.Uint16)
        mScalePacked[flat // 2] = rScalePacked[0]
    else:
        if cutlass.const_expr(count != 4):
            raise AssertionError(f"unsupported E8M0 scale store count: {count}")
        mScalePacked = cute.make_tensor(
            cute.recast_ptr(mScaleLogical.iterator, dtype=cutlass.Uint32),
            cute.make_layout(cute.size(mScaleLogical) // 4),
        )
        rScalePacked = cute.recast_tensor(rScale, dtype=cutlass.Uint32)
        mScalePacked[flat // 4] = rScalePacked[0]


@dsl_user_op
def _cvt_rn_satfinite_e2m1x2_f32_x4(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    v4: cutlass.Float32,
    v5: cutlass.Float32,
    v6: cutlass.Float32,
    v7: cutlass.Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Uint32:
    r"""Pack eight FP32 values into four E2M1 bytes, first value in the low nibble."""
    args = [
        cutlass.Float32(x).ir_value(loc=loc, ip=ip)
        for x in (v0, v1, v2, v3, v4, v5, v6, v7)
    ]
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            args,
            "{\n\t"
            ".reg .b8 b0, b1, b2, b3;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n\t"
            "mov.b32 $0, {b0, b1, b2, b3};\n\t"
            "}",
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def _quantize_fp4_rtne(
    values: cute.TensorSSA,
    rcp: cutlass.Float32,
    value_count: cutlass.Constexpr,
) -> cute.TensorSSA:
    """Quantize an x16 or x32 FP32 group into packed E2M1 bytes with RTNE."""
    scaled = values * rcp
    qwords = cute.make_rmem_tensor(cute.make_layout(value_count // 8), cutlass.Uint32)
    for chunk in cutlass.range_constexpr(value_count // 8):
        offset = chunk * 8
        qwords[chunk] = _cvt_rn_satfinite_e2m1x2_f32_x4(
            scaled[offset + 0],
            scaled[offset + 1],
            scaled[offset + 2],
            scaled[offset + 3],
            scaled[offset + 4],
            scaled[offset + 5],
            scaled[offset + 6],
            scaled[offset + 7],
        )
    return cute.recast_tensor(qwords, dtype=cutlass.Uint8).load()


@dsl_user_op
def _cvt_rn_satfinite_e4m3x2_f32(hi, lo, *, loc=None, ip=None):
    r"""Convert two FP32 values to E4M3 with nearest-even rounding and return the low byte."""
    packed = cutlass.Uint16(
        llvm.inline_asm(
            T.i16(),
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $2;",
            "=h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )
    return cutlass.Uint8(packed & cutlass.Uint16(0xFF))


@dsl_user_op
def _cvt_e4m3_byte_to_f32(byte, *, loc=None, ip=None):
    r"""Decode an E4M3 byte to FP32 through the low half of an FP16 pair."""
    src_i16 = cutlass.Uint16(byte)
    rst_i32 = cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [src_i16.ir_value(loc=loc, ip=ip)],
            "cvt.rn.f16x2.e4m3x2 $0, $1;",
            "=r,h",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )
    lo_f16_bits = cutlass.Uint16(rst_i32 & cutlass.Uint32(0xFFFF))
    f16_val = cutlass.Float16(
        llvm.bitcast(T.f16(), lo_f16_bits.ir_value(loc=loc, ip=ip))
    )
    return cutlass.Float32(f16_val)


@cute.jit
def _nvfp4_outer_reciprocal(outer_scale: cutlass.Float32):
    # A positive subnormal scale can overflow on inversion.
    reciprocal = cutlass.Float32(0.0)
    if outer_scale != 0:
        reciprocal = cutlass.min(
            cutlass.Float32(1.0) / outer_scale, cutlass.Float32(FLT_MAX)
        )
    return reciprocal


@cute.jit
def _nvfp4_scale_e4m3(
    amax: cutlass.Float32,
    reciprocal_outer: cutlass.Float32,
    outer_scale_is_zero: cutlass.Boolean,
):
    # Allow zero and subnormal scales, matching the reference.
    local = cutlass.min(
        (amax * (1.0 / 6.0)) * reciprocal_outer,
        cutlass.Float32(448.0),
    )
    scale = _cvt_rn_satfinite_e4m3x2_f32(local, local)
    reciprocal = cutlass.min(
        reciprocal_outer / _cvt_e4m3_byte_to_f32(scale),
        cutlass.Float32(FLT_MAX),
    )
    if outer_scale_is_zero:
        reciprocal = cutlass.Float32(0.0)
    return reciprocal, scale


@cute.jit
def _blockscaled_quantize_group(
    values: cute.TensorSSA,
    value_count: cutlass.Constexpr,
    is_square_scaling: cutlass.Constexpr,
    qdata_dtype: cutlass.Constexpr,
    scaling_algorithm: cutlass.Constexpr = 0,
    reciprocal_outer: cutlass.Float32 | None = None,
    outer_scale_is_zero: cutlass.Boolean = False,
):
    """Calculate one block scale and quantize the values that share it."""
    amax = cute.math.absf(values).reduce(cute.ReductionOp.MAX, cutlass.Float32(0.0), 0)
    if cutlass.const_expr(is_square_scaling):
        amax = cute.arch.warp_reduction(
            amax,
            op=lambda x, y: cute.arch.fmax(x, y, nan=True),
            threads_in_group=value_count,
        )

    if cutlass.const_expr(qdata_dtype == cutlass.Float4E2M1FN):
        if cutlass.const_expr(scaling_algorithm == _NVFP4_SCALING_ALGORITHM):
            reciprocal, scale = _nvfp4_scale_e4m3(
                amax, reciprocal_outer, outer_scale_is_zero
            )
        else:
            reciprocal, scale = _e8m0(amax, QUANT_DTYPE_MAX[qdata_dtype])
        qdata = _quantize_fp4_rtne(values, reciprocal, value_count)
    else:
        reciprocal, scale = _e8m0(amax, QUANT_DTYPE_MAX[qdata_dtype])
        qdata = (values * reciprocal).to(cutlass.Float8E4M3FN)
    return qdata, scale


@cute.jit
def _store_scale_groups_as_uint(
    mScaleLogical: cute.Tensor,
    rScale: cute.Tensor,
    row,
    scale_col,
    group_count: cutlass.Constexpr,
):
    """Store a thread's adjacent scale bytes using their natural packed width."""
    if cutlass.const_expr(group_count in (1, 2, 4)):
        _store_scale_bytes_as_uint(mScaleLogical, rScale, row, scale_col, group_count)
    else:
        if cutlass.const_expr(group_count % 4 != 0):
            raise AssertionError(f"expected group_count % 4 == 0, got {group_count}")
        rScalePacks = cute.tiled_divide(rScale, (4,))
        for pack in cutlass.range_constexpr(group_count // 4):
            _store_scale_bytes_as_uint(
                mScaleLogical,
                rScalePacks[(None, pack)],
                row,
                scale_col + pack * 4,
                4,
            )
