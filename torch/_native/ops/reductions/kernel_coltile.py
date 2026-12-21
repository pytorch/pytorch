# Column-reduction driver for tile.TileReduce, with launch policy and plan cache, plus the
# PartialColumns stage-two kernel and the ordered (inner-tree) column kernel.
# TileReduce threads own vectorized kept-axis outputs without lane merging. Splitting the
# reduced axis provides parallelism; unsplit (65536, 256) took 7830us versus ATen's 15.8us.
# Ordered column lanes each serve one output, and a block's workers replay the row inner
# tree's warps, loading rows strided by C; worker 0 merges their roots.
# Inputs must be on the current device.

import functools
import math
from collections.abc import Sequence
from typing import Any, Literal, NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass import const_expr, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op, T as _T

import torch

from ...cutedsl import hw_caps as _hw, launch as _L
from ...cutedsl.dtypes import cute2torch, torch2cute
from ...cutedsl.plan_cache import cached_plan
from ...utils.device import check_current
from . import kernel_general as kg, tile
from .inner_tree_plan import _MAX_WARPS
from .kernel_general import (
    _combine_itree_partials,
    _flat,
    _flat_outs,
    _INT32_LIMIT,
    _launch,
    _SM107_256MIB,
    _SM107_CCS,
    _SM107_DTYPES,
    _SM107_FULL_SIZES,
    _SM107_MAX_SIZE,
    _SM107_MID_SIZE,
    _SM107_MIN_SIZE,
    _SM107_ONE_FIELD,
    _sm107_outputs,
    ReduceBlock,
)
from .kernel_rowtile import split_partials, trait_itree_plan
from .traits import (
    AMaxOps,
    AMinOps,
    ArgMaxOps,
    MeanOps,
    ProdOps,
    SumOps,
    WARP,
    welford_outputs,
    WelfordOps,
)


_compile = _L.compile_kernel
_stream = _L.stream
_CACHE = {}

# Stage one targets about _TARGET_LANES threads: (columns / vec) lanes per batch times
# npar reduced-axis chunks of at least _Q_MIN rows. vec narrows, trading width for lanes,
# until chunks keep _Q_VEC rows, and never leaves fewer than _MIN_LANES column lanes.
# Views of at most _SHORT_R rows reduce in one stage at vec <= 2. Against ceil(R / 64)
# chunks with vec <= 4, sum, argmax and var_mean (fp32/bf16; 1 and 64 MiB; C 16-4096;
# B 1 and 16) ran at 1.38x geomean on B200 and 1.33x on H100 (worst 0.75x), within 5%
# of the best (vec, npar) per shape.
_TARGET_LANES = 131072
_Q_MIN = 16
_Q_VEC = 64
_SHORT_R = 64
_MIN_LANES = 64
# Stage one chunks and ordered split partitions launch along grid y.
_MAX_NPAR = 65535
# Ordered split plans are verified bitwise for these input dtypes only.
_ORDERED_SPLIT_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
# Use blocks per column below the measured 4096-16384 crossover, then threads per column.
_C_THREAD_STAGE2 = 8192
# Small blocks avoid idle threads on narrow columns; threads_per_block=256 took 17.3us versus 9.9us
# at 64. Use 32 threads for 1-2 fields and 64 for register-heavy Welford. Against the
# pre-shared kernel this is 0.92-1.01x, except (16384, 1024) sum/amax lose 7-9%,
# while argmax gains 6-8% and wide-short sum gains 15%.
_THREADS_PER_BLOCK = 32
_WIDE_ACC_THREADS_PER_BLOCK = 64  # 3-field traits (Welford): see above
# By default every planned warp (at most the planner's _MAX_WARPS) gets its own worker;
# policies that pick fewer workers have each stride over several original warp trees.
_ORDERED_WORKERS = _MAX_WARPS
_ORDERED_WORKER_CHOICES = tuple(1 << i for i in range(_MAX_WARPS.bit_length()))
_ORDERED_TILE_CHOICES = (8, 16, WARP)
# Multi-field lane replays partially unroll their 32-lane loop by this factor. On B200,
# fp32 argmax and bf16 var_mean columns (16, R, 1024) at R = 2048-8192 compiled in
# 0.4-1.2s instead of the static replay's 1.2-12.2s, running at 0.65-1.00x of its speed.
# Single-field replays stay static: before per-load stride copies (see _opaque_stride),
# rolled fp32 sums ran at as little as 0.46x the speed of static ones.
_ORDERED_LANE_UNROLL = 4


@dsl_user_op
def _opaque_stride(stride, load, *, loc=None, ip=None):
    """Widen a copy of the 32-bit stride that NVVM cannot relate to other loads' copies.

    NVVM's codegen time grows superlinearly with the runtime-stride addresses in one
    block; a copy per load keeps each load's addresses apart. Widening after the copy
    keeps each address one 32 x 32 -> 64-bit multiply-add."""
    copy = llvm.inline_asm(
        _T.i32(),
        [Int32(stride).ir_value(loc=loc, ip=ip)],
        f"mov.b32 $0, $1; // load {load}",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(Int32(copy))


class OrderedColConfig(NamedTuple):
    # Minimum useful 32-column blocks (partials * columns / WARP), whatever tile_columns
    # is. Looped views the selector skips (other dtypes, batched, non-32-bit
    # accumulators, other outputs, or below min_blocks; see select_ordered_col_config)
    # take the default mapping, so a non-default entry compiles a second kernel for the
    # same R. Split views it skips decline.
    min_blocks: int
    workers: int = _ORDERED_WORKERS  # block rows, each a group of tile_columns threads
    tile_columns: int = WARP
    full_tiles: bool = False
    # The outputs this mapping was measured with; None applies to any outputs. On SM107,
    # select_ordered_col_config replaces it with _sm107_outputs for every mapping.
    out_dtypes: tuple[torch.dtype, ...] | None = None


# kernel_general._reduce routes columns here only on its _ORDERED_COL_CCS, and
# _reduce_col_tile hands off here only on _B200_CCS (b200_ragged_c4095_ordered) and
# (10, 7); entries for other architectures serve direct reduce_ordered_col calls alone.
# Keys are trait types, so variants (NormOps p, WelfordOps var and std) share an entry;
# a measured entry must hold for all of them. WelfordOps return_mean traits drop it.
# There are no (10, 0) entries: B200 single-field split views (from _reduce or direct
# reduce_ordered_col calls) take select_ordered_col_config's fallback,
# OrderedColConfig(0, tile_columns=WARP, full_tiles=True), which its B200 rules for
# split views (partials > 1) narrow to 16-column tiles at some shapes; multi-field split
# views decline. Looped B200 views (partials == 1), from _reduce and from the
# b200_ragged_c4095_ordered hand-off, get None and run on OrderedColConfig(0).
_ORDERED_COL_CONFIGS: dict[tuple[int, int], dict[type, OrderedColConfig]] = {
    # WelfordOps covers var and std of any correction.
    (10, 7): {
        SumOps: OrderedColConfig(32),
        ArgMaxOps: OrderedColConfig(64),
        WelfordOps: OrderedColConfig(64),
    },
}


def _check_ordered_mapping(workers: int, tile_columns: int) -> None:
    if workers not in _ORDERED_WORKER_CHOICES:
        raise ValueError(
            f"workers must be one of {_ORDERED_WORKER_CHOICES}, got {workers}"
        )
    if tile_columns not in _ORDERED_TILE_CHOICES:
        raise ValueError(
            f"tile_columns must be one of {_ORDERED_TILE_CHOICES}, got {tile_columns}"
        )


_SM107_MEAN_AMAX = (MeanOps, AMaxOps)


def _sm107_welford_columns(dtype: torch.dtype, rows: int | None, columns: int) -> bool:
    return dtype == torch.bfloat16 and rows == 8192 and columns in (1024, 4096)


def _sm107_mean_columns(bf16: bool, size: int, columns: int) -> bool:
    """Whether SM107 hands one mean or amax column view of this size to the ordered
    kernel. Mean and amax take these views instead of the 64 MiB 256-column rule other
    traits share."""
    if bf16:
        return size == _SM107_MID_SIZE and columns in (256, 1024)
    return size in _SM107_FULL_SIZES and columns == 256


def select_ordered_col_config(
    cc: tuple[int, int],
    dtype: torch.dtype,
    columns: int,
    batches: int,
    partials: int,
    *,
    trait_type: type,
    nfields: int,
    nouts: int,
    welford_outs: int,
    acc_bits: int,
    out_dtypes: tuple[torch.dtype, ...],
    rows: int | None = None,
    full_tiles: bool = False,
) -> OrderedColConfig | None:
    """Return the mapping for an ordered column view, or None: looped plans then take the
    default mapping and split plans decline.

    Entries are keyed by compute capability, then trait type; SM107's apply to its
    _SM107_DTYPES views only.
    WelfordOps entries apply only to welford_outs == 1 traits (var and std), on every
    cc. reduce_ordered_col passes full_tiles for split plans and for looped plans whose
    tiles are exact, so for looped plans the rules below "with full_tiles" mean exact
    tiles. Single-field split plans (partials > 1) without an entry take a full-tile
    fallback on _B200_CCS for _B200_DTYPES that applies to any outputs; looped plans
    take their entry's own full_tiles unless an SM107 rule below applies, and ragged
    splits are clamped regardless. Mappings apply to unbatched _ORDERED_COL_DTYPES views
    with 32-bit accumulators and, if the mapping has out_dtypes, only to those outputs;
    SM107 mappings have _sm107_outputs. With rows, B200 single-field split views take
    16-column tiles at measured shapes and over a band, R 32768-65536 at C 128-257. On
    SM107, with full_tiles, bf16 one-output Welford views of 8192 rows and 1024 or 4096
    columns take a fixed full-tile mapping. A column anchor is a 1024- or 4096-column
    view of 256 MiB or 2 GiB. MeanOps and AMaxOps views without an entry take
    OrderedColConfig(32) at 1024-column column anchors and, with full_tiles, at mean
    anchors (_sm107_mean_columns), which get full tiles 16 columns wide at 256 MiB and
    32 otherwise. Other mapped views with full_tiles get 16-column full tiles at 65536 x
    1024 unless nfields == 2, full tiles at column anchors, and, replacing the mapping,
    16-column full tiles at 256 columns and 32768-131072 rows.
    B200's 16-column rule replaces table entries' tile_columns too.
    Views filling fewer than the mapping's min_blocks useful 32-column blocks get None.
    """
    # In-tree routing reaches SM107 entries only through select_col_config's hand-offs.
    sm107 = cc in _SM107_CCS and dtype in _SM107_DTYPES
    cfg = None
    if sm107 or cc not in _SM107_CCS:
        cfg = _ORDERED_COL_CONFIGS.get(cc, {}).get(trait_type)
    # WelfordOps entries serve var and std, not return_mean traits.
    if trait_type is WelfordOps and welford_outs != 1:
        cfg = None
    # Looped exact columns ran within 1% with and without address clamps on B200, so
    # only split plans take the fallback.
    if (
        cfg is None
        and cc in kg._B200_CCS
        and dtype in kg._B200_DTYPES
        and partials > 1
        and nfields == 1
    ):
        cfg = OrderedColConfig(0, tile_columns=WARP, full_tiles=True)
    bf16 = dtype == torch.bfloat16
    size = rows * columns * dtype.itemsize if rows else 0
    column_anchor = sm107 and columns in (1024, 4096) and size in _SM107_FULL_SIZES
    mean_amax = sm107 and trait_type in _SM107_MEAN_AMAX
    mean_anchor = mean_amax and full_tiles and _sm107_mean_columns(bf16, size, columns)
    if cfg is None and mean_amax and (mean_anchor or column_anchor and columns == 1024):
        cfg = OrderedColConfig(32)
    welford = sm107 and welford_outs == 1
    if welford and full_tiles and _sm107_welford_columns(dtype, rows, columns):
        cfg = OrderedColConfig(
            0, tile_columns=WARP if columns == 4096 else 16, full_tiles=True
        )
    if cfg is None or dtype not in kg._ORDERED_COL_DTYPES or batches != 1:
        return None
    if mean_anchor:
        cfg = cfg._replace(
            tile_columns=16 if size == _SM107_256MIB else WARP, full_tiles=True
        )
    elif sm107 and full_tiles and rows is not None:
        # select_col_config hands SM107 views off at 256, 1024 or 4096 columns only.
        # The 65536 x 1024 rule ignores dtype, so direct reduce_ordered_col calls can
        # reach the unmeasured bf16 view.
        if rows == 65536 and columns == 1024 and nfields != 2:
            cfg = cfg._replace(tile_columns=16, full_tiles=True)
        elif column_anchor:
            cfg = cfg._replace(full_tiles=True)
        elif 32768 <= rows <= 131072 and columns == 256:
            # A band of shapes rather than measured anchors: direct reduce_ordered_col
            # calls can reach unmeasured views, such as fp32 at 32 or 128 MiB.
            # min_blocks: 0 for one-output WelfordOps (var or std, any correction), else
            # 16, or 8 for bf16, which never rejects 256 columns (partials * 256 >= 32 * 8).
            # bf16 hand-offs here are 16 MiB WelfordOps or 64 MiB views with 16 partials;
            # 64 MiB mean and amax views are mean anchors, handled above.
            minimum = 0 if welford else 16
            if bf16:
                minimum //= 2
            cfg = OrderedColConfig(minimum, tile_columns=16, full_tiles=True)
    # B200 rows are measured on routed split views only (one field, B = 1, C >= 128).
    elif cc in kg._B200_CCS and partials > 1 and rows is not None and nfields == 1:
        if rows == 65536 and columns == 1024:
            cfg = cfg._replace(tile_columns=16)
        # A band of shapes rather than measured anchors; its R bounds are its own, not
        # the route's thresholds. Against 32-column tiles (ragged and exact splits), every
        # single-field trait in fp16, bf16 and fp32 ran 0.96-1.48x to R = 65536. Beyond
        # it C = 128 still won but C = 191 ran 0.84-1.16x and wider views 0.64-0.98x.
        elif 32768 <= rows <= 65536 and 128 <= columns <= 257:
            cfg = cfg._replace(tile_columns=16)
        bf16_amax = dtype == torch.bfloat16 and trait_type is AMaxOps
        if bf16_amax and rows == 32768 and columns == 4096:
            cfg = cfg._replace(tile_columns=16)
    # SM107's mappings, its table entries included, were measured with these outputs.
    if sm107:
        cfg = cfg._replace(out_dtypes=_sm107_outputs(dtype, trait_type, nfields, nouts))
    measured = cfg.out_dtypes
    if acc_bits != 32 or measured is not None and tuple(out_dtypes) != measured:
        return None
    # Count useful column lanes, excluding padding in the last output tile.
    if partials * columns < WARP * cfg.min_blocks:
        return None
    return cfg


class ColConfig(NamedTuple):
    rule: str
    threads_per_block: int
    npar: int
    vec: int
    partial_layout: str  # stage-one partials, "partition"- or "column"-major
    combine_columns: int = 0  # PartialColumns tile width (8, 16 or 32); 0 is off
    unroll: int = tile._ROLL_UNROLL  # stage one only
    kernel_order: Literal["linear", "inner_tree"] = "linear"
    col_group: int = 1  # rows per equal-count Welford group (1, 4, 8 or 16); 1 is off


# The one-field traits of the B200 ragged-column rules.
_B200_RAGGED_COL_ONE_FIELD = (SumOps, ProdOps, MeanOps, AMaxOps, AMinOps)


def select_col_config(
    cc: tuple[int, int],
    dtype: torch.dtype,
    rows: int,
    columns: int,
    batches: int,
    nfields: int,
    *,
    trait_type: type,
    itemsize: int,
    acc_bits: int,
    nouts: int,
    welford_outs: int,
    alignment: int,
    out_dtypes: Sequence[torch.dtype],
    threads_per_block: int | None = None,
    npar: int | None = None,
    vec: int | None = None,
    itree: bool = True,
) -> ColConfig:
    """Select the column kernel, geometry, and partial layout. Any explicit
    threads_per_block, npar or vec overrides the geometry and disables the policy rules.
    welford_outs is traits.welford_outputs(trait). itree=False skips B200's C = 4095
    hand-off (b200_ragged_c4095_ordered), for views the ordered kernel declined; SM107's
    rules ignore it, so their kernel_order and rule still name the declined hand-off.
    SM107 hands views to the ordered kernel only when out_dtypes, the projected output
    dtypes, are those its mappings were measured with (_sm107_outputs). An `alignment`
    (the view's supported byte alignment) below tile.TRANSFER_ALIGNMENT disables the
    SM107 rules.

    Whether a view reaches the column kernel at all is `kernel_general._col_route_ok`'s call.
    """
    explicit = any(v is not None for v in (threads_per_block, npar, vec))
    threads = _WIDE_ACC_THREADS_PER_BLOCK if nfields >= 3 else _THREADS_PER_BLOCK
    geometry = _col_geometry(rows, columns, batches, itemsize, npar=npar, vec=vec)
    cfg = ColConfig(
        "explicit" if explicit else "default",
        threads if threads_per_block is None else threads_per_block,
        *geometry,
        "partition" if batches * columns >= _C_THREAD_STAGE2 else "column",
    )
    row_bytes = columns * itemsize
    size = rows * row_bytes
    # Anchor rows floor-divide the anchor sizes, so a view matches an anchor it falls short
    # of by less than one row.
    anchors = (16 << 20, 64 << 20, 256 << 20, 2 << 30)
    anchor = next((a for a in anchors if a - row_bytes < size <= a), None)
    if (
        not explicit
        and anchor is not None
        and cc in kg._B200_CCS
        and dtype in kg._B200_DTYPES
        and columns in (257, 4095)
        and acc_bits == 32
        and batches == 1
    ):
        narrow = dtype in (torch.float16, torch.bfloat16)
        # Two-output Welford views never reach these anchors through kg._col_route_ok.
        welford = welford_outs == nouts == 1
        # The grouped rules below need equal-count merges (combine_equal).
        grouped = welford and trait_type.has_combine_equal
        # Only argmax with int32 indices (32-bit accumulators) was measured.
        index = trait_type is ArgMaxOps
        one_field = trait_type in _B200_RAGGED_COL_ONE_FIELD
        if itree and columns == 4095 and anchor == 16 << 20 and (one_field or welford):
            return cfg._replace(
                rule="b200_ragged_c4095_ordered",
                kernel_order="inner_tree",
            )
        if columns == 257 and grouped:
            npars = {
                16 << 20: 512,
                64 << 20: 512,
                256 << 20: 1024 if narrow else 512,
                2 << 30: 4096,
            }
            return cfg._replace(
                rule="b200_ragged_welford_c257",
                threads_per_block=64,
                npar=npars[anchor],
                vec=1,
                col_group=16 if narrow else 8,
            )
        if columns == 4095 and grouped:
            return cfg._replace(
                rule="b200_ragged_welford_c4095",
                threads_per_block=64,
                npar=1928 if anchor == 2 << 30 else 128,
                vec=1,
                col_group=8,
            )
        if columns == 257 and (one_field or index):
            npars = {
                16 << 20: 1024,
                64 << 20: 2048,
                256 << 20: 4096,
                2 << 30: 16384 if narrow else 8192,
            }
            return cfg._replace(
                rule="b200_ragged_c257",
                threads_per_block=64,
                npar=npars[anchor],
                vec=1,
            )
        if columns == 4095 and one_field:
            cfg = cfg._replace(
                rule="b200_ragged_c4095",
                threads_per_block=64,
                npar=512 if anchor == 2 << 30 else 256,
                vec=1,
            )
            if narrow and anchor == 256 << 20:
                return cfg._replace(
                    npar=512, partial_layout="partition", combine_columns=8, unroll=16
                )
            return cfg
        if columns == 4095 and index and anchor == 16 << 20 and not narrow:
            return cfg._replace(
                rule="b200_ragged_argmax_c4095_small",
                threads_per_block=32,
                npar=8,
                vec=1,
                unroll=64,
            )
        if columns == 4095 and index and anchor >= 256 << 20:
            npars = {
                256 << 20: 512 if narrow else 128,
                2 << 30: 1024 if narrow else 512,
            }
            return cfg._replace(
                rule="b200_ragged_argmax_c4095",
                threads_per_block=64,
                npar=npars[anchor],
                vec=1,
            )
    # Two-output column views reach this kernel only on _BATCHED_COL_CCS (_col_route_ok),
    # so SM107 sees one output.
    if (
        explicit
        or cc not in _SM107_CCS
        or dtype not in _SM107_DTYPES
        or acc_bits != 32
        or nouts != 1
        or batches != 1
        or alignment < tile.TRANSFER_ALIGNMENT
    ):
        return cfg
    welford = welford_outs == nouts
    # Only argmax with int32 indices (32-bit accumulators) was measured.
    index = trait_type is ArgMaxOps
    one_field = trait_type in _SM107_ONE_FIELD and nfields == 1
    if not (welford or index or one_field):
        return cfg
    measured = _sm107_outputs(dtype, trait_type, nfields, nouts)
    ordered = tuple(out_dtypes) == measured
    bf16 = dtype == torch.bfloat16
    inner = False
    if columns == 256:
        inner = (size == _SM107_MIN_SIZE and bf16 and welford) or (
            size == _SM107_MID_SIZE and trait_type not in _SM107_MEAN_AMAX
        )
    elif columns == 1024:
        if size in _SM107_FULL_SIZES:
            inner = nfields > 1 or (not bf16 and size == _SM107_MAX_SIZE)
    elif columns == 4096:
        if size == _SM107_MIN_SIZE:
            inner = not bf16 or not welford
        elif size == _SM107_MID_SIZE:
            inner = trait_type in (SumOps, MeanOps) if bf16 else not welford
    if trait_type in _SM107_MEAN_AMAX and _sm107_mean_columns(bf16, size, columns):
        inner = True
    if welford and _sm107_welford_columns(dtype, rows, columns):
        inner = True
    if inner and ordered:
        rules = {
            256: "rubin_c256_ordered",
            1024: "rubin_c1024_ordered",
            4096: "rubin_c4096_ordered",
        }
        cfg = cfg._replace(rule=rules[columns], kernel_order="inner_tree")
    if size not in _SM107_FULL_SIZES:
        return cfg
    # Measured anchors only: interpolate after crossover sweeps, not from byte size alone.
    large = size == _SM107_MAX_SIZE
    tree = cfg.kernel_order == "inner_tree"
    if columns == 256:
        rule = "rubin_c256_ordered" if tree else "rubin_c256"
        return cfg._replace(rule=rule, threads_per_block=64, npar=4096, vec=4)
    if columns == 1024:
        rule = "rubin_c1024_ordered" if tree else "rubin_c1024"
        return cfg._replace(
            rule=rule,
            threads_per_block=64,
            npar=4096 if large else 1024,
            vec=8,
        )
    if columns != 4096:
        return cfg
    if one_field:
        names: dict[type, str] = {
            SumOps: "rubin_sum_c4096_tiled",
            MeanOps: "rubin_mean_c4096_tiled",
            AMaxOps: "rubin_amax_c4096_tiled",
        }
        return cfg._replace(
            rule=names[trait_type],
            threads_per_block=64,
            npar=(2048 if bf16 else 1024) if large else 256,
            vec=4 if large and not bf16 else 8,
            partial_layout="partition",
            combine_columns=8 if large else 16,
            kernel_order="linear",
        )
    if welford:
        # fp32 256 MiB views have 16384 rows, past reduce_ordered_col's unroll cap.
        tree = (bf16 or large) and ordered
        return cfg._replace(
            rule="rubin_var_c4096_ordered" if tree else "rubin_var_c4096",
            threads_per_block=64,
            npar=(2048 if bf16 else 1024) if large else 256,
            vec=8,
            kernel_order="inner_tree" if tree else "linear",
        )
    tree = bf16 and large and ordered
    return cfg._replace(
        rule="rubin_argmax_c4096_ordered" if tree else "rubin_argmax_c4096_tiled",
        threads_per_block=64,
        npar=(2048 if bf16 else 1024) if large else 512,
        vec=4,
        partial_layout="partition",
        combine_columns=8,
        kernel_order="inner_tree" if tree else "linear",
    )


def _col_geometry(
    rows: int,
    columns: int,
    batches: int,
    itemsize: int,
    *,
    npar: int | None = None,
    vec: int | None = None,
) -> tuple[int, int]:
    """Stage-one (npar, vec): validate the given ones and default the others."""
    # Partials are indexed in Int32 up to outputs * npar.
    outputs = batches * columns
    max_npar = (_INT32_LIMIT - 1) // max(1, outputs)
    if max_npar == 0:
        raise ValueError(f"{outputs} outputs overflow Int32 partials")
    if npar is not None and npar <= 0:
        raise ValueError(f"npar must be positive, got {npar}")
    if npar is not None and npar > max_npar:
        raise ValueError(f"npar={npar} overflows Int32 partials for {outputs} outputs")
    if npar is not None and npar > _MAX_NPAR:
        raise ValueError(f"npar={npar} exceeds grid y's {_MAX_NPAR} blocks")
    if vec is not None and vec <= 0:
        raise ValueError(f"vec must be positive, got {vec}")
    if vec is not None and columns % vec:
        # A nondivisor vec would leave trailing outputs uninitialized.
        raise ValueError(f"vec must divide the column count: {columns=} {vec=}")
    fixed_vec = vec is not None
    if vec is None:
        vec = tile.vec_size(columns, itemsize)
        while vec > 1 and outputs // vec < _MIN_LANES:
            vec //= 2
        if rows <= _SHORT_R:
            vec = min(vec, 2)
    if npar is not None:
        return npar, vec
    if rows <= _SHORT_R:
        return 1, vec
    while True:
        lanes = outputs // vec
        npar = min(rows // _Q_MIN, -(-_TARGET_LANES // lanes), max_npar, _MAX_NPAR)
        npar = max(1, npar)
        if rows // npar >= _Q_VEC or vec == 1 or fixed_vec:
            return npar, vec
        vec //= 2


class PartialColumns:
    """Combine partition-major states while coalescing adjacent column loads.

    TileReduce's combine mode folds each output's partitions serially in one thread. This
    kernel strides thread groups over partitions and merges them in shared memory, a second
    schedule that would otherwise add smem and branching to TileReduce's shared body.
    """

    def __init__(self, trait, tile_columns, nouts):
        # The tuned widths; each tiles the 128-thread block exactly.
        if tile_columns not in (8, 16, 32):
            raise ValueError(f"combine_columns must be 8, 16 or 32, got {tile_columns}")
        self.trait = trait
        self.tile_columns = tile_columns
        self.threads = 128
        self.groups = self.threads // tile_columns
        self.nouts = nouts

    @property
    def cache_sig(self):
        return (self.tile_columns, self.nouts)

    @cute.jit
    def __call__(
        self,
        ins: list,
        outs: list,
        columns: Int32,
        rows: Int32,
        partitions: Int32,
        stream,
    ):
        self.kernel(ins, outs, columns, rows, partitions).launch(
            grid=[cute.ceil_div(columns, self.tile_columns), 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, ins: list, outs: list, columns: Int32, rows: Int32, partitions: Int32
    ):
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = Int32(tx) % Int32(self.tile_columns)
        group = Int32(tx) // Int32(self.tile_columns)
        col = Int32(bx) * Int32(self.tile_columns) + lane
        safe_col = col if col < columns else Int32(0)
        trait = self.trait
        combine, fdtypes = trait.combine, trait.fdtypes
        nf = const_expr(trait.nfields)
        identity = trait.init()
        acc = identity
        for p in cutlass.range(group, partitions, self.groups):
            # select_col_config caps outputs * npar below 2^31.
            offset = p * columns + safe_col
            acc = combine(acc, tuple(fdtypes[f](ins[f][offset]) for f in range(nf)))
        smem = cutlass.utils.SmemAllocator()
        partials = [
            smem.allocate_tensor(
                fdtypes[f], cute.make_layout(self.threads), byte_alignment=8
            )
            for f in range(nf)
        ]
        for f in cutlass.range_constexpr(nf):
            partials[f][tx] = acc[f]
        cute.arch.barrier()
        if group == Int32(0):
            acc = identity
            for g in cutlass.range_constexpr(self.groups):
                offset = Int32(g * self.tile_columns) + lane
                acc = combine(
                    acc, tuple(fdtypes[f](partials[f][offset]) for f in range(nf))
                )
        # Keep the Python trait out of runtime branch state.
        result = trait.project(acc, trait.acc(rows))
        if (group == Int32(0)) & (col < columns):
            if const_expr(self.nouts == 1):
                outs[0][col] = outs[0].element_type(result)
            else:
                for f in cutlass.range_constexpr(self.nouts):
                    outs[f][col] = outs[f].element_type(result[f])


class _OrderedColReduce:
    """Preserve the row inner-tree DAG while coalescing adjacent column loads."""

    def __init__(
        self,
        trait: Any,
        plan: Any,
        R: int,
        C: int,
        nouts: int,
        *,
        workers: int = _ORDERED_WORKERS,
        tile_columns: int = WARP,
        full_tiles: bool = False,
    ) -> None:
        if plan.shape not in ("looped", "split"):
            raise ValueError(f"ordered columns do not support {plan.shape=}")
        if plan.vec_linear:
            raise ValueError("ordered columns replay tree vector folds only")
        if len(plan.batches) != 1:
            raise ValueError("ordered columns fold a single planner batch")
        if plan.shape == "split" and plan.wpr == 1:
            raise ValueError("ordered columns do not support one-warp split plans")
        # Split partials omit a derived count (kernel_rowtile.split_partials).
        fields = trait.nfields - (plan.uniform_combine != "off")
        if plan.shape == "split" and nouts != fields:
            raise ValueError(f"a split plan writes {fields} partials, got {nouts=}")
        _check_ordered_mapping(workers, tile_columns)
        self.trait = trait
        self.plan = plan
        self.R = R
        # C and the batch count are runtime, so each looped R compiles once per mapping
        # (see OrderedColConfig.min_blocks) and stride width: row views take a 64-bit
        # stride once R * C needs one, so a new C can recompile. Split plans also take R
        # and their partition geometry at runtime: split rows of any length share one
        # kernel per mapping, stride width and whole or ragged last partition. Each leaf
        # costs an address multiply-add that a compile-time C folds into the load, but
        # the clamp keeps addresses independent: against per-C kernels, B200 sum, argmax
        # and var_mean (fp32/bf16) ran at 1.04x geomean (0.79-1.70x) for looped R
        # 128-8192 and 1.18x (0.69-1.68x) for split R 32768-131072, and a new C skips
        # a 0.8 s (median) compile. Full tiles read rows in order, where per-C kernels
        # fold the offsets into loads: there runtime C ran at 0.93x looped and 0.97x
        # split (best tile mode each; short looped argmax 0.68-0.79x).
        self.wide = R * C >= _INT32_LIMIT
        self.nouts = nouts
        # Workers stride over the plan's warp trees; rows with fewer warps use one each.
        self.workers = min(workers, plan.wpr)
        self.tile_columns = tile_columns
        # Exact looped plans tile the row without padded warps or leaves past R. Skipping
        # their leaf masks, and the shared-memory merge for one-warp rows, ran B200 argmax
        # at up to 1.4x and var_mean at up to 2.4x on exact views; sums were within noise.
        self.exact = plan.shape == "looped" and plan.tms[0].exact
        # Split warps tile each plan.split[1]-row partition exactly, unless the last one
        # is ragged; then the whole launch keeps its clamps. On B200, launching that
        # partition separately (a second kernel, three launches) ran 0.56-0.91x of one
        # clamped launch at R 24577-1000003, C 128-1024 (fp32/bf16 sums), while full
        # tiles won 1.01-1.27x on exact splits (R 32768-1048576).
        self.ragged = plan.shape == "split" and plan.split[1] != plan.split[2]
        self.whole = plan.shape == "split" and not self.ragged or self.exact
        self.full_tiles = full_tiles and self.whole
        # Unmasked single-field replays of several loads address each load through its
        # own stride copy (see _opaque_stride) and ask for two blocks per SM, without
        # which ptxas front-loads more loads at lower occupancy.
        unmasked = self.full_tiles or self.exact
        self.per_load = trait.nfields == 1 and plan.batches[0][2] > 1 and unmasked

    @property
    def cache_sig(self) -> tuple[Any, ...]:
        plan, rows = self.plan, self.R
        if plan.shape == "split":
            # Only a partition's length and warp chunk enter the kernel; R, the
            # partition count and the last partition's geometry are runtime arguments.
            rows, bte, chunk = None, plan.split[1], plan.split[3]
            plan = plan._replace(split=(bte, chunk), tms=())
        return (
            rows,
            self.ragged,
            self.wide,
            self.trait.fdtypes,
            self.nouts,
            self.workers,
            self.tile_columns,
            self.full_tiles,
            plan.sig,
        )

    @cute.jit
    def __call__(
        self,
        mIn: cute.Tensor,
        mOuts: list,
        in_base: Int64,
        num_o: Int32,
        C: Int32,
        rows: Int32,
        partitions: Int32,
        tail: Int32,
        tail_chunk: Int32,
        stream,
    ):
        geom = (rows, partitions, tail, tail_chunk)
        self.kernel(mIn, mOuts, in_base, num_o, C, *geom).launch(
            grid=[cute.ceil_div(num_o, self.tile_columns), partitions, 1],
            block=[self.tile_columns, self.workers, 1],
            stream=stream,
            min_blocks_per_mp=2 if self.per_load else 0,
        )

    @cute.jit
    def _leaf(self, rows, warp_base, k, active, bound, last):
        trait = self.trait
        red = warp_base + k
        if const_expr(self.full_tiles):
            # Every leaf is in bounds, and inactive lanes never store their outputs.
            return trait.leaf(rows[k], red)
        if const_expr(self.exact):
            # As above, but the clamp keeps each address independent of the last one.
            return trait.leaf(rows[cutlass.min(Int32(k), last)], red)
        valid = active & (red < bound)
        # Leaves past the bound read its last in-bounds row; the select below discards
        # them. The clamp also keeps each address independent of the last one.
        got = trait.leaf(rows[cutlass.min(Int32(k), last)], red if valid else Int32(0))
        ident = trait.init()
        return tuple(got[f] if valid else ident[f] for f in range(trait.nfields))

    @cute.jit
    def _lane_root(self, rows, replay, warp_base, lane, load, active, bound, last):
        vals = [
            self._leaf(rows, warp_base, replay((i, lane, load)), active, bound, last)
            for i in range(self.plan.vec)
        ]
        return tile._reduce_vec(vals, self.plan.vec, self.trait.combine)

    @cute.jit
    def _warp_root(self, col_rows, split_base, partition, active, warp, C, R, geom):
        """Replay one original warp's tree over its share of the rows."""
        trait, plan = self.trait, self.plan
        op, nf = trait.combine, const_expr(trait.nfields)
        loads, warp_chunk = plan.batches[0][2:]
        warp_base = split_base + warp * Int32(warp_chunk)
        bound = R
        if const_expr(self.ragged):
            partitions, tail, tail_chunk = geom
            final_batch = partition == partitions - Int32(1)
            remaining = tail if final_batch else Int32(plan.split[1])
            chunk = tail_chunk if final_batch else Int32(plan.split[3])
            offset = cutlass.min(warp * chunk, remaining)
            warp_base = split_base + offset
            end = cutlass.min(offset + chunk, remaining)
            bound = split_base + end
        # A padded or ragged warp can start at its bound; its leaves all mask, so its
        # view starts at most at R - 1. Whole plans' warps all start in bounds.
        first = warp_base
        if const_expr(not self.whole):
            first = warp_base if warp_base < R else R - Int32(1)
        rows = cute.domain_offset(first, col_rows)
        last = cutlass.max(bound - Int32(1) - first, Int32(0))
        # (vector element, original lane, load) -> row of the view, element fastest.
        replay = cute.make_layout((plan.vec, WARP, loads))
        # A warp reads within one partition, so split views keep a static extent.
        extent = plan.split[1] if const_expr(plan.shape == "split") else self.R
        load_tree = []
        for load in cutlass.range_constexpr(loads):
            if const_expr(self.per_load):
                by_load = cute.make_layout(extent, stride=_opaque_stride(C, load))
                rows = cute.make_tensor(rows.iterator, by_load)
            lane_roots = [
                cute.make_rmem_tensor(cute.make_layout(WARP), dtype)
                for dtype in trait.fdtypes
            ]
            # Single-field traits replay lanes statically; multi-field ones roll them.
            if const_expr(nf == 1):
                for orig_lane in cutlass.range_constexpr(WARP):
                    root = self._lane_root(
                        rows, replay, warp_base, orig_lane, load, active, bound, last
                    )
                    lane_roots[0][orig_lane] = root[0]
            else:
                for orig_lane in cutlass.range(WARP, unroll=_ORDERED_LANE_UNROLL):
                    root = self._lane_root(
                        rows, replay, warp_base, orig_lane, load, active, bound, last
                    )
                    for f in cutlass.range_constexpr(nf):
                        lane_roots[f][orig_lane] = root[f]
            lane_vals = [tuple(t[i] for t in lane_roots) for i in range(WARP)]
            load_root = tile._inner_tree_reduce(lane_vals, op)
            tile._streaming_push(load_tree, load_root, load, plan.depth, op)
        return load_tree[0]

    @cute.kernel
    def kernel(
        self,
        mIn: cute.Tensor,
        mOuts: list,
        in_base: Int64,
        num_o: Int32,
        C: Int32,
        rows: Int32,
        partitions: Int32,
        tail: Int32,
        tail_chunk: Int32,
    ):
        tx, ty, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        trait, plan = self.trait, self.plan
        op, ident = trait.combine, trait.init()
        # Looped plans bake in R; split plans of any R share a kernel per stride width.
        R = rows if const_expr(plan.shape == "split") else Int32(self.R)
        geom = (partitions, tail, tail_chunk)
        split_base = Int32(0)
        partition = Int32(by)
        if const_expr(plan.shape == "split"):
            split_base = partition * Int32(plan.split[1])

        lane, worker = Int32(tx), Int32(ty)
        columns = const_expr(self.tile_columns)
        output = Int32(bx) * Int32(columns) + lane
        active = output < num_o
        safe = output if active else Int32(0)
        # The (B, R, C) input as ((C, B), R): flat outputs index its first mode, so
        # tiles cross batches unless C is a multiple of their width. Batches always
        # take a 64-bit stride.
        row_stride = Int64(C) if const_expr(self.wide) else C
        view = cute.make_tensor(
            mIn.iterator + in_base,
            cute.make_layout(
                ((C, num_o // C), R),
                stride=((1, Int64(R) * Int64(C)), row_stride),
            ),
        )
        col_rows = view[safe, None]
        nf = const_expr(trait.nfields)
        if const_expr(plan.wpr == 1):
            # One warp replays the whole row, so its root needs no shared-memory merge.
            # Only looped plans run one warp; like the indexed tree, seed the identity
            # so -0 sums become +0.
            root = self._warp_root(
                col_rows, split_base, partition, active, Int32(0), C, R, geom
            )
            final = op(ident, root)
        else:
            groups = const_expr(plan.wpr // plan.kchunk)
            # (column, (warp in chunk, group)): each original warp's roots are contiguous.
            by_warp = cute.make_layout(
                (columns, (plan.kchunk, groups)),
                stride=(1, (columns, columns * plan.kchunk)),
            )
            smem = cutlass.utils.SmemAllocator()
            roots = [
                smem.allocate_tensor(dtype, by_warp, byte_alignment=8)
                for dtype in trait.fdtypes
            ]
            if const_expr(self.workers == plan.wpr):
                # One original warp per worker needs no loop.
                root = self._warp_root(
                    col_rows, split_base, partition, active, worker, C, R, geom
                )
                for f in cutlass.range_constexpr(nf):
                    roots[f][lane, worker] = root[f]
            else:
                for warp in cutlass.range(worker, plan.wpr, self.workers):
                    warp_root = self._warp_root(
                        col_rows, split_base, partition, active, warp, C, R, geom
                    )
                    for f in cutlass.range_constexpr(nf):
                        roots[f][lane, warp] = warp_root[f]
            cute.arch.barrier()
            final = ident
            if worker == Int32(0):
                group_vals = [
                    tile._inner_tree_reduce(
                        [
                            tuple(t[lane, (i, g)] for t in roots)
                            for i in range(plan.kchunk)
                        ],
                        op,
                    )
                    for g in range(groups)
                ]
                # Like TileReduce._fold_itree, only several groups merge across 32 lanes.
                merged = group_vals[0]
                if const_expr(groups > 1):
                    padding = ident
                    # Constant identities fold Welford's 0 / 0 count ratio at trace time.
                    if const_expr(nf > 1):
                        dynamic_false = lane < Int32(0)
                        padding = tuple(
                            group_vals[0][f] if dynamic_false else ident[f]
                            for f in range(nf)
                        )
                    group_vals.extend([padding] * (WARP - groups))
                    merged = tile._inner_tree_reduce(group_vals, op)
                if const_expr(plan.shape == "split"):
                    final = merged
                else:
                    # The indexed tree seeds its fold with the identity, so -0 sums become +0.
                    final = op(ident, merged)

        if const_expr(plan.shape == "split"):
            if (worker == Int32(0)) & active:
                index = output * partitions + partition
                for f in cutlass.range_constexpr(self.nouts):
                    mOuts[f][index] = final[f]
        else:
            projected = trait.project(final, trait.acc(self.R))
            if (worker == Int32(0)) & active:
                if const_expr(self.nouts == 1):
                    mOuts[0][output] = mOuts[0].element_type(projected)
                else:
                    for k in cutlass.range_constexpr(self.nouts):
                        mOuts[k][output] = mOuts[k].element_type(projected[k])


def reduce_ordered_col(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
    *,
    cc: tuple[int, int] | None = None,
    config: OrderedColConfig | None = None,
) -> tuple[torch.Tensor, ...] | None:
    """Reduce axis -2 of a contiguous (R, C) or (B, R, C) view, or return None.

    An explicit config bypasses the selector, though workers stay capped at the plan's
    warps and full tiles apply only to exact looped or evenly split plans. Otherwise
    select_ordered_col_config picks one for compute capability cc, x's device's by
    default. Split plans run only with a config, explicit or selected; looped plans
    default to OrderedColConfig(0). Split plans decline for inputs outside
    _ORDERED_SPLIT_DTYPES, Int32 partial-index overflow and over _MAX_NPAR partitions.
    Looped plans leave the dtype check to callers (kernel_general's _ORDERED_COL_DTYPES).
    """
    if config is not None:
        _check_ordered_mapping(config.workers, config.tile_columns)
    if not x.is_cuda:
        raise AssertionError(f"want a CUDA input, got {x.device}")
    device = x.get_device()
    check_current(device)
    if x.dim() not in (2, 3) or not x.is_contiguous():
        return None
    B, R, C = (1, *x.shape) if x.dim() == 2 else x.shape
    out_shape = (*x.shape[:-2], C)
    if len(out_dtypes) < nouts:
        raise AssertionError(f"want {nouts} output dtypes, got {len(out_dtypes)}")
    # The last block's Int32 output index must not wrap past the outputs. Views narrower
    # than a warp are unmeasured with narrow tiles, and _ordered_col_route_ok declines them.
    last = B * C + WARP
    if C < WARP or last >= _INT32_LIMIT:
        return None
    plan = trait_itree_plan(
        trait, R, B * C, x.element_size(), stage=False, device=x.device
    )
    # The planner builds no linear vector folds here; declining one guards future planner
    # changes, since this kernel replays tree folds only.
    if plan is None or plan.shape not in ("looped", "split") or plan.vec_linear:
        return None
    # Single-field traits replay all 32 lanes' leaves statically, compiling in 0.35 s at
    # R = 2048 (fp32/bf16, C = 2048). With per-load stride copies, unmasked replays of
    # 512 leaves per warp (looped R = 8192, full-tile split partitions at
    # R = 32768-131072) compile in 1.5-2.4 s instead of 9.2-10.2 s (B200 fp32/bf16/fp16
    # sums, fp32/bf16 amax). Multi-field traits roll lanes but replay a static lane tree
    # per load, taking 1.3 s at R = 8192 and 2.5-3.1 s at R = 8193-16384 (fp32). The
    # indexed tree takes 0.3-0.75 s, so cap replays at tile.MAX_UNROLL leaves (looped
    # rows up to 8192). Split plans replay exactly tile.MAX_UNROLL leaves per warp, so
    # they fit with no headroom.
    # Looped plans of more than one planner batch always exceed the cap.
    if sum(b[2] for b in plan.batches) * WARP * plan.vec > tile.MAX_UNROLL:
        return None
    split = plan.shape == "split"
    # Partials are indexed in Int32 and partitions ride grid y.
    if split and (
        x.dtype not in _ORDERED_SPLIT_DTYPES
        or B * C * plan.split[0] >= _INT32_LIMIT
        or plan.split[0] > _MAX_NPAR
    ):
        return None
    if config is None:
        config = select_ordered_col_config(
            _hw.caps(x.device).cc if cc is None else cc,
            x.dtype,
            C,
            B,
            plan.split[0] if split else 1,
            trait_type=type(trait),
            nfields=trait.nfields,
            nouts=nouts,
            welford_outs=welford_outputs(trait),
            acc_bits=max(dt.width for dt in trait.fdtypes),
            out_dtypes=tuple(out_dtypes[:nouts]),
            rows=R,
            full_tiles=split or plan.tms[0].exact,
        )
        if config is None:
            if split:
                return None
            config = OrderedColConfig(0)
    outs = [
        torch.empty(out_shape, device=x.device, dtype=dtype)
        for dtype in out_dtypes[:nouts]
    ]
    kernel_x = _flat(x)
    if split:
        plan, combine, kernel_outs = split_partials(trait, plan, B * C, x.device)
    else:
        combine, kernel_outs = None, _flat_outs(outs)
    op = _OrderedColReduce(
        trait,
        plan,
        R,
        C,
        len(kernel_outs),
        full_tiles=config.full_tiles,
        workers=config.workers,
        tile_columns=config.tile_columns,
    )
    # (rows, partitions, last partition's rows, its warp chunk); looped plans read only
    # partitions = 1, their grid height.
    geom = (R, plan.split[0], plan.split[2], plan.split[4]) if split else (R, 1, R, 0)
    args = (Int64(x.storage_offset()), Int32(B * C), Int32(C), *map(Int32, geom))
    key = (
        "ordered_col1" if split else "ordered_col",
        trait_key,
        x.dtype,
        tuple(out.dtype for out in kernel_outs),
        device,
    ) + op.cache_sig

    def build():
        fake_in = _L.fake_compact(torch2cute[kernel_x.dtype], (cute.sym_int64(),))
        fake_outs = [
            _L.fake_compact(torch2cute[out.dtype], (_L.sym(),)) for out in kernel_outs
        ]
        return _compile(op, fake_in, fake_outs, *args, _stream(device))

    fn = cached_plan(_CACHE, key, build, op=f"aten::{trait_key}")
    _L.launch(fn, device, kernel_x, kernel_outs, *args)
    if split:
        flat_outs = _flat_outs(outs)
        _combine_itree_partials(
            trait, trait_key, combine, kernel_outs, flat_outs, R, nouts
        )
    return tuple(outs)


def reduce_col_tile(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtype: torch.dtype,
    threads_per_block: int | None = None,
    npar: int | None = None,
    vec: int | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce dim 0 of unit-column-stride 2D x to (C,), splitting it npar ways, into
    `out` (contiguous, C elements of out_dtype) if given. Inner-tree policies, such as
    the B200 C = 4095 / 16 MiB anchor (b200_ragged_c4095_ordered), hand off to the
    ordered inner-tree kernel instead when it accepts the view; it ignores `out`."""
    if x.dim() != 2:
        raise AssertionError(f"want 2D x, got {tuple(x.shape)}")
    return _reduce_col_tile(
        trait, trait_key, x, [out_dtype], 1, threads_per_block, npar, vec, out
    )[0]


def reduce_col_tile_2out(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    threads_per_block: int | None = None,
    npar: int | None = None,
    vec: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Reduce dim 0 of 2D x to two outputs per column, like reduce_col_tile."""
    if x.dim() != 2:
        raise AssertionError(f"want 2D x, got {tuple(x.shape)}")
    return _reduce_col_tile(
        trait, trait_key, x, out_dtypes, 2, threads_per_block, npar, vec
    )


def reduce_batched_col_tile(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
    threads_per_block: int | None = None,
    npar: int | None = None,
    vec: int | None = None,
    *,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Reduce dim 1 of 3D x, batches packing their rows, to nouts (B, C) outputs; `out`
    is as for reduce_col_tile, with B * C elements, when nouts is 1."""
    if x.dim() != 3:
        raise AssertionError(f"want 3D x, got {tuple(x.shape)}")
    return _reduce_col_tile(
        trait, trait_key, x, out_dtypes, nouts, threads_per_block, npar, vec, out
    )


def _reduce_col_tile(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
    threads_per_block: int | None,
    npar: int | None,
    vec: int | None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    # Stage one compiles a row-major descriptor at a runtime row pitch; batches must pack
    # their rows so (B * R, C) addresses every row.
    packed = x.dim() == 2 or x.stride(0) == x.shape[1] * x.stride(1)
    if x.dim() not in (2, 3) or not x.is_cuda or x.stride(-1) != 1 or not packed:
        raise AssertionError(f"want 2D/3D CUDA rows, got {tuple(x.shape)} {x.stride()}")
    device = x.get_device()
    check_current(device)
    if len(out_dtypes) < nouts:
        raise AssertionError(f"want {nouts} output dtypes, got {len(out_dtypes)}")
    if x.dim() == 2:
        B, (R, C) = 1, x.shape
        rows = x
        out_shape = (C,)
    else:
        B, R, C = x.shape
        rows = torch.as_strided(x, (B * R, C), (x.stride(1), 1), x.storage_offset())
        out_shape = (B, C)
    # Stage one indexes rows as batch * R + row in Int32.
    if B * R >= _INT32_LIMIT:
        raise AssertionError(f"want B * R < 2^31, got B={B}, R={R}")
    if B * C >= _INT32_LIMIT:
        raise AssertionError(f"want B * C < 2^31 outputs, got B={B}, C={C}")
    align = min(
        _L.supported_alignment(rows, tile.align_bytes(C, x.element_size())),
        tile.align_bytes(rows.stride(0), x.element_size()),
    )
    cc = _hw.caps(x.device).cc
    select = functools.partial(
        select_col_config,
        cc,
        x.dtype,
        R,
        C,
        B,
        trait.nfields,
        trait_type=type(trait),
        itemsize=x.element_size(),
        acc_bits=max(dt.width for dt in trait.fdtypes),
        nouts=nouts,
        welford_outs=welford_outputs(trait),
        alignment=align,
        threads_per_block=threads_per_block,
        npar=npar,
        vec=vec,
        out_dtypes=out_dtypes[:nouts],
    )
    cfg = select()
    if cfg.kernel_order == "inner_tree":
        ordered = reduce_ordered_col(trait, trait_key, x, out_dtypes, nouts, cc=cc)
        if ordered is not None:
            return ordered
        # On B200, declined views (e.g. pitched ones) take the shape's linear rule if
        # one matches. SM107 rules ignore itree and keep the config's geometry.
        cfg = select(itree=False)
    # A default vec narrows to the row pitch; an explicit one must divide it.
    pitch_vec = math.gcd(cfg.vec, rows.stride(0)) if vec is None else cfg.vec
    threads_per_block, npar, vec = cfg.threads_per_block, cfg.npar, pitch_vec
    if rows.stride(0) % vec:
        raise ValueError(f"vec must divide the row pitch: {rows.stride(0)=} {vec=}")
    if out is not None and nouts == 1:
        outs = [out.view(out_shape)]
    else:
        outs = [
            torch.empty(out_shape, device=x.device, dtype=dtype)
            for dtype in out_dtypes[:nouts]
        ]
    kernel_outs = [o.reshape(-1) for o in outs]
    total = B * C
    nchunks = Int32(total // vec)
    batch_chunks = Int32(C // vec) if x.dim() == 3 else None
    q, nrows = Int32(-(-R // npar)), Int32(R)

    single = npar == 1
    if cfg.partial_layout not in ("partition", "column"):
        raise ValueError(f"unknown partial layout {cfg.partial_layout!r}")
    pc = cfg.partial_layout == "partition"
    width = cfg.combine_columns
    if width and not pc:
        raise ValueError("combine_columns reads partition-major partials")
    # Build the tiled combine first so an invalid width raises before stage one launches.
    tiled = PartialColumns(trait, width, nouts) if width else None
    op = tile.TileReduce(
        trait,
        torch2cute[rows.dtype],
        "col",
        C,
        threads_per_block=threads_per_block,
        nouts=nouts,
        final=single,
        vec=vec,
        batched_col=x.dim() == 3,
        pc=pc,
        unroll=cfg.unroll,
        col_group=cfg.col_group,
    )
    parts = (
        []
        if single
        else [
            torch.empty(
                total * npar,
                device=x.device,
                dtype=cute2torch[trait.fdtypes[f]],
            )
            for f in range(trait.nfields)
        ]
    )
    dsts = kernel_outs if single else parts

    def _fake():
        # Dynamic descriptors require vec divisibility; None avoids a 1.27x unused argument.
        return (
            [_L.fake_rows(torch2cute[rows.dtype], _L.sym(vec), vec, align=align)],
            [_L.fake_compact(torch2cute[d.dtype], (_L.sym(),)) for d in dsts],
            nchunks,
            batch_chunks,  # nwaves slot: column chunks per batch
            nrows,
            q,
            Int32(npar),
            None,  # the general axis's decode: exts, strides, in_base, limit
            None,
            None,
            None,
            None,
            None,
            _stream(device),
        )

    # vec can be narrower than the compile-time alignment, so key both.
    key = (
        "coltile",
        trait_key,
        x.dtype,
        tuple(out_dtypes[:nouts]),
        align,
        device,
    ) + op.cache_sig
    build = lambda: _compile(op, *_fake())  # noqa: E731
    _L.launch(
        cached_plan(_CACHE, key, build, op=f"aten::{trait_key}"),
        device,
        [rows],
        dsts,
        nchunks,
        batch_chunks,
        nrows,
        q,
        Int32(npar),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    if single:
        return tuple(outs)

    pdt = tuple(pp.dtype for pp in parts)
    if tiled is not None:
        key2 = (
            "coltile2t",
            trait_key,
            tuple(out_dtypes[:nouts]),
            pdt,
            device,
        ) + tiled.cache_sig
        build2 = lambda: _compile(  # noqa: E731
            tiled,
            [_L.fake_compact(torch2cute[pp.dtype], (_L.sym(),)) for pp in parts],
            [
                _L.fake_compact(torch2cute[out.dtype], (_L.sym(),))
                for out in kernel_outs
            ],
            Int32(total),
            nrows,
            Int32(npar),
            _stream(device),
        )
        fn2 = cached_plan(_CACHE, key2, build2, op=f"aten::{trait_key}")
        _L.launch(
            fn2, device, list(parts), kernel_outs, Int32(total), nrows, Int32(npar)
        )
        return tuple(outs)

    # Fold npar partials and project with true R; partition-major partials use threads per column.
    if not pc:
        s2 = ReduceBlock(
            trait,
            count=npar,
            num_o=total,
            red_pairs=[(npar, 1)],
            kept_pairs=[(total, npar)],
            from_partials=True,
            project_n=R,
            nouts=nouts,
            final=True,
            block=128,
        )
        key2 = (
            "coltile2b",
            trait_key,
            tuple(out_dtypes[:nouts]),
            pdt,
        ) + s2.cache_sig
        _launch(s2, key2, parts, kernel_outs)
        return tuple(outs)

    # Shared combine mode uses nchunks as B * C and nrows as true R; q is unused.
    op2 = tile.TileReduce(
        trait,
        torch2cute[rows.dtype],
        "col",
        total,
        threads_per_block=threads_per_block,
        nouts=nouts,
        vec=1,
        combine=True,
    )

    def _fake2():
        # Row nwaves and split q are unused.
        return (
            [_L.fake_compact(torch2cute[pp.dtype], (_L.sym(),)) for pp in parts],
            [
                _L.fake_compact(torch2cute[out.dtype], (_L.sym(),))
                for out in kernel_outs
            ],
            Int32(total),
            None,  # nwaves
            Int32(R),
            None,  # q
            Int32(npar),
            None,  # the general axis's decode
            None,
            None,
            None,
            None,
            None,
            _stream(device),
        )

    key2 = (
        "coltile2",
        trait_key,
        x.dtype,
        tuple(out_dtypes[:nouts]),
        pdt,
        device,
    ) + op2.cache_sig
    build2 = lambda: _compile(op2, *_fake2())  # noqa: E731
    _L.launch(
        cached_plan(_CACHE, key2, build2, op=f"aten::{trait_key}"),
        device,
        list(parts),
        kernel_outs,
        Int32(total),
        None,
        Int32(R),
        None,
        Int32(npar),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    return tuple(outs)
