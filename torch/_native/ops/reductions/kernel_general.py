# Reduction dispatcher and general-axis plan for the shared TileReduce kernel.
# TensorIterator geometry handles every layout. Runtime values keep kernel count
# O(op * dtype * pair-count), except that the gated general-axis inner-tree path
# compiles per reduction length, and per output count below the plan's rows_per_block;
# cache_sig compiles decode depths, outputs, index mode, projection/partial mode, and
# fold clamps. The uniform Welford tree also compiles count // block and a tail flag, up
# to 127 kernels per configuration. Inputs must be on the current device.

import math
import os
from collections.abc import Callable, Sequence
from typing import Any, cast, Literal, NamedTuple

import cutlass.cute as cute
from cutlass import Int32, Int64

import torch
from torch._tensor_iterator import reduce_op

from ...cutedsl import hw_caps as _hw, launch as _L
from ...cutedsl.dtypes import cute2torch, torch2cute
from ...cutedsl.plan_cache import cached_plan, LRUCache
from ...utils.device import check_current
from . import tile
from .inner_tree_plan import (
    _INNER_TREE_ENV,
    _K_INNER_TREE_THRESHOLD,
    _K_TWO_KERNEL_THRESHOLD,
)
from .traits import (
    AbsMaxOps,
    AbsMinOps,
    AMaxOps,
    AMinOps,
    ArgMaxOps,
    ArgMinOps,
    MeanOps,
    NormOps,
    ProdOps,
    SumOps,
    WARP,
    welford_outputs,
    WelfordOps,
)


# (extent, element-stride) pairs from TensorIterator, fastest dim first.
Pairs = Sequence[tuple[int, int]]
_INT32_LIMIT = 1 << 31
_GRID_X_MAX = _INT32_LIMIT - 1


class ReduceBlock:
    def __init__(
        self,
        trait: Any,
        *,
        count: int,
        num_o: int,
        red_pairs: Sequence[tuple[int, int]],
        kept_pairs: Sequence[tuple[int, int]],
        in_base: int = 0,
        limit: int | None = None,
        project_n: int | None = None,
        nouts: int = 1,
        final: bool = True,
        gidx_from: Literal["r", "chunk"] = "r",
        flat_tail: bool = False,
        ragged_chunk: bool = False,
        rotate_chunks: bool = False,
        from_partials: bool = False,
        block: int = 128,
        order: Literal["linear", "inner_tree"] = "linear",
        itree: Any = None,
        uniform_tree: bool = False,  # preconditions: tile._uniform_tree_issue
        load_round: torch.dtype | None = None,
        # (extent, element-stride) pairs of a strided final output, decoded like the kept
        # pairs, and its flat storage offset; None stores densely.
        out_pairs: Sequence[tuple[int, int]] | None = None,
        out_base: int = 0,
    ) -> None:
        self.trait = trait
        self.count = count  # elements reduced per output (= prod red exts)
        self.num_o = num_o  # number of outputs / blocks (= prod kept exts)
        # An extent-one reduced axis can coalesce away, leaving no reduced pairs.
        self.red_pairs = tuple(red_pairs)
        self.kept_pairs = tuple(kept_pairs)
        self.npairs_red = len(self.red_pairs)
        self.npairs_kept = len(self.kept_pairs)
        self.wide_count = count >= _INT32_LIMIT
        self.wide_output = num_o >= _INT32_LIMIT
        index_extent = limit - in_base if flat_tail and limit is not None else limit
        index_extent = count if index_extent is None else index_extent
        if getattr(trait, "has_index", False) and index_extent > _INT32_LIMIT:
            raise ValueError(
                "index reductions require indices representable in Int32, got "
                f"{index_extent=}"
            )
        self.in_base = in_base  # flat input offset of output coordinate 0
        # Ragged tail bound: an absolute storage offset under flat_tail, and each output's
        # reduced count, relative to its run, under ragged_chunk.
        self.limit = limit if limit is not None else count
        # Projection divisor: count normally, or original L when stage 2 folds G partials.
        self.project_n = project_n if project_n is not None else count
        self.nouts = nouts
        self.final = final
        self.gidx_from = gidx_from  # "r", or "chunk" for splits
        self.flat_tail = flat_tail  # clamp reduce-all stage 1 to limit
        self.ragged_chunk = ragged_chunk  # clamp each output's reduced run
        self.from_partials = from_partials
        self.block = block
        self.out_pairs = None if out_pairs is None else tuple(out_pairs)
        self.out_base = out_base
        if self.out_pairs is not None and (
            flat_tail or ragged_chunk or self.wide_output
        ):
            raise ValueError(
                "strided outputs reuse limit for their base and q for the grid"
            )
        # Plan one general-axis block per output; the shared body performs mixed-radix folding.
        self.tile = tile.TileReduce(
            trait,
            None,
            "general",
            0,
            threads_per_block=block,
            nouts=nouts,
            final=final,
            combine=from_partials,
            npairs_red=self.npairs_red,
            npairs_kept=self.npairs_kept,
            wide_count=self.wide_count,
            wide_output=self.wide_output,
            gidx_from=gidx_from,
            flat_tail=flat_tail,
            ragged_chunk=ragged_chunk,
            rotate_chunks=rotate_chunks,
            order=order,
            itree=itree,
            uniform_tree_count=count if uniform_tree else None,
            load_round=None if load_round is None else torch2cute[load_round],
            npairs_out=0 if self.out_pairs is None else len(self.out_pairs),
        )

    @property
    def cache_sig(self) -> tuple[Any, ...]:
        # Derive the key from every const_expr baked by the shared body.
        return self.tile.cache_sig

    @property
    def geom_sig(self) -> tuple[Any, ...]:
        # Cache boxed runtime geometry (~6us) separately while sharing the structural kernel.
        return (
            self.count,
            self.num_o if self.wide_output else None,
            self.red_pairs,
            self.kept_pairs,
            self.project_n,
            self.out_pairs,
        )


# Host-side geometry and plans; no kernels below.
_stream = _L.stream
# _L.compile_kernel uses fake operands and tvm-ffi, avoiding per-call tensor wrapping.
_compile = _L.compile_kernel

# The compiled-kernel caches (_COMPILE_CACHE, kernel_rowtile._CACHE,
# kernel_coltile._CACHE and kernel_xcta._PLAN) stay unbounded: evicting a kernel drops
# its last reference and CuTeDSL unloads its CUDA module, which a captured CUDA graph
# may still launch. kernel_general._PLAN, kernel_xcta._GEOM and _REPLAYS can be LRUs
# since these caches keep the kernels alive.
_COMPILE_CACHE = {}  # structural key -> compiled kernel (one per cache_sig)
# (structural key, geom_sig) -> (compiled fn, pre-boxed geometry args)
_PLAN = LRUCache(1024)


def _fakes(
    ts: Sequence[torch.Tensor],
    *,
    int64_extent: bool = False,
    alignments: Sequence[int] | None = None,
) -> list[Any]:
    # Dynamic flat descriptors let one structural kernel serve every length.
    return [
        _L.fake_compact(
            torch2cute[t.dtype],
            (cute.sym_int64() if int64_extent else _L.sym(),),
            align=None if alignments is None else alignments[i],
        )
        for i, t in enumerate(ts)
    ]


def _exts(pairs: Pairs, wide: bool = False) -> list[Any] | None:
    # FastDivmod takes Int32 extents, and its dividends (r < count, o < num_o) stay
    # below 2^31; wider decodes use native Int64 division.
    dtype = Int64 if wide else Int32
    return [dtype(ext) for ext, _ in pairs] or None


def _strides(pairs: Pairs) -> list[Any] | None:
    return [Int64(strd) for _, strd in pairs] or None


def _geom_args(op: ReduceBlock) -> tuple[Any, ...]:
    # Runtime geometry: both decodes' extents/strides; bounds are boxed per call.
    # Wide outputs take the fewest grid rows and split them evenly, so fewer than
    # grid_y dead blocks fold without storing.
    grid_y = -(-op.num_o // _GRID_X_MAX) if op.wide_output else None
    grid_x = None if grid_y is None else -(-op.num_o // grid_y)
    if grid_x is None and op.out_pairs is not None:
        grid_x = op.num_o  # TileReduce reads a strided output's grid from q
    return (
        (Int64 if op.wide_count else Int32)(op.count),
        None,
        Int64(op.project_n),
        None if grid_x is None else Int32(grid_x),
        None if grid_y is None else Int32(grid_y),
        _exts(op.red_pairs, op.wide_count),
        _strides(op.red_pairs),
        # Output pairs follow the kept pairs (TileReduce npairs_out).
        _exts(op.kept_pairs + (op.out_pairs or ()), op.wide_output),
        _strides(op.kept_pairs + (op.out_pairs or ())),
    )


def _launch(
    op: ReduceBlock,
    key: tuple[Any, ...],
    ins: Sequence[torch.Tensor],
    outs: Sequence[torch.Tensor],
) -> None:
    # _PLAN caches boxed geometry (~6us); _COMPILE_CACHE deduplicates structural kernels.
    op_name = key[1]
    alignments = None
    itree = op.tile.itree
    if (
        op.tile.order == "inner_tree"
        and itree.shape == "combine"
        and itree.combine_grp > 1
    ):
        # Grouped and async folds need the partials' proven alignment in the fake descriptors,
        # or autovec_copy narrows to element loads.
        alignments = tuple(itree.combine_grp * t.element_size() for t in ins)
        if any(
            _L.supported_alignment(t, align) < align
            for t, align in zip(ins, alignments)
        ):
            raise ValueError(
                "inner-tree grouped combine requires aligned partial buffers"
            )
        key += (("input_alignments", alignments),)
    # Entry points check that this device is current.
    device = ins[0].get_device()
    key = (device,) + key
    # The input offset is boxed per call so offset views share a plan.
    limit = op.limit if op.out_pairs is None else op.out_base
    bounds = (Int64(op.in_base), Int64(limit))
    plan = _PLAN.get((key, op.geom_sig))
    if plan is None:
        fn = cached_plan(
            _COMPILE_CACHE,
            key,
            lambda: _compile(
                op.tile,
                # A flat input storage span can exceed 2**31 even though each
                # decoded kept and reduced extent fits Int32.
                _fakes(ins, int64_extent=True, alignments=alignments),
                _fakes(outs, int64_extent=op.wide_output or op.out_pairs is not None),
                *_geom_args(op),
                *bounds,
                _stream(device),
            ),
            op=f"aten::{op_name}",
        )
        plan = (fn, _geom_args(op))
        _PLAN[(key, op.geom_sig)] = plan
    fn, geom = plan
    _L.launch(fn, device, list(ins), list(outs), *geom, *bounds)


def _ti_pairs(x: torch.Tensor, out: torch.Tensor) -> tuple[Pairs, Pairs]:
    """Return reduced and kept (extent, input-stride) pairs from TensorIterator.
    Zero output stride marks reductions; kept dimensions sort by output stride for
    fastest-first block decoding. Reduced pairs retain TensorIterator order.
    """
    it = reduce_op(out, x)
    in_str = it.element_strides(it.noutputs)  # input operand follows the outputs
    out_str = it.element_strides(0)
    red = [(it.shape[i], in_str[i]) for i in range(it.ndim) if out_str[i] == 0]
    kept = [
        (it.shape[i], in_str[i], out_str[i]) for i in range(it.ndim) if out_str[i] != 0
    ]
    kept.sort(key=lambda p: p[2])  # fastest output dim first
    return red, [(e, s) for e, s, _ in kept]


def _probe(x: torch.Tensor, red_axes: set[int]) -> torch.Tensor:
    # Give reduce_op an independent output with reduced dimensions set to one. Sharing this
    # decode keeps classification and fallback consistent; a view of x would materialize COW.
    return torch.empty(
        [1 if i in red_axes else s for i, s in enumerate(x.shape)],
        device=x.device,
        dtype=x.dtype,
    )


def _flat(x: torch.Tensor) -> torch.Tensor:
    # View all storage at stride one because TI strides are storage-relative; reshape could copy.
    n = max(x.untyped_storage().nbytes() // x.element_size(), 1)
    return torch.as_strided(x, (n,), (1,), storage_offset=0)


def _flat_outs(outs: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return [out.reshape(-1) for out in outs]


def _physical_col_view(
    x: torch.Tensor,
    red_axes: set[int],
    red_pairs: Pairs,
    kept_pairs: Pairs,
    count: int,
    num_o: int,
) -> torch.Tensor | None:
    """Return TI's column view, or None: one reduced pair (count, row stride) over kept
    (C, 1) is (count, C), and a second kept pair (B, count * row stride), batches that
    pack their rows, makes it (B, count, C). Rows may be pitched but must keep C's vector
    alignment and not overlap, and several reduced axes must merge in logical order (index traits number
    reduced positions logically)."""
    if len(red_pairs) != 1 or not 1 <= len(kept_pairs) <= 2 or kept_pairs[0][1] != 1:
        return None
    strides = [x.stride(a) for a in sorted(red_axes) if x.shape[a] != 1]
    if strides != sorted(set(strides), reverse=True):
        return None
    pitch, C = red_pairs[0][1], kept_pairs[0][0]
    if pitch < C:
        return (
            None  # overlapping (e.g. expanded) rows keep the general split's rotation
        )
    if tile.align_bytes(pitch, x.element_size()) < tile.align_bytes(
        C, x.element_size()
    ):
        return None
    if len(kept_pairs) == 1:
        return torch.as_strided(x, (count, C), (pitch, 1), x.storage_offset())
    B, batch_stride = num_o // C, kept_pairs[1][1]
    # Stage one indexes batched rows as batch * R + row in Int32.
    if batch_stride != count * pitch or B * count >= _INT32_LIMIT:
        return None
    shape, strides = (B, count, C), (batch_stride, pitch, 1)
    return torch.as_strided(x, shape, strides, x.storage_offset())


# CUDA-graph timings of the batched column kernel against the general kernel (sum, amax,
# argmax, var_mean, max.dim and aminmax; fp32/bf16/fp16; 8-512 MiB): R <= 64 wins at
# every C (B200 2.3-21x, H100 2.5-18x). Longer R needs C >= 16, and two outputs also
# need B * C >= 8192 kept outputs; past those, views of 16 MiB and up run 0.92-12x on
# B200 and 1.2-12x on H100. Every admitted regression sits at R = 1024, C = 16: argmax,
# amax and sum on 8 MiB inputs (B200 0.73-0.94x, H100 0.83-1.0x), and B200 fp32 argmax
# and fp16 var_mean at 16 MiB (0.92-0.94x); the same shapes run 2.0-3.6x at 512 MiB.
# Earlier B200 timings put narrower C at 0.24-1.0x. Other architectures keep the general
# kernel.
_BATCHED_COL_CCS = ((9, 0), (10, 0))
_BATCHED_COL_SHORT_R = 64
_BATCHED_COL_MIN_C = 16
_BATCHED_COL_2OUT_MIN_OUTPUTS = 8192


def _col_route_ok(view: torch.Tensor, nouts: int, cc: tuple[int, int]) -> bool:
    """Whether the unordered column kernels beat the general kernel on this view."""
    if view.dim() == 2 and nouts == 1:
        # The single-output 2D route predates the measured batched and two-output routes.
        return True
    if cc not in _BATCHED_COL_CCS:
        return False
    B, R, C = (1, *view.shape) if view.dim() == 2 else view.shape
    if R <= _BATCHED_COL_SHORT_R:
        return True
    return C >= _BATCHED_COL_MIN_C and (
        nouts == 1 or B * C >= _BATCHED_COL_2OUT_MIN_OUTPUTS
    )


def _ti_rows(
    x: torch.Tensor,
    red_axes: set[int],
    red_pairs: Pairs,
    kept_pairs: Pairs,
    *,
    any_order: bool,
) -> torch.Tensor | None:
    """View x as TI's (rows, N) reduction, or None: one unit-stride reduced pair and at
    most one kept pair at a pitch of at least N, so packed, pitched and channels-last
    rows share one view; overlapping (e.g. expanded) rows decline. Index traits number
    reduced positions logically, so unless any_order the reduced axes must merge in
    logical order."""
    if len(red_pairs) != 1 or red_pairs[0][1] != 1 or len(kept_pairs) > 1:
        return None
    if not any_order:
        strides = [x.stride(a) for a in sorted(red_axes) if x.shape[a] != 1]
        if strides != sorted(set(strides), reverse=True):
            return None
    n = red_pairs[0][0]
    rows, pitch = kept_pairs[0] if kept_pairs else (1, n)
    if pitch < n:
        return None
    return torch.as_strided(x, (rows, n), (pitch, 1), x.storage_offset())


def _logical_red_pairs(x: torch.Tensor, red_axes: set[int]) -> Pairs | None:
    """Fastest-first (extent, stride) pairs of the reduced axes in logical order, or None
    when their strides already decrease logically, so TI's storage-ordered merge keeps
    that order. Index traits number reduced positions logically and decode these."""
    axes = [a for a in sorted(red_axes) if x.shape[a] != 1]
    strides = [x.stride(a) for a in axes]
    if strides == sorted(set(strides), reverse=True):
        return None
    return [(x.shape[a], x.stride(a)) for a in reversed(axes)]


# Input dtypes of the B200 launch policies.
_B200_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_B200_CCS = ((10, 0),)
# The wide strided one-field rule's traits (see select_general_config).
_B200_STRIDED_ONE_FIELD = (SumOps, ProdOps, MeanOps)
# The B200 index rules' traits; they also need 32-bit accumulators (int32 indices).
_B200_INDEX = (ArgMaxOps, ArgMinOps)
# The b200_strided_c256 rule's traits besides Welford (see select_general_config):
# sum, mean, amax, amin and the index traits were measured under c256, while prod,
# nansum and the norms were not, so they keep the default config.
_B200_STRIDED_C256 = (SumOps, MeanOps, AMaxOps, AMinOps, *_B200_INDEX)
# Input dtypes and view-size anchors of the SM107 launch policies, and the one-field
# trait types they measured. Their rules are named rubin_*. They come from
# SM107 measurements at the _SM107_SIZES anchors; unlike the B200 rules, the ratios are
# not recorded here.
_SM107_DTYPES = (torch.float32, torch.bfloat16)
_SM107_CCS = ((10, 7),)
_SM107_MIN_SIZE, _SM107_MID_SIZE = 16 << 20, 64 << 20
_SM107_256MIB, _SM107_MAX_SIZE = 256 << 20, 2 << 30
_SM107_SIZES = (_SM107_MIN_SIZE, _SM107_MID_SIZE, _SM107_256MIB, _SM107_MAX_SIZE)
_SM107_FULL_SIZES = _SM107_SIZES[2:]
_SM107_ONE_FIELD = (SumOps, MeanOps, AMaxOps)


def _sm107_outputs(
    dtype: torch.dtype, trait_type: type, nfields: int, nouts: int
) -> tuple[torch.dtype, ...]:
    """The outputs SM107's column and full-reduction policies were measured with: int64
    indices, the input dtype for amax and Welford, and fp32 otherwise."""
    natural = torch.int64 if nfields == 2 else torch.float32
    if nfields == 3 or trait_type is AMaxOps:
        natural = dtype
    return (natural,) * nouts


# B200 CUDA-graph timings against _try_indexed_itree (sum fp32/bf16/fp16, argmax and
# var_mean fp32/fp16; R 20-20000, B * C 32-524288; bitwise equal): ordered columns win
# 1.1-11x once B * C fills the GPU, but one 32-output block per tile leaves SMs idle
# below that (0.16-0.6x), and wider traits need more outputs. At 1-16x those output
# minimums and R = 128-8192, every other routed trait in fp32/bf16/fp16 (mean, prod,
# nansum, norm1/2, amax, amin, absmax, absmin, all, any, count_nonzero, argmin,
# max.dim, min.dim, aminmax, var and std) runs 1.0-13x. General-p norms (an exp/log
# leaf; p = 3 measured) run 0.34-2.3x below 16384 outputs and 1.1-2.6x from there.
# The route starts at the shortest measured win, R = 128 (reduce_ordered_col declines
# the multirow plans of rows up to 32 for fp32 and 64 for 16-bit inputs anyway). The
# looped route stops at R = 8192, the longest looped row within reduce_ordered_col's
# replay cap of tile.MAX_UNROLL leaves (see the compile timings there). Each R compiles
# once per mapping (see kernel_coltile.OrderedColConfig.min_blocks) and stride width.
# Routing dtypes and ccs, deliberately separate from the launch-policy _B200_DTYPES and
# _B200_CCS: the route and the policies are measured and extended independently. On
# B200, split views without a table entry run only on select_ordered_col_config's
# fallback, which is gated on _B200_CCS and _B200_DTYPES.
# See the comment on kernel_coltile._ORDERED_COL_CONFIGS for which views reach entries.
_ORDERED_COL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_ORDERED_COL_CCS = ((10, 0),)
_ORDERED_COL_MIN_R = 128
_ORDERED_COL_MAX_R = 8192
_ORDERED_COL_MIN_OUTPUTS = {1: 2048, 2: 16384, 3: 32768}
_ORDERED_COL_GENERAL_NORM_MIN_OUTPUTS = 16384
# Plans split past _K_TWO_KERNEL_THRESHOLD batches of _K_INNER_TREE_THRESHOLD rows, so
# above 24576 rows. The split route serves every single-field B = 1 view from C = 128,
# with no upper R bound. Against the indexed tree on B200 (bitwise equal everywhere),
# sum, mean, prod, amax, amin, nansum, absmax, absmin and norm1/2 won 1.45-8.5x at R
# 32768-262144; sum, amax, all, any and count_nonzero won 4.4-39x at R 512K-4M (C
# 128-4096), and all, any and count_nonzero 1.4-16x at R 32768-1M. At B * C = 32 views
# ran 0.37-2.6x. Below 192 columns, low R loses: at C = 128, R 24577-28000 ran sum at
# 1.07-1.21x but all at 0.82-0.96x and bf16 count_nonzero at 0.94-0.97x, while all and
# any won 1.43-1.49x at R = 32768 and every trait 1.30-2.11x from R = 32769, so narrow
# views route from R = 32768; C = 192 and 256 won 1.19-3.3x at every R from 24577.
# General-p norms (an exp/log leaf; p = 3 and 0.5 measured) run 0.34-0.36x at C = 128
# and R = 32768 but 1.0-2.1x from C = 1024. Routed views compile one stage-one kernel
# per mapping, stride width and whole or ragged last partition, not per R: on first
# call (B200), single-field split views took 1.5-2.4 s with whole partitions and
# 3.2-3.8 s with a ragged last one (C = 128), and a new partition count on a compiled
# stage one 0.13-0.34 s for its stage-two combine, against 0.55 s per R for the indexed
# tree.
_ORDERED_SPLIT_MIN_R = _K_TWO_KERNEL_THRESHOLD * _K_INNER_TREE_THRESHOLD + 1
_ORDERED_SPLIT_MIN_OUTPUTS = 128
_ORDERED_SPLIT_GENERAL_NORM_MIN_OUTPUTS = 1024
_ORDERED_SPLIT_NARROW_OUTPUTS = 192
_ORDERED_SPLIT_NARROW_MIN_R = 32768


def _general_norm(trait: Any) -> bool:
    return isinstance(trait, NormOps) and trait.p not in (1.0, 2.0)


def _ordered_col_route_ok(view: torch.Tensor, trait: Any) -> bool:
    """Whether the ordered column kernel beats the indexed tree at this view's shape and
    output count. Callers check _ORDERED_COL_CCS and _ORDERED_COL_DTYPES."""
    B, R, C = (1, *view.shape) if view.dim() == 2 else view.shape
    # Narrow tiles are unmeasured on views narrower than a warp; reduce_ordered_col
    # declines them too.
    if C < WARP:
        return False
    general_norm = _general_norm(trait)
    if R >= _ORDERED_SPLIT_MIN_R:
        min_outputs = _ORDERED_SPLIT_MIN_OUTPUTS
        if general_norm:
            min_outputs = _ORDERED_SPLIT_GENERAL_NORM_MIN_OUTPUTS
        narrow = C < _ORDERED_SPLIT_NARROW_OUTPUTS and R < _ORDERED_SPLIT_NARROW_MIN_R
        return trait.nfields == 1 and B == 1 and C >= min_outputs and not narrow
    min_outputs = _ORDERED_COL_MIN_OUTPUTS[min(trait.nfields, 3)]
    if general_norm:
        min_outputs = _ORDERED_COL_GENERAL_NORM_MIN_OUTPUTS
    return _ORDERED_COL_MIN_R <= R <= _ORDERED_COL_MAX_R and B * C >= min_outputs


# Largest one-block register-loaded row; only merging uses smem. Larger uses multi-CTA.
_MAX_ROW_BYTES = 192 * 1024
# Bound loads when odd or prime N collapses vector width. Width 4097 needs 65 scalar
# loads for 16-bit inputs; keeping it on rowtile measured 41us instead of 102us.
_ONESHOT_MAX_LOADS = 65
# Minimum reduced elements per output before a cross-CTA split is worth its second launch.
_SPLIT_MIN_COUNT = 256
# Bytes per output from which a split's stage one takes a trait-specific grid multiplier.
_WIDE_SPLIT_MIN_BYTES = 32 * 1024 * 1024
# fp32 Welford's wide splits target twice the baseline stage-one grid; _reduce splits
# only below sm * _K0_ALL_GRID_MULT outputs, which bounds the stage-one CTAs.
_WELFORD_SPLIT_GRID_MULT = 8

# General-axis occupancy baselines, not a tuned performance surface.
_K0_BLOCK = 128
_K0_ALL_BLOCK = 256
_K0_ALL_GRID_MULT = 4


class _AllConfig(NamedTuple):
    block: int = _K0_ALL_BLOCK
    grid_mult: int = _K0_ALL_GRID_MULT


def select_all_config(
    cc: tuple[int, int],
    dtype: torch.dtype,
    count: int,
    *,
    trait_type: type,
    acc_bits: int,
) -> _AllConfig:
    size = count * dtype.itemsize
    if (
        cc in _B200_CCS
        and dtype in _B200_DTYPES
        and size in (256 << 20, 2 << 30)
        and acc_bits == 32
        and trait_type in _B200_INDEX
    ):
        return _AllConfig(block=512, grid_mult=8)
    return _AllConfig()


class _GeneralConfig(NamedTuple):
    block: int = _K0_BLOCK
    kernel_order: Literal["linear", "inner_tree"] = "linear"
    rule: str = "general_default"
    uniform_tree: bool = False


def select_general_config(
    cc: tuple[int, int],
    dtype: torch.dtype,
    count: int,
    num_o: int,
    red_pairs: Pairs,
    kept_pairs: Pairs,
    *,
    trait_type: type,
    nfields: int,
    nouts: int,
    welford_outs: int,
    acc_bits: int,
    alignment: int,
) -> _GeneralConfig:
    # One-output strided reductions on B200 at 512 MiB: 128 threads ran 0.87x (fp32) and
    # 0.65x (bf16) of 256; 1-16 MiB were within 12% either way.
    if num_o == 1:
        return _GeneralConfig(block=_K0_ALL_BLOCK, rule="general_one_output")
    strided = (
        tuple(red_pairs) == ((count, 2),)
        and tuple(kept_pairs) == ((num_o, 2 * count),)
        and acc_bits == 32
        and alignment >= tile.TRANSFER_ALIGNMENT
    )
    strided_row = strided and cc in _B200_CCS and dtype in _B200_DTYPES
    # Against the default config on B200 (fp16/bf16/fp32, 2 to 256K outputs), the c256
    # inner tree ran 1.03-6.2x at every output count (1.8-3.3x at 2-8 outputs). The
    # wider rules ran 0.76-0.95x below 2048 outputs, which keep the default config (a
    # two-stage split below sm_count * 4 outputs), and 1.0-3.1x from 2048 with no upper
    # bound (fp32 sum at count 1024: 1.0x). Amax and amin skip the wide one-field rule:
    # amax ran 0.88-0.94x at count 4096 and for fp32 at count 1024, against 1.7-2.6x
    # under c256. Under c256, amin ran 1.14-2.96x and amax 1.17-2.89x (counts 256 and
    # 257, 2 to 256K outputs).
    wide = strided_row and count in (1024, 4095, 4096) and num_o >= 2048
    if (
        strided_row
        and count in (256, 257)
        and (trait_type in _B200_STRIDED_C256 or welford_outs == nouts)
    ):
        return _GeneralConfig(kernel_order="inner_tree", rule="b200_strided_c256")
    if wide and trait_type in _B200_INDEX:
        block = 32 if count == 1024 and dtype in (torch.float16, torch.bfloat16) else 64
        return _GeneralConfig(block=block, rule="b200_strided_index")
    if wide and welford_outs == nouts:
        return _GeneralConfig(block=64, rule="b200_strided_welford", uniform_tree=True)
    if wide and trait_type in _B200_STRIDED_ONE_FIELD:
        return _GeneralConfig(block=32, rule="b200_strided_one_field")
    sm107 = cc in _SM107_CCS and dtype in _SM107_DTYPES
    if not (sm107 and strided and count == 1024):
        return _GeneralConfig()
    # Only the measured total sizes switch policy, so a view's bits can change with
    # its output count.
    size = num_o * count * dtype.itemsize
    if size not in _SM107_SIZES:
        return _GeneralConfig()
    if size in _SM107_FULL_SIZES and trait_type is SumOps:
        return _GeneralConfig(block=64, rule="rubin_strided_sum")
    # Two-output var_mean follows var's measurements without its own.
    if welford_outs == nouts:
        return _GeneralConfig(kernel_order="inner_tree", rule="rubin_strided_welford")
    if size > _SM107_MIN_SIZE:
        if trait_type in _SM107_ONE_FIELD and nfields == 1:
            return _GeneralConfig(kernel_order="inner_tree", rule="rubin_strided_inner")
        # Only argmax with int32 indices (32-bit accumulators) was measured.
        argmax = trait_type is ArgMaxOps
        if argmax and (dtype == torch.bfloat16 or size == _SM107_MAX_SIZE):
            return _GeneralConfig(
                kernel_order="inner_tree", rule="rubin_strided_argmax"
            )
    return _GeneralConfig()


def _oneshot_ok(x: torch.Tensor) -> bool:
    # Require both the row-size and per-thread-load bounds.
    N = x.shape[-1]
    if N * x.element_size() > _MAX_ROW_BYTES:
        return False
    from . import kernel_rowtile as rt

    width = x.element_size() * 8
    vec = math.gcd(N, 128 // width)
    threads_per_row = max(WARP, rt.row_config(N, width).threads_per_row)
    return -(-N // (threads_per_row * vec)) <= _ONESHOT_MAX_LOADS


# B200 CUDA-graph timings of ragged-vector rows against the paths they preempt (sum
# fp16/bf16/fp32, argmax fp32, var_mean; odd N 3 to 2^24 + 1, 4 rows to 256 MiB): they
# win 1.01-3.9x for 255 <= N <= 16383 (var_mean from N = 1024; bf16 var_mean ran 0.72x
# at N = 255), but narrow rows (N = 3, 33) run 0.02-0.9x and long rows (N >= 65535)
# 0.01-2.5x, losing badly when few rows leave the cross-CTA split faster. Inside the
# band, mean, prod, amax, amin, nansum, norm1/2 and count_nonzero (fp16/bf16/fp32) and
# argmin, aminmax and max/min.dim (fp32) run 0.97-3.9x. Absmax and absmin (0.88-0.91x)
# and general-p norms (0.57-0.92x; p = 3 and 0.5) lose at N = 255, so they start at
# N = 1023. Welford traits start at N = 1025, the narrowest odd width that won; the
# floor also covers even widths and a pitch that is not whole vectors, which were not
# measured for Welford below 1025. Var, std, var_mean and std_mean (fp16/bf16/fp32,
# N = 1025-16383, 64 and 4096 rows) ran 1.09-2.3x. All and any (fp16/bf16/fp32,
# N = 255-16383, 2 to 4096 rows) ran 1.07-2.4x, and two- and three-row sums 1.28-1.91x.
# WelfordOps(return_mean=True) is unmeasured, so it takes the Welford floor too. One
# kernel per launch class serves every width and pitch. Even widths that are not whole
# vectors (16-bit N = 1026-4102, fp32 N = 1026-4102 with N % 4 == 2) ran 0.96-1.6x
# against the vector-class kernel they replace, but 0.67-1.03x at N = 258/260, so they
# start at N = 1023. Whole widths at a pitch that is not whole vectors have only the
# general kernel to fall back to, which ran them 1.8-2.1x slower (16384 rows of 1024 at
# pitch 1025).
# Ragged rows give up batch invariance: a row's scalar prefix depends on its row index
# and pitch, so identical rows can differ in the last bits, within or across calls.
_RAGGED_ROW_MIN_N = 255
_RAGGED_ROW_LATE_MIN_N = 1023
_RAGGED_ROW_WELFORD_MIN_N = 1025
_RAGGED_ROW_MAX_N = 16383


def _ragged_row_min_n(trait: Any) -> int:
    """The narrowest row a trait takes ragged vectors at."""
    if isinstance(trait, WelfordOps):
        return _RAGGED_ROW_WELFORD_MIN_N
    late = isinstance(trait, (AbsMaxOps, AbsMinOps)) or _general_norm(trait)
    return _RAGGED_ROW_LATE_MIN_N if late else _RAGGED_ROW_MIN_N


def _ragged_rows_ok(
    cc: tuple[int, int],
    dtype: torch.dtype,
    N: int,
    alignment: int,
    trait: Any,
    *,
    acc_bits: int,
    pitch: int,
) -> bool:
    """Whether rows whose width or pitch is not whole vectors take the B200 ragged-vector
    row kernel."""
    vec = tile.TRANSFER_ALIGNMENT // dtype.itemsize
    if N % vec == 0 and pitch % vec == 0:
        return False
    min_n = _ragged_row_min_n(trait)
    isz = dtype.itemsize
    if N % 2 == 0 and tile.align_bytes(pitch, isz) >= tile.align_bytes(N, isz):
        min_n = max(min_n, _RAGGED_ROW_LATE_MIN_N)  # a vector-class kernel serves them
    return (
        cc in _B200_CCS
        and dtype in _B200_DTYPES
        and acc_bits == 32
        and min_n <= N <= _RAGGED_ROW_MAX_N
        and alignment == tile.TRANSFER_ALIGNMENT
        and (trait.nfields != 2 or dtype == torch.float32)
    )


def _try_fast_row(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...] | None:
    # Fast 2D last-dimension path over TI's row view, packed or pitched. It needs no index
    # remap, so index traits work. `out` is as for _reduce, flattened to (M,).
    if x.dim() != 2 or x.stride(-1) != 1:
        return None
    N = x.shape[-1]
    if N < 1:
        return None
    if nouts not in (1, 2):
        return None
    from . import kernel_rowtile as rt

    # Callers resolve any required order first, so this only serves unordered requests.
    M, itemsize = x.shape[0], x.element_size()
    cc = _hw.caps(x.device).cc
    alignment = _L.supported_alignment(x, tile.TRANSFER_ALIGNMENT)
    acc_bits = max(dt.width for dt in trait.fdtypes)
    pitch = x.stride(0)
    ragged = _ragged_rows_ok(
        cc, x.dtype, N, alignment, trait, acc_bits=acc_bits, pitch=pitch
    )
    # Row kernels load N's vector width from every row start; at a narrower pitch only
    # ragged rows, which align each row's interior themselves, vectorize.
    if tile.align_bytes(pitch, itemsize) < tile.align_bytes(N, itemsize):
        if not ragged:
            return None
        return rt.reduce_row_tile(
            trait, trait_key, x, out_dtypes, nouts=nouts, ragged_vector=True, out=out
        )
    kernel_order = rt.select_row_order(
        cc,
        x.dtype,
        N,
        M,
        trait_type=type(trait),
        nfields=trait.nfields,
        nouts=nouts,
        welford_outs=welford_outputs(trait),
        acc_bits=acc_bits,
        alignment=alignment,
    )
    if kernel_order == "inner_tree":
        return rt.reduce_row_tile(
            trait, trait_key, x, out_dtypes, nouts=nouts, order="inner_tree"
        )
    if ragged:
        return rt.reduce_row_tile(
            trait,
            trait_key,
            x,
            out_dtypes,
            nouts=nouts,
            order="unordered",
            ragged_vector=True,
            out=out,
        )
    if rt.one_thread_row_ok(N, itemsize, M, x.device):
        return rt.reduce_row_tile(
            trait, trait_key, x, out_dtypes, nouts=nouts, threads_per_row=1, out=out
        )
    if _oneshot_ok(x):
        return rt.reduce_row_tile(trait, trait_key, x, out_dtypes, nouts=nouts, out=out)

    if not x.is_contiguous():
        return None  # the splits below take rows packed at stride N
    from . import kernel_xcta as xc

    if nouts == 2:
        # The same fused split as nouts==1, projecting both fields. Without it a few-row/huge-N
        # 2-output reduction lands on one-block-per-row: 0.63x of ATen at N=65536, 0.20x at 131072.
        res = xc.reduce_row_xcta_2out(trait, trait_key, x, out_dtypes)
    else:
        res = xc.reduce_row_xcta(trait, trait_key, x, out_dtypes[0], out=out)
        res = None if res is None else (res,)
    if res is not None:
        return res
    # Prime sizes and index traits fall through to the ragged split.
    return _two_stage_row(trait, trait_key, x, out_dtypes, nouts, out=out)


def _as_shape(out: torch.Tensor, out_shape: Sequence[int]) -> torch.Tensor:
    # Resize rather than view: ATen reductions allocate non-aliasing outputs.
    if tuple(out.shape) == tuple(out_shape):
        return out
    reshaped = out.reshape(out_shape)
    if reshaped._base is None:
        return reshaped
    out.resize_(out_shape)
    return out


def _two_stage_row(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
    block: int = _K0_ALL_BLOCK,
    *,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...] | None:
    M, N = x.shape
    # A row split is the one-reduced-pair case of the general splitter.
    return _two_stage_general(
        trait,
        trait_key,
        x,
        [(N, 1)],
        kept_pairs=[(M, N)],
        num_o=M,
        count=N,
        out_dtypes=out_dtypes,
        nouts=nouts,
        block=block,
        out=out,
    )


def _two_stage_general(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    red_pairs: Pairs,
    kept_pairs: Pairs,
    num_o: int,
    count: int,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
    block: int = _K0_ALL_BLOCK,
    *,
    load_round: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...] | None:
    # Split the slowest-varying reduced run to fill the device when kept coordinates do not.
    # out (one output) receives the result at its own strides; see reduce_any.
    if not red_pairs:
        return None
    if getattr(trait, "has_index", False) and len(red_pairs) > 1:
        # A mixed-radix step index is not a reduced coordinate for multi-run index traits.
        return None
    sm = _hw.caps(x.device).sm_count
    E, S = red_pairs[-1]
    grid_mult = _K0_ALL_GRID_MULT
    wide = count * x.element_size() >= _WIDE_SPLIT_MIN_BYTES
    if wide and isinstance(trait, WelfordOps) and trait.acc.width == 32:
        grid_mult = _WELFORD_SPLIT_GRID_MULT
    want = -(-(sm * grid_mult) // max(1, num_o))
    # Total stage-1 CTAs stay near the architecture's occupancy target because
    # want scales inversely with num_o. A fixed per-row cap left B200 below one wave.
    C = max(1, min(want, E))
    if C == 1:
        return None
    e = -(-E // C)
    if S == 1:
        # Preserve transfer alignment for unit-stride chunks.
        vec = max(1, tile.TRANSFER_ALIGNMENT // x.element_size())
        e = min(E, max(vec, e // vec * vec))
    C = -(-E // e)
    if C == 1:
        return None
    inner = count // E
    parts = [
        torch.empty(num_o * C, device=x.device, dtype=cute2torch[trait.fdtypes[f]])
        for f in range(trait.nfields)
    ]
    if out is None:
        outs = [torch.empty(num_o, device=x.device, dtype=d) for d in out_dtypes]
    else:
        outs = [out]

    # Put the chunk pair first so each kept coordinate's C partials are contiguous.
    s1 = ReduceBlock(
        trait,
        count=e * inner,
        num_o=num_o * C,
        red_pairs=list(red_pairs[:-1]) + [(e, S)],
        kept_pairs=[(C, e * S)] + list(kept_pairs),
        in_base=int(x.storage_offset()),
        limit=count,
        ragged_chunk=True,
        # Chunks of a broadcast (stride-0) run are copies of one another.
        rotate_chunks=S == 0,
        gidx_from="chunk" if getattr(trait, "has_index", False) else "r",
        nouts=trait.nfields,
        final=False,
        block=block,
        load_round=load_round,
    )
    _launch(s1, ("gensplit1", trait_key, x.dtype) + s1.cache_sig, [_flat(x)], parts)

    s2 = ReduceBlock(
        trait,
        count=C,
        num_o=num_o,
        red_pairs=[(C, 1)],
        kept_pairs=[(num_o, C)],
        from_partials=True,
        project_n=count,
        nouts=nouts,
        final=True,
        block=block,
        **_out_geometry(out),
    )
    part_dtypes = tuple(p.dtype for p in parts)
    key = ("gensplit2", trait_key, tuple(out_dtypes), part_dtypes) + s2.cache_sig
    _launch(s2, key, parts, _out_operands(outs, out))
    return tuple(outs)


def _try_indexed_itree(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    red_pairs: Pairs,
    kept_pairs: Pairs,
    num_o: int,
    count: int,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
) -> tuple[torch.Tensor, ...] | None:
    """Apply the fixed logical-row DAG through arbitrary storage strides, or return None
    when the geometry is declined. _reduce then calls inner_tree_fallback for an
    inner_tree order request, but silently keeps the default kernel when the policy's
    kernel_order chose inner_tree. From _reduce (0 < count) the declines are
    num_o * nbatch reaching Int32 and counts within one chunk of it: itree_plan returns
    None only for N < 1."""
    from . import kernel_rowtile as rt

    # General addressing cannot stage physically adjacent rows.
    plan = rt.trait_itree_plan(
        trait, count, num_o, x.element_size(), stage=False, device=x.device
    )
    if plan is None:
        return None
    nbatch = plan.split[0] if plan.shape == "split" else 1
    if num_o * nbatch >= _INT32_LIMIT:
        return None
    # Split warps past a row's end start at column count and add up to one chunk, and
    # their Int32 columns must not wrap.
    chunk = max(tm.loads * WARP * tm.vec for tm in plan.tms)
    if count + chunk >= _INT32_LIMIT:
        return None

    if plan.shape != "split":
        outs = [torch.empty(num_o, device=x.device, dtype=d) for d in out_dtypes]
        op = ReduceBlock(
            trait,
            count=count,
            num_o=num_o,
            red_pairs=red_pairs,
            kept_pairs=kept_pairs,
            in_base=int(x.storage_offset()),
            nouts=nouts,
            order="inner_tree",
            itree=plan,
        )
        key = ("genitree", trait_key, x.dtype, tuple(out_dtypes)) + op.cache_sig
        _launch(op, key, [_flat(x)], outs)
        return tuple(outs)

    plan, combine, parts = rt.split_partials(trait, plan, num_o, x.device)
    part_dtypes = tuple(p.dtype for p in parts)
    s1 = ReduceBlock(
        trait,
        count=count,
        num_o=num_o,
        red_pairs=red_pairs,
        kept_pairs=kept_pairs,
        in_base=int(x.storage_offset()),
        nouts=len(parts),
        final=False,
        order="inner_tree",
        itree=plan,
    )
    key1 = ("genitree1", trait_key, x.dtype, part_dtypes) + s1.cache_sig
    _launch(s1, key1, [_flat(x)], parts)

    outs = [torch.empty(num_o, device=x.device, dtype=d) for d in out_dtypes]
    _combine_itree_partials(trait, trait_key, combine, parts, outs, count, nouts)
    return tuple(outs)


def _combine_itree_partials(
    trait: Any,
    trait_key: str,
    combine: Any,
    parts: list[torch.Tensor],
    outs: list[torch.Tensor],
    project_n: int,
    nouts: int,
) -> None:
    """Fold a split plan's per-partition partials in the row planner's fixed combine
    order.

    combine and parts come from kernel_rowtile.split_partials. outs are flat, so num_o
    is outs[0].numel(), and project_n is the true reduced length.
    """
    num_o = outs[0].numel()
    s2 = ReduceBlock(
        trait,
        count=combine.split[0],
        num_o=num_o,
        red_pairs=[],
        kept_pairs=[],
        project_n=project_n,
        nouts=nouts,
        order="inner_tree",
        itree=combine,
    )
    key2 = (
        "genitree2",
        trait_key,
        tuple(o.dtype for o in outs),
        tuple(p.dtype for p in parts),
    ) + s2.cache_sig
    _launch(s2, key2, parts, outs)


def _check_out(out: torch.Tensor | None, numel: int, dtype: torch.dtype) -> None:
    if out is not None and not (
        out.is_contiguous() and out.numel() == numel and out.dtype == dtype
    ):
        got = f"{tuple(out.shape)} {out.stride()} {out.dtype}"
        raise AssertionError(f"want a contiguous out of {numel} {dtype}, got {got}")


def _reduce(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    dims: int | Sequence[int] | None,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
    *,
    order: Literal["unordered", "inner_tree"] | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    # TI drives all dimensions and layouts through this path; return nouts tensors. The
    # unordered routes write a one-output result into `out` (contiguous, the output's
    # numel and dtype) if given; the inner-tree ones return a fresh tensor.
    if not x.is_cuda:
        raise AssertionError(f"need a CUDA input, got {x.device}")
    check_current(x.get_device())
    red_axes = (
        range(x.dim()) if dims is None else ([dims] if isinstance(dims, int) else dims)
    )
    red_axes = {d % x.dim() for d in red_axes}
    out_shape = [s for i, s in enumerate(x.shape) if i not in red_axes]
    num_o = max(1, math.prod(out_shape))
    count = x.numel() // num_o
    from . import kernel_rowtile as rt

    _check_out(out, math.prod(out_shape), out_dtypes[0])
    flat_out = None if out is None or nouts != 1 else out.view(-1)
    red_pairs, kept_pairs = _ti_pairs(x, _probe(x, red_axes))
    index = getattr(trait, "has_index", False)
    rows = _ti_rows(x, red_axes, red_pairs, kept_pairs, any_order=not index)
    if index:
        red_pairs = _logical_red_pairs(x, red_axes) or red_pairs

    explicit = order == "inner_tree"
    order = rt.reduction_order(order)
    if order == "inner_tree" and count > 0:
        ordered = None
        # Warps past a row's end start at column count and add up to one chunk, at most
        # one _K_INNER_TREE_THRESHOLD batch, and their Int32 columns must not wrap.
        if count + _K_INNER_TREE_THRESHOLD >= _INT32_LIMIT or num_o >= _INT32_LIMIT:
            reason = rt._INNER_TREE_WIDE
        else:
            reason = rt._INNER_TREE_GEOMETRY
            if rows is not None:
                ordered = rt.reduce_row_tile(
                    trait,
                    trait_key,
                    rows,
                    out_dtypes,
                    nouts=nouts,
                    order="inner_tree",
                )
            else:
                col_view = None
                cc = _hw.caps(x.device).cc
                if cc in _ORDERED_COL_CCS and x.dtype in _ORDERED_COL_DTYPES:
                    col_view = _physical_col_view(
                        x, red_axes, red_pairs, kept_pairs, count, num_o
                    )
                if col_view is not None and _ordered_col_route_ok(col_view, trait):
                    from . import kernel_coltile as ct

                    ordered = ct.reduce_ordered_col(
                        trait, trait_key, col_view, out_dtypes, nouts, cc=cc
                    )
                if ordered is None:
                    ordered = _try_indexed_itree(
                        trait,
                        trait_key,
                        x,
                        red_pairs,
                        kept_pairs,
                        num_o,
                        count,
                        out_dtypes,
                        nouts,
                    )
        if ordered is not None:
            return tuple(_as_shape(o, out_shape) for o in ordered)
        rt.inner_tree_fallback(reason, explicit=explicit)
    # Ordered requests returned, raised, or fell back above; an empty reduction's identity
    # satisfies every order.
    order = "unordered"

    # Route one-element outputs through the reduce-all split instead of one general block,
    # including inputs TI flattens to one unit-stride run (transposed, channels-last).
    flat = rows.view(-1) if rows is not None and not kept_pairs else None
    if flat is not None or (math.prod(out_shape) == 1 and x.is_contiguous()):
        xa = x if flat is None else flat
        if nouts == 1:
            res = reduce_all(trait, trait_key, xa, out_dtypes[0], order=order, out=out)
            return (_as_shape(res, out_shape),)
        outs = reduce_all2(trait, trait_key, xa, out_dtypes, order=order)
        return tuple(_as_shape(o, out_shape) for o in outs)
    cc = _hw.caps(x.device).cc

    # Reshape dense TensorIterator row/column views onto fast kernels; general remains
    # the fallback for other layouts and declines.
    if len(out_shape) > 0 and count < _INT32_LIMIT and num_o < _INT32_LIMIT:
        red_n = x.numel() // max(1, math.prod(out_shape))
        if rows is not None:
            fast = _try_fast_row(trait, trait_key, rows, out_dtypes, nouts, flat_out)
            if fast is not None:
                return tuple(_as_shape(o, out_shape) for o in fast)
        col_view = _physical_col_view(x, red_axes, red_pairs, kept_pairs, red_n, num_o)
        if col_view is not None and _col_route_ok(col_view, nouts, cc):
            from . import kernel_coltile as ct

            if col_view.dim() == 2:
                # Splitting the reduced axis supplies parallelism for tall-narrow
                # inputs: 7.24x, 2.53x, and 1.49x of ATen at (65536, 256),
                # (16384, 1024), and (4096, 4096).
                if nouts == 1:
                    res = ct.reduce_col_tile(
                        trait, trait_key, col_view, out_dtypes[0], out=flat_out
                    )
                    fast = (res,)
                else:
                    fast = ct.reduce_col_tile_2out(
                        trait, trait_key, col_view, out_dtypes
                    )
            else:
                fast = ct.reduce_batched_col_tile(
                    trait, trait_key, col_view, out_dtypes, nouts, out=flat_out
                )
            return tuple(_as_shape(o, out_shape) for o in fast)

    config = select_general_config(
        cc,
        x.dtype,
        count,
        num_o,
        red_pairs,
        kept_pairs,
        trait_type=type(trait),
        nfields=trait.nfields,
        nouts=nouts,
        welford_outs=welford_outputs(trait),
        acc_bits=max(dt.width for dt in trait.fdtypes),
        alignment=_L.supported_alignment(x, tile.TRANSFER_ALIGNMENT),
    )
    # The tree needs a 32-bit count (as above); _try_indexed_itree bounds outputs.
    if config.kernel_order == "inner_tree" and count < _INT32_LIMIT:
        ordered = _try_indexed_itree(
            trait, trait_key, x, red_pairs, kept_pairs, num_o, count, out_dtypes, nouts
        )
        if ordered is not None:
            return tuple(_as_shape(o, out_shape) for o in ordered)
    block = config.block

    # One block per kept coordinate is the whole grid, so split the reduced run whenever it
    # would not fill the SMs and there is enough work per output to pay for a second launch.
    sm = _hw.caps(x.device).sm_count
    if num_o < sm * _K0_ALL_GRID_MULT and count >= _SPLIT_MIN_COUNT:
        split = _two_stage_general(
            trait,
            trait_key,
            x,
            red_pairs,
            kept_pairs,
            num_o,
            count,
            out_dtypes,
            nouts,
            block,
            out=flat_out,
        )
        if split is not None:
            return tuple(_as_shape(o, out_shape) for o in split)

    # Ineligible shapes keep the serial fold.
    nred = len(red_pairs)
    tree_ok = config.uniform_tree and tile.uniform_tree_ok(trait, count, block, nred)
    if flat_out is None:
        outs = [torch.empty(out_shape, device=x.device, dtype=d) for d in out_dtypes]
    else:
        outs = [flat_out.view(out_shape)]
    op = ReduceBlock(
        trait,
        count=count,
        num_o=num_o,
        red_pairs=red_pairs,
        kept_pairs=kept_pairs,
        in_base=cast(int, x.storage_offset()),
        nouts=nouts,
        block=block,
        uniform_tree=tree_ok,
    )
    key = ("reduce", trait_key, x.dtype, tuple(out_dtypes)) + op.cache_sig
    _launch(op, key, [_flat(x)], _flat_outs(outs))
    return tuple(outs)


def reduce_dim(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    dims: int | Sequence[int] | None,
    out_dtype: torch.dtype,
    *,
    order: Literal["unordered", "inner_tree"] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return _reduce(trait, trait_key, x, dims, [out_dtype], 1, order=order, out=out)[0]


def reduce_dim2(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    dims: int | Sequence[int] | None,
    out_dtypes: Sequence[torch.dtype],
    *,
    order: Literal["unordered", "inner_tree"] | None = None,
) -> tuple[torch.Tensor, ...]:
    return _reduce(trait, trait_key, x, dims, list(out_dtypes), 2, order=order)


def _out_geometry(out: torch.Tensor | None) -> dict[str, Any]:
    # A non-contiguous out decodes each output index row-major over its own dims, the
    # order the kept pairs enumerate outputs in.
    if out is None or out.is_contiguous():
        return {}
    # Size-1 dims add nothing to the decode (TensorIterator drops them from kept pairs).
    pairs = [
        (e, st) for e, st in zip(reversed(out.shape), reversed(out.stride())) if e != 1
    ]
    return {"out_pairs": pairs, "out_base": out.storage_offset()}


def _out_operands(
    outs: Sequence[torch.Tensor], out: torch.Tensor | None
) -> list[torch.Tensor]:
    if out is None or out.is_contiguous():
        return _flat_outs(outs)
    return [_flat(out)]


def reduce_any(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    dims: int | Sequence[int] | None,
    out_dtype: torch.dtype,
    *,
    out: torch.Tensor | None = None,
    load_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reduce `x` over `dims` (None for all) with the general-axis kernel, which reads
    scalars at any alignment, stride, rank and extent, including empty reductions (the
    trait's identity) and 0-d inputs. load_dtype rounds each element to that dtype before
    it accumulates, as ATen casts the input for a dtype= request. `out`, if given, has
    the reduced shape (no keepdim dims) at any strides without internal overlap and
    receives the result, staged through a fresh tensor when it shares x's storage.
    One-output, non-index traits only."""
    if not x.is_cuda or x.is_neg():
        raise AssertionError(
            f"need a resolved CUDA input, got {x.device} {x.is_neg()=}"
        )
    # Reduced pairs are in storage order, so an index would be a storage offset.
    if getattr(trait, "has_index", False):
        raise AssertionError(f"reduce_any cannot return indices, got {type(trait)}")
    check_current(x.get_device())
    if x.dim() == 0:
        x, dims = x.reshape(1), None
    red_axes = (
        set(range(x.dim()))
        if dims is None
        else {d % x.dim() for d in ([dims] if isinstance(dims, int) else dims)}
    )
    out_shape = [s for i, s in enumerate(x.shape) if i not in red_axes]
    if out is None:
        out = torch.empty(out_shape, device=x.device, dtype=out_dtype)
    elif (list(out.shape), out.dtype, out.device) != (out_shape, out_dtype, x.device):
        got = f"{out.shape} {out.dtype} on {out.device}"
        raise AssertionError(
            f"want out {out_shape} {out_dtype} on {x.device}, got {got}"
        )
    elif torch._debug_has_internal_overlap(out) == 1:
        # TensorIterator would reduce over out's stride-0 dims too; callers decline.
        raise AssertionError("out has elements that share memory")
    elif torch._C._is_alias_of(out, x):
        # Blocks could read inputs that other blocks have already overwritten, so reduce
        # into a fresh tensor and copy, as if out were separate from x.
        res = reduce_any(trait, trait_key, x, dims, out_dtype, load_dtype=load_dtype)
        return out.copy_(res)
    num_o = math.prod(out_shape)
    if num_o == 0:
        return out
    count = x.numel() // num_o
    from . import kernel_rowtile as rt

    if count > 1 and rt.reduction_order() == "inner_tree":
        rt.inner_tree_fallback("the catch-all kernel has no inner-tree order")
    if count == 0:
        # Nothing to read: every lane reads a dummy element and discards it (rb == 0).
        x, red_pairs, kept_pairs = (
            torch.empty(1, device=x.device, dtype=x.dtype),
            [],
            [],
        )
    else:
        red_pairs, kept_pairs = _ti_pairs(x, _probe(x, red_axes))
    cc, sm = _hw.caps(x.device).cc, _hw.caps(x.device).sm_count
    config = select_general_config(
        cc,
        x.dtype,
        count,
        num_o,
        red_pairs,
        kept_pairs,
        trait_type=type(trait),
        nfields=trait.nfields,
        nouts=1,
        welford_outs=welford_outputs(trait),
        acc_bits=max(dt.width for dt in trait.fdtypes),
        alignment=_L.supported_alignment(x, tile.TRANSFER_ALIGNMENT),
    )
    if num_o < sm * _K0_ALL_GRID_MULT and count >= _SPLIT_MIN_COUNT:
        split = _two_stage_general(
            trait,
            trait_key,
            x,
            red_pairs,
            kept_pairs,
            num_o,
            count,
            [out_dtype],
            1,
            config.block,
            out=out,
            load_round=load_dtype,
        )
        if split is not None:
            return out
    op = ReduceBlock(
        trait,
        count=count,
        num_o=num_o,
        red_pairs=red_pairs,
        kept_pairs=kept_pairs,
        in_base=cast(int, x.storage_offset()),
        block=config.block,
        load_round=load_dtype,
        **_out_geometry(out),
    )
    key = ("reduce_any", trait_key, x.dtype, out_dtype) + op.cache_sig
    _launch(op, key, [_flat(x)], _out_operands([out], out))
    return out


def _grid_size(L: int, block: int, sm_count: int, grid_mult: int = 4) -> int:
    # Choose G chunks to fill grid_mult waves, trading stage-1 parallelism for stage-2 work.
    by_work = (L + block - 1) // block
    return max(1, min(by_work, sm_count * grid_mult))


def reduce_all(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    order: Literal["unordered", "inner_tree"] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return _reduce_all(trait, trait_key, x, [out_dtype], 1, order=order, out=out)[0]


def reduce_all2(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    *,
    order: Literal["unordered", "inner_tree"] | None = None,
) -> tuple[torch.Tensor, ...]:
    return _reduce_all(trait, trait_key, x, list(out_dtypes), 2, order=order)


# An eager call with an earlier call's metadata replays that call's launches, skipping the
# routing and planning that cost 40-85 us of host time per call on B200. Recordings hold
# absolute storage offsets, so each offset view takes its own entry: a loop over more
# distinct offsets than _REPLAYS holds records on every call.
_REPLAYS = LRUCache(1024)
_UNRECORDED = object()


def replay_reduce(
    make_trait: Callable[[], Any],
    trait_key: str,
    x: torch.Tensor,
    dims: int | Sequence[int] | None,
    out_dtype: torch.dtype,
    *,
    catch_all: bool = False,
    load_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """reduce_dim over `dims`, or reduce_all when None, replaying the launches of an
    earlier call with the same metadata; catch_all runs reduce_any with load_dtype
    instead. `out`, if given, has the reduced shape and out_dtype and receives the
    result: the kernels write it directly when it is contiguous (at any strides for the
    catch-all) and shares no storage with x; otherwise, and for routes that do not
    write it (the inner-tree order), the result is copied in. x's device must be
    current. The trait is not keyed: trait_key, with x.dtype and out_dtype, must
    determine every parameter of the trait make_trait builds. Routing state read at
    call time is not keyed either (_hw.caps, _BATCHED_COL_CCS, _ORDERED_COL_CCS,
    _INT32_LIMIT, the select_* policies and _itree_arch, for example), so it must not
    change while replays are live. Every route must also follow _L.LaunchRecord's
    replay contract. Inside an active _L.recording it skips _REPLAYS and runs the full
    path, so the outer recording captures the launches."""
    if not x.is_cuda:
        raise AssertionError(f"need a CUDA input, got {x.device}")
    if load_dtype is not None and not catch_all:
        raise AssertionError("only the catch-all kernel rounds loads")
    # Warm replays skip _reduce's and _reduce_all's checks; without this one they would
    # launch on x's device's stream while another device is current.
    check_current(x.get_device())
    dims = [dims] if isinstance(dims, int) else (None if dims is None else list(dims))
    if out is not None:
        red = range(x.dim()) if dims is None else {d % max(x.dim(), 1) for d in dims}
        want = ([s for i, s in enumerate(x.shape) if i not in red], out_dtype, x.device)
        if (list(out.shape), out.dtype, out.device) != want:
            got = f"{list(out.shape)} {out.dtype} on {out.device}"
            msg = f"want out {want[0]} {out_dtype} on {x.device}, got {got}"
            raise AssertionError(msg)
        direct = catch_all or out.is_contiguous()
        if not direct or torch._C._is_alias_of(out, x):
            kw = {"catch_all": catch_all, "load_dtype": load_dtype}
            res = replay_reduce(make_trait, trait_key, x, dims, out_dtype, **kw)
            return out.copy_(res)

    def run() -> torch.Tensor:
        trait = make_trait()
        if catch_all:
            return reduce_any(
                trait, trait_key, x, dims, out_dtype, load_dtype=load_dtype, out=out
            )
        if dims is None:
            return reduce_all(trait, trait_key, x, out_dtype, out=out)
        return reduce_dim(trait, trait_key, x, dims, out_dtype, out=out)

    def into_out(res: torch.Tensor) -> torch.Tensor:
        if out is None:
            return res
        if res.untyped_storage()._cdata != out.untyped_storage()._cdata:
            out.copy_(res)
        return out

    if _L.recording_active():
        return into_out(run())
    n = max(x.dim(), 1)
    dims_key = None if dims is None else tuple(sorted({d % n for d in dims}))
    # Normalizes kernel_rowtile._inner_tree_env's values, which run() validates: unset,
    # "" and "0" all leave the inner-tree order off; strict mode keys apart.
    order = os.environ.get(_INNER_TREE_ENV, "")
    align = tile.TRANSFER_ALIGNMENT
    key = (
        (trait_key, out_dtype, dims_key, catch_all, load_dtype)
        + _L.LaunchRecord.input_key(x, align)
        + ("" if order == "0" else order,)
        + (() if out is None else _L.LaunchRecord.input_key(out, align))
    )
    replay = _REPLAYS.get(key, _UNRECORDED)
    if replay is None:
        return into_out(run())
    if replay is not _UNRECORDED:
        return into_out(replay(x, out)[0])
    with _L.recording(x, out) as record:
        res = run()
    _REPLAYS[key] = record.finish([res])
    return into_out(res)


def _reduce_all(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    nouts: int,
    *,
    order: Literal["unordered", "inner_tree"] | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    # Noncontiguous inputs go back through _reduce, except index traits, which reduce a
    # contiguous copy so indices stay view-relative. The inner-tree order takes the row
    # tile; otherwise try the one-shot row kernel, fused cross-CTA split, then grid-striding.
    # `out` is as for _reduce, with one element.
    if not x.is_cuda:
        raise AssertionError(f"reduce-all needs a CUDA input, got {x.device}")
    check_current(x.get_device())
    from . import kernel_rowtile as rt

    requested, order = order, rt.reduction_order(order)
    if not x.is_contiguous():
        if getattr(trait, "has_index", False):
            x = x.contiguous()
        else:
            return _reduce(
                trait,
                trait_key,
                x,
                None,
                out_dtypes,
                nouts,
                order=requested,
                out=out,
            )
    _check_out(out, 1, out_dtypes[0])
    out1 = None if out is None or nouts != 1 else out.view(1)
    L = x.numel()
    xf = x.reshape(-1)
    if L == 1 and xf.stride(0) != 1:
        # A single element is contiguous at any stride; the wrap still requires unit stride.
        xf = xf.as_strided((1,), (1,))
    # Keep one-shot inputs out of xcta, which adds a ~1.9us launch or declines them.
    # Direct routing measured 1.2-2.1x over ATen.
    x2 = xf.view(1, -1)

    if order == "inner_tree" and L > 0:
        # As in _reduce, the row's Int32 columns need one batch of headroom.
        if L + _K_INNER_TREE_THRESHOLD < _INT32_LIMIT:
            outs = rt.reduce_row_tile(
                trait,
                trait_key,
                x2,
                out_dtypes,
                nouts=nouts,
                order="inner_tree",
            )
            return tuple(_as_shape(o, ()) for o in outs)
        rt.inner_tree_fallback(rt._INNER_TREE_WIDE, explicit=requested == "inner_tree")
    # As in _reduce, an empty reduction's identity satisfies every order.
    order = "unordered"
    if _oneshot_ok(x2):
        # Avoid row-packing threads for a single-row launch; None keeps the existing config.
        cfg = rt.single_row_config(L, x.element_size() * 8)
        outs = rt.reduce_row_tile(
            trait,
            trait_key,
            x2,
            out_dtypes,
            nouts=nouts,
            threads_per_row=None if cfg is None else cfg.threads_per_row,
            threads_per_block=None if cfg is None else cfg.threads_per_block,
            out=out1,
        )
        return tuple(_as_shape(o, ()) for o in outs)
    from . import kernel_xcta as xc

    if nouts == 1:
        res = xc.reduce_row_xcta(
            trait, trait_key, xf, out_dtypes[0], flatten=True, out=out1
        )
        res = None if res is None else (res,)
    else:
        res = xc.reduce_row_xcta_2out(trait, trait_key, xf, out_dtypes, flatten=True)
    if res is not None:
        return res
    # If xcta declines, grid-stride any L without reshaping or extent-dependent compile cost.
    cfg = select_all_config(
        _hw.caps(x.device).cc,
        x.dtype,
        L,
        trait_type=type(trait),
        acc_bits=max(dt.width for dt in trait.fdtypes),
    )
    block, grid_mult = cfg.block, cfg.grid_mult
    sm = _hw.caps(x.device).sm_count
    G = _grid_size(L, block, sm, grid_mult)
    chunk = (L + G - 1) // G

    parts = [
        torch.empty(G, device=x.device, dtype=cute2torch[trait.fdtypes[f]])
        for f in range(trait.nfields)
    ]
    if out1 is None:
        outs = [torch.empty(1, device=x.device, dtype=d) for d in out_dtypes]
    else:
        outs = [out1]

    # Stage 1 models G contiguous chunks as kept (G, chunk), reduced (chunk, 1);
    # flat_tail guards the last and chunk indices stay relative to the input view.
    in_base = int(xf.storage_offset())
    s1 = ReduceBlock(
        trait,
        count=chunk,
        num_o=G,
        red_pairs=[(chunk, 1)],
        kept_pairs=[(G, chunk)],
        in_base=in_base,
        limit=in_base + L,
        flat_tail=True,
        gidx_from="chunk",
        nouts=trait.nfields,
        final=False,
        block=block,
    )
    _launch(s1, ("all1", trait_key, x.dtype) + s1.cache_sig, [_flat(x)], parts)

    # Stage 2 folds G partials and projects with the true element count, keyed in cache_sig.
    s2 = ReduceBlock(
        trait,
        count=G,
        num_o=1,
        red_pairs=[(G, 1)],
        kept_pairs=[],
        from_partials=True,
        project_n=L,
        nouts=nouts,
        final=True,
        block=block,
    )
    part_dtypes = tuple(p.dtype for p in parts)
    s2_key = ("all2", trait_key, tuple(out_dtypes), part_dtypes) + s2.cache_sig
    _launch(s2, s2_key, parts, _flat_outs(outs))
    return tuple(_as_shape(o, ()) for o in outs)
