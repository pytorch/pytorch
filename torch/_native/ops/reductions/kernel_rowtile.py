# Row-reduction launch policy and plan cache for tile.TileReduce. Runtime loops share
# each kernel across a vector class, except that row_chains splits a one-thread
# single-field class into up to four plans; narrow rows may use one thread and TMA
# staging.
import math
import os
import warnings
from collections.abc import Sequence
from typing import Any, cast, Literal, NamedTuple

import cutlass.cute as cute
from cutlass import Int32

import torch

from ...cutedsl import hw_caps as _hw, launch as _L
from ...cutedsl.dtypes import cute2torch, torch2cute
from ...cutedsl.plan_cache import cached_plan
from ...utils.device import check_current
from . import tile
from .inner_tree_plan import _INNER_TREE_ENV
from .kernel_general import (  # safe: kernel_general imports us only lazily
    _SM107_CCS,
    _SM107_DTYPES,
    _SM107_FULL_SIZES,
    _SM107_MIN_SIZE,
    _SM107_ONE_FIELD,
    _sm107_outputs,
    _SM107_SIZES,
)
from .traits import ArgMaxOps, MeanOps, SumOps, WARP, welford_outputs


_compile = _L.compile_kernel
_stream = _L.stream
_CACHE = {}
_INT32_LIMIT = 1 << 31


# First matching B200 threads-per-row anchor wins; small rows pack without cross-warp merge.
_THREADS_PER_ROW_LADDER = ((64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128))
_MAX_THREADS_PER_ROW = 256
# Legal power-of-two reduction/block widths, widest last.
_THREADS_PER_ROW_RUNGS = tuple(t for _, t in _THREADS_PER_ROW_LADDER) + (
    _MAX_THREADS_PER_ROW,
)
# Small rows use fewer threads/block.
_SMALL_THREADS_PER_BLOCK, _LARGE_THREADS_PER_BLOCK = 128, 256
_THREADS_PER_BLOCK_GATE_N = 16 * 1024
# Rows >=16 KB need 256 threads; the element ladder underthreads them by 1.1-1.4x.
_WIDE_ROW_BYTES = 16 * 1024


# Narrow rows: merged mappings floor threads_per_row at one warp, wasting lanes and measuring 4.0x
# slower at (1048576, 32). threads_per_row=1 serves any trait without merging; MAX_UNROLL bounds
# its whole-row unroll above the measured crossover.
_MAX_NARROW_N = min(256, tile.MAX_UNROLL)
# Measured (minimum rows, vector-chunk budget) ladder: threads_per_row=1 shrinks the grid and
# needs more rows as rows widen. Tiers generalize across dtypes and measured 1.14-1.87x
# at M=4096, up to 33.7x at M=262144.
_CHUNK_LADDER = ((65536, 32), (16384, 16), (4096, 6))

# Direct threads_per_row=1 loads over-fetch once adjacent rows no longer share a 128-byte line:
# 7001 GB/s at N=16 versus 4584 at N=32. TMA with smem rotation gains 1.49-1.86x;
# the rotation mask requires power-of-two fp32 N.
_TMA_MIN_STRIDE = 128
# H100 direct loads win below this; wider one-thread rows need TMA.
_HOPPER_DIRECT_ROW_BYTES = 384


def narrow_row(N: int, itemsize: int, M: int) -> bool:
    """Is this geometry in the regime where one thread per row beats the packed shape?"""
    if N < 1 or N > _MAX_NARROW_N:
        return False
    chunks = N // tile.vec_size(N, itemsize)
    for min_rows, budget in _CHUNK_LADDER:
        if M >= min_rows:
            return chunks <= budget
    return False


def tma_ok(
    N: int,
    itemsize: int,
    M: int,
    device: torch.device | int | str | None = None,
) -> bool:
    """Should this geometry stage its load through TMA rather than load direct?"""
    if itemsize != 4 or N <= 0 or N & (N - 1) or N * itemsize < _TMA_MIN_STRIDE:
        return False
    if not narrow_row(N, itemsize, M):
        return False
    if device is not None:
        # This runs before every plan lookup; memoize the ~1.3us device query.
        if _hw.caps(device).cc[0] < 9:
            return False  # TMA is sm_90+
    return True


def one_thread_row_ok(
    N: int,
    itemsize: int,
    M: int,
    device: torch.device | int | str,
) -> bool:
    if not narrow_row(N, itemsize, M):
        return False
    return (
        _hw.caps(device).cc != (9, 0)
        or N * itemsize < _HOPPER_DIRECT_ROW_BYTES
        or tma_ok(N, itemsize, M, device)
    )


# --- INNER-TREE ORDER (opt-in) --- Unlike launch-shape orders, this fixes the DAG from N,
# making it hash-pinnable, and covers every N whose geometry fits Int32. It costs
# 0.92-1.41x the rolled fold and requires per-N compilation. On B200, column layouts try
# reduce_ordered_col first; otherwise they take the general axis's decoded-gather tree
# ahead of coltile: for x.sum(0) of fp32 (65536, 256) the tree took 68.4us and coltile
# 17.2us (B200 CUDA graphs, L2-cold). Its independent env var,
# inner_tree_plan._INNER_TREE_ENV (PYTORCH_NATIVE_INNER_TREE), avoids affecting upstream
# kernels, which register first. `1` prefers the order and warns once when a call cannot
# use it; `strict` raises instead, as an explicit order= argument does.
_INNER_TREE_STRICT = "strict"
# Reasons a dispatcher cannot serve an inner-tree request.
_INNER_TREE_WIDE = "inner-tree reduction requires extents a batch clear of Int32"
_INNER_TREE_GEOMETRY = "inner-tree reduction cannot serve this geometry"
# Block size for both one-thread-per-row shapes and fixed multirow carry cap.
_MULTIROW_ROWS_PER_BLOCK = 128
_MULTIROW_MAX_DEPTH = 6

# Bit-neutral tuning knobs keyed by architecture. They affect launch geometry and
# staging, and are part of `_ItreePlan.sig`.


class _ItreeArch(NamedTuple):
    split_stage_rows: int  # independent stage-1 batches staged per block
    combine_rpb: int  # rows per block for the cp.async-staged stage-2 combine
    combine_group_bytes: int  # per iteration of its chain; 0 folds one link at a time
    stage_rows: bool  # stage the one-thread-per-row shape's block through smem
    # Most cp.async per lane and row; 0 disables combine staging.
    combine_async: int
    combine_max: int  # maximum partials staged per row
    # Staged fold unroll factor. 0 unrolls a whole tile, which compiles for minutes.
    combine_unroll: int = 128
    # Per-thread width for ragged 16-bit sum-like rows wider than _ITREE_LOWP_MIN_N;
    # 0 keeps _ITREE_THREAD_ELEMS.
    lowp_thread_elems: int = 0
    # "counts" derives Welford partial counts from the plan where tile.uniform_combine_ok
    # holds and the combine stages a tile, so stage 1 writes no count partial and the
    # combine stages none. "weights" also stages each partial's precomputed Chan weight
    # in one row shared by the block; weights depend only on the partial index.
    uniform_combine: tile.UniformCombineMode = "off"


# Performance tuning is keyed by full compute capability. Each measured GPU has
# an explicit row so changing the default cannot retune it.
# combine_unroll, 128 MiB M=1 CUDA graphs on B200 (H100): full static unrolling compiled
# fp32 var_mean for 115s (23s) and ran it at 1196us (608us); 128 runs it at 324us (410us)
# and keeps full sums within 4% (3%) of full unrolling.
# lowp_thread_elems, 128 MiB fp16/bf16 rows on B200 and H100: 32 runs sum, mean and norm
# 1.45-1.64x and prod 1.11-1.18x at N=2049 and 4097, nansum up to 1.37x at N=12289, and no
# trait below 0.95x for N=3000-12289; at N=1025 sum ran 0.65x, so narrower rows keep 64.
_ITREE_ARCH: dict[str | tuple[int, int], _ItreeArch] = {
    "default": _ItreeArch(
        split_stage_rows=0,
        combine_rpb=128,
        combine_group_bytes=0,
        stage_rows=False,
        combine_async=0,
        combine_max=512,
    ),
    (9, 0): _ItreeArch(
        split_stage_rows=0,
        combine_rpb=WARP,
        combine_group_bytes=16,
        stage_rows=True,
        combine_async=8,
        combine_max=512,
        combine_unroll=128,
        lowp_thread_elems=32,
    ),
    # B200 is the tuning anchor for the other constants in this file.
    # A 2K combine tile saves 1.1-2.5us at 128 MiB; 4K regresses 16-bit sums.
    (10, 0): _ItreeArch(
        split_stage_rows=4,
        combine_rpb=WARP,
        combine_group_bytes=16,
        stage_rows=False,
        combine_async=32,
        combine_max=2048,
        combine_unroll=128,
        lowp_thread_elems=32,
    ),
    # Pin SM107's measured baseline independently of future default changes.
    (10, 7): _ItreeArch(
        split_stage_rows=0,
        combine_rpb=128,
        combine_group_bytes=0,
        stage_rows=False,
        combine_async=0,
        combine_max=512,
        combine_unroll=128,
        lowp_thread_elems=0,
        uniform_combine="off",
    ),
}


def _itree_arch(
    device: torch.device | int | str | None = None,
) -> _ItreeArch:
    """Return tuning for `device`, defaulting safely because all knobs are bit-neutral."""
    return _ITREE_ARCH.get(_hw.caps(device).cc, _ITREE_ARCH["default"])


# SM107's profile for its measured M == 1 full reductions; other shapes keep the device's
# row. Fully unrolled, the fp32 sum anchors compiled in 4.5 s against 1.0 s at
# combine_unroll 128 and ran only 2-3% faster (B200 running this profile). A deliberate
# pin, equal to B200's row when measured, so a B200 retune does not carry over to it.
_SM107_FULL_ITREE_ARCH = _ItreeArch(
    split_stage_rows=4,
    combine_rpb=WARP,
    combine_group_bytes=16,
    stage_rows=False,
    combine_async=32,
    combine_max=2048,
    combine_unroll=128,
    lowp_thread_elems=32,
    uniform_combine="off",
)


def select_full_itree_arch(
    cc: tuple[int, int],
    dtype: torch.dtype,
    N: int,
    M: int,
    *,
    trait_type: type,
    field_bits: tuple[int, ...],
    out_dtypes: tuple[torch.dtype, ...],
    welford_outs: int,
    alignment: int,
    contiguous: bool,
) -> _ItreeArch | None:
    """Return SM107's inner-tree profile for a measured full reduction, or None to keep
    the device's _ITREE_ARCH row. The input must be one contiguous fp32 or bf16 row
    (M == 1) of exactly 256 MiB or 2 GiB, aligned to at least tile.TRANSFER_ALIGNMENT.
    Every field must be 32-bit, with _sm107_outputs.
    fp32 sums, and fp32 or bf16 argmax (int32 indices, an int64 output), take the
    profile; Welford traits with welford_outs != 0 (not return_mean) take a variant with
    combine_unroll=64 and uniform_combine="weights", var_mean following var's
    measurements without its own."""
    if (
        cc not in _SM107_CCS
        or dtype not in _SM107_DTYPES
        or M != 1
        or N * dtype.itemsize not in _SM107_FULL_SIZES
        or not contiguous
        or alignment < tile.TRANSFER_ALIGNMENT
    ):
        return None
    nfields = len(field_bits)
    nouts = welford_outs if nfields == 3 else 1
    measured = _sm107_outputs(dtype, trait_type, nfields, nouts)
    if tuple(field_bits) != (32,) * nfields or tuple(out_dtypes) != measured:
        return None
    fp32_sum = nfields == 1 and trait_type is SumOps and dtype == torch.float32
    if fp32_sum or nfields == 2 and trait_type is ArgMaxOps:
        return _SM107_FULL_ITREE_ARCH
    if nfields != 3 or welford_outs == 0:
        return None
    return _SM107_FULL_ITREE_ARCH._replace(combine_unroll=64, uniform_combine="weights")


def _full_itree_arch(
    trait: Any, x: torch.Tensor, out_dtypes: Sequence[torch.dtype]
) -> _ItreeArch | None:
    M, N = x.shape
    if M != 1:
        return None
    cc = _hw.caps(x.device).cc
    if cc not in _SM107_CCS:
        return None
    return select_full_itree_arch(
        cc,
        x.dtype,
        N,
        M,
        trait_type=type(trait),
        field_bits=tuple(dt.width for dt in trait.fdtypes),
        out_dtypes=tuple(out_dtypes),
        welford_outs=welford_outputs(trait),
        alignment=_L.supported_alignment(x, tile.TRANSFER_ALIGNMENT),
        contiguous=x.is_contiguous(),
    )


# Default per-thread width for the order, in elements (k*vec*eff live in registers at once).
# Fusing adjacent chunks keeps a full warp, and therefore coalesced loads, on each.
_ITREE_THREAD_ELEMS = 64
_ITREE_LOWP_MIN_N = 2048

# Vector-width multiplier; each doubling costs ~2x. `bte`, not this, fixes the bits.
_ITREE_VEC_MUL = 1

# Occupancy-only block target; 64 threads starves small-N rows (145.3us versus 68.2us).
_ITREE_BLOCK_THREADS = 256

# Smem resolves coalesced vec loads versus contiguous per-lane trees, replacing butterflies
# without changing bits. cp.async tiles cut (65536, 1024) from 48.2 to 40.9us. Single-batch
# full runs only: shorter runs, register staging, and untiled buffers lost. 32 columns/lane
# reached 40.7us at N=1024 and caps wider rows at 4.6 KB smem each.
_ITREE_STAGE_E = 32


def _inner_tree_env() -> str:
    """The validated gate value; "" when unset."""
    value = os.environ.get(_INNER_TREE_ENV, "")
    if value not in ("", "0", "1", _INNER_TREE_STRICT):
        raise ValueError(
            f"{_INNER_TREE_ENV} must be unset, '0', '1' or '{_INNER_TREE_STRICT}', "
            f"got {value!r}"
        )
    return value


def inner_tree_order_enabled() -> bool:
    """Is the reproducible-DAG order requested? Read live, so tests can toggle it."""
    return _inner_tree_env() not in ("", "0")


def reduction_order(
    order: Literal["unordered", "inner_tree"] | None = None,
) -> Literal["unordered", "inner_tree"]:
    if order is None:
        return "inner_tree" if inner_tree_order_enabled() else "unordered"
    if order not in ("unordered", "inner_tree"):
        raise ValueError(
            f"unknown reduction order {order!r}: expected None, 'unordered' or "
            "'inner_tree' (TileReduce and ReduceBlock spell unordered 'linear')"
        )
    return order


_warned_inner_tree_reasons: set[str] = set()


def inner_tree_fallback(reason: str, *, explicit: bool = False) -> None:
    """Fall back from an unservable inner-tree request: raise for an explicit order= or
    the strict env gate, else warn once per reason."""
    if explicit:
        raise ValueError(f"order='inner_tree' cannot be honoured: {reason}")
    if _inner_tree_env() == _INNER_TREE_STRICT:
        raise ValueError(f"{_INNER_TREE_ENV}=strict cannot be honoured: {reason}")
    if reason not in _warned_inner_tree_reasons:
        _warned_inner_tree_reasons.add(reason)
        strict = f"{_INNER_TREE_ENV}={_INNER_TREE_STRICT}"
        warnings.warn(
            f"{_INNER_TREE_ENV} could not be honoured ({reason}); such reductions use "
            f"unordered kernels. Set {strict} to raise instead.",
            stacklevel=3,
        )


def select_row_order(
    cc: tuple[int, int],
    dtype: torch.dtype,
    N: int,
    M: int,
    *,
    trait_type: type,
    nfields: int,
    nouts: int,
    welford_outs: int,
    acc_bits: int,
    alignment: int,
) -> Literal["unordered", "inner_tree"]:
    """Pick the kernel order for an unordered row reduction: SM107's measured order at
    an exact anchor shape, and "unordered" elsewhere."""
    if (
        cc not in _SM107_CCS
        or dtype not in _SM107_DTYPES
        or N not in (256, 1024, 4096)
        or acc_bits != 32
        or alignment < tile.TRANSFER_ALIGNMENT
    ):
        return "unordered"
    # Seed measured anchors; intermediate sizes retain their existing policy, so a
    # row's bits can change with M.
    size = M * N * dtype.itemsize
    if size not in _SM107_SIZES:
        return "unordered"
    # Two-output var_mean follows var's measurements without its own.
    welford = welford_outs == nouts
    # Only argmax with int32 indices (32-bit accumulators) was measured.
    argmax = trait_type is ArgMaxOps
    simple = trait_type in _SM107_ONE_FIELD and nfields == 1
    if not (simple or argmax or welford):
        return "unordered"
    large = size in _SM107_FULL_SIZES
    if N == 1024:
        inner = welford or (dtype == torch.bfloat16 and argmax)
    elif N == 256:
        if dtype == torch.bfloat16:
            inner = size == _SM107_MIN_SIZE and not argmax
        else:
            inner = large or (
                not argmax and (trait_type is not MeanOps or size > _SM107_MIN_SIZE)
            )
    else:
        inner = (
            welford
            or argmax
            or (dtype == torch.float32 and (trait_type is MeanOps or large))
        )
    if inner:
        return "inner_tree"
    return "unordered"


class _ItreePlan(NamedTuple):
    """Compile-time DAG state for one of upstream's three N-selected shapes.

    Shape is not a launch preference. Split's runtime batch index has two distinct widths.
    """

    shape: str
    vec: int
    wpr: int  # warps cooperating on one row; 0 == one thread per row
    rows_per_block: int
    depth: int
    batches: tuple[tuple[int, int, int, int], ...]
    tms: tuple[tile.TileMap, ...]
    # split only: (nbatch, batch_total_elements, last_remaining, chunk_full, chunk_last);
    # combine plans repeat slots 1 and 3 in 2 and 4, dropping the last partition's
    # geometry.
    split: tuple[int, ...] = ()
    # Adjacent chunks fused without changing their trees or cross-chunk merge.
    kchunk: int = 1
    # Fold each thread run linearly instead of as a tree, changing the DAG.
    vec_linear: bool = False
    # Staged columns/lane; 0 disables. One butterfly preserves ATen's chunk nesting.
    stage_e: int = 0
    # Stage the block's rows through smem where the global read is narrower than a full 32-lane
    # transfer. Bit-neutral: only where the bytes come from moves, not the tile map or any add.
    stage_rows: bool = False
    # COMBINE shape only: partials pulled into registers per iteration of its linear chain. 1 folds
    # link at a time. Bit-neutral -- the chain keeps its association either way.
    combine_grp: int = 1
    # COMBINE shape only: partials per row per cp.async-staged smem tile. 0 folds straight from
    # global. Also bit-neutral -- staging moves where the operand is read from, not the chain.
    combine_tile: int = 0
    # Staged fold unroll factor; 0 with a nonzero combine_tile unrolls a whole tile.
    combine_unroll: int = 0
    # Staged COMBINE plans and their SPLIT: every partial holds split[1] values
    # (tile.uniform_combine_ok). The fold derives counts from it, so the count field is not
    # staged. With "weights", a row shared by the block holds the current tile's weights,
    # 1 / (index + 1) for each partial's global index, in the count's slot. A SPLIT plan
    # carries its combine's mode (split_partials), and its stage writes no count partial.
    uniform_combine: tile.UniformCombineMode = "off"

    @property
    def sig(self) -> tuple[Any, ...]:
        return (
            self.shape,
            self.vec,
            self.wpr,
            self.rows_per_block,
            self.depth,
            self.batches,
            tuple(t.sig for t in self.tms),
            self.split,
            self.kchunk,
            self.vec_linear,
            self.stage_e,
            self.stage_rows,
            self.combine_grp,
            self.combine_tile,
            self.combine_unroll,
            self.uniform_combine,
        )


def _fuse_factor(
    want: int | None, wpr: int, vec: int, loads: int, thread_elems: int
) -> int:
    """Adjacent chunks per thread group: as many as the register budget and wpr allow."""
    k = thread_elems // max(1, vec * loads) if want is None else want
    k = max(1, 1 << (max(k, 1).bit_length() - 1))  # floor to a power of two
    return math.gcd(k, max(wpr, 1))


def _loads_per_warp(remaining: int, lanes: int) -> int:
    # Round up so trailing-zero streaming carry spans a power-of-two tree.
    lpw = -(-remaining // lanes)
    return 1 << (lpw - 1).bit_length() if lpw > 1 else lpw


def itree_plan(
    N: int,
    M: int,
    itemsize: int,
    kchunk: int | None = None,
    vmul: int | None = None,
    vec_linear: bool = False,
    stage: bool | None = None,
    device: torch.device | int | str | None = None,
    thread_elems: int | None = None,
    *,
    arch: _ItreeArch | None = None,
) -> _ItreePlan | None:
    """Return the upstream-matching plan, or None when N < 1.

    `arch` replaces the device's policy; give itree_combine_plan the same profile.
    """
    from .inner_tree_plan import (
        _K_MULTIROW_MAX_LOADS,
        _K_TWO_KERNEL_THRESHOLD,
        _next_power_of_2,
        compute_inner_tree_params,
    )

    if N < 1:
        return None
    # Only multirow and split plans read arch, so looped plans never query the device.
    kc = kchunk
    # Itemsize-only vec plus identity padding keeps the DAG independent of N divisibility.
    base_vec = tile.TRANSFER_ALIGNMENT // itemsize
    vm = _ITREE_VEC_MUL if vmul is None else vmul
    vec = base_vec * vm
    wle = WARP * vec
    if N <= base_vec * _K_MULTIROW_MAX_LOADS:
        # One fragment, padded to power-of-two loads. Widening base vec would only move bits.
        loads = _next_power_of_2(-(-N // base_vec))
        tm = tile.TileMap(N, itemsize, 1, loads, vec=base_vec)
        return _ItreePlan(
            "multirow",
            vec,
            0,
            _MULTIROW_ROWS_PER_BLOCK,
            _MULTIROW_MAX_DEPTH,
            ((0, N, loads, N),),
            (tm,),
            stage_rows=(
                stage is not False
                and N * itemsize >= _TMA_MIN_STRIDE
                and (_itree_arch(device) if arch is None else arch).stage_rows
            ),
        )
    prm = compute_inner_tree_params(N, M, vec)
    wpr = prm.num_warps
    if prm.num_batches > _K_TWO_KERNEL_THRESHOLD:
        # One full-batch tile serves both widths; runtime bounds shorten the last batch.
        last = N - (prm.num_batches - 1) * prm.batch_total_elements
        chunk_full = prm.effective_loads * wle
        chunk_last = _loads_per_warp(last, wpr * wle) * wle
        tm = tile.TileMap(
            N,
            itemsize,
            WARP * wpr,
            prm.effective_loads,
            warp_major=True,
            vec=vec,
            exact=False,
        )
        k = _fuse_factor(
            kc,
            wpr,
            vec,
            prm.effective_loads,
            _ITREE_THREAD_ELEMS if thread_elems is None else thread_elems,
        )
        arch = _itree_arch(device) if arch is None else arch
        stage_rpb = (
            math.gcd(prm.num_batches, arch.split_stage_rows)
            if (
                stage is not False
                and not vec_linear
                and itemsize <= 4
                and last == prm.batch_total_elements
                and arch.split_stage_rows
            )
            else 0
        )
        stage_rpb = stage_rpb if stage_rpb > 1 else 0
        return _ItreePlan(
            "split",
            vec,
            wpr,
            stage_rpb or 1,
            prm.depth,
            ((0, prm.batch_total_elements, prm.effective_loads, chunk_full),),
            (tm,),
            (
                prm.num_batches,
                prm.batch_total_elements,
                last,
                chunk_full,
                chunk_last,
            ),
            k,
            vec_linear,
            _ITREE_STAGE_E if stage_rpb else 0,
        )
    batches = []
    for b in range(prm.num_batches):
        off = b * prm.batch_total_elements
        remaining = min(prm.batch_total_elements, N - off)
        lpw = _loads_per_warp(remaining, wpr * wle)
        batches.append((off, remaining, lpw, lpw * wle))
    # A batch wholly inside the row is exact; ragged or short final batches retain masks.
    tms = tuple(
        tile.TileMap(
            N,
            itemsize,
            WARP * wpr,
            lpw_b,
            warp_major=True,
            vec=vec,
            exact=off_b + wpr * lpw_b * WARP * vec <= N,
        )
        for (off_b, _rem, lpw_b, _wc) in batches
    )
    k = _fuse_factor(
        kc,
        wpr,
        vec,
        prm.effective_loads,
        _ITREE_THREAD_ELEMS if thread_elems is None else thread_elems,
    )
    rpb = max(1, min(M, _ITREE_BLOCK_THREADS // max(1, WARP * (wpr // k))))
    # Stage one bounded batch only when removing multiple butterflies repays the smem trip.
    span = wpr * prm.effective_loads * WARP * vec
    # Fixed-smem tiles each end in one butterfly over stage_e columns/lane.
    e = min(span // WARP, _ITREE_STAGE_E)
    while e > vec and (span // (e * WARP)) * e * WARP != span:
        e //= 2
    # Require a full run (short: 74.0us versus 51.3us) and multiple butterflies.
    want_stage = (e == _ITREE_STAGE_E and span > WARP * vec) if stage is None else stage
    if (
        want_stage
        and prm.num_batches == 1
        and not vec_linear
        # 128-bit cp.async needs static 16-byte alignment; ragged rows keep register folding.
        and N % vec == 0
        and e % vec == 0
        and e <= tile.MAX_UNROLL
        and (e // vec) & (e // vec - 1) == 0
    ):
        rpb = min(M, prm.rows_per_block) or 1
        k, vec_linear = 1, False
    else:
        e = 0
    return _ItreePlan(
        "looped",
        vec,
        wpr,
        rpb,
        prm.depth,
        tuple(batches),
        tms,
        (),
        k,
        vec_linear,
        e,
    )


def trait_itree_plan(
    trait: Any,
    N: int,
    M: int,
    itemsize: int,
    stage: bool | None = None,
    device: torch.device | int | str | None = None,
    *,
    arch: _ItreeArch | None = None,
) -> _ItreePlan | None:
    """Retune ragged looped plans whose arithmetic or storage favors less fusion.

    `arch` replaces the device's policy; give itree_combine_plan the same profile.
    """
    plan = itree_plan(N, M, itemsize, stage=stage, device=device, arch=arch)
    if plan is None or plan.shape != "looped" or all(tm.exact for tm in plan.tms):
        return plan
    from . import traits as T

    arch = _itree_arch(device) if arch is None else arch
    elems = arch.lowp_thread_elems
    if (
        not elems
        or N <= _ITREE_LOWP_MIN_N
        or itemsize > 2
        or not isinstance(
            trait, (T.SumOps, T.NanSumOps, T.ProdOps, T.MeanOps, T.NormOps)
        )
    ):
        return plan
    return itree_plan(
        N, M, itemsize, thread_elems=elems, stage=stage, device=device, arch=arch
    )


def itree_combine_plan(
    itree: _ItreePlan,
    itemsize: int,
    device: torch.device | int | str | None = None,
    nrows: int | None = None,
    *,
    trait: Any,
    arch: _ItreeArch | None = None,
) -> _ItreePlan:
    """Plan the architecture-tuned, bit-neutral fold of each row's split partials.

    `itemsize` is the widest partial field's size, so each field's copy group stays within
    `combine_group_bytes` and each staged field's footprint is bounded by it. Uniform
    counts stage one field fewer per row, and their weights add one row shared by the
    block. `trait` supplies the field count and makes uniform counts eligible, and
    `arch.uniform_combine` chooses them. `arch` replaces the device's policy: SM107's
    full-reduction profile (select_full_itree_arch) and tests pass one, and
    split_partials passes it on so stage 1 writes the partials this plan reads.
    """
    nfields = trait.nfields
    arch = _itree_arch(device) if arch is None else arch
    if arch.combine_unroll < 0:
        raise ValueError("combine_unroll must be nonnegative")
    if arch.combine_async and arch.combine_rpb > WARP:
        # The async copy maps one warp's lanes onto a row's partials.
        raise ValueError("combine_async requires combine_rpb <= WARP")
    mode = arch.uniform_combine
    tile.check_uniform_combine_mode(mode)
    caps = _hw.caps(device)
    nbatch = itree.split[0]
    rpb = arch.combine_rpb
    if arch.combine_async and nrows is not None:
        # Bucket the staged footprint while retaining a full warp for cp.async.
        live = max(1, min(nrows, rpb))
        rpb = 1 << (live - 1).bit_length()
    grp = arch.combine_group_bytes // itemsize
    g = max(1, math.gcd(nbatch, grp)) if grp else 1
    uniform = mode != "off" and tile.uniform_combine_ok(trait, itree.split, mode)
    weights = uniform and mode == "weights"
    # Uniform counts stage no count field; weights stage one row shared by the block.
    row_fields = nfields - 1 if uniform else nfields
    # A staged tile must DIVIDE the batch count -- a ragged last tile would need predication --
    # so a wide tile does not apply to every nbatch and the walk falls back to narrower ones.
    # Bounded by ELEMENTS, not by copy count: capping on k gave fp64 a 256-element tile where
    # fp32 got 512, so it needed four tiles for the same bytes (9.2us against 7.6).
    tile_n = next(
        (
            k * WARP * g
            for k in (32, 16, 8, 4, 2, 1)
            if k <= arch.combine_async
            and g > 1
            and k * WARP * g <= arch.combine_max
            and nbatch % (k * WARP * g) == 0
            and (rpb * row_fields * (k * WARP * g + g) + weights * k * WARP * g)
            * itemsize
            <= caps.smem_per_block_optin
        ),
        0,
    )
    if not tile_n:
        # Narrow blocks pay off only for the staged combine; the global-memory chain keeps 128.
        rpb = _MULTIROW_ROWS_PER_BLOCK
    # Without uniform counts the fold reads only the number of partitions (split[0]),
    # so ragged and whole splits of one partition count share a combine plan and its
    # kernel; slots 2 and 4 repeat 1 and 3. Uniform counts need whole partitions and
    # were decided above from the real split; TileReduce's count == last check sees it
    # only on the stage-one split plan.
    bte, chunk = itree.split[1], itree.split[3]
    return _ItreePlan(
        "combine",
        1,
        0,
        rpb,
        itree.depth,
        (),
        (),
        (nbatch, bte, bte, chunk, chunk),
        combine_grp=g,
        combine_tile=tile_n,
        combine_unroll=min(arch.combine_unroll, tile_n),
        uniform_combine=mode if uniform and tile_n else "off",
    )


def split_partials(
    trait: Any,
    itree: _ItreePlan,
    nrows: int,
    device: torch.device,
    *,
    arch: _ItreeArch | None = None,
) -> tuple[_ItreePlan, _ItreePlan, list[torch.Tensor]]:
    """Return a split plan's stage-1 plan, its combine plan and the stage-1 partials.

    Partials hold one field-typed value per (row, partition) at row * partitions +
    partition. A uniform combine derives counts, so the returned split plan carries its
    mode and stage 1 writes no count partial. `arch` replaces the device's combine policy
    (see itree_combine_plan).
    """
    itemsize = max(cute2torch[d].itemsize for d in trait.fdtypes)
    combine = itree_combine_plan(
        itree, itemsize, device, nrows=nrows, trait=trait, arch=arch
    )
    mode = combine.uniform_combine
    fields = trait.fdtypes[: trait.nfields - (mode != "off")]
    size = nrows * itree.split[0]
    parts = [torch.empty(size, device=device, dtype=cute2torch[d]) for d in fields]
    return itree._replace(uniform_combine=mode), combine, parts


class _RowConfig(NamedTuple):
    """Row-kernel defaults; explicit arguments override them."""

    threads_per_row: int  # threads per row
    threads_per_block: int  # threads per block


def row_config(N: int, dtype_width: int) -> _RowConfig:
    """Choose occupancy by N and dtype.

    The byte rung takes priority because the element ladder underthreads it by about
    1.3x. No field-count rule fits the opposing fp32 and bf16 optima.
    """
    if N * (dtype_width // 8) >= _WIDE_ROW_BYTES:
        return _RowConfig(
            threads_per_row=_MAX_THREADS_PER_ROW,
            threads_per_block=_LARGE_THREADS_PER_BLOCK,
        )
    threads_per_row = next(
        (threads for limit, threads in _THREADS_PER_ROW_LADDER if N <= limit),
        _MAX_THREADS_PER_ROW,
    )
    threads_per_block = (
        _SMALL_THREADS_PER_BLOCK
        if N <= _THREADS_PER_BLOCK_GATE_N
        else _LARGE_THREADS_PER_BLOCK
    )
    return _RowConfig(
        threads_per_row=threads_per_row, threads_per_block=threads_per_block
    )


def single_row_config(N: int, dtype_width: int) -> _RowConfig | None:
    """Choose the widest feedable legal rung for a single-row launch.

    Computed widths changed the tree and returned wrong variance. This improves
    measured var_mean from 0.53-0.93x to 1.47-1.62x of ATen.
    """
    cfg = row_config(N, dtype_width)
    vec = math.gcd(N, 128 // dtype_width)
    feedable = min(
        _MAX_THREADS_PER_ROW, N // max(1, vec)
    )  # vector loads this row can issue
    rungs = [
        threads for threads in _THREADS_PER_ROW_RUNGS if WARP <= threads <= feedable
    ]
    if not rungs or rungs[-1] <= cfg.threads_per_row:
        return None
    return _RowConfig(threads_per_row=rungs[-1], threads_per_block=rungs[-1])


def _row_args(
    inputs: list[Any],
    outputs: list[Any],
    nchunks: Any,
    nwaves: Any,
    project_n: Any,
) -> tuple[Any, ...]:
    # Row kernels omit the column split and general-axis decode; the stream follows.
    return (
        inputs,
        outputs,
        nchunks,
        nwaves,
        project_n,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def _launch_itree(
    trait: Any,
    trait_key: str,
    plan: _ItreePlan,
    dt: Any,
    fakes: tuple[Sequence[Any], Sequence[Any]],
    operands: tuple[list[Any], list[Any]],
    N: int,
    tag: str,
    *,
    device: int,
    nouts: int = 1,
    dsts: Sequence[torch.dtype] = (),
    align: int = 0,
    compact: bool = True,
    strided_outs: Sequence[bool] = (),
) -> None:
    """Launch one stage, keying descriptor layouts and baked alignment.

    `device` must be current.
    """
    op = tile.TileReduce(
        trait,
        dt,
        "row",
        N,
        nouts=nouts,
        final=plan.shape != "split",
        order="inner_tree",
        itree=plan,
    )

    # Destination types are baked, so include them to prevent a wrong cached plan.
    key = (
        tag,
        trait_key,
        dt,
        tuple(dsts),
        align,
        compact,
        tuple(strided_outs),
        device,
    ) + op.cache_sig
    nchunks, project_n = Int32(N // plan.vec), Int32(N)
    args = lambda pair: _row_args(pair[0], pair[1], nchunks, None, project_n)  # noqa: E731
    build = lambda: _compile(op, *args(fakes), _stream(device))  # noqa: E731
    fn = cached_plan(_CACHE, key, build, op=f"aten::{trait_key}")
    _L.launch(fn, device, *args(operands))


def _run_itree(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    itree: _ItreePlan,
    nouts: int = 1,
    out: Sequence[torch.Tensor] | None = None,
    *,
    arch: _ItreeArch | None = None,
) -> tuple[torch.Tensor, ...]:
    """Launch each stage on x's device; split buffers are per field (split_partials).

    Callers check that the device is current. `arch` replaces the device's policy and
    must be the profile `itree` was planned with, since it also builds the combine.
    """
    M, N = x.shape
    device = x.get_device()

    def results():
        if out is not None:
            return list(out)
        return [torch.empty(M, device=x.device, dtype=d) for d in out_dtypes[:nouts]]

    dt = torch2cute[x.dtype]
    # Storage offsets may underalign; declare and key the supported width.
    itemsize = x.element_size()
    natural = tile.align_bytes(N, itemsize)
    align = _L.supported_alignment(x, natural)
    compact = x.stride(0) == N
    if not compact:
        align = min(align, math.gcd(x.stride(0) * itemsize, natural))
    if align < natural and (itree.stage_e or itree.stage_rows):
        # cp.async's 128-bit atom needs a statically `natural`-aligned source, so a misaligned base
        # cannot use the staged form at all -- it fails IR verification rather than the load. Serve
        # this call with the UNSTAGED form of the same plan: staging is bit-neutral, so the DAG and
        # therefore the result do not move (verified bitwise against the reference at align 8 and 4
        # for every staged shape).
        itree = cast(
            _ItreePlan,
            trait_itree_plan(
                trait, N, M, itemsize, stage=False, device=x.device, arch=arch
            ),
        )
    # N is baked into the DAG, so the row extent is static and only M rides in dynamically.
    if compact:
        fake_in = _L.fake_compact(dt, (_L.sym(), N), stride_order=(1, 0), align=align)
    else:
        fake_in = cute.runtime.make_fake_tensor(
            dt,
            (_L.sym(), N),
            (cute.sym_int64(divisibility=align // itemsize), 1),
            assumed_align=align,
        )

    def fake_1d(t, strided=False, align=None):
        dt = torch2cute[t.dtype]
        if strided:
            return cute.runtime.make_fake_tensor(dt, (_L.sym(),), (cute.sym_int64(),))
        return _L.fake_compact(dt, (_L.sym(),), align=align)

    if itree.shape != "split":
        outs = results()
        strided_outs = tuple(o.stride(0) != 1 for o in outs)
        _launch_itree(
            trait,
            trait_key,
            itree,
            dt,
            (
                [fake_in],
                [fake_1d(o, strided) for o, strided in zip(outs, strided_outs)],
            ),
            ([x], list(outs)),
            N,
            "rowitree",
            device=device,
            nouts=nouts,
            dsts=tuple(o.dtype for o in outs),
            align=align,
            compact=compact,
            strided_outs=strided_outs,
        )
        return tuple(outs)
    # Split writes one partial per (row, batch), then folds them linearly.
    nbatch = itree.split[0]
    itree, combine, parts = split_partials(trait, itree, M, x.device, arch=arch)
    _launch_itree(
        trait,
        trait_key,
        itree,
        dt,
        ([fake_in], [fake_1d(p) for p in parts]),
        ([x], list(parts)),
        N,
        "rowitree1",
        device=device,
        nouts=nouts,
        dsts=tuple(p.dtype for p in parts),
        align=align,
        compact=compact,
    )
    outs = results()
    # DECLARE the partials' alignment or stage 2 reads them one element at a time: autovec_copy
    # cannot widen past what the descriptor claims. Keyed on the BATCH COUNT, a row's stride.
    paligns = [tile.align_bytes(nbatch, p.element_size()) for p in parts]
    palign = min(paligns)
    strided_outs = tuple(o.stride(0) != 1 for o in outs)
    _launch_itree(
        trait,
        trait_key,
        combine,
        dt,
        (
            [fake_1d(p, align=a) for p, a in zip(parts, paligns)],
            [fake_1d(o, strided) for o, strided in zip(outs, strided_outs)],
        ),
        (list(parts), list(outs)),
        N,
        "rowitree2",
        device=device,
        nouts=nouts,
        dsts=tuple(o.dtype for o in outs),
        align=palign,
        strided_outs=strided_outs,
    )
    return tuple(outs)


def reduce_row_itree(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Write 2-D `x` rows to 1-D `out`; return False only when no inner-tree plan exists.

    x's device must be current, and `out` must be on x's device.
    """
    if not x.is_cuda:
        raise AssertionError(f"want a CUDA input, got {x.device}")
    check_current(x.get_device())
    if out.device != x.device:
        raise AssertionError(f"out on {out.device}, but x on {x.device}")
    M, N = x.shape
    arch = _full_itree_arch(trait, x, [out.dtype])
    itree = trait_itree_plan(trait, N, M, x.element_size(), device=x.device, arch=arch)
    if itree is None:
        return False
    _run_itree(trait, trait_key, x, [out.dtype], itree, out=[out], arch=arch)
    return True


def reduce_row_tile(
    trait: Any,
    trait_key: str,
    x: torch.Tensor,
    out_dtypes: Sequence[torch.dtype],
    nouts: int = 1,
    threads_per_row: int | None = None,
    threads_per_block: int | None = None,
    final: bool = True,
    unroll: int | None = None,
    use_tma: bool | None = None,
    order: Literal["unordered", "inner_tree"] | None = None,
    ragged_vector: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Reduce 2-D `x` rows, returning outputs or raw field partials when `final=False`.

    x's device must be current. Rows may be pitched. `ragged_vector` asks for aligned wide
    loads with scalar edges (one kernel per launch class) and rejects empty rows,
    order="inner_tree" and use_tma=True for every N. Rows of whole 16-byte vectors at a
    pitch of whole vectors otherwise fall through to normal path selection, taking
    narrow loads at a misaligned base. Ragged rows need a 16-byte aligned base, which
    callers must pre-check, and raise ValueError on any other rather than fall back.
    Other rows need stride(0) to be a multiple of vec_size(N). Results can differ from
    ATen's in the last bits, and a ragged row's scalar prefix depends on its start, so
    identical ragged rows can also round differently from each other. use_tma=True also
    requires threads_per_row=1, a 16-byte aligned base and stride, and a nonempty
    power-of-two N. `out`, a contiguous (M,) tensor of out_dtypes[0], receives a final
    one-output result; the inner-tree order ignores it and returns a fresh tensor.
    """
    if x.dim() != 2 or not x.is_cuda or x.stride(-1) != 1:
        raise AssertionError(f"want 2D contiguous-last-dim CUDA, got {tuple(x.shape)}")
    M, N = x.shape
    if M >= _INT32_LIMIT or N >= _INT32_LIMIT:
        raise AssertionError(f"row reduction needs M and N < 2^31, got M={M}, N={N}")
    device = x.get_device()
    check_current(device)
    # Dispatchers resolve PYTORCH_NATIVE_INNER_TREE (reduction_order), so only an explicit
    # order="inner_tree" selects the tree here, and it raises rather than use another DAG.
    if order not in (None, "unordered", "inner_tree"):
        hint = " ('linear' is now 'unordered')" if order == "linear" else ""
        msg = f"order must be None, 'unordered' or 'inner_tree': {order!r}{hint}"
        raise ValueError(msg)
    # Rows of whole vectors at a pitch of whole vectors have no edges; normal path
    # selection folds them with one kernel per vector class.
    if ragged_vector:
        vec = tile.ragged_vector_width(N, x.element_size(), order, bool(use_tma))
        ragged_vector = N % vec != 0 or (M > 1 and x.stride(0) % vec != 0)
    itree, arch = None, None
    if order == "inner_tree" and final and threads_per_row is None:
        arch = _full_itree_arch(trait, x, out_dtypes[:nouts])
        itree = trait_itree_plan(
            trait, N, M, x.element_size(), device=x.device, arch=arch
        )
    if order == "inner_tree" and itree is None:
        plan = trait_itree_plan(
            trait, N, M, x.element_size(), device=x.device, arch=arch
        )
        raise ValueError(
            f"order='inner_tree' cannot be honoured here: {final=} {threads_per_row=} "
            f"plan={plan is not None}"
        )
    if itree is not None:
        return _run_itree(trait, trait_key, x, out_dtypes, itree, nouts, arch=arch)
    if M == 1:
        x = x.as_strided((1, N), (N, 1))  # one row's pitch is free
    # Ragged rows take their edges from each row's own start, so they need only a 16-byte
    # aligned base; other rows load N's vector width from every row start.
    full_align = _L.supported_alignment(x, tile.TRANSFER_ALIGNMENT)
    if ragged_vector and full_align != tile.TRANSFER_ALIGNMENT:
        raise ValueError(
            f"ragged vectors require a {tile.TRANSFER_ALIGNMENT}-byte aligned base, "
            f"got {full_align}-byte alignment"
        )
    isz = x.element_size()
    whole_pitch = tile.align_bytes(x.stride(0), isz) >= tile.align_bytes(N, isz)
    if not ragged_vector and not whole_pitch:
        raise ValueError(f"rows need a pitch of whole vectors, got {N=} {x.stride(0)=}")
    cfg = row_config(N, isz * 8)
    # Scalar rows use 16 to hide narrow-load latency; vectorized rows use 4, at or near
    # the measured optimum across 4/8/16/32. Single-field non-ragged one-thread rows and
    # TMA ignore it.
    if unroll is None:
        unroll = 16 if not ragged_vector and tile.vec_size(N, isz) == 1 else 4
    threads_per_row = (
        max(WARP, cfg.threads_per_row) if threads_per_row is None else threads_per_row
    )
    threads_per_block = (
        max(threads_per_row, cfg.threads_per_block)
        if threads_per_block is None
        else threads_per_block
    )
    threads_per_block -= (
        threads_per_block % threads_per_row
    )  # rows_per_block must be whole
    tma_base_aligned = full_align == tile.TRANSFER_ALIGNMENT
    tma_stride_bytes = x.stride(0) * isz
    tma_stride_aligned = tma_stride_bytes % tile.TRANSFER_ALIGNMENT == 0
    if use_tma is None:
        use_tma = (
            threads_per_row == 1
            and not ragged_vector
            and tma_base_aligned
            and tma_stride_aligned
            and tma_ok(N, isz, M, x.device)
        )
    elif use_tma and not tma_base_aligned:
        raise ValueError(f"TMA requires a {tile.TRANSFER_ALIGNMENT}-byte aligned input")
    elif use_tma and not tma_stride_aligned:
        raise ValueError(
            f"TMA requires a {tile.TRANSFER_ALIGNMENT}-byte aligned row stride, "
            f"got {tma_stride_bytes} bytes"
        )
    dt = torch2cute[x.dtype]
    op = tile.TileReduce(
        trait,
        dt,
        "row",
        N,
        threads_per_row=threads_per_row,
        threads_per_block=threads_per_block,
        nouts=nouts,
        final=final,
        unroll=unroll,
        use_tma=use_tma,
        ragged_vector=ragged_vector,
    )

    # Final projects nouts; stage 1 stores one raw buffer per field.
    ndst = nouts if final else trait.nfields
    if out is not None and final and nouts == 1:
        outs = [out]
    else:
        outs = [torch.empty(M, device=x.device, dtype=dt) for dt in out_dtypes[:ndst]]
    # fold_row_aligned derives its own groups and waves.
    nvec = N // op.vec
    nchunks = None if ragged_vector else Int32(nvec)
    nwaves = None if ragged_vector else Int32(math.ceil(nvec / threads_per_row))
    # Declare alignment to retain wide loads (worth 3x), narrowed for storage offsets
    # outside TMA and ragged vectors (which align each row's interior themselves).
    align = (
        tile.TRANSFER_ALIGNMENT
        if use_tma or ragged_vector
        else min(full_align, tile.align_bytes(N, isz))
    )

    def _fake():
        # TMA bakes N. Other folds take a runtime pitch, and ragged rows a runtime width
        # too, so packed and pitched rows of a vector class (or any ragged row) share a kernel.
        if use_tma:
            fake_in = cute.runtime.make_fake_tensor(
                dt,
                (_L.sym(), N),
                (
                    cute.sym_int64(divisibility=tile.TRANSFER_ALIGNMENT // isz),
                    1,
                ),
                assumed_align=align,
            )
        elif ragged_vector:
            fake_in = _L.fake_rows(dt, _L.sym(), 1, align=align)
        else:
            fake_in = _L.fake_rows(dt, _L.sym(op.vec), op.vec, align=align)
        return _row_args(
            [fake_in],
            [_L.fake_compact(torch2cute[o.dtype], (_L.sym(),)) for o in outs],
            nchunks,
            nwaves,
            Int32(N),
        )

    # Pointer-dependent alignment is compiled, so include it in the key.
    dts = tuple(out_dtypes[:ndst])
    key = (
        "rowtile",
        trait_key,
        x.dtype,
        dts,
        align,
        device,
    ) + op.cache_sig
    build = lambda: _compile(op, *_fake(), _stream(device))  # noqa: E731
    fn = cached_plan(_CACHE, key, build, op=f"aten::{trait_key}")
    _L.launch(fn, device, *_row_args([x], list(outs), nchunks, nwaves, Int32(N)))
    return tuple(outs)
