"""Deterministic segmented row scatter-add on ROCm, written in FlyDSL.

``dst[rows[i], :] += values[i, :]`` for a 1D ``rows`` that may repeat, with no
floating-point atomics. Every touched destination element is written exactly
once, by one owner, which adds the original destination and its updates in
fp32 in a fixed order (the destination exactly once), rounds once and stores.
Repeated launches on the same input therefore produce identical bytes.

Pipeline (all on the destination device's current stream, no host reads):

1. ``prep``: range-check each row ID in int64 (``-M <= row < M``; anything else
   traps the wave, like ATen's device assert), wrap negatives to ``[0, M)``,
   sanitize invalid entries to 0 so no later kernel forms an out-of-range
   address before the abort lands, and narrow to the smallest sort key dtype
   that holds ``[0, M)``.
2. ``torch.sort(keys, stable=True)`` -> ``sorted_keys``, ``perm``. Equal keys
   keep source order, so ``-1`` and ``M - 1`` share a run in source order.
3. ``meta`` (one launch, three kernels): an int32 inclusive scan of the
   run-head flags (block-local scan, one-block scan of the block totals, then
   the global add) gives ``scan``; run heads write ``seg_rows[scan[i] - 1]``
   and ``seg_offsets[scan[i] - 1]``; the last position writes
   ``seg_offsets[S] = N`` and ``num_segments[0] = S`` (``S = scan[N - 1]``).
   Only heads store, so this is O(N) with no ``nonzero()``.
4. Reduction. A run is *short* if it has at most ``C`` rows, else *long*.

   * ``reduce_short``: one lane group per (segment, feature tile) sums a short
     run's rows in source order (the order ``perm`` gives) and stores.
   * Long runs (only when ``N > C``): the sorted positions are cut into
     windows of ``C``. A long run's chunks are its intersections with the
     windows, so each window holds at most two long-run chunks: the run that
     contains the window's first position (slot 0) and, if different, the run
     that contains its last position (slot 1). ``partials`` writes each chunk's
     fp32 sum to ``partials[2 * w + slot]``; at most ``2 * ceil(N / C)`` partial
     rows exist. ``reduce_long`` runs one block per (window, tile); the window
     holding a long run's last position owns it and adds its partials in
     increasing window order (fixed lane-group striding plus a fixed LDS tree).
     A lane with an infinite or NaN merged value recomputes the run in
     source order and replaces only those values (see below).

Each (segment, feature tile) has exactly one writer: ``reduce_short`` skips
long runs and ``reduce_long`` only owns long ones. The three reduction kernels
are issued from one launcher; the long-run pair is compiled in only when
``N > C``.

Accumulation order and accepted error. Where the destination enters follows
ATen's fp32-accumulating ROCm kernels for the same row width ``F``. Up to the
device warp size (``indexing_backward_kernel_stride_1`` and ``_small_stride``)
the updates are summed first and the sum is added to the destination; for
wider rows (``indexing_backward_kernel`` and ``_many_indices``) the
destination seeds the sum. A run of at most ``C`` updates is summed
sequentially in source order, so for such runs the fp32 result matches ATen
bit for bit (at ``F == 1`` only for runs shorter than the warp size, where
``stride_1`` is still sequential), and so does the fp16/bf16 result up to the
warp size. On wider rows ATen rounds fp16/bf16 to the dtype after every
update; this kernel rounds once. A long run is summed sequentially within each
window, with the seed, when used, in the run's first window. Its window sums
are then combined by lane-group striding and a log2(G) LDS tree, where G is
the number of owner lane groups. A run of ``n`` updates passes each term
through at most ``d = n`` rounded fp32 additions when ``n <= C``, and at most
``d = C + ceil(W / G) + log2(G)`` when it spans ``W`` windows. Without
overflow, the error before the final rounding is therefore at most ``d *
2**-24 / (1 - d * 2**-24)`` times the sum of the absolute values, destination
included. Rounding to the output dtype then adds at most half an output ulp.
This bound is the accepted tolerance. Above the warp size a long run can lose
a residual that ATen's seeded sequential order keeps: with ``dst = -2**24``
and the updates ``2**24, 1`` in the run's second window, that window rounds to
``2**24`` and the result is 0, not 1.

Because the seed enters only a run's first window, a later window sum or the
merge can overflow where the sequential sum does not. The owner therefore
checks each merged fp32 value, destination included, before storing it. If
any of a lane's values is infinite or NaN, the lane recomputes the run for
its features sequentially in source order, as a short run is summed, and
replaces each infinite or NaN value with its recomputed one. The lane's
finite values stay, so no feature's result depends on another feature's. A
replaced value has ``d = n``. For ``F >= 2`` source order is ATen's fp32
order, so there a long fp32 value is non-finite only where ATen's is, and
then equals it: ``inf``, for example, where a ``+inf`` window merged with a
``-inf`` window would give NaN. At ``F == 1`` ATen sums runs of a warp or
more lane-parallel instead, so the registered gate leaves ``F == 1`` on ATen.
The recomputation reads the run sequentially, one lane group per tile. With
every update NaN, which recomputes every long run, MI355X took about 3 to 500
times as long as with finite updates (from runs of about 1,000 updates to a
single run of 2M, all inside the limits below) and 0.2 to 0.6 of ATen's time
on the same inputs. Finite inputs take it only when a window sum, the merge
or the final destination add overflows.

Host cost: a call makes one allocation (keys, sorted keys, ``perm``, scan,
block totals, run metadata and partials share a workspace), three FlyDSL
launcher calls and one ``torch.sort`` (whose outputs land in the workspace).

Feature geometry: each lane covers ``E = 16 / itemsize`` consecutive features,
loaded and stored in chunks of ``vec`` elements, where ``vec`` is the widest
power of two (at most ``E``) that divides ``F`` and both base pointers'
alignment. ``lanes`` consecutive lanes cover one ``lanes * E`` feature tile.
The lane-group shape and therefore the summation order depend only on ``F``,
the dtype and the device's warp size, never on alignment, so offset slices
give the same bits.

Buffer loads and stores take 32-bit offsets. The caller guarantees every
operand's byte span is below 2**31, that ``N``, ``M``, ``F`` and the item counts
fit int32, and that rows, perm entries and offsets are in range. Metadata
passed as ``grouped=`` is trusted for its contents only: its dtypes, shapes,
layout and device are checked, because a compiled launcher is reused for
every call with the same specialization key and assumes them.

``flyc.compile`` launches each kernel once on its sample arguments. Every
specialization is therefore compiled against small disposable operands that
make the sample launch harmless (the ``scratch`` callable each ``_launch`` call
passes; it runs only on a compile-cache miss). The operands are created on the
device without host copies, so a miss is also safe during CUDA-graph capture.
"""

import contextlib
import functools
import os
from dataclasses import dataclass
from typing import cast

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr

import torch
from torch._native.flydsl.cache import CachedCompile, CacheInfo
from torch._native.flydsl.compile_args import make_compile_arg, read_only_tensor
from torch._native.flydsl_utils import _get_flydsl_device_arch
from torch._native.instrumentation import instrumented_flydsl_cache


BLOCK_THREADS = 256
# Rows one lane group sums directly; longer runs are split into C-row windows.
CHUNK_ROWS = 256
# Independent row loads kept in flight per lane group.
_UNROLL = 4
# Owner blocks use at most this many lanes per row, so long-run merges always
# have at least BLOCK_THREADS // _OWNER_MAX_LANES lane groups in parallel.
_OWNER_MAX_LANES = 64
# Persistent blocks per CU for the grid-stride reductions.
_BLOCKS_PER_CU = 8

_DTYPES = {
    torch.float32: ("f32", fx.Float32, 32),
    torch.float16: ("f16", fx.Float16, 16),
    torch.bfloat16: ("bf16", fx.BFloat16, 16),
}
_KEY_NAMES = {torch.uint8: "u8", torch.int16: "i16", torch.int32: "i32"}
_KEY_BY_NAME = {"u8": fx.Uint8, "i16": fx.Int16, "i32": fx.Int32}

_device_trap = getattr(llvm, "intr_trap", None)
HAS_DEVICE_TRAP = _device_trap is not None

_TARGET_ENV_VARS = (
    "FLYDSL_COMPILE_BACKEND",
    "ARCH",
    "FLYDSL_GPU_ARCH",
    "HSA_OVERRIDE_GFX_VERSION",
)


@functools.lru_cache(maxsize=8)
def _compile_target_arch_for(env: tuple[str | None, ...]) -> str | None:
    del env  # cache key only
    try:
        from flydsl.compiler.backends import current_target

        return str(current_target().arch).split(":", 1)[0].lower()
    except Exception:
        return None


def compile_target_arch() -> str | None:
    """The gfx name FlyDSL compiles for in this process, or None if unknown."""
    return _compile_target_arch_for(
        tuple(os.environ.get(name) for name in _TARGET_ENV_VARS)
    )


def key_dtype_for(m: int) -> torch.dtype:
    """Smallest sort key dtype holding ``[0, m)``; ``m`` must be <= 2**31."""
    if m <= 1 << 8:
        return torch.uint8
    if m <= 1 << 15:
        return torch.int16
    return torch.int32


def _next_pow2(x: int) -> int:
    return 1 << max(0, (x - 1).bit_length())


@dataclass(frozen=True)
class Geometry:
    """Feature tiling for one (F, dtype); independent of pointer alignment."""

    elems: int  # features per lane (E)
    lanes: int  # lanes per row
    groups: int  # lane groups per block
    tile: int  # features per tile
    tiles: int

    @staticmethod
    def make(f: int, itemsize: int, max_lanes: int = BLOCK_THREADS) -> "Geometry":
        elems = 16 // itemsize
        lanes = min(max_lanes, _next_pow2(-(-f // elems)))
        tile = lanes * elems
        return Geometry(elems, lanes, BLOCK_THREADS // lanes, tile, -(-f // tile))


def vector_width(f: int, itemsize: int, *tensors: torch.Tensor) -> int:
    """Widest power-of-two chunk (<= 16 bytes) that divides F and every base."""
    vec = 16 // itemsize
    while vec > 1:
        nbytes = vec * itemsize
        if f % vec == 0 and all(t.data_ptr() % nbytes == 0 for t in tensors):
            break
        vec //= 2
    return vec


@dataclass(frozen=True)
class SegmentedRows:
    """Grouped metadata for ``rows``; see the module docstring.

    ``perm`` (N, int32/int64) lists source rows in run order, ``seg_rows`` (K,
    int32) holds each active run's destination row, ``seg_offsets`` (K + 1,
    int32) its start in ``perm`` with ``seg_offsets[S] = N``, and
    ``num_segments`` (1,) int32 holds ``S``. ``scan`` (N, int32) maps a sorted
    position to its run (``scan[p] - 1``); it is rebuilt from ``seg_offsets``
    when a caller supplies metadata without it.
    """

    perm: torch.Tensor
    seg_rows: torch.Tensor
    seg_offsets: torch.Tensor
    num_segments: torch.Tensor
    scan: torch.Tensor | None = None


# --------------------------------------------------------------------------- #
# Grouping kernels
#
# Note on FlyDSL cache keys: FlyDSL 0.3.4.x keys its in-memory and on-disk JIT
# caches on the launcher's source, its dependencies' sources and the *scalar*
# (int/float/str/bool) and type values in the kernel closures. Any other
# closure object (a dataclass, a list) is ignored, so two specializations that
# differ only through it would share one compiled kernel. Every static choice a
# kernel body uses is therefore bound to a plain int/str/type local first.


def _build_prep(row_bits: int, key_name: str):
    del row_bits  # the rows element type comes from the tensor argument
    key_ty = _KEY_BY_NAME[key_name]

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def prep_kernel(rows: fx.Tensor, keys: fx.Tensor, n: fx.Int32, m: fx.Int32):
        i = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK_THREADS) + fx.Int32(
            fx.thread_idx.x
        )
        rows_buf = fx.rocdl.make_buffer_tensor(rows)
        keys_buf = fx.rocdl.make_buffer_tensor(keys)
        if i < n:
            r = fx.Int64(rows_buf[i])
            m64 = fx.Int64(m)
            oob = (r < fx.Int64(0) - m64) | (r >= m64)
            if const_expr(HAS_DEVICE_TRAP):
                if oob:
                    _device_trap()  # pyrefly: ignore[not-callable]
            wrapped = (r < fx.Int64(0)).select(r + m64, r)
            safe = oob.select(fx.Int64(0), wrapped)
            keys_buf[i] = key_ty(fx.Int32(safe))

    @flyc.jit
    def launch_prep(
        rows: fx.Tensor,
        keys: fx.Tensor,
        n: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        blocks = (n + BLOCK_THREADS - 1) // BLOCK_THREADS
        prep_kernel(rows, keys, n, m).launch(
            grid=(blocks, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    return launch_prep


def _widen_key(k, key_name: str):
    """Key as a nonnegative Int32 (zero-extends uint8 explicitly)."""
    k32 = fx.Int32(k)
    if const_expr(key_name == "u8"):
        return k32 & fx.Int32(0xFF)
    return k32


_SCAN_ITEMS = 4
_SCAN_TILE = BLOCK_THREADS * _SCAN_ITEMS


def _make_scan_storage():
    @fx.struct
    class ScanStorage:
        buf: fx.Array[fx.Int32, BLOCK_THREADS, 16]

    return ScanStorage


@ASTRewriter.transform
def _block_inclusive_scan(sh, tid, val):
    """Inclusive scan of one Int32 per thread over the block (Hillis-Steele).

    Returns (this thread's inclusive value, block total). Ends with a barrier,
    so ``sh`` can be reused right away.
    """
    fx.memref_store(val, sh, tid)
    gpu.barrier()
    for k in range_constexpr(BLOCK_THREADS.bit_length() - 1):
        d = const_expr(1 << k)
        has = tid >= fx.Int32(d)
        add = has.select(sh[has.select(tid - fx.Int32(d), fx.Int32(0))], fx.Int32(0))
        gpu.barrier()
        val = val + add
        fx.memref_store(val, sh, tid)
        gpu.barrier()
    total = sh[fx.Int32(BLOCK_THREADS - 1)]
    gpu.barrier()
    return val, total


def _build_meta(key_name: str):
    """Run heads, their inclusive scan and the compaction, in one launch.

    ``scan_local`` scans the head flags of each ``_SCAN_TILE`` positions and
    writes block totals; ``scan_blocks`` (one block) scans the totals in
    place; ``compact`` adds each block's prefix, stores the global scan and
    lets run heads write ``seg_rows`` / ``seg_offsets``.
    """
    ScanStorage = _make_scan_storage()
    ITEMS = _SCAN_ITEMS
    TILE_N = _SCAN_TILE

    def head_at(keys_buf, i, n):
        valid = i < n
        i_safe = valid.select(i, fx.Int32(0))
        cur = _widen_key(keys_buf[i_safe], key_name)
        prev = _widen_key(
            keys_buf[(i_safe > fx.Int32(0)).select(i_safe - 1, i_safe)], key_name
        )
        return valid & ((i_safe == fx.Int32(0)) | (cur != prev))

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def scan_local_kernel(
        keys: fx.Tensor, scan: fx.Tensor, block_sums: fx.Tensor, n: fx.Int32
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(ScanStorage).peek()
        sh = lds.buf.view(fx.make_layout(BLOCK_THREADS, 1))
        keys_buf = fx.rocdl.make_buffer_tensor(keys)
        scan_buf = fx.rocdl.make_buffer_tensor(scan)
        sums_buf = fx.rocdl.make_buffer_tensor(block_sums)
        base = bid * fx.Int32(TILE_N) + tid * fx.Int32(ITEMS)
        run = fx.Int32(0)
        locs = []
        for j in range_constexpr(ITEMS):
            run = run + head_at(keys_buf, base + fx.Int32(j), n).select(
                fx.Int32(1), fx.Int32(0)
            )
            locs.append(run)
        incl, total = _block_inclusive_scan(sh, tid, run)
        excl = incl - run
        for j in range_constexpr(ITEMS):
            i = base + fx.Int32(j)
            if i < n:
                scan_buf[i] = locs[j] + excl
        if tid == fx.Int32(0):
            sums_buf[bid] = total

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def scan_blocks_kernel(block_sums: fx.Tensor, nb: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        lds = fx.SharedAllocator().allocate(ScanStorage).peek()
        sh = lds.buf.view(fx.make_layout(BLOCK_THREADS, 1))
        sums_buf = fx.rocdl.make_buffer_tensor(block_sums)
        carry = fx.Int32(0)
        for start in range(fx.Int32(0), nb, fx.Int32(TILE_N)):
            base = start + tid * fx.Int32(ITEMS)
            run = fx.Int32(0)
            locs = []
            for j in range_constexpr(ITEMS):
                i = base + fx.Int32(j)
                v = fx.Int32(sums_buf[(i < nb).select(i, fx.Int32(0))])
                run = run + (i < nb).select(v, fx.Int32(0))
                locs.append(run)
            incl, total = _block_inclusive_scan(sh, tid, run)
            excl = incl - run + carry
            for j in range_constexpr(ITEMS):
                i = base + fx.Int32(j)
                if i < nb:
                    sums_buf[i] = locs[j] + excl
            carry = carry + total

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def compact_kernel(
        keys: fx.Tensor,
        scan: fx.Tensor,
        block_sums: fx.Tensor,
        seg_rows: fx.Tensor,
        seg_offsets: fx.Tensor,
        num_segments: fx.Tensor,
        n: fx.Int32,
    ):
        i = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK_THREADS) + fx.Int32(
            fx.thread_idx.x
        )
        keys_buf = fx.rocdl.make_buffer_tensor(keys)
        scan_buf = fx.rocdl.make_buffer_tensor(scan)
        sums_buf = fx.rocdl.make_buffer_tensor(block_sums)
        rows_buf = fx.rocdl.make_buffer_tensor(seg_rows)
        offs_buf = fx.rocdl.make_buffer_tensor(seg_offsets)
        nseg_buf = fx.rocdl.make_buffer_tensor(num_segments)
        if i < n:
            b = i // fx.Int32(TILE_N)
            prefix = (b > fx.Int32(0)).select(
                fx.Int32(sums_buf[(b > fx.Int32(0)).select(b - 1, fx.Int32(0))]),
                fx.Int32(0),
            )
            count = fx.Int32(scan_buf[i]) + prefix
            scan_buf[i] = count
            if head_at(keys_buf, i, n):
                rows_buf[count - 1] = _widen_key(keys_buf[i], key_name)
                offs_buf[count - 1] = i
            if i == n - 1:
                offs_buf[count] = n
                nseg_buf[0] = count

    @flyc.jit
    def launch_meta(
        keys: fx.Tensor,
        scan: fx.Tensor,
        block_sums: fx.Tensor,
        seg_rows: fx.Tensor,
        seg_offsets: fx.Tensor,
        num_segments: fx.Tensor,
        n: fx.Int32,
        nb: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        scan_local_kernel(keys, scan, block_sums, n).launch(
            grid=(nb, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )
        scan_blocks_kernel(block_sums, nb).launch(
            grid=(1, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )
        compact_kernel(
            keys, scan, block_sums, seg_rows, seg_offsets, num_segments, n
        ).launch(
            grid=((n + BLOCK_THREADS - 1) // BLOCK_THREADS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_meta


def _build_head_marks():
    """Rebuild run-head flags from trusted offsets: flags[seg_offsets[s]] = 1."""

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def marks_kernel(
        seg_offsets: fx.Tensor, num_segments: fx.Tensor, flags: fx.Tensor, k: fx.Int32
    ):
        s = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK_THREADS) + fx.Int32(
            fx.thread_idx.x
        )
        offs_buf = fx.rocdl.make_buffer_tensor(seg_offsets)
        nseg_buf = fx.rocdl.make_buffer_tensor(num_segments)
        flags_buf = fx.rocdl.make_buffer_tensor(flags)
        if s < k:
            if s < fx.Int32(nseg_buf[0]):
                flags_buf[fx.Int32(offs_buf[s])] = fx.Int32(1)

    @flyc.jit
    def launch_marks(
        seg_offsets: fx.Tensor,
        num_segments: fx.Tensor,
        flags: fx.Tensor,
        k: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        blocks = (k + BLOCK_THREADS - 1) // BLOCK_THREADS
        marks_kernel(seg_offsets, num_segments, flags, k).launch(
            grid=(blocks, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    return launch_marks


# --------------------------------------------------------------------------- #
# Reduction kernels
#
# Lane helpers. A lane covers ``ELEMS`` features from ``col0`` as
# ``elems // vec`` chunks of ``vec`` elements. A chunk is valid when its first
# column is below F; ``vec`` divides F, so a valid chunk is wholly in range.
# Invalid chunks load column 0 of the same row (always in range) and are never
# stored. Functions with runtime control flow go through ``ASTRewriter``.


def _dtype_info(dtype_name: str):
    torch_dtype = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[
        dtype_name
    ]
    _, elem_ty, elem_bits = _DTYPES[torch_dtype]
    return elem_ty, elem_bits


def _chunk_cols(elems: int, vec: int, f, col0):
    cols = [col0 + fx.Int32(c * vec) for c in range(elems // vec)]
    valid = [col < f for col in cols]
    safe = [v.select(col, fx.Int32(0)) for v, col in zip(valid, cols)]
    return cols, valid, safe


def _load_vec(buf, base, nbits: int, n: int, ty, ty_bits: int):
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy(nbits), ty_bits)
    r = fx.make_rmem_tensor(n, ty)
    fx.copy_atom_call(
        atom, fx.make_view(fx.get_iter(buf) + base, fx.make_layout(n, 1)), r
    )
    return r.load()


def _store_vec(buf, base, nbits: int, n: int, ty, ty_bits: int, val):
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy(nbits), ty_bits)
    r = fx.make_rmem_tensor(n, ty)
    r.store(val)
    fx.copy_atom_call(
        atom, r, fx.make_view(fx.get_iter(buf) + base, fx.make_layout(n, 1))
    )


def _zeros(nchunks: int, vec: int):
    return [fx.Vector.filled(vec, 0.0, fx.Float32) for _ in range(nchunks)]


def _load_row_f32(buf, row_base, safe, vec: int, elem_ty, elem_bits: int):
    out = []
    for col in safe:
        v = _load_vec(buf, row_base + col, vec * elem_bits, vec, elem_ty, elem_bits)
        out.append(v if elem_bits == 32 else v.to(fx.Float32))
    return out


def _load_partial(buf, row_base, safe, vec: int):
    pvec = min(vec, 4)
    out = []
    for col in safe:
        elems = []
        for p in range(vec // pvec):
            piece = _load_vec(
                buf,
                row_base + col + fx.Int32(p * pvec),
                pvec * 32,
                pvec,
                fx.Float32,
                32,
            )
            elems.extend(piece[e] for e in range(pvec))
        out.append(fx.Vector.from_elements(elems, fx.Float32))
    return out


@ASTRewriter.transform
def _add_rows(
    vals_buf, perm_buf, f, lo, hi, safe, vec: int, elem_ty, elem_bits: int, acc
):
    """acc += values[perm[i], cols] for i = lo .. hi - 1, in increasing order.

    Exactly one fp32 addition per row: the unrolled tail selects the old
    accumulator instead of adding a zero, which would turn -0.0 into +0.0.
    """
    unroll = const_expr(_UNROLL)
    for base in range(lo, hi, fx.Int32(unroll)):
        loaded = []
        oks = []
        for u in range_constexpr(unroll):
            i = base + fx.Int32(u)
            ok = i < hi
            src = fx.Int32(perm_buf[ok.select(i, lo)])
            oks.append(ok)
            loaded.append(
                _load_row_f32(vals_buf, src * f, safe, vec, elem_ty, elem_bits)
            )
        for u in range_constexpr(unroll):
            acc = [oks[u].select(a + v, a) for a, v in zip(acc, loaded[u])]
    return acc


def _initial_acc(
    seed: bool,
    dst_buf,
    row_base,
    safe,
    vec: int,
    elem_ty,
    elem_bits: int,
    use_seed=None,
):
    """Starting fp32 accumulator for a lane's chunks.

    Zero, or ``fp32(dst)`` when the destination seeds the sum (``seed``, a
    static choice). ``use_seed`` optionally limits seeding to the chunks where
    it is true (a run's first long-run chunk); the destination is still loaded
    so the choice stays branch-free.
    """
    zeros = _zeros(len(safe), vec)
    if not seed:
        return zeros
    d = _load_row_f32(dst_buf, row_base, safe, vec, elem_ty, elem_bits)
    if use_seed is None:
        return d
    return [use_seed.select(x, z) for x, z in zip(d, zeros)]


@ASTRewriter.transform
def _store_partial(buf, row_base, cols, valid, vec: int, acc):
    pvec = const_expr(min(vec, 4))
    for c in range_constexpr(len(cols)):
        if valid[c]:
            for p in range_constexpr(vec // pvec):
                piece = fx.Vector.from_elements(
                    [acc[c][p * pvec + e] for e in range(pvec)], fx.Float32
                )
                _store_vec(
                    buf,
                    row_base + cols[c] + fx.Int32(p * pvec),
                    pvec * 32,
                    pvec,
                    fx.Float32,
                    32,
                    piece,
                )


@ASTRewriter.transform
def _finish(dst_buf, row_base, cols, valid, vec: int, elem_ty, elem_bits: int, acc):
    """dst = round(fp32(dst) + acc), exactly once, for the valid chunks."""
    for c in range_constexpr(len(cols)):
        if valid[c]:
            d = _load_vec(
                dst_buf, row_base + cols[c], vec * elem_bits, vec, elem_ty, elem_bits
            )
            if const_expr(elem_bits == 32):
                out = d + acc[c]
            else:
                out = (d.to(fx.Float32) + acc[c]).to(elem_ty)
            _store_vec(
                dst_buf,
                row_base + cols[c],
                vec * elem_bits,
                vec,
                elem_ty,
                elem_bits,
                out,
            )


@ASTRewriter.transform
def _store_rounded(
    dst_buf, row_base, cols, valid, vec: int, elem_ty, elem_bits: int, acc
):
    """dst = round(acc), exactly once, for the valid chunks (acc holds the seed)."""
    for c in range_constexpr(len(cols)):
        if valid[c]:
            if const_expr(elem_bits == 32):
                out = acc[c]
            else:
                out = acc[c].to(elem_ty)
            _store_vec(
                dst_buf,
                row_base + cols[c],
                vec * elem_bits,
                vec,
                elem_ty,
                elem_bits,
                out,
            )


def _plus_dst(dst_buf, row_base, safe, vec: int, elem_ty, elem_bits: int, acc):
    """fp32(dst) + acc per chunk: the value ``_finish`` rounds and stores."""
    d = _load_row_f32(dst_buf, row_base, safe, vec, elem_ty, elem_bits)
    return [x + a for x, a in zip(d, acc)]


_F32_EXP_MASK = 0x7F800000


def _is_nonfinite(x):
    """Whether an fp32 scalar is an infinity or a NaN (an all-ones exponent).

    Tests the bits, so the answer does not depend on how float comparisons
    treat NaN.
    """
    mask = fx.Int32(_F32_EXP_MASK)
    return (x.bitcast(fx.Int32) & mask) == mask


def _nonfinite(vals, valid, vec: int):
    """Whether any element of a valid chunk is an infinity or a NaN."""
    hits = [
        valid[c] & _is_nonfinite(v[e]) for c, v in enumerate(vals) for e in range(vec)
    ]
    bad = hits[0]
    for hit in hits[1:]:
        bad = bad | hit
    return bad


def _replace_nonfinite(vals, redo, vec: int):
    """``vals`` with each infinite or NaN element taken from ``redo`` instead.

    Finite elements are kept, so each feature's result depends only on its
    own inputs, not on whether another feature in the lane overflowed.
    """
    return [
        fx.Vector.from_elements(
            [_is_nonfinite(v[e]).select(r[e], v[e]) for e in range(vec)], fx.Float32
        )
        for v, r in zip(vals, redo)
    ]


def _build_reduce_short(
    geo: Geometry, vec: int, dtype_name: str, chunk_rows: int, seed: bool
):
    elem_ty, elem_bits = _dtype_info(dtype_name)
    # Plain ints/bools: see the note on FlyDSL cache keys above _build_prep.
    LANES, GROUPS, TILE, ELEMS = geo.lanes, geo.groups, geo.tile, geo.elems
    SEED = bool(seed)

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def reduce_short_kernel(
        dst: fx.Tensor,
        values: fx.Tensor,
        perm: fx.Tensor,
        seg_rows: fx.Tensor,
        seg_offsets: fx.Tensor,
        num_segments: fx.Tensor,
        f: fx.Int32,
        tiles: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        group = tid // fx.Int32(LANES)
        lane = tid % fx.Int32(LANES)
        gid = fx.Int32(fx.block_idx.x) * fx.Int32(GROUPS) + group
        total = fx.Int32(fx.grid_dim.x) * fx.Int32(GROUPS)
        dst_buf = fx.rocdl.make_buffer_tensor(dst)
        vals_buf = fx.rocdl.make_buffer_tensor(values)
        perm_buf = fx.rocdl.make_buffer_tensor(perm)
        rows_buf = fx.rocdl.make_buffer_tensor(seg_rows)
        offs_buf = fx.rocdl.make_buffer_tensor(seg_offsets)
        nseg_buf = fx.rocdl.make_buffer_tensor(num_segments)
        items = fx.Int32(nseg_buf[0]) * tiles
        for item in range(gid, items, total):
            s = item // tiles
            t = item % tiles
            start = fx.Int32(offs_buf[s])
            end = fx.Int32(offs_buf[s + 1])
            if end - start <= fx.Int32(chunk_rows):
                col0 = t * fx.Int32(TILE) + lane * fx.Int32(ELEMS)
                cols, valid, safe = _chunk_cols(ELEMS, vec, f, col0)
                row_base = fx.Int32(rows_buf[s]) * f
                acc = _add_rows(
                    vals_buf,
                    perm_buf,
                    f,
                    start,
                    end,
                    safe,
                    vec,
                    elem_ty,
                    elem_bits,
                    _initial_acc(
                        SEED, dst_buf, row_base, safe, vec, elem_ty, elem_bits
                    ),
                )
                if const_expr(SEED):
                    _store_rounded(
                        dst_buf, row_base, cols, valid, vec, elem_ty, elem_bits, acc
                    )
                else:
                    _finish(
                        dst_buf, row_base, cols, valid, vec, elem_ty, elem_bits, acc
                    )

    return reduce_short_kernel


def _build_partials(
    geo: Geometry, vec: int, dtype_name: str, chunk_rows: int, seed: bool
):
    elem_ty, elem_bits = _dtype_info(dtype_name)
    # Plain ints/bools: see the note on FlyDSL cache keys above _build_prep.
    LANES, GROUPS, TILE, ELEMS = geo.lanes, geo.groups, geo.tile, geo.elems
    SEED = bool(seed)

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def partials_kernel(
        partials: fx.Tensor,
        dst: fx.Tensor,
        values: fx.Tensor,
        perm: fx.Tensor,
        seg_rows: fx.Tensor,
        scan: fx.Tensor,
        seg_offsets: fx.Tensor,
        n: fx.Int32,
        f: fx.Int32,
        tiles: fx.Int32,
        windows: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        group = tid // fx.Int32(LANES)
        lane = tid % fx.Int32(LANES)
        gid = fx.Int32(fx.block_idx.x) * fx.Int32(GROUPS) + group
        total = fx.Int32(fx.grid_dim.x) * fx.Int32(GROUPS)
        part_buf = fx.rocdl.make_buffer_tensor(partials)
        dst_buf = fx.rocdl.make_buffer_tensor(dst)
        vals_buf = fx.rocdl.make_buffer_tensor(values)
        perm_buf = fx.rocdl.make_buffer_tensor(perm)
        rows_buf = fx.rocdl.make_buffer_tensor(seg_rows)
        scan_buf = fx.rocdl.make_buffer_tensor(scan)
        offs_buf = fx.rocdl.make_buffer_tensor(seg_offsets)
        c = fx.Int32(chunk_rows)
        items = windows * fx.Int32(2) * tiles
        for item in range(gid, items, total):
            t = item % tiles
            ws = item // tiles
            w = ws // fx.Int32(2)
            slot = ws % fx.Int32(2)
            p0 = w * c
            pend = (p0 + c < n).select(p0 + c, n)
            p = (slot == fx.Int32(0)).select(p0, pend - 1)
            s = fx.Int32(scan_buf[p]) - 1
            start = fx.Int32(offs_buf[s])
            end = fx.Int32(offs_buf[s + 1])
            # Slot 1 is a different run from slot 0 exactly when its run
            # starts inside this window.
            active = (end - start > c) & ((slot == fx.Int32(0)) | (start > p0))
            if active:
                lo = (start > p0).select(start, p0)
                hi = (end < pend).select(end, pend)
                col0 = t * fx.Int32(TILE) + lane * fx.Int32(ELEMS)
                cols, valid, safe = _chunk_cols(ELEMS, vec, f, col0)
                # When the destination seeds the sum, the run's first chunk
                # (the one that starts at the run's start) starts from it.
                init = _initial_acc(
                    SEED,
                    dst_buf,
                    fx.Int32(rows_buf[s]) * f,
                    safe,
                    vec,
                    elem_ty,
                    elem_bits,
                    use_seed=start >= p0,
                )
                acc = _add_rows(
                    vals_buf, perm_buf, f, lo, hi, safe, vec, elem_ty, elem_bits, init
                )
                _store_partial(part_buf, ws * f, cols, valid, vec, acc)

    return partials_kernel


def _make_tree_storage(slots: int):
    @fx.struct
    class TreeStorage:
        buf: fx.Array[fx.Float32, slots, 16]

    return TreeStorage


def _build_reduce_long(
    geo: Geometry, vec: int, dtype_name: str, chunk_rows: int, seed: bool
):
    elem_ty, elem_bits = _dtype_info(dtype_name)
    # Plain ints/bools: see the note on FlyDSL cache keys above _build_prep.
    LANES, GROUPS, TILE, ELEMS = geo.lanes, geo.groups, geo.tile, geo.elems
    SEED = bool(seed)
    per_thread = ELEMS
    slots = BLOCK_THREADS * per_thread
    nchunks = ELEMS // vec
    NSTEPS = GROUPS.bit_length() - 1  # GROUPS is a power of two
    TreeStorage = _make_tree_storage(slots)

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def reduce_long_kernel(
        dst: fx.Tensor,
        values: fx.Tensor,
        perm: fx.Tensor,
        partials: fx.Tensor,
        seg_rows: fx.Tensor,
        scan: fx.Tensor,
        seg_offsets: fx.Tensor,
        f: fx.Int32,
        tiles: fx.Int32,
        windows: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        group = tid // fx.Int32(LANES)
        lane = tid % fx.Int32(LANES)
        lds = fx.SharedAllocator().allocate(TreeStorage).peek()
        tree = lds.buf.view(fx.make_layout(slots, 1))
        dst_buf = fx.rocdl.make_buffer_tensor(dst)
        vals_buf = fx.rocdl.make_buffer_tensor(values)
        perm_buf = fx.rocdl.make_buffer_tensor(perm)
        part_buf = fx.rocdl.make_buffer_tensor(partials)
        rows_buf = fx.rocdl.make_buffer_tensor(seg_rows)
        scan_buf = fx.rocdl.make_buffer_tensor(scan)
        offs_buf = fx.rocdl.make_buffer_tensor(seg_offsets)
        c = fx.Int32(chunk_rows)
        mine = tid * fx.Int32(per_thread)
        items = windows * tiles
        for item in range(fx.Int32(fx.block_idx.x), items, fx.Int32(fx.grid_dim.x)):
            w = item // tiles
            t = item % tiles
            p0 = w * c
            s = fx.Int32(scan_buf[p0]) - 1
            start = fx.Int32(offs_buf[s])
            end = fx.Int32(offs_buf[s + 1])
            # The window holding a long run's last position owns the run. The
            # predicate is uniform across the block, so barriers are safe.
            if (end - start > c) & ((end - 1) // c == w):
                col0 = t * fx.Int32(TILE) + lane * fx.Int32(ELEMS)
                cols, valid, safe = _chunk_cols(ELEMS, vec, f, col0)
                acc = _zeros(nchunks, vec)
                # Lane group g adds windows first + g, first + g + G, ... in order.
                for wi in range(start // c + group, w + 1, fx.Int32(GROUPS)):
                    slot = (start <= wi * c).select(fx.Int32(0), fx.Int32(1))
                    part = _load_partial(
                        part_buf, (wi * fx.Int32(2) + slot) * f, safe, vec
                    )
                    acc = [a + b for a, b in zip(acc, part)]
                for ci in range_constexpr(nchunks):
                    for e in range_constexpr(vec):
                        fx.memref_store(acc[ci][e], tree, mine + fx.Int32(ci * vec + e))
                gpu.barrier()
                # Fixed-order tree over lane groups: group g adds group g + h.
                for k in range_constexpr(NSTEPS):
                    if group < fx.Int32(GROUPS >> (k + 1)):
                        other = mine + fx.Int32(
                            (GROUPS >> (k + 1)) * LANES * per_thread
                        )
                        for j in range_constexpr(nchunks * vec):
                            fx.memref_store(
                                tree[mine + fx.Int32(j)] + tree[other + fx.Int32(j)],
                                tree,
                                mine + fx.Int32(j),
                            )
                    gpu.barrier()
                if group == fx.Int32(0):
                    total = [
                        fx.Vector.from_elements(
                            [tree[mine + fx.Int32(ci * vec + e)] for e in range(vec)],
                            fx.Float32,
                        )
                        for ci in range(nchunks)
                    ]
                    row_base = fx.Int32(rows_buf[s]) * f
                    # A seeded run already holds the destination in its first
                    # chunk's partial; otherwise it is added here, once.
                    if const_expr(SEED):
                        out = total
                    else:
                        out = _plus_dst(
                            dst_buf, row_base, safe, vec, elem_ty, elem_bits, total
                        )
                    # A window sum or the merge can overflow where the run's
                    # sequential sum does not. Then this lane sums the run in
                    # source order, as reduce_short does (no barriers here),
                    # and takes that sum only where its value is not finite.
                    if _nonfinite(out, valid, vec):
                        seq = _add_rows(
                            vals_buf,
                            perm_buf,
                            f,
                            start,
                            end,
                            safe,
                            vec,
                            elem_ty,
                            elem_bits,
                            _initial_acc(
                                SEED, dst_buf, row_base, safe, vec, elem_ty, elem_bits
                            ),
                        )
                        if const_expr(SEED):
                            redo = seq
                        else:
                            redo = _plus_dst(
                                dst_buf, row_base, safe, vec, elem_ty, elem_bits, seq
                            )
                        fixed = _replace_nonfinite(out, redo, vec)
                        _store_rounded(
                            dst_buf,
                            row_base,
                            cols,
                            valid,
                            vec,
                            elem_ty,
                            elem_bits,
                            fixed,
                        )
                    else:
                        _store_rounded(
                            dst_buf, row_base, cols, valid, vec, elem_ty, elem_bits, out
                        )
                # Keep the next item's first LDS write behind this item's reads.
                gpu.barrier()

    return reduce_long_kernel


def _build_reduce(
    geo: Geometry,
    ogeo: Geometry,
    vec: int,
    dtype_name: str,
    chunk_rows: int,
    long_path: bool,
    seed: bool,
    perm_name: str,
):
    """One launcher: [partials, reduce_long,] reduce_short, in that order.

    ``seed`` makes the destination the first term of each run's sum instead of
    the last (see the module docstring). ``perm_name`` (the ``perm`` dtype) is a
    cache key only: the element types come from the compile arguments, and
    ``flyc.compile`` fixes them for every later call through the cached handle.
    """
    del perm_name
    reduce_short_kernel = _build_reduce_short(geo, vec, dtype_name, chunk_rows, seed)
    partials_kernel = (
        _build_partials(geo, vec, dtype_name, chunk_rows, seed) if long_path else None
    )
    reduce_long_kernel = (
        _build_reduce_long(ogeo, vec, dtype_name, chunk_rows, seed)
        if long_path
        else None
    )
    LONG = bool(long_path)

    @flyc.jit
    def launch_reduce(
        dst: fx.Tensor,
        values: fx.Tensor,
        perm: fx.Tensor,
        seg_rows: fx.Tensor,
        scan: fx.Tensor,
        seg_offsets: fx.Tensor,
        num_segments: fx.Tensor,
        partials: fx.Tensor,
        n: fx.Int32,
        f: fx.Int32,
        tiles: fx.Int32,
        otiles: fx.Int32,
        windows: fx.Int32,
        blocks_partials: fx.Int32,
        blocks_long: fx.Int32,
        blocks_short: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        if const_expr(LONG):
            partials_kernel(  # pyrefly: ignore[not-callable]
                partials,
                dst,
                values,
                perm,
                seg_rows,
                scan,
                seg_offsets,
                n,
                f,
                tiles,
                windows,
            ).launch(
                grid=(blocks_partials, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
            )
            reduce_long_kernel(  # pyrefly: ignore[not-callable]
                dst,
                values,
                perm,
                partials,
                seg_rows,
                scan,
                seg_offsets,
                f,
                otiles,
                windows,
            ).launch(
                grid=(blocks_long, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
            )
        reduce_short_kernel(
            dst, values, perm, seg_rows, seg_offsets, num_segments, f, tiles
        ).launch(grid=(blocks_short, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    return launch_reduce


# --------------------------------------------------------------------------- #
# Compile cache and host launchers

_BUILDERS = {
    "prep": lambda spec: _build_prep(*spec),
    "meta": lambda spec: _build_meta(*spec),
    "marks": lambda spec: _build_head_marks(),
    "reduce": lambda spec: _build_reduce(*spec),
}


@instrumented_flydsl_cache(
    "aten::_index_put_impl_",
    key_fn=lambda kind, spec, arch, backend, dev, *a, **k: (
        f"segmented {kind} {spec} {arch} backend={backend} device={dev}"
    ),
)
def _compile(
    kind: str,
    spec: tuple,
    arch: str,
    backend: str,
    device_index: int,
    *,
    compile_args,
) -> flyc.CompiledFunction:
    """Compile one launcher.

    ``spec`` holds every static choice (vector width, geometry, C, whether the
    long-run kernels are included, whether the destination seeds the sum) and
    the dtype of every tensor argument whose dtype can vary (rows, sort keys,
    values, ``perm``). A hit reuses the compiled handle, whose argument types
    ``compile_args`` fixed, so every other tensor argument has one dtype
    (checked for caller-supplied metadata; see ``_check_grouped``). ``arch``,
    ``backend`` and ``device_index`` are cache keys only: the compiled
    callable holds context-local module handles, so it is cached per device.
    ``compile_args`` is a zero-argument callable returning disposable sample
    arguments; ``flyc.compile`` launches the kernels once on them.
    """
    del arch, backend, device_index
    tensors, scalars, read_only, stream = compile_args()
    args = [make_compile_arg(t, read_only=ro) for t, ro in zip(tensors, read_only)]
    return flyc.compile(_BUILDERS[kind](spec), *args, *scalars, stream)


def _launch(kind, spec, device, stream, tensors, scalars, read_only, scratch):
    """Compile (on a cache miss, against ``scratch()``) and launch once."""
    compiled = _compile(
        kind,
        spec,
        _get_flydsl_device_arch(device.index),
        flyc.compile_backend_name(),
        device.index,
        compile_args=lambda: (*scratch(), read_only, stream),
    )
    compiled(
        *(read_only_tensor(t) if ro else t for t, ro in zip(tensors, read_only)),
        *scalars,
        stream,
    )


def _i32(n: int, device, fill: int = 0) -> torch.Tensor:
    return torch.full((n,), fill, dtype=torch.int32, device=device)


@functools.cache
def _cu_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.cache
def _warp_size(device_index: int) -> int:
    """ATen's ``at::cuda::warp_size()`` for the device: the widest row its
    ``index_put_with_sort`` sums before adding the destination."""
    return torch.cuda.get_device_properties(device_index).warp_size


def seeds_destination(f: int, device_index: int) -> bool:
    """Whether a row of ``f`` features starts its sum from the destination."""
    return f > _warp_size(device_index)


_INDEX_DTYPES = (torch.int32, torch.int64)


def _check_tensor(name: str, t, dtypes, device, numel=None) -> None:
    if not isinstance(t, torch.Tensor) or t.dtype not in dtypes:
        names = " or ".join(str(d).removeprefix("torch.") for d in dtypes)
        raise TypeError(f"{name} must be a {names} tensor")
    if t.dim() != 1 or not t.is_contiguous() or t.device != device:
        raise ValueError(f"{name} must be a contiguous 1D tensor on {device}")
    if numel is not None and t.numel() != numel:
        raise ValueError(f"{name} must have {numel} elements, got {t.numel()}")


def _check_grouped(g: SegmentedRows, n: int, device) -> None:
    """Reject caller metadata that a cached launcher would misread.

    Contents are trusted, but a compiled launcher is reused for every call
    with the same key and assumes each argument's dtype, rank, unit stride
    and device, and the kernels index these tensors up to ``N`` and ``K``.
    ``perm`` may be int32 or int64 (its dtype is part of the reduction key);
    the rest are int32.
    """
    _check_tensor("grouped.perm", g.perm, _INDEX_DTYPES, device, n)
    _check_tensor("grouped.seg_rows", g.seg_rows, (torch.int32,), device)
    k = g.seg_rows.numel()
    if k < 1:
        raise ValueError("grouped.seg_rows must not be empty")
    _check_tensor("grouped.seg_offsets", g.seg_offsets, (torch.int32,), device, k + 1)
    _check_tensor("grouped.num_segments", g.num_segments, (torch.int32,), device, 1)
    if g.scan is not None:
        _check_tensor("grouped.scan", g.scan, (torch.int32,), device, n)


def _grid(items: int, per_block: int, device) -> int:
    return max(1, min(-(-items // per_block), _cu_count(device.index) * _BLOCKS_PER_CU))


def windows_for(n: int, chunk_rows: int) -> int:
    return -(-n // chunk_rows)


def partials_bytes(n: int, f: int, chunk_rows: int = CHUNK_ROWS) -> int:
    """fp32 scratch for long-run chunk sums; zero when no run can be long."""
    if n <= chunk_rows:
        return 0
    return 2 * windows_for(n, chunk_rows) * f * 4


def _align(x: int, a: int = 256) -> int:
    return -(-x // a) * a


def workspace_bytes(n: int, m: int, f: int = 0, chunk_rows: int = CHUNK_ROWS) -> int:
    """Bytes of the single scratch allocation used per call (excluding sort temp)."""
    ks = key_dtype_for(m).itemsize
    k = min(n, m)
    nb = -(-n // _SCAN_TILE)
    sizes = (n * ks, n * ks, n * 8, n * 4, nb * 4, k * 4, (k + 1) * 4, 4)
    return sum(_align(x) for x in sizes) + _align(partials_bytes(n, f, chunk_rows))


def _carve(ws: torch.Tensor, offset: int, numel: int, dtype: torch.dtype):
    nbytes = numel * dtype.itemsize
    return ws[offset : offset + nbytes].view(dtype), offset + _align(nbytes)


def group_rows(
    rows: torch.Tensor,
    m: int,
    *,
    stream=None,
    partials_elems: int = 0,
) -> tuple[SegmentedRows, torch.Tensor, torch.Tensor | None]:
    """Range-check, wrap, sort and compact ``rows`` (1D int32/int64, N >= 1).

    Everything (keys, sorted keys, perm, scan, block sums, run metadata and
    optionally ``partials_elems`` fp32 partials) lives in one allocation, so a
    call allocates once, plus the sort's own temporary storage.

    Returns (metadata, sorted keys, partials or None). ``-M <= rows < M`` is
    checked on the device; a violation aborts like ATen's device assert.
    """
    device = rows.device
    _check_tensor("rows", rows, _INDEX_DTYPES, device)
    stream = stream if stream is not None else torch.cuda.current_stream(device)
    n = rows.numel()
    k = min(n, m)
    nb = -(-n // _SCAN_TILE)
    key_dtype = key_dtype_for(m)
    key_name = _KEY_NAMES[key_dtype]
    total = workspace_bytes(n, m) + _align(partials_elems * 4)
    ws = torch.empty(total, dtype=torch.uint8, device=device)
    off = 0
    keys, off = _carve(ws, off, n, key_dtype)
    sorted_keys, off = _carve(ws, off, n, key_dtype)
    perm, off = _carve(ws, off, n, torch.int64)
    scan, off = _carve(ws, off, n, torch.int32)
    block_sums, off = _carve(ws, off, nb, torch.int32)
    seg_rows, off = _carve(ws, off, k, torch.int32)
    seg_offsets, off = _carve(ws, off, k + 1, torch.int32)
    num_segments, off = _carve(ws, off, 1, torch.int32)
    partials = None
    if partials_elems:
        partials, off = _carve(ws, off, partials_elems, torch.float32)
    if not HAS_DEVICE_TRAP:
        lo, hi = torch.aminmax(rows)
        torch._assert_async(
            (lo >= -m) & (hi < m), "index_put_: index out of bounds for the destination"
        )
    _launch(
        "prep",
        (rows.element_size() * 8, key_name),
        device,
        stream,
        (rows, keys),
        (n, m),
        (True, False),
        lambda: (
            (
                torch.zeros(1, dtype=rows.dtype, device=device),
                torch.empty(1, dtype=key_dtype, device=device),
            ),
            (1, 1),
        ),
    )
    torch.sort(keys, stable=True, out=(sorted_keys, perm))
    _launch(
        "meta",
        (key_name,),
        device,
        stream,
        (sorted_keys, scan, block_sums, seg_rows, seg_offsets, num_segments),
        (n, nb),
        (True, False, False, False, False, False),
        lambda: (
            (
                torch.zeros(1, dtype=key_dtype, device=device),
                _i32(1, device),
                _i32(1, device),
                _i32(1, device),
                _i32(2, device),
                _i32(1, device),
            ),
            (1, 1),
        ),
    )
    return (
        SegmentedRows(perm, seg_rows, seg_offsets, num_segments, scan),
        sorted_keys,
        partials,
    )


def _scan_from_offsets(g: SegmentedRows, n: int, stream) -> torch.Tensor:
    device = g.seg_offsets.device
    k = g.seg_rows.numel()
    flags = _i32(n, device)
    _launch(
        "marks",
        (),
        device,
        stream,
        (g.seg_offsets, g.num_segments, flags),
        (k,),
        (True, True, False),
        lambda: ((_i32(2, device), _i32(1, device), _i32(1, device)), (1,)),
    )
    return torch.cumsum(flags, 0, dtype=torch.int32)


def segmented_row_scatter_add_(
    dst: torch.Tensor,
    rows: torch.Tensor | None,
    values: torch.Tensor,
    *,
    grouped: SegmentedRows | None = None,
    chunk_rows: int = CHUNK_ROWS,
) -> torch.Tensor:
    """``dst[rows[i], :] += values[i, :]`` deterministically; returns ``dst``.

    Preconditions (checked by the dispatch condition, not here): ``dst`` (M, F)
    and ``values`` (N, F) contiguous, ``rows`` of length N, all on one device
    whose arch is the FlyDSL compile target, N >= 1, M >= 1, F >= 1,
    int32-sized extents and byte spans below 2**31. ``grouped`` is trusted
    metadata for these rows (see ``SegmentedRows``); with it, ``rows`` is not
    read. Checked here, because a cached launcher would misread them: the
    shared fp16/bf16/fp32 dtype and shapes of ``dst`` and ``values``, ``rows``
    being contiguous 1D int32/int64, and the dtypes, shapes, layout and device
    of ``grouped``.
    """
    device = dst.device
    if dst.dtype not in _DTYPES or values.dtype != dst.dtype:
        raise TypeError(
            "dst and values must share one float16, bfloat16 or float32 dtype"
        )
    if dst.dim() != 2 or values.dim() != 2 or values.shape[1] != dst.shape[1]:
        raise ValueError("dst must be (M, F) and values (N, F)")
    switch = device.index != torch.cuda.current_device()
    with torch.cuda.device(device) if switch else contextlib.nullcontext():
        stream = torch.cuda.current_stream(device)
        m, f = dst.shape
        n = values.shape[0]
        long_path = n > chunk_rows
        windows = windows_for(n, chunk_rows) if long_path else 1
        pelems = 2 * windows * f if long_path else 0
        partials = None
        if grouped is None:
            grouped, _, partials = group_rows(
                rows, m, stream=stream, partials_elems=pelems
            )
        else:
            _check_grouped(grouped, n, device)
        scan = grouped.scan
        if long_path and scan is None:
            scan = _scan_from_offsets(grouped, n, stream)
        if long_path and partials is None:
            partials = torch.empty(pelems, dtype=torch.float32, device=device)
        if scan is None:
            scan = grouped.num_segments  # unused by the short-only launcher
        if partials is None:
            partials = grouped.num_segments.view(torch.float32)  # unused
        k = grouped.seg_rows.numel()
        dtype_name = _DTYPES[dst.dtype][0]
        itemsize = dst.element_size()
        vec = vector_width(f, itemsize, dst, values)
        geo = Geometry.make(f, itemsize)
        ogeo = Geometry.make(f, itemsize, _OWNER_MAX_LANES)
        seed = seeds_destination(f, device.index)
        perm_dtype = grouped.perm.dtype
        perm_name = str(perm_dtype).removeprefix("torch.")
        _launch(
            "reduce",
            (geo, ogeo, vec, dtype_name, chunk_rows, long_path, seed, perm_name),
            device,
            stream,
            (
                dst.view(-1),
                values.view(-1),
                grouped.perm,
                grouped.seg_rows,
                scan,
                grouped.seg_offsets,
                grouped.num_segments,
                partials,
            ),
            (
                n,
                f,
                geo.tiles,
                ogeo.tiles,
                windows,
                _grid(2 * windows * geo.tiles, geo.groups, device),
                _grid(windows * ogeo.tiles, 1, device),
                _grid(k * geo.tiles, geo.groups, device),
            ),
            (False, True, True, True, True, True, True, False),
            lambda: (
                (
                    torch.zeros(vec, dtype=dst.dtype, device=device),
                    torch.zeros(vec, dtype=dst.dtype, device=device),
                    torch.zeros(1, dtype=perm_dtype, device=device),
                    _i32(1, device),
                    _i32(1, device, 1),
                    # Built on the device: a pageable host copy (torch.tensor)
                    # is not allowed while a CUDA graph is being captured.
                    torch.arange(2, dtype=torch.int32, device=device),
                    _i32(1, device, 1),
                    torch.zeros(2 * vec, dtype=torch.float32, device=device),
                ),
                (1, vec, 1, 1, 1, 1, 1, 1),
            ),
        )
    return dst


def clear_cache() -> None:
    cast(CachedCompile, _compile).cache_clear()


def cache_info() -> CacheInfo:
    return cast(CachedCompile, _compile).cache_info()
