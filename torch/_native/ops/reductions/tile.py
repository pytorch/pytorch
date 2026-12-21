# Shared reduction datapath; drivers own launch/cache policy. Tiles map vec
# elements/load across threads_per_row threads/row. Rolled folds share vector-class kernels;
# fixed DAGs preserve order. Reuse avoids prior 3.7x unwidened and 3x alignment losses.

import math
from typing import Any, get_args, Literal, TYPE_CHECKING

import cutlass
import cutlass.cute as cute
from cutlass import const_expr, Int32, Int64, pipeline
from cutlass.cute.nvgpu import cpasync


if TYPE_CHECKING:
    from collections.abc import Callable


WARP = 32
# Wide loads, cp.async, and TMA use the same byte-alignment contract.
TRANSFER_ALIGNMENT = 16

# Static unroll compiles superlinearly past ~1300 operations.
MAX_UNROLL = 512


def vec_size(N: int, itemsize: int) -> int:
    """Elements/load; gcd makes vec divide N and preserves alignment at every chunk."""
    return math.gcd(N, max(1, TRANSFER_ALIGNMENT // itemsize))


def align_bytes(N: int, itemsize: int) -> int:
    """Input alignment declaration; omitting it emits narrow loads and costs 3x."""
    return vec_size(N, itemsize) * itemsize


def _decode_offset(
    linear, divs, strides, npairs, native_div: cutlass.Constexpr = False
):
    # Mixed-radix flat offset with only pair count compiled. Callers pass FastDivmod
    # divisors (native_div=False) only for linear below 2^31; wider linear values need
    # native_div=True.
    rem = linear
    if npairs == 0:
        return cutlass.Int64(0)
    if npairs == 1:
        return cutlass.Int64(rem) * strides[0]
    off = cutlass.Int64(0)
    for j in range(npairs - 1):
        if const_expr(native_div):
            q, r = rem // divs[j], rem % divs[j]
        else:
            q, r = divmod(rem, divs[j])
        off = off + cutlass.Int64(r) * strides[j]
        rem = q
    return off + cutlass.Int64(rem) * strides[npairs - 1]


def _ilog2(n: int) -> int:
    # Both callers pass >= 2; clamping would make n=1 wrong.
    return n.bit_length() - 1


def _trailing_zeros(n: int) -> int:
    return (n & -n).bit_length() - 1


def _off(base, i: int):
    # Keep a static base static (see TileMap.col_base): int + int stays foldable.
    return base + i if isinstance(base, int) else base + Int32(i)


class TileMap:
    """Map row elements to threads and loads; threads_per_row=1 needs no lane merge."""

    def __init__(
        self,
        N: int,
        itemsize: int,
        threads_per_row: int,
        loads: int,
        warp_major: bool = False,
        vec: int | None = None,
        exact: bool | None = None,
    ) -> None:
        # Cross-warp butterflies require a power-of-two warp count or drop partials.
        nw = threads_per_row // WARP
        if threads_per_row != 1 and (threads_per_row % WARP or nw & (nw - 1)):
            raise ValueError(
                f"threads_per_row must be 1 or a power-of-two multiple of {WARP}, got {threads_per_row}"
            )
        unroll = (vec_size(N, itemsize) if vec is None else vec) * loads
        if unroll > MAX_UNROLL:
            raise ValueError(
                f"per-thread unroll {unroll} (vec*loads) exceeds MAX_UNROLL={MAX_UNROLL}; "
                f"compile time scales with it (~1 ms/op, superlinear past ~1300). "
                f"Got N={N} threads_per_row={threads_per_row} loads={loads}."
            )
        self.N = N
        # Fixed DAGs pass an N-independent vec; deriving it from N would change bits.
        # Ragged vector rows pass the load width of their aligned interior.
        self.vec = vec_size(N, itemsize) if vec is None else vec
        self.threads_per_row = threads_per_row
        self.loads = loads
        self.warp_major = warp_major
        self.nw = 1 if threads_per_row == 1 else threads_per_row // WARP
        # Exact full-row tiles need no load predicates; batched tiles are never exact.
        self.exact = (
            (self.vec * self.loads * self.threads_per_row == N)
            if exact is None
            else exact
        )
        # vec must divide N to align every row and chunk; otherwise load by element.
        # Ragged vector rows ignore wide_ok and load their aligned interior vec wide.
        self.wide_ok = N % self.vec == 0

    @property
    def sig(self) -> tuple[Any, ...]:
        return (
            self.N,
            self.vec,
            self.threads_per_row,
            self.loads,
            self.warp_major,
            self.exact,
            self.wide_ok,
        )

    def align_bytes(self, itemsize: int) -> int:
        """Alignment to declare for THIS tile (element width when the wide load is off)."""
        return self.vec * itemsize if self.wide_ok else itemsize

    def strides(self) -> tuple[int, int, int]:
        """(lane, warp, load) strides; warp_major swaps the warp/load assignment."""
        if self.threads_per_row == 1:
            return (0, 0, self.vec)
        wle = WARP * self.vec  # columns one warp covers in one load
        if self.warp_major:
            return (self.vec, wle * self.loads, wle)
        return (self.vec, wle, wle * self.nw)

    def col_base(self, lane, w, l: int, warp_stride=None):
        """First column of load `l`; preserve static ints so the compiler proves alignment."""
        s_lane, s_w, s_l = self.strides()
        if warp_stride is not None:
            # Caller supplies the per-warp stride; 0 means the warp offset is already folded
            # into base_col.
            s_w = warp_stride
        if self.threads_per_row == 1:
            return l * s_l
        return lane * Int32(s_lane) + w * s_w + Int32(const_expr(l * s_l))


@cute.jit
def _rotate(r, shift, rb):
    if const_expr(shift is None):
        return r
    # Compare against rb - shift so r + shift never overflows a 32-bit count.
    wrap = rb - shift
    return r - wrap if r >= wrap else r + shift


@cute.jit
def _load_value(v, acc_dt, round_dt: cutlass.Constexpr):
    # ATen casts the input to a dtype= request's dtype before it reduces.
    if const_expr(round_dt is not None):
        v = round_dt(v)
    return acc_dt(v)


@cute.jit
def fold_decoded(
    trait,
    mX,
    obase,
    rdivs,
    rstrides,
    npairs: cutlass.Constexpr,
    rb,
    threads_per_block: cutlass.Constexpr,
    tidx,
    in_base,
    chunk_base,
    gidx: cutlass.Constexpr = "r",
    native_div: cutlass.Constexpr = False,
    shift=None,
    load_round: cutlass.Constexpr = None,
):
    """Grid-stride one output using mixed-radix addressing.

    Runtime decodes cover arbitrary layouts; threads_per_block threads cooperate and gidx selects
    the index reported to traits. A runtime shift (below rb) folds element (r + shift) % rb
    in place of r. load_round, if set, rounds each element to that type as it loads.
    """
    reduce_fn, acc_dt = trait.reduce, trait.acc
    acc = trait.init()
    n_full = rb // threads_per_block
    base_r = tidx
    for _ in cutlass.range(n_full):
        # Inline offsets to avoid a spurious loop-carried value.
        if const_expr(gidx == "chunk"):
            acc = reduce_fn(
                acc,
                _load_value(
                    mX[
                        obase
                        + _decode_offset(
                            _rotate(base_r, shift, rb),
                            rdivs,
                            rstrides,
                            npairs,
                            native_div,
                        )
                    ],
                    acc_dt,
                    load_round,
                ),
                chunk_base + _rotate(base_r, shift, rb),
                True,
            )
        else:
            acc = reduce_fn(
                acc,
                _load_value(
                    mX[
                        obase
                        + _decode_offset(
                            _rotate(base_r, shift, rb),
                            rdivs,
                            rstrides,
                            npairs,
                            native_div,
                        )
                    ],
                    acc_dt,
                    load_round,
                ),
                _rotate(base_r, shift, rb),
                True,
            )
        base_r = base_r + threads_per_block
    # Invalid lanes read in_base because overhanging chunks may put obase out of range.
    valid = base_r < rb
    off = obase + _decode_offset(
        _rotate(base_r, shift, rb), rdivs, rstrides, npairs, native_div
    )
    off_s = off if valid else in_base
    val = _load_value(mX[off_s], acc_dt, load_round)
    if const_expr(gidx == "chunk"):
        return reduce_fn(acc, val, chunk_base + _rotate(base_r, shift, rb), valid)
    return reduce_fn(acc, val, _rotate(base_r, shift, rb), valid)


# Caps the loads fold_uniform_tree unrolls per thread; each adds a load and its merges.
# On B200 one kernel compiles in 0.24-0.31 s (64 loads: 0.31 s vs 0.25 s for the online
# chain), and a configuration can compile up to 127 kernels (64 tail-free plus 63 tail).
UNIFORM_TREE_MAX_LOADS = 64


def _flag_issue(trait, flag: str, method: str) -> str | None:
    """Why `trait` cannot opt into `method` through its per-class `flag`, or None."""
    from .traits import WelfordOps

    name = type(trait).__name__
    if not getattr(trait, flag, False):
        if isinstance(trait, WelfordOps):
            hint = (
                "the flag is not inherited; a WelfordOps subclass that keeps leaf, combine "
                f"and their helpers must set {flag} = True"
            )
            return f"a trait with {flag}, got {name} ({hint})"
        return f"a trait with {flag}, got {name}"
    if not hasattr(trait, method):
        return f"a trait with {method}, got {name}, which sets {flag} without it"
    return None


def _uniform_tree_issue(
    trait,
    count,
    threads_per_block,
    npairs_red,
    *,
    axis,
    order,
    combine,
    gidx_from,
    flat_tail,
    ragged_chunk,
) -> str | None:
    # The tree indexes one run with Int32 r, which the load cap keeps in range. Its
    # whole loads are unmasked and compiled from count // T, and combine_equal's counts
    # are hard-coded, so a flat_tail or ragged_chunk clamp of rb below them would read
    # past the run and miscount. Masked lanes read obase rather than in_base, which only
    # overhanging chunks need.
    max_count = threads_per_block * UNIFORM_TREE_MAX_LOADS
    if axis != "general" or order != "linear":
        return f"a linear general-axis fold, got {axis=} {order=}"
    if combine:
        return "a fold of inputs, not partials"
    if gidx_from != "r":
        return f"indices from r, got {gidx_from=}"
    issue = _flag_issue(trait, "has_combine_equal", "combine_equal")
    if issue is not None:
        return issue
    if npairs_red != 1:
        return f"one reduced run, got {npairs_red}"
    if flat_tail or ragged_chunk:
        return f"an unclamped run, got {flat_tail=} {ragged_chunk=}"
    if not threads_per_block <= count <= max_count:
        return f"{threads_per_block} to {max_count} values per output for {threads_per_block} threads, got {count}"
    return None


def uniform_tree_ok(trait, count, threads_per_block, npairs_red):
    """Whether TileReduce accepts a general-axis uniform Welford tree of count values per
    output on a block of threads_per_block threads.

    TileReduce also needs a linear-order fold of inputs (not partials) indexed by r over
    an unclamped run (no flat tail or ragged chunk), which ReduceBlock's defaults give,
    and raises itself on a block that is not a power-of-two warp count.
    """
    issue = _uniform_tree_issue(
        trait,
        count,
        threads_per_block,
        npairs_red,
        axis="general",
        order="linear",
        combine=False,
        gidx_from="r",
        flat_tail=False,
        ragged_chunk=False,
    )
    return issue is None


UniformCombineMode = Literal["off", "counts", "weights"]
UNIFORM_COMBINE_MODES = get_args(UniformCombineMode)


def check_uniform_combine_mode(mode: str) -> None:
    modes = UNIFORM_COMBINE_MODES
    if mode not in modes:
        raise ValueError(f"uniform_combine must be one of {modes}, got {mode!r}")


def _uniform_combine_issue(trait, split, mode) -> str | None:
    modes = tuple(m for m in UNIFORM_COMBINE_MODES if m != "off")
    if mode not in modes:
        return f"a mode in {modes}, got {mode!r}"
    issue = _flag_issue(trait, "has_combine_uniform", "combine_uniform")
    if issue is not None:
        return issue
    if mode == "weights" and not hasattr(trait, "uniform_weight"):
        return f"a trait with uniform_weight, got {type(trait).__name__}"
    if trait.acc is not cutlass.Float32:
        return f"an FP32 accumulator, got {trait.acc}"
    if len(split) != 5:
        return f"a split plan, got {split=}"
    nbatch, count, last = split[:3]
    # Equal power-of-two counts keep every index * count exact in fp32.
    if not 0 < nbatch <= 2**24:
        return f"1 to 2**24 partials, got {nbatch}"
    if count != last:
        return f"partials of one count, got {count} and {last}"
    if not 0 < count <= 2**24 or count & (count - 1):
        return f"a power-of-two count up to 2**24, got {count}"
    return None


def uniform_combine_ok(trait, split, mode):
    """Whether combine_uniform can fold a split plan's partials with derived counts.

    Only "counts" and "weights" pass; "weights" also needs uniform_weight.
    """
    return _uniform_combine_issue(trait, split, mode) is None


@cute.jit
def fold_uniform_tree(
    trait,
    mX,
    obase,
    rstrides,
    threads_per_block: cutlass.Constexpr,
    tidx,
    nloads: cutlass.Constexpr,
    tail: cutlass.Constexpr,
    rb,
):
    """Fold each thread's nloads loads as equal-count Welford trees, merging the unequal
    leftover trees with trait.combine, then the masked tail load when `tail`. Only
    nloads and `tail` are compiled: with T = threads_per_block, a tail kernel serves
    every count strictly between nloads * T and (nloads + 1) * T, and an exact multiple
    of T gets its own tail-free kernel."""
    tree = []
    for load in cutlass.range_constexpr(nloads):
        r = tidx + Int32(const_expr(load * threads_per_block))
        off = obase + _decode_offset(r, None, rstrides, 1)
        leaf = trait.leaf(mX[off], r)
        _equal_count_push(tree, leaf, load, trait.combine_equal)
    acc = _linear_reduce(tree, trait.combine)
    if const_expr(tail):
        r = Int32(const_expr(nloads * threads_per_block)) + tidx
        valid = r < rb
        safe = r if valid else Int32(0)
        off = obase + _decode_offset(safe, None, rstrides, 1)
        leaf = trait.leaf(mX[off], safe)
        # Not trait.reduce: tree folds merge leaves via combine, not the online update.
        merged = trait.combine(acc, leaf)
        acc = tuple(
            merged[f] if valid else acc[f] for f in range(const_expr(trait.nfields))
        )
    return acc


# Rounds per partial-fold tree and the accumulators its roots rotate over. Unlike
# fold_cols_rolled's stage-one trees, whose group shrinks with vec to fit 32 registers
# and whose leftover rows fold first, stage two reads one partial per load and folds
# leftovers last, so the two schemes are tuned separately.
_PARTIAL_GROUP = 16
_PARTIAL_ACCS = 4


@cute.jit
def fold_partials_run(
    trait, mIns, obase, rb, threads_per_block: cutlass.Constexpr, tidx, in_base
):
    """Grid-stride one output's partial tuples for stage 2.
    The loop stays dynamic because partial counts reach about 1e5.

    Single-field traits fold each whole group of _PARTIAL_GROUP rounds as a tree whose
    root goes to the next of _PARTIAL_ACCS accumulators in turn, so no serial chain spans
    the run; leftover rounds fold serially into their own accumulator. Runs shorter than
    one group keep the serial fold's bits.
    """
    combine_fn = trait.combine
    fdtypes = trait.fdtypes
    nf = const_expr(trait.nfields)
    acc = trait.init()
    n_full = rb // threads_per_block
    r = tidx
    accs = ()
    if const_expr(nf == 1):
        group, step = const_expr(_PARTIAL_GROUP), const_expr(threads_per_block)
        accs = tuple(trait.init() for _ in range(_PARTIAL_ACCS))
        ngroups = n_full // group
        for _ in cutlass.range(ngroups):
            rr = obase + cutlass.Int64(r)
            leaves = [(fdtypes[0](mIns[0][rr + k * step]),) for k in range(group)]
            root = _inner_tree_reduce(leaves, combine_fn)
            # Rotating the tuple hands each root to the next accumulator.
            accs = accs[1:] + (combine_fn(accs[0], root),)
            r = r + group * step
        n_full = n_full - ngroups * group
    for _ in cutlass.range(n_full):
        rr = obase + cutlass.Int64(r)
        # Bare range unrolls and keeps trait attribute access outside the dynamic loop.
        acc = combine_fn(acc, tuple(fdtypes[f](mIns[f][rr]) for f in range(nf)))
        r = r + threads_per_block
    valid = r < rb
    rr = (obase + cutlass.Int64(r)) if valid else in_base
    part = tuple(fdtypes[f](mIns[f][rr]) for f in range(nf))
    merged = combine_fn(acc, part)
    acc = tuple((merged[f] if valid else acc[f]) for f in range(nf))
    if const_expr(nf == 1):
        acc = _inner_tree_reduce([*accs, acc], combine_fn)
    return acc


@cute.jit
def merge_lanes(
    trait, acc, threads_per_row: cutlass.Constexpr, asc: cutlass.Constexpr = False
):
    """Merge row lanes; `asc` controls numeric association and index ties. No-op at threads_per_row=1."""
    if const_expr(threads_per_row == 1):
        return acc
    from .traits import warp_reduce

    return warp_reduce(trait, acc, threads_per_row, ascending=asc)


def leaf_op(trait):
    # Trait-owned tuple combiners let index and Welford accumulators share tree folds.
    return trait.combine


def identity(trait):
    return trait.init()


def _linear_reduce(vals, op):
    acc = vals[0]
    for i in range(1, len(vals)):
        acc = op(acc, vals[i])
    return acc


def _halving_reduce(vals, op):
    # warp_reduce's decreasing offsets: v[i] += v[i + n / 2], then v[i] += v[i + n / 4], ...
    # A count below a power of two n skips the combines with slots past it. Skipping is
    # exact for slots the caller filled via reduce(init, x); a kept leaf-path -0.0 is
    # restored by the caller's final combine(acc, init) (fold_linear_rolled).
    from .inner_tree_plan import _next_power_of_2
    from .traits import _offsets

    v = list(vals)
    if not 0 < len(v) <= WARP:
        raise ValueError(f"halving takes 1 to {WARP} values, got {len(v)}")
    for half in _offsets(_next_power_of_2(len(v)), ascending=False):
        v = [op(v[i], v[i + half]) if i + half < len(v) else v[i] for i in range(half)]
    return v[0]


def _inner_tree_reduce(vals, op):
    # Stride-doubling tree: v[i] += v[i + stride] for strides 1, 2, 4, ...
    v = list(vals)
    n = len(v)
    stride = 1
    while stride < n:
        i = 0
        while i + stride < n:
            v[i] = op(v[i], v[i + stride])
            i += stride * 2
        stride *= 2
    return v[0]


def _reduce_vec(vals, vec, op):
    return _inner_tree_reduce(vals, op) if vec >= 4 else _linear_reduce(vals, op)


def _streaming_push(tree, val, load: int, max_depth: int, op) -> None:
    # Match ATen: merge trailing_zeros(load + 1), capped at max_depth, with
    # the existing accumulator on the left.
    carry = val
    for _ in range(min(_trailing_zeros(load + 1), max_depth)):
        carry = op(tree.pop(), carry)
    tree.append(carry)


def _equal_count_push(tree, val, load: int, combine_equal_fn) -> None:
    # Like _streaming_push, uncapped, passing each level's per-side count.
    carry = val
    width = 1
    for _ in range(_trailing_zeros(load + 1)):
        carry = combine_equal_fn(tree.pop(), carry, width)
        width *= 2
    tree.append(carry)


def _equal_count_reduce(vals, combine_equal_fn):
    # Folds a power-of-two count of single-count leaf states.
    n = len(vals)
    if n == 0 or n & (n - 1):
        raise ValueError(f"need a power-of-two count of states, got {n}")
    tree: list = []
    for i, val in enumerate(vals):
        _equal_count_push(tree, val, i, combine_equal_fn)
    return tree[0]


@cute.jit
def fold_groups(
    trait,
    frag,
    cols,
    vec: cutlass.Constexpr,
    hi,
    max_depth: cutlass.Constexpr,
    merge_tpr: cutlass.Constexpr,
    merge_per_group: cutlass.Constexpr = True,
    exact: cutlass.Constexpr = False,
    vec_linear: cutlass.Constexpr = False,
):
    """Fold strided or contiguous groups; out-of-row slots add identity to the DAG."""
    op, ident = leaf_op(trait), identity(trait)
    nf = const_expr(trait.nfields)
    tree: list = []
    for i in cutlass.range_constexpr(len(cols)):
        vals = []
        for j in cutlass.range_constexpr(vec):
            # Hoist trait.leaf and select per field: trait access in a dynamic branch
            # leaks the Python object into IR. Unwritten slots are discarded.
            col = _off(cols[i], j)
            x = trait.leaf(frag[j, i], col)
            if const_expr(exact):
                vals.append(x)
            else:
                ok = col < hi
                vals.append(tuple(x[f] if ok else ident[f] for f in range(nf)))
        # Linear vec folding changes ATen's association; retained to price its zero benefit.
        inner = (
            _linear_reduce(vals, op)
            if const_expr(vec_linear)
            else _reduce_vec(vals, vec, op)
        )
        if const_expr(merge_per_group):
            inner = merge_lanes(trait, inner, merge_tpr, asc=True)
        _streaming_push(tree, inner, i, max_depth, op)
    out = tree[0]
    if const_expr(not merge_per_group):
        out = merge_lanes(trait, out, merge_tpr, asc=True)
    return out


@cute.jit
def fold_itree_warp(
    trait,
    frag,
    tm: cutlass.Constexpr,
    max_depth: cutlass.Constexpr,
    lane,
    w,
    base_col=0,
    bound=None,
    warp_stride=None,
    vec_linear: cutlass.Constexpr = False,
):
    """The per-chunk arm: a TileMap's strided groups, one lane butterfly per load."""
    return fold_groups(
        trait,
        frag,
        [tm.col_base(lane, w, l, warp_stride) + base_col for l in range(tm.loads)],
        const_expr(tm.vec),
        Int32(const_expr(tm.N)) if bound is None else bound,
        max_depth,
        const_expr(tm.threads_per_row),
        merge_per_group=True,
        exact=const_expr(tm.exact),
        vec_linear=vec_linear,
    )


# One buffer: smem occupancy matters more than transfer latency.
_ITREE_STAGE_DEPTH = 1

_ROLL_UNROLL = 4
# Per-lane accumulators kept by multi-field traits (16-bit Welford would otherwise hold
# 8 x 3).
_FIELD_ACCS = 4


@cute.jit
def fold_row_rolled(
    trait,
    mX,
    r,
    tm: cutlass.Constexpr,
    lane,
    nchunks,
    nwaves,
    unroll: cutlass.Constexpr = _ROLL_UNROLL,
):
    """Fold row `r` with a runtime loop, clamping and masking tail waves to avoid DSL branches.

    Vector lane i folds into its own accumulator and the accumulators combine linearly,
    shortening each serial chain. That resembles ATen's
    input_vectorized_thread_reduce_impl, but the vector widths, and so the bits, differ.
    Multi-field traits keep at most _FIELD_ACCS.
    """
    reduce_fn, acc_dt = trait.reduce, trait.acc
    vec = const_expr(tm.vec)
    nacc = const_expr(vec if trait.nfields == 1 else min(vec, _FIELD_ACCS))
    accs = tuple(trait.init() for _ in range(nacc))
    threads_per_row = const_expr(tm.threads_per_row)
    gv = cute.flat_divide(mX[Int64(r), None], (vec,))
    frag = cute.make_rmem_tensor(cute.make_layout(vec), mX.element_type)
    for c in cutlass.range(nwaves, unroll=unroll):
        k = c * Int32(threads_per_row) + lane
        ok = k < nchunks
        ks = k if ok else Int32(0)  # clamp so the load is always in range
        cute.autovec_copy(gv[None, ks], frag)
        for j in cutlass.range_constexpr(vec // nacc):
            base = ks * Int32(vec) + Int32(j * nacc)
            accs = tuple(
                reduce_fn(accs[i], acc_dt(frag[j * nacc + i]), base + Int32(i), ok)
                for i in range(nacc)
            )
    return _linear_reduce(accs, trait.combine)


def ragged_vector_width(N: int, itemsize: int, order: str | None, use_tma: bool) -> int:
    """Check a ragged vector row request and return its aligned interior's load width."""
    # The edge folds load rowv[0] for masked lanes, which an empty row does not have.
    if N < 1:
        raise ValueError(f"ragged vectors require nonempty rows, got {N=}")
    if order == "inner_tree":
        raise ValueError("ragged vectors reject the inner-tree order")
    if use_tma:
        raise ValueError("ragged vectors cannot use TMA")
    return TRANSFER_ALIGNMENT // itemsize


@cute.jit
def _fold_aligned_vector(
    reduce_fn,
    acc_dt,
    accs,
    aligned,
    frag,
    base,
    group,
    vec: cutlass.Constexpr,
    nacc: cutlass.Constexpr,
):
    # Fold vector `group` of the row's aligned interior (element `base` onward) into the
    # per-lane accumulators.
    src = cute.make_tensor(aligned + group * Int32(vec), cute.make_layout(vec))
    cute.autovec_copy(src, frag)
    for j in cutlass.range_constexpr(vec // nacc):
        col = base + Int32(j * nacc)
        accs = tuple(
            reduce_fn(accs[i], acc_dt(frag[j * nacc + i]), col + Int32(i), True)
            for i in range(nacc)
        )
    return accs


@cute.jit
def fold_row_aligned(
    trait,
    mX,
    r,
    tm: cutlass.Constexpr,
    lane,
    unroll: cutlass.Constexpr = _ROLL_UNROLL,
):
    """Fold a ragged row with aligned wide interior loads and scalar edges.

    The width and pitch are runtime values, so one kernel per launch class serves every
    ragged row. Requires vec * itemsize == TRANSFER_ALIGNMENT (TileReduce derives vec) and a
    16-byte aligned base, so a row's prefix below matches its pointer's alignment
    (reduce_row_tile checks it). TileReduce and reduce_row_tile also reject empty rows: the
    edge folds load rowv[0] for masked lanes, past the end of an empty row. The interior
    keeps fold_row_rolled's per-lane accumulators; each edge element folds into its lane's
    first accumulator before the interior (lane 0 takes all of them in one-thread rows).
    """
    reduce_fn, acc_dt = trait.reduce, trait.acc
    acc = trait.init()
    n = Int32(mX.shape[1])
    vec = const_expr(tm.vec)
    nacc = const_expr(vec if trait.nfields == 1 else min(vec, _FIELD_ACCS))
    threads_per_row = const_expr(tm.threads_per_row)
    rowv = mX[Int64(r), None]
    aligned = rowv.iterator.align(TRANSFER_ALIGNMENT)
    # `prefix` elements reach `aligned`. It is (-r * pitch) mod vec, the elements before
    # the row's first 16-byte boundary, clamped to n for rows that end before it. Equal rows
    # at different indices can split differently between edges and vectors, fold in a
    # different order and round apart.
    prefix = Int32((-Int64(r) * Int64(mX.stride[0])) & Int64(vec - 1))
    prefix = cutlass.min(prefix, n)
    groups = (n - prefix) // Int32(vec)
    tail = prefix + groups * Int32(vec)
    # Both edges are under vec long. Lane i folds prefix element i and tail element i;
    # one-thread rows fold them all in lane 0. Compare the remaining count: tail + i can
    # pass 2^31 - 1 for N near it.
    if const_expr(1 < threads_per_row < vec):
        raise AssertionError(f"threads_per_row must be 1 or >= vec: {threads_per_row}")
    if const_expr(threads_per_row >= vec):
        prefix_valid = lane < prefix
        prefix_index = lane if prefix_valid else Int32(0)
        acc = reduce_fn(acc, acc_dt(rowv[prefix_index]), prefix_index, prefix_valid)
        tail_valid = lane < n - tail
        safe_tail = tail + lane if tail_valid else Int32(0)
        acc = reduce_fn(acc, acc_dt(rowv[safe_tail]), safe_tail, tail_valid)
    else:
        for i in cutlass.range_constexpr(vec - 1):
            prefix_valid = Int32(i) < prefix
            prefix_index = Int32(i) if prefix_valid else Int32(0)
            acc = reduce_fn(acc, acc_dt(rowv[prefix_index]), prefix_index, prefix_valid)
            tail_valid = Int32(i) < n - tail
            safe_tail = tail + Int32(i) if tail_valid else Int32(0)
            acc = reduce_fn(acc, acc_dt(rowv[safe_tail]), safe_tail, tail_valid)
    accs = (acc,) + tuple(trait.init() for _ in range(nacc - 1))
    frag = cute.make_rmem_tensor(cute.make_layout(vec), mX.element_type)
    # Whole waves load unpredicated. In the last, only lanes with a vector load: a masked
    # load could pass the end of a row with no whole vector, and of the tensor.
    full = groups // Int32(threads_per_row)
    for c in cutlass.range(full, unroll=unroll):
        group = c * Int32(threads_per_row) + lane
        base = prefix + group * Int32(vec)
        accs = _fold_aligned_vector(
            reduce_fn, acc_dt, accs, aligned, frag, base, group, vec, nacc
        )
    group = full * Int32(threads_per_row) + lane
    if group < groups:
        base = prefix + group * Int32(vec)
        accs = _fold_aligned_vector(
            reduce_fn, acc_dt, accs, aligned, frag, base, group, vec, nacc
        )
    return _linear_reduce(accs, trait.combine)


@cute.jit
def fold_linear_rolled(
    trait,
    mX: cute.Tensor,
    r: Int32,
    vec: cutlass.Constexpr,
    nchunks: Int32,
    unroll: cutlass.Constexpr = _ROLL_UNROLL,
    chains: cutlass.Constexpr = WARP,
):
    """Fold row `r` with a runtime chunk loop. Returns an acc tuple. threads_per_row == 1 only.

    Single-field traits fold element e into accumulator e % WARP and combine those like
    warp_reduce: chains of every WARP-th element, then a tree. For rows narrower than
    128 elements that is ATen's association (CUDA) for M >= 16, which covers every M the
    dispatcher routes here. Accumulators past a short row stay at init and combine as
    identities; TileReduce.row_chains drops them for rows of at most 8, 16 or 24
    elements.
    chains < WARP requires at most one full wave (nchunks * vec <= chains), which
    row_chains guarantees: those rows fold at most one element per accumulator, so a
    whole wave takes leaves and the result combines with init once. Their leaves differ
    from reduce(init, x) only in a sum's -0.0, which that combine restores, and in add
    or mul NaN payloads, which the tree's own ops canonicalize (row_chains keeps WARP
    for traits without leaf_is_reduce_init). Multi-field traits keep fold_row_rolled's
    per-lane accumulators. `unroll` applies to multi-field traits only; each
    single-field wave already issues `chains` elements of loads.
    """
    reduce_fn, acc_dt = trait.reduce, trait.acc
    gv = cute.flat_divide(mX[Int64(r), None], (vec,))
    if const_expr(trait.nfields == 1):
        group = const_expr(max(1, chains // vec))  # vectors per wave
        leaf_fn = trait.leaf
        accs = tuple(trait.init() for _ in range(chains))
        gfrag = cute.make_rmem_tensor(cute.make_layout((vec, group)), mX.element_type)
        full = nchunks // Int32(group)
        for g in cutlass.range(full):
            c0 = g * Int32(group)
            for j in cutlass.range_constexpr(group):
                cute.autovec_copy(gv[None, c0 + Int32(j)], gfrag[None, j])
            e0 = c0 * vec
            vals = [acc_dt(gfrag[k % vec, k // vec]) for k in range(chains)]
            if const_expr(chains < WARP):
                accs = tuple(leaf_fn(vals[k], e0 + k) for k in range(chains))
            else:
                accs = tuple(
                    reduce_fn(accs[k], vals[k], e0 + k, True) for k in range(chains)
                )
        # The rem < group tail vectors load independently. rem > 0 implies a vector 0,
        # so tail lanes past the row clamp to it and fold masked.
        last = full * Int32(group)
        rem = nchunks - last
        if rem > Int32(0):
            oks = []
            for j in cutlass.range_constexpr(group - 1):
                ok = Int32(j) < rem
                chunk = last + Int32(j) if ok else Int32(0)
                cute.autovec_copy(gv[None, chunk], gfrag[None, j])
                oks.extend([ok] * vec)
            t0, ntail = last * vec, const_expr((group - 1) * vec)
            tail = tuple(
                reduce_fn(accs[k], acc_dt(gfrag[k % vec, k // vec]), t0 + k, oks[k])
                for k in range(ntail)
            )
            accs = tail + accs[ntail:]
        acc = _halving_reduce(accs, trait.combine)
        if const_expr(chains < WARP):
            acc = trait.combine(acc, trait.init())
        return acc
    nacc = const_expr(min(vec, _FIELD_ACCS))
    accs = tuple(trait.init() for _ in range(nacc))
    frag = cute.make_rmem_tensor(cute.make_layout(vec), mX.element_type)
    for c in cutlass.range(nchunks, unroll=unroll):
        cute.autovec_copy(gv[None, c], frag)
        for j in cutlass.range_constexpr(vec // nacc):
            base = c * Int32(vec) + Int32(j * nacc)
            accs = tuple(
                reduce_fn(accs[i], acc_dt(frag[j * nacc + i]), base + Int32(i), True)
                for i in range(nacc)
            )
    return _linear_reduce(accs, trait.combine)


@cute.jit
def _wide(rowv, base, vec: cutlass.Constexpr, frag_l):
    # Load up to 128 bits; pointer offset permits a dynamic base.
    src = cute.make_tensor(rowv.iterator + base, cute.make_layout(vec))
    cute.autovec_copy(src, frag_l)


@cute.jit
def load(
    mX,
    r,
    tm: cutlass.Constexpr,
    lane,
    w,
    frag,
    base_col=0,
    bound=None,
    warp_stride=None,
):
    """Fill this thread's (vec, loads) fragment.

    Use one wide load when possible; ragged groups use predicated scalar reads.
    """
    hi = Int32(const_expr(tm.N)) if bound is None else bound
    # Exact covers a full row from column 0; bounds and shifted bases require predication.
    whole_row = const_expr(
        tm.exact and bound is None and isinstance(base_col, int) and base_col == 0
    )
    rowv = mX[Int64(r), None]
    for l in cutlass.range_constexpr(tm.loads):
        # Plain addition preserves a static base and promotes a dynamic one.
        base = tm.col_base(lane, w, l, warp_stride) + base_col
        if const_expr(whole_row and tm.wide_ok):
            _wide(rowv, base, tm.vec, frag[None, l])
        elif const_expr(not tm.wide_ok):
            for i in cutlass.range_constexpr(tm.vec):
                # Inline because the DSL rejects binding a dynamic value in a dynamic branch.
                if _off(base, i) < hi:
                    frag[i, l] = rowv[_off(base, i)]
        else:
            # base + vec would wrap Int32 for the last padded vector of N near 2**31.
            if base <= hi - tm.vec:
                _wide(rowv, base, tm.vec, frag[None, l])
            else:
                for i in cutlass.range_constexpr(tm.vec):
                    if _off(base, i) < hi:
                        frag[i, l] = rowv[_off(base, i)]


@cute.jit
def load_decoded(
    mX,
    obase,
    tm: cutlass.Constexpr,
    lane,
    w,
    frag,
    rdivs,
    rstrides,
    npairs: cutlass.Constexpr,
    in_base,
    base_col=0,
    bound=None,
    warp_stride=None,
):
    """Gather logical row elements through a mixed-radix storage mapping."""
    hi = Int32(const_expr(tm.N)) if bound is None else bound
    for l in cutlass.range_constexpr(tm.loads):
        base = tm.col_base(lane, w, l, warp_stride) + base_col
        for i in cutlass.range_constexpr(tm.vec):
            col = _off(base, i)
            valid = col < hi
            logical = col if valid else Int32(0)
            off = obase + _decode_offset(logical, rdivs, rstrides, npairs)
            frag[i, l] = mX[off if valid else in_base]


def make_fragment(mX, tm) -> cute.Tensor:
    return cute.make_rmem_tensor(cute.make_layout((tm.vec, tm.loads)), mX.element_type)


def smem_box_layout(N: int, threads: int) -> cute.Layout:
    """Plain row-major smem for a (threads, N) TMA box.

    TMA's GEMM swizzles do not fix whole-row bank conflicts; fold_smem_rotated does.
    """
    return cute.make_ordered_layout((threads, N), order=(1, 0))


@cute.jit
def fold_smem_rotated(trait, sX, rb, N: cutlass.Constexpr):
    """Fold one staged row per thread, rotating reads by row to avoid 32-way bank conflicts.

    Pass logical columns to the trait; power-of-two N makes rotation a mask. Single-field
    traits sum the reads pairwise; a binary counter keeps log2(N) + 1 roots live. Leaves
    keep a sum's -0.0, so the tree combines with init once, as ATen's 0.0 + x does.
    Multi-field traits fold read c into accumulator c % nacc, as fold_row_rolled does.
    """
    mask = const_expr(N - 1)
    if const_expr(trait.nfields == 1):
        tree: list = []
        for c in cutlass.range_constexpr(N):
            col = (Int32(c) + rb) & Int32(mask)
            leaf = trait.leaf(sX[rb, col], col)
            _streaming_push(tree, leaf, c, N, trait.combine)
        return trait.combine(tree[0], trait.init())
    vec = const_expr(TRANSFER_ALIGNMENT * 8 // sX.element_type.width)
    nacc = const_expr(min(N, vec, _FIELD_ACCS))
    accs = tuple(trait.init() for _ in range(nacc))
    for c in cutlass.range_constexpr(N):
        col = (Int32(c) + rb) & Int32(mask)
        # Rotating the tuple hands each read to the next accumulator; nacc divides N.
        accs = accs[1:] + (trait.reduce(accs[0], trait.acc(sX[rb, col]), col, True),)
    return _linear_reduce(accs, trait.combine)


# Rows per equal-count column tree; 1 disables equal-count trees.
_COL_GROUPS = (1, 4, 8, 16)


@cute.jit
def fold_cols_rolled(
    trait,
    mX,
    col,
    storage_row0,
    index_row0,
    nrows,
    vec: cutlass.Constexpr,
    unroll: cutlass.Constexpr = _ROLL_UNROLL,
    col_group: cutlass.Constexpr = 1,
):
    """Fold rows into vec kept-axis accumulators without lane merging.

    Single-field traits fold the leading nrows % group rows online, then each column's
    remaining rows as in-register trees of `group` rows, so no serial chain spans the
    whole column. col_group > 1 (see _COL_GROUPS) groups any trait that way
    regardless of nfields, as equal-count combine_equal trees of col_group rows; it
    needs vec == 1 and a trait with combine_equal, which TileReduce checks. Each group
    already issues `group` independent loads, so only the online loop unrolls.
    """
    if const_expr(col_group not in _COL_GROUPS):
        raise AssertionError(f"col_group must be one of {_COL_GROUPS}, got {col_group}")
    reduce_fn, acc_dt = trait.reduce, trait.acc
    accs = tuple(trait.init() for _ in range(vec))
    frag = cute.make_rmem_tensor(cute.make_layout(vec), mX.element_type)
    # A group stages vec columns x group rows in registers, at most 32 elements while
    # vec <= 32.
    group = const_expr(col_group if col_group > 1 else min(16, max(1, 32 // vec)))
    grouped = const_expr(trait.nfields == 1 or col_group > 1)
    online = nrows
    if const_expr(grouped):
        online = nrows % Int32(group)
    for r in cutlass.range(online, unroll=unroll):
        storage_row = storage_row0 + Int32(r)
        index_row = index_row0 + Int32(r)
        cute.autovec_copy(
            cute.flat_divide(mX[Int64(storage_row), None], (vec,))[None, col],
            frag,
        )
        # Plain range unrolls constexpr vec; the DSL does not preprocess comprehensions.
        accs = tuple(
            reduce_fn(accs[i], acc_dt(frag[i]), index_row, True) for i in range(vec)
        )
    if const_expr(grouped):
        leaf_fn, combine_fn = trait.leaf, trait.combine
        equal_fn = trait.combine_equal if const_expr(col_group > 1) else None
        gfrag = cute.make_rmem_tensor(cute.make_layout((vec, group)), mX.element_type)
        ngroups = (nrows - online) // Int32(group)
        for g in cutlass.range(ngroups):
            row0 = online + g * Int32(group)
            srow0 = storage_row0 + row0
            irow0 = index_row0 + row0
            for j in cutlass.range_constexpr(group):
                row = cute.flat_divide(mX[Int64(srow0 + Int32(j)), None], (vec,))
                cute.autovec_copy(row[None, col], gfrag[None, j])
            idx = [irow0 + Int32(k) for k in range(group)]
            leaves = [
                [leaf_fn(acc_dt(gfrag[i, k]), idx[k]) for k in range(group)]
                for i in range(vec)
            ]
            if const_expr(col_group > 1):
                roots = [_equal_count_reduce(lv, equal_fn) for lv in leaves]
            else:
                roots = [_inner_tree_reduce(lv, combine_fn) for lv in leaves]
            accs = tuple(combine_fn(accs[i], roots[i]) for i in range(vec))
    return accs


def _col_group_issue(trait, axis, combine, vec) -> str | None:
    if axis != "col":
        return f"the col axis, got {axis=}"
    if combine:
        return "a fold of inputs, not partials"
    if vec != 1:
        return f"vec=1, got {vec=}"
    return _flag_issue(trait, "has_combine_equal", "combine_equal")


class TileReduce:
    """Reduction kernel parameterized by reduced axis.

    Row uses threads_per_row threads per contiguous row and merges lanes. Column gives each thread
    vec adjacent outputs and splits strided rows on grid y. Only folding is axis-specific;
    dead-thread handling, projection, and nslots-by-nouts stores are shared.
    """

    def __init__(
        self,
        trait,
        dtype,
        axis,
        N,
        threads_per_row=1,
        threads_per_block=128,
        nouts=1,
        final=True,
        unroll=_ROLL_UNROLL,
        vec: int | None = None,
        use_tma=False,
        combine=False,
        batched_col=False,
        pc=True,
        npairs_red=0,
        npairs_kept=0,
        wide_count=False,
        wide_output=False,
        gidx_from="r",
        flat_tail=False,
        ragged_chunk=False,
        order="linear",
        # Duck-typed because its driver-owned type would invert the dependency.
        itree: Any = None,
        ragged_vector=False,
        # Values per output for the general-axis uniform Welford tree; None disables it.
        # Whole loads are unmasked, so with T = threads_per_block and loads = count // T
        # the runtime chunk count must fall in the same bucket: strictly between
        # loads * T and (loads + 1) * T with a tail, exactly loads * T without one.
        # ReduceBlock keeps the two consistent.
        uniform_tree_count: int | None = None,
        # Rows per equal-count Welford tree in scalar column folds, after each block's
        # leading cnt % col_group rows fold online; 1 disables it.
        col_group: int = 1,
        # Rotate each ragged chunk's fold by its chunk index (see the general kernel).
        rotate_chunks: bool = False,
        # General axis only: round each loaded element to load_round (a CuTe float type)
        # before it reaches the trait.
        load_round: Any = None,
        # General axis only: store final outputs through npairs_out (extent, stride)
        # pairs that follow the kept pairs in the kept decode lists; 0 stores densely.
        npairs_out: int = 0,
    ) -> None:
        if axis not in ("row", "col", "general"):
            raise ValueError(f"axis must be 'row', 'col' or 'general', got {axis!r}")
        if order not in ("linear", "inner_tree"):
            raise ValueError(f"order must be 'linear' or 'inner_tree', got {order!r}")
        if uniform_tree_count is not None:
            issue = _uniform_tree_issue(
                trait,
                uniform_tree_count,
                threads_per_block,
                npairs_red,
                axis=axis,
                order=order,
                combine=combine,
                gidx_from=gidx_from,
                flat_tail=flat_tail,
                ragged_chunk=ragged_chunk,
            )
            if issue is not None:
                raise ValueError(f"the uniform Welford tree needs {issue}")
        if rotate_chunks and not ragged_chunk:
            raise ValueError("rotate_chunks needs ragged_chunk")
        # Only the linear general-axis fold rounds loads and decodes strided outputs.
        direct = axis == "general" and order == "linear"
        if load_round is not None and (not direct or combine or uniform_tree_count):
            raise ValueError("load_round needs a direct general-axis fold")
        if npairs_out and (
            not direct or not final or flat_tail or ragged_chunk or wide_output
        ):
            raise ValueError("strided outputs need a final general-axis store")
        if axis == "col" and vec is None:
            # Column vec cannot be inferred from load width.
            raise ValueError("the col axis needs an explicit vec")
        if col_group not in _COL_GROUPS:
            raise ValueError(f"col_group must be one of {_COL_GROUPS}, got {col_group}")
        if col_group > 1:
            issue = _col_group_issue(trait, axis, combine, vec)
            if issue is not None:
                raise ValueError(f"column groups need {issue}")
        itemsize = dtype.width // 8 if dtype is not None else 0
        ragged_vec = None
        if ragged_vector:
            if axis != "row":
                raise ValueError(f"ragged vectors require the row axis, got {axis!r}")
            # fold_row_aligned also needs a 16-byte aligned base (at any pitch), which
            # only the driver (reduce_row_tile) can check.
            ragged_vec = ragged_vector_width(N, itemsize, order, use_tma)
            if combine:
                raise ValueError("ragged vectors cannot combine partials")
        if order == "inner_tree":
            if axis not in ("row", "general") or itree is None:
                raise ValueError(
                    "the inner-tree order needs a row or general axis and a plan"
                )
            wide = wide_count or wide_output
            if axis == "general" and (
                combine
                or flat_tail
                or ragged_chunk
                or gidx_from != "r"
                or wide
                or itree.stage_e
            ):
                raise ValueError(
                    "the general-axis inner-tree order takes only plain 32-bit decoded rows: "
                    f"{combine=} {flat_tail=} {ragged_chunk=} {gidx_from=} {wide=} "
                    f"stage_e={itree.stage_e}"
                )
            mode = itree.uniform_combine
            check_uniform_combine_mode(mode)
            uniform = mode != "off"
            # _uniform_combine_issue checks the split's length before it is unpacked.
            if uniform:
                issue = _uniform_combine_issue(trait, itree.split, mode)
                if issue is not None:
                    raise ValueError(f"uniform_combine={mode!r} needs {issue}")
            # A split plan carries its combine's mode: stage 1 skips the derived count.
            staged = itree.shape == "combine" and itree.combine_tile
            if uniform and not (staged or itree.shape == "split"):
                raise ValueError(
                    f"uniform_combine={mode!r} needs a staged combine plan or its split, got {itree.shape=} {itree.combine_tile=}"
                )
            # The plan maps wpr chunks to wpr // kchunk warps and rows_per_block rows.
            threads_per_row = WARP * (itree.wpr // itree.kchunk) if itree.wpr else 1
            if itree.stage_e:
                threads_per_row = WARP
            threads_per_block = threads_per_row * itree.rows_per_block
            if staged and threads_per_block > WARP:
                # Partial and weight staging index the block's rows by lane.
                raise ValueError(
                    f"staged combine plans require at most {WARP} threads per block, got {threads_per_block}"
                )
            tile_n, group = itree.combine_tile, WARP * itree.combine_grp
            if staged and (tile_n % group or itree.split[0] % tile_n):
                # Partial copies and weight rows fill whole tiles a copy group at a time.
                raise ValueError(
                    f"staged combine tiles must be multiples of {group} partials dividing {itree.split[0]}, got itree.combine_tile={tile_n}"
                )
            if staged:
                # The async transpose needs every lane even for a short row group.
                threads_per_block = max(WARP, threads_per_block)
        if axis == "general" and order == "linear":
            # Every block thread folds one output, equivalent to row threads_per_row=threads_per_block.
            threads_per_row = threads_per_block
            nwg = threads_per_block // WARP
            if threads_per_block % WARP or nwg & (nwg - 1):
                # Non-power-of-two warp counts omit partials in _block_merge, measuring
                # 12-62% low; caller-set block requires validation here.
                raise ValueError(
                    f"a general-axis block must be a power-of-two warp count, got {threads_per_block=}"
                )
        nwpr = threads_per_row // WARP
        if (
            axis == "row"
            and threads_per_row != 1
            and (
                threads_per_row % WARP
                or threads_per_row > threads_per_block
                or threads_per_block % threads_per_row
                or nwpr & (nwpr - 1)
            )
        ):
            raise ValueError(
                f"threads_per_row must be 1 or a power-of-two multiple of {WARP} dividing threads_per_block: {threads_per_row=} {threads_per_block=}"
            )
        if use_tma and (axis != "row" or threads_per_row != 1):
            raise ValueError(
                f"TMA stages whole rows: needs row at threads_per_row 1, {axis=} {threads_per_row=}"
            )
        if use_tma and (N < 1 or N & (N - 1)):
            # TMA boxes need a nonzero width, and fold_smem_rotated's rotation mask
            # duplicates and skips columns unless N is a power of two; caller-set
            # use_tma can bypass tma_ok.
            raise ValueError(f"TMA staging needs a nonempty power-of-two row, got {N=}")
        self.trait = trait
        self.dtype = dtype
        self.axis = axis
        self.N = N
        self.threads_per_row = threads_per_row
        self.threads_per_block = threads_per_block
        self.nouts = nouts
        self.final = final
        derived_count = (
            order == "inner_tree"
            and itree.shape == "split"
            and itree.uniform_combine != "off"
        )
        self.partial_fields = trait.nfields - derived_count
        self.unroll = unroll
        self.ragged_vector = ragged_vector
        # The count compiles as whole loads and whether a tail remains.
        tree_count = uniform_tree_count or 0
        self.uniform_tree_loads, tail = divmod(tree_count, threads_per_block)
        self.uniform_tree_tail = bool(tail)
        self.col_group = col_group
        # Grouped column folds run their online prefix at unroll 1, so plans that differ
        # only in unroll share a kernel; fold_cols_rolled itself honors any unroll.
        # cache_sig keys only col_unroll because _col_group_issue limits col_group > 1
        # to column inputs, not partials.
        self.col_unroll = 1 if col_group > 1 else unroll
        self.use_tma = use_tma
        self.combine = combine
        self.batched_col = batched_col
        self.pc = pc  # partial layout: (P, C) when True, else (C, P)
        # Compile-time fold_decoded policy.
        self.npairs_red = npairs_red
        self.npairs_kept = npairs_kept
        self.wide_count = wide_count
        self.wide_output = wide_output
        self.gidx_from = gidx_from
        self.flat_tail = flat_tail
        self.ragged_chunk = ragged_chunk
        self.rotate_chunks = rotate_chunks
        self.load_round = load_round
        self.npairs_out = npairs_out
        self.order = order
        self.itree = itree
        # Runtime row folds map one load; TMA declares static staged depth. Column and
        # general axes choose no tile.
        self.tm = (
            TileMap(
                N,
                itemsize,
                threads_per_row,
                N // vec_size(N, itemsize) if use_tma else 1,
                vec=ragged_vec,
            )
            if axis == "row" and order == "linear"
            else None
        )
        if order == "inner_tree":
            self.vec = itree.vec
        elif axis == "row":
            self.vec = self.tilemap.vec
        elif axis == "general":
            # Arbitrary strides offer no vector width.
            self.vec = 1
        else:
            self.vec = vec
        # Columns keep vec slots; merged row and general axes keep one.
        self.nslots = self.vec if axis == "col" else 1
        self.rows_per_block = (
            itree.rows_per_block
            if order == "inner_tree" and itree.shape == "combine" and itree.combine_tile
            else threads_per_block // threads_per_row
        )
        self.warps_per_row = (
            threads_per_row // WARP
        )  # 0 at threads_per_row == 1: nothing to merge
        # fold_linear_rolled's single-field accumulators. For rows no wider than 8, 16
        # or 24, the top ones of WARP only combine identities into the rest, which every
        # single-field trait returns bitwise (a sum leaf 0.0 + y is never -0.0), so
        # fewer keep the bits. Narrow rows then fold leaves, not reduce(init, x), so
        # only traits that promise leaf_is_reduce_init opt in. NormOps(2) cannot, as its
        # leaf rounds the square on its own; other p, even p = 1 whose |x| leaf would
        # qualify, are unmeasured and do not opt in. An abs-extremum leaf can carry
        # another NaN payload than max(0.0, |x|).
        narrow = (
            axis == "row"
            and order == "linear"
            and threads_per_row == 1
            and not (use_tma or ragged_vector)
            and trait.nfields == 1
            and getattr(trait, "leaf_is_reduce_init", False)
        )
        self.row_chains = next((n for n in (8, 16, 24) if narrow and N <= n), WARP)
        self.tiler = (threads_per_block, N)  # TMA box: threads_per_block whole rows

    @property
    def tilemap(self) -> TileMap:
        # Only linear row folds own one tile; inner-tree plans own one per batch.
        if self.tm is None:
            raise AssertionError(f"no tile on the {self.axis} axis")
        return self.tm

    @property
    def cache_sig(self) -> tuple[Any, ...]:
        # TMA (static box) keys N, the uniform tree its whole-load count and a tail flag,
        # and fixed DAGs their N; ragged rows take a runtime width and other paths share a
        # vector class, except that row_chains splits a one-thread single-field class
        # into up to four plans.
        return (
            self.axis,
            self.vec,
            self.threads_per_row,
            self.threads_per_block,
            self.nouts,
            self.final,
            self.col_unroll,
            self.use_tma,
            self.combine,
            self.batched_col,
            self.pc,
            # Field dtypes, not just their count: trait_key need not fix the accumulator.
            self.trait.fdtypes,
            self.row_chains,
            self.N if self.use_tma else 0,
            self.npairs_red,
            self.npairs_kept,
            self.wide_count,
            self.wide_output,
            self.gidx_from,
            self.flat_tail,
            self.ragged_chunk,
            self.ragged_vector,
            self.uniform_tree_loads,
            self.uniform_tree_tail,
            self.col_group,
            self.order,
            self.rotate_chunks,
            self.load_round,
            self.npairs_out,
            # Fixed DAGs key on N, requiring one kernel per shape instead of per vec class.
            self.itree.sig if self.itree is not None else None,
        )

    @cute.jit
    def _fold_tma(self, mX, tma_atom, bx, tx):
        # Transfer whole rows to smem once, then fold with rotated reads.
        smem = cutlass.utils.SmemAllocator()
        sX = smem.allocate_tensor(
            self.dtype,
            smem_box_layout(self.N, self.threads_per_block),
            byte_alignment=TRANSFER_ALIGNMENT,
        )
        mbar = smem.allocate_array(cutlass.Int64, num_elems=2)
        gX = cute.local_tile(mX, self.tiler, (cutlass.Int64(bx), 0))
        pipe = pipeline.PipelineTmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, const_expr(self.threads_per_block)
            ),
            tx_count=const_expr(cute.size(self.tiler) * self.dtype.width // 8),
            barrier_storage=mbar,
        )
        pstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        cstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        tSsX, tSgX = cpasync.tma_partition(
            tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 2),
            cute.group_modes(gX, 0, 2),
        )
        # All of warp 0 must enter: the pipeline signals on lane 0 and synchronizes the warp.
        # One producer thread deadlocks. Rows past M are zero-filled and discarded.
        if cute.arch.warp_idx() == 0:
            pipe.producer_acquire(pstate)
            cute.copy(
                tma_atom, tSgX, tSsX, tma_bar_ptr=pipe.producer_get_barrier(pstate)
            )
            pipe.producer_commit(pstate)
        pipe.consumer_wait(cstate)
        acc = fold_smem_rotated(self.trait, sX, tx, const_expr(self.N))
        pipe.consumer_release(cstate)
        return acc

    @cute.jit
    def _block_merge(self, acc):
        # Merge one output's warps through smem; one warp is a no-op.
        if const_expr(self.warps_per_row <= 1):
            return acc
        from .traits import block_reduce

        trait = self.trait
        smem = cutlass.utils.SmemAllocator()
        bufs = [
            smem.allocate_tensor(
                trait.fdtypes[f],
                cute.make_layout(self.rows_per_block * self.warps_per_row),
                byte_alignment=8,
            )
            for f in range(trait.nfields)
        ]
        return block_reduce(
            trait,
            acc,
            bufs,
            const_expr(self.warps_per_row),
            const_expr(self.rows_per_block),
        )

    @cute.jit
    def _fold_itree(
        self,
        mX,
        r,
        lane_w,
        warp_id,
        row_in_block,
        batch_idx=None,
        obase=None,
        rdivs=None,
        rstrides=None,
        in_base=None,
    ):
        """Fold static batch fragments by streaming tree, then batches linearly.

        Per-warp results meet in smem via ascending butterfly. Split selects one runtime
        batch per block; all other batch structure is compiled into the DAG.
        """
        trait = self.trait
        it = self.itree
        nf = const_expr(trait.nfields)
        op, ident = leaf_op(trait), identity(trait)
        warp_writes = []  # empty when one warp covers the row: nothing to stage
        if const_expr(it.wpr // max(it.kchunk, 1) > 1):
            # Stage each field separately because their dtypes may differ.
            smem = cutlass.utils.SmemAllocator()
            warp_writes = [
                smem.allocate_tensor(
                    trait.fdtypes[f],
                    cute.make_layout(
                        const_expr((it.wpr // it.kchunk) * it.rows_per_block)
                    ),
                    byte_alignment=8,
                )
                for f in range(nf)
            ]
        # Only looped seeds with identity, matching upstream signed-zero behavior.
        final = None
        kc = const_expr(it.kchunk)  # ADJACENT CHUNKS this thread group folds
        groups = const_expr(it.wpr // it.kchunk) if it.wpr else 0
        for b in cutlass.range_constexpr(len(it.tms)):
            tm = it.tms[b]
            # Load every chunk first; folding each immediately leaves one load in flight.
            frags, bases, bounds, wstrides = [], [], [], []
            for c in cutlass.range_constexpr(kc):
                cid = warp_id * Int32(kc) + Int32(c) if const_expr(kc > 1) else warp_id
                if const_expr(it.shape == "split"):
                    nbatch, bte, last, ch_full, ch_last = it.split
                    is_last = batch_idx == Int32(nbatch - 1)
                    rem = Int32(last) if is_last else Int32(bte)
                    chunk = Int32(ch_last) if is_last else Int32(ch_full)
                    warp_off = cid * chunk
                    warp_off = rem if warp_off > rem else warp_off  # noqa: FURB136 -- no min
                    base = batch_idx * Int32(bte) + warp_off
                    tail = rem - warp_off
                    # Bound each chunk so a short one cannot consume the next; this matches
                    # ATen zeroing whole loads beyond its share.
                    bound = base + (chunk if chunk < tail else tail)  # noqa: FURB136 -- no min
                    wstride = Int32(0)  # the chunk offset is already in `base`
                elif const_expr(kc > 1):
                    # Fold the chunk offset into the base so one tile serves every chunk.
                    base = Int32(const_expr(it.batches[b][0])) + cid * Int32(
                        const_expr(tm.loads * WARP * tm.vec)
                    )
                    bound, wstride = None, Int32(0)
                else:
                    base = const_expr(it.batches[b][0])
                    bound, wstride = None, None
                frag = make_fragment(mX, tm)
                if const_expr(self.axis == "general"):
                    load_decoded(
                        mX,
                        obase,
                        tm,
                        lane_w,
                        cid,
                        frag,
                        rdivs,
                        rstrides,
                        const_expr(self.npairs_red),
                        in_base,
                        base,
                        bound,
                        wstride,
                    )
                else:
                    load(mX, r, tm, lane_w, cid, frag, base, bound, wstride)
                frags.append(frag)
                bases.append(base)
                bounds.append(bound)
                wstrides.append(wstride)
            # Fold each chunk, then its adjacent chunks as the cross-chunk tree would.
            # This replaces shuffles without changing the DAG or load coalescing.
            accs = [
                fold_itree_warp(
                    trait,
                    frags[c],
                    tm,
                    const_expr(it.depth),
                    lane_w,
                    warp_id * Int32(kc) + Int32(c) if const_expr(kc > 1) else warp_id,
                    bases[c],
                    bounds[c],
                    wstrides[c],
                    const_expr(it.vec_linear),
                )
                for c in range(kc)
            ]
            warp_acc = _inner_tree_reduce(accs, op)
            if const_expr(groups > 1):
                slot = row_in_block * Int32(groups)
                if lane_w == Int32(0):
                    for f in cutlass.range_constexpr(nf):
                        warp_writes[f][slot + warp_id] = warp_acc[f]
                cute.arch.barrier()
                # Clamp inactive lanes because the buffer may hold fewer than 32 entries.
                live = lane_w < Int32(groups)
                idx = slot + (lane_w if live else Int32(0))
                got = tuple(warp_writes[f][idx] for f in range(nf))
                merged = tuple(got[f] if live else ident[f] for f in range(nf))
                warp_acc = merge_lanes(
                    trait, merged, const_expr(tm.threads_per_row), asc=True
                )
                if const_expr(b + 1 < len(it.tms)):
                    cute.arch.barrier()
            if const_expr(it.shape == "looped" and b == 0):
                final = op(ident, warp_acc)
            elif const_expr(b == 0):
                final = warp_acc
            else:
                final = op(final, warp_acc)
        return final

    @cute.jit
    def _fold_itree_smem(self, mX, r, lane, row_in_block, batch_idx=None):
        """Stage coalesced tiles in smem for contiguous per-lane folds and one butterfly each.

        One buffer keeps smem fixed; refill follows folding to avoid a large-M write-after-read
        race. Padding each lane by vec separates bank groups. The DAG is unchanged.
        """
        trait = self.trait
        it = self.itree
        # fold_groups owns leaf/mask/tree work; this body carries tiles and seeds identity.
        op, ident = leaf_op(trait), identity(trait)
        Es = const_expr(it.stage_e)  # columns per lane per tile
        vec = const_expr(it.vec)
        span = const_expr(it.batches[0][2] * it.wpr * WARP * it.vec)
        wle = const_expr(WARP * vec)
        tile_cols = const_expr(Es * WARP)
        ntiles = const_expr(span // tile_cols)
        pitch = const_expr(Es + vec)
        stride = const_expr(pitch * WARP)  # one row buffer
        depth = const_expr(min(_ITREE_STAGE_DEPTH, ntiles))
        smem = cutlass.utils.SmemAllocator()
        sX = smem.allocate_tensor(
            self.dtype,
            cute.make_layout(const_expr(stride * depth * it.rows_per_block)),
            byte_alignment=TRANSFER_ALIGNMENT,
        )
        base = row_in_block * Int32(const_expr(stride * depth))
        rowv = mX[Int64(r), None]
        hi = Int32(const_expr(it.batches[0][1]))  # this batch's real column count
        gv = cute.flat_divide(rowv, (vec,))
        group_base = (
            batch_idx * Int32(const_expr(it.split[1] // it.vec))
            if const_expr(it.shape == "split")
            else Int32(0)
        )
        batch_base = group_base * Int32(vec)
        sv = cute.flat_divide(sX, (vec,))
        g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(),
            mX.element_type,
            num_bits_per_copy=const_expr(vec * mX.element_type.width),
        )
        runfrag = cute.make_rmem_tensor(
            cute.make_layout((vec, const_expr(Es // vec))), mX.element_type
        )

        # cp.async bypasses registers and needs aligned source and destination; flat_divide
        # preserves the wrap's static 16-byte alignment.
        for pre in cutlass.range_constexpr(depth):
            for i in cutlass.range_constexpr(tile_cols // wle):
                off = const_expr(pre * tile_cols + i * wle)
                col = Int32(const_expr(off)) + lane * Int32(vec)
                k = Int32(const_expr(off // vec)) + lane
                ks = group_base + (
                    k if col + Int32(vec) <= hi else Int32(0)
                )  # clamp a short batch
                local = Int32(const_expr(i * wle)) + lane * Int32(vec)
                dst = (
                    base
                    + Int32(const_expr((pre % depth) * stride))
                    + (local // Int32(Es)) * Int32(pitch)
                    + local % Int32(Es)
                )
                cute.copy(g2s, gv[None, ks], sv[None, dst // Int32(vec)])
            cute.arch.cp_async_commit_group()

        tree: list = []
        for t in cutlass.range_constexpr(ntiles):
            # Wait for this tile.
            cute.arch.cp_async_wait_group(const_expr(min(depth - 1, ntiles - 1 - t)))
            cute.arch.sync_warp()

            # Fold each lane's contiguous run, then one butterfly.
            run = base + Int32(const_expr((t % depth) * stride)) + lane * Int32(pitch)
            # Index-bearing traits need row-relative indices, including the split batch.
            col0 = batch_base + Int32(const_expr(t * tile_cols)) + lane * Int32(Es)
            # Materialize the run for fold_groups, merging lanes only at the end.
            for i in cutlass.range_constexpr(Es // vec):
                cute.autovec_copy(
                    cute.make_tensor(
                        sX.iterator + run + Int32(const_expr(i * vec)),
                        cute.make_layout(vec),
                    ),
                    runfrag[None, i],
                )
            _streaming_push(
                tree,
                fold_groups(
                    trait,
                    runfrag,
                    [col0 + Int32(const_expr(i * vec)) for i in range(Es // vec)],
                    vec,
                    batch_base + hi,
                    const_expr(_ilog2(Es // vec)),
                    WARP,
                    merge_per_group=False,
                ),
                t,
                const_expr(_ilog2(max(ntiles, 2))),
                op,
            )
            if const_expr(t + depth < ntiles):
                # Refill only after folding; earlier issue races the read once M is large.
                cute.arch.sync_warp()
                nxt = const_expr(t + depth)
                for i in cutlass.range_constexpr(tile_cols // wle):
                    off = const_expr(nxt * tile_cols + i * wle)
                    col = Int32(const_expr(off)) + lane * Int32(vec)
                    k = Int32(const_expr(off // vec)) + lane
                    ks = group_base + (k if col + Int32(vec) <= hi else Int32(0))
                    local = Int32(const_expr(i * wle)) + lane * Int32(vec)
                    dst = (
                        base
                        + Int32(const_expr((nxt % depth) * stride))
                        + (local // Int32(Es)) * Int32(pitch)
                        + local % Int32(Es)
                    )
                    cute.copy(g2s, gv[None, ks], sv[None, dst // Int32(vec)])
                cute.arch.cp_async_commit_group()
        # Looped seeds identity; split merges it last, like the unstaged lane butterfly.
        split = const_expr(it.shape == "split")
        return op(tree[0], ident) if split else op(ident, tree[0])

    @cute.jit
    def _fold_itree_rowstage(self, mX, tx, bx, r_in_block, lane_w, warp_id, batch_idx):
        """Coalesce a block's adjacent rows through shared memory before the same fold."""
        it = self.itree
        N = const_expr(self.N)
        rpb = const_expr(it.rows_per_block)
        vec = const_expr(it.vec)
        cols = const_expr(N // vec)  # vec groups per row
        ngroups = const_expr(rpb * cols)
        smem = cutlass.utils.SmemAllocator()
        # ROW-MAJOR, spelled out: cute's default for a shape tuple is column-major, which staged the
        # tile transposed and returned plausible wrong numbers.
        sX = smem.allocate_tensor(
            self.dtype,
            cute.make_layout((rpb, N), stride=(N, 1)),
            byte_alignment=TRANSFER_ALIGNMENT,
        )
        # The tile as ONE flat run of vec groups: consecutive counters are consecutive addresses, so
        # a warp covers 32*vec contiguous elements even though a row is narrower than that.
        row0 = Int32(bx) * Int32(const_expr(rpb))
        sv = cute.flat_divide(
            cute.make_tensor(sX.iterator, cute.make_layout(const_expr(rpb * N))), (vec,)
        )
        g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(),
            mX.element_type,
            num_bits_per_copy=const_expr(vec * mX.element_type.width),
        )
        # A short LAST block's surplus groups clamp onto group 0 rather than branching; the rows
        # they would have filled belong to threads whose store is guarded anyway. Compare rows,
        # not groups: live rows * cols overflows Int32 once M approaches 2^31 / cols.
        live_rows = Int32(mX.shape[0]) - row0
        for i in cutlass.range_constexpr(
            -(-ngroups // const_expr(self.threads_per_block))
        ):
            g = Int32(const_expr(i * self.threads_per_block)) + tx
            ok = (g // Int32(const_expr(cols)) < live_rows) & (
                g < Int32(const_expr(ngroups))
            )
            gs = g if ok else Int32(0)
            # Per ROW, not off a flat pointer: cp.async needs a statically transfer-aligned source,
            # and a raw `iterator + offset` carries no alignment while a flat_divide of a row does.
            gvr = cute.flat_divide(
                mX[Int64(row0 + gs // Int32(const_expr(cols))), None], (vec,)
            )
            cute.copy(g2s, gvr[None, gs % Int32(const_expr(cols))], sv[None, gs])
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        return self._fold_itree(sX, r_in_block, lane_w, warp_id, r_in_block, batch_idx)

    @cute.jit
    def _combine_itree_partial(self, a, b, index):
        if const_expr(self.itree.uniform_combine != "off"):
            return self.trait.combine_uniform(
                a,
                b,
                index,
                const_expr(self.itree.split[1]),
                b[-1] if const_expr(self.itree.uniform_combine == "weights") else None,
            )
        return self.trait.combine(a, b)

    @cute.jit
    def _stage_combine_weights(self, sw, base, lane):
        """Write the weights of the tile of partials from index `base` into sw."""
        count = const_expr(self.itree.split[1])
        for i in cutlass.range_constexpr(self.itree.combine_tile // WARP):
            # Consecutive lanes write consecutive words, avoiding bank conflicts.
            k = Int32(const_expr(i * WARP)) + lane
            sw[k] = self.trait.uniform_weight(base + k, count)

    @cute.jit
    def _fold_itree_combine_async(self, mIns, row, lane, blk):
        """Coalesce split partials through shared memory without changing fold order."""
        combine_fn, fdtypes = self._combine_itree_partial, self.trait.fdtypes
        nf = const_expr(self.trait.nfields)
        nbatch = const_expr(self.itree.split[0])
        grp = const_expr(self.itree.combine_grp)
        rpb = const_expr(self.itree.rows_per_block)
        tile_n = const_expr(self.itree.combine_tile)  # partials per row per tile
        unroll = const_expr(self.itree.combine_unroll)
        mode = self.itree.uniform_combine
        count = const_expr(self.itree.split[1] if mode != "off" else 0)
        # Derived counts are not staged; weights depend only on the partial index, so one row of
        # them serves the whole block in the count field's slot.
        weights = const_expr(mode == "weights")
        ncopy = const_expr(nf - 1 if count else nf)  # fields copied from global
        mult = const_expr(tile_n // (WARP * grp))  # cp.async per lane per row
        ntiles = const_expr(nbatch // tile_n)
        # Pad each row's run by `grp` so a lane's run stays transfer-aligned while the runs start in
        # distinct bank groups -- the layout _fold_itree_smem uses.
        pitch = const_expr(tile_n + grp)
        smem = cutlass.utils.SmemAllocator()
        sbuf = [
            smem.allocate_tensor(
                fdtypes[f],
                cute.make_layout(const_expr(rpb * pitch)),
                byte_alignment=TRANSFER_ALIGNMENT,
            )
            for f in range(ncopy)
        ]
        if const_expr(weights):
            sbuf.append(
                smem.allocate_tensor(
                    fdtypes[ncopy],
                    cute.make_layout(tile_n),
                    byte_alignment=TRANSFER_ALIGNMENT,
                )
            )
        g2s = [
            cute.make_copy_atom(
                cpasync.CopyG2SOp(),
                fdtypes[f],
                num_bits_per_copy=const_expr(grp * fdtypes[f].width),
            )
            for f in range(ncopy)
        ]
        gv = [cute.flat_divide(mIns[f], (grp,)) for f in range(ncopy)]
        sv = [cute.flat_divide(sbuf[f], (grp,)) for f in range(ncopy)]
        nrows = mIns[0].shape[0] // Int32(const_expr(nbatch))
        row0 = Int32(blk) * Int32(const_expr(rpb))
        live_lane = lane if lane < Int32(const_expr(rpb)) else Int32(0)
        run = live_lane * Int32(const_expr(pitch))
        # Per-field reads of partial j: staged fields from this lane's run, then a derived
        # count's slot from the shared weight row, or a constant, which combine_uniform
        # ignores.
        reads: list[Callable[[Any], Any]] = [
            lambda j, f=f: sbuf[f][run + Int32(j)] for f in range(ncopy)
        ]
        if const_expr(weights):
            reads.append(lambda j: sbuf[ncopy][Int32(j)])
        elif const_expr(count):
            reads.append(lambda j: count)
        take = lambda j: tuple(fdtypes[f](read(j)) for f, read in enumerate(reads))  # noqa: E731

        # A tile of every row in the block, one coalesced cp.async per (row, lane). INLINED at both
        # call sites: the DSL rejects a closure inside dynamic control flow, whatever it captures.
        for i in cutlass.range_constexpr(rpb):
            r = row0 + Int32(const_expr(i))
            if r < nrows:
                base_g = r * Int32(const_expr(nbatch))
                for u in cutlass.range_constexpr(mult):
                    src = (
                        base_g // Int32(const_expr(grp))
                        + lane
                        + Int32(const_expr(u * WARP))
                    )
                    dst = Int32(const_expr(i * pitch // grp + u * WARP)) + lane
                    for f in cutlass.range_constexpr(ncopy):
                        cute.copy(g2s[f], gv[f][None, src], sv[f][None, dst])
        if const_expr(weights):
            self._stage_combine_weights(sbuf[ncopy], Int32(0), lane)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        # Tile 0 SEEDS the chain from partial 0 -- never from the identity, since `0.0 + -0.0` is
        # `+0.0` and this fold's first value can be a negative zero.
        acc = take(0)
        if const_expr(unroll):
            for j in cutlass.range(1, tile_n, unroll=unroll):
                acc = combine_fn(acc, take(j), j)
        else:
            for j in cutlass.range_constexpr(tile_n - 1):
                acc = combine_fn(acc, take(const_expr(j + 1)), Int32(j + 1))
        for t in cutlass.range(1, ntiles):
            cute.arch.barrier()  # the refill overwrites what the previous fold just read
            for i in cutlass.range_constexpr(rpb):
                r = row0 + Int32(const_expr(i))
                if r < nrows:
                    base_g = r * Int32(const_expr(nbatch)) + t * Int32(
                        const_expr(tile_n)
                    )
                    for u in cutlass.range_constexpr(mult):
                        src = (
                            base_g // Int32(const_expr(grp))
                            + lane
                            + Int32(const_expr(u * WARP))
                        )
                        dst = Int32(const_expr(i * pitch // grp + u * WARP)) + lane
                        for f in cutlass.range_constexpr(ncopy):
                            cute.copy(g2s[f], gv[f][None, src], sv[f][None, dst])
            if const_expr(weights):
                self._stage_combine_weights(sbuf[ncopy], t * Int32(tile_n), lane)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            if const_expr(unroll):
                for j in cutlass.range(tile_n, unroll=unroll):
                    acc = combine_fn(acc, take(j), t * Int32(tile_n) + j)
            else:
                for j in cutlass.range_constexpr(tile_n):
                    acc = combine_fn(acc, take(j), t * Int32(tile_n) + Int32(j))
        return acc

    @cute.jit
    def _fold_itree_combine(self, mIns, row):
        """Fold split partials linearly from partial zero, grouping register loads."""
        # Local binding avoids trait attribute access inside the dynamic loop.
        combine_fn, fdtypes = self.trait.combine, self.trait.fdtypes
        nf = const_expr(self.trait.nfields)
        nbatch = const_expr(self.itree.split[0])
        grp = const_expr(self.itree.combine_grp)
        base = row * Int32(nbatch)
        if const_expr(grp == 1):
            pull = lambda i: tuple(fdtypes[f](mIns[f][i]) for f in range(nf))  # noqa: E731
            acc = pull(base)
            for b in cutlass.range(1, nbatch):
                acc = combine_fn(acc, pull(base + b))
            return acc
        frags = [
            cute.make_rmem_tensor(cute.make_layout(grp), mIns[f].element_type)
            for f in range(nf)
        ]
        take = lambda j: tuple(fdtypes[f](frags[f][j]) for f in range(nf))  # noqa: E731
        for f in cutlass.range_constexpr(nf):
            cute.autovec_copy(
                cute.make_tensor(mIns[f].iterator + base, cute.make_layout(grp)),
                frags[f],
            )
        acc = take(0)
        for j in cutlass.range_constexpr(grp - 1):
            acc = combine_fn(acc, take(const_expr(j + 1)))
        for g in cutlass.range(1, nbatch // grp):
            off = base + Int32(grp) * Int32(g)
            for f in cutlass.range_constexpr(nf):
                cute.autovec_copy(
                    cute.make_tensor(mIns[f].iterator + off, cute.make_layout(grp)),
                    frags[f],
                )
            for j in cutlass.range_constexpr(grp):
                acc = combine_fn(acc, take(j))
        return acc

    @cute.jit
    def _fold_partials(self, mIns, unit, nchunks, npar):
        # Fold one column's stage-2 partials. Local method bindings avoid dynamic-loop
        # attribute access, which trips the IR flattener.
        trait = self.trait
        combine_fn = trait.combine
        fdtypes = trait.fdtypes
        nf = const_expr(trait.nfields)
        acc = trait.init()
        for pp in cutlass.range(npar, unroll=const_expr(self.unroll)):
            base = Int32(pp) * nchunks + unit
            acc = combine_fn(acc, tuple(fdtypes[f](mIns[f][base]) for f in range(nf)))
        return acc

    @cute.jit
    def __call__(
        self,
        mIns: list,
        mOuts: list,
        nchunks,
        nwaves,
        project_n,
        q,
        npar,
        rexts,
        rstrides,
        kexts,
        kstrides,
        in_base,
        limit,
        stream,
    ):
        # Build and bake the TMA atom at host compile time, replacing the input with its descriptor.
        if const_expr(self.use_tma):
            tma_atom, mTma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                mIns[0],
                smem_box_layout(self.N, self.threads_per_block),
                self.tiler,
            )
            mIns = [mTma]
        else:
            tma_atom = None
        if const_expr(self.order == "inner_tree"):
            # Every inner-tree shape sizes its grid by output count; split's outputs are
            # (output, batch) partials.
            nout = mOuts[0].shape[0]
            gx = cute.ceil_div(nout, const_expr(self.rows_per_block))
            gy = Int32(1)
        elif const_expr(self.axis == "general"):
            if const_expr(self.wide_output):
                gx, gy = q, npar
            else:
                # A strided output is its whole storage, so q carries the output count.
                gx = q if const_expr(self.npairs_out > 0) else mOuts[0].shape[0]
                gy = Int32(1)
        elif const_expr(self.axis == "row"):
            gx = cute.ceil_div(mIns[0].shape[0], const_expr(self.rows_per_block))
            gy = Int32(1)
        else:
            gx = cute.ceil_div(nchunks, const_expr(self.threads_per_block))
            # Grid y splits stage 1's reduced axis; combine has consumed it.
            gy = Int32(1) if const_expr(self.combine) else npar
        # Build V2 divisors in the MLIR context so .divisor crosses the kernel boundary.
        rdivs = (
            rexts
            if const_expr(self.wide_count)
            else (
                [cute.FastDivmodDivisorV2(e) for e in rexts]
                if rexts is not None
                else None
            )
        )
        kdivs = (
            kexts
            if const_expr(self.wide_output)
            else (
                [cute.FastDivmodDivisorV2(e) for e in kexts]
                if kexts is not None
                else None
            )
        )
        self.kernel(
            mIns,
            mOuts,
            tma_atom,
            nchunks,
            nwaves,
            project_n,
            q,
            npar,
            rdivs,
            rstrides,
            kdivs,
            kstrides,
            in_base,
            limit,
        ).launch(
            grid=[gx, gy, 1],
            block=[const_expr(self.threads_per_block), 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mIns: list,
        mOuts: list,
        tma_atom,
        nchunks,
        nwaves,
        project_n,
        q,
        npar,
        rdivs,
        rstrides,
        kdivs,
        kstrides,
        in_base,
        limit,
    ):
        # Runtime geometry shares kernels across extents. Pass None for unused arguments;
        # one extra Int32 slowed column fold 1.27x (8.2 to 10.4us at (65536, 256)).
        tx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        grid_x = cute.arch.grid_dim()[0] if const_expr(self.wide_output) else Int32(0)
        trait = self.trait
        chunk_base = Int32(0)  # set by ragged_chunk and flat_tail, for gidx "chunk"
        shift = None  # set only under rotate_chunks
        batch_idx = None  # split shape only: which batch of the row this block folds
        # Inner-tree thread map, set from its plan.
        lane_w = warp_id = row_in_block = None
        if const_expr(self.order == "inner_tree"):
            # wpr warps cooperate per row; rows_per_block groups share the block.
            wpr = const_expr(self.itree.wpr)
            if const_expr(wpr == 0):
                # One thread owns and stores each row without merging.
                lane_w, warp_id, row_in_block, lane = (Int32(0),) * 4
            elif const_expr(self.itree.stage_e):
                # One staged warp per row needs no chunk index or cross-warp merge.
                lane_w = Int32(tx % WARP)
                lane = lane_w
                warp_id = Int32(0)
                row_in_block = Int32(tx // WARP)
            else:
                # warp_id selects this warp's group of kchunk adjacent chunks.
                groups = const_expr(wpr // self.itree.kchunk)
                lane_w = Int32(tx % WARP)
                warp = Int32(tx // WARP)
                row_in_block = warp // Int32(groups)
                warp_id = warp % Int32(groups)
                # Shared store uses lane 0 for the merged total.
                lane = Int32(tx % const_expr(WARP * groups))
            if const_expr(self.itree.shape == "split"):
                # Grid and output index pair each row with each batch.
                nb = const_expr(self.itree.split[0])
                pair = Int32(bx) * const_expr(self.itree.rows_per_block) + row_in_block
                raw = pair // Int32(nb)
                batch_idx = pair % Int32(nb)
                alive = True
            elif const_expr(self.itree.shape == "combine" and self.itree.combine_tile):
                raw = Int32(bx) * const_expr(self.itree.rows_per_block) + Int32(tx)
                alive = (Int32(tx) < const_expr(self.itree.rows_per_block)) & (
                    raw < Int32(mOuts[0].shape[0])
                )
            elif const_expr(wpr == 0):
                raw = Int32(bx) * const_expr(self.threads_per_block) + Int32(tx)
                alive = raw < Int32(mOuts[0].shape[0])
            else:
                raw = Int32(bx) * const_expr(self.itree.rows_per_block) + row_in_block
                alive = raw < Int32(mOuts[0].shape[0])
        elif const_expr(self.axis == "general"):
            # One block per output, folded by every thread.
            raw = (
                Int64(bx) + Int64(by) * Int64(grid_x)
                if const_expr(self.wide_output)
                else Int32(bx)
            )
            lane = Int32(tx)
            alive = raw < cute.size(mOuts[0]) if const_expr(self.wide_output) else True
        elif const_expr(self.axis == "row"):
            raw = Int32(bx) * const_expr(self.rows_per_block) + Int32(
                tx // const_expr(self.threads_per_row)
            )
            lane = Int32(tx % const_expr(self.threads_per_row))
            alive = raw < Int32(mIns[0].shape[0])
        else:
            raw = Int32(bx) * const_expr(self.threads_per_block) + Int32(tx)
            lane = Int32(0)  # the col mapping gives every output group its own thread
            alive = raw < nchunks
        # Clamp dead threads to unit 0 and discard them at store, avoiding predicated loads.
        unit = (
            raw
            if alive
            else (
                Int64(0)
                if const_expr(self.axis == "general" and self.wide_output)
                else Int32(0)
            )
        )

        if const_expr(self.order == "inner_tree"):
            obase = in_base
            if const_expr(self.axis == "general" and self.npairs_kept > 0):
                obase = in_base + _decode_offset(
                    unit,
                    kdivs,
                    kstrides,
                    const_expr(self.npairs_kept),
                    const_expr(self.wide_output),
                )
            if const_expr(self.itree.shape == "combine"):
                if const_expr(self.itree.combine_tile):
                    accs = (
                        self._fold_itree_combine_async(
                            mIns, unit, Int32(tx), Int32(bx)
                        ),
                    )
                else:
                    accs = (self._fold_itree_combine(mIns, unit),)
            elif const_expr(self.itree.stage_e):
                accs = (
                    self._fold_itree_smem(
                        mIns[0], unit, lane_w, row_in_block, batch_idx
                    ),
                )
            elif const_expr(self.itree.stage_rows):
                # With one thread per row the row within the block IS the thread index; the mapping above
                # zeroes it because the direct fold indexes the whole tensor, and the staged tile does not.
                rib = Int32(tx) if const_expr(self.itree.wpr == 0) else row_in_block
                accs = (
                    self._fold_itree_rowstage(
                        mIns[0], Int32(tx), Int32(bx), rib, lane_w, warp_id, batch_idx
                    ),
                )
            else:
                accs = (
                    self._fold_itree(
                        mIns[0],
                        unit,
                        lane_w,
                        warp_id,
                        row_in_block,
                        batch_idx,
                        obase,
                        rdivs,
                        rstrides,
                        in_base,
                    ),
                )
        elif const_expr(self.axis == "general"):
            # Decode this output's base; reduce-all with no kept pairs uses in_base.
            obase = in_base
            if const_expr(self.npairs_kept > 0):
                obase = in_base + _decode_offset(
                    unit,
                    kdivs,
                    kstrides,
                    const_expr(self.npairs_kept),
                    const_expr(self.wide_output),
                )
            rb = nchunks
            slot = lane  # this thread's first step; rotate_chunks permutes it
            if const_expr(self.flat_tail):
                # Clamp reduce-all stage 1's overhanging final chunk.
                chunk_base = unit * nchunks
                left = limit - obase
                c64 = cutlass.Int64(nchunks)
                left = left if left < c64 else c64  # noqa: FURB136 -- no DSL builtin min
                zero = cutlass.Int64(0)
                left = left if left > zero else zero  # noqa: FURB136 -- no builtin max
                rb = (
                    cutlass.Int64(left)
                    if const_expr(self.wide_count)
                    else cutlass.Int32(left)
                )
            elif const_expr(self.ragged_chunk):
                # Clamp each short final chunk. The fastest kept pair gives its step index
                # for either row or column splitting.
                _, cc = divmod(unit, kdivs[0])
                c = cutlass.Int64(cc)
                cnt = cutlass.Int64(nchunks)
                chunk_base = Int32(c * cnt)  # this chunk's first step, for gidx
                left = limit - c * cnt
                c64 = cutlass.Int64(nchunks)
                left = left if left < c64 else c64  # noqa: FURB136 -- no builtin min
                zero = cutlass.Int64(0)
                left = left if left > zero else zero  # noqa: FURB136 -- no builtin max
                rb = (
                    cutlass.Int64(left)
                    if const_expr(self.wide_count)
                    else cutlass.Int32(left)
                )
                if const_expr(self.rotate_chunks):
                    # Chunks along a broadcast axis fold identical values; starting chunk c
                    # of C at c * left // C, evenly spaced, gives them distinct roundings,
                    # which then do not add up coherently in stage 2.
                    nck = kdivs[0]
                    if const_expr(not self.wide_output):
                        nck = nck.divisor
                    step = c * left // cutlass.Int64(nck)
                    shift = step if const_expr(self.wide_count) else cutlass.Int32(step)
                    # An odd multiplier also permutes the threads' steps, so the lane tree
                    # groups different elements in each chunk.
                    mask = const_expr(self.threads_per_block - 1)
                    slot = (lane * (Int32(cc) * 2 + 1)) & Int32(mask)
            if const_expr(self.combine):
                accs = (
                    fold_partials_run(
                        trait,
                        mIns,
                        obase,
                        rb,
                        const_expr(self.threads_per_block),
                        Int64(lane) if const_expr(self.wide_count) else lane,
                        in_base,
                    ),
                )
            elif const_expr(self.uniform_tree_loads):
                accs = (
                    fold_uniform_tree(
                        trait,
                        mIns[0],
                        obase,
                        rstrides,
                        const_expr(self.threads_per_block),
                        lane,
                        const_expr(self.uniform_tree_loads),
                        const_expr(self.uniform_tree_tail),
                        rb,
                    ),
                )
            else:
                accs = (
                    fold_decoded(
                        trait,
                        mIns[0],
                        obase,
                        rdivs,
                        rstrides,
                        const_expr(self.npairs_red),
                        rb,
                        const_expr(self.threads_per_block),
                        Int64(slot) if const_expr(self.wide_count) else slot,
                        in_base,
                        chunk_base,
                        const_expr(self.gidx_from),
                        const_expr(self.wide_count),
                        shift,
                        self.load_round,
                    ),
                )
            accs = (merge_lanes(trait, accs[0], const_expr(self.threads_per_row)),)
            accs = (self._block_merge(accs[0]),)
        elif const_expr(self.combine):
            accs = (self._fold_partials(mIns, unit, nchunks, npar),)
        elif const_expr(self.axis == "col"):
            # Clamp this block's possibly ragged reduced-axis chunk.
            index_row0 = Int32(by) * q
            left = project_n - index_row0
            cnt = left if left < q else q  # noqa: FURB136 -- no DSL builtin min
            # Chunks of ceil(R / npar) rows can leave trailing blocks empty; clamp
            # explicitly instead of relying on negative trip counts lowering to zero.
            zero = Int32(0)
            cnt = cnt if cnt > zero else zero  # noqa: FURB136 -- no DSL builtin max
            if const_expr(self.batched_col):
                # Batched columns pass column chunks per batch in the nwaves slot.
                batch = unit // nwaves
                col = unit % nwaves
                storage_row0 = batch * project_n + index_row0
            else:
                col = unit
                storage_row0 = index_row0
            accs = fold_cols_rolled(
                trait,
                mIns[0],
                col,
                storage_row0,
                index_row0,
                cnt,
                const_expr(self.vec),
                const_expr(self.col_unroll),
                const_expr(self.col_group),
            )
        elif const_expr(self.use_tma):
            accs = (self._fold_tma(mIns[0], tma_atom, bx, tx),)
        elif const_expr(self.ragged_vector):
            # One kernel per launch class.
            # Ragged rows must not read tm.N: cache_sig leaves N out for them.
            acc = fold_row_aligned(
                trait,
                mIns[0],
                unit,
                self.tm,
                lane,
                const_expr(self.unroll),
            )
            acc = merge_lanes(trait, acc, const_expr(self.threads_per_row))
            accs = (self._block_merge(acc),)
        elif const_expr(self.threads_per_row == 1):
            # One thread owns the row, so omit wave/lane arithmetic and its predicate.
            accs = (
                fold_linear_rolled(
                    trait,
                    mIns[0],
                    unit,
                    const_expr(self.vec),
                    nchunks,
                    const_expr(self.unroll),
                    const_expr(self.row_chains),
                ),
            )
        else:
            acc = fold_row_rolled(
                trait,
                mIns[0],
                unit,
                self.tm,
                lane,
                nchunks,
                nwaves,
                const_expr(self.unroll),
            )
            acc = merge_lanes(trait, acc, const_expr(self.threads_per_row))
            accs = (self._block_merge(acc),)

        # Compute output indices after folding to reduce live registers.
        out_base = unit * const_expr(self.nslots)
        if const_expr(self.axis in ("row", "general")):
            # Split inner-tree plans write one partial per (block, row-in-block) slot;
            # other row/general paths write by unit.
            part_base = (
                Int32(bx) * const_expr(self.itree.rows_per_block) + row_in_block
                if const_expr(
                    self.order == "inner_tree" and self.itree.shape == "split"
                )
                else unit
            )
            part_stride = Int32(1)
        else:
            # COL: (P, C) stores this chunk's columns in row `by`; (C, P) interleaves
            # partials per column for block-per-column combination.
            part_base = (
                Int32(by) * (nchunks * const_expr(self.nslots)) + out_base
                if const_expr(self.pc)
                else out_base * npar + Int32(by)
            )
            part_stride = Int32(1) if const_expr(self.pc) else npar

        # Project before the dynamic store branch; binding there is rejected and leaks the trait.
        if const_expr(self.npairs_out > 0):
            # Output pairs follow the kept pairs in kdivs/kstrides; limit is the output's
            # flat storage offset.
            nk = const_expr(self.npairs_kept)
            out_base = limit + _decode_offset(
                unit,
                kdivs[nk:],
                kstrides[nk:],
                const_expr(self.npairs_out),
                const_expr(self.wide_output),
            )
        if const_expr(self.final):
            res = tuple(trait.project(a, trait.acc(project_n)) for a in accs)
            if lane == 0 and alive:
                for s in cutlass.range_constexpr(self.nslots):
                    if const_expr(self.nouts == 1):
                        mOuts[0][out_base + Int32(s)] = mOuts[0].element_type(res[s])
                    else:
                        for k in cutlass.range_constexpr(self.nouts):
                            mOuts[k][out_base + Int32(s)] = mOuts[k].element_type(
                                res[s][k]
                            )
        else:
            # Emit raw per-field partials for stage 2.
            if lane == 0 and alive:
                for s in cutlass.range_constexpr(self.nslots):
                    for f in cutlass.range_constexpr(self.partial_fields):
                        mOuts[f][part_base + Int32(s) * part_stride] = trait.fdtypes[f](
                            accs[s][f]
                        )
