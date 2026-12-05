# mypy: allow-untyped-defs
"""
Partitioned scatter optimization for high-contention scatter operations.

Algorithm:
  1. Assign each write operation a partition: partition_id = (op_id // B) & (P - 1).
     On CUDA builds B is 512 when consecutive writes are single elements and 4
     when each write is a row of the elements after the indexed dimensions;
     other builds use B = 1.
  2. Scatter into an expanded buffer of size P * dim_size along scatter_dim,
     at index + partition_id * dim_size
  3. Reshape to [..., P, dim_size, ...] and sum across partitions
  4. Add result to the original input

The bounds check of the expanded buffer would let an index outside the output
land in another partition's copy, so _partition_index first bounds the index
as the rewritten op does: an out-of-range index still fails the check of
index_put, index_add and scatter_add, and the masked accumulate still clamps
it into the output. Where device asserts are compiled out (HIP before Triton
3.7, or assert_indirect_indexing off), the result of an out-of-range index is
undefined, as without the rewrite: the scatter writes one row past the
expanded buffer, or for a dynamic output (below) one row past its own copy.

CUDA builds also:
  - rewrite an index_put with several index tensors: the partition offset goes
    to the first one, so scatter_dim is the first indexed dimension;
  - give a static output of at most 32 KiB per copy up to 64 partitions;
  - skip a scatter whose output cannot have min_partitions copies in
    partitioned_scatter_max_buffer_mib, and limit P to the copies that fit;
  - add up to 32 copies in one pointwise kernel;
  - with dynamic sizes, decide the rewrite once for all the calls of a graph
    (_decide_region): rewrite where min_partitions copies fit and the sizes
    pass the gates, and keep the scatter elsewhere. The ranges of the sizes
    decide it when they are on one side; otherwise a guard does, and Dynamo
    recompiles the graph for a call on the other side. A rewritten graph
    picks P per call, from min_partitions up: the copies that fit, within
    the traffic cap. The wrapper computes P once per call, from floor
    divisions of the sizes. A static output keeps its P copies, and the
    writes use the partitions picked. A dynamic output gets only the copies
    picked, at most max_partitions, as its hint does not bound its size. Its
    scatter does not check the index against that buffer, whose size is an
    expression of the sizes: _runtime_index checks the index against the
    output instead.
    Where a guard cannot recompile the graph (_guard_blocker), the gates
    read the size hints instead, and P per call is P while the sizes pass
    the gates and 1 otherwise; a dynamic output then gets the copies that
    fit, or 1 copy when 2 do not fit. The wrapper computes no floor division
    of an unbacked size: a static output keeps P for every number of
    unbacked writes, and a dynamic output with an unbacked size is not
    rewritten. The FX wrapper takes no run-time partition count: there P is
    fixed at compile time, from twice the size hints, and a dynamic output
    is not rewritten.
Other builds keep P fixed at compile time, from twice the size hints.

With partitioned_scatter_fp32_accumulation, narrow float partials accumulate in
fp32 and round once at the output: more accurate than the narrow atomics of the
unpartitioned lowering and independent of P, for more temporary memory.
"""

import functools
import logging
import math
import operator
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import torch
import torch.fx as fx
from torch._dynamo.source import TensorProperty, TensorPropertySource
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes.memory_estimator import build_memory_profile
from torch._inductor.pattern_matcher import (
    Arg,
    CallFunction,
    fwd_only,
    Ignored,
    Match,
    PatternMatcherPass,
    register_graph_pattern,
    stable_topological_sort,
)
from torch._inductor.virtualized import V
from torch._logging import getArtifactLogger
from torch.fx.experimental import _config as fx_config
from torch.fx.experimental.symbolic_shapes import (
    guard_bool,
    guarding_hint_or_throw,
    has_free_unbacked_symbols,
    optimization_hint,
    statically_known_false,
    statically_known_true,
    StrictMinMaxConstraint,
    sym_eq,
)
from torch.utils._ordered_set import OrderedSet


log = logging.getLogger(__name__)
_artifact_log = getArtifactLogger(__name__, "partitioned_scatter")
aten = torch.ops.aten
prims = torch.ops.prims

# The tuning of CUDA builds, measured on B200. ROCm and other builds keep the
# rewrite tuned on MI300, where these values have no measurements.
_ONE_ELEMENT_BLOCK_SIZE = 512
_ROW_BLOCK_SIZE = 4
_SMALL_OUTPUT_BYTES = 32 << 10
_SMALL_OUTPUT_MAX_PARTITIONS = 64
_UNROLLED_SUM_MAX_PARTITIONS = 32


def _cuda_tuning() -> bool:
    return config._partitioned_scatter_cuda()


def _max_buffer_bytes() -> int:
    return config.partitioned_scatter_max_buffer_mib << 20


def _min_partitions() -> int:
    """min_partitions rounded up to a power of 2, the fewest partitions a
    rewrite takes."""
    return 1 << max(0, config.partitioned_scatter_min_partitions - 1).bit_length()


_INDEX_PUT_TARGETS = (aten.index_put.default, aten.index_put_.default)

# embedding_dense_backward lands here rather than on index_put: its decomposition
# is in decomps_to_exclude, so Inductor lowers this op directly at IR level.
_MASKED_INDEX_PUT_TARGET = aten._unsafe_masked_index_put_accumulate.default

# target -> (indices arg position, mask arg position or None)
#   index_put(self, indices, values, accumulate)
#   _unsafe_masked_index_put_accumulate(self, mask, indices, values)
_SCATTER_ARGS = {
    aten.index_put.default: (1, None),
    aten.index_put_.default: (1, None),
    _MASKED_INDEX_PUT_TARGET: (2, 1),
}

# Survives to post-grad for bf16 where atomic add is not native; mutating call
# sites arrive functionalized, so only the functional overload is matched.
#   index_add(self, dim, index, source, *, alpha=1)
_INDEX_ADD_TARGET = aten.index_add.default

# Same atomic_add store via the scatter_reduce_ lowering, but with an explicit
# dim and a values-shaped index.
#   scatter_add(self, dim, index, src)
#   scatter_reduce(self, dim, index, src, reduce, *, include_self)
#   scatter(self, dim, index, src, *, reduce)
_SCATTER_REDUCE_TARGETS = (
    aten.scatter_add.default,
    aten.scatter_reduce.two,
    aten.scatter.reduce,
)


def _is_summing_scatter(node: fx.Node) -> bool:
    """Only reduce="sum" lowers to atomic_add, and include_self=False keeps
    untouched slots as they were, which scatter-into-zeros cannot."""
    if node.kwargs.get("include_self", True) is not True:
        return False
    if node.target is aten.scatter_add.default:
        return True
    reduce = node.kwargs.get("reduce")
    if reduce is None and len(node.args) > 4:
        reduce = node.args[4]
    return reduce in ("sum", "add")


def _scatter_falls_back(acc_dtype: torch.dtype) -> bool:
    """True when the rewritten scatter, which runs in acc_dtype, would not lower
    to an atomic_add. Checked on acc_dtype rather than the input dtype: a bf16
    scatter that falls back on sm<90 or XPU is a native fp32 atomic once widened."""
    if torch.are_deterministic_algorithms_enabled():
        return True
    from torch._inductor.utils import needs_fallback_due_to_atomic_add_limitations

    return needs_fallback_due_to_atomic_add_limitations(acc_dtype)


def _accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    """Dtype of the partial sums, widened for narrow floats when configured."""
    if (
        config.partitioned_scatter_fp32_accumulation
        and dtype.is_floating_point
        and dtype.itemsize < 4
    ):
        return torch.float32
    return dtype


@dataclass
class ScatterCandidate:
    """A scatter op that passed the cheap (non-memory) gates."""

    output_node: fx.Node
    index_node: fx.Node
    scatter_dim: int
    output_size: int
    index_size: int
    scatter_dim_size: int
    values_numel: int
    contention_ratio: float
    # elements written / output numel
    writes_per_slot: float
    dtype: torch.dtype
    acc_dtype: torch.dtype

    # Only set for _unsafe_masked_index_put_accumulate.
    mask_node: "fx.Node | None" = None
    num_partitions: int = 0
    # The indices list of an index_put with several index tensors.
    indices: "list[fx.Node | None] | None" = None
    # output_size comes from a size hint, see _resolve_numel.
    dynamic_output: bool = False
    # Set when every call of the graph passes the gates and fits
    # min_partitions copies (_decide_region).
    guarded: bool = False
    # The conditions of a region that the size hints meet, whose guard
    # waits until the memory checks accept the candidate.
    pending_region: Any = None
    # Set when the replacement picks num_partitions at run time.
    runtime_partitions: bool = False
    # num_partitions at the size hints, which the memory budget is charged
    # for: lower when the buffer cap of a dynamic output binds there.
    hint_partitions: int = 0


@dataclass
class ScatterMemoryState:
    # Peak live GPU bytes at each compute node in the original (un-transformed)
    # graph, taken at the allocation phase (before this node's last-use inputs
    # are freed) so the expanded scatter buffer is charged against the true peak.
    peak_mem_by_node: list[int]

    node_to_idx: dict[fx.Node, int]

    # total_gpu_memory - non_model_floor_bytes
    allowed_peak_bytes: int

    total_gpu_bytes: int
    non_model_floor_bytes: int

    # Expanded-buffer bytes already granted to scatters transformed earlier in this
    # invocation. peak_mem_by_node profiles the *original* graph, so without this every
    # candidate is sized against the same baseline and each claims the whole budget.
    # A running sum rather than a per-live-range charge because scatters sharing an
    # input fuse into one kernel, which needs all their expanded buffers live at once.
    committed_overhead_bytes: int = 0


@dataclass
class ScatterPassContext:
    """Per-invocation state, passed to the pattern callbacks via closures."""

    # Scatter nodes that survived the cheap pre-scan, keyed by output node.
    candidates: dict[fx.Node, ScatterCandidate] = field(default_factory=dict)

    # Built lazily, only when at least one candidate survives the pre-scan.
    memory: "ScatterMemoryState | None" = None

    n_candidates: int = 0
    n_applied: int = 0
    skip_reasons: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    applied_partitions: list[int] = field(default_factory=list)


def _record_skip(
    ctx: ScatterPassContext, reason: str, node_name: str, *args: Any
) -> None:
    ctx.skip_reasons[reason] += 1
    counters["inductor"][f"partitioned_scatter_skipped_{reason}"] += 1
    if _artifact_log.isEnabledFor(logging.DEBUG):
        fmt = f"partitioned_scatter: SKIP node=%s reason={reason}"
        if args:
            fmt += " " + " ".join(str(a) for a in args)
        _artifact_log.debug(fmt, node_name)


def _evaluate_candidate(
    output_node: fx.Node, force: bool, ctx: ScatterPassContext
) -> "ScatterCandidate | None":
    """Every gate that does not need the memory profile: shape, dtype, device,
    broadcast operand, min index size and contention ratio. Each rejection
    records its own reason."""
    node_name = output_node.name
    is_scatter_reduce = output_node.target in _SCATTER_REDUCE_TARGETS
    is_index_add = output_node.target is _INDEX_ADD_TARGET

    input_node = output_node.args[0]
    if not isinstance(input_node, fx.Node):
        _record_skip(ctx, "input_not_node", node_name)
        return None

    mask_node: fx.Node | None = None
    indices: list[fx.Node | None] | None = None
    if is_scatter_reduce or is_index_add:
        scatter_dim, index_node = output_node.args[1], output_node.args[2]
        values_node = output_node.args[3]
        if (
            not isinstance(scatter_dim, int)
            or not isinstance(index_node, fx.Node)
            or not isinstance(values_node, fx.Node)
        ):
            _record_skip(ctx, "no_meta", node_name)
            return None
    else:
        # pyrefly: ignore [bad-index]
        indices_pos, mask_pos = _SCATTER_ARGS[output_node.target]
        if mask_pos is not None:
            mask_arg = output_node.args[mask_pos]
            if not isinstance(mask_arg, fx.Node):
                _record_skip(ctx, "no_meta", node_name)
                return None
            mask_node = mask_arg
        values_pos = 3 if output_node.target is _MASKED_INDEX_PUT_TARGET else 2
        values_node = output_node.args[values_pos]
        indices_arg = output_node.args[indices_pos]
        scatter_dim, index_node = _extract_scatter_dim_and_index(indices_arg)
        if scatter_dim is None or index_node is None:
            indices = _multi_index_list(indices_arg)
            if indices is None:
                _record_skip(ctx, "multi_index", node_name)
                return None
            scatter_dim = next(d for d, idx in enumerate(indices) if idx is not None)
            index_node = indices[scatter_dim]
        if not isinstance(values_node, fx.Node) or not isinstance(index_node, fx.Node):
            _record_skip(ctx, "no_meta", node_name)
            return None

    input_meta = _get_tensor_meta(input_node)
    index_meta = _get_tensor_meta(index_node)
    values_meta = _get_tensor_meta(values_node)
    if not input_meta or not index_meta or not values_meta:
        _record_skip(ctx, "no_meta", node_name)
        return None

    index_metas = [index_meta]
    if indices is not None:
        metas = [_get_tensor_meta(idx) for idx in indices if idx is not None]
        index_metas = [meta for meta in metas if meta is not None]
        if len(index_metas) != len(metas):
            _record_skip(ctx, "no_meta", node_name)
            return None

    if mask_node is not None:
        mask_meta = _get_tensor_meta(mask_node)
        if not mask_meta:
            _record_skip(ctx, "no_meta", node_name)
            return None
        # The rewrite flattens the mask alongside values, so it must not
        # broadcast values up to a larger shape.
        if len(mask_meta["shape"]) > len(values_meta["shape"]):
            _record_skip(ctx, "mask_shape", node_name)
            return None

    # Only rewrite accelerator ops: the expanded-buffer trade-off targets GPU
    # atomic contention and is a pessimization on CPU. Matches the non-CPU
    # device_filter that the memory estimator uses.
    if input_meta["device"].type == "cpu":
        _record_skip(ctx, "cpu_device", node_name)
        return None

    if input_meta["dtype"] == torch.bool or any(
        meta["dtype"] == torch.bool for meta in index_metas
    ):
        _record_skip(ctx, "bool_dtype", node_name)
        return None

    # A byte index is a mask, which a partition offset cannot shift.
    if indices is not None and any(
        meta["dtype"] not in (torch.int32, torch.int64) for meta in index_metas
    ):
        _record_skip(ctx, "index_dtype", node_name)
        return None

    acc_dtype = _accumulation_dtype(input_meta["dtype"])
    if _scatter_falls_back(acc_dtype):
        _record_skip(ctx, "atomic_fallback", node_name)
        return None

    ndim = len(input_meta["shape"])
    if scatter_dim < 0:
        scatter_dim += ndim
    if not 0 <= scatter_dim < ndim:
        _record_skip(ctx, "dim_out_of_bounds", node_name)
        return None

    # A multi-dimensional index makes the index_put-style replacement flatten
    # values as though the index dimensions lead the values tensor. index_put
    # allows those dimensions to broadcast and, for scatter_dim > 0, places
    # them after the input prefix. Reject shapes that flatten cannot handle.
    # scatter_reduce and index_add do not flatten, so they skip this gate.
    # values_node is already the values operand: args[2] for index_put and
    # args[3] for _unsafe_masked_index_put_accumulate.
    if not is_scatter_reduce and not is_index_add and indices is None:
        index_ndim = len(index_meta["shape"])
        if index_ndim > 1:
            expected_values_ndim = (
                index_ndim + len(input_meta["shape"]) - scatter_dim - 1
            )
            if len(values_meta["shape"]) != expected_values_ndim or not (
                statically_known_true(
                    sym_eq(values_meta["shape"][:index_ndim], index_meta["shape"])
                )
            ):
                _record_skip(ctx, "broadcast_operand", node_name)
                return None

    output_size = _resolve_numel(input_meta["numel"])
    values_numel = _resolve_numel(values_meta["numel"])
    # index_put writes one row per index element; a values-shaped scatter index
    # only writes a slot once per position along scatter_dim. Several index
    # tensors write once per position of their broadcast shape, into the slots
    # of all the indexed dimensions.
    slots = input_meta["shape"][scatter_dim]
    writes = index_meta["numel"]
    if is_scatter_reduce:
        if scatter_dim >= len(index_meta["shape"]):
            _record_skip(ctx, "dim_out_of_bounds", node_name)
            return None
        writes = index_meta["shape"][scatter_dim]
    elif indices is not None:
        index_shape = _broadcast_index_shape([meta["shape"] for meta in index_metas])
        if index_shape is None:
            _record_skip(ctx, "index_broadcast", node_name)
            return None
        writes = _prod(index_shape)
        slots = _prod(
            input_meta["shape"][d] for d, idx in enumerate(indices) if idx is not None
        )
    index_size = _resolve_numel(writes)
    index_numel = (
        _resolve_numel(index_meta["numel"]) if is_scatter_reduce else index_size
    )

    if (
        output_size is None
        or index_size is None
        or index_numel is None
        or values_numel is None
    ):
        _record_skip(ctx, "dynamic_no_hint", node_name)
        return None

    # Only the run-time partition count bounds the expanded buffer of a
    # dynamic output that outgrows its hint. The wrapper computes it once per
    # call from backed sizes only; from an unbacked one, every thread would.
    dynamic_output = isinstance(input_meta["numel"], torch.SymInt)
    if (
        dynamic_output
        and _cuda_tuning()
        and (
            not _runtime_partitions_enabled()
            or has_free_unbacked_symbols(
                (input_meta["numel"], slots, writes, index_meta["numel"])
            )
        )
    ):
        _record_skip(ctx, "dynamic_output", node_name)
        return None

    if output_size == 0 or index_size == 0 or index_numel == 0 or values_numel == 0:
        _record_skip(ctx, "zero_size", node_name)
        return None

    # Contention is per scatter-dim slot, so use scatter_dim_size as denominator.
    # For a [vocab, dim] output, ratio = N/vocab, not N/(vocab*dim).
    scatter_dim_size = _resolve_numel(slots)
    if scatter_dim_size is None or scatter_dim_size == 0:
        _record_skip(ctx, "zero_size", node_name)
        return None

    region = None
    if _runtime_partitions_enabled():
        conditions = _region_conditions(
            input_meta["numel"], acc_dtype, writes, slots, force
        )
        region = _decide_region(conditions, node_name)
    pending_region = region if isinstance(region, torch.SymBool) else None
    if region is None or region is False:
        # The gates at the size hints: they decide where no guard can, and
        # name the condition that a region decided False fails there.
        failure = _gate_failure(index_size, scatter_dim_size, force)
        if failure is None and region is False:
            copy_bytes = output_size * acc_dtype.itemsize
            failure = ("memory_cap", f"copy_bytes={copy_bytes}")
        if failure is not None:
            _record_skip(ctx, failure[0], node_name, failure[1])
            return None

    contention_ratio = index_size / scatter_dim_size
    if is_scatter_reduce:
        writes_per_slot = index_numel / output_size
    else:
        writes_per_slot = index_size / scatter_dim_size

    return ScatterCandidate(
        output_node=output_node,
        index_node=index_node,
        scatter_dim=scatter_dim,
        output_size=output_size,
        index_size=index_size,
        scatter_dim_size=scatter_dim_size,
        values_numel=values_numel,
        contention_ratio=contention_ratio,
        writes_per_slot=writes_per_slot,
        dtype=input_meta["dtype"],
        acc_dtype=acc_dtype,
        mask_node=mask_node,
        indices=indices,
        dynamic_output=dynamic_output,
        guarded=region is True,
        pending_region=pending_region,
    )


def _gate_failure(
    index_size: int, scatter_dim_size: int, force: bool
) -> tuple[str, str] | None:
    """The skip reason and detail of the first gate that the size hints
    fail, of min_index_size and the contention ratio, or None."""
    if force:
        return None
    min_index_size: int = config.partitioned_scatter_min_index_size
    if index_size < min_index_size:
        return "index_too_small", f"index_size={index_size} min={min_index_size}"
    contention_ratio = index_size / scatter_dim_size
    min_contention: float = config.partitioned_scatter_min_contention_ratio
    if contention_ratio < min_contention:
        detail = (
            f"contention_ratio={contention_ratio:.3f} threshold={min_contention:.3f}"
        )
        return "low_contention", detail
    return None


def _contention_ratio() -> Fraction | None:
    """min_contention_ratio as a fraction, or None for inf, which no write
    count passes. nan and -inf pass every count, as in the float comparison
    of _gate_failure."""
    ratio = config.partitioned_scatter_min_contention_ratio
    if ratio == math.inf:
        return None
    if math.isnan(ratio) or ratio == -math.inf:
        return Fraction(0)
    return Fraction(ratio).limit_denominator(1 << 10)


def _contended_writes(slots):
    """ceil(min_contention_ratio * slots) in integer arithmetic: the fewest
    writes that pass the contention ratio, or None where none does."""
    ratio = _contention_ratio()
    if ratio is None:
        return None
    return (ratio.numerator * slots + ratio.denominator - 1) // ratio.denominator


def _region_conditions(output_numel, acc_dtype: torch.dtype, writes, slots, force):
    """The conditions on the sizes of a call that the rewrite needs, as
    symbolic booleans where the sizes are symbolic: min_partitions copies of
    the output fit the buffer cap, as _validate_memory checks them, and,
    unless force, the writes pass min_index_size and the contention ratio."""
    copy_bytes = output_numel * acc_dtype.itemsize
    conditions = [_min_partitions() * copy_bytes <= _max_buffer_bytes()]
    if not force:
        min_index_size = max(1, config.partitioned_scatter_min_index_size)
        conditions.append(writes >= min_index_size)
        contended = _contended_writes(slots)
        conditions.append(False if contended is None else writes >= contended)
    return conditions


def _decide_region(conditions: list[Any], node_name: str) -> Any:
    """Whether every call of the graph meets the conditions (the region), or
    none does: True or False. The ranges of the sizes decide it without a
    guard when they are on one side. Otherwise one guard on all the
    conditions decides it at the size hints, and Dynamo recompiles the graph
    for a call on the other side; a guard per condition would compile a
    graph per condition that fails. None where no guard can do that
    (_guard_blocker): the caller reads the gates at the size hints, and the
    partition count of each call checks them again.

    Where the size hints meet the conditions, the guard keeps the calls on
    their side only once the memory checks accept the candidate
    (_validate_memory), and this returns the region to guard, a SymBool. A
    graph that does not rewrite the scatter needs no guard for that side."""
    pending = []
    for condition in conditions:
        if statically_known_false(condition):
            return False
        if not statically_known_true(condition):
            pending.append(condition)
    if not pending:
        return True

    region = functools.reduce(operator.and_, pending)
    blocker = _guard_blocker(region)
    if blocker is not None:
        counters["inductor"][f"partitioned_scatter_unguarded_{blocker}"] += 1
        _artifact_log.debug(
            "partitioned_scatter: node=%s no guard (%s) on %s",
            node_name,
            blocker,
            region,
        )
        return None
    if guarding_hint_or_throw(region):
        return region
    return _install_guard(region, node_name)


def _install_guard(region: torch.SymBool, node_name: str) -> bool:
    counters["inductor"]["partitioned_scatter_guarded"] += 1
    decision = guard_bool(region)
    _artifact_log.debug(
        "partitioned_scatter: node=%s guard %s == %s", node_name, region, decision
    )
    return decision


def _guard_blocker(condition: torch.SymBool) -> str | None:
    """Why a guard on condition would not make Dynamo recompile the graph for
    a call where it changes, or None:

    - unbacked: a guard on an unbacked size fails the compile.
    - aot: AOTInductor compiles one graph for every size. Its frozen shape
      environment drops the guard but narrows the ranges of the sizes with it.
    - frozen: the same for a graph compiled after Dynamo has made its guards,
      as a backward compiled at its first call.
    - no_frame: no Dynamo frame checks the guards.
    - recompiles: the frame may not compile again: under
      torch._dynamo.config.error_on_recompile, or once it has compiled half
      of recompile_limit times. Each guarded scatter can double the graphs of
      a frame, and past the limit Dynamo runs the frame without compiling it.
      Dynamo compiles nothing under a fail_on_recompile or eager_on_recompile
      stance, so a stance set after warm-up keeps the guards of its graphs.
    - strict_range: a guard that narrows a range declared with
      mark_dynamic(min=, max=) fails the compile.

    The FX graph cache key holds the reasons that do not come from the graph,
    other than no_frame (guard_cache_key).
    """
    if has_free_unbacked_symbols(condition):
        return "unbacked"
    shape_env = condition.node.shape_env
    blocker = _frame_blocker(shape_env)
    if blocker is not None:
        return blocker
    strict = OrderedSet(symbol for symbol, _ in _strict_ranges(shape_env))
    if any(symbol in strict for symbol in condition.node.expr.free_symbols):
        return "strict_range"
    return None


def _frame_blocker(shape_env) -> str | None:
    """The reasons of _guard_blocker that hold for any condition on the sizes
    of shape_env."""
    if V.aot_compilation:
        return "aot"
    if shape_env is not None and shape_env.frozen:
        return "frozen"
    compile_id = torch._guards.CompileContext.current_compile_id()
    if shape_env is None or compile_id is None or compile_id.frame_compile_id is None:
        return "no_frame"
    if (
        torch._dynamo.config.error_on_recompile
        or compile_id.frame_compile_id >= torch._dynamo.config.recompile_limit // 2
    ):
        return "recompiles"
    return None


def _strict_ranges(shape_env) -> list[tuple[Any, Any]]:
    """(symbol, declared range) for each size that Dynamo's inputs declare
    with mark_dynamic(min=, max=), which no guard may narrow: the symbols of
    the size and of its replacement in shape_env, as a guard on the symbol
    that replaced it narrows it too. A range from maybe_mark_dynamic only
    warns."""
    ranges: list[tuple[Any, Any]] = []
    tracing_context = torch._guards.TracingContext.try_get()
    if tracing_context is None or shape_env is None:
        return ranges
    for context in list(tracing_context.tensor_to_context.values()):
        source = getattr(context, "tensor_source", None)
        constraints = getattr(context, "constraint_sizes", None)
        caches = getattr(context, "shape_env_to_source_to_symbol_cache", None)
        if source is None or not constraints or not caches:
            continue
        cache = caches.get(id(shape_env), {})
        for dim, constraint in enumerate(constraints):
            if not isinstance(constraint, StrictMinMaxConstraint):
                continue
            if constraint.warn_only:
                continue
            size_source = TensorPropertySource(source, TensorProperty.SIZE, dim)
            expr = cache.get(size_source.name)
            if expr is None:
                continue
            symbols = OrderedSet(expr.free_symbols)
            symbols.update(shape_env.replace(expr).free_symbols)
            ranges.extend((symbol, constraint.vr) for symbol in symbols)
    return ranges


def guard_cache_key(device_types: OrderedSet[str]) -> tuple[Any, ...]:
    """What _guard_blocker reads besides the graph and the Inductor config,
    for the FX graph cache key. A hit installs the guards of the cached
    graph again, so a graph compiled with a guard must not serve a compile
    where _guard_blocker refuses that guard. By default the pass rewrites
    only scatters on CUDA devices, and with partitioned_scatter_enabled=True
    those on every device but the CPU, so a graph on none of these devices
    needs no entry. Outside a frame nothing checks the guards, and the cache
    key APIs compute the key of torch.compile there, so a compile outside a
    frame has the key of the first compile of a frame."""
    enabled = config.partitioned_scatter_enabled
    if (enabled is not None and not enabled) or not _runtime_partitions_enabled():
        return ()
    if enabled is None:
        if "cuda" not in device_types or not _tuned_device_visible():
            return ()
    elif all(device == "cpu" for device in device_types):
        return ()
    # Graphs with no scatter keep the entry: the AOTAutograd key sees the
    # graph before decomposition and without its backward, so a check for
    # scatters there could miss one.
    tracing_context = torch._guards.TracingContext.try_get()
    fake_mode = tracing_context.fake_mode if tracing_context is not None else None
    shape_env = fake_mode.shape_env if fake_mode is not None else None
    blocker = _frame_blocker(shape_env)
    if blocker not in (None, "no_frame"):
        return (blocker,)
    ranges = _strict_ranges(shape_env)
    entries = OrderedSet((str(s), str(r.lower), str(r.upper)) for s, r in ranges)
    return tuple(sorted(entries))


def _tuned_device_visible() -> bool:
    """Whether the pass may see an NVIDIA device of compute capability 10.0
    or later. The cache key is computed outside the device context of the
    graph, so this reads every visible device, not the current one. Before
    CUDA is initialized it only counts the devices: reading a capability
    initializes CUDA, which fails in a process forked after CUDA started."""
    if torch.version.hip is not None or torch.cuda.device_count() == 0:
        return False
    return not torch.cuda.is_initialized() or any(
        _sm100_or_later(i) for i in range(torch.cuda.device_count())
    )


def _sm100_or_later(device: torch.device | int) -> bool:
    """An NVIDIA device of compute capability 10.0 or later, where the CUDA
    tuning has its measurements. Not a device that is absent, as with no
    visible GPU or a fake cuda:N past the device count."""
    index = device if isinstance(device, int) else device.index
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or (index is not None and index >= torch.cuda.device_count())
    ):
        return False
    return torch.cuda.get_device_capability(device) >= (10, 0)


def _scan_candidates(graph: fx.Graph, ctx: ScatterPassContext) -> None:
    """Cheap pre-scan for rewritable scatter ops, so the memory profile is only
    built when at least one op could qualify."""
    force: bool = config.partitioned_scatter_force
    cuda_only = config.partitioned_scatter_enabled is None

    for node in graph.nodes:
        if node.op != "call_function":
            continue
        if node.target in _SCATTER_ARGS:
            # index_put takes accumulate as a trailing arg; the masked op is always
            # accumulating.
            if node.target in _INDEX_PUT_TARGETS and (
                len(node.args) < 4 or node.args[3] is not True
            ):
                continue
        elif node.target in _SCATTER_REDUCE_TARGETS:
            if not _is_summing_scatter(node):
                continue
        elif node.target is _INDEX_ADD_TARGET:
            # alpha scales the source; the rewrite adds it unscaled.
            if node.kwargs.get("alpha", 1) != 1:
                continue
        else:
            continue

        # The default on CUDA builds: other devices keep the graph untouched.
        if cuda_only and not _on_tuned_cuda_device(node):
            continue

        ctx.n_candidates += 1
        candidate = _evaluate_candidate(node, force, ctx)
        if candidate is not None:
            ctx.candidates[node] = candidate


def _on_tuned_cuda_device(node: fx.Node) -> bool:
    """A scatter on an NVIDIA device of compute capability 10.0 or later. The
    CUDA tuning has measurements on B200 only."""
    input_node = node.args[0]
    val = input_node.meta.get("val") if isinstance(input_node, fx.Node) else None
    if not isinstance(val, torch.Tensor) or val.device.type != "cuda":
        return False
    return _sm100_or_later(val.device)


def _build_scatter_memory_state(graph: fx.Graph) -> "ScatterMemoryState | None":
    """
    Build a per-node peak-memory profile of the original graph.
    Returns None when no supported accelerator is available or the profile
    can't be built; the pass then runs unconstrained by the memory budget.
    """
    if not torch.cuda.is_available() and not torch.xpu.is_available():
        return None

    _, total_gpu = torch.accelerator.get_memory_info()

    floor_bytes: int = config.partitioned_scatter_non_model_floor_bytes
    allowed_peak = max(0, total_gpu - floor_bytes)

    def is_releasable(n: fx.Node) -> bool:
        return not n.name.startswith("primals")

    # build_memory_profile emits two entries per compute node: the first after
    # its allocations (the node-local peak, while last-use inputs are still
    # live) and the second after its deallocations. We key on the allocation
    # entry so the expanded scatter buffer is charged against the real peak.
    # Unbacked symbolic sizes have no optimization_hint, so sizing the profile
    # can raise. Memory gating is a heuristic, so fall back to running the pass
    # unconstrained rather than failing the compile.
    try:
        profile = build_memory_profile(graph, is_releasable)
    except Exception as e:
        _artifact_log.debug(
            "partitioned_scatter: build_memory_profile failed (%s), "
            "running without memory gating",
            e,
        )
        return None

    compute_nodes = [
        n for n in graph.nodes if n.op not in ("placeholder", "get_attr", "output")
    ]
    node_to_idx: dict[fx.Node, int] = {}
    peak_mem: list[int] = []
    for i, node in enumerate(compute_nodes):
        alloc_idx = 1 + 2 * i
        if alloc_idx >= len(profile):
            break
        node_to_idx[node] = i
        peak_mem.append(profile[alloc_idx])

    _artifact_log.debug(
        "partitioned_scatter: memory state built — "
        "graph_nodes=%d compute_nodes=%d "
        "total_gpu=%d MB floor=%d MB allowed_peak=%d MB",
        sum(1 for _ in graph.nodes),
        len(compute_nodes),
        total_gpu // 1_000_000,
        floor_bytes // 1_000_000,
        allowed_peak // 1_000_000,
    )

    return ScatterMemoryState(
        peak_mem_by_node=peak_mem,
        node_to_idx=node_to_idx,
        allowed_peak_bytes=allowed_peak,
        total_gpu_bytes=total_gpu,
        non_model_floor_bytes=floor_bytes,
    )


def _compute_num_partitions(
    available_bytes: int,
    output_size: int,
    element_bytes: int,
    min_p: int,
    max_p: int,
    writes_per_slot: float = 0,
    force: bool = False,
) -> int:
    """
    Return the largest power-of-2 P in [min_p, max_p] satisfying:
      1. Memory: output_size * element_bytes * (P - 1) <= available_bytes
      2. Traffic cap (skipped when force=True): P <= writes_per_slot, so the
         zero-fill and the reduction each move at most what the scatter itself
         does. min_p wins when writes_per_slot falls below it.

    Returns 0 if min_p doesn't fit. Power-of-2 is required by the bitwise-AND
    partition assignment.
    """
    if available_bytes <= 0 or output_size == 0 or element_bytes == 0:
        return 0

    max_raw = available_bytes / (output_size * element_bytes) + 1
    if max_raw < min_p:
        return 0

    p = 2 ** int(math.log2(max_raw))
    p = min(p, max_p)

    if not force and writes_per_slot > 0:
        traffic_cap = max(min_p, 2 ** int(math.log2(max(1, writes_per_slot))))
        p = min(p, traffic_cap)

    return p


def _max_partitions(candidate: ScatterCandidate) -> int:
    """max_partitions, or on CUDA builds 64 for a static output whose copies
    are small enough to zero and reduce at next to no cost. On B200, a 1-D
    index_add into 64 slots runs 2x faster with 64 partitions than with 16.
    The size hint of a dynamic output does not bound its size, so on CUDA
    builds it keeps max_partitions, and at most the copies that the
    unrolled partition sum adds."""
    max_p: int = config.partitioned_scatter_max_partitions
    if not _cuda_tuning():
        return max_p
    if candidate.dynamic_output:
        return min(max_p, _UNROLLED_SUM_MAX_PARTITIONS)
    copy_bytes = candidate.output_size * candidate.acc_dtype.itemsize
    if copy_bytes <= _SMALL_OUTPUT_BYTES:
        return max(max_p, _SMALL_OUTPUT_MAX_PARTITIONS)
    return max_p


def _widen_bytes(candidate: ScatterCandidate) -> int:
    """Bytes widening adds outside the expanded buffer: the values copy in
    acc_dtype, plus the width the peak's own output copy cannot credit."""
    if candidate.acc_dtype == candidate.dtype:
        return 0

    values_bytes = candidate.values_numel * candidate.acc_dtype.itemsize
    uncredited = candidate.acc_dtype.itemsize - candidate.dtype.itemsize
    return values_bytes + candidate.output_size * uncredited


def _overhead_bytes(candidate: ScatterCandidate, num_partitions: int) -> int:
    """Bytes the rewrite adds on top of the output the peak already counts."""
    copies = max(0, num_partitions - 1)
    expanded = candidate.output_size * candidate.acc_dtype.itemsize * copies
    return expanded + _widen_bytes(candidate)


def _check_memory(
    state: ScatterMemoryState,
    candidate: ScatterCandidate,
    force: bool = False,
) -> int:
    """
    Compute num_partitions for this candidate given the peak-memory profile.
    Returns num_partitions >= min_p, or 0 if the memory constraint cannot be met.
    """
    min_p = config.partitioned_scatter_min_partitions
    max_p = _max_partitions(candidate)

    idx = state.node_to_idx.get(candidate.output_node)
    if idx is None:
        # No profile entry means we cannot bound this scatter's peak, so fail
        # closed: granting max_p here would allocate max_p-1 extra copies of the
        # output with no memory check at all.
        return 0

    baseline = state.peak_mem_by_node[idx]
    # The widening is a fixed cost, so it comes off the budget before sizing P.
    charged = state.committed_overhead_bytes + _widen_bytes(candidate)
    available = state.allowed_peak_bytes - baseline - charged

    num_partitions = _compute_num_partitions(
        available,
        candidate.output_size,
        candidate.acc_dtype.itemsize,
        min_p,
        max_p,
        writes_per_slot=candidate.writes_per_slot,
        force=force,
    )

    if _artifact_log.isEnabledFor(logging.DEBUG):
        overhead = _overhead_bytes(candidate, num_partitions)
        _artifact_log.debug(
            "partitioned_scatter: memory check node=%s "
            "baseline_peak=%d MB committed=%d MB available=%d MB "
            "expanded_buffer_cost=%d MB num_partitions=%d "
            "total_gpu=%d MB floor=%d MB allowed_peak=%d MB",
            candidate.output_node.name,
            baseline // 1_000_000,
            state.committed_overhead_bytes // 1_000_000,
            available // 1_000_000,
            overhead // 1_000_000,
            num_partitions,
            state.total_gpu_bytes // 1_000_000,
            state.non_model_floor_bytes // 1_000_000,
            state.allowed_peak_bytes // 1_000_000,
        )

    return num_partitions


def _resolve_numel(numel: Any) -> int | None:
    """Resolve numel to a concrete int, handling SymInt via optimization_hint.

    With run-time partitions, a SymInt resolves to its hint. A guard or the
    partition count of each call checks the gates on the actual sizes
    (_decide_region), and Inductor tunes the kernels at the hints: a rewrite
    whose gates pass only above the hint would run one partition there, and
    its partition sum would be tuned for one partition.
    """
    if isinstance(numel, torch.SymInt):
        hint = optimization_hint(numel)
        if hint is None:
            return None
        if _runtime_partitions_enabled():
            return hint
        return hint * 2  # 2× safety margin for dynamic shapes
    return int(numel)


def _validate_memory(match: Match, ctx: ScatterPassContext, force: bool) -> bool:
    """
    Second-stage gate (the memory budget) for a matched scatter node.

    The cheap gates already ran in the pre-scan; here we only look up the
    surviving candidate, size the partition count against the memory budget
    and, once the candidate passes, install the guard of its pending region.
    """
    output_node = match.output_node()
    candidate = ctx.candidates.get(output_node)
    if candidate is None:
        # Node failed a cheap gate in the pre-scan (already recorded).
        return False

    min_p: int = config.partitioned_scatter_min_partitions
    max_p = _max_partitions(candidate)

    if ctx.memory is not None:
        num_partitions = _check_memory(ctx.memory, candidate, force=force)
    else:
        num_partitions = _compute_num_partitions(
            available_bytes=2**62,
            output_size=candidate.output_size,
            element_bytes=candidate.acc_dtype.itemsize,
            min_p=min_p,
            max_p=max_p,
            writes_per_slot=candidate.writes_per_slot,
            force=force,
        )

    if num_partitions < min_p:
        _record_skip(
            ctx,
            "memory_budget",
            output_node.name,
            f"num_partitions={num_partitions} min={min_p}",
        )
        return False

    hint_partitions = num_partitions
    if _cuda_tuning():
        copy_bytes = candidate.output_size * candidate.acc_dtype.itemsize
        max_bytes = _max_buffer_bytes()
        copies = max_bytes // copy_bytes
        # Largest power of 2 that fits, as num_partitions has to be one.
        hint_partitions = min(num_partitions, (1 << copies.bit_length()) >> 1)
        if hint_partitions < min_p:
            _record_skip(
                ctx,
                "memory_cap",
                output_node.name,
                f"copy_bytes={copy_bytes} max_bytes={max_bytes}",
            )
            return False
        # A dynamic output meets the cap on its actual size, in
        # _runtime_partitions.
        if not candidate.dynamic_output:
            num_partitions = hint_partitions

    if candidate.pending_region is not None:
        candidate.guarded = _install_guard(candidate.pending_region, output_node.name)

    candidate.num_partitions = num_partitions
    candidate.hint_partitions = hint_partitions

    if _artifact_log.isEnabledFor(logging.DEBUG):
        _artifact_log.debug(
            "partitioned_scatter: APPLY node=%s "
            "num_partitions=%d scatter_dim=%d "
            "contention_ratio=%.1f (index_size=%d / scatter_dim_size=%d) "
            "output_size=%d dtype=%s%s",
            output_node.name,
            num_partitions,
            candidate.scatter_dim,
            candidate.contention_ratio,
            candidate.index_size,
            candidate.scatter_dim_size,
            candidate.output_size,
            candidate.dtype,
            " [force]" if force else "",
        )

    return True


def _as_dtype(tensor, dtype: torch.dtype):
    """Cast only when the dtype differs, to keep identity converts out of the graph."""
    if tensor.dtype == dtype:
        return tensor
    return torch.ops.prims.convert_element_type.default(tensor, dtype)


def _expanded_zeros(
    input_tensor, scatter_dim: int, num_partitions: int, acc_dtype: torch.dtype
):
    """Zero buffer holding one copy of the output per partition along scatter_dim."""
    expanded_shape = list(input_tensor.shape)
    expanded_shape[scatter_dim] *= num_partitions
    buffer = torch.ops.aten.full.default(
        expanded_shape,
        0,
        dtype=acc_dtype,
        layout=torch.strided,
        device=input_tensor.device,
        pin_memory=False,
    )
    return expanded_shape, buffer


def _sum_partitions(
    input_tensor,
    scattered_buffer,
    expanded_shape: list,
    scatter_dim: int,
    num_partitions: int,
    dim_size,
    dtype,
    max_partitions: int,
):
    """Split scatter_dim into [num_partitions, dim_size], sum it away,
    accumulate. max_partitions is the static bound of num_partitions."""
    reduce_shape = list(expanded_shape)
    reduce_shape[scatter_dim] = num_partitions
    reduce_shape.insert(scatter_dim + 1, dim_size)
    reshaped = torch.ops.aten.view.default(scattered_buffer, reduce_shape)

    if (
        _cuda_tuning()
        and max_partitions <= _UNROLLED_SUM_MAX_PARTITIONS
        and scattered_buffer.dtype.is_floating_point
    ):
        # Inductor lowers a sum over the leading partition dimension to a
        # persistent reduction that runs about 2.5x slower on B200 than one
        # pointwise kernel with a load per copy. Tuned at the size hints, it
        # is slower still on fewer copies: 233 us for one 64 MiB copy that
        # masked loads sum in 31 us. The 64 copies of a small output reduce
        # faster as a reduction.
        count = num_partitions
        if not isinstance(num_partitions, int):
            # Copies past a run-time num_partitions read as zeros: masked
            # loads, which read no memory.
            pad = [0, 0] * (len(reduce_shape) - 1 - scatter_dim)
            pad += [0, max_partitions - num_partitions]
            reshaped = torch.ops.aten.constant_pad_nd.default(reshaped, pad, 0.0)
            count = max_partitions
        copies = [
            torch.ops.aten.select.int(reshaped, scatter_dim, p) for p in range(count)
        ]
        reduced = functools.reduce(operator.add, copies)
    # Preserve dtype for integer types that don't promote during sum
    elif dtype in (torch.int8, torch.int16, torch.int32, torch.uint8):
        reduced = torch.ops.aten.sum.dim_IntList(reshaped, [scatter_dim], dtype=dtype)
    else:
        reduced = torch.ops.aten.sum.dim_IntList(reshaped, [scatter_dim])

    # Partials are wider than the output, so round only after summing them.
    if reduced.dtype != dtype:
        widened = _as_dtype(input_tensor, reduced.dtype)
        return _as_dtype(widened + reduced, dtype)

    return input_tensor + reduced


def _merged_index_dtype(candidate: ScatterCandidate, input_tensor) -> torch.dtype:
    """int32 when every offset into the expanded buffer fits it. The index
    arithmetic of the scatter kernel, Inductor's bounds check included, then
    runs in 32 bits."""
    numel = candidate.num_partitions * input_tensor.numel()
    return torch.int32 if statically_known_true(numel < 2**31) else torch.int64


def _partition_index(
    index, partition_ids, dim_size, merged_size, mode: str, dtype: torch.dtype
):
    """The index of each write into the expanded buffer: bounded as the op
    being rewritten bounds it, then offset into its partition. Bounds checks
    see merged_size, so an index outside the output must not reach the copy
    of another partition:

    - "wrap" (index_put): an index outside [-dim_size, dim_size) goes to
      merged_size, where Inductor's bounds check fails as without the rewrite.
    - "nowrap" (scatter_add, and an aten.index_add, which Inductor leaves to
      its eager kernel): the same for [0, dim_size).
    - "clamp" (masked accumulate): clamped into [-dim_size, dim_size - 1], as
      the op clamps it.

    A negative index in range lands on its wrapped row of the previous
    partition, or, from partition 0, on a negative merged index that the op
    wraps into the last partition: the sum over partitions is the same. The
    range check reads the index before the cast to dtype, which could
    truncate an out-of-range value into range.
    """
    in_range = None
    if mode == "clamp":
        index = torch.ops.aten.clamp.default(index, -dim_size, dim_size - 1)
    else:
        lower = -dim_size if mode == "wrap" else 0
        in_range = torch.ops.aten.logical_and.default(index >= lower, index < dim_size)
    shifted = _as_dtype(index, dtype) + partition_ids * dim_size
    if in_range is None:
        return shifted
    past_the_end = torch.ops.aten.full.default(
        [], merged_size, dtype=dtype, device=index.device, pin_memory=False
    )
    return torch.ops.aten.where.self(in_range, shifted, past_the_end)


def _runtime_index(index, dim_size, mode: str, dtype: torch.dtype, offsets=None, dim=0):
    """The index along dimension dim of an expanded buffer of a run-time
    number of copies, for a scatter that neither checks nor wraps it (see
    _unchecked_scatter): the size of that buffer is an expression of the
    sizes, and a bounds check against it would compute it in every thread.

    Inductor checks the index against dim_size instead, where it indexes the
    rows of the output: "wrap" as index_put, "nowrap" as gather, which does
    not wrap a negative index. An index out of range of the op goes to
    dim_size, where that check fails, so that the check runs in dtype.
    "clamp" clamps the index as the masked accumulate does. offsets, the
    partition of each write times dim_size, are added after the check."""
    if mode == "clamp":
        index = torch.ops.aten.clamp.default(index, -dim_size, dim_size - 1)
        index = _as_dtype(index, dtype)
        index = torch.where(index < 0, index + dim_size, index)
    else:
        lower = -dim_size if mode == "wrap" else 0
        in_range = torch.ops.aten.logical_and.default(index >= lower, index < dim_size)
        past_the_end = torch.ops.aten.full.default(
            [], dim_size, dtype=dtype, device=index.device, pin_memory=False
        )
        index = torch.ops.aten.where.self(
            in_range, _as_dtype(index, dtype), past_the_end
        )
        rows = torch.ops.prims.iota.default(
            dim_size,
            start=0,
            step=1,
            dtype=dtype,
            device=index.device,
            requires_grad=False,
        )
        if mode == "wrap":
            index = torch.ops.aten.index.Tensor(rows, [index])
        else:
            shape = [1] * index.dim()
            shape[dim] = dim_size
            sizes = list(index.shape)
            sizes[dim] = dim_size
            rows = torch.ops.aten.view.default(rows, shape)
            rows = torch.ops.aten.expand.default(rows, sizes)
            index = torch.ops.aten.gather.default(rows, dim, index)
    if offsets is not None:
        index = index + offsets
    # Not negative, so the scatter adds no wrap.
    return torch.ops.aten.clamp_min.default(index, 0)


def _unchecked_scatter(buffer, indices, values, mask=None):
    """index_put accumulate into an expanded buffer of a run-time number of
    copies, for indices from _runtime_index."""
    if mask is not None:
        values = torch.where(mask, values, 0)
    return torch.ops.aten._unsafe_index_put.default(buffer, indices, values, True)


def _copies(candidate: ScatterCandidate, num_partitions, input_tensor):
    """The number of copies of the output in the expanded buffer. A static
    output keeps candidate.num_partitions copies, and a run-time
    num_partitions only picks the copies that the writes use: the buffer, its
    bounds check and the partition sum stay static. A dynamic output holds
    the run-time num_partitions copies, which the buffer cap bounds on its
    actual size."""
    if isinstance(input_tensor.numel(), torch.SymInt):
        return num_partitions
    return candidate.num_partitions


def _decompositions_keeping_unchecked_index_put() -> dict[Any, Any]:
    """Inductor's decompositions, except the one that turns _unsafe_index_put
    into the index_put that checks its indices."""
    decompositions = dict(select_decomp_table())
    decompositions.pop(aten._unsafe_index_put.default, None)
    return decompositions


def _partition_ids(operation_ids, num_partitions, row_sizes, dtype: torch.dtype):
    """(op_id // B) & (P - 1) in dtype, to keep B neighbouring writes in one
    partition. row_sizes are the sizes that the elements of one write span
    after the indexed dimensions, the innermost ones of the iteration. On CUDA
    builds, B is 512 when they are all 1, so that consecutive elements are
    consecutive writes, and 4 otherwise; other builds use B = 1. A write of a
    row already keeps a warp's atomics in one copy, and blocks of a few rows
    still spread runs of equal indices over the partitions. On B200, block
    grouping makes a 1-D index_add into 64 slots 1.55x faster, and 4 rows take
    a [494, 64] scatter whose index interleaves 6 features from 2.09 ms with 1
    row to 1.54 ms. A mask rather than a remainder: with a run-time P, a
    remainder per element made a [4096, 64] scatter 1.45x slower on B200. The
    cast keeps the low bits that the mask reads."""
    one_element = all(statically_known_true(sym_eq(size, 1)) for size in row_sizes)
    block_size = 1
    if _cuda_tuning():
        block_size = _ONE_ELEMENT_BLOCK_SIZE if one_element else _ROW_BLOCK_SIZE
    if block_size > 1:
        operation_ids = torch.ops.aten.div.Scalar_mode(
            operation_ids, block_size, rounding_mode="floor"
        )
    operation_ids = _as_dtype(operation_ids, dtype)
    return torch.ops.aten.bitwise_and.Scalar(operation_ids, num_partitions - 1)


def _runtime_partitions_enabled() -> bool:
    """Run-time partitions on CUDA builds, except under the FX wrapper. It
    launches kernels through the Triton JIT, which turns a size argument of 1
    into a constant, and the gates of the partition count are 0 or 1."""
    return _cuda_tuning() and not config.fx_wrapper


def _runtime_partitions(
    candidate: ScatterCandidate,
    writes,
    slots,
    output_numel,
    traffic=None,
):
    """The partition count of each call, as an expression of the sizes. It
    only enters buffer sizes and kernel arguments, so it costs no recompile.

    In a guarded graph (_decide_region), every call passes the gates and fits
    min_partitions copies. The count starts at min_partitions and doubles up
    to num_partitions while the copies of a dynamic output fit the buffer cap
    and the sizes pass the traffic cap (writes over slots, unless traffic
    gives other ones). A static output with no traffic cap to check keeps
    num_partitions.

    Otherwise the compile-time gates saw size hints. The count is then
    num_partitions while the actual sizes pass min_index_size, the
    contention ratio (writes over slots) and the traffic cap, and 1 when
    they do not. Gates on static sizes already passed exactly, and force
    skips the gates. A gate on an unbacked size keeps the result of its
    hint: the wrapper cannot compute it before the kernels. The buffer cap of
    a dynamic output lowers the count to the largest power of 2, at most
    num_partitions, whose copies fit, and to 1 when 2 copies do not fit.

    The count of a dynamic output stops at the largest power of 2 up to
    num_partitions, which need not be one. Each step is 0 or 1, from
    _at_least, so Inductor can bound the count by num_partitions: the
    expanded buffer then needs no guard for 32-bit indexing where the range
    of the output size bounds it.
    """
    num_partitions = candidate.num_partitions
    if num_partitions < 2:
        return num_partitions
    traffic_sizes = _traffic_sizes(num_partitions, writes, slots, traffic)
    if candidate.guarded:
        count = _guarded_partitions(candidate, output_numel, traffic_sizes)
    else:
        count = _hinted_partitions(
            candidate, writes, slots, output_numel, traffic_sizes
        )
    if isinstance(count, torch.SymInt) and count.node.maybe_as_int() is None:
        candidate.runtime_partitions = True
        return count
    return int(count)


def _traffic_sizes(num_partitions: int, writes, slots, traffic):
    """The writes and slots of the traffic cap of num_partitions, or None
    where it cannot bind: under force, at min_partitions, which wins over the
    traffic cap at compile time too, and on the contention sizes for a
    num_partitions within the contention ratio, which implies it."""
    if config.partitioned_scatter_force:
        return None
    if num_partitions <= config.partitioned_scatter_min_partitions:
        return None
    ratio = _contention_ratio()
    if traffic is None and ratio is not None and num_partitions <= ratio:
        return None
    return traffic or (writes, slots)


def _guarded_partitions(candidate: ScatterCandidate, output_numel, traffic_sizes):
    """The count of a guarded graph, from min_partitions up, see
    _runtime_partitions. A traffic cap on an unbacked size keeps the result
    of its hint, num_partitions."""
    num_partitions = candidate.num_partitions
    if traffic_sizes is not None and (
        has_free_unbacked_symbols(traffic_sizes)
        or not any(isinstance(size, torch.SymInt) for size in traffic_sizes)
    ):
        traffic_sizes = None
    copy_bytes = None
    if isinstance(output_numel, torch.SymInt):
        copy_bytes = output_numel * candidate.acc_dtype.itemsize
    if copy_bytes is None and traffic_sizes is None:
        return num_partitions

    count = step = min(_min_partitions(), num_partitions)
    while 2 * step <= num_partitions:
        doubles = 1
        if copy_bytes is not None:
            doubles = doubles * _at_least(_max_buffer_bytes(), 2 * step * copy_bytes)
        if traffic_sizes is not None:
            traffic_writes, traffic_slots = traffic_sizes
            doubles = doubles * _at_least(traffic_writes, 2 * step * traffic_slots)
        count = count + step * doubles
        step *= 2
    return count


def _hinted_partitions(
    candidate: ScatterCandidate, writes, slots, output_numel, traffic_sizes
):
    """The count of a graph whose gates read the size hints, see
    _runtime_partitions."""
    num_partitions = candidate.num_partitions
    min_index_size = max(1, config.partitioned_scatter_min_index_size)
    gates = []
    if not config.partitioned_scatter_force:
        contended = _contended_writes(slots)
        if contended is None:
            return 1
        gates.append((writes, torch.sym_max(min_index_size, contended)))
        if traffic_sizes is not None:
            traffic_writes, traffic_slots = traffic_sizes
            gates.append((traffic_writes, num_partitions * traffic_slots))

    passed = 1
    for value, threshold in gates:
        if has_free_unbacked_symbols((value, threshold)):
            continue
        if isinstance(value, torch.SymInt) or isinstance(threshold, torch.SymInt):
            passed = passed * _at_least(value, threshold)

    capped = num_partitions
    if isinstance(output_numel, torch.SymInt):
        copy_bytes = output_numel * candidate.acc_dtype.itemsize
        # One step per doubling: 1 + 1 + 2 + ... while 2 * step copies fit.
        capped = 1
        step = 1
        while 2 * step <= num_partitions:
            capped = capped + step * _at_least(
                _max_buffer_bytes(), 2 * step * copy_bytes
            )
            step *= 2
    return 1 + (capped - 1) * passed


def _at_least(value, threshold):
    """1 if value >= max(threshold, 1) else 0, adding no guard: a constant
    where the ranges of the sizes decide it, else min(1, value // threshold).
    Inductor bounds that by 1, and computes the floor division on the host,
    to pass it to a kernel as one scalar argument, as it can prove its sign.
    A size like (n + 1) * cols with n an integer input has no provable sign
    once expanded, so both operands are bounded explicitly."""
    threshold = torch.sym_max(threshold, 1)
    value = torch.sym_max(value, 0)
    if statically_known_true(value >= threshold):
        return 1
    if statically_known_false(value >= threshold):
        return 0
    return torch.sym_min(1, value // threshold)


def _replace(match: Match, repl, example_args: list[Any]) -> None:
    """Trace repl into the graph. A run-time num_partitions is a size that may
    be 1: size-oblivious reasoning keeps the checks of the trace (contiguity,
    broadcasting) from guarding on it, so it adds no guard."""
    if not _runtime_partitions_enabled():
        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(repl, example_args)
        return
    trace_fn = functools.partial(
        fwd_only, get_decomp_fn=_decompositions_keeping_unchecked_index_put
    )
    # _config installs patch at import, without the typing stub other config
    # modules import.
    # pyrefly: ignore [missing-attribute]
    with fx_config.patch(backed_size_oblivious=True):
        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(repl, example_args, trace_fn=trace_fn)


def _commit(ctx: ScatterPassContext, candidate: ScatterCandidate) -> None:
    """Charge this scatter's overhead so later candidates see a smaller budget."""
    if ctx.memory is not None:
        ctx.memory.committed_overhead_bytes += _overhead_bytes(
            candidate, candidate.hint_partitions
        )

    ctx.n_applied += 1
    ctx.applied_partitions.append(candidate.num_partitions)
    counters["inductor"]["partitioned_scatter_applied"] += 1
    if candidate.indices is not None:
        counters["inductor"]["partitioned_scatter_applied_multi_index"] += 1
    if candidate.runtime_partitions:
        counters["inductor"]["partitioned_scatter_runtime_partitions"] += 1


def _create_replacement(
    match: Match, ctx: ScatterPassContext, input_tensor, indices, values
) -> None:
    """Replace a high-contention index_put, index_add, or masked accumulate."""
    candidate = ctx.candidates[match.output_node()]
    if candidate.indices is not None:
        _create_multi_index_replacement(match, ctx, candidate, input_tensor, values)
        return
    scatter_dim = candidate.scatter_dim
    index_node = candidate.index_node
    acc_dtype = candidate.acc_dtype
    unmasked_mode = (
        "nowrap" if match.output_node().target is _INDEX_ADD_TARGET else "wrap"
    )

    def scatter(input_tensor, index_node, values, mask):
        dim_size = input_tensor.shape[scatter_dim]
        num_operations = index_node.numel()

        # Flatten multi-dimensional indices to 1-D
        if len(index_node.shape) > 1:
            flat_index = index_node.reshape(num_operations)
            values_ndim = len(index_node.shape)
            flat_values = values.reshape(
                [num_operations] + list(values.shape[values_ndim:])
            )
            if mask is not None:
                # The mask need only broadcast against values: right-align it and
                # give it the index's leading shape so it flattens the same way.
                mask = mask.reshape(
                    [1] * (values.dim() - mask.dim()) + list(mask.shape)
                )
                mask = mask.expand(
                    list(index_node.shape) + list(mask.shape[values_ndim:])
                )
                mask = mask.reshape([num_operations] + list(mask.shape[values_ndim:]))
        else:
            flat_index = index_node
            flat_values = values

        num_partitions = candidate.num_partitions
        if _runtime_partitions_enabled():
            num_partitions = _runtime_partitions(
                candidate,
                writes=num_operations,
                slots=dim_size,
                output_numel=input_tensor.numel(),
            )

        operation_ids = torch.ops.prims.iota.default(
            num_operations,
            start=0,
            step=1,
            dtype=torch.int64,
            device=flat_index.device,
            requires_grad=False,
        )
        dtype = _merged_index_dtype(candidate, input_tensor)
        row_sizes = list(input_tensor.shape[scatter_dim + 1 :])
        partition_ids = _partition_ids(operation_ids, num_partitions, row_sizes, dtype)

        copies = _copies(candidate, num_partitions, input_tensor)
        expanded_shape, expanded_buffer = _expanded_zeros(
            input_tensor, scatter_dim, copies, acc_dtype
        )
        flat_values = _as_dtype(flat_values, acc_dtype)

        mode = unmasked_mode if mask is None else "clamp"
        if isinstance(copies, torch.SymInt):
            adjusted_index = _runtime_index(
                flat_index, dim_size, mode, dtype, partition_ids * dim_size
            )
        else:
            adjusted_index = _partition_index(
                flat_index,
                partition_ids,
                dim_size,
                expanded_shape[scatter_dim],
                mode,
                dtype,
            )

        if isinstance(indices, (list, tuple)):
            adjusted_indices = [
                adjusted_index if i == scatter_dim else idx
                for i, idx in enumerate(indices)
            ]
        else:
            adjusted_indices = [adjusted_index]

        if isinstance(copies, torch.SymInt):
            scattered_buffer = _unchecked_scatter(
                expanded_buffer, adjusted_indices, flat_values, mask
            )
        elif mask is None:
            scattered_buffer = torch.ops.aten.index_put.default(
                expanded_buffer, adjusted_indices, flat_values, True
            )
        else:
            # Keep the masked op rather than folding the mask into the values:
            # it clamps the out-of-range indices masked-off lanes may carry.
            scattered_buffer = _MASKED_INDEX_PUT_TARGET(
                expanded_buffer, mask, adjusted_indices, flat_values
            )

        return _sum_partitions(
            input_tensor,
            scattered_buffer,
            expanded_shape,
            scatter_dim,
            copies,
            dim_size,
            input_tensor.dtype,
            candidate.num_partitions,
        )

    mask_node = candidate.mask_node
    if mask_node is None:
        # replace_by_example traces by arity, so the mask cannot just default.
        def repl(input_tensor, index_node, values):  # type: ignore[misc]
            return scatter(input_tensor, index_node, values, None)

        example_args = [input_tensor, index_node, values]
    else:
        repl = scatter  # type: ignore[assignment]
        example_args = [input_tensor, index_node, values, mask_node]

    _replace(match, repl, example_args)
    _commit(ctx, candidate)


def _create_multi_index_replacement(
    match: Match,
    ctx: ScatterPassContext,
    candidate: ScatterCandidate,
    input_tensor,
    values,
) -> None:
    """Replace an index_put that indexes several dimensions, out[i, j] += v.

    The scatter_dim index gains the partition offset and the broadcast shape
    of the index tensors, so the indexing keeps its dimensions and the values
    broadcast exactly as before. The scatter into a run-time number of copies
    checks no index, so _runtime_index checks the other indices too.
    """
    if candidate.indices is None:
        raise AssertionError("expected the indices of a multi-index scatter")
    indices = candidate.indices
    positions = [d for d, idx in enumerate(indices) if idx is not None]
    scatter_dim = candidate.scatter_dim
    acc_dtype = candidate.acc_dtype
    adjacent = positions == list(range(positions[0], positions[-1] + 1))

    def scatter(input_tensor, values, mask, *index_tensors):
        dim_size = input_tensor.shape[scatter_dim]
        index_shape = _broadcast_index_shape([t.shape for t in index_tensors])
        if index_shape is None:
            raise AssertionError("index shapes no longer broadcast statically")
        num_operations = _prod(index_shape)

        num_partitions = candidate.num_partitions
        if _runtime_partitions_enabled():
            slots = _prod(input_tensor.shape[d] for d in positions)
            num_partitions = _runtime_partitions(
                candidate,
                writes=num_operations,
                slots=slots,
                output_numel=input_tensor.numel(),
            )

        operation_ids = torch.ops.prims.iota.default(
            num_operations,
            start=0,
            step=1,
            dtype=torch.int64,
            device=index_tensors[0].device,
            requires_grad=False,
        )
        # The values iterate the dimensions of one write innermost: those
        # after the indexed ones, or all the others when non-adjacent index
        # tensors put their broadcast shape first.
        row_sizes = [
            size
            for d, size in enumerate(input_tensor.shape)
            if (d > positions[-1] if adjacent else d not in positions)
        ]
        dtype = _merged_index_dtype(candidate, input_tensor)
        partition_ids = torch.ops.aten.view.default(
            _partition_ids(operation_ids, num_partitions, row_sizes, dtype),
            list(index_shape),
        )

        copies = _copies(candidate, num_partitions, input_tensor)
        expanded_shape, expanded_buffer = _expanded_zeros(
            input_tensor, scatter_dim, copies, acc_dtype
        )
        mode = "wrap" if mask is None else "clamp"
        adjusted_indices: list[Any] = [None] * len(indices)
        for d, index in zip(positions, index_tensors):
            adjusted_indices[d] = index
        if isinstance(copies, torch.SymInt):
            for d in positions:
                offsets = partition_ids * dim_size if d == scatter_dim else None
                adjusted_indices[d] = _runtime_index(
                    adjusted_indices[d], input_tensor.shape[d], mode, dtype, offsets
                )
        else:
            adjusted_indices[scatter_dim] = _partition_index(
                adjusted_indices[scatter_dim],
                partition_ids,
                dim_size,
                expanded_shape[scatter_dim],
                mode,
                dtype,
            )

        values = _as_dtype(values, acc_dtype)
        if isinstance(copies, torch.SymInt):
            scattered_buffer = _unchecked_scatter(
                expanded_buffer, adjusted_indices, values, mask
            )
        elif mask is None:
            scattered_buffer = torch.ops.aten.index_put.default(
                expanded_buffer, adjusted_indices, values, True
            )
        else:
            scattered_buffer = _MASKED_INDEX_PUT_TARGET(
                expanded_buffer, mask, adjusted_indices, values
            )

        return _sum_partitions(
            input_tensor,
            scattered_buffer,
            expanded_shape,
            scatter_dim,
            copies,
            dim_size,
            input_tensor.dtype,
            candidate.num_partitions,
        )

    index_nodes = [indices[d] for d in positions]
    mask_node = candidate.mask_node
    if mask_node is None:

        def repl(input_tensor, values, *index_tensors):  # type: ignore[misc]
            return scatter(input_tensor, values, None, *index_tensors)

        example_args = [input_tensor, values, *index_nodes]
    else:
        repl = scatter  # type: ignore[assignment]
        example_args = [input_tensor, values, mask_node, *index_nodes]

    _replace(match, repl, example_args)
    _commit(ctx, candidate)


def _create_scatter_reduce_replacement(
    match: Match, ctx: ScatterPassContext, input_tensor, values
) -> None:
    """Replace a high-contention scatter_add / scatter_reduce(sum)."""
    candidate = ctx.candidates[match.output_node()]
    scatter_dim = candidate.scatter_dim
    index_node = candidate.index_node
    acc_dtype = candidate.acc_dtype

    def repl(input_tensor, index, values):
        dim_size = input_tensor.shape[scatter_dim]

        # Writes only collide along scatter_dim, so partition on that position.
        num_operations = index.shape[scatter_dim]
        num_partitions = candidate.num_partitions
        if _runtime_partitions_enabled():
            num_partitions = _runtime_partitions(
                candidate,
                writes=num_operations,
                slots=dim_size,
                output_numel=input_tensor.numel(),
                traffic=(index.numel(), input_tensor.numel()),
            )

        operation_ids = torch.ops.prims.iota.default(
            num_operations,
            start=0,
            step=1,
            dtype=torch.int64,
            device=index.device,
            requires_grad=False,
        )
        # The iteration runs over the index, whose dimensions after
        # scatter_dim are innermost.
        dtype = _merged_index_dtype(candidate, input_tensor)
        row_sizes = list(index.shape[scatter_dim + 1 :])
        partition_ids = _partition_ids(operation_ids, num_partitions, row_sizes, dtype)
        broadcast_shape = [1] * len(index.shape)
        broadcast_shape[scatter_dim] = num_operations
        partition_ids = torch.ops.aten.view.default(partition_ids, broadcast_shape)
        copies = _copies(candidate, num_partitions, input_tensor)
        expanded_shape, expanded_buffer = _expanded_zeros(
            input_tensor, scatter_dim, copies, acc_dtype
        )
        values = _as_dtype(values, acc_dtype)
        if isinstance(copies, torch.SymInt):
            # index_put with an index per dimension: the others index the
            # positions of the index, from which scatter_add also reads a
            # source larger than the index.
            positions = [
                _positions(index, d, torch.int64 if d == scatter_dim else dtype)
                for d in range(index.dim())
            ]
            if not _same_shape(values, index):
                values = torch.ops.aten.index.Tensor(values, positions)
            indices: list[Any] = list(positions)
            indices[scatter_dim] = _runtime_index(
                index, dim_size, "nowrap", dtype, partition_ids * dim_size, scatter_dim
            )
            scattered_buffer = _unchecked_scatter(expanded_buffer, indices, values)
        else:
            adjusted_index = _partition_index(
                index,
                partition_ids,
                dim_size,
                expanded_shape[scatter_dim],
                "nowrap",
                dtype,
            )
            # Summing onto a zero buffer, so scatter_add serves all three
            # source ops.
            scattered_buffer = torch.ops.aten.scatter_add.default(
                expanded_buffer, scatter_dim, adjusted_index, values
            )

        return _sum_partitions(
            input_tensor,
            scattered_buffer,
            expanded_shape,
            scatter_dim,
            copies,
            dim_size,
            input_tensor.dtype,
            candidate.num_partitions,
        )

    _replace(match, repl, [input_tensor, index_node, values])
    _commit(ctx, candidate)


def _build_pattern_pass(ctx: ScatterPassContext) -> PatternMatcherPass:
    """
    Construct a per-invocation PatternMatcherPass whose callbacks close over
    `ctx`, avoiding module-level global state (which is unsafe under concurrent
    compilation).
    """
    patterns = PatternMatcherPass(pass_name="partitioned_scatter_optimization")
    force: bool = config.partitioned_scatter_force

    def extra_check(match: Match) -> bool:
        return _validate_memory(match, ctx, force)

    def replacement(match: Match, input_tensor, indices, values) -> None:
        _create_replacement(match, ctx, input_tensor, indices, values)

    def masked_replacement(match: Match, input_tensor, mask, indices, values) -> None:
        _create_replacement(match, ctx, input_tensor, indices, values)

    for target in _INDEX_PUT_TARGETS:
        register_graph_pattern(
            CallFunction(target, Arg(), Arg(), Arg(), True),
            extra_check=extra_check,
            pass_dict=patterns,  # type: ignore[arg-type]
        )(replacement)

    # No trailing True to match: this op is always accumulating.
    register_graph_pattern(
        CallFunction(_MASKED_INDEX_PUT_TARGET, Arg(), Arg(), Arg(), Arg()),
        extra_check=extra_check,
        pass_dict=patterns,  # type: ignore[arg-type]
    )(masked_replacement)

    def index_add_replacement(match: Match, input_tensor, values) -> None:
        # index_add is index_put accumulate with the 1-D index at dim.
        candidate = ctx.candidates[match.output_node()]
        indices = [None] * candidate.scatter_dim + [candidate.index_node]
        _create_replacement(match, ctx, input_tensor, indices, values)

    register_graph_pattern(
        CallFunction(_INDEX_ADD_TARGET, Arg(), Ignored(), Ignored(), Arg()),
        extra_check=extra_check,
        pass_dict=patterns,  # type: ignore[arg-type]
    )(index_add_replacement)

    def scatter_reduce_replacement(match: Match, input_tensor, values) -> None:
        _create_scatter_reduce_replacement(match, ctx, input_tensor, values)

    # dim is Ignored() because the replacement takes the normalized one off the
    # candidate; _is_summing_scatter already vetted reduce/include_self. By
    # post-grad scatter_reduce carries reduce positionally, scatter.reduce as a
    # kwarg.
    for scatter_pattern in (
        CallFunction(aten.scatter_add.default, Arg(), Ignored(), Ignored(), Arg()),
        CallFunction(
            aten.scatter_reduce.two, Arg(), Ignored(), Ignored(), Arg(), Ignored()
        ),
        CallFunction(
            aten.scatter.reduce, Arg(), Ignored(), Ignored(), Arg(), reduce=Ignored()
        ),
    ):
        register_graph_pattern(
            scatter_pattern,
            extra_check=extra_check,
            pass_dict=patterns,  # type: ignore[arg-type]
        )(scatter_reduce_replacement)

    return patterns


def _log_summary(ctx: ScatterPassContext) -> None:
    if ctx.n_candidates == 0:
        return

    if ctx.memory is not None:
        log.info(
            "partitioned_scatter: candidates=%d applied=%d skipped=%d "
            "partitions_per_op=%s "
            "skip_breakdown=%s "
            "total_gpu=%d MB floor=%d MB allowed_peak=%d MB",
            ctx.n_candidates,
            ctx.n_applied,
            ctx.n_candidates - ctx.n_applied,
            ctx.applied_partitions,
            dict(ctx.skip_reasons),
            ctx.memory.total_gpu_bytes // 1_000_000,
            ctx.memory.non_model_floor_bytes // 1_000_000,
            ctx.memory.allowed_peak_bytes // 1_000_000,
        )
    else:
        log.info(
            "partitioned_scatter: candidates=%d applied=%d skipped=%d "
            "partitions_per_op=%s skip_breakdown=%s (no memory state)",
            ctx.n_candidates,
            ctx.n_applied,
            ctx.n_candidates - ctx.n_applied,
            ctx.applied_partitions,
            dict(ctx.skip_reasons),
        )


def partitioned_scatter_optimization_pass(graph: fx.Graph) -> fx.Graph:
    """
    Apply partitioned scatter to high-contention accumulating scatters.
    Controlled by config.partitioned_scatter_enabled.
    """
    enabled = config.partitioned_scatter_enabled
    if enabled is not None and not enabled:
        return graph

    ctx = ScatterPassContext()

    # Stage 1: cheap pre-scan. If nothing qualifies we avoid building the
    # (relatively expensive) memory profile entirely.
    _scan_candidates(graph, ctx)
    if not ctx.candidates:
        _log_summary(ctx)
        return graph

    # post_grad only sorts the graph after this pass runs, so a node may still sit
    # after one of its users here. build_memory_profile raises on the out-of-order
    # node, and replace_by_example inserts at the match node, so an argument placed
    # after it would leave the nodes we emit reading a later definition. Keep this
    # defensive sort local so graphs without candidates retain their existing order.
    stable_topological_sort(graph)

    # Stage 2: build the memory profile and run the pattern matcher.
    ctx.memory = _build_scatter_memory_state(graph)
    patterns = _build_pattern_pass(ctx)
    num_matches = patterns.apply(graph)

    _log_summary(ctx)

    if num_matches > 0:
        graph.lint()

    return graph


def _extract_scatter_dim_and_index(
    indices_arg: Any,
) -> tuple[int | None, fx.Node | None]:
    """Extract scatter dimension and index node from indices argument."""
    if not isinstance(indices_arg, (list, tuple)):
        return 0, indices_arg

    index_node = None
    scatter_dim = None

    for dim, idx in enumerate(indices_arg):
        if idx is not None:
            if index_node is not None:
                return None, None
            index_node = idx
            scatter_dim = dim

    return scatter_dim, index_node


def _multi_index_list(indices_arg: Any) -> "list[fx.Node | None] | None":
    """The indices list when it holds several index tensors on a CUDA build,
    else None. On B200, the rewrite makes out[i, j] += v into a [64, 64]
    output 7x faster."""
    if not _cuda_tuning() or not isinstance(indices_arg, (list, tuple)):
        return None
    if sum(idx is not None for idx in indices_arg) < 2:
        return None
    return list(indices_arg)


def _prod(sizes: Any) -> Any:
    return functools.reduce(operator.mul, sizes, 1)


def _same_shape(a, b) -> bool:
    return a.dim() == b.dim() and all(
        statically_known_true(sym_eq(x, y)) for x, y in zip(a.shape, b.shape)
    )


def _positions(index, dim: int, dtype: torch.dtype):
    """0 .. index.shape[dim] - 1 along dim, broadcastable to index."""
    shape = [1] * index.dim()
    shape[dim] = index.shape[dim]
    positions = torch.ops.prims.iota.default(
        index.shape[dim],
        start=0,
        step=1,
        dtype=dtype,
        device=index.device,
        requires_grad=False,
    )
    return torch.ops.aten.view.default(positions, shape)


def _broadcast_index_shape(shapes: list[Any]) -> tuple[Any, ...] | None:
    """Broadcast shape of the index tensors, or None when it is not statically
    known. Sizes that may or may not be 1 would need a guard to broadcast."""
    ndim = max(len(shape) for shape in shapes)
    result = []
    for dim in range(-ndim, 0):
        sizes = [
            shape[dim]
            for shape in shapes
            if len(shape) >= -dim and not statically_known_true(sym_eq(shape[dim], 1))
        ]
        if not sizes:
            result.append(1)
            continue
        if not all(statically_known_true(sym_eq(size, sizes[0])) for size in sizes):
            return None
        result.append(sizes[0])
    return tuple(result)


def _get_tensor_meta(node: fx.Node) -> dict[str, Any] | None:
    """Extract tensor metadata from an FX node's meta['val'] FakeTensor."""
    if not hasattr(node, "meta") or "val" not in node.meta:
        return None

    val = node.meta["val"]
    if not hasattr(val, "shape") or not hasattr(val, "dtype"):
        return None

    return {
        "shape": tuple(val.shape),
        "dtype": val.dtype,
        "device": val.device,
        "numel": val.numel(),
    }


__all__ = ["partitioned_scatter_optimization_pass"]
