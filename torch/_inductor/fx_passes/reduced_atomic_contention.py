# mypy: allow-untyped-defs
"""
Partitioned scatter optimization for high-contention scatter operations.

Algorithm:
  1. Assign each write operation a partition: partition_id = op_id & (P - 1)
  2. Scatter into an expanded buffer of size P * dim_size along scatter_dim
  3. Reshape to [..., P, dim_size, ...] and sum across partitions
  4. Add result to the original input

With partitioned_scatter_fp32_accumulation, narrow float partials accumulate in
fp32 and round once at the output: more accurate than the narrow atomics of the
unpartitioned lowering and independent of P, for more temporary memory.
"""

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.fx_passes.memory_estimator import build_memory_profile
from torch._inductor.pattern_matcher import (
    Arg,
    CallFunction,
    Ignored,
    Match,
    PatternMatcherPass,
    register_graph_pattern,
    stable_topological_sort,
)
from torch._logging import getArtifactLogger
from torch.fx.experimental.symbolic_shapes import (
    optimization_hint,
    statically_known_true,
    sym_eq,
)


log = logging.getLogger(__name__)
_artifact_log = getArtifactLogger(__name__, "partitioned_scatter")
aten = torch.ops.aten
prims = torch.ops.prims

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
        scatter_dim, index_node = _extract_scatter_dim_and_index(
            output_node.args[indices_pos]
        )
        if scatter_dim is None or index_node is None:
            _record_skip(ctx, "multi_index", node_name)
            return None
        if not isinstance(values_node, fx.Node):
            _record_skip(ctx, "no_meta", node_name)
            return None

    input_meta = _get_tensor_meta(input_node)
    index_meta = _get_tensor_meta(index_node)
    values_meta = _get_tensor_meta(values_node)
    if not input_meta or not index_meta or not values_meta:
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

    if input_meta["dtype"] == torch.bool or index_meta["dtype"] == torch.bool:
        _record_skip(ctx, "bool_dtype", node_name)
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
    if not is_scatter_reduce and not is_index_add:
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
    # only writes a slot once per position along scatter_dim.
    if is_scatter_reduce:
        if scatter_dim >= len(index_meta["shape"]):
            _record_skip(ctx, "dim_out_of_bounds", node_name)
            return None
        index_size = _resolve_numel(index_meta["shape"][scatter_dim])
        index_numel = _resolve_numel(index_meta["numel"])
    else:
        index_size = _resolve_numel(index_meta["numel"])
        index_numel = index_size

    if (
        output_size is None
        or index_size is None
        or index_numel is None
        or values_numel is None
    ):
        _record_skip(ctx, "dynamic_no_hint", node_name)
        return None

    if output_size == 0 or index_size == 0 or index_numel == 0 or values_numel == 0:
        _record_skip(ctx, "zero_size", node_name)
        return None

    # Contention is per scatter-dim slot, so use scatter_dim_size as denominator.
    # For a [vocab, dim] output, ratio = N/vocab, not N/(vocab*dim).
    scatter_dim_size = _resolve_numel(input_meta["shape"][scatter_dim])
    if scatter_dim_size is None or scatter_dim_size == 0:
        _record_skip(ctx, "zero_size", node_name)
        return None

    min_index_size: int = config.partitioned_scatter_min_index_size
    if not force and index_size < min_index_size:
        _record_skip(
            ctx,
            "index_too_small",
            node_name,
            f"index_size={index_size} min={min_index_size}",
        )
        return None

    contention_ratio = index_size / scatter_dim_size
    min_contention: float = config.partitioned_scatter_min_contention_ratio
    if not force and contention_ratio < min_contention:
        _record_skip(
            ctx,
            "low_contention",
            node_name,
            f"contention_ratio={contention_ratio:.3f} threshold={min_contention:.3f}",
        )
        return None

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
    )


def _scan_candidates(graph: fx.Graph, ctx: ScatterPassContext) -> None:
    """Cheap pre-scan for rewritable scatter ops, so the memory profile is only
    built when at least one op could qualify."""
    force: bool = config.partitioned_scatter_force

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

        ctx.n_candidates += 1
        candidate = _evaluate_candidate(node, force, ctx)
        if candidate is not None:
            ctx.candidates[node] = candidate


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
    max_p = config.partitioned_scatter_max_partitions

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
    """Resolve numel to a concrete int, handling SymInt via optimization_hint."""
    if isinstance(numel, torch.SymInt):
        hint = optimization_hint(numel)
        if hint is None:
            return None
        return hint * 2  # 2× safety margin for dynamic shapes
    return int(numel)


def _validate_memory(match: Match, ctx: ScatterPassContext, force: bool) -> bool:
    """
    Second-stage gate (the memory budget) for a matched scatter node.

    The cheap gates already ran in the pre-scan; here we only look up the
    surviving candidate and size the partition count against the memory budget.
    """
    output_node = match.output_node()
    candidate = ctx.candidates.get(output_node)
    if candidate is None:
        # Node failed a cheap gate in the pre-scan (already recorded).
        return False

    min_p: int = config.partitioned_scatter_min_partitions
    max_p: int = config.partitioned_scatter_max_partitions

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

    candidate.num_partitions = num_partitions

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
):
    """Split scatter_dim into [num_partitions, dim_size], sum it away, accumulate."""
    reduce_shape = list(expanded_shape)
    reduce_shape[scatter_dim] = num_partitions
    reduce_shape.insert(scatter_dim + 1, dim_size)
    reshaped = torch.ops.aten.view.default(scattered_buffer, reduce_shape)

    # Preserve dtype for integer types that don't promote during sum
    if dtype in (torch.int8, torch.int16, torch.int32, torch.uint8):
        reduced = torch.ops.aten.sum.dim_IntList(reshaped, [scatter_dim], dtype=dtype)
    else:
        reduced = torch.ops.aten.sum.dim_IntList(reshaped, [scatter_dim])

    # Partials are wider than the output, so round only after summing them.
    if reduced.dtype != dtype:
        widened = _as_dtype(input_tensor, reduced.dtype)
        return _as_dtype(widened + reduced, dtype)

    return input_tensor + reduced


def _commit(ctx: ScatterPassContext, candidate: ScatterCandidate) -> None:
    """Charge this scatter's overhead so later candidates see a smaller budget."""
    if ctx.memory is not None:
        ctx.memory.committed_overhead_bytes += _overhead_bytes(
            candidate, candidate.num_partitions
        )

    ctx.n_applied += 1
    ctx.applied_partitions.append(candidate.num_partitions)
    counters["inductor"]["partitioned_scatter_applied"] += 1


def _create_replacement(
    match: Match, ctx: ScatterPassContext, input_tensor, indices, values
) -> None:
    """Replace a high-contention index_put, index_add, or masked accumulate."""
    candidate = ctx.candidates[match.output_node()]
    num_partitions = candidate.num_partitions
    scatter_dim = candidate.scatter_dim
    index_node = candidate.index_node
    acc_dtype = candidate.acc_dtype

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

        # An int32 index can overflow once the partition offset is added, and the
        # iota that builds that offset follows this dtype.
        flat_index = _as_dtype(flat_index, torch.int64)

        # partition_id = op_id & (num_partitions - 1), requires power-of-2
        operation_ids = torch.ops.prims.iota.default(
            num_operations,
            start=0,
            step=1,
            dtype=flat_index.dtype,
            device=flat_index.device,
            requires_grad=False,
        )
        partition_ids = torch.ops.aten.bitwise_and.Scalar(
            operation_ids, num_partitions - 1
        )

        expanded_shape, expanded_buffer = _expanded_zeros(
            input_tensor, scatter_dim, num_partitions, acc_dtype
        )
        flat_values = _as_dtype(flat_values, acc_dtype)

        # Shift each write into its partition's slice
        partition_offsets = partition_ids * dim_size
        adjusted_index = flat_index + partition_offsets

        if isinstance(indices, (list, tuple)):
            adjusted_indices = [
                adjusted_index if i == scatter_dim else idx
                for i, idx in enumerate(indices)
            ]
        else:
            adjusted_indices = [adjusted_index]

        if mask is None:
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
            num_partitions,
            dim_size,
            input_tensor.dtype,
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

    # pyrefly: ignore [bad-argument-type]
    match.replace_by_example(repl, example_args)
    _commit(ctx, candidate)


def _create_scatter_reduce_replacement(
    match: Match, ctx: ScatterPassContext, input_tensor, values
) -> None:
    """Replace a high-contention scatter_add / scatter_reduce(sum)."""
    candidate = ctx.candidates[match.output_node()]
    num_partitions = candidate.num_partitions
    scatter_dim = candidate.scatter_dim
    index_node = candidate.index_node
    acc_dtype = candidate.acc_dtype

    def repl(input_tensor, index, values):
        dim_size = input_tensor.shape[scatter_dim]
        # scatter_add takes an int32 index too; same widening as the index_put path.
        index = _as_dtype(index, torch.int64)

        # Writes only collide along scatter_dim, so partition on that position.
        num_operations = index.shape[scatter_dim]
        operation_ids = torch.ops.prims.iota.default(
            num_operations,
            start=0,
            step=1,
            dtype=index.dtype,
            device=index.device,
            requires_grad=False,
        )
        partition_ids = torch.ops.aten.bitwise_and.Scalar(
            operation_ids, num_partitions - 1
        )
        broadcast_shape = [1] * len(index.shape)
        broadcast_shape[scatter_dim] = num_operations
        partition_offsets = (
            torch.ops.aten.view.default(partition_ids, broadcast_shape) * dim_size
        )
        adjusted_index = index + partition_offsets

        expanded_shape, expanded_buffer = _expanded_zeros(
            input_tensor, scatter_dim, num_partitions, acc_dtype
        )
        values = _as_dtype(values, acc_dtype)
        # Summing onto a zero buffer, so scatter_add serves all three source ops.
        scattered_buffer = torch.ops.aten.scatter_add.default(
            expanded_buffer, scatter_dim, adjusted_index, values
        )

        return _sum_partitions(
            input_tensor,
            scattered_buffer,
            expanded_shape,
            scatter_dim,
            num_partitions,
            dim_size,
            input_tensor.dtype,
        )

    # pyrefly: ignore [bad-argument-type]
    match.replace_by_example(repl, [input_tensor, index_node, values])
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
    if not config.partitioned_scatter_enabled:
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


def _sorted_row_candidate(node: fx.Node) -> tuple[fx.Node, fx.Node, fx.Node] | None:
    if node.target is _INDEX_ADD_TARGET:
        if (
            len(node.args) != 4
            or node.args[1] != 0
            or node.kwargs.get("alpha", 1) != 1
        ):
            return None
        base, _, index, rows = node.args
    elif node.target is aten.index_put.default:
        if node.meta.get("original_aten") is not _INDEX_ADD_TARGET:
            return None
        if len(node.args) not in (3, 4):
            return None
        accumulate = node.args[3] if len(node.args) == 4 else node.kwargs.get("accumulate")
        if accumulate is not True:
            return None
        base, indices, rows = node.args[:3]
        if not isinstance(indices, (list, tuple)) or len(indices) != 1:
            return None
        (index,) = indices
    else:
        return None

    if not isinstance(base, fx.Node) or not isinstance(index, fx.Node):
        return None
    if not isinstance(rows, fx.Node):
        return None
    base_val, idx_val, row_val = (n.meta.get("val") for n in (base, index, rows))
    if not all(isinstance(t, torch.Tensor) for t in (base_val, idx_val, row_val)):
        return None
    if (
        base_val.device.type != "cuda"
        or idx_val.device != base_val.device
        or row_val.device != base_val.device
        or base_val.dtype not in (torch.bfloat16, torch.float32)
        or row_val.dtype != base_val.dtype
        or idx_val.dtype not in (torch.int32, torch.int64)
        or base_val.ndim != 2
        or idx_val.ndim != 1
        or row_val.ndim != 2
        or not base_val.is_contiguous()
    ):
        return None
    width = base_val.shape[1]
    if not any(statically_known_true(sym_eq(width, d)) for d in (128, 256)):
        return None
    if not statically_known_true(sym_eq(width, row_val.shape[1])):
        return None
    if not statically_known_true(sym_eq(idx_val.shape[0], row_val.shape[0])):
        return None

    # The hint selects a candidate, but never specializes runtime shapes.
    updates = optimization_hint(idx_val.shape[0], fallback=0)
    destinations = optimization_hint(base_val.shape[0], fallback=0)
    if (
        destinations <= 0
        or updates < config.sorted_segmented_scatter_min_index_size
        or updates / destinations < config.sorted_segmented_scatter_min_contention_ratio
    ):
        return None
    return base, index, rows


def sorted_segmented_scatter_optimization_pass(graph: fx.Graph) -> fx.Graph:
    if (
        not config.sorted_segmented_scatter_enabled
        or config.cpp_wrapper
        or config.fx_wrapper
        or torch.version.hip is not None
        or torch.are_deterministic_algorithms_enabled()
    ):
        return graph
    from torch.utils._triton import has_triton_package

    if not has_triton_package():
        return graph
    patterns = PatternMatcherPass(pass_name="sorted_segmented_scatter_optimization")

    def eligible(match: Match) -> bool:
        return _sorted_row_candidate(match.output_node()) is not None

    def replace(match: Match, *_args) -> None:
        candidate = _sorted_row_candidate(match.output_node())
        if candidate is None:
            raise AssertionError("expected a sorted row-scatter candidate")
        from torch._inductor.runtime.sorted_segmented_scatter import sorted_segment_sum

        # The decomposed index_put accepts negative indices; index_add does not.
        wrap_negative = match.output_node().target is aten.index_put.default

        def repl(base, index, rows):
            partial = sorted_segment_sum(rows, index, base.shape[0], wrap_negative)
            return (base.float() + partial).to(base.dtype)

        match.replace_by_example(repl, list(candidate))
        counters["inductor"]["sorted_segmented_scatter_applied"] += 1

    for pattern in (
        CallFunction(_INDEX_ADD_TARGET, Arg(), Ignored(), Arg(), Arg()),
        CallFunction(aten.index_put.default, Arg(), Arg(), Arg(), True),
        CallFunction(aten.index_put.default, Arg(), Arg(), Arg(), accumulate=True),
    ):
        register_graph_pattern(pattern, extra_check=eligible, pass_dict=patterns)(
            replace
        )
    if patterns.apply(graph):
        stable_topological_sort(graph)
        graph.lint()
    return graph


__all__ = [
    "partitioned_scatter_optimization_pass",
    "sorted_segmented_scatter_optimization_pass",
]
