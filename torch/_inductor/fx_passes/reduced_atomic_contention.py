# mypy: allow-untyped-defs
"""
Partitioned scatter optimization for high-contention scatter operations.

Algorithm:
  1. Assign each write operation a partition:
       partition_id = (op_id // B) & (P - 1)
     CUDA builds group adjacent writes (B=512 for 1-element writes, B=4 for
     row writes) so warp atomics stay in one copy; other builds use B=1.
  2. For index_put / index_add / masked accumulate, scatter into a workspace
     of shape [..., P, dim_size, ...] with partition_id indexing the new dim.
     Keeping dim_size separate preserves Inductor's native bounds checks and
     negative-index wrapping without flattening or manual OOB masks.
     For scatter_add / scatter_reduce, scatter into [..., P * dim_size, ...]
     after gating out-of-range indices to P * dim_size.
  3. Sum across the partition axis and add the result to the original input.

On CUDA builds with dynamic write counts, P is computed symbolically per call
(single graph, no extra Dynamo guards or recompiles): P drops to 1 when a call
falls below the contention gates or memory cap.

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
from torch.fx.experimental import _config as fx_config
from torch.fx.experimental.symbolic_shapes import (
    has_free_unbacked_symbols,
    optimization_hint,
    statically_known_false,
    statically_known_true,
    sym_eq,
)


log = logging.getLogger(__name__)
_artifact_log = getArtifactLogger(__name__, "partitioned_scatter")
aten = torch.ops.aten
prims = torch.ops.prims

_ONE_ELEMENT_BLOCK_SIZE = 512
_ROW_BLOCK_SIZE = 4
_SMALL_OUTPUT_BYTES = 32 << 10
_SMALL_OUTPUT_MAX_PARTITIONS = 64
_CUDA_DEFAULT_MAX_PARTITIONS = 16


def _cuda_tuning() -> bool:
    return config._partitioned_scatter_cuda()


def _runtime_partitions_enabled() -> bool:
    # fx_wrapper invokes Triton JIT, which specializes size=1 arguments.
    return _cuda_tuning() and not config.fx_wrapper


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
    # Full indices list for index_put with >= 2 index tensors.
    indices: "list[fx.Node | None] | None" = None
    dynamic_output: bool = False
    runtime_partitions: bool = False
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
            if (
                isinstance(indices_arg, (list, tuple))
                and all(idx is None or isinstance(idx, fx.Node) for idx in indices_arg)
                and sum(idx is not None for idx in indices_arg) >= 2
            ):
                indices = [
                    idx if isinstance(idx, fx.Node) else None for idx in indices_arg
                ]
                scatter_dim = next(
                    d for d, idx in enumerate(indices) if idx is not None
                )
                index_node = indices[scatter_dim]
            else:
                _record_skip(ctx, "multi_index", node_name)
                return None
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
        raw_metas = [_get_tensor_meta(idx) for idx in indices if idx is not None]
        index_metas = [m for m in raw_metas if m is not None]
        if len(index_metas) != len(raw_metas):
            _record_skip(ctx, "no_meta", node_name)
            return None

    if mask_node is not None:
        mask_meta = _get_tensor_meta(mask_node)
        if not mask_meta:
            _record_skip(ctx, "no_meta", node_name)
            return None

    # Only rewrite accelerator ops: the expanded-buffer trade-off targets GPU
    # atomic contention and is a pessimization on CPU. Matches the non-CPU
    # device_filter that the memory estimator uses.
    if input_meta["device"].type == "cpu":
        _record_skip(ctx, "cpu_device", node_name)
        return None

    if input_meta["dtype"] == torch.bool or any(
        m["dtype"] == torch.bool for m in index_metas
    ):
        _record_skip(ctx, "bool_dtype", node_name)
        return None

    if any(m["dtype"] not in (torch.int32, torch.int64) for m in index_metas):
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

    slots = input_meta["shape"][scatter_dim]
    writes = index_meta["numel"]
    if is_scatter_reduce:
        if scatter_dim >= len(index_meta["shape"]):
            _record_skip(ctx, "dim_out_of_bounds", node_name)
            return None
        writes = index_meta["shape"][scatter_dim]
    elif indices is not None:
        index_shape = _broadcast_index_shape([m["shape"] for m in index_metas])
        if index_shape is None:
            _record_skip(ctx, "index_broadcast", node_name)
            return None
        writes = _prod(index_shape)
        slots = _prod(
            input_meta["shape"][d] for d, idx in enumerate(indices) if idx is not None
        )

    output_size = _resolve_numel(input_meta["numel"])
    values_numel = _resolve_numel(values_meta["numel"])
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

    # A dynamic output whose size has no static upper bound within the buffer cap
    # could grow arbitrarily at runtime and OOM even at P=1. Only rewrite when
    # its symbolic range fits min_partitions copies in the cap (or under non-CUDA
    # static-P tuning).
    dynamic_output = isinstance(input_meta["numel"], torch.SymInt)
    if dynamic_output and _cuda_tuning():
        min_p = 1 << max(0, config.partitioned_scatter_min_partitions - 1).bit_length()
        max_bytes = config.partitioned_scatter_max_buffer_mib << 20
        bounded = statically_known_true(
            min_p * input_meta["numel"] * acc_dtype.itemsize <= max_bytes
        )
        if (
            not _runtime_partitions_enabled()
            or not bounded
            or has_free_unbacked_symbols(
                (input_meta["numel"], slots, writes, index_meta["numel"])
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
        indices=indices,
        dynamic_output=dynamic_output,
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


def _max_partitions(candidate: ScatterCandidate) -> int:
    """Return max_partitions, boosting small static outputs to 64 on CUDA when
    max_partitions is left at its CUDA default."""
    max_p: int = config.partitioned_scatter_max_partitions
    if not _cuda_tuning() or candidate.dynamic_output:
        return max_p
    copy_bytes = candidate.output_size * candidate.acc_dtype.itemsize
    if max_p == _CUDA_DEFAULT_MAX_PARTITIONS and copy_bytes <= _SMALL_OUTPUT_BYTES:
        return _SMALL_OUTPUT_MAX_PARTITIONS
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
    """Resolve numel to a concrete int, handling SymInt via optimization_hint."""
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
    surviving candidate and size the partition count against the memory budget.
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
        max_bytes = config.partitioned_scatter_max_buffer_mib << 20
        copies = max_bytes // copy_bytes
        cap_p = (1 << copies.bit_length()) >> 1
        hint_partitions = min(num_partitions, cap_p)
        if hint_partitions < min_p:
            _record_skip(
                ctx,
                "memory_cap",
                output_node.name,
                f"copy_bytes={copy_bytes} max_bytes={max_bytes}",
            )
            return False
        if not candidate.dynamic_output:
            num_partitions = hint_partitions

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
    input_tensor, scatter_dim: int, num_partitions: Any, acc_dtype: torch.dtype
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


def _reduce_partitions(input_tensor, partitioned_buffer, partition_dim: int, dtype):
    """Sum away partition_dim and accumulate into input_tensor."""
    # Preserve dtype for integer types that don't promote during sum
    if dtype in (torch.int8, torch.int16, torch.int32, torch.uint8):
        reduced = torch.ops.aten.sum.dim_IntList(
            partitioned_buffer, [partition_dim], dtype=dtype
        )
    else:
        reduced = torch.ops.aten.sum.dim_IntList(partitioned_buffer, [partition_dim])

    # Partials are wider than the output, so round only after summing them.
    if reduced.dtype != dtype:
        widened = _as_dtype(input_tensor, reduced.dtype)
        return _as_dtype(widened + reduced, dtype)

    return input_tensor + reduced


def _sum_partitions(
    input_tensor,
    scattered_buffer,
    expanded_shape: list,
    scatter_dim: int,
    num_partitions: Any,
    dim_size,
    dtype,
):
    """Split scatter_dim into [num_partitions, dim_size], sum it away, accumulate."""
    reduce_shape = list(expanded_shape)
    reduce_shape[scatter_dim] = num_partitions
    reduce_shape.insert(scatter_dim + 1, dim_size)
    reshaped = torch.ops.aten.view.default(scattered_buffer, reduce_shape)
    return _reduce_partitions(input_tensor, reshaped, scatter_dim, dtype)


def _partition_ids(operation_ids, num_partitions: Any, row_sizes: list[Any]):
    """(op_id // B) & (P - 1) so adjacent writes share a partition on CUDA."""
    one_element = all(statically_known_true(sym_eq(size, 1)) for size in row_sizes)
    block_size = 1
    if _cuda_tuning():
        block_size = _ONE_ELEMENT_BLOCK_SIZE if one_element else _ROW_BLOCK_SIZE
    if block_size > 1:
        operation_ids = torch.ops.aten.div.Scalar_mode(
            operation_ids, block_size, rounding_mode="floor"
        )
    return torch.ops.aten.bitwise_and.Scalar(operation_ids, num_partitions - 1)


def _at_least(value: Any, threshold: Any) -> Any:
    """Return 1 if value >= max(threshold, 1) else 0 without installing a guard."""
    threshold = torch.sym_max(threshold, 1)
    value = torch.sym_max(value, 0)
    if statically_known_true(value >= threshold):
        return 1
    if statically_known_false(value >= threshold):
        return 0
    return torch.sym_min(1, value // threshold)


def _runtime_partitions(
    candidate: ScatterCandidate,
    writes: Any,
    slots: Any,
    output_numel: Any,
    traffic: tuple[Any, Any] | None = None,
) -> Any:
    """Compute P symbolically per call on CUDA (single graph, no guards).

    Drops P to 1 when runtime sizes fall below the contention gates or cap so
    the workspace allocates only 1 copy instead of num_partitions copies.
    """
    num_partitions = candidate.num_partitions
    if num_partitions < 2:
        return num_partitions

    passed: Any = 1
    if not config.partitioned_scatter_force:
        min_index = max(1, config.partitioned_scatter_min_index_size)
        ratio = config.partitioned_scatter_min_contention_ratio
        if ratio == math.inf:
            return 1
        if math.isnan(ratio) or ratio <= 0:
            contended: Any = 0
        else:
            frac = Fraction(ratio).limit_denominator(1 << 10)
            contended = (
                frac.numerator * slots + frac.denominator - 1
            ) // frac.denominator
        threshold = torch.sym_max(min_index, contended)
        if (
            isinstance(writes, torch.SymInt) or isinstance(threshold, torch.SymInt)
        ) and not has_free_unbacked_symbols((writes, threshold)):
            passed = _at_least(writes, threshold)

    capped: Any = num_partitions
    if isinstance(output_numel, torch.SymInt) and not has_free_unbacked_symbols(
        output_numel
    ):
        copy_bytes = output_numel * candidate.acc_dtype.itemsize
        max_bytes = config.partitioned_scatter_max_buffer_mib << 20
        min_p = 1 << max(0, config.partitioned_scatter_min_partitions - 1).bit_length()
        capped = 1
        step = 1
        while 2 * step <= num_partitions:
            capped = capped + step * _at_least(max_bytes, 2 * step * copy_bytes)
            step *= 2
        if min_p > 2:
            capped = 1 + (capped - 1) * _at_least(capped, min_p)

    if (
        traffic is not None
        and not config.partitioned_scatter_force
        and not has_free_unbacked_symbols(traffic)
        and any(isinstance(x, torch.SymInt) for x in traffic)
    ):
        t_writes, t_slots = traffic
        t_cap: Any = 1
        step = 1
        while 2 * step <= num_partitions:
            t_cap = t_cap + step * _at_least(t_writes, 2 * step * t_slots)
            step *= 2
        capped = torch.sym_min(capped, t_cap)

    count = 1 + (capped - 1) * passed
    if isinstance(count, torch.SymInt) and count.node.maybe_as_int() is None:
        candidate.runtime_partitions = True
        return count
    return int(count)


def _replace(match: Match, repl: Any, example_args: list[Any]) -> None:
    """Trace repl into the graph; use size-oblivious reasoning for symbolic P."""
    if not _runtime_partitions_enabled():
        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(repl, example_args)
        return
    # pyrefly: ignore [missing-attribute]
    with fx_config.patch(backed_size_oblivious=True):
        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(repl, example_args)


def _commit(ctx: ScatterPassContext, candidate: ScatterCandidate) -> None:
    """Charge this scatter's overhead so later candidates see a smaller budget."""
    if ctx.memory is not None:
        ctx.memory.committed_overhead_bytes += _overhead_bytes(
            candidate, candidate.hint_partitions or candidate.num_partitions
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
    """Replace a high-contention index_put, index_add, or masked accumulate.

    Inserts an explicit partition dimension P right before scatter_dim so the
    original indices continue to index their native output dimensions with
    Inductor's standard bounds checks and negative wrapping.
    """
    candidate = ctx.candidates[match.output_node()]
    scatter_dim = candidate.scatter_dim
    acc_dtype = candidate.acc_dtype
    is_index_add = match.output_node().target is _INDEX_ADD_TARGET

    if candidate.indices is not None:
        indices_list: list[fx.Node | None] = candidate.indices
    elif isinstance(indices, (list, tuple)):
        indices_list = list(indices)
    else:
        indices_list = [indices]
    positions = [d for d, idx in enumerate(indices_list) if idx is not None]
    adjacent = positions == list(range(positions[0], positions[-1] + 1))

    def scatter(input_tensor, values, mask, *index_tensors):
        if len(index_tensors) == 1:
            index_shape = tuple(index_tensors[0].shape)
        else:
            broadcast = _broadcast_index_shape([t.shape for t in index_tensors])
            if broadcast is None:
                raise AssertionError("index shapes no longer broadcast statically")
            index_shape = broadcast
        num_operations = _prod(index_shape)
        slots = _prod(input_tensor.shape[d] for d in positions)

        num_partitions: Any = candidate.num_partitions
        if _runtime_partitions_enabled():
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
        row_sizes = [
            size
            for d, size in enumerate(input_tensor.shape)
            if (d > positions[-1] if adjacent else d not in positions)
        ]
        partition_ids = _partition_ids(operation_ids, num_partitions, row_sizes)
        if len(index_shape) != 1:
            partition_ids = torch.ops.aten.view.default(
                partition_ids, list(index_shape)
            )

        ws_shape = list(input_tensor.shape)
        ws_shape.insert(scatter_dim, num_partitions)
        ws = torch.ops.aten.full.default(
            ws_shape,
            0,
            dtype=acc_dtype,
            layout=torch.strided,
            device=input_tensor.device,
            pin_memory=False,
        )

        adjusted_indices: list[Any] = [None] * len(indices_list)
        for d, idx in zip(positions, index_tensors):
            if is_index_add:
                # index_add rejects negative indices whereas index_put wraps them.
                dim_size = input_tensor.shape[d]
                oob = torch.ops.aten.full.default(
                    [], dim_size, dtype=idx.dtype, device=idx.device, pin_memory=False
                )
                idx = torch.ops.aten.where.self(idx >= 0, idx, oob)
            adjusted_indices[d] = idx
        adjusted_indices.insert(scatter_dim, partition_ids)

        values = _as_dtype(values, acc_dtype)
        if mask is None:
            scattered_buffer = torch.ops.aten.index_put.default(
                ws, adjusted_indices, values, True
            )
        else:
            scattered_buffer = _MASKED_INDEX_PUT_TARGET(
                ws, mask, adjusted_indices, values
            )

        return _reduce_partitions(
            input_tensor, scattered_buffer, scatter_dim, input_tensor.dtype
        )

    index_nodes = [indices_list[d] for d in positions]
    mask_node = candidate.mask_node
    if mask_node is None:
        # replace_by_example traces by arity, so the mask cannot just default.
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
        # scatter_add takes an int32 index too; widen before adding partition offset.
        index = _as_dtype(index, torch.int64)

        # Writes only collide along scatter_dim, so partition on that position.
        num_operations = index.shape[scatter_dim]
        num_partitions: Any = candidate.num_partitions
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
            dtype=index.dtype,
            device=index.device,
            requires_grad=False,
        )
        row_sizes = list(index.shape[scatter_dim + 1 :])
        partition_ids = _partition_ids(operation_ids, num_partitions, row_sizes)
        broadcast_shape = [1] * len(index.shape)
        broadcast_shape[scatter_dim] = num_operations
        partition_offsets = (
            torch.ops.aten.view.default(partition_ids, broadcast_shape) * dim_size
        )

        expanded_shape, expanded_buffer = _expanded_zeros(
            input_tensor, scatter_dim, num_partitions, acc_dtype
        )
        # Gate out-of-range indices to past-the-end so they fail bounds checks
        # rather than landing in another partition's slice.
        in_range = torch.ops.aten.logical_and.default(index >= 0, index < dim_size)
        past_the_end = torch.ops.aten.full.default(
            [],
            expanded_shape[scatter_dim],
            dtype=index.dtype,
            device=index.device,
            pin_memory=False,
        )
        adjusted_index = torch.ops.aten.where.self(
            in_range, index + partition_offsets, past_the_end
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


def _prod(sizes: Any) -> Any:
    return functools.reduce(operator.mul, sizes, 1)


def _broadcast_index_shape(shapes: list[Any]) -> tuple[Any, ...] | None:
    """Broadcast shape of index tensors, or None if not statically known."""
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
