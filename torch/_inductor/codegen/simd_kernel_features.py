from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
import typing
from typing import Any

import sympy

import torch

from ...utils._ordered_set import OrderedSet
from ...utils._sympy.functions import FloorDiv, Min, ModularIndexing
from ...utils._sympy.symbol import make_symbol, SymT
from .. import config, ir
from ..dependencies import Dep, extract_loop_body_with_args, MemoryDep
from ..runtime.hints import ReductionHint
from ..runtime.runtime_utils import next_power_of_2
from ..runtime.tiling import get_pointwise_prefixes
from ..scheduler import grid_split_factors, SchedulerNode
from ..utils import cache_on_self
from ..virtualized import V


if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from torch._inductor.tiling_utils import CoalesceVarAnalysis


_INNER_REDUCTION_RATIO = 32
_SMALL_INNER_REDUCTION_RATIO = 16
_SMALL_INNER_REDUCTION_MAX_RBLOCK = 512


def tiling_scores_suggest_inner_reduction(
    tiling_scores: dict[str, sympy.Expr], reduction_numel: sympy.Expr
) -> bool:
    """Return whether tiling scores justify treating a reduction as inner."""
    sizevars = V.graph.sizevars
    non_reduction_score = sum(
        sizevars.optimization_hint(tiling_scores.get(dim, 0), fallback=0)
        for dim in get_pointwise_prefixes(tiling_scores)
    )
    non_reduction_score = max(non_reduction_score, 1)
    r_score = sizevars.optimization_hint(tiling_scores["r0_"], fallback=0)
    if r_score >= _INNER_REDUCTION_RATIO * non_reduction_score:
        return True
    if r_score < _SMALL_INNER_REDUCTION_RATIO * non_reduction_score:
        return False

    # Moderate score ratios are useful while persistent configs can keep XBLOCK=8.
    rblock_hint = next_power_of_2(
        max(sizevars.optimization_hint(reduction_numel, fallback=1), 1)
    )
    return rblock_hint <= _SMALL_INNER_REDUCTION_MAX_RBLOCK


class NodeScheduleMarker:
    @staticmethod
    def only_nodes(it: Iterable[NodeScheduleEntry]) -> Iterable[SchedulerNode]:
        for item in it:
            if not (item is DisableReduction or item is EnableReduction):
                yield item  # type: ignore[misc]

    @staticmethod
    def is_reduction() -> bool:
        return False


NodeScheduleEntry = SchedulerNode | type[NodeScheduleMarker]


class DisableReduction(NodeScheduleMarker):
    """
    Marker to invoke `kernel.disable_reduction()`.  This closes a
    reduction loop and allows for pointwise ops to occur on the output
    of a reduction.
    """


class EnableReduction(NodeScheduleMarker):
    """
    Marker to end a DisableReduction block.
    """

    @staticmethod
    def filter(node_schedule: list[NodeScheduleEntry]) -> Iterable[SchedulerNode]:
        """
        Get the nodes from node_schedule skipping those in a
        DisableReduction block.
        """
        disabled = False
        for node in node_schedule:
            if node in (EnableReduction, DisableReduction):
                # Don't tile stuff outside the main reduction loop
                disabled = node is DisableReduction
            elif disabled:
                pass
            else:
                yield node  # type: ignore[misc]


def _dep_overflows_int32(
    index: sympy.Expr,
    var_names: tuple[sympy.Symbol, ...],
    sizes: tuple[sympy.Expr, ...],
) -> bool:
    """One dep of ``SIMDKernelFeatures.any_index_expr_overflows_int32``. Memoized
    only when every free symbol of ``index`` is a loop variable: ``bound_sympy``
    also reads the current ShapeEnv's range of any other symbol."""
    if index.free_symbols <= set(var_names):
        return _dep_overflows_int32_memo(index, var_names, sizes)
    return _dep_overflows_int32_uncached(index, var_names, sizes)


def _dep_overflows_int32_uncached(
    index: sympy.Expr,
    var_names: tuple[sympy.Symbol, ...],
    sizes: tuple[sympy.Expr, ...],
) -> bool:
    from torch.utils._sympy.numbers import int_oo
    from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges

    int32_max = sympy.Integer(2**31 - 1)
    int32_min = sympy.Integer(-(2**31))
    try:
        const_part = index.xreplace(dict.fromkeys(index.free_symbols, sympy.S.Zero))
        if isinstance(const_part, sympy.Expr) and (
            const_part > int32_max or const_part < int32_min
        ):
            return True
    except (ZeroDivisionError, TypeError, ValueError):
        pass
    if any(getattr(s, "free_symbols", None) for s in sizes):
        return False
    try:
        var_ranges = {
            var: ValueRanges(0, max(int(size) - 1, 0))
            for var, size in zip(var_names, sizes)
        }
        upper = bound_sympy(index, var_ranges).upper
        return (
            isinstance(upper, sympy.Expr)
            and not upper.has(int_oo, sympy.oo)
            and bool(upper > int32_max)
        )
    except (ZeroDivisionError, TypeError, ValueError):
        return False


_dep_overflows_int32_memo = functools.lru_cache(maxsize=1 << 16)(
    _dep_overflows_int32_uncached
)


class SIMDKernelFeatures:
    """
    An ordered schedule of nodes that will become a single kernel. A separately
    emitted stage may contribute only to ``indexing_node_schedule``.
    """

    def __init__(
        self,
        node_schedule: list[NodeScheduleEntry],
        numel: sympy.Expr,
        reduction_numel: sympy.Expr = sympy.S.One,
        coalesce_analysis: CoalesceVarAnalysis | None = None,
        tiling_scores: dict[str, sympy.Expr] | None = None,
        *,
        indexing_node_schedule: list[NodeScheduleEntry] | None = None,
    ):
        self.node_schedule = node_schedule
        self.indexing_node_schedule = (
            node_schedule if indexing_node_schedule is None else indexing_node_schedule
        )
        # numel excludes reduction_numel
        self.numel: sympy.Expr = V.graph.sizevars.simplify(numel)
        self.reduction_numel: sympy.Expr = V.graph.sizevars.simplify(reduction_numel)
        self._stats_cache: dict[tuple[sympy.Expr, ...], MemoryStats] = {}
        self.coalesce_analysis = coalesce_analysis
        self.tiling_scores = tiling_scores

    def with_tiling_scores(
        self, tiling_scores: dict[str, sympy.Expr] | None
    ) -> SIMDKernelFeatures:
        return SIMDKernelFeatures(
            self.node_schedule,
            self.numel,
            self.reduction_numel,
            self.coalesce_analysis,
            tiling_scores,
            indexing_node_schedule=self.indexing_node_schedule,
        )

    @cache_on_self
    def is_reduction(self) -> bool:
        return self.reduction_numel != 1

    @cache_on_self
    def scheduler_nodes(self) -> Iterable[SchedulerNode]:
        return tuple(NodeScheduleMarker.only_nodes(self.node_schedule))

    @cache_on_self
    def indexing_scheduler_nodes(self) -> Iterable[SchedulerNode]:
        return tuple(NodeScheduleMarker.only_nodes(self.indexing_node_schedule))

    def reduction_nodes(self) -> list[SchedulerNode]:
        return [n for n in self.scheduler_nodes() if n.is_reduction()]

    @cache_on_self
    def strict_reductions(self) -> tuple[ir.Reduction, ...]:
        return tuple(
            node.node.data
            for node in self.reduction_nodes()
            if isinstance(node.node, ir.ComputedBuffer)
            and isinstance(node.node.data, ir.Reduction)
            and node.node.data.strict_reduction_rblock is not None
        )

    def has_strict_multirow_reduction(self) -> bool:
        return any(r.strict_reduction_multirow for r in self.strict_reductions())

    @cache_on_self
    def strict_reduction_rblock(self) -> int | None:
        rblocks = OrderedSet(
            reduction.strict_reduction_rblock for reduction in self.strict_reductions()
        )
        if not rblocks:
            return None
        if len(rblocks) != 1:
            raise AssertionError(
                f"strict reductions require one reduction block size, got {rblocks}"
            )
        return next(iter(rblocks))

    @cache_on_self
    def buf_accesses(self) -> dict[str, list[Dep]]:
        """only needed for config.benchmark_kernel"""
        buf_accesses = collections.defaultdict(list)
        for node in self.indexing_scheduler_nodes():
            for access in node.read_writes.reads | node.read_writes.writes:
                buf_accesses[access.name].append(access)
        return buf_accesses

    @cache_on_self
    def op_counts(self) -> collections.Counter[str]:
        counts: collections.Counter[str] = collections.Counter()
        for node in self.scheduler_nodes():
            counts.update(node._body.op_counts)
        return counts

    def contains_op(self, op_name: str) -> bool:
        """True if V.ops.{op_name} is used in node_schedule"""
        return bool(self.op_counts().get(op_name))

    def get_mutations(self) -> OrderedSet[str]:
        mutations: OrderedSet[str] = OrderedSet()
        for node in self.indexing_scheduler_nodes():
            for buf in node.get_outputs():
                mutations.update(buf.get_mutations())
        return mutations

    def _index_dtype_buffers(
        self,
    ) -> list[ir.Buffer | ir.TensorBox | ir.TorchBindObject]:
        """Every buffer the kernel reads or writes; their sizes bound the indexing."""
        buffer_names: OrderedSet[str] = OrderedSet()
        for node in self.indexing_scheduler_nodes():
            buffer_names.update(node.get_buffer_names())
            buffer_names.update(node.used_buffer_names())
        return [V.graph.get_buffer(name) for name in buffer_names]

    def _index_dtype_numel(self) -> sympy.Expr:
        """The number of elements the indexing covers."""
        # In theory we can separately check xnumel and rnumel are <= int_max
        # but some indexers do use the full linear index so we need to be
        # conservative here.
        total_numel = self.numel * self.reduction_numel

        grid_split = self.get_grid_split()
        if grid_split:
            total_numel = self.numel * ir.grid_split_chunk(
                self.reduction_numel, grid_split
            )
        return total_numel

    @cache_on_self
    def select_index_dtype(self) -> torch.dtype:
        total_numel = self._index_dtype_numel()

        from .simd import SIMDScheduling

        # Fused address expressions can overflow int32 even when numel/storage_size
        # are within range. Check them first: can_use_32bit_indexing installs a size
        # guard when it says yes, which is useless if int64 is needed anyway.
        if self.any_index_expr_overflows_int32():
            return torch.int64
        if SIMDScheduling.can_use_32bit_indexing(
            total_numel, self._index_dtype_buffers()
        ):
            return torch.int32
        return torch.int64

    @cache_on_self
    def int32_index_conditions(self) -> list[sympy.Expr] | None:
        """Conditions under which int32 indexing is valid for this kernel, without
        installing guards. Empty if int32 is provably valid; None if a fused index
        expression may overflow it, or a size provably or by its current hint
        exceeds it. In both cases select_index_dtype picks the same dtype without a
        guard, so a single kernel suffices."""
        from .simd import SIMDScheduling

        if self.any_index_expr_overflows_int32():
            return None
        int_max = torch.iinfo(torch.int32).max
        sizevars = V.graph.sizevars
        sizes = SIMDScheduling.indexing_sizes(
            self._index_dtype_numel(), self._index_dtype_buffers()
        )
        unproven: list[sympy.Expr] = []
        for size in OrderedSet(sizevars.simplify(size) for size in sizes):
            if sizevars.statically_known_true(size <= int_max):
                continue
            if sizevars.statically_known_true(size > int_max):
                return None
            if (
                sizevars.shape_env.has_guarding_hint(size)
                and sizevars.guarding_hint_or_throw(size) > int_max
            ):
                return None
            unproven.append(size)
        # Drop sizes bounded by another one, e.g. a row count by the full numel. Of
        # sizes provably equal to each other, keep the first.
        largest = [
            size
            for i, size in enumerate(unproven)
            if not any(
                j != i
                and sizevars.statically_known_leq(size, other)
                and (j < i or not sizevars.statically_known_leq(other, size))
                for j, other in enumerate(unproven)
            )
        ]
        return [sympy.Le(size, int_max) for size in largest]

    @cache_on_self
    def any_index_expr_overflows_int32(self) -> bool:
        """Return True if any MemoryDep addressing expression can overflow int32.

        Two complementary checks are applied to each index:

        - Constant offset: the index evaluated at the origin (every loop
          variable set to 0) must lie within [-2**31, 2**31 - 1]. This is cheap
          and independent of loop-var ranges, so it also covers deps whose sizes
          are symbolic.
        - Variable-scaled bound: the index bounded over the actual iteration
          range of every loop variable must not exceed 2**31 - 1. This catches
          overflow such as the `V * x0` synthesized when unrolled chunked-loop
          slices are stitched into one pointwise kernel (`V` a per-chunk stride,
          `x0` spanning the fused numel); unlike a `numel * max_stride` proxy it
          is exact, since a stride on a size-1 dim multiplies an empty range and
          drops out. Deps with a symbolic loop-var size, or whose bound is
          unknown/indirect (infinite), are skipped here and left to the
          constant-offset and per-buffer storage-size checks.
        """
        from torch.utils._sympy.numbers import int_oo
        from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges

        if config.fast_compile_py:
            # The same deps recur across kernel candidates.
            return any(
                _dep_overflows_int32(dep.index, tuple(dep.var_names), tuple(dep.size))
                for node in self.indexing_scheduler_nodes()
                for dep in itertools.chain(
                    node.read_writes.reads, node.read_writes.writes
                )
                if isinstance(dep, MemoryDep) and isinstance(dep.index, sympy.Expr)
            )

        int32_max = sympy.Integer(2**31 - 1)
        int32_min = sympy.Integer(-(2**31))
        for node in self.indexing_scheduler_nodes():
            for dep in itertools.chain(node.read_writes.reads, node.read_writes.writes):
                if not isinstance(dep, MemoryDep):
                    continue
                index = dep.index
                if not isinstance(index, sympy.Expr):
                    continue

                # Constant offset (index at the origin).
                try:
                    const_part = index.subs(
                        {s: sympy.Integer(0) for s in index.free_symbols}
                    )
                    if isinstance(const_part, sympy.Expr) and (
                        const_part > int32_max or const_part < int32_min
                    ):
                        return True
                except (ZeroDivisionError, TypeError, ValueError):
                    pass

                # Variable-scaled bound over concrete loop-var ranges. A
                # ValueRanges bound must be concrete, so skip a dep with any
                # symbolic loop-var size.
                sizes = dep.size
                if any(getattr(s, "free_symbols", None) for s in sizes):
                    continue
                try:
                    var_ranges = {
                        var: ValueRanges(0, max(int(size) - 1, 0))
                        for var, size in zip(dep.var_names, sizes)
                    }
                    upper = bound_sympy(index, var_ranges).upper
                    if (
                        isinstance(upper, sympy.Expr)
                        and not upper.has(int_oo, sympy.oo)
                        and upper > int32_max
                    ):
                        return True
                except (ZeroDivisionError, TypeError, ValueError):
                    continue
        return False

    def get_reduction_hint(
        self, tiling_scores: dict[str, sympy.Expr] | None = None
    ) -> ReductionHint:
        if tiling_scores is None:
            tiling_scores = self.tiling_scores
        reductions = self.reduction_nodes()
        if len(reductions) > 0:
            hints = [self.reduction_hint(n) for n in reductions]
            if hints.count(hints[0]) == len(hints):
                reduction_hint_val = hints[0]
            else:
                reduction_hint_val = ReductionHint.DEFAULT

            if (
                reduction_hint_val == ReductionHint.INNER
                and self.has_non_contiguous_pw_in_reduction_kernel()
            ):
                reduction_hint_val = ReductionHint.DEFAULT

            # Upgrade DEFAULT to INNER for inner reductions based on tiling scores
            if (
                reduction_hint_val == ReductionHint.DEFAULT
                and tiling_scores is not None
                and "x" in tiling_scores
                and "r0_" in tiling_scores
            ):
                if tiling_scores_suggest_inner_reduction(
                    tiling_scores, self.reduction_numel
                ):
                    reduction_hint_val = ReductionHint.INNER
        else:
            reduction_hint_val = ReductionHint.DEFAULT
        return reduction_hint_val

    @cache_on_self
    def get_grid_split(self) -> int | None:
        if not config.triton.split_reductions_as_grid:
            return None
        grid_splits = grid_split_factors(self.reduction_nodes())
        if len(grid_splits) > 1:
            raise AssertionError(
                "fused reductions must use one consistent grid split factor, "
                f"got {grid_splits}"
            )
        return next(iter(grid_splits), None)

    @cache_on_self
    def buffer_read_counts(self) -> dict[str, int]:
        """Counts how many times each buffer is read within the kernel"""
        read_counts: dict[str, int] = collections.defaultdict(int)

        for node in self.scheduler_nodes():
            # node.read_writes.reads contains MemoryDep objects for each read
            for read_dep in node.read_writes.reads:
                read_counts[read_dep.name] += 1

        return dict(read_counts)  # Convert defaultdict to regular dict

    def has_non_contiguous_pw_in_reduction_kernel(self) -> bool:
        pointwise_nodes = [
            n
            for n in self.scheduler_nodes()
            if not n.is_reduction()
            and n.group[1][0] == self.numel * self.reduction_numel
        ]
        for node in pointwise_nodes:
            # An index can be an integer when loading a random seed.
            if not all(
                not isinstance(dep, MemoryDep)
                or dep.is_contiguous()
                or isinstance(dep.index, (sympy.Integer, int))
                or dep.stride1_for_last_dim()
                for dep in itertools.chain(
                    node.read_writes.reads, node.read_writes.writes
                )
            ):
                return True
        return False

    @staticmethod
    def reduction_hint(node: Any) -> ReductionHint:
        if not node.is_reduction():
            raise AssertionError("expected node to be a reduction")
        if node.node.data.reduction_hint != ReductionHint.INNER and all(
            dep.is_contiguous()
            for dep in itertools.chain(node.read_writes.reads, node.read_writes.writes)
        ):
            return ReductionHint.INNER
        else:
            return node.node.data.reduction_hint

    def memory_stats(
        self, groups_dict: dict[str, sympy.Expr] | None = None
    ) -> MemoryStats:
        """Analysis to generate features that can be used in heuristics"""
        if groups_dict is None:
            groups = (self.numel, self.reduction_numel)
        elif groups_dict.keys() == OrderedSet(["x", "r0_"]):
            groups = (groups_dict["x"], groups_dict["r0_"])
        else:
            raise NotImplementedError(f"groups_dict={groups_dict!r}")
        result = self._stats_cache.get(groups)
        if result is None:
            self._stats_cache[groups] = result = MemoryStats.compute(
                MemoryEstimator(self, groups)
            )
        return result


class MemoryEstimator:
    """
    Estimate various properties of the kernel for use in heuristics.
    We simulate the memory effects of CSE/buffer elimination in codegen.
    """

    kernel_sizes: tuple[sympy.Expr, ...]
    outside_loop: MemoryEstimate
    loops: list[MemoryEstimate]
    persistent: MemoryEstimate
    symbols: list[sympy.Symbol]

    def __init__(self, features: SIMDKernelFeatures, groups: Sequence[sympy.Expr]):
        self.features = features
        self.inside_reduction = features.is_reduction()
        self.store_buffer_names: OrderedSet[str] = OrderedSet()
        self.must_keep_buffers: OrderedSet[str] = OrderedSet()
        self.num_reductions_dims = 1
        self.groups = groups
        self.symbols = [make_symbol(SymT.INDEX, i) for i in range(len(groups))]
        # We are doing two estimates simultaneously:
        # 1) the first is for a non-persistent (aka looped) reduction, using self.outside_loop/self.loops
        # we add an item to loops each corresponding to each reduction loop in the kernel
        # outside_loop is only used for broadcasting or point-wise ops that don't use the reduction dimension
        # 2) the second is for a persistent kernel, using self.persistent
        # persistent kernels don't have loops, so we only have one MemoryEstimate()
        # for point-wise ops the two estimates will be the same, they matter for reductions only
        self.outside_loop = MemoryEstimate()
        self.loops = [MemoryEstimate()]
        self.persistent = MemoryEstimate()
        self.simulate_codegen()
        self.remove_kernel_local()

    def simulate_codegen(self) -> None:
        from .simd import SIMDKernel

        kernel_size_outside_loop = (*self.groups[:-1], sympy.S.One)
        kernel_size_inside_loop = tuple(self.groups)
        self.kernel_sizes = kernel_size_inside_loop

        for node in self.features.node_schedule:
            if node is DisableReduction:
                self.inside_reduction = False
                self.kernel_sizes = kernel_size_outside_loop
                continue
            elif node is EnableReduction:
                self.inside_reduction = True
                self.kernel_sizes = kernel_size_inside_loop
                self.loops.append(MemoryEstimate())
                continue
            if not isinstance(node, SchedulerNode):
                raise AssertionError(f"expected SchedulerNode, got {type(node)}")
            rw = extract_loop_body_with_args(
                node._body,
                SIMDKernel.map_kernel_groups_to_node_sizes(
                    self.kernel_sizes, node.get_ranges(), self.set_ranges
                ),
                dict(zip(self.symbols, self.kernel_sizes)),
            )

            for dep in rw._reads:
                if not isinstance(dep, MemoryDep):
                    continue
                dep = dep.simplify_with_ranges()
                if not self.persistent.writes.get(dep.name):  # cache miss?
                    self.persistent.reads[dep.name].add(dep)
                # the cache behavior of looped kernels is more complex than the persistent case above
                # some operations are lifted outside the loop (if they don't use the reduction dimension)
                # other operations are inside the loop, and can only be reused within the same loop
                if not (
                    self.outside_loop.writes.get(dep.name)
                    or self.loops[-1].writes.get(dep.name)
                ):
                    self.scope(dep).reads[dep.name].add(dep)
                    if dep.name in self.store_buffer_names and self.loops[-1].reads.get(
                        dep.name
                    ):
                        self.must_keep_buffers.add(dep.name)

            for dep in rw._writes:
                if not isinstance(dep, MemoryDep):
                    continue
                dep = dep.simplify_with_ranges()
                self.store_buffer_names.add(dep.name)
                self.persistent.writes[dep.name].add(dep)
                self.scope(dep).writes[dep.name].add(dep)

    def remove_kernel_local(self) -> None:
        # Remove any kernel-local buffers
        fused_node_names = OrderedSet(
            [n.get_name() for n in self.features.scheduler_nodes()]
        )
        for name in self.store_buffer_names:
            if not self.persistent.reads.get(
                name
            ) and V.graph.scheduler.can_buffer_be_removed_through_fusion(
                name, fused_node_names
            ):
                self.persistent.remove(name)
                if name not in self.must_keep_buffers:
                    # we can also remove this from the looped kernel
                    self.outside_loop.remove(name)
                    for loop in self.loops:
                        loop.remove(name)

        if not self.loops[-1]:
            self.loops.pop()  # for pointwise ops

    def scope(self, dep: MemoryDep) -> MemoryEstimate:
        """Determine how a read/write should be categorized"""
        if self.inside_reduction and (
            self.has_reduction_var(dep.index) or dep.is_indirect()
        ):
            return self.loops[-1]
        return self.outside_loop

    def has_reduction_var(self, index: sympy.Expr) -> bool:
        for sym in self.symbols[-self.num_reductions_dims :]:
            if isinstance(sym, sympy.Symbol) and sym in index.free_symbols:
                return True
        return False

    def set_ranges(self, *lengths: list[list[sympy.Expr]]) -> list[list[sympy.Expr]]:
        if len(self.kernel_sizes) != len(lengths):
            raise AssertionError(
                f"expected len(kernel_sizes) == len(lengths), got "
                f"{len(self.kernel_sizes)} != {len(lengths)}"
            )
        return [
            self.make_flat_range(sym, numel, length)
            for sym, numel, length in zip(self.symbols, self.kernel_sizes, lengths)
        ]

    @staticmethod
    def make_flat_range(
        sym: sympy.Symbol, numel: sympy.Expr, lengths: list[sympy.Expr]
    ) -> list[sympy.Expr]:
        if len(lengths) == 1 and numel == lengths[0]:
            return [sym]
        divisor = sympy.S.One
        itervars = []
        for length in reversed(lengths):
            if V.graph.sizevars.statically_known_equals(divisor * length, numel):
                expr = FloorDiv(sym, divisor)
            else:
                expr = ModularIndexing(sym, divisor, length)
            itervars.append(expr)
            divisor = divisor * length
        return [*reversed(itervars)]


@dataclasses.dataclass
class MemoryEstimate:
    """Tracks the memory usage of a single loop in the generated kernel"""

    reads: dict[str, OrderedSet[MemoryDep]] = dataclasses.field(
        default_factory=functools.partial(collections.defaultdict, OrderedSet)
    )
    writes: dict[str, OrderedSet[MemoryDep]] = dataclasses.field(
        default_factory=functools.partial(collections.defaultdict, OrderedSet)
    )

    def remove(self, name: str) -> None:
        self.reads.pop(name, None)
        self.writes.pop(name, None)

    def __bool__(self) -> bool:
        return bool(self.reads or self.writes)

    def __repr__(self) -> str:
        return f"""MemoryEstimate(
            reads={[*itertools.chain.from_iterable(self.reads.values())]!r},
            writes={[*itertools.chain.from_iterable(self.writes.values())]!r}
        )"""


@dataclasses.dataclass
class StatsForDim:
    """Memory usage stats for a block dimension in the generated kernel (different from user dimensions)"""

    # the number of load/store ops
    count_per_thread_contiguous: int = 0
    count_per_thread_broadcast: int = 0
    count_per_thread_non_contiguous: int = 0  # excludes broadcast

    # total bytes in each load/store op for a single element
    bytes_per_thread_contiguous: int = 0
    bytes_per_thread_broadcast: int = 0
    bytes_per_thread_non_contiguous: int = 0  # excludes broadcast

    # total bytes read by entire kernel
    bytes_contiguous_or_broadcast: sympy.Expr = sympy.S.Zero
    bytes_non_contiguous: sympy.Expr = sympy.S.Zero

    def __add__(self, other: typing.Self) -> StatsForDim:
        return StatsForDim(
            count_per_thread_contiguous=self.count_per_thread_contiguous
            + other.count_per_thread_contiguous,
            count_per_thread_broadcast=self.count_per_thread_broadcast
            + other.count_per_thread_broadcast,
            count_per_thread_non_contiguous=self.count_per_thread_non_contiguous
            + other.count_per_thread_non_contiguous,
            bytes_per_thread_contiguous=self.bytes_per_thread_contiguous
            + other.bytes_per_thread_contiguous,
            bytes_per_thread_broadcast=self.bytes_per_thread_broadcast
            + other.bytes_per_thread_broadcast,
            bytes_per_thread_non_contiguous=self.bytes_per_thread_non_contiguous
            + other.bytes_per_thread_non_contiguous,
            bytes_contiguous_or_broadcast=self.bytes_contiguous_or_broadcast
            + other.bytes_contiguous_or_broadcast,
            bytes_non_contiguous=self.bytes_non_contiguous + other.bytes_non_contiguous,
        )

    @property
    def count_per_thread(self) -> int:
        return (
            self.count_per_thread_contiguous
            + self.count_per_thread_broadcast
            + self.count_per_thread_non_contiguous
        )

    @property
    def bytes_per_thread(self) -> int:
        return (
            self.bytes_per_thread_contiguous
            + self.bytes_per_thread_broadcast
            + self.bytes_per_thread_non_contiguous
        )

    @property
    def bytes(self) -> sympy.Expr:
        return self.bytes_contiguous_or_broadcast + self.bytes_non_contiguous

    @property
    def contiguous_score(self) -> float:
        return 1.0 - self.count_per_thread_non_contiguous / max(
            self.count_per_thread, 1
        )


@dataclasses.dataclass
class StatsForLoop:
    """Memory usage stats for single loop in the generated kernel"""

    # load/store ops
    count_per_thread: int = 0
    bytes_per_thread: int = 0

    def __add__(self, other: typing.Self) -> StatsForLoop:
        return StatsForLoop(
            count_per_thread=self.count_per_thread + other.count_per_thread,
            bytes_per_thread=self.bytes_per_thread + other.bytes_per_thread,
        )


@dataclasses.dataclass
class StatsForReadsOrWrites:
    """Memory usage stats that are collected for reads/writes/both"""

    dim: list[StatsForDim]
    loop: list[StatsForLoop]
    # total bytes contiguous in any dimension
    bytes_contiguous_or_broadcast: sympy.Expr = sympy.S.Zero
    bytes_non_contiguous: sympy.Expr = sympy.S.Zero

    def __add__(self, other: typing.Self) -> StatsForReadsOrWrites:
        if len(self.dim) != len(other.dim):
            raise AssertionError(
                f"expected len(self.dim) == len(other.dim), got "
                f"{len(self.dim)} != {len(other.dim)}"
            )
        if len(self.loop) != len(other.loop):
            raise AssertionError(
                f"expected len(self.loop) == len(other.loop), got "
                f"{len(self.loop)} != {len(other.loop)}"
            )
        return StatsForReadsOrWrites(
            dim=[a + b for a, b in zip(self.dim, other.dim)],
            loop=[a + b for a, b in zip(self.loop, other.loop)],
            bytes_contiguous_or_broadcast=self.bytes_contiguous_or_broadcast
            + self.bytes_contiguous_or_broadcast,
            bytes_non_contiguous=self.bytes_non_contiguous + other.bytes_non_contiguous,
        )

    @property
    def count_per_thread(self) -> int:
        return self.dim[0].count_per_thread

    @property
    def bytes_per_thread(self) -> int:
        return self.dim[0].bytes_per_thread

    @property
    def bytes(self) -> sympy.Expr:
        return self.bytes_contiguous_or_broadcast + self.bytes_non_contiguous

    @classmethod
    def compute(
        cls,
        loop_deps: list[dict[str, OrderedSet[MemoryDep]]],
        index_symbols: list[sympy.Symbol],
    ) -> typing.Self:
        ndim = len(index_symbols)
        result = cls(dim := [StatsForDim() for _ in range(ndim)], [])
        for dep_group in loop_deps:
            result.loop.append(loop_stats := StatsForLoop())
            for name, deps in dep_group.items():
                if not deps:
                    raise AssertionError(f"expected non-empty deps for {name}")
                contiguous_or_broadcast = [True] * ndim
                numel = sympy.S.Zero
                itemsize = V.graph.get_dtype(name).itemsize
                loop_stats.count_per_thread += len(deps)
                loop_stats.bytes_per_thread += itemsize * len(deps)
                for dep in deps:
                    strides: list[sympy.Expr] = V.graph.sizevars.stride_vars(
                        dep.index, index_symbols
                    )
                    for i in range(ndim):
                        if V.graph.sizevars.statically_known_equals(strides[i], 1):
                            dim[i].count_per_thread_contiguous += 1
                            dim[i].bytes_per_thread_contiguous += itemsize
                        elif (
                            V.graph.sizevars.statically_known_equals(strides[i], 0)
                            and not dep.is_indirect()
                        ):
                            dim[i].count_per_thread_broadcast += 1
                            dim[i].bytes_per_thread_broadcast += itemsize
                        else:
                            dim[i].count_per_thread_non_contiguous += 1
                            dim[i].bytes_per_thread_non_contiguous += itemsize
                            contiguous_or_broadcast[i] = False
                    numel += dep.get_numel()
                if len(deps) > 1:
                    # can't read more elements than exist in the buffer
                    numel = Min(numel, V.graph.get_numel(name))
                nbytes = numel * itemsize
                for i in range(ndim):
                    if contiguous_or_broadcast[i]:
                        dim[i].bytes_contiguous_or_broadcast += nbytes
                    else:
                        dim[i].bytes_non_contiguous += nbytes
                if any(contiguous_or_broadcast):
                    result.bytes_contiguous_or_broadcast += nbytes
                else:
                    result.bytes_non_contiguous += nbytes
        if len(result.loop) > 1:
            # the first loop represent the "outside of the loop" compute which could be long lived
            result.loop = [result.loop[0] + x for x in result.loop[1:]]
        return result


@dataclasses.dataclass
class StatsForKernelType:
    """Memory usage stats that are collected for both persistent and looped kernels"""

    reads: StatsForReadsOrWrites
    writes: StatsForReadsOrWrites
    memory: StatsForReadsOrWrites

    @classmethod
    def compute(
        cls, loops: list[MemoryEstimate], estimator: MemoryEstimator
    ) -> typing.Self:
        reads = StatsForReadsOrWrites.compute(
            [loop.reads for loop in loops], estimator.symbols
        )
        writes = StatsForReadsOrWrites.compute(
            [loop.writes for loop in loops], estimator.symbols
        )
        return cls(
            reads=reads,
            writes=writes,
            memory=reads + writes,
        )


@dataclasses.dataclass
class MemoryStats:
    """Memory usage stats collected for each generated kernel"""

    persistent: StatsForKernelType
    looped: StatsForKernelType

    def get(self, persistent: bool) -> StatsForKernelType:
        return self.persistent if persistent else self.looped

    @classmethod
    def compute(cls, estimator: MemoryEstimator) -> typing.Self:
        persistent = StatsForKernelType.compute([estimator.persistent], estimator)
        if len(estimator.loops) == 1 and not (
            estimator.outside_loop and estimator.loops[0]
        ):
            looped = persistent  # loops/persistent is the same in this common case
        else:
            looped = StatsForKernelType.compute(
                [estimator.outside_loop, *estimator.loops], estimator
            )
        return cls(
            persistent=persistent,
            looped=looped,
        )
