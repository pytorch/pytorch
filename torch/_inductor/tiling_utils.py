import dataclasses
import itertools
import logging
import traceback
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Literal, overload, TYPE_CHECKING, TypeVar, Union

import sympy

import torch
from torch._dynamo.utils import counters
from torch._inductor.dependencies import index_vars_no_squeeze, ReadWrites
from torch._inductor.utils import sympy_product, sympy_subs
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Identity
from torch.utils._sympy.solve import try_solve
from torch.utils._sympy.symbol import symbol_is_type, SymT

from .virtualized import V


T = TypeVar("T")
U = TypeVar("U")


Split = tuple[sympy.Expr, ...]
VarsAndRanges = tuple[list[sympy.Symbol], list[sympy.Expr]]


log = logging.getLogger(__name__)
loop_tiling_log = torch._logging.getArtifactLogger(__name__, "loop_tiling")
from torch.utils._sympy.functions import FloorDiv, ModularIndexing


# A tile must be wider than this to be worth splitting a var into.
MIN_TILING_BLOCK = 8

# Accesses divided by a symbolic size must carry at least this share of a kernel's
# memory score for the div/mod-removing split to pay for a 2D tiling.
MIN_DIVMOD_SPLIT_SHARE = 0.5

# XBLOCK range of a kernel tiled by a symbolic size: the size can differ at run time
# from the hint the configs were picked for, so neither mask most of a block nor
# scatter rows when it does.
DIVMOD_SPLIT_XBLOCK_RANGE = (2 * MIN_TILING_BLOCK, 64)


if TYPE_CHECKING:
    from torch._inductor.scheduler import (
        BaseSchedulerNode,
        FusedSchedulerNode,
        SchedulerNode,
    )


def solve_for_zero(expr: sympy.Expr) -> sympy.Expr | None:
    """
    Given an expr with a single free symbol, solve for a constant relation that would make
    this expression 0.
    """
    if isinstance(expr, FloorDiv):
        return None
    if not expr.free_symbols:
        return None

    if len(expr.free_symbols) != 1:
        raise AssertionError(
            f"expected exactly 1 free symbol, got {len(expr.free_symbols)}"
        )
    free_symbol = next(iter(expr.free_symbols))
    if isinstance(expr, ModularIndexing):
        out = try_solve(sympy.Eq(expr.args[0], expr.args[2]), free_symbol)
    else:
        out = try_solve(sympy.Eq(expr, 0), free_symbol)
    if not out or not out[1].is_constant():
        return None
    return out[1]


def solve_for_tiling(expr: sympy.Expr) -> sympy.Expr | None:
    """
    Giving an expr with a single free symbol, try to find a tiling that would
    make the expression coalesced with respect to that symbol.

    Tiling an expression `x` by `y` means that the expression will now be indexed
    by both the original (x) and by (x * y). So we are looking for a
    multiplicative factor that will make ((x + 1) * y) - (x * y) == 1.

    To simplify things for sympy, we'll try just x * y == 1, check x(1) and x(0).
    """

    if len(expr.free_symbols) != 1:
        return None

    free_symbol = next(iter(expr.free_symbols))

    def _solve_simple_expr(expr: sympy.Expr) -> sympy.Expr | None:
        if expr.has(ModularIndexing) or expr.has(FloorDiv):
            # the div approximation could not eliminate all ModularIndexing /
            # FloorDiv nodes; we cannot solve this expression
            return None
        if len(expr.free_symbols) != 1:
            return None

        out = try_solve(sympy.Eq(expr, 1), free_symbol)
        if not out or not out[1].is_constant():
            return None
        return out[1]

    # Sympy solving is very limited with ModularIndexing and FloorDiv,
    # but good otherwise.
    if not expr.has(ModularIndexing) and not expr.has(FloorDiv):
        return _solve_simple_expr(expr)

    required_values = []
    eq_1_expressions = []

    # very piecemeal solution if ModularIndexing or FloorDiv involved.
    # Look for terms we'll try to make 0, and then other terms we'll try to make 1.
    # Expand as needed.
    for arg in sympy.Add.make_args(expr):
        # Try to make mul terms 0
        if isinstance(arg, sympy.Mul):
            seen = False
            # TODO - only need one of these to be solvable to zero
            for mul_arg in arg.args:
                out = solve_for_zero(mul_arg)
                if out is None:
                    continue

                if not out.is_constant():
                    raise AssertionError(f"expected constant, got {out}")
                seen = True
                required_values.append(out)

            if not seen:
                return None
        else:
            eq_1_expressions.append(arg)

    if not eq_1_expressions:
        return None

    eq_1_expr = sum(eq_1_expressions)

    def indexing_div_rep(
        x: sympy.Expr,
        y: sympy.Expr,
        z: sympy.Expr | None = None,
    ) -> sympy.Expr:
        return x / y

    # For the purposes of tiling/coalesced access, approximate ModularIndexing and FloorDiv
    # then check later. simultaneous=False rebuilds bottom up, collapsing nested
    # occurrences in one pass; the second sweep catches nodes that FloorDiv eval
    # reintroduces while rebuilding. Leftovers make _solve_simple_expr bail out.
    eq_1_expr_simplified = eq_1_expr
    for _ in range(2):
        # pyrefly: ignore [missing-attribute]
        eq_1_expr_simplified = eq_1_expr_simplified.replace(
            ModularIndexing, indexing_div_rep, simultaneous=False
        ).replace(FloorDiv, indexing_div_rep, simultaneous=False)

    out = _solve_simple_expr(eq_1_expr_simplified)

    # since we approximated FloorDiv/ModularIndexing, double check here
    if not out or sympy_subs(eq_1_expr, {free_symbol: out}) != 1:
        return None

    required_values.append(out)

    if len(OrderedSet(required_values)) == 1:
        return required_values[0]

    return None


def find_broadcast_var(
    index: sympy.Expr, var_ranges: dict[sympy.Expr, int]
) -> sympy.Expr | None:
    """
    Try to find the variable that this index is broadcast over.
    A broadcast pattern is one where consecutive values of a variable
    access the same memory location (e.g., x // 10).
    """
    # Approximate analysis by evaluating at 1 and 0
    variables: dict[sympy.Symbol, int] = {}
    for v in index.free_symbols:
        if v in var_ranges:
            variables[v] = 0
        else:
            variables[v] = get_hint(v)

    zero_index = sympy_subs(index, variables)
    for v in var_ranges:
        if v not in index.free_symbols:
            continue

        variables[v] = 1
        try:
            new_val = sympy_subs(index, variables)
        except ZeroDivisionError:
            loop_tiling_log.info("zero division error %s %s", index, variables)
            continue
        # Broadcast means the value doesn't change when the variable increments
        if new_val == zero_index:
            return v
        variables[v] = 0

    return None


def find_coalesced_var(
    index: sympy.Expr, var_ranges: dict[sympy.Expr, int]
) -> sympy.Expr | None:
    """
    Try to find the symbol which coalesces this index
    """
    top_level_terms = sympy.Add.make_args(index)
    for v in var_ranges:
        if v in top_level_terms:
            return v

    # Approximate analysis by evaluating at 1 and 0
    variables: dict[sympy.Symbol, int] = {}
    for v in index.free_symbols:
        if v in var_ranges:
            variables[v] = 0
        else:
            variables[v] = get_hint(v)

    zero_index = sympy_subs(index, variables)
    for v in var_ranges:
        variables[v] = 1
        try:
            new_val = sympy_subs(index, variables)
        except ZeroDivisionError:
            loop_tiling_log.info("zero division error %s %s", index, variables)
            continue
        if new_val - zero_index == 1:
            variables[v] = 2
            # in some more complex expressions, 0->1 will be coalesced,
            # but not 1->2
            if (sympy_subs(index, variables) - new_val) == 1:
                return v
        variables[v] = 0

    return None


def has_indirect_access(memory_expr: sympy.Expr) -> bool:
    """
    Check if this memory expression has any indirect indexing.
    """
    return any(symbol_is_type(s, SymT.INDIRECT) for s in memory_expr.free_symbols)


@dataclasses.dataclass(frozen=True)
class FusedNormalizedReadsWrites:
    """
    Normalized reads and writes for nodes in the same FusedSchedulerNode.
    """

    index_vars: OrderedSet[sympy.Symbol]
    reduce_vars: OrderedSet[sympy.Symbol]
    reads: dict[sympy.Expr, OrderedSet[str]]
    writes: dict[sympy.Expr, OrderedSet[str]]
    var_ranges: dict[sympy.Symbol, int]


@dataclasses.dataclass(frozen=True)
class _FusedNodeView:
    nodes: Sequence["BaseSchedulerNode"]
    read_writes: ReadWrites
    group: Any

    def get_nodes(self) -> Sequence["BaseSchedulerNode"]:
        return self.nodes

    def get_buffer_names(self) -> OrderedSet[str]:
        return OrderedSet.union(*(node.get_buffer_names() for node in self.nodes))

    def get_operation_names(self) -> OrderedSet[str]:
        return OrderedSet(node.get_name() for node in self.nodes)


@overload
def get_pw_red_splits(
    n: "SchedulerNode",
    pointwise_numel: sympy.Expr,
    red_numel: sympy.Expr,
    none_if_not_divisible: Literal[True],
) -> tuple[VarsAndRanges, VarsAndRanges] | None: ...


@overload
def get_pw_red_splits(
    n: "SchedulerNode",
    pointwise_numel: sympy.Expr,
    red_numel: sympy.Expr,
    none_if_not_divisible: Literal[False] = False,
) -> tuple[VarsAndRanges, VarsAndRanges]: ...


def get_pw_red_splits(
    n: "SchedulerNode",
    pointwise_numel: sympy.Expr,
    red_numel: sympy.Expr,
    none_if_not_divisible: bool = False,
) -> tuple[VarsAndRanges, VarsAndRanges] | None:
    # nb: use statically_known_equals here to mimic scheduler.
    # TODO : store type of split/broadcast on fused node itself,
    # instead of re-deriving it.
    if n.is_reduction() or V.graph.sizevars.statically_known_equals(
        sympy_product(n._body.sizes[0]), pointwise_numel
    ):
        # pyrefly: ignore [bad-return]
        return (
            (n._body.iter_vars, n._body.sizes[0]),
            (n._body.reduce_vars, n._body.sizes[1]),
        )  # type: ignore[return-value]

    if get_hint(sympy_product(n._body.sizes[0])) != get_hint(
        pointwise_numel * red_numel  # type: ignore[operator]
    ):
        raise AssertionError(
            "expected pointwise sizes to match pointwise_numel * red_numel"
        )
    i = len(n._body.sizes[0]) - 1
    prod = 1
    while i >= 0:
        prod *= n._body.sizes[0][i]
        if prod == red_numel:
            break
        i -= 1

    if i >= 0:
        pw_splits = n._body.sizes[0][0:i]
        iter_vars = n._body.iter_vars[0:i]

        red_splits = n._body.sizes[0][i:]
        red_vars = n._body.iter_vars[i:]
        return (iter_vars, pw_splits), (red_vars, red_splits)  # type: ignore[return-value]

    if none_if_not_divisible:
        return None
    else:
        # pyrefly: ignore [bad-return]
        return (
            (n._body.iter_vars, n._body.sizes[0]),
            (n._body.reduce_vars, n._body.sizes[1]),
        )  # type: ignore[return-value]


class NodeSplitGetter:
    """
    Finds a Pointwise, Reduction Split that compatible with all nodes in a SchedulerNode.
    """

    def __init__(
        self,
        node: Union["_FusedNodeView", "FusedSchedulerNode", "SchedulerNode"],
    ):
        self.node = node
        self.pointwise_numel: sympy.Expr = node.group[1][0]
        self.red_numel: sympy.Expr = node.group[1][1]

        self.pw_split_options: dict[int, OrderedSet[Split]] = defaultdict(OrderedSet)
        self.red_split_options: dict[int, OrderedSet[Split]] = defaultdict(OrderedSet)

        self.reduction_split: Split = ()
        self.all_node_sizes: OrderedSet[tuple[Split, Split]] = OrderedSet()

        fused_group = node.group[1]
        for n in reversed(node.get_nodes()):
            if not isinstance(n, torch._inductor.scheduler.SchedulerNode):
                continue

            # if we can't split the pw ranges into a (pw, red) split,
            # don't add as a split option, but do make sure we check that this size
            # is splittable
            maybe_splits = get_pw_red_splits(
                n, self.pointwise_numel, self.red_numel, none_if_not_divisible=True
            )
            if maybe_splits is None:
                self.all_node_sizes.add(n._body.sizes)
                continue

            (_, n_pw_splits), (_, n_red_splits) = maybe_splits

            # fill in reduction size
            n_pw_splits, n_red_splits = (
                torch._inductor.codegen.simd.SIMDKernel.prepare_split_iteration_lengths(
                    fused_group, (n_pw_splits, n_red_splits), self.red_numel
                )
            )

            self.pw_split_options[len(n_pw_splits)].add(tuple(n_pw_splits))
            self.red_split_options[len(n_red_splits)].add(tuple(n_red_splits))

            if n_red_splits != ():
                self.reduction_split = (sympy_product(n_red_splits),)

            n_size = (tuple(n_pw_splits), tuple(n_red_splits))
            self.all_node_sizes.add(n_size)

        self.seen_pw_splits: OrderedSet[Split] = OrderedSet()

    def get_node_splits(self) -> tuple[Split, Split]:
        """
        Get a compatible pointwise, reduction split of the node
        """

        if len(self.all_node_sizes) == 1:
            return next(iter(self.all_node_sizes))

        if len(self.pw_split_options) == 0:
            return ((self.pointwise_numel,), (self.red_numel,))

        max_pw_split = max(self.pw_split_options.keys())
        max_red_split = max(self.red_split_options.keys())

        def add_combined_split_options(
            split_options: dict[int, OrderedSet[Split]], curr_length: int
        ) -> None:
            for split in split_options[curr_length]:
                for i in range(len(split) - 1):
                    new_split = tuple(
                        split[0:i] + (sympy_product(split[i : i + 2]),) + split[i + 2 :]
                    )
                    split_options[len(new_split)].add(new_split)

        max_total_splits = max_pw_split + max_red_split
        for curr_iter, total_splits in enumerate(range(max_total_splits, 0, -1)):
            for pw_split_len in range(total_splits, 0, -1):
                for pw_split in self.pw_split_options[pw_split_len]:
                    for red_split in self.red_split_options[
                        total_splits - pw_split_len
                    ]:
                        if out := self.try_split(pw_split, red_split):
                            return out

            add_combined_split_options(self.pw_split_options, max_pw_split - curr_iter)
            add_combined_split_options(
                self.red_split_options, max_red_split - curr_iter
            )

        # if for whatever reason we couldn't split above, return default split
        return ((self.pointwise_numel,), (self.red_numel,))

    def try_split(self, pw: Split, red: Split) -> tuple[Split, Split] | None:
        """
        See if this split is compatible, and potentially returning a longer split
        than the input.
        """

        from torch._inductor.codegen.simd import CantSplit, SIMDKernel

        if pw in self.seen_pw_splits:
            return None
        self.seen_pw_splits.add(pw)

        for n_pw, n_red in self.all_node_sizes:
            try:
                groups = pw + red
                lengths = (n_pw, n_red)
                splits, getters = SIMDKernel._split_iteration_ranges(groups, lengths)
            except CantSplit:
                return None

            if len(getters) != 2:
                raise AssertionError(f"expected 2 getters, got {len(getters)}")
            pw_group_splits = splits[: len(pw)]
            # if we had to divide a variable into two to do this split,
            # then lets try the larger, induced split.
            # e.g. splitting (12, 2) into (2, 12) will split the first var into:
            # (2, 6) and produce an overall split of (2, 6, 2)
            flattened_pw_splits = tuple(itertools.chain.from_iterable(pw_group_splits))
            if flattened_pw_splits != pw:
                if out := self.try_split(flattened_pw_splits, red):
                    return out

        return pw, red


def apply_var_mapping(
    iter_vars: list[sympy.Symbol],
    red_vars: list[sympy.Symbol],
    norm_pw_vars: list[sympy.Symbol],
    norm_red_vars: list[sympy.Symbol],
    new_ranges: list[list[sympy.Expr]],
    return_getters_groups: list[list[Callable[[list[sympy.Expr]], sympy.Expr]]],
) -> dict[sympy.Symbol, sympy.Expr]:
    """Maps original variables to expressions using normalized variables."""

    # the output of split_iteration_range is a new_ranges, return_getters_groups
    # new_ranges is a flattened list of ranges corresponding to the new pw and red vars
    # for example, taking in pw vars of range (6, 6) to normalized range [36],
    # new_ranges would be [[6, 6]]
    # There is a return_getter callable for each input iter_var and red_vars.
    # if you flatten out all of the ranges, and create a variable for each index,
    # then applying the flattening vars to the callables in return_getters_groups
    # gives you the mapping from input vars -> flattened vars.
    # From there, we can compute the output, normalized variables.
    # For instance [6, 6] corresponding to flat vars v0, v1 will be
    # v0 + 6 * v1

    # Create flattened iteration variables
    num_vars = sum(len(s) for s in new_ranges)
    flat_vars = sympy.symbols(f"v_0:{num_vars}")
    count = 0

    if len(iter_vars) == 0 and len(red_vars) == 0:
        return {}

    if len(new_ranges) != len(norm_pw_vars + norm_red_vars):
        raise AssertionError(
            f"expected len(new_ranges) == len(norm_pw_vars + norm_red_vars), "
            f"got {len(new_ranges)} and {len(norm_pw_vars + norm_red_vars)}"
        )
    apply_groups = []
    for group in return_getters_groups:
        apply_groups.append([g(flat_vars) for g in group])

    iter_vars_to_flat_vars = {}
    for i, (group, var_group) in enumerate(
        zip(apply_groups, (iter_vars, red_vars), strict=True)
    ):
        # if the node has sizes (p0, 1) and the fused node is (p0, r0)
        # the reduction var gets filled in for split_iteration_range
        if len(group) != len(var_group):
            if i != 1:
                raise AssertionError(f"expected i == 1, got {i}")
            if len(var_group) != 0:
                raise AssertionError(
                    f"expected empty var_group, got len {len(var_group)}"
                )
            continue

        iter_vars_to_flat_vars.update({v: g for g, v in zip(group, var_group)})

    count = 0
    flat_vars_to_new_vars = {}
    for new_range, new_var in zip(
        new_ranges, norm_pw_vars + norm_red_vars, strict=True
    ):
        range_vars = []
        for _ in range(len(new_range)):
            range_vars.append(flat_vars[count])
            count += 1

        prod = 1
        for i in range(len(new_range) - 1, -1, -1):
            flat_vars_to_new_vars[range_vars[i]] = new_var * prod
            prod = new_range[i] * prod

    return {
        k: sympy_subs(v, flat_vars_to_new_vars)
        for k, v in iter_vars_to_flat_vars.items()
    }


def extract_normalized_read_writes(
    node: Union["_FusedNodeView", "FusedSchedulerNode", "SchedulerNode"],
) -> FusedNormalizedReadsWrites | None:
    """Extracts index variables, reduce variables, read/write expressions, and variable ranges from a fused node."""
    reads: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)
    writes: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)

    all_output_names = node.get_buffer_names()
    op_names = node.get_operation_names()
    outputs: OrderedSet[str] = OrderedSet()
    removed_buffers: OrderedSet[str] = OrderedSet()
    for buf_name in all_output_names:
        if V.graph.scheduler.can_buffer_be_removed_through_fusion(buf_name, op_names):
            removed_buffers.add(buf_name)
        else:
            outputs.add(buf_name)

    inputs = OrderedSet(
        dep.name for dep in node.read_writes.reads if dep.name not in removed_buffers
    )

    pointwise_numel: sympy.Expr = node.group[1][0]
    red_numel: sympy.Expr = node.group[1][1]

    pw_splits, red_splits = NodeSplitGetter(node).get_node_splits()

    # lets use different prefix (`n`) to distinguish
    (norm_pw_vars, norm_red_vars), ranges = index_vars_no_squeeze(
        pw_splits, red_splits, prefix="n"
    )

    for n in list(node.get_nodes()):
        if not isinstance(n, torch._inductor.scheduler.SchedulerNode):
            continue

        body = n._body

        n_reads: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)
        n_writes: dict[sympy.Expr, OrderedSet[str]] = defaultdict(OrderedSet)

        # TODO - will the names for all the inputs/outputs accurately
        # reflect mutation, or do I need to remap with mutation_real_name
        for inp in inputs:
            for expr in body.get_all_read_expr(inp):
                n_reads[expr].add(inp)

        for out in outputs:
            for expr in body.get_all_write_expr(out):
                n_writes[expr].add(out)

        if not n_reads and not n_writes:
            continue

        (iter_vars, n_pw_splits), (red_vars, n_red_splits) = get_pw_red_splits(
            n, pointwise_numel, red_numel
        )

        groups = pw_splits + red_splits
        lengths = (n_pw_splits, (n_red_splits))
        lengths = (
            torch._inductor.codegen.simd.SIMDKernel.prepare_split_iteration_lengths(
                groups, lengths, red_numel
            )
        )
        try:
            new_ranges, return_getters_groups = (
                torch._inductor.codegen.simd.SIMDKernel._split_iteration_ranges(
                    groups, lengths
                )
            )
        except torch._inductor.codegen.simd.CantSplit as e:
            # occasionally with dynamic shapes, we will be unable to prove
            # divisibility
            if not (pointwise_numel.free_symbols or red_numel.free_symbols):
                raise AssertionError(
                    "expected dynamic shapes (free symbols) when split fails"
                ) from e
            return None

        var_map = apply_var_mapping(
            iter_vars,
            red_vars,
            norm_pw_vars,
            norm_red_vars,
            new_ranges,
            return_getters_groups,
        )

        # We create Identity sympy.Functions to prevent expansion to int64,
        # unwrap for tiling analysis.
        def remove_identity(expr: sympy.Expr) -> sympy.Expr:
            return expr.replace(Identity, lambda x: x)

        n_reads_new = {
            sympy_subs(remove_identity(read), var_map): v for read, v in n_reads.items()
        }
        n_writes_new = {
            sympy_subs(remove_identity(write), var_map): v
            for write, v in n_writes.items()
        }

        for expr, buf_names in n_reads_new.items():
            reads[expr] |= buf_names

        for expr, buf_names in n_writes_new.items():
            writes[expr] |= buf_names

    reads = {
        V.graph.sizevars.simplify_with_ranges(r, ranges): v for r, v in reads.items()
    }
    writes = {
        V.graph.sizevars.simplify_with_ranges(w, ranges): v for w, v in writes.items()
    }

    fused_out = FusedNormalizedReadsWrites(
        norm_pw_vars,  # type: ignore[arg-type]
        norm_red_vars,  # type: ignore[arg-type]
        reads,
        writes,
        ranges,
    )
    loop_tiling_log.info("Normalized Fused reads: %s", fused_out)
    return fused_out


def get_score(
    addr: sympy.Expr, var_ranges: dict[sympy.Symbol, int], buf_names: OrderedSet[str]
) -> int:
    """
    Score addr according to its approximate size.
    """
    # TODO - deduplicate with candidate_tilings
    var_sizes = []
    for v in addr.free_symbols:
        v_size = var_ranges.get(v)
        # TODO - reason about indirect vars
        if not symbol_is_type(v, SymT.INDIRECT) and v_size is not None:
            var_sizes.append(v_size)
    from .virtualized import V

    return V.graph.sizevars.optimization_hint(sympy_product(var_sizes))


def try_get_buf_size(buf_name: str) -> int | None:
    buf = V.graph.try_get_buffer(buf_name)
    if not buf:
        return None
    return V.graph.sizevars.optimization_hint(sympy_product(buf.get_size()))


def get_hint(v: sympy.Expr | int) -> int:
    if isinstance(v, int):
        return v
    else:
        return V.graph.sizevars.optimization_hint(v)


@dataclasses.dataclass(frozen=True)
class VarTiling:
    """
    Tiling of a var by `tiling_factor`, which may be symbolic.

    `score` is the memory score of the accesses the split improves. With `coalescing`
    they become coalesced. Without it the split only removes runtime division/modulo
    by a symbolic `tiling_factor` from the indexing of the accesses whose index
    divides `var` by it; it does not change whether they are coalesced, so the split
    only breaks ties between tilings that coalesce the same memory.
    """

    var: sympy.Symbol
    tiling_factor: int | sympy.Expr
    score: int
    coalescing: bool = True


@dataclasses.dataclass(frozen=True)
class CoalesceVarAnalysis:
    # Var -> Memory Score - not strictly the amount of memory
    # because we multiply writes x2
    # TODO: separate into dataclass that holds mem, dtype, is_write
    coalesced_by_var: dict[sympy.Expr, int]

    uncoalesced_addrs: dict[sympy.Expr, int]

    norm_read_writes: FusedNormalizedReadsWrites

    suggested_split: VarTiling | None = None


def _symbolic_divisor_split(
    norm_read_writes: "FusedNormalizedReadsWrites",
    addr_scores: dict[sympy.Expr, int],
) -> VarTiling | None:
    """
    Split the innermost iteration var of a pointwise kernel by a symbolic size it is divided by.

    With dynamic shapes a flattened var such as n1 in [0, H*D) is indexed as n1 // D and
    ModularIndexing(n1, 1, D) when D is a symbol. Those are runtime integer divisions per
    element, and they also hide that each run of D elements is contiguous. Tiling n1 by D
    gives the x tile a plain index; the quotient joins the outer vars on y. D must
    provably divide the var's range, so the split is exact for every shape; the size
    hint only decides whether the x tile is wide enough.
    """
    index_vars = norm_read_writes.index_vars
    if norm_read_writes.reduce_vars or not index_vars:
        return None
    var = next(reversed(index_vars))
    var_range = norm_read_writes.var_ranges[var]
    # A constant range (possibly a plain int) cannot be proven a multiple of a symbolic divisor.
    if not isinstance(var_range, sympy.Expr) or not var_range.free_symbols:
        return None

    divisor_scores: Counter[sympy.Expr] = Counter()
    for memory_expr, score in addr_scores.items():
        divisors = OrderedSet[sympy.Expr]()
        for node in sympy.preorder_traversal(memory_expr):
            if isinstance(node, FloorDiv):
                base, div = node.args
            elif isinstance(node, ModularIndexing):
                base, div, mod = node.args
                if div == 1:
                    div = mod
            else:
                continue
            if base == var and div.free_symbols:
                divisors.add(div)
        for div in divisors:
            divisor_scores[div] += score

    sizevars = V.graph.sizevars
    total_score = sum(addr_scores.values())
    if not total_score:
        return None
    for div, score in divisor_scores.most_common():
        loop_tiling_log.debug(
            "symbolic divisor %s of %s: score share %.3f", div, var, score / total_score
        )
        if score < MIN_DIVMOD_SPLIT_SHARE * total_score:
            break
        if div == var_range or not sizevars.statically_known_multiple_of(
            var_range, div
        ):
            continue
        # The quotient joins the outer vars on y, so only the new x tile has to be
        # wide and aligned. Like the other tiling heuristics this uses the size hint.
        hint = sizevars.optimization_hint(div, fallback=0)
        if hint < DIVMOD_SPLIT_XBLOCK_RANGE[0] or hint % MIN_TILING_BLOCK != 0:
            continue
        return VarTiling(var, div, score, coalescing=False)
    return None


def _analyze_memory_coalescing(
    fused_node: Union["_FusedNodeView", "FusedSchedulerNode", "SchedulerNode"],
) -> CoalesceVarAnalysis | None:
    """
    Implementation for BaseSchedulerNode.get_coalesce_analysis().
    Call that node method so loop-transform cache invalidation is honored.

    The analysis only guides tiling, so a failure falls back to the default
    tiling (None) instead of failing the compile.
    """
    try:
        return _analyze_memory_coalescing_impl(fused_node)
    except Exception as e:
        counters["inductor"]["coalesce_analysis_failed"] += 1
        torch._logging.warning_once(
            log,
            "Coalesce tiling analysis failed, using default tiling: %s: %s",
            type(e).__name__,
            # warning_once caches its args; keep the key bounded
            str(e)[:200],
            exc_info=True,
        )
        torch._logging.trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "coalesce_analysis_failed",
                "encoding": "string",
            },
            payload_fn=traceback.format_exc,
        )
        return None


def _analyze_memory_coalescing_impl(
    fused_node: Union["_FusedNodeView", "FusedSchedulerNode", "SchedulerNode"],
) -> CoalesceVarAnalysis | None:
    """
    Find variables that coalesce the reads and writes and score the total size.

    If uncoalesced memory expressions are found, look for additionally tiling of variables
    which will coalesce memory accesses.

    For instance - for the following expression:

    (32*p0) // 2048

    Tiling p0 by 64 will make this expression coalesced.
    """

    norm_read_writes = extract_normalized_read_writes(fused_node)

    if norm_read_writes is None:
        return None

    reads = norm_read_writes.reads
    writes = norm_read_writes.writes
    var_ranges = norm_read_writes.var_ranges

    coalesced_by_var: dict[sympy.Symbol, int] = Counter()
    uncoalesced_addrs: dict[sympy.Expr, int] = Counter()
    addr_scores: dict[sympy.Expr, int] = Counter()

    # Only check pointwise-only kernels
    index_vars = norm_read_writes.index_vars
    reduce_vars = norm_read_writes.reduce_vars
    innermost_var = (
        next(reversed(index_vars)) if index_vars and not reduce_vars else None
    )

    for is_read, (memory_expr, buf_names) in itertools.chain(
        ((True, item) for item in reads.items()),
        # pyrefly: ignore [bad-argument-type]
        ((False, item) for item in writes.items()),
    ):
        size = get_score(memory_expr, var_ranges, buf_names)
        if size == 0:
            continue

        # accesses with indirect expressions are never coalesced
        indirect_expr = has_indirect_access(memory_expr)

        if indirect_expr:
            maybe_coalesced_var = None
        else:
            maybe_coalesced_var = find_coalesced_var(memory_expr, var_ranges)
            # while broadcasting vars are not technically coalesced,
            # accesses at least stay in cache, so they provide most of the benefit.
            # treat the same for now.
            if maybe_coalesced_var is None:
                maybe_coalesced_var = find_broadcast_var(memory_expr, var_ranges)

        total_score = 0
        for buf_name in buf_names:
            if (buf := V.graph.try_get_buffer(buf_name)) and (
                buf_size := try_get_buf_size(buf_name)
            ):
                # constrain by buf size since we'll read at most that many elements
                # score could be more through either masking or by broadcasting (e.g. x // 16)
                total_score += min(buf_size, size) * buf.dtype.itemsize

        # coalesced writes more important
        total_score *= 1 if is_read else 2
        addr_scores[memory_expr] += total_score

        if maybe_coalesced_var:
            # Check if the coalescing is already achieved in 1D iteration.
            # Skip the innermost variable: it always varies across threads,
            # so its coalescing is always real.
            already_coalesced_1d = False
            if innermost_var is not None and maybe_coalesced_var != innermost_var:
                # Evaluate stride at two points (0->1 and 1->2) to catch
                # non-linear expressions that only look coalesced at the origin.
                subs = dict.fromkeys(var_ranges, 0)
                try:
                    val_0 = sympy_subs(memory_expr, subs)
                    subs[innermost_var] = 1
                    val_1 = sympy_subs(memory_expr, subs)
                    stride_01 = val_1 - val_0
                    if stride_01 in (0, 1):
                        subs[innermost_var] = 2
                        val_2 = sympy_subs(memory_expr, subs)
                        stride_12 = val_2 - val_1
                        if stride_12 in (0, 1):
                            already_coalesced_1d = True
                except (ZeroDivisionError, TypeError):
                    pass

            if not already_coalesced_1d:
                coalesced_by_var[maybe_coalesced_var] += total_score
            else:
                coalesced_by_var[innermost_var] += total_score
        else:
            uncoalesced_addrs[memory_expr] += total_score

    symbolic_split = _symbolic_divisor_split(norm_read_writes, addr_scores)

    if not uncoalesced_addrs:
        return CoalesceVarAnalysis(
            coalesced_by_var=coalesced_by_var,
            uncoalesced_addrs=uncoalesced_addrs,
            norm_read_writes=norm_read_writes,
            suggested_split=symbolic_split,
        )

    # map from var -> tiling -> total_score
    tiling_scores: dict[sympy.Expr, dict[int, int]] = defaultdict(Counter)

    for uncoalesced_expr, addr_score in uncoalesced_addrs.items():
        if has_indirect_access(uncoalesced_expr):
            continue

        expr_subs = dict.fromkeys(var_ranges.keys(), 0)
        for v in uncoalesced_expr.free_symbols & var_ranges.keys():
            # skip non iter/reduce var variables
            if v not in var_ranges:
                continue
            # skip small addrs
            if addr_score == 0:
                continue

            del expr_subs[v]
            single_var_expr = sympy_subs(uncoalesced_expr, expr_subs)
            expr_subs[v] = 0

            if len(single_var_expr.free_symbols) != 1:
                continue

            tiling_factor = solve_for_tiling(single_var_expr)

            if (
                tiling_factor is None
                or not tiling_factor.is_constant()
                or not tiling_factor.is_integer
            ):
                continue

            tiling_factor = int(tiling_factor)
            if not V.graph.sizevars.statically_known_lt(tiling_factor, var_ranges[v]):
                continue

            # TODO - if a var is in the middle, such as [n0, n1, n2]
            # n1 can be split beyond range

            if not all(
                V.graph.sizevars.statically_known_leq(MIN_TILING_BLOCK, block)
                for block in (tiling_factor, var_ranges[v] // tiling_factor)
            ):
                continue

            tiling_scores[v][tiling_factor] += addr_score

    if len(tiling_scores) == 0:
        return CoalesceVarAnalysis(
            coalesced_by_var=coalesced_by_var,
            uncoalesced_addrs=uncoalesced_addrs,
            norm_read_writes=norm_read_writes,
            suggested_split=symbolic_split,
        )

    best_tiling: tuple[sympy.Expr, int] | None = None
    best_tiling_score = 0

    for var, tiling_counter in tiling_scores.items():
        for tile, tile_score in tiling_counter.items():
            if tile_score > best_tiling_score:
                best_tiling = (var, tile)
                best_tiling_score = tile_score

    if best_tiling is None:
        return CoalesceVarAnalysis(
            coalesced_by_var=coalesced_by_var,
            uncoalesced_addrs=uncoalesced_addrs,
            norm_read_writes=norm_read_writes,
            suggested_split=symbolic_split,
        )

    # TODO - for strictly pointwise fusions,
    # we can consider just swizzling the var if the var we are going to tile
    # does not coalesce a significant portion of global reads
    # TODO - could also prefer index var splits to reduction, better tested
    return CoalesceVarAnalysis(
        coalesced_by_var=coalesced_by_var,
        uncoalesced_addrs=uncoalesced_addrs,
        norm_read_writes=norm_read_writes,
        suggested_split=VarTiling(best_tiling[0], best_tiling[1], best_tiling_score),
    )


def analyze_memory_coalescing_for_nodes(
    nodes: Sequence["BaseSchedulerNode"],
) -> CoalesceVarAnalysis | None:
    if not nodes:
        return None

    from torch._inductor import scheduler

    node_types = (scheduler.FusedSchedulerNode, scheduler.SchedulerNode)
    if not all(isinstance(node, node_types) for node in nodes):
        return None

    if len(nodes) == 1:
        return nodes[0].get_coalesce_analysis()

    graph_scheduler = getattr(V.graph, "scheduler", None)
    if graph_scheduler is not None:
        fused_node = graph_scheduler.name_to_fused_node.get(nodes[0].get_first_name())
        if fused_node is not None:
            fused_nodes = list(fused_node.get_nodes())
            if len(fused_nodes) == len(nodes) and all(
                fused is node for fused, node in zip(fused_nodes, nodes, strict=True)
            ):
                return fused_node.get_coalesce_analysis()

    return _analyze_memory_coalescing(
        _FusedNodeView(
            nodes=nodes,
            read_writes=ReadWrites.merge_list([node.read_writes for node in nodes]),
            group=max(nodes, key=lambda node: int(node.is_reduction())).group,
        )
    )
