"""Row-chained kernels. See Note [Row-chained kernels]."""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import ModularIndexing
from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges

from . import config, ir
from .choices import PERSISTENT_INNER_REDUCTION_THRESHOLD
from .codegen.simd_kernel_features import SIMDKernelFeatures
from .loop_body import MemoryUsageType
from .runtime.runtime_utils import is_power_of_2, next_power_of_2
from .scheduler import (
    BaseSchedulerNode,
    FusedMixOrderReductions,
    FusedSchedulerNode,
    NopKernelSchedulerNode,
    SchedulerNode,
)
from .utils import get_current_backend, sympy_index_symbol
from .virtualized import V


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .codegen.simd import SIMDScheduling
    from .scheduler import Scheduler


fusion_log = torch._logging.getArtifactLogger(__name__, "fusion")


# Note [Row-chained kernels]
#
# After fusion, consecutive kernels often all work row by row over the same
# rows but cannot fuse, because their (numel, rnumel) groups differ. MoE routing
# is an example: a [T*G, P] group top-2, a [T, G] group top-k, a [T, E] masked
# top-k and a [T, K] gather all work on token rows T. Each becomes a launch and
# every intermediate makes an HBM round trip.
#
# A row chain runs such a run of kernels ("members") as one kernel:
#
#   1. Rows. rows = gcd of the members' numels. Member i has
#      m_i = numel_i / rows x elements per row (a power of 2).
#   2. Ownership. Each program owns XBLOCK rows and runs every member's
#      unchanged body over them in order: member i covers x elements
#      [pid * XBLOCK * m_i, (pid + 1) * XBLOCK * m_i).
#   3. Legality. Members exchange data through global memory, so every access
#      by a member to a storage that some member writes must stay inside the
#      accessing program's rows: with S = ceil(storage_size / rows), the element
#      a program touches for row t lies in [t * S, (t + 1) * S). This is proved
#      symbolically from each node's loop body, including indirect indices
#      (bounded by their indirect_indexing size). Then no two programs touch
#      the same element of such a storage, and no grid-wide synchronization is
#      needed.
#   4. Ordering. Inside a program, a CTA barrier between members that share a
#      written storage orders their accesses (as Inductor already does for
#      read-after-write inside one kernel, see TritonKernel.load).
#
# Data written by one member and read by the next stays in L1/L2, and the run
# needs one launch. Members keep their own iteration spaces, so this fuses
# reductions over different extents (group P, groups G, experts E, top-K) that
# share only the row index, and scatters/gathers along the row.
#
# Profitability. A chain does the members' loads, stores and arithmetic
# unchanged and replaces each kernel boundary (a launch and a grid-wide wait)
# by at most one CTA barrier, which orders strictly less. What members give up
# is their own launch configuration: the chain is tuned as one persistent row
# kernel over the widest member row (an inner reduction only if some member
# reduces). So there is no separate cost model; legality decides.
#
# Limits: static shapes, members whose own kernel would be a flat (x, r0_)
# persistent reduction or a 1-D pointwise kernel, a row of each member tile at
# most PERSISTENT_INNER_REDUCTION_THRESHOLD elements, no in-place buffer reuse
# inside the chain (an in-place write could turn a storage that other members
# read across rows into a written one).


@dataclasses.dataclass(frozen=True)
class _Access:
    """One memory access, as an element index into a root storage."""

    storage: str
    # In terms of the node's flat iteration index and its indirect variables.
    # None when the index is unknown (e.g. bucketize).
    index: sympy.Expr | None
    is_write: bool


@dataclasses.dataclass(frozen=True)
class _NodeAccesses:
    """The accesses of one SchedulerNode over its flat iteration index ``y``.

    ``y`` enumerates the node's iteration points (pointwise, then reduction
    variables) in row-major order, which is the order a kernel assigns them to
    x blocks.
    """

    numel: int
    y: sympy.Symbol
    indirect_sizes: dict[sympy.Symbol, sympy.Expr]
    accesses: tuple[_Access, ...]
    # _is_row_local results by (access position, rows, row size): a run is
    # re-planned each time it grows, with the same members.
    row_local_cache: dict[tuple[int, int, int], bool] = dataclasses.field(
        default_factory=dict, compare=False, repr=False
    )


@dataclasses.dataclass(frozen=True)
class RowChainMember:
    """A fused node that can run as one member of a row chain."""

    node: BaseSchedulerNode
    numel: int
    rnumel: int
    # Elements per x element in the member's tile: R0_BLOCK, or 1 if pointwise.
    tile_width: int
    node_accesses: tuple[_NodeAccesses, ...]

    @functools.cached_property
    def written_storages(self) -> OrderedSet[str]:
        return OrderedSet(
            a.storage for n in self.node_accesses for a in n.accesses if a.is_write
        )

    @functools.cached_property
    def accessed_storages(self) -> OrderedSet[str]:
        return OrderedSet(a.storage for n in self.node_accesses for a in n.accesses)


@dataclasses.dataclass(frozen=True)
class RowChainPlan:
    rows: int
    members: tuple[RowChainMember, ...]
    # x elements of member i per row.
    multiplicities: tuple[int, ...]
    # Whether member i needs a CTA barrier before it.
    barriers: tuple[bool, ...]
    # Widest row of any member tile, in elements.
    row_width: int


class RowChainSchedulerNode(FusedSchedulerNode):
    """A run of kernels that execute as one row-chained kernel."""

    def __init__(
        self,
        scheduler: Scheduler,
        chain_nodes: Sequence[BaseSchedulerNode],
        plan: RowChainPlan,
    ) -> None:
        super().__init__(
            scheduler, [sn for node in chain_nodes for sn in node.get_nodes()]
        )
        # Members and the no-op nodes between them, in order.
        self.chain_nodes = tuple(chain_nodes)
        self.plan = plan


def _root_storage(
    scheduler: Scheduler, name: str
) -> tuple[str, sympy.Expr, sympy.Expr] | None:
    """Return (root storage name, element offset, storage size) of a buffer."""
    name = scheduler.mutation_real_name.get(name, name)
    offset: sympy.Expr = sympy.S.Zero
    while True:
        buf = V.graph.try_get_buffer(name)
        if buf is None:
            return None
        layout = buf.get_output_spec()
        if isinstance(layout, ir.NonOwningLayout):
            if not isinstance(layout.view, ir.ReinterpretView):
                return None
            offset += layout.view.get_layout().offset
            name = layout.view.data.get_name()
        elif isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            name = layout.get_buffer().get_name()
        elif isinstance(layout, ir.Layout):
            return name, offset, layout.storage_size()
        else:
            return None


def _node_accesses(scheduler: Scheduler, sn: SchedulerNode) -> _NodeAccesses | None:
    body = sn._body
    sizes = [V.graph.sizevars.simplify(s) for s in body.var_ranges.values()]
    if not all(isinstance(s, sympy.Integer) for s in sizes):
        return None
    y = sympy_index_symbol("row_chain_y")
    values: list[sympy.Expr] = []
    stride = 1
    for size in reversed(sizes):
        values.append(ModularIndexing(y, stride, size) if size != 1 else sympy.S.Zero)
        stride *= int(size)
    values.reverse()
    index_by_name = body.indexing_from_args([values])

    accesses: list[_Access] = []
    for usage_type, is_write in (
        (MemoryUsageType.LOAD, False),
        (MemoryUsageType.LOAD_SEED, False),
        (MemoryUsageType.BUCKETIZE, False),
        (MemoryUsageType.STORE, True),
        (MemoryUsageType.STORE_REDUCTION, True),
    ):
        for entry in body.memory_usage[usage_type]:
            if entry.buffer_name is None:
                continue
            root = _root_storage(scheduler, entry.buffer_name)
            if root is None:
                return None
            storage, offset, _ = root
            index = (
                None
                if usage_type is MemoryUsageType.BUCKETIZE
                else offset + index_by_name[entry.index_name]
            )
            accesses.append(_Access(storage, index, is_write))
    numel = stride  # product of all loop sizes
    return _NodeAccesses(numel, y, dict(body.indirect_var_ranges), tuple(accesses))


def member_kernel_inputs(
    scheduling: SIMDScheduling,
    node: BaseSchedulerNode,
    numel: sympy.Integer,
    rnumel: sympy.Integer,
) -> tuple[
    list[Any], SIMDKernelFeatures, dict[str, sympy.Expr], dict[str, sympy.Expr] | None
]:
    """Node schedule, features and tiling of ``node``'s standalone kernel."""
    coalesce_analysis = (
        node.get_coalesce_analysis() if config.triton.coalesce_tiling_analysis else None
    )
    node_schedule = scheduling.generate_node_schedule(
        list(node.get_nodes()), numel, rnumel
    )
    tiling, tiling_scores = scheduling.get_tiling_and_scores(
        node_schedule, numel, rnumel, coalesce_analysis
    )
    features = SIMDKernelFeatures(node_schedule, numel, rnumel, coalesce_analysis)
    return node_schedule, features, tiling, tiling_scores


def row_chain_member(
    scheduling: SIMDScheduling, node: BaseSchedulerNode
) -> RowChainMember | None:
    """Return ``node`` as a row chain member, or None if it cannot be one."""
    # Subclasses (staged, mix-order, foreach, template epilogues) have their own
    # codegen.
    if type(node) not in (SchedulerNode, FusedSchedulerNode):
        return None
    # Strict reductions keep their planned block and launch configuration.
    if (
        node.is_template()
        or node.is_split_scan()
        or node.is_native_matmul()
        or node.has_strict_reduction()
    ):
        return None
    device = node.get_device()
    if (
        device is None
        or device.type not in ("cuda", "xpu")
        or get_current_backend(device.type) != "triton"
    ):
        return None
    # Mix-order codegen drops the consumers of the split partials it writes
    # (Scheduler.removed_ops), which a chain planned now could not follow.
    scheduler = node.scheduler
    for dep in node.read_writes.reads:
        producer = scheduler.name_to_buf.get(dep.name)
        if producer is not None and isinstance(
            scheduler.name_to_fused_node.get(producer.defining_op_name()),
            FusedMixOrderReductions,
        ):
            return None
    snodes: list[SchedulerNode] = []
    for sn in node.get_nodes():
        if not (
            isinstance(sn, SchedulerNode) and isinstance(sn.node, ir.ComputedBuffer)
        ):
            return None
        snodes.append(sn)
    _, (numel, rnumel) = node.group
    numel = V.graph.sizevars.simplify(numel)
    rnumel = V.graph.sizevars.simplify(rnumel)
    if not isinstance(numel, sympy.Integer) or not isinstance(rnumel, sympy.Integer):
        return None

    # The member's body is generated as its standalone kernel would be, so it
    # must be the flat 1-D (x, r0_) kernel there too.
    node_schedule, features, tiling, tiling_scores = member_kernel_inputs(
        scheduling, node, numel, rnumel
    )
    if (
        tiling.get("x") != numel
        or tiling.get("r0_", sympy.S.One) != rnumel
        or any(v != 1 for k, v in tiling.items() if k not in ("x", "r0_"))
    ):
        fusion_log.debug("row chain: %s has tiling %s", node.get_name(), tiling)
        return None
    tile_width = 1
    if rnumel != 1:
        if not V.choices.should_use_persistent_reduction(
            features.with_tiling_scores(tiling_scores), cooperative_reduction=False
        ):
            fusion_log.debug("row chain: %s is not persistent", node.get_name())
            return None
        tile_width = next_power_of_2(int(rnumel))

    node_accesses = []
    for sn in snodes:
        accesses = _node_accesses(scheduler, sn)
        if accesses is None:
            return None
        node_accesses.append(accesses)
    return RowChainMember(
        node, int(numel), int(rnumel), tile_width, tuple(node_accesses)
    )


def _is_row_local(node: _NodeAccesses, position: int, rows: int, row_size: int) -> bool:
    """Whether every element access ``position`` of ``node`` touches for row t
    lies in row t's chunk."""
    key = (position, rows, row_size)
    if key not in node.row_local_cache:
        node.row_local_cache[key] = _prove_row_local(
            node, node.accesses[position], rows, row_size
        )
    return node.row_local_cache[key]


def _prove_row_local(
    node: _NodeAccesses, access: _Access, rows: int, row_size: int
) -> bool:
    if access.index is None:
        return False
    chunk = node.numel // rows
    t = sympy_index_symbol("row_chain_t")
    j = sympy_index_symbol("row_chain_j")
    ranges: dict[sympy.Symbol, sympy.Expr] = {
        t: sympy.Integer(rows),
        j: sympy.Integer(chunk),
        **node.indirect_sizes,
    }
    if not all(isinstance(size, sympy.Integer) for size in ranges.values()):
        return False
    offset = access.index.subs(node.y, chunk * t + j) - row_size * t
    offset = V.graph.sizevars.simplify_with_ranges(offset, ranges)
    bounds = bound_sympy(
        offset, {v: ValueRanges(0, int(size) - 1) for v, size in ranges.items()}
    )
    return bool(bounds.lower >= 0) and bool(bounds.upper < row_size)


def _rows_are_local(
    scheduler: Scheduler, members: Sequence[RowChainMember], rows: int
) -> bool:
    """Whether every access to a storage some member writes is local to its row."""
    written = OrderedSet[str]().union(*(m.written_storages for m in members))
    row_sizes: dict[str, int] = {}
    for storage in written:
        root = _root_storage(scheduler, storage)
        if root is None or not isinstance(size := root[2], sympy.Integer):
            return False
        row_sizes[storage] = -(-int(size) // rows)
    return all(
        node.numel % rows == 0
        and all(
            access.storage not in written
            or _is_row_local(node, position, rows, row_sizes[access.storage])
            for position, access in enumerate(node.accesses)
        )
        for member in members
        for node in member.node_accesses
    )


def plan_row_chain(
    scheduler: Scheduler, members: Sequence[RowChainMember]
) -> RowChainPlan | None:
    """Plan ``members`` as one row chain, or return None if that is not legal.

    The finest row partition is the gcd of the members' numels; when an access
    crosses those rows (e.g. a scatter along a [T, E] row from a [T, K] member
    whose gcd with T * E is 2 * T), coarser power-of-2 partitions are tried
    until the widest member row exceeds the persistent tile limit.
    """
    if len(members) < 2:
        return None
    rows = math.gcd(*(m.numel for m in members))
    while True:
        multiplicities = tuple(m.numel // rows for m in members)
        row_width = max(k * m.tile_width for k, m in zip(multiplicities, members))
        if row_width > PERSISTENT_INNER_REDUCTION_THRESHOLD or not all(
            is_power_of_2(k) for k in multiplicities
        ):
            return None
        if _rows_are_local(scheduler, members, rows):
            break
        fusion_log.debug(
            "row chain: %s not local to %d rows",
            [m.node.get_name() for m in members],
            rows,
        )
        if rows % 2:
            return None
        rows //= 2

    barriers = []
    written_since: OrderedSet[str] = OrderedSet()
    accessed_since: OrderedSet[str] = OrderedSet()
    for member in members:
        needed = bool(member.accessed_storages & written_since) or bool(
            member.written_storages & accessed_since
        )
        if needed:
            written_since, accessed_since = OrderedSet(), OrderedSet()
        barriers.append(needed)
        written_since |= member.written_storages
        accessed_since |= member.accessed_storages
    return RowChainPlan(
        rows, tuple(members), multiplicities, tuple(barriers), row_width
    )


def create_row_chain_nodes(
    scheduler: Scheduler,
    member_for: Callable[[BaseSchedulerNode], RowChainMember | None],
) -> None:
    """Replace runs of consecutive row-chainable kernels with row chain nodes.

    ``member_for`` asks the node's backend whether the node can be a member
    (see TritonScheduling.row_chain_member). No-op nodes inside a run join the
    chain; nodes are never reordered.
    """
    new_nodes: list[BaseSchedulerNode] = []
    run: list[BaseSchedulerNode] = []
    members: list[RowChainMember] = []
    plan: RowChainPlan | None = None

    def same_context(a: BaseSchedulerNode, b: BaseSchedulerNode) -> bool:
        return scheduler.get_node_stream(a) == scheduler.get_node_stream(
            b
        ) and scheduler.node_to_mempool.get(a) == scheduler.node_to_mempool.get(b)

    def flush() -> None:
        nonlocal run, members, plan
        tail: list[BaseSchedulerNode] = []
        while run and isinstance(run[-1], NopKernelSchedulerNode):
            tail.insert(0, run.pop())
        if plan is not None:
            chain = RowChainSchedulerNode(scheduler, run, plan)
            scheduler.name_to_fused_node.update(
                {sn.get_name(): chain for sn in chain.get_nodes()}
            )
            scheduler.node_to_stream[chain] = scheduler.get_node_stream(run[0])
            scheduler.node_to_mempool[chain] = scheduler.node_to_mempool.get(run[0])
            new_nodes.append(chain)
        else:
            new_nodes.extend(run)
        new_nodes.extend(tail)
        run, members, plan = [], [], None

    for node in scheduler.nodes:
        if run and isinstance(node, NopKernelSchedulerNode):
            run.append(node)
            continue
        member = member_for(node)
        if member is not None and members and same_context(run[0], node):
            candidate = plan_row_chain(scheduler, [*members, member])
            if candidate is not None:
                run.append(node)
                members.append(member)
                plan = candidate
                continue
        flush()
        if member is not None:
            run, members = [node], [member]
        else:
            new_nodes.append(node)
    flush()
    scheduler.nodes = new_nodes
