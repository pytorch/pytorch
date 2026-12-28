"""Makes all ranks save the same values, although their graphs may name and order nodes differently."""

from __future__ import annotations

import hashlib
import heapq
import logging
from typing import Any

import torch
import torch.distributed
import torch.fx as fx
from torch._logging import trace_structured
from torch.utils._mode_utils import no_dispatch

from ._partitioner_utils import _size_of


# The partitioner's passes all log under its name.
log: logging.Logger = logging.getLogger("torch._functorch.partitioners")


def _stable_target_str(target: Any) -> str:
    """Stringify a node target stably across processes.

    ``str()`` on a plain Python-function target (e.g. ``torch.sym_not``) renders
    its ``repr`` including the object's memory address (``<function sym_not at
    0x...>``), which differs per process. That poisons cross-rank graph hashing.
    Use FX's qualified name for callables so equal graphs hash equally.
    """
    from torch.fx.node import _get_qualified_name

    if callable(target):
        try:
            return _get_qualified_name(target)
        except Exception:
            return str(target)
    return str(target)


def _cone_hashes(graph: torch.fx.Graph) -> dict[torch.fx.Node, str]:
    """Compute a forward-looking structural hash for each node.

    Each node's hash captures its "role" in the graph toward the output:
    hash(self_key, sorted(cone_hash(user) for user in users)).

    For placeholders, self_key uses tensor metadata instead of the node name
    (which varies across ranks). This makes the hash invariant to the original
    node naming and ordering.
    """
    hashes: dict[torch.fx.Node, str] = {}
    for node in reversed(list(graph.nodes)):
        if node.op == "placeholder":
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor):
                # Exclude shape: different ranks may have different input
                # shapes (e.g., shard sizes) for structurally identical graphs.
                self_key: tuple[Any, ...] = (
                    "placeholder",
                    str(val.dtype),
                    val.requires_grad,
                )
            elif isinstance(val, torch.SymInt):
                self_key = ("placeholder", "symint")
            else:
                self_key = ("placeholder",)
        elif node.op == "output":
            self_key = ("output",)
        else:
            self_key = (node.op, _stable_target_str(node.target))

        user_hashes = tuple(sorted(hashes[u] for u in node.users))
        hashes[node] = hashlib.sha256(
            str((self_key, user_hashes)).encode("utf-8")
        ).hexdigest()

    return hashes


def _canonical_node_names(graph: torch.fx.Graph) -> dict[torch.fx.Node, str]:
    """Build a canonical name mapping for graph nodes using Kahn's algorithm.

    Returns a dict mapping each node to a deterministic name like "node_0",
    "node_1", etc. The mapping is invariant to the original node ordering and
    naming, so structurally equivalent graphs (e.g., traced with different dict
    iteration orders across distributed ranks) produce identical mappings.

    Does NOT modify the graph.
    """
    cone = _cone_hashes(graph)

    indeg: dict[torch.fx.Node, int] = dict.fromkeys(graph.nodes, 0)
    for node in graph.nodes:
        for user in node.users:
            indeg[user] += 1

    canonical_idx: dict[torch.fx.Node, int] = {}

    def _canonical_key(node: torch.fx.Node) -> tuple[Any, ...]:
        if node.op == "placeholder":
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor):
                # Exclude shape: different ranks may have different input
                # shapes (e.g., shard sizes) for structurally identical graphs.
                meta_key: tuple[Any, ...] = (
                    str(val.dtype),
                    val.requires_grad,
                )
            elif isinstance(val, torch.SymInt):
                meta_key = ("symint",)
            else:
                meta_key = ()
            return (0, meta_key, cone[node])
        elif node.op == "get_attr":
            return (1, str(node.target))
        elif node.op == "output":
            return (3,)
        else:
            input_indices = tuple(canonical_idx[n] for n in node.all_input_nodes)
            return (2, _stable_target_str(node.target), input_indices)

    # Seed the heap with nodes that have no dependencies.
    # The counter ensures deterministic ordering when keys are equal.
    counter = 0
    ready: list[tuple[tuple[Any, ...], int, fx.Node]] = []
    for node in graph.nodes:
        if indeg[node] == 0:
            heapq.heappush(ready, (_canonical_key(node), counter, node))
            counter += 1

    canonical_order: list[fx.Node] = []

    while ready:
        _, _, cur = heapq.heappop(ready)
        canonical_order.append(cur)
        canonical_idx[cur] = len(canonical_idx)

        for user in cur.users:
            indeg[user] -= 1
            if indeg[user] == 0:
                heapq.heappush(ready, (_canonical_key(user), counter, user))
                counter += 1

    return {node: f"node_{i}" for i, node in enumerate(canonical_order)}


def _sync_decision_cross_ranks(
    joint_graph: torch.fx.Graph, saved_values: list[torch.fx.Node]
) -> list[torch.fx.Node]:
    # use the same policy across different GPUs
    from torch._dynamo.distributed import get_compile_sync_pg
    from torch._subclasses.fake_tensor import unset_fake_temporarily

    def has_collectives(joint_graph: torch.fx.Graph) -> bool:
        for node in joint_graph.nodes:
            if isinstance(
                node.target, torch._ops.OpOverload
            ) and node.target.namespace in {"_c10d_functional", "c10d_functional"}:
                return True
        return False

    if not (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
        and has_collectives(joint_graph)
    ):
        return saved_values

    pg = get_compile_sync_pg()
    if pg is None:
        raise AssertionError("Compile sync process group must be available here")
    coll_device = torch.distributed.distributed_c10d._get_object_coll_device(pg)

    canonical = _canonical_node_names(joint_graph)
    reverse_canonical = {v: k for k, v in canonical.items()}

    def has_same_nodes(joint_graph: torch.fx.Graph) -> bool:
        # Use canonical names for a hash that is invariant to node ordering
        # and naming. This correctly identifies structurally equivalent graphs
        # even when different ranks trace with different dict iteration orders.
        def _node_hash_str(n: torch.fx.Node) -> str:
            # For placeholders, n.target is the rank-local name (e.g.,
            # primals_1) which may refer to different inputs on different
            # ranks. Use only the canonical name and op for these.
            if n.op == "placeholder":
                return f"{canonical[n]}:{n.op}"
            return f"{canonical[n]}:{n.op}:{_stable_target_str(n.target)}"

        node_str = "/".join(
            _node_hash_str(n)
            for n in sorted(joint_graph.nodes, key=lambda n: canonical[n])
        )
        inputs = hashlib.sha256(node_str.encode("utf-8")).hexdigest()
        all_inputs = [None for _ in range(pg.size())]
        with no_dispatch(), unset_fake_temporarily():
            torch.distributed.all_gather_object(all_inputs, inputs, group=pg)
            for rank, x in enumerate(all_inputs):
                if all_inputs[0] != x:
                    log.debug(
                        "Skipping sync decision cross rank due to different inputs between rank 0 and rank %s",
                        rank,
                    )
                    return False
        return True

    if has_same_nodes(joint_graph):
        with no_dispatch(), unset_fake_temporarily():
            # Communicate saved values using canonical names so that
            # node names (which may differ across ranks) don't matter.
            objects = [[canonical[x] for x in saved_values]]
            saved_ops_names_all_ranks: list[list[str]] = [[] for _ in range(pg.size())]
            torch.distributed.all_gather_object(
                saved_ops_names_all_ranks, objects[0], group=pg
            )
            saved_sizes: list[int] = []
            saved_ops_with_sizes: dict[str, int] = {}

            for idx, saved_ops_names in enumerate(saved_ops_names_all_ranks):
                saved_nodes = [
                    reverse_canonical[op_name] for op_name in saved_ops_names
                ]
                saved_size = 0
                for node in saved_nodes:
                    size_of_node = _size_of(node)
                    saved_size += size_of_node
                    if idx == pg.rank():
                        saved_ops_with_sizes[node.name] = size_of_node
                saved_ops_with_sizes["total size"] = saved_size
                saved_sizes.append(saved_size)

            saved_sizes_tensor = torch.tensor(saved_sizes, device=coll_device)
            torch.distributed.all_reduce(
                saved_sizes_tensor,
                op=torch.distributed.distributed_c10d.ReduceOp.MAX,
                group=pg,
            )

            picked_rank_idx = int(torch.argmin(saved_sizes_tensor).item())
            sync_decision_cross_ranks_str = f"picked_rank_idx={picked_rank_idx}, saved_nodes of current rank={saved_ops_with_sizes}"
            trace_structured(
                "artifact",
                metadata_fn=lambda: {
                    "name": "aot_joint_graph_sync_decision_cross_ranks",
                    "encoding": "string",
                },
                payload_fn=lambda: sync_decision_cross_ranks_str,
            )

            saved_values = [
                reverse_canonical[n] for n in saved_ops_names_all_ranks[picked_rank_idx]
            ]

    return saved_values
