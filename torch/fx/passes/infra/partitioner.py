import collections
import itertools
import logging
import operator
from collections.abc import Iterable, Sequence

from torch.fx.graph_module import GraphModule
from torch.fx.node import _get_qualified_name, Node
from torch.fx.passes.operator_support import OperatorSupportBase
from torch.fx.passes.utils.fuser_utils import fuse_by_partitions


logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)


class Partition:
    def __init__(
        self,
        id: int | None = None,
        nodes: Iterable[Node] | None = None,
        node_orders: Iterable[int] | None = None,
    ) -> None:
        self.id = id
        self.nodes: dict[Node, int | None] = {}
        if nodes is not None:
            if node_orders is None:
                self.nodes = dict.fromkeys(nodes, None)
            else:
                nodes_list = list(nodes)
                node_orders_list = list(node_orders)
                if len(nodes_list) != len(node_orders_list):
                    raise AssertionError(
                        "nodes and node_orders must have the same length"
                    )
                self.nodes = dict(zip(nodes_list, node_orders_list))

    def __repr__(self) -> str:
        return str(self.nodes)

    def add_node(self, node: Node, node_order: int | None = None) -> None:
        self.nodes.update({node: node_order})

    def remove_node(self, node: Node) -> None:
        del self.nodes[node]

    def size(self) -> int:
        return len(self.nodes)


class _DependencyViewer:
    def __init__(self, graph_module: GraphModule) -> None:
        self.downstreams = collections.defaultdict(set)

        for node in reversed(graph_module.graph.nodes):
            for output_node in node.users:
                # add output_node and output_node's downstream dependency
                self.downstreams[node].add(output_node)
                self.downstreams[node].update(self.downstreams[output_node])

    def downstreams_of(self, node: Node) -> set[Node]:
        return self.downstreams[node]


class _BitsetDependencyViewer:
    """Inclusive reachability in reverse topological order."""

    def __init__(self, graph_module: GraphModule) -> None:
        self.nodes = tuple(reversed(graph_module.graph.nodes))
        self.node_bits = {node: 1 << index for index, node in enumerate(self.nodes)}
        self._reachable: dict[Node, int] = {}
        self._downstreams_cache: dict[Node, set[Node]] = {}
        for node in self.nodes:
            reachable = self.node_bits[node]
            for user in node.users:
                reachable |= self._reachable[user]
            self._reachable[node] = reachable

    def reachable_from(self, nodes: Iterable[Node]) -> int:
        reachable = 0
        for node in nodes:
            reachable |= self._reachable[node]
        return reachable

    def downstreams_of(self, node: Node) -> set[Node]:
        cached = self._downstreams_cache.get(node)
        if cached is not None:
            return cached
        mask = self._reachable.get(node, 0) & ~self.node_bits.get(node, 0)
        result: set[Node] = set()
        while mask:
            bit = mask & -mask
            result.add(self.nodes[bit.bit_length() - 1])
            mask ^= bit
        self._downstreams_cache[node] = result
        return result


# Budget the packed payload of the node bits, reachability rows and live
# partition masks as three full N-by-N bit matrices. This is not an RSS cap.
_BITSET_BUDGET_BYTES = 32 * 1024 * 1024


class CapabilityBasedPartitioner:
    def __init__(
        self,
        graph_module: GraphModule,
        operator_support: OperatorSupportBase,
        allows_single_node_partition: bool = False,
        non_compute_ops: Sequence[str] | None = None,
        allowed_single_node_partition_ops: Sequence[str] | None = None,
        skip_horizontal_fusion: bool = False,
    ) -> None:
        self.graph_module = graph_module
        self.operator_support = operator_support
        self.allows_single_node_partition = allows_single_node_partition
        self.non_compute_ops = non_compute_ops if non_compute_ops is not None else []
        self.allowed_single_node_partition_ops = (
            allowed_single_node_partition_ops
            if allowed_single_node_partition_ops is not None
            else []
        )
        self.skip_horizontal_fusion = skip_horizontal_fusion
        # Custom proposal loops may read every downstream set. Decoding dense
        # masks back to sets there costs more than building the sets directly.
        n = len(graph_module.graph.nodes)
        proposal = type(self).propose_partitions
        self.dependency_viewer: _DependencyViewer | _BitsetDependencyViewer
        if (
            proposal is CapabilityBasedPartitioner.propose_partitions
            and 3 * n * ((n + 7) // 8) <= _BITSET_BUDGET_BYTES
        ):
            self.dependency_viewer = _BitsetDependencyViewer(graph_module)
        else:
            self.dependency_viewer = _DependencyViewer(graph_module)

    def _is_node_supported(self, node: Node) -> bool:
        return self.operator_support.is_node_supported(
            dict(self.graph_module.named_modules()), node
        )

    def propose_partitions(self) -> list[Partition]:
        # partition_map is a mapping from partition id to a set of partition id's.
        # The value set contains all the partition ids that can be reached by doing a
        # DFS starting from the partition id in the key.
        partition_map: dict[int, set[int]] = collections.defaultdict(set)

        # assumptions: nodes in candidate list is sorted in topological order
        assignment: dict[Node, int] = {}  # mapping from node to partition_id
        partitions_by_id: dict[
            int, Partition
        ] = {}  # mapping from partition_id to partition
        nodes_order: dict[
            Node, int
        ] = {}  # mapping from nodes to reversed topological order
        partitions_order: dict[
            int, int
        ] = {}  # mapping from partition_id to minimum topo order of nodes in partition
        partition_users: dict[
            int, set[Node]
        ] = {}  # mapping from partition_id to partition users
        new_partition_id = itertools.count()
        dependency_viewer = self.dependency_viewer
        partition_masks: dict[int, int] = {}
        assigned_nodes_mask = 0

        def reachable_partition_ids(
            users: Iterable[Node], merging: tuple[int, ...] = ()
        ) -> set[int]:
            # Include paths through unsupported users. For a rejected merge,
            # a single path back to either input suffices; skip the full projection.
            if not isinstance(dependency_viewer, _BitsetDependencyViewer):
                reached: set[Node] = set()
                for user in users:
                    downstreams = dependency_viewer.downstreams_of(user)
                    for pid in merging:
                        if (
                            not partitions_by_id[pid]
                            .nodes.keys()
                            .isdisjoint(downstreams)
                        ):
                            return {pid}
                    reached.add(user)
                    reached.update(downstreams)
                return {assignment[n] for n in reached if n in assignment}

            mask = dependency_viewer.reachable_from(users) & assigned_nodes_mask
            for pid in merging:
                if mask & partition_masks[pid]:
                    return {pid}
            # Iterate the smaller of the reachable nodes and live partitions.
            if mask.bit_count() > len(partition_masks):
                return {
                    pid for pid, members in partition_masks.items() if members & mask
                }
            ids: set[int] = set()
            while mask:
                bit = mask & -mask
                ids.add(assignment[dependency_viewer.nodes[bit.bit_length() - 1]])
                mask ^= bit
            return ids

        def update_partition_map(pid: int, targets: set[int]) -> None:
            row = partition_map[pid]
            row.update(targets)
            for target in targets:
                row.update(partition_map[target])
            row.discard(pid)

        # try to merge partition other_id into partition self_id
        # merge only happens if the end graph doesn't contain cyclic dependency
        # returns `True` when merge happens, `False` otherwise.
        def maybe_merge_partition(self_id: int, other_id: int) -> tuple[int, bool]:
            # merged_nodes is the union of nodes in two partition to-be-merged
            self_nodes = partitions_by_id[self_id].nodes
            other_nodes = partitions_by_id[other_id].nodes

            all_user_nodes = partition_users[self_id] | partition_users[other_id]
            all_user_nodes.difference_update(other_nodes, self_nodes)

            # A path can return directly or by entering a fused partition at
            # one node and leaving it at another.
            targets = reachable_partition_ids(all_user_nodes, (self_id, other_id))
            if self_id in targets or other_id in targets:
                return self_id, False
            if any(
                self_id in partition_map[pid] or other_id in partition_map[pid]
                for pid in targets
            ):
                return self_id, False

            # merge the smaller partition into the larger.
            merge_id, removed_id = self_id, other_id
            if len(self_nodes) < len(other_nodes):
                merge_id, removed_id = removed_id, merge_id
            # no cyclic dependency found, move forward with the merge
            # updating partition nodes
            partitions_by_id[merge_id].nodes.update(partitions_by_id[removed_id].nodes)
            # updating assignment map
            for node in partitions_by_id[removed_id].nodes:
                assignment[node] = merge_id
            if isinstance(dependency_viewer, _BitsetDependencyViewer):
                partition_masks[merge_id] |= partition_masks.pop(removed_id)
            # delete other partition
            del partitions_by_id[removed_id]

            partitions_order[merge_id] = min(
                partitions_order[merge_id], partitions_order[removed_id]
            )
            del partitions_order[removed_id]

            partition_map[merge_id] = partition_map[merge_id].union(
                partition_map[removed_id]
            )
            del partition_map[removed_id]

            partition_users[merge_id] = all_user_nodes
            del partition_users[removed_id]

            # Neither input partition was reached, so the merge cannot change
            # the IDs in targets. Reuse them instead of walking the graph again.
            update_partition_map(merge_id, targets)
            partition_map[merge_id].discard(removed_id)

            return merge_id, True

        def merge_single_node(
            node: Node, node_order: int | None, id: int | None
        ) -> None:
            nonlocal assigned_nodes_mask

            if node in assignment:
                partitions_by_id[assignment[node]].remove_node(node)

            if id is None:
                assignment.pop(node)
            elif id not in partitions_by_id:
                assignment[node] = id
                if node_order is None:
                    raise AssertionError("node_order is required for new partitions")
                partitions_by_id[id] = Partition(
                    id=id, nodes=[node], node_orders=[node_order]
                )
                partition_users[id] = set(node.users)
                # Masks are only queried during merging, before getitem reassignment.
                if isinstance(dependency_viewer, _BitsetDependencyViewer):
                    partition_masks[id] = dependency_viewer.node_bits[node]
                    assigned_nodes_mask |= partition_masks[id]
                update_partition_map(id, reachable_partition_ids(node.users))
            else:
                assignment[node] = id
                partitions_by_id[id].add_node(node, node_order)

        logger.debug("Proposing partitions...")

        for node_order, node in enumerate(reversed(self.graph_module.graph.nodes)):
            # use Dict as an ordered set to ensure deterministic partitioning result, don't care value
            merge_candidates: dict[int, None] = {}
            created_partition = False

            # Note a limited horizontal fusion is enabled:
            #   when `node` is not supported, the code below attempts to fuse consumer of `node`.
            #
            # When skip_horizontal_fusion is True, only merge the newly-created
            # partition for this supported node with partitions for its direct users.
            # This preserves data-dependent vertical fusion while avoiding fusion of
            # independent consumer partitions around an unsupported node.
            if self._is_node_supported(node) and node not in assignment:
                partition_id = next(new_partition_id)
                nodes_order[node] = partition_id
                partitions_order[partition_id] = partition_id
                merge_single_node(node, node_order, partition_id)
                merge_candidates[partition_id] = None
                created_partition = True

            if self.skip_horizontal_fusion:
                if created_partition:
                    for user in node.users:
                        if user in assignment:
                            merge_candidates[assignment[user]] = None
            else:
                # merge all possible partitions
                for partition_id, _ in sorted(
                    partitions_order.items(), key=operator.itemgetter(1)
                ):
                    merge_candidates[partition_id] = None

            merge_candidates_list = list(merge_candidates.keys())
            if len(merge_candidates_list) > 1:
                self_id = merge_candidates_list[0]
                for other_id in merge_candidates_list[1:]:
                    # note: merge partitions if it doesn't create cyclic dependency
                    # in the graph, otherwise, this is a no-op
                    self_id, _ = maybe_merge_partition(self_id, other_id)

        # sort partition nodes based on descending node order
        for partition in partitions_by_id.values():
            partition.nodes = dict(
                sorted(
                    partition.nodes.items(), key=operator.itemgetter(1), reverse=True
                )
            )

        # post processing to re-assign "getitem" nodes into upstream partition
        # Run iteratively until no more changes, to handle nested getitem chains
        # (e.g., getitem_619 = getitem_618[0] where getitem_618 = with_effects_167[1])
        logger.debug("Reassigning getitem nodes to its producer node's partition...")
        while True:
            nodes_reassignment: dict[Node, int] = {}
            for node in self.graph_module.graph.nodes:
                is_tuple_output = True
                for user in node.users:
                    if (
                        user.op != "call_function"
                        or _get_qualified_name(user.target) != "_operator.getitem"
                    ):  # type: ignore[arg-type]
                        is_tuple_output = False
                        break

                # node has tuple outputs, re-assign all following getitem node into node's partition
                if is_tuple_output:
                    id = assignment.get(node)  # type: ignore[arg-type]
                    for user in node.users:
                        if assignment.get(user) != id:  # type: ignore[arg-type]
                            nodes_reassignment[user] = id  # type: ignore[assignment]

            # no more re-assignments
            if not nodes_reassignment:
                break

            for node, id in nodes_reassignment.items():
                merge_single_node(node, None, id)

        # filter out single node partitions
        if not self.allows_single_node_partition:
            logger.debug("Filtering out single node partitions...")
            default_non_compute_ops = {"torch.ops.aten.view", "_operator.getitem"}
            non_compute_ops = default_non_compute_ops.union(set(self.non_compute_ops))
            partitions_to_remove: list[int] = []
            for id, partition in partitions_by_id.items():
                compute_node_count = 0
                for node in partition.nodes:
                    if node.op == "call_function":
                        if not callable(node.target):
                            raise AssertionError(
                                f"Expected callable target, got {type(node.target)}"
                            )
                        if _get_qualified_name(node.target) not in non_compute_ops:
                            compute_node_count += 1
                        if (
                            _get_qualified_name(node.target)
                            in self.allowed_single_node_partition_ops
                        ):
                            compute_node_count += 1
                if compute_node_count <= 1:
                    partitions_to_remove.append(id)
            for id in partitions_to_remove:
                del partitions_by_id[id]

        logger.debug("Partitions proposed:")
        for id, partition in partitions_by_id.items():
            logger.debug(
                "partition #%s: %s", id, [node.name for node in partition.nodes]
            )

        return [
            partition for partition in partitions_by_id.values() if partition.size() > 0
        ]

    def fuse_partitions(
        self, partitions: list[Partition], prefix: str = "fused_"
    ) -> GraphModule:
        logger.debug("Fusing partitions...")
        # fuse_by_partitions expects partitions in List[Dict[Node, None]]: [ {node0 : None}, {node1 : None} ]
        return fuse_by_partitions(
            self.graph_module,
            [partition.nodes for partition in partitions],
            prefix=prefix,
        )

    # remove non-compute-ops that sits at the boundary of a partition.
    def remove_bookend_non_compute_ops(self, partitions: list[Partition]) -> None:
        non_compute_ops = set(self.non_compute_ops)

        def is_non_compute_node(node: Node) -> bool:
            return (
                node.op == "call_function"
                and _get_qualified_name(node.target) in non_compute_ops  # type: ignore[arg-type]
            )

        # cache transparent nodes
        transparent_input_nodes: dict[Node, bool] = {}
        transparent_output_nodes: dict[Node, bool] = {}

        def is_transparent_input_node(
            node: Node, partition: set[Node], removed_nodes: set[Node]
        ) -> bool:
            if (
                node.op == "placeholder"
                or (node not in partition)
                or (node in removed_nodes)
            ):
                return True
            if node in transparent_input_nodes:
                return transparent_input_nodes[node]
            if is_non_compute_node(node):
                for input_n in node.all_input_nodes:
                    if not is_transparent_input_node(input_n, partition, removed_nodes):
                        transparent_input_nodes[node] = False
                        return False
                transparent_input_nodes[node] = True
                return True
            transparent_input_nodes[node] = False
            return False

        def is_transparent_output_node(
            node: Node, partition: set[Node], removed_nodes: set[Node]
        ) -> bool:
            if (
                node.op == "placeholder"
                or (node not in partition)
                or (node in removed_nodes)
            ):
                return True
            if node in transparent_output_nodes:
                return transparent_output_nodes[node]
            if is_non_compute_node(node):
                for output_n in node.users:
                    if not is_transparent_output_node(
                        output_n, partition, removed_nodes
                    ):
                        transparent_output_nodes[node] = False
                        return False
                transparent_output_nodes[node] = True
                return True
            transparent_output_nodes[node] = False
            return False

        for partition in partitions:
            # Note it's ok to use `set` here, since we are only query if a node
            # has been removed. We are NEVER going to iterate on nodes inside
            # the set.
            remove_node: set[Node] = set()
            for node in partition.nodes:
                if is_non_compute_node(node) and (
                    is_transparent_input_node(node, set(partition.nodes), remove_node)
                    or is_transparent_output_node(
                        node, set(partition.nodes), remove_node
                    )
                ):
                    remove_node.add(node)

            if len(remove_node) != 0:
                for node in remove_node:
                    partition.nodes.pop(node, None)

    def partition_and_fuse(self, prefix: str = "fused_") -> GraphModule:
        partitions = self.propose_partitions()
        fused_gm = self.fuse_partitions(partitions, prefix=prefix)
        return fused_gm
