"""The min-cut problem that decides which values the forward saves and which the backward recomputes."""

from __future__ import annotations

import functools
import heapq
import logging
import math
import operator
import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import torch
import torch._inductor.inductor_prims
import torch.fx as fx
from torch._higher_order_ops.user_kernel_hop import is_user_kernel_functional_hop
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.utils import is_builtin
from torch._logging import trace_structured
from torch._logging._internal import trace_log
from torch.fx.experimental._backward_state import BackwardState
from torch.fx.experimental.proxy_tensor import is_sym_node, py_sym_types
from torch.fx.experimental.sym_node import magic_methods, method_to_operator
from torch.utils._ordered_set import OrderedSet
from torch.utils.checkpoint import CheckpointPolicy

from .. import config
from ..compile_utils import get_aten_target
from ._partitioner_utils import _size_of, must_recompute
from .graph_compile import is_opaque_node
from .utils import _is_fwd_seed_offset, _is_primal


if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

    import networkx as nx


# The partitioner's passes all log under its name.
log: logging.Logger = logging.getLogger("torch._functorch.partitioners")

aten = torch.ops.aten
prims = torch.ops.prims


@dataclass
class OpTypes:
    """Class for keeping track of different operator categories"""

    fusible_ops: OrderedSet[Callable[..., Any]]
    compute_intensive_ops: OrderedSet[Callable[..., Any]]
    random_ops: OrderedSet[Callable[..., Any]]
    view_ops: OrderedSet[Callable[..., Any]]
    recomputable_ops: OrderedSet[Callable[..., Any]]

    def is_fusible(self, node: fx.Node) -> bool:
        return get_aten_target(node) in self.fusible_ops

    def is_compute_intensive(self, node: fx.Node) -> bool:
        return get_aten_target(node) in self.compute_intensive_ops

    def is_random(self, node: fx.Node) -> bool:
        return get_aten_target(node) in self.random_ops

    def is_view(self, node: fx.Node) -> bool:
        return get_aten_target(node) in self.view_ops

    def is_recomputable(self, node: fx.Node) -> bool:
        return get_aten_target(node) in self.recomputable_ops


@dataclass
class NodeInfo:
    # Be careful about iterating over these explicitly, as their order may not
    # be deterministic
    inputs: list[fx.Node]
    _required_fw_nodes: OrderedSet[fx.Node]
    required_bw_nodes: OrderedSet[fx.Node]
    tangents_closure: OrderedSet[fx.Node]
    unclaimed_nodes: OrderedSet[fx.Node]
    fw_order: dict[fx.Node, int]
    # Effectively maps to which of our primals are parameters
    static_lifetime_input_nodes: OrderedSet[fx.Node]

    @functools.cached_property
    def required_fw_nodes(self) -> list[fx.Node]:
        return sorted(
            (n for n in self._required_fw_nodes), key=lambda n: self.fw_order[n]
        )

    def is_required_fw(self, n: fx.Node) -> bool:
        return n in self._required_fw_nodes

    def is_required_bw(self, n: fx.Node) -> bool:
        return n in self.required_bw_nodes

    def is_unclaimed(self, n: fx.Node) -> bool:
        return n in self.unclaimed_nodes

    def get_fw_order(self, n: fx.Node) -> int:
        if n not in self._required_fw_nodes:
            raise AssertionError(f"Node {n} not in fw nodes!")
        return self.fw_order[n]


@dataclass
class MinCutOptions:
    ban_if_used_far_apart: bool
    ban_if_long_fusible_chains: bool
    ban_if_materialized_backward: bool
    ban_if_not_in_allowlist: bool
    ban_if_reduction: bool


def sym_node_size(node: fx.Node) -> int:
    if isinstance(node.meta["val"], (torch.SymInt, torch.SymBool)):
        return 1
    if not isinstance(node.meta["val"], torch.SymFloat):
        raise AssertionError(
            f"expected node.meta['val'] to be SymFloat, got {type(node.meta['val'])}"
        )
    return 4


def is_non_builtin_to_include(node: fx.Node) -> bool:
    return config.is_non_builtin_to_include and (
        (isinstance(node.target, torch._ops.OpOverload) and not is_builtin(node.target))
        or is_user_kernel_functional_hop(node.target)
    )


INT_INF = int(1e6)


@functools.cache
def pointwise_ops() -> list[torch._ops.OpOverloadPacket]:
    ops: list[torch._ops.OpOverloadPacket] = []
    for attr_name in dir(torch.ops.aten):
        opoverloadpacket = getattr(torch.ops.aten, attr_name)
        if not isinstance(opoverloadpacket, torch._ops.OpOverloadPacket):
            continue

        for op_overload in opoverloadpacket.op_overloads():
            if torch.Tag.pointwise in op_overload.tags:
                # currently aot autograd uses packet not overload
                ops.append(opoverloadpacket)
                break

    return ops


def _find_infinite_capacity_path(
    nx_graph: nx.DiGraph[str, dict[str, Any]],
) -> list[tuple[str, str, str]] | None:
    """BFS from source to sink following only infinite-capacity edges.

    Returns a list of (from_node, to_node, reason) tuples representing the path,
    or None if no such path exists.
    """

    visited = OrderedSet(["source"])
    # Each queue item: (current_node, path_of_edges)
    # where path_of_edges is a list of (from_node, to_node, reason) tuples
    queue: deque[tuple[str, list[tuple[str, str, str]]]] = deque([("source", [])])

    while queue:
        node, edge_path = queue.popleft()
        for neighbor in nx_graph.successors(node):
            if neighbor in visited:
                continue
            edge_data = nx_graph[node][neighbor]
            capacity = edge_data.get("capacity", math.inf)
            if capacity == math.inf:
                reason = edge_data.get("reason", "unknown")
                new_edge = (node, neighbor, reason)
                new_path = edge_path + [new_edge]
                if neighbor == "sink":
                    return new_path
                visited.add(neighbor)
                queue.append((neighbor, new_path))
    return None


def _get_unique_path(base_name: str, extension: str) -> str:
    """Get a unique file path, appending a counter if the file already exists.

    For example, if "min_cut_failed.svg" exists, returns "min_cut_failed_1.svg".
    """
    path = f"{base_name}{extension}"
    if not os.path.exists(path):
        return path

    counter = 1
    while os.path.exists(f"{base_name}_{counter}{extension}"):
        counter += 1
    return f"{base_name}_{counter}{extension}"


def visualize_min_cut_graph(
    nx_graph: nx.DiGraph[str, dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Visualize the min-cut graph to an SVG file.

    Returns (path_to_svg, svg_content) tuple. Both are None if pydot is unavailable.
    """
    import networkx as nx

    try:
        import pydot
    except ImportError:
        log.info(
            "Install pydot to visualize the min-cut graph for debugging: pip install pydot",
            exc_info=True,
        )
        return None, None

    dot_format = nx.nx_pydot.to_pydot(nx_graph).to_string()
    dot_graph = pydot.graph_from_dot_data(dot_format)[0]  # type: ignore[index]
    for edge in dot_graph.get_edges():
        weight = nx_graph[edge.get_source()][edge.get_destination()]["capacity"]
        # Set edge label to weight
        edge.set_label(str(weight))  # type: ignore[union-attr]
        # Color edges with weight 'inf' as red
        if weight == float("inf"):
            edge.set_color("red")  # type: ignore[union-attr]

    # Generate SVG content
    svg_content = dot_graph.create_svg().decode("utf-8")  # type: ignore[union-attr]

    # Write to local file
    svg_path = _get_unique_path("min_cut_failed", ".svg")
    with open(svg_path, "w") as f:
        f.write(svg_content)

    return svg_path, svg_content


def get_default_op_list() -> OpTypes:
    default_recomputable_ops: list[Callable[..., Any]] = [
        aten.add,
        aten.sub,
        aten.div,
        aten.atan2,
        aten.mul,
        aten.max,
        aten.min,
        aten.pow,
        aten.remainder,
        aten.fmod,
        aten.__and__,
        aten.__or__,
        aten.__xor__,
        aten.__lshift__,
        aten.__rshift__,
        aten.eq,
        aten.ne,
        aten.ge,
        aten.gt,
        aten.le,
        aten.lt,
        aten.abs,
        aten.bitwise_not,
        aten.ceil,
        aten.floor,
        aten.frac,
        aten.neg,
        aten.relu,
        aten.round,
        aten.silu,
        aten.trunc,
        aten.log,
        aten.log10,
        aten.log1p,
        aten.log2,
        aten.lgamma,
        aten.exp,
        aten.expm1,
        aten.erf,
        aten.erfc,
        aten.cos,
        aten.acos,
        aten.cosh,
        aten.sin,
        aten.asin,
        aten.sinh,
        aten.tan,
        aten.atan,
        aten.tanh,
        aten.atanh,
        aten.sqrt,
        aten.rsqrt,
        aten.reciprocal,
        aten.sigmoid,
        aten.softplus,
        aten.threshold,
        aten.threshold_backward,
        aten.clamp,
        aten.where,
        aten.lerp,
        aten.addcmul,
        aten.gelu,
        aten.gelu_backward,
        aten.sum,
        aten.mean,
        aten._grad_sum_to_size,
        aten.sum_to_size,
        aten.amax,
        aten.to,
        aten.type_as,
        operator.getitem,
        aten.squeeze,
        aten.unsqueeze,
        aten.rsub,
        aten._to_copy,
        aten._to_dtype_rounded,
    ]
    recomputable_view_ops = [aten.squeeze, aten.unsqueeze, aten.alias]
    recomputable_view_ops += [
        aten.view,
        aten.slice,
        aten.t,
        prims.broadcast_in_dim,
        aten.expand,
        aten.as_strided,
        aten.permute,
        aten.select,
        aten.split,
    ]
    view_ops = recomputable_view_ops
    default_recomputable_ops += [
        prims.div,
        prims.convert_element_type,
        prims.prepare_softmax_online,
        aten.clone,
        aten._to_copy,
        aten._to_dtype_rounded,
        aten.full_like,
        prims.var,
        prims.sum,
        aten.var,
        aten.std,
        prims.broadcast_in_dim,
        aten.select,
        aten._unsafe_view,
        aten.view,
        aten.expand,
        aten.slice,
        aten.reshape,
        aten.broadcast_tensors,
        aten.scalar_tensor,
        aten.ones,
        aten.new_zeros,
        aten.lift_fresh_copy,
        aten.arange,
        aten.triu,
        aten.var_mean,
        aten.isinf,
        aten.any,
        aten.full,
        aten.as_strided,
        aten.zeros,
        aten.empty,
        aten.empty_like,
        aten.argmax,
        aten.maximum,
        prims.iota,
        prims._low_memory_max_pool_offsets_to_indices,
    ]
    # Natalia said that we should allow recomputing indexing :)
    default_recomputable_ops += [aten.index, aten.gather]
    default_recomputable_ops += view_ops

    default_recomputable_ops += pointwise_ops()

    default_recomputable_ops += [
        aten.zeros_like,
    ]

    default_recomputable_ops += [method_to_operator(m) for m in magic_methods]
    recomputable_ops = OrderedSet(default_recomputable_ops)

    random_ops = OrderedSet[Callable[..., Any]](
        [aten.native_dropout, aten.rand_like, aten.randn_like]
    )
    compute_intensive_ops = [
        aten.mm,
        aten.convolution,
        aten.convolution_backward,
        aten.bmm,
        aten.addmm,
        aten._scaled_dot_product_flash_attention,
        aten._scaled_dot_product_efficient_attention,
        aten._flash_attention_forward,
        aten._efficient_attention_forward,
        aten.upsample_bilinear2d,
        aten._scaled_mm,
    ]

    fusible_ops = recomputable_ops | random_ops
    return OpTypes(
        fusible_ops,
        OrderedSet(compute_intensive_ops),
        random_ops,
        OrderedSet(view_ops),
        recomputable_ops,
    )


def get_name_to_node(graph: fx.Graph) -> dict[str, fx.Node]:
    name_to_node: dict[str, fx.Node] = {}
    for node in graph.nodes:
        name_to_node[node.name] = node
    return name_to_node


def _can_fuse_into_auto_functionalized(a: fx.Node, b: fx.Node) -> bool:
    if b.target != torch.ops.higher_order.auto_functionalized:
        return False
    mutable_op = b.args[0]
    (
        mutable_arg_names,
        _,
    ) = torch._higher_order_ops.auto_functionalize.get_mutable_args(
        # pyrefly: ignore[bad-argument-type]
        mutable_op
    )
    for name in mutable_arg_names:  # pyrefly: ignore [not-iterable]
        arg = b.kwargs[name]
        if a is arg:
            return True
        if isinstance(arg, list):
            if a in arg:
                return True
    return False


def _can_fuse_into_user_kernel_wrapper_functional(a: fx.Node, b: fx.Node) -> bool:
    if not is_user_kernel_functional_hop(b.target):
        return False
    mutable_arg_names = b.kwargs["tensors_to_clone"]
    for name in mutable_arg_names:  # pyrefly: ignore [not-iterable]
        kwargs: Any = b.kwargs["kwargs"]
        if kwargs is None:
            raise AssertionError("kwargs must not be None")
        arg = kwargs[name]
        if a is arg:
            return True
    return False


@dataclass
class _MinCutGraph:
    """The graph whose minimum cut is the set of values to save.

    Each node X of the joint graph becomes an edge X_in -> X_out, which costs what
    saving X costs. An edge of infinite capacity from the source to X_in bans the
    recomputation of X, and one from X_in to the sink forces it.
    """

    joint_graph: fx.Graph
    node_info: NodeInfo
    options: MinCutOptions
    op_types: OpTypes
    dont_ban: OrderedSet[fx.Node]
    nx_graph: nx.DiGraph[str, dict[str, Any]]
    banned_nodes: OrderedSet[fx.Node] = field(default_factory=OrderedSet)

    def is_fusible(self, a: fx.Node, b: fx.Node) -> bool:
        # We can perform "memory fusion" into a cat, but cat cannot be a
        # producer to a fusion
        if get_aten_target(b) == aten.cat:
            return True
        if _can_fuse_into_auto_functionalized(a, b):
            return True
        if _can_fuse_into_user_kernel_wrapper_functional(a, b):
            return True
        if a.target is operator.getitem and is_user_kernel_functional_hop(
            a.args[0].target  # pyrefly: ignore [missing-attribute]
        ):
            # if a is the output of a user kernel,
            # then (by default) we will not be able to fuse b into it
            return False
        return self.op_types.is_fusible(a) and self.op_types.is_fusible(b)

    def is_materialized_backwards(self, node: fx.Node) -> bool:
        if self.op_types.is_view(node):
            return False
        cur_nodes = OrderedSet([node])
        while len(cur_nodes) > 0:
            cur = cur_nodes.pop()
            for user in cur.users:
                if not self.node_info.is_required_fw(user) and not self.is_fusible(
                    cur, user
                ):
                    return True
                if self.op_types.is_view(user):
                    cur_nodes.add(user)

        return False

    def should_ban_recomputation(self, node: fx.Node) -> str | None:
        """Returns reason string if node should be banned from recomputation, None otherwise."""
        if node.op != "call_function":
            return None
        if node.target is operator.getitem:
            return None
        if isinstance(node.meta.get("val"), torch.device):
            # A device-valued node (e.g. the coor::current_device() node
            # compile_on_one_rank substitutes for a baked device) has no tensor to
            # save, so get_node_weight would give it infinite weight as a non-tensor
            # output and the allowlist check below would ban it as unrecomputable --
            # leaving min-cut unable to place it at all once a backward op needs it.
            # Recomputing is both free and correct: the op only reads the current
            # accelerator, and doing so on the backward side is what makes the graph
            # follow each rank's own device. This precedes the MUST_SAVE check because
            # selective AC tags the node MUST_SAVE when it is created inside a
            # checkpointed region, and saving it is just as impossible then.
            return None
        if node.meta.get("recompute", None) == CheckpointPolicy.MUST_SAVE:
            return "marked MUST_SAVE"
        if config.recompute_views and self.op_types.is_view(node):
            return None
        if node.target in [aten.lift_fresh_copy.default, aten.lift_fresh.default]:
            return None

        if self.options.ban_if_not_in_allowlist:
            if not self.op_types.is_recomputable(node):
                return "not in recomputable allowlist"
        else:
            if self.op_types.is_random(node):
                return "random op"
            if self.op_types.is_compute_intensive(node):
                return "compute intensive op"
            if is_non_builtin_to_include(node):
                return "non-builtin op"

        # If a node *must* be materialized in the backwards pass, then we
        # should never recompute it. This is a pretty subtle point.  In
        # general, the assumption we make is that recomputing a node in the
        # backwards pass is "free". However, if a node must be materialized
        # in the backwards pass, then recomputing it is never free.
        if self.options.ban_if_materialized_backward and self.is_materialized_backwards(
            node
        ):
            log.debug("materialized backwards: %s %s", node, tuple(node.users))
            return "materialized in backward"

        # Arbitrary hack that sometimes seems to help things. The above
        # modification appears to have made this heuristic a lot less critical
        # for performance.
        # NB: As of PR #121692, this hack no longer seems necessary.
        if (
            # pyrefly: ignore [missing-attribute]
            node.dist_from_bw < 1000 and node.dist_from_bw > config.max_dist_from_bw
        ):
            return "too far from backward"

        # If the output of an op is 4x smaller (arbitrary choice),
        # then we don't allow recomputation. The idea here is that for
        # things like reductions, saving the output of the reduction is very
        # cheap/small, and it makes sure we don't do things like recompute
        # normalizations in the backwards.
        if self.options.ban_if_reduction:
            input_tensors_size = sum(
                _size_of(i) for i in node.args if isinstance(i, fx.Node)
            )
            output_size = _size_of(node)
            if output_size * 4 < input_tensors_size:
                return "reduction op"
        return None

    def is_materialized(self, node: fx.Node) -> bool:
        if node.op == "placeholder":
            return True

        return not all(self.is_fusible(node, user) for user in node.users)

    def get_node_weight(self, node: fx.Node) -> tuple[float, str | None]:
        """Returns (weight, cannot_save_reason).

        cannot_save_reason is None for finite weights, or a string explaining
        why the node cannot be saved for infinite weights.
        """
        if node.meta.get("aot_runtime_epilogue_input_mutation", False):
            return math.inf, "input mutation replayed after forward"
        if (
            config.treat_parameters_as_free_to_save
            and node in self.node_info.static_lifetime_input_nodes
        ):
            return 0, None
        mem_sz = _size_of(node)
        if config.recompute_views and self.op_types.is_view(node):
            # If `config.recompute_views=True`, we don't save views. This is generally
            # a good idea since views are free to recompute, and it makes it a bit simpler
            # to analyze.
            # NB: If they're not free to recompute (e.g. nested tensors)... I
            # think we should modify checks for view_ops to `is_view` and check
            # that. Basically, with nested tensors, `aten.view` is not a "view
            # op".
            return math.inf, "view op (recompute_views=True)"

        if isinstance(node.meta["val"], py_sym_types):
            # We never want to save symfloats
            if not isinstance(node.meta["val"], torch.SymInt):
                return INT_INF, "SymFloat (non-SymInt symbolic value)"

        # Heuristic to bias towards nodes closer to the backwards pass
        # Complete guess about current value
        mem_sz = int(
            # pyrefly: ignore [missing-attribute]
            mem_sz * (1.1 ** max(min(node.dist_from_bw, 100), 1))
        )
        if self.is_materialized(node):
            return mem_sz, None
        else:
            return mem_sz * 2, None

    def ban_recomputation_if_allowed(self, node: fx.Node, reason: str = "") -> bool:
        if self.op_types.is_view(node):
            return False
        if node in self.dont_ban:
            # collectives are *always* banned from recompute, overriding `dont_ban`
            # (in particular, the activation memory budget logic is not allowed to recompute collectives)
            is_collective = (
                isinstance(node.target, torch._ops.OpOverload)
                and node.target.namespace == "_c10d_functional"
            )
            if config.unsafe_allow_optimization_of_collectives or not is_collective:
                return False
        # This bans recomputation of the node unless we've been forced not to by
        # user annotation
        if must_recompute(node):
            return False

        if "val" in node.meta and isinstance(node.meta["val"], torch.SymFloat):
            return False
        self.banned_nodes.add(node)
        # A node will only ever be recomputed if there is a path from an
        # ancestor of this node to the backwards path through this node that
        # doesn't go through any saved value. If this node is saved, then that
        # condition is not possible.
        self.nx_graph.add_edge(
            "source",
            node.name + "_in",
            capacity=math.inf,
            reason=f"cannot recompute: {reason}" if reason else "cannot recompute",
        )
        return True

    def add_nodes(self) -> None:
        for node in self.joint_graph.nodes:
            if node.op == "output":
                continue

            if node in self.node_info.required_bw_nodes:
                # See Note: [tangents_closure vs required_bw_nodes]
                if node not in self.node_info.tangents_closure:
                    self.nx_graph.add_edge(
                        node.name + "_out",
                        "sink",
                        capacity=math.inf,
                        reason="must be available for backward: input required for gradient",
                    )
                else:
                    self.nx_graph.add_edge(
                        node.name + "_in",
                        "sink",
                        capacity=math.inf,
                        reason="must be computed in backward: required for gradient",
                    )
                    continue

            if must_recompute(node):
                # If user explicitly says they want to recompute a node, we honor it
                # by adding an inf-capacity edge from X_in to the sink.
                # This way, X_in node is guaranteed to be part of the subgraph that contains "sink"
                # after the cut, thus guaranteeing that X op will be recomputed.
                self.nx_graph.add_edge(
                    node.name + "_in",
                    "sink",
                    capacity=math.inf,
                    reason="must recompute: marked by checkpoint policy",
                )
                continue

            if _is_primal(node):
                self.ban_recomputation_if_allowed(node, "primal input")
            elif _is_fwd_seed_offset(node):
                self.ban_recomputation_if_allowed(node, "forward RNG seed")

            # If a node can't be recomputed (too expensive or involves randomness),
            # we prevent it from being recomputed by adding an inf edge to the source
            # We only need to ban nodes in the fw pass, as those are the only ones that would be recomputed.
            # Reads of forward-mutated inputs count even if only the backward uses them.
            ban_reason = self.should_ban_recomputation(node)
            fw = self.node_info.is_required_fw(node) or node.meta.get(
                "reads_fw_mutated_input"
            )
            if fw and ban_reason:
                self.ban_recomputation_if_allowed(node, ban_reason)

            # Checks if a node is actually a tuple. Can be simplified to just an isinstance check if we always use faketensors.
            is_non_tensor_node = (
                "val" not in node.meta and "tensor_meta" not in node.meta
            ) or ("val" in node.meta and not isinstance(node.meta["val"], torch.Tensor))

            if is_sym_node(node):
                weight = float(sym_node_size(node))
                cannot_save_reason = None
            elif is_non_tensor_node:
                # FakeScriptObjects and opaque objects should have weight 0.0
                # so they can be properly partitioned between forward and
                # backward, like BackwardState.
                if isinstance(
                    node.meta.get("val"), (BackwardState, FakeScriptObject)
                ) or is_opaque_node(node):
                    weight = 0.0
                    cannot_save_reason = None
                else:
                    weight = math.inf
                    cannot_save_reason = "non-tensor output"
            else:
                weight, cannot_save_reason = self.get_node_weight(node)

            # Creates the weights on the "node" edge
            if cannot_save_reason and (weight == math.inf or weight == INT_INF):
                self.nx_graph.add_edge(
                    node.name + "_in",
                    node.name + "_out",
                    capacity=weight,
                    reason=f"cannot save: {cannot_save_reason}",
                )
            else:
                self.nx_graph.add_edge(
                    node.name + "_in", node.name + "_out", capacity=weight
                )

            for user in node.users:
                self.nx_graph.add_edge(
                    node.name + "_out",
                    user.name + "_in",
                    capacity=math.inf,
                    reason="data dependency",
                )

    def find_first_unfusible(self, start_nodes: list[fx.Node], max_range: int) -> int:
        """
        Finds the first unfusible node in the chain of nodes starting from
        `start_nodes` and returns its position.
        """
        sorted_nodes: list[tuple[int, fx.Node, bool]] = []
        for n in start_nodes:
            heapq.heappush(sorted_nodes, (self.node_info.get_fw_order(n), n, True))

        while len(sorted_nodes) > 0:
            _, node, node_is_fusible = heapq.heappop(sorted_nodes)
            if not node_is_fusible:
                return self.node_info.get_fw_order(node)
            for user in node.users:
                if self.node_info.is_required_fw(user):
                    if self.node_info.get_fw_order(user) > max_range:
                        continue
                    val: tuple[int, fx.Node, bool] = (
                        self.node_info.get_fw_order(user),
                        user,
                        self.is_fusible(node, user),
                    )
                    if val not in sorted_nodes:
                        heapq.heappush(sorted_nodes, val)
        return max_range

    def ban_nodes_used_far_apart(self) -> None:
        # todo(chilli): This is the most questionable of the 3 heuristics for banning recompute.
        # Some example models to look at where this helps perf: poolformer_m36,
        # mixer_b16_224, cait_m36_384

        # The "rough" idea here is that if you have some node that is used by both a
        # node nearby downstream as well as a node far downstream, if we recompute
        # both of the downstream nodes, we're unlikely to be able to fuse both
        # downstream nodes together.

        # Thus, we shouldn't aim to recompute far downstream nodes that depend on
        # this node. That intuition of "far downstream" is captured by whether
        # there's an unfusible op along the chain somewhere

        # It could probably be improved by properly analyzing what's going on in the
        # backwards pass instead of only relying on whether it's unfusible in the
        # forwards.

        for used_node in self.node_info.required_fw_nodes:
            orders = [
                self.node_info.get_fw_order(user)
                for user in used_node.users
                if self.node_info.is_required_fw(user)
            ]
            fw_users = [
                user for user in used_node.users if self.node_info.is_required_fw(user)
            ]
            if len(orders) > 0:
                first_unfusible_use = self.find_first_unfusible(fw_users, max(orders))
                for user in tuple(used_node.users):
                    if (
                        self.node_info.is_required_fw(user)
                        and self.node_info.get_fw_order(user) > first_unfusible_use
                        and self.is_fusible(used_node, user)
                    ):
                        if user in self.banned_nodes:
                            continue
                        log.info(
                            "used above/below fusible %s:(%s) -> %s -> %s:(%s)",
                            used_node,
                            self.node_info.get_fw_order(used_node),
                            first_unfusible_use,
                            user,
                            self.node_info.get_fw_order(user),
                        )
                        self.ban_recomputation_if_allowed(user)

    def ban_long_fusible_chains(self) -> None:
        # This heuristic is fairly straightforward. The idea is that although it is
        # cheap to recompute bandwidth-bound ops, we don't want to end up in a situation
        # where we have a long chain of pointwise ops from the beginning to the end
        # of the model (like say, residual connections)

        # todo: I'm not totally sure why this heuristic matters. It's possible that this is
        # working around Inductor fusion decisions, or that it's a patch over
        # suboptimal partitioning decisions

        # Some models it improves perf on are cait_m36_384, mixer_b16_224, poolformer_m36

        visited: OrderedSet[fx.Node] = OrderedSet()
        for start_node in self.joint_graph.nodes:
            if not self.node_info.is_required_fw(start_node):
                continue
            fusible: list[tuple[int, fx.Node]] = [
                (self.node_info.get_fw_order(start_node), start_node)
            ]
            start_order = self.node_info.get_fw_order(start_node)
            while len(fusible) > 0:
                _, cur = heapq.heappop(fusible)
                if cur in visited:
                    continue
                visited.add(cur)
                # 100 is arbitrary choice to try and prevent degenerate cases
                if (
                    self.node_info.get_fw_order(cur) > start_order + 100
                    and len(fusible) == 0
                ):
                    log.info(
                        "too long %s %s %s %s",
                        cur,
                        start_node,
                        self.node_info.get_fw_order(cur),
                        self.node_info.get_fw_order(start_node),
                    )
                    self.ban_recomputation_if_allowed(cur)
                    break

                for user in cur.users:
                    if (
                        self.node_info.is_required_fw(user)
                        and self.is_fusible(cur, user)
                        and user not in self.banned_nodes
                    ):
                        heapq.heappush(
                            fusible, (self.node_info.get_fw_order(user), user)
                        )


def _explain_unbounded_cut(
    joint_graph: fx.Graph, nx_graph: nx.DiGraph[str, dict[str, Any]]
) -> str | None:
    """Dump both graphs and describe a value that can be neither saved nor recomputed.

    Returns None if there is no such value.
    """
    import networkx as nx

    # Check if structured tracing is enabled (for production job debugging via tlparse)
    structured_tracing_enabled = bool(trace_log.handlers)

    # Dump the FX graph for debugging
    fx_graph_file: str | None = None
    fx_graph_str: str | None = None
    joint_module = joint_graph.owning_module
    try:
        fx_graph_str = (
            joint_module.print_readable(
                print_output=False, include_stride=True, include_device=True
            )
            if joint_module is not None
            else str(joint_graph)
        )
        # Always log to structured trace for production debugging
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "min_cut_failed_fx_graph",
                "encoding": "string",
            },
            payload_fn=lambda: fx_graph_str,
        )
        # Also write to local file for local debugging
        fx_graph_file = _get_unique_path("min_cut_failed_graph", ".txt")
        with open(fx_graph_file, "w") as f:
            f.write(fx_graph_str)
    except Exception as e:
        fx_graph_file = f"(failed to write: {e})"

    # Dump the min-cut edge list to structured trace
    edge_list_str = "\n".join(nx.readwrite.edgelist.generate_edgelist(nx_graph))
    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "min_cut_failed_edge_list",
            "encoding": "string",
        },
        payload_fn=lambda: edge_list_str,
    )

    # Find and report the infinite-capacity path
    inf_path = _find_infinite_capacity_path(nx_graph)
    if not inf_path:
        return None

    # Group edges by FX node and format for user understanding
    # inf_path is a list of (from_node, to_node, reason) tuples
    #
    # Edge types and what they mean:
    # - source -> X_in: X cannot be recomputed
    # - X_in -> X_out (inf): X's output cannot be saved
    # - X_out -> Y_in: Y depends on X (data flow)
    # - X_in -> sink: X must be computed in backward
    # - X_out -> sink: X's output must be available for backward

    # Build a user-friendly explanation grouped by FX node
    node_constraints: dict[str, list[str]] = {}
    raw_path_nodes = ["source"]

    def get_base_name(node_name: str) -> str:
        for suffix in ("_in", "_out"):
            if node_name.endswith(suffix):
                return node_name[: -len(suffix)]
        return node_name

    for from_node, to_node, reason in inf_path:
        raw_path_nodes.append(to_node)

        # Skip source/sink, focus on FX nodes
        if from_node == "source":
            base = get_base_name(to_node)
            node_constraints.setdefault(base, []).append(reason)
        elif to_node == "sink":
            base = get_base_name(from_node)
            node_constraints.setdefault(base, []).append(reason)
        elif get_base_name(from_node) == get_base_name(to_node):
            # Internal edge (X_in -> X_out)
            base = get_base_name(from_node)
            node_constraints.setdefault(base, []).append(reason)
        else:
            # Data dependency edge (X_out -> Y_in)
            from_base = get_base_name(from_node)
            to_base = get_base_name(to_node)
            node_constraints.setdefault(to_base, []).append(f"depends on {from_base}")

    # Format the constraints nicely
    constraint_lines: list[str] = []
    for node_name, constraints in node_constraints.items():
        constraint_lines.append(f"  {node_name}:")
        for c in constraints:
            constraint_lines.append(f"    - {c}")

    constraints_str = "\n".join(constraint_lines)
    raw_path_str = " -> ".join(raw_path_nodes)

    # Try to visualize (logs to structured trace and writes local file)
    svg_path, svg_content = visualize_min_cut_graph(nx_graph)
    if svg_content:
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "min_cut_failed_svg",
                "encoding": "string",
            },
            payload_fn=lambda: svg_content,
        )

    # Build file location messages
    local_files_msg = f"FX graph dump: {fx_graph_file}\n" if fx_graph_file else ""
    if svg_path:
        local_files_msg += f"Min-cut graph visualization: {svg_path}\n"

    # Suggest tlparse if structured tracing is enabled
    tlparse_msg = ""
    if structured_tracing_enabled:
        tlparse_msg = (
            "[Production debugging: Use tlparse to extract debug artifacts "
            "(min_cut_failed_fx_graph, min_cut_failed_edge_list, min_cut_failed_svg)]\n"
        )

    return (
        f"AOT Autograd failed to partition the joint forward-backward graph.\n\n"
        f"The partitioner determines which intermediate values to save from the "
        f"forward pass vs recompute in the backward pass. This error means a value "
        f"is required for backward, but cannot be saved AND cannot be recomputed.\n\n"
        f"This is a bug in PyTorch. Please file an issue at "
        f"https://github.com/pytorch/pytorch/issues\n\n"
        f"Nodes involved in the conflict:\n"
        f"{constraints_str}\n\n"
        f"[For PyTorch developers: one of the above constraints is wrong. "
        f"Either the node should be recomputable, saveable, or not required for backward.]\n\n"
        f"[Debug: min-cut path] {raw_path_str}\n"
        f"{local_files_msg}"
        f"{tlparse_msg}"
    )


def _saved_values_of_cut(
    joint_graph: fx.Graph,
    nx_graph: nx.DiGraph[str, dict[str, Any]],
    partition: tuple[AbstractSet[str], AbstractSet[str]],
) -> list[fx.Node]:
    reachable, non_reachable = partition
    cutset: OrderedSet[tuple[str, str]] = OrderedSet()
    for u, nbrs in ((n, nx_graph[n]) for n in reachable):
        cutset.update((u, v) for v in nbrs if v in non_reachable)

    cut_nodes: OrderedSet[str] = OrderedSet()
    for node_in, node_out in cutset:
        if node_in[:-3] != node_out[:-4]:
            raise AssertionError(
                f"node_in[:-3]={node_in[:-3]} != node_out[:-4]={node_out[:-4]}"
            )
        node_name = node_in[:-3]
        cut_nodes.add(node_name)

    name_to_node = get_name_to_node(joint_graph)
    # To make this stuff deterministic
    node_idx = {node: idx for idx, node in enumerate(joint_graph.nodes)}
    return sorted((name_to_node[node] for node in cut_nodes), key=lambda x: node_idx[x])
