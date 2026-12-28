"""The op lists, data classes and helpers of the min-cut partitioner, and the report for a graph without a valid cut."""

from __future__ import annotations

import functools
import logging
import math
import operator
import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import torch
import torch._inductor.inductor_prims
import torch.fx as fx
from torch._higher_order_ops.user_kernel_hop import is_user_kernel_functional_hop
from torch._library.utils import is_builtin
from torch.fx.experimental.sym_node import magic_methods, method_to_operator
from torch.utils._ordered_set import OrderedSet

from .. import config
from ..compile_utils import get_aten_target


if TYPE_CHECKING:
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
