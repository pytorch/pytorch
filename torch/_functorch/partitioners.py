from __future__ import annotations

import copy
import functools
import hashlib
import heapq
import itertools
import logging
import math
import operator
import os
import os.path
import re
import warnings
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast, TYPE_CHECKING

import sympy

import torch
import torch._inductor.inductor_prims
import torch.distributed
import torch.fx as fx
import torch.utils._pytree as pytree
from torch._dynamo.utils import counters, is_node_meta_valid
from torch._functorch._activation_checkpointing.ac_logging_utils import (
    create_structured_trace_for_min_cut_info,
)
from torch._functorch._aot_autograd.streams import _SYNC_OPS
from torch._functorch._aot_autograd.utils import is_with_effects
from torch._higher_order_ops.user_kernel_hop import is_user_kernel_functional_hop
from torch._inductor import config as inductor_config
from torch._inductor.custom_graph_pass import (
    CustomKnapsackSolver,
    CustomRuntimeEstimator,
)
from torch._inductor.fx_passes.control_dependencies import (
    control_deps as control_deps_hop,
    get_subgraph_name,
)
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import is_opaque_value
from torch._library.utils import is_builtin
from torch._logging import LazyString, trace_structured, warning_once
from torch._logging._internal import trace_log
from torch._subclasses.fake_tensor import extract_tensor_metadata, is_fake_tensor
from torch._subclasses.meta_utils import is_sparse_any
from torch.fx.experimental._backward_state import BackwardState
from torch.fx.experimental.proxy_tensor import is_sym_node, py_sym_types
from torch.fx.experimental.sym_node import magic_methods, method_to_operator, SymNode
from torch.fx.experimental.symbolic_shapes import (
    _get_placeholder_expr,
    find_symbol_binding_fx_nodes,
    free_symbols,
    is_symbol_binding_fx_node,
    is_symbolic,
    optimization_hint,
    statically_known_false,
    statically_known_true,
)
from torch.fx.passes import graph_drawer
from torch.fx.traceback import _get_memory_budget_annotation
from torch.utils._ordered_set import OrderedSet
from torch.utils.checkpoint import CheckpointPolicy

from . import config
from ._activation_checkpointing.knapsack import (
    dp_knapsack,
    dp_knapsack_sliding_hirschberg,
    greedy_knapsack,
    ilp_knapsack,
)
from ._aot_autograd.descriptors import (
    AOTInput,
    AOTOutput,
    InputMutationAOTOutput,
    SavedForBackwardsAOTOutput,
    SavedForBackwardsNoVcCheckAOTOutput,
    SubclassGetAttrAOTInput,
    SubclassGetAttrAOTOutput,
)
from ._aot_autograd.functional_utils import _is_functional_graph
from ._aot_autograd.graph_compile import is_opaque_node
from ._aot_autograd.layouts import PARTITIONER_SAVED_COUNTS_META_KEY
from ._aot_autograd.logging_utils import get_aot_graph_name
from ._aot_autograd.utils import (
    _is_bwd_seed_offset,
    _is_fwd_seed_offset,
    _is_primal,
    _is_tangent,
    get_default_generator,
    get_device_rng_state,
    supports_graphsafe_rng,
)
from .compile_utils import fx_graph_cse, get_aten_target, raise_getitems


if TYPE_CHECKING:
    import networkx as nx


AOT_PARTITIONER_DEBUG: bool = config.debug_partitioner
log: logging.Logger = logging.getLogger(__name__)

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


def must_recompute(node: fx.Node) -> bool:
    return node.op != "placeholder" and node.meta.get("recompute", None) in [
        CheckpointPolicy.MUST_RECOMPUTE,
        CheckpointPolicy.PREFER_RECOMPUTE,
    ]


def get_schema_arg_idx(target: object, arg_name: str) -> int | None:
    """Return the positional schema index for an operator argument name."""
    if not isinstance(target, torch._ops.OpOverload):
        return None
    for idx, arg in enumerate(target._schema.arguments):
        if arg.name == arg_name:
            return idx
    return None


def is_nonzero_dropout_sdpa(node: fx.Node) -> bool:
    """Return True unless SDPA-family dropout is statically known to be disabled."""
    target = node.target
    if not isinstance(target, torch._ops.OpOverload):
        return True

    dropout_arg_idx = get_schema_arg_idx(target, "dropout_p")
    if dropout_arg_idx is None:
        return True

    dropout_arg = target._schema.arguments[dropout_arg_idx]
    if len(node.args) > dropout_arg_idx:
        dropout_p = node.args[dropout_arg_idx]
    elif "dropout_p" in node.kwargs:
        dropout_p = node.kwargs["dropout_p"]
    elif dropout_arg.default_value is not None:
        dropout_p = dropout_arg.default_value
    else:
        return True

    return not statically_known_true(cast(bool | torch.SymBool, dropout_p == 0.0))


def is_rng_op(node: fx.Node) -> bool:
    """Return True when a node's seeded nondeterminism cannot be statically ruled out."""
    if not (
        hasattr(node.target, "tags")
        and torch.Tag.nondeterministic_seeded in node.target.tags
    ):
        return False

    if get_schema_arg_idx(node.target, "dropout_p") is not None:
        return is_nonzero_dropout_sdpa(node)

    return True


def _is_assert_only_symbool(node: fx.Node) -> bool:
    return (
        isinstance(node.meta.get("val"), torch.SymBool)
        and len(node.users) > 0
        and all(
            user.target is torch.ops.aten._assert_scalar.default for user in node.users
        )
    )


def has_recomputable_ops(fx_g: fx.GraphModule) -> bool:
    for node in fx_g.graph.nodes:
        if must_recompute(node):
            return True
    return False


def has_recomputable_rng_ops(fx_g: fx.GraphModule) -> bool:
    for node in fx_g.graph.nodes:
        if must_recompute(node) and is_rng_op(node):
            return True
    return False


def sym_node_size(node: fx.Node) -> int:
    if isinstance(node.meta["val"], (torch.SymInt, torch.SymBool)):
        return 1
    if not isinstance(node.meta["val"], torch.SymFloat):
        raise AssertionError(
            f"expected node.meta['val'] to be SymFloat, got {type(node.meta['val'])}"
        )
    return 4


class InvalidNodeBase:
    def __repr__(self) -> str:
        return "Invalid Node"


# Run DCE while overriding the definition of is_impure_node
def is_not_collective(node: fx.Node) -> bool:
    return getattr(node.target, "namespace", None) != "_c10d_functional"


InvalidNode = InvalidNodeBase()


def _get_ho_op_original_input(getitem_node: fx.Node) -> fx.Node | None:
    """Given a getitem node, check if it extracts from a higher-order op
    that has kwargs mapping the key back to an original input.

    Returns the original input node if found, None otherwise.
    """
    if getitem_node.target != operator.getitem:
        return None
    ho_result = getitem_node.args[0]
    key = getitem_node.args[1]
    if not isinstance(ho_result, fx.Node) or ho_result.op != "call_function":
        return None
    if "kwargs" not in ho_result.kwargs:
        return None
    kwargs = ho_result.kwargs["kwargs"]
    # pyrefly: ignore [not-iterable, unsupported-operation]
    if key not in kwargs:
        return None
    # pyrefly: ignore [bad-index, unsupported-operation]
    original_input = kwargs[key]
    if isinstance(original_input, fx.Node):
        return original_input
    return None


def _is_copy_node_bw_only(node: fx.Node) -> fx.Node | None:
    """Check if node is a view/reshape of a higher-order op output that aliases an input.

    Returns the original input node from the higher-order op's kwargs if the pattern
    matches, None otherwise.
    """
    if node.target not in (torch.ops.aten.view.default, torch.ops.aten.reshape.default):
        return None
    source = node.args[0]
    if not isinstance(source, fx.Node):
        return None
    return _get_ho_op_original_input(source)


def _find_input_for_invalid_output(
    node: fx.Node,
    env: dict[fx.Node, Any],
) -> fx.Node | None:
    """Try to find a valid input replacement for an invalid forward output.

    This handles cases where a forward output depends on backward nodes but
    semantically aliases an input. For example, a view of a getitem from a
    triton kernel that mutates a buffer in backward, or a direct getitem from
    such a higher-order op. The original input may be a primal or a valid
    intermediate node already present in the forward graph.
    """
    # Pattern 1: view/reshape(getitem(ho_op, key)) -> ho_op.kwargs["kwargs"][key]
    original_input = _is_copy_node_bw_only(node)
    if (
        original_input is not None
        and original_input in env
        and not isinstance(env[original_input], InvalidNodeBase)
    ):
        return env[original_input]
    # Pattern 2: getitem(ho_op, key) -> ho_op.kwargs["kwargs"][key]
    original_input = _get_ho_op_original_input(node)
    if (
        original_input is not None
        and original_input in env
        and not isinstance(env[original_input], InvalidNodeBase)
    ):
        return env[original_input]
    return None


def _control_deps_has_sync_op(node: fx.Node) -> bool:
    """Check if a control_deps node's subgraph has a sync operation."""
    sg_node = node.args[1]
    if not (
        isinstance(sg_node, fx.Node)
        and sg_node.op == "get_attr"
        and isinstance(sg_node.target, str)
    ):
        raise AssertionError(f"expected get_attr subgraph node, got {sg_node}")
    owning_mod = node.graph.owning_module
    if owning_mod is None:
        raise AssertionError("expected graph to have an owning_module")
    sg_mod = getattr(owning_mod, sg_node.target)
    if not isinstance(sg_mod, fx.GraphModule):
        raise AssertionError(f"expected GraphModule, got {type(sg_mod)}")
    return any(
        n.op == "call_function" and n.target in _SYNC_OPS for n in sg_mod.graph.nodes
    )


def _build_see_through_map(cd_node: fx.Node) -> dict[int, fx.Node]:
    """Build a mapping from getitem indices to underlying dep nodes.

    For a control_deps(additional_deps, subgraph, *deps), getitem index k
    (k >= 1) corresponds to deps[k-1] which is args[k+1].
    """
    deps = cd_node.args[2:]
    return {i + 1: dep for i, dep in enumerate(deps) if isinstance(dep, fx.Node)}


def _try_clone_subgraph_filtering_deps(
    original_sg_mod: fx.GraphModule,
    valid_dep_indices: list[int],
) -> tuple[fx.Graph, dict[int, int]] | None:
    """Clone a control_deps subgraph, keeping only valid-dep placeholders.

    Preserves any call_function nodes (the side-effecting operation) as long
    as all placeholders they reference are in the valid set.  Returns
    (new_graph, idx_remap) where idx_remap maps old getitem indices to new
    ones, or None if the operation uses an invalid dep.
    """
    orig_phs = original_sg_mod.graph.find_nodes(op="placeholder")
    valid_dep_set = OrderedSet(valid_dep_indices)
    dropped_phs = OrderedSet(
        [ph for i, ph in enumerate(orig_phs) if i not in valid_dep_set]
    )

    for n in original_sg_mod.graph.nodes:
        if n.op == "call_function":
            if any(inp in dropped_phs for inp in n.all_input_nodes):
                return None

    sg = fx.Graph()
    sg_env: dict[fx.Node, fx.Node] = {}
    for n in original_sg_mod.graph.nodes:
        if n.op == "output" or n in dropped_phs:
            continue
        sg_env[n] = sg.node_copy(n, lambda x, _env=sg_env: _env[x])

    orig_out_arg = original_sg_mod.graph.output_node().args[0]
    if isinstance(orig_out_arg, tuple):
        sg.output(
            tuple(
                sg_env[item] if isinstance(item, fx.Node) else item
                for item in orig_out_arg
                if not isinstance(item, fx.Node) or item in sg_env
            )
        )
    elif isinstance(orig_out_arg, fx.Node) and orig_out_arg in sg_env:
        sg.output(sg_env[orig_out_arg])
    else:
        sg.output(orig_out_arg)

    preserved_op = any(n.op == "call_function" for n in sg.nodes)
    idx_remap: dict[int, int] = {
        old_i + 1: new_j + 1 for new_j, old_i in enumerate(valid_dep_indices)
    }
    if preserved_op:
        idx_remap[0] = 0
    return sg, idx_remap


def _rebuild_control_deps_for_extract(
    node: fx.Node,
    env: dict[fx.Node, Any],
    new_graph: fx.Graph,
) -> tuple[fx.Node, dict[int, int]] | None:
    """Rebuild a control_deps node with only valid deps for graph extraction.

    When a control_deps node mixes valid (forward) and invalid (backward) args,
    this creates a new control_deps in new_graph with only the valid deps and a
    matching subgraph.  Returns (new_node, idx_remap) where idx_remap maps old
    getitem indices to new getitem indices, or None if no valid deps remain.

    additional_deps (args[0]) and deps (args[2:]) are filtered independently --
    additional_deps are ordering-only constraints and may reference nodes that
    are not in the deps set.
    """
    deps = node.args[2:]
    valid_dep_indices = [
        i
        for i, dep in enumerate(deps)
        if isinstance(dep, fx.Node) and not isinstance(env.get(dep), InvalidNodeBase)
    ]
    if not valid_dep_indices:
        return None

    # pyrefly: ignore [bad-index]
    new_deps = tuple(env[deps[i]] for i in valid_dep_indices)

    additional_deps = node.args[0]
    if not isinstance(additional_deps, (tuple, list)):
        raise AssertionError(
            f"expected tuple/list additional_deps, got {type(additional_deps)}"
        )
    valid_additional_deps = tuple(
        env[d]
        for d in additional_deps
        if isinstance(d, fx.Node) and not isinstance(env.get(d), InvalidNodeBase)
    )

    owning_mod = node.graph.owning_module
    if owning_mod is None:
        raise AssertionError("expected graph to have an owning_module")

    sg_node = node.args[1]
    if not (
        isinstance(sg_node, fx.Node)
        and sg_node.op == "get_attr"
        and isinstance(sg_node.target, str)
    ):
        raise AssertionError(f"expected get_attr subgraph node, got {sg_node}")
    original_sg_mod = getattr(owning_mod, sg_node.target)
    if not isinstance(original_sg_mod, fx.GraphModule):
        raise AssertionError(f"expected GraphModule, got {type(original_sg_mod)}")

    result = _try_clone_subgraph_filtering_deps(original_sg_mod, valid_dep_indices)
    if result is not None:
        sg, idx_remap = result
    else:
        sg = fx.Graph()
        sg_placeholders = [sg.placeholder(f"dep_{i}") for i in range(len(new_deps))]
        sg.output((None, *sg_placeholders))
        idx_remap = {
            old_i + 1: new_j + 1 for new_j, old_i in enumerate(valid_dep_indices)
        }

    sg_name = get_subgraph_name(owning_mod, "cd_extract")
    setattr(owning_mod, sg_name, fx.GraphModule(torch.nn.Module(), sg))
    new_sg_node = new_graph.get_attr(sg_name)

    new_cd = new_graph.create_node(
        "call_function",
        control_deps_hop,
        args=(valid_additional_deps, new_sg_node, *new_deps),
        name=node.name,
    )
    new_cd.meta = node.meta.copy()
    if "val" in node.meta and isinstance(node.meta["val"], tuple):
        orig_val = node.meta["val"]
        new_cd.meta["val"] = (orig_val[0],) + tuple(
            orig_val[i + 1] for i in valid_dep_indices if i + 1 < len(orig_val)
        )

    return new_cd, idx_remap


def _extract_graph_with_inputs_outputs(
    joint_graph: fx.Graph,
    inputs: list[fx.Node],
    outputs: list[fx.Node],
    outputs_descs: list[AOTOutput],
    subgraph: str | None = None,
    ignore_must_be_in_fw_bw: bool = False,
) -> fx.Graph:
    """
    Given a graph, extracts out a subgraph that takes the specified nodes as
    inputs and returns the specified outputs.

    This includes specifying non-placeholder nodes as inputs.

    The general strategy is to initialize all inputs with proxies as we
    encounter them, and trace through the graph, only keeping values which take
    in valid proxies. Then, all dead code is eliminated.
    """
    new_graph = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    # For control_deps nodes with mixed valid/invalid args, we create a new
    # control_deps with only the valid deps.  This dict maps the original
    # control_deps node to a {old_getitem_idx: new_getitem_idx} remapping so
    # downstream getitem nodes can be rewritten to the correct indices.
    _control_deps_idx_remap: dict[fx.Node, dict[int, int]] = {}
    # For forward sync control_deps eliminated during backward extraction,
    # maps the control_deps node to {getitem_idx: joint_graph_dep_node}.
    # Getitems resolve directly to env[dep_node], bypassing the control_deps.
    _control_deps_see_through: dict[fx.Node, dict[int, fx.Node]] = {}

    # Add new placeholder nodes in the order specified by the inputs
    for node in inputs:
        new_node = new_graph.placeholder(node.name)
        # Can't use node_copy here as we may be turning previous call_function into placeholders
        new_node.meta = node.meta
        # pyrefly: ignore [unsupported-operation]
        env[node] = new_node

    for node in joint_graph.nodes:
        if node in env:
            # Node must be one of our inputs. (Any member of env which wasn't an
            # input to start must have been created by this loop and won't be in
            # joint_graph.nodes).
            continue

        if not ignore_must_be_in_fw_bw:
            if _must_be_in_backward(node) and subgraph != "backward":
                env[node] = InvalidNode  # type: ignore[assignment]
                continue

            if _must_be_in_forward(node) and subgraph != "forward":
                env[node] = InvalidNode  # type: ignore[assignment]
                continue

        if node.op == "placeholder":
            env[node] = InvalidNode  # type: ignore[assignment]
        elif node.op == "call_function":
            if (
                node.target is operator.getitem
                and node.args[0] in _control_deps_see_through
            ):
                dep_map = _control_deps_see_through[node.args[0]]
                idx = node.args[1]
                if idx in dep_map:
                    env[node] = env[dep_map[idx]]
                else:
                    env[node] = InvalidNode  # type: ignore[assignment]
                continue
            if (
                node.target is operator.getitem
                and node.args[0] in _control_deps_idx_remap
            ):
                idx_map = _control_deps_idx_remap[node.args[0]]
                idx = node.args[1]
                if idx in idx_map:
                    new_idx = idx_map[idx]
                    new_getitem = new_graph.create_node(
                        "call_function",
                        operator.getitem,
                        args=(env[node.args[0]], new_idx),
                        name=node.name,
                    )
                    new_getitem.meta = node.meta
                    env[node] = new_getitem
                else:
                    env[node] = InvalidNode  # type: ignore[assignment]
                continue

            if any(isinstance(env[x], InvalidNodeBase) for x in node.all_input_nodes):
                if node.target is control_deps_hop:
                    # During backward extraction, eliminate forward sync
                    # control_deps entirely -- their subgraphs reference
                    # forward-only runtime state (streams/events) that is
                    # dead at backward time.  Getitems are resolved directly
                    # to the underlying deps via _control_deps_see_through.
                    if (
                        subgraph == "backward"
                        and not (
                            _has_tag_is_backward(node)
                            or _has_tag_must_be_in_backward(node)
                        )
                        and _control_deps_has_sync_op(node)
                    ):
                        _control_deps_see_through[node] = _build_see_through_map(node)
                        env[node] = InvalidNode  # type: ignore[assignment]
                        continue
                    new_cd_node = _rebuild_control_deps_for_extract(
                        node, env, new_graph
                    )
                    if new_cd_node is not None:
                        env[node] = new_cd_node[0]
                        _control_deps_idx_remap[node] = new_cd_node[1]
                        continue
                env[node] = InvalidNode  # type: ignore[assignment]
                continue
            # During backward extraction, eliminate forward sync control_deps
            # entirely.  See above for rationale.
            if (
                node.target is control_deps_hop
                and subgraph == "backward"
                and not (
                    _has_tag_is_backward(node) or _has_tag_must_be_in_backward(node)
                )
                and _control_deps_has_sync_op(node)
            ):
                _control_deps_see_through[node] = _build_see_through_map(node)
                env[node] = InvalidNode  # type: ignore[assignment]
                continue
            # pyrefly: ignore [unsupported-operation, bad-argument-type]
            env[node] = new_graph.node_copy(node, lambda x: env[x])
        elif node.op == "get_attr":
            # pyrefly: ignore [unsupported-operation, bad-argument-type]
            env[node] = new_graph.node_copy(node, lambda x: env[x])
        elif node.op == "output":
            pass
    output_values = []
    for x, x_desc in zip(outputs, outputs_descs):
        if isinstance(x, fx.Node):
            if x not in env:
                raise RuntimeError(f"Node {x} couldn't be found in env")
            if isinstance(env[x], InvalidNodeBase):
                # For forward outputs that are invalid (depend on backward), try
                # to find a valid replacement.
                replacement = None
                # For copy_ nodes that are backward-only, use the destination
                # (first arg) which is the original input.
                if (
                    x.target is torch.ops.aten.copy_.default
                    and _must_be_in_backward(x)
                    and len(x.args) >= 1
                    and isinstance(x.args[0], fx.Node)
                    and x.args[0] in env
                    and not isinstance(env[x.args[0]], InvalidNodeBase)
                ):
                    replacement = env[x.args[0]]
                # For view/reshape outputs that trace back to a getitem of a
                # higher-order op that mutates an input, find that input.
                # This handles custom_function_view outputs from triton kernels.
                if replacement is None:
                    replacement = _find_input_for_invalid_output(x, env)
                if replacement is not None:
                    output_values.append(replacement)
                    continue
                raise AssertionError(f"Node {x} was invalid, but is output")
            output_values.append(env[x])
        else:
            output_values.append(x)
    out = new_graph.output(tuple(output_values))
    out.meta["desc"] = outputs_descs
    # Snapshot stack traces on the output node before passes run,
    # as later passes may strip stack_trace from individual nodes.
    out.meta["output_stack_traces"] = [
        v.meta.get("stack_trace") if isinstance(v, fx.Node) else None
        for v in output_values
    ]

    new_graph.eliminate_dead_code()
    new_graph.lint()
    return new_graph


def is_non_builtin_to_include(node: fx.Node) -> bool:
    return config.is_non_builtin_to_include and (
        (isinstance(node.target, torch._ops.OpOverload) and not is_builtin(node.target))
        or is_user_kernel_functional_hop(node.target)
    )


def _is_backward_state(node: fx.Node) -> bool:
    return node.op == "placeholder" and isinstance(node.meta.get("val"), BackwardState)


def _has_tag_is_backward(node: fx.Node) -> bool:
    return node.meta.get("partitioner_tag", None) == "is_backward"


def _has_tag_is_forward(node: fx.Node) -> bool:
    return node.meta.get("partitioner_tag", None) == "is_forward"


def _has_tag_must_be_in_forward(node: fx.Node) -> bool:
    return node.meta.get("partitioner_tag", None) == "must_be_in_forward"


def _has_tag_must_be_in_backward(node: fx.Node) -> bool:
    return node.meta.get("partitioner_tag", None) == "must_be_in_backward"


def _must_be_in_forward(node: fx.Node) -> bool:
    if _has_tag_must_be_in_forward(node):
        return True

    is_mutable = (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target._schema.is_mutable
    )
    return (
        not _has_tag_is_backward(node)
        and not _has_tag_must_be_in_backward(node)
        and is_mutable
    )


def _must_be_in_backward(node: fx.Node) -> bool:
    if _has_tag_must_be_in_backward(node):
        return True
    is_mutable = (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target._schema.is_mutable
    )
    return _has_tag_is_backward(node) and is_mutable


def _iter_input_exprs_without_replacements(val: Any) -> Iterator[sympy.Basic]:
    # Keep this traversal in sync with symbolic_shapes._iterate_exprs.
    if isinstance(val, py_sym_types):
        if is_symbolic(val):
            yield _get_placeholder_expr(val.node)
    elif isinstance(val, SymNode):
        yield _get_placeholder_expr(val)
    elif isinstance(val, sympy.Basic):
        yield val
    elif isinstance(val, (int, float, bool, str)):
        pass
    elif isinstance(val, (tuple, list)):
        for s in val:
            yield from _iter_input_exprs_without_replacements(s)
    elif isinstance(val, dict):
        for s in itertools.chain(val.keys(), val.values()):
            yield from _iter_input_exprs_without_replacements(s)
    elif is_sparse_any(val):
        yield from _iter_input_exprs_without_replacements(val.size())
    elif isinstance(val, torch.Tensor):
        yield from _iter_input_exprs_without_replacements(val.size())
        yield from _iter_input_exprs_without_replacements(val.stride())
        yield from _iter_input_exprs_without_replacements(val.storage_offset())
    elif val is None:
        pass
    elif isinstance(val, torch.Generator) or is_opaque_value(val):
        pass
    elif isinstance(val, FakeScriptObject):
        pass
    else:
        raise AssertionError(f"cannot extract sympy expressions from {val} {type(val)}")


def _free_symbols_without_replacements(val: Any) -> OrderedSet[sympy.Symbol]:
    symbols: OrderedSet[sympy.Symbol] = OrderedSet()
    for expr in _iter_input_exprs_without_replacements(val):
        symbols.update(expr.free_symbols)
    return symbols


def _extract_fwd_bwd_outputs(
    joint_module: fx.GraphModule, *, num_fwd_outputs: int
) -> tuple[list[fx.Node], list[fx.Node], list[AOTOutput], list[AOTOutput]]:
    outputs = pytree.arg_tree_leaves(
        *(node.args for node in joint_module.graph.find_nodes(op="output"))
    )
    outputs_descs = pytree.arg_tree_leaves(
        next(iter(joint_module.graph.find_nodes(op="output"))).meta.get(
            "desc", [None] * len(outputs)
        )
    )
    fwd_outputs = outputs[:num_fwd_outputs]
    bwd_outputs = outputs[num_fwd_outputs:]
    fwd_outputs_descs = outputs_descs[:num_fwd_outputs]
    bwd_outputs_descs = outputs_descs[num_fwd_outputs:]
    return fwd_outputs, bwd_outputs, fwd_outputs_descs, bwd_outputs_descs


def _remove_by_name(saved_values: list[fx.Node], name: str) -> None:
    for saved_value in saved_values:
        if saved_value.name == name:
            saved_values.remove(saved_value)
            break


def _find_saved_tensors_vc_fw_insert_idx(
    fw_outputs: Sequence[fx.Node],
    num_fwd_outputs: int,
) -> int:
    # Forward outputs place saved activations as:
    #   [...fwd_outputs, saved_tensors_vc, saved_tensors_no_vc, saved_opaque, saved_symints]
    # (matching ViewAndMutationMeta.tensors_saved_for_backwards_with_vc_check_slice).
    # Scan backward from the tail to the end of saved_tensors_vc, never crossing num_fwd_outputs.
    idx = len(fw_outputs)
    while idx > num_fwd_outputs:
        node = fw_outputs[idx - 1]
        if (
            (isinstance(node, fx.Node) and is_sym_node(node))
            or is_opaque_node(node)
            or (
                isinstance(node, fx.Node)
                and node.meta.get("saved_tensor_with_no_vc_check", False)
            )
        ):
            idx -= 1
        else:
            break
    return idx


def _find_saved_tensors_vc_bw_insert_before(
    bw_placeholders: Sequence[fx.Node],
) -> fx.Node | None:
    # Backward inputs place saved activations as:
    #   [saved_symints, saved_tensors_vc, saved_tensors_no_vc, saved_opaque, tangents, ...]
    # Return the first placeholder after saved_tensors_vc so extra saved tensors stay
    # before no_vc, opaque, trailing symints, tangents, seed/offset, BackwardState, and RNG inputs.
    seen_non_sym = False
    for node in bw_placeholders:
        if not seen_non_sym and is_sym_node(node):
            continue
        seen_non_sym = True
        if (
            node.meta.get("saved_tensor_with_no_vc_check", False)
            or is_opaque_node(node)
            or is_sym_node(node)
            or _is_tangent(node)
            or _is_bwd_seed_offset(node)
            or _is_backward_state(node)
            or isinstance(node.meta.get("val"), torch.Generator)
        ):
            return node
    return None


def _splice_saved_vc_output_meta(
    output_node: fx.Node,
    prev_len: int,
    insert_idx: int,
    num_added: int,
) -> None:
    # Keep output desc / output_stack_traces in sync when inserting extra saved
    # tensors into saved_tensors_vc; popping desc would disable Inductor's
    # _has_saved_lowp_output_use precision emulation on other saved activations.
    if num_added <= 0:
        return
    old_desc = output_node.meta.get("desc")
    if isinstance(old_desc, list) and len(old_desc) == prev_len:
        next_idx = sum(
            isinstance(
                d, (SavedForBackwardsAOTOutput, SavedForBackwardsNoVcCheckAOTOutput)
            )
            for d in old_desc
        )
        new_descs = [SavedForBackwardsAOTOutput(next_idx + i) for i in range(num_added)]
        output_node.meta["desc"] = (
            old_desc[:insert_idx] + new_descs + old_desc[insert_idx:]
        )
    else:
        output_node.meta.pop("desc", None)

    old_traces = output_node.meta.get("output_stack_traces")
    if isinstance(old_traces, list) and len(old_traces) == prev_len:
        output_node.meta["output_stack_traces"] = (
            old_traces[:insert_idx] + [None] * num_added + old_traces[insert_idx:]
        )
    else:
        output_node.meta.pop("output_stack_traces", None)


def calculate_quantization_scaling(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    max: float = 57344.0,
    min: float = 1e-12,
    position: int = 0,
    *,
    insert_after: torch.fx.Node | None = None,
) -> torch.fx.Node:
    with graph.inserting_after(insert_after or node):
        abs_node = graph.call_function(
            torch.ops.aten.abs.default,
            args=(node,),
        )
        abs_node.meta["val"] = torch.ops.aten.abs.default(node.meta["val"])
        abs_node.meta["tensor_meta"] = extract_tensor_metadata(abs_node.meta["val"])
    with graph.inserting_after(abs_node):
        amax_node = graph.call_function(
            torch.ops.aten.amax.default,
            args=(abs_node, [-1], True),
        )
        amax_node.meta["val"] = torch.ops.aten.amax.default(
            abs_node.meta["val"], [-1], True
        )
        amax_node.meta["tensor_meta"] = extract_tensor_metadata(amax_node.meta["val"])
    with graph.inserting_after(amax_node):
        amax_64_node = graph.call_function(
            torch.ops.prims.convert_element_type.default,
            args=(amax_node, torch.float64),
        )
        amax_64_node.meta["val"] = torch.ops.prims.convert_element_type.default(
            amax_node.meta["val"], torch.float64
        )
        amax_64_node.meta["tensor_meta"] = extract_tensor_metadata(
            amax_64_node.meta["val"]
        )
    with graph.inserting_after(amax_64_node):
        clamp_min_node = graph.call_function(
            torch.ops.aten.clamp_min.default,
            args=(amax_64_node, min),
        )
        clamp_min_node.meta["val"] = torch.ops.aten.clamp_min.default(
            amax_64_node.meta["val"], min
        )
        clamp_min_node.meta["tensor_meta"] = extract_tensor_metadata(
            clamp_min_node.meta["val"]
        )
    with graph.inserting_after(clamp_min_node):
        reciprocal_node = graph.call_function(
            torch.ops.aten.reciprocal.default,
            args=(clamp_min_node,),
        )
        reciprocal_node.meta["val"] = torch.ops.aten.reciprocal.default(
            clamp_min_node.meta["val"]
        )
        reciprocal_node.meta["tensor_meta"] = extract_tensor_metadata(
            reciprocal_node.meta["val"]
        )
    with graph.inserting_after(reciprocal_node):
        mul_node = graph.call_function(
            torch.ops.aten.mul.Tensor,
            args=(reciprocal_node, max),
        )
        mul_node.meta["val"] = torch.ops.aten.mul.Tensor(
            reciprocal_node.meta["val"], max
        )
        mul_node.meta["tensor_meta"] = extract_tensor_metadata(mul_node.meta["val"])
    with graph.inserting_after(mul_node):
        scale_node = graph.call_function(
            torch.ops.prims.convert_element_type.default,
            args=(mul_node, torch.float32),
            name=f"fp8_scale_pos_{position}_{node.name}",
        )
        scale_node.meta["val"] = torch.ops.prims.convert_element_type.default(
            mul_node.meta["val"], torch.float32
        )
        scale_node.meta["tensor_meta"] = extract_tensor_metadata(scale_node.meta["val"])
    return scale_node


def perform_quantization(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    scale_node: torch.fx.Node,
    quant_type: torch.dtype,
    clamp_min: float,
    clamp_max: float,
    position: int,
) -> torch.fx.Node:
    with graph.inserting_after(scale_node):
        target_node_32 = graph.call_function(
            torch.ops.prims.convert_element_type.default,
            args=(node, torch.float32),
        )
        target_node_32.meta["val"] = torch.ops.prims.convert_element_type.default(
            node.meta["val"], torch.float32
        )
        target_node_32.meta["tensor_meta"] = extract_tensor_metadata(
            target_node_32.meta["val"]
        )
    with graph.inserting_after(target_node_32):
        scaled_target_node = graph.call_function(
            torch.ops.aten.mul.Tensor,
            args=(target_node_32, scale_node),
        )
        scaled_target_node.meta["val"] = torch.ops.aten.mul.Tensor(
            target_node_32.meta["val"], scale_node.meta["val"]
        )
        scaled_target_node.meta["tensor_meta"] = extract_tensor_metadata(
            scaled_target_node.meta["val"]
        )
    with graph.inserting_after(scaled_target_node):
        clamp_min_scaled_node = graph.call_function(
            torch.ops.aten.clamp_min.default,
            args=(scaled_target_node, clamp_min),
        )
        clamp_min_scaled_node.meta["val"] = torch.ops.aten.clamp_min.default(
            scaled_target_node.meta["val"], clamp_min
        )
        clamp_min_scaled_node.meta["tensor_meta"] = extract_tensor_metadata(
            clamp_min_scaled_node.meta["val"]
        )
    with graph.inserting_after(clamp_min_scaled_node):
        clamp_max_scaled_node = graph.call_function(
            torch.ops.aten.clamp_max.default,
            args=(clamp_min_scaled_node, clamp_max),
        )
        clamp_max_scaled_node.meta["val"] = torch.ops.aten.clamp_max.default(
            clamp_min_scaled_node.meta["val"], clamp_max
        )
        clamp_max_scaled_node.meta["tensor_meta"] = extract_tensor_metadata(
            clamp_max_scaled_node.meta["val"]
        )
    with graph.inserting_after(clamp_max_scaled_node):
        quant_activation_node = graph.call_function(
            torch.ops.prims.convert_element_type.default,
            args=(clamp_max_scaled_node, quant_type),
            name=f"fp8_quant_pos_{position}_{node.name}",
        )
        quant_activation_node.meta["val"] = (
            torch.ops.prims.convert_element_type.default(
                clamp_max_scaled_node.meta["val"], quant_type
            )
        )
        quant_activation_node.meta["tensor_meta"] = extract_tensor_metadata(
            quant_activation_node.meta["val"]
        )
    return quant_activation_node


def calculate_tensor_size(tensor: torch.Tensor) -> float:
    """
    Calculate the size of a PyTorch tensor in megabytes (MB).

    Args:
        tensor (torch.Tensor): Input tensor

    Returns:
        float: Memory size in MB
    """
    # Get number of elements and size per element
    num_elements = tensor.numel()
    element_size = tensor.element_size()

    return (num_elements * element_size) / (1024 * 1024)


def get_allowed_dtypes() -> list[torch.dtype]:
    allowed_dtypes = torch._inductor.config.post_grad_fusion_options[
        "activation_quantization_aten_pass"
    ].get("allowed_dtypes", "torch.bfloat16")
    allowed_dtypes = [
        getattr(torch, dtype.split(".")[-1]) for dtype in allowed_dtypes.split(";")
    ]
    return allowed_dtypes


def should_quantize(node: torch.fx.Node) -> bool:
    allowed_dtypes = get_allowed_dtypes()
    if not is_node_meta_valid(node) or node.meta["val"].dtype not in allowed_dtypes:
        return False
    size_threshold = torch._inductor.config.post_grad_fusion_options[
        "activation_quantization_aten_pass"
    ].get("size_in_mb", 100)
    # calculate the size of the node
    size_in_mb = calculate_tensor_size(node.meta["val"])
    if not torch._inductor.config.post_grad_fusion_options[
        "activation_quantization_aten_pass"
    ].get("skip_dynamo_guards", False):
        return size_in_mb >= size_threshold
    else:
        # case 1: we always quantize tensors with dynamic shapes
        if torch._inductor.config.post_grad_fusion_options[
            "activation_quantization_aten_pass"
        ].get("quantize_dynamic_shape", False):
            return statically_known_true(
                size_in_mb >= size_threshold
            ) or not statically_known_false(size_in_mb >= size_threshold)
        else:
            # case 2: we always not quantize tensors with dynamic shapes
            return statically_known_true(size_in_mb >= size_threshold)


def get_quant_type() -> torch.dtype:
    quant_type = torch._inductor.config.post_grad_fusion_options[
        "activation_quantization_aten_pass"
    ].get("quant_type", "torch.float8_e5m2")

    return getattr(torch, quant_type.split(".")[-1])


def calculate_range(dtype: torch.dtype) -> tuple[float, float]:
    """
    Calculate the range of values for a given torch.dtype.
    Args:
        dtype (torch.dtype): The input dtype.
    Returns:
        tuple: A tuple containing the minimum and maximum values.
    """
    info = torch.finfo(dtype)
    return info.min, info.max


def quantize_activation_fw(graph: torch.fx.Graph, num_fwd_outputs: int = 0) -> None:
    output = graph.find_nodes(op="output")[0]
    fwd_outputs = output.args[0]
    quant_type = get_quant_type()
    clamp_min, clamp_max = calculate_range(quant_type)
    position_to_quant = dict()
    placeholders = list(graph.find_nodes(op="placeholder"))
    last_placeholder = placeholders[-1] if placeholders else None
    tensor_scale_nodes: list[fx.Node] = []
    for position, node in enumerate(fwd_outputs):
        # Don't quantize user-visible forward outputs. A tensor may appear as
        # both a user output and a saved-for-backward activation (same FX node
        # at two positions). Quantizing the user output position would:
        # 1. Return fp8 to the user instead of the original precision
        # 2. Create duplicate fp8_quant/fp8_scale backward placeholders that
        #    shift the stride mapping in _aot_stage2b_bw_compile (T264303372)
        if position < num_fwd_outputs:
            continue
        # check if the activation node is the node saved for quantization
        if node.meta.get("saved_for_quantization", False):
            insert_after = (
                last_placeholder
                if node.op == "placeholder" and last_placeholder is not None
                else node
            )
            # case: use scaling
            if torch._inductor.config.post_grad_fusion_options[
                "activation_quantization_aten_pass"
            ].get("use_scaling", True):
                # calculating the scale
                scale_node = calculate_quantization_scaling(
                    graph, node, clamp_max, 1e-12, position, insert_after=insert_after
                )

                # converting to fp8
                quant_node = perform_quantization(
                    graph, node, scale_node, quant_type, clamp_min, clamp_max, position
                )
                tensor_scale_nodes.append(scale_node)
            else:
                # case: do not use scaling
                with graph.inserting_after(insert_after):
                    quant_node = graph.call_function(
                        torch.ops.prims.convert_element_type.default,
                        args=(node, quant_type),
                        name=f"fp8_quant_pos_{position}_{node.name}",
                    )
                    quant_node.meta["val"] = (
                        torch.ops.prims.convert_element_type.default(
                            node.meta["val"], quant_type
                        )
                    )
                    quant_node.meta["tensor_meta"] = extract_tensor_metadata(
                        quant_node.meta["val"]
                    )

            position_to_quant[position] = quant_node

    # Use position-based lookup for building output
    # only update the return node args, and remain all other users unchanged
    output_updated_args = [
        position_to_quant.get(i, node) for i, node in enumerate(fwd_outputs)
    ]
    idx = _find_saved_tensors_vc_fw_insert_idx(output_updated_args, num_fwd_outputs)
    if tensor_scale_nodes:
        prev_len = len(output_updated_args)
        output_updated_args = (
            output_updated_args[:idx] + tensor_scale_nodes + output_updated_args[idx:]
        )
        _splice_saved_vc_output_meta(output, prev_len, idx, len(tensor_scale_nodes))

    output.update_arg(0, tuple(output_updated_args))
    counters["inductor"]["activation_quantization_fwd_aten_pass"] += 1


def quantize_activation_bw(graph: torch.fx.Graph) -> None:
    bw_inputs = [node for node in graph.nodes if node.op == "placeholder"]
    if not bw_inputs:
        counters["inductor"]["activation_quantization_bwd_aten_pass"] += 1
        return
    insert_after = bw_inputs[-1]
    for node in bw_inputs:
        if node.meta.get("saved_for_quantization", False):
            activation_node = None
            node.meta.pop("saved_for_quantization")
            dequant_type = node.meta.pop("dequant_type")
            # dequantize the node
            if torch._inductor.config.post_grad_fusion_options[
                "activation_quantization_aten_pass"
            ].get("use_scaling", False):
                # case: use scaling
                # find corresponding scale node
                scale_name = "fp8_scale_" + node.name.replace("fp8_quant_", "")
                scale_node = next(
                    bwd_input for bwd_input in bw_inputs if bwd_input.name == scale_name
                )
                with graph.inserting_after(insert_after):
                    activation_node = graph.call_function(
                        torch.ops.prims.convert_element_type.default,
                        args=(node, dequant_type),
                    )
                    activation_node.meta["val"] = (
                        torch.ops.prims.convert_element_type.default(
                            node.meta["val"], dequant_type
                        )
                    )
                    activation_node.meta["tensor_meta"] = extract_tensor_metadata(
                        activation_node.meta["val"]
                    )
                with graph.inserting_after(activation_node):
                    divided_target_node_32 = graph.call_function(
                        torch.ops.aten.div.Tensor,
                        args=(activation_node, scale_node),
                    )
                    divided_target_node_32.meta["val"] = torch.ops.aten.div.Tensor(
                        activation_node.meta["val"], scale_node.meta["val"]
                    )
                    divided_target_node_32.meta["tensor_meta"] = (
                        extract_tensor_metadata(divided_target_node_32.meta["val"])
                    )
                with graph.inserting_after(divided_target_node_32):
                    dequant_node = graph.call_function(
                        torch.ops.prims.convert_element_type.default,
                        args=(divided_target_node_32, dequant_type),
                    )
                    dequant_node.meta["val"] = (
                        torch.ops.prims.convert_element_type.default(
                            divided_target_node_32.meta["val"], dequant_type
                        )
                    )
                    dequant_node.meta["tensor_meta"] = extract_tensor_metadata(
                        dequant_node.meta["val"]
                    )
            else:
                with graph.inserting_after(insert_after):
                    dequant_node = graph.call_function(
                        torch.ops.prims.convert_element_type.default,
                        args=(node, dequant_type),
                        name="dequant_" + str(node.name),
                    )
                    dequant_node.meta["val"] = (
                        torch.ops.prims.convert_element_type.default(
                            node.meta["val"], dequant_type
                        )
                    )
                    dequant_node.meta["tensor_meta"] = extract_tensor_metadata(
                        dequant_node.meta["val"]
                    )
            insert_after = dequant_node
            # find the users of the node and replace them with the new node except the dequant_node
            for user in list(node.users.keys()):
                if user != dequant_node and user != activation_node:
                    user.replace_input_with(node, dequant_node)

    counters["inductor"]["activation_quantization_bwd_aten_pass"] += 1


def perform_fp8_activation_quantization(
    fwd_module: fx.GraphModule,
    bwd_module: fx.GraphModule,
    bwd_module_inputs: dict[str, fx.Node],
    num_fwd_outputs: int = 0,
) -> None:
    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "before_activation_quantization_fwd_aten_pass",
            "encoding": "string",
        },
        payload_fn=lambda: fwd_module.print_readable(
            print_output=False, include_stride=True, include_device=True
        ),
    )

    prev_num_fwd_outputs = len(fwd_module.graph.find_nodes(op="output")[0].args[0])
    quantize_activation_fw(fwd_module.graph, num_fwd_outputs)
    num_added_scales = (
        len(fwd_module.graph.find_nodes(op="output")[0].args[0]) - prev_num_fwd_outputs
    )
    if (
        num_added_scales > 0
        and (saved_counts := fwd_module.meta.get(PARTITIONER_SAVED_COUNTS_META_KEY))
        is not None
    ):
        num_vc, num_no_vc, num_opaque, num_symints = saved_counts
        fwd_module.meta[PARTITIONER_SAVED_COUNTS_META_KEY] = (
            num_vc + num_added_scales,
            num_no_vc,
            num_opaque,
            num_symints,
        )

    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "after_activation_quantization_fwd_aten_pass",
            "encoding": "string",
        },
        payload_fn=lambda: fwd_module.print_readable(
            print_output=False, include_stride=True, include_device=True
        ),
    )

    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "before_activation_quantization_bwd_aten_pass",
            "encoding": "string",
        },
        payload_fn=lambda: bwd_module.print_readable(
            print_output=False, include_stride=True, include_device=True
        ),
    )

    quant_fwd_module_outputs = fwd_module.graph.find_nodes(op="output")[0].args[0]
    # update the corresponding bwd_inputs due to the fwd_outputs quantization
    for fwd_node in quant_fwd_module_outputs:
        if "fp8_quant_" in fwd_node.name:
            bwd_input = bwd_module_inputs[
                re.sub(r"^fp8_quant_pos_\d+_", "", fwd_node.name)
            ]
            with bwd_module.graph.inserting_after(bwd_input):
                quant_bwd_input = bwd_module.graph.placeholder(name=fwd_node.name)
            dequant_type = bwd_input.meta["dequant_type"]
            quant_bwd_input.meta.update(fwd_node.meta)
            quant_bwd_input.meta["saved_for_quantization"] = True
            quant_bwd_input.meta["dequant_type"] = dequant_type
            bwd_input.replace_all_uses_with(quant_bwd_input)
            bwd_module.graph.erase_node(bwd_input)
    # update the bwd_inputs if quantization with scaling is used
    if torch._inductor.config.post_grad_fusion_options[
        "activation_quantization_aten_pass"
    ].get("use_scaling", True):
        quant_bwd_module_inputs = list(bwd_module.graph.find_nodes(op="placeholder"))
        insert_before_node = _find_saved_tensors_vc_bw_insert_before(
            quant_bwd_module_inputs
        )
        insert_target = (
            insert_before_node
            if insert_before_node is not None
            else quant_bwd_module_inputs[-1].next
        )

        scaled_fwd_module_outputs = fwd_module.graph.find_nodes(op="output")[0].args[0]
        for fwd_node in scaled_fwd_module_outputs:
            if "fp8_scale_" in fwd_node.name:
                # fwd node is a scale node
                with bwd_module.graph.inserting_before(insert_target):
                    scale_bwd_input = bwd_module.graph.placeholder(name=fwd_node.name)
                scale_bwd_input.meta.update(fwd_node.meta)

    quantize_activation_bw(bwd_module.graph)

    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "after_activation_quantization_bwd_aten_pass",
            "encoding": "string",
        },
        payload_fn=lambda: bwd_module.print_readable(
            print_output=False, include_stride=True, include_device=True
        ),
    )


def enable_activation_quantization(
    saved_values: list[fx.Node],
    fwd_module: fx.GraphModule,
    bwd_module: fx.GraphModule,
    static_lifetime_input_nodes: OrderedSet[fx.Node] | None = None,
    num_fwd_outputs: int = 0,
) -> None:
    static_input_names: list[str] = (
        [node.name for node in static_lifetime_input_nodes]
        if static_lifetime_input_nodes
        else []
    )
    saved_values_names = {node.name: node for node in saved_values}
    if torch._inductor.config.post_grad_fusion_options[
        "activation_quantization_aten_pass"
    ].get("exclude_primals", False):
        saved_values_names = {
            node.name: node for node in saved_values if "primals" not in node.name
        }
    fwd_module_outputs = fwd_module.graph.find_nodes(op="output")[0].args[0]
    bwd_module_inputs = {
        node.name: node for node in bwd_module.graph.find_nodes(op="placeholder")
    }
    should_perform_fp8_quant = False
    for node in fwd_module_outputs:
        if node.name in saved_values_names and should_quantize(node):
            if node.name in static_input_names:
                log.debug("Skipping quantization of static input %s: ", node.name)
                continue
            if node.meta.get("saved_tensor_with_no_vc_check", False) or (
                bwd_module_inputs[node.name].meta.get(
                    "saved_tensor_with_no_vc_check", False
                )
            ):
                log.debug(
                    "Skipping quantization of no-vc-check activation %s: ", node.name
                )
                continue
            node.meta["saved_for_quantization"] = True
            node.meta["dequant_type"] = node.meta["val"].dtype
            # some of the fwd outputs and bwd inputs do not share the same object
            bwd_module_inputs[node.name].meta["saved_for_quantization"] = True
            bwd_module_inputs[node.name].meta["dequant_type"] = node.meta["val"].dtype
            should_perform_fp8_quant = True

    if should_perform_fp8_quant:
        perform_fp8_activation_quantization(
            fwd_module, bwd_module, bwd_module_inputs, num_fwd_outputs
        )


def _extract_fwd_bwd_modules(
    joint_module: fx.GraphModule,
    saved_values: list[fx.Node],
    saved_sym_nodes: list[fx.Node],
    saved_opaque_nodes: list[fx.Node] | None = None,
    *,
    num_fwd_outputs: int,
    static_lifetime_input_nodes: OrderedSet[fx.Node] | None = None,
    ignore_must_be_in_fw_bw: bool = False,
    omit_aot_autograd_runtime: bool = False,
) -> tuple[fx.GraphModule, fx.GraphModule]:
    """Extract forward and backward graph modules from a joint graph.

    Args:
        ignore_must_be_in_fw_bw: When True, disables forward/backward placement
            enforcement in _extract_graph_with_inputs_outputs. Needed when the
            joint_module is not an original fwd+bwd joint graph (e.g. a backward
            graph being re-partitioned for dI/dW splitting).
        omit_aot_autograd_runtime: When True, skips postprocessing that is
            only needed when the resulting modules will be wrapped in a custom
            autograd.Function (the AOTAutograd path). This includes: tangent input
            handling, version-counter check sorting of saved tensors, opaque object
            (FakeScriptObject) separation, and fp8 activation quantization. Set this
            to True when the fwd/bwd modules will be executed directly without autograd.
    """
    fwd_outputs, bwd_outputs, fwd_outputs_descs, bwd_outputs_descs = (
        _extract_fwd_bwd_outputs(joint_module, num_fwd_outputs=num_fwd_outputs)
    )
    placeholders = joint_module.graph.find_nodes(op="placeholder")
    primal_inputs = [*filter(_is_primal, placeholders)]
    # Stamp is_static_input on primal placeholders for the backward
    # compiler; see Note: [static_input_idxs semantics] in
    # torch/_inductor/compile_fx.py. This must happen here, while primals
    # are still in joint-graph input order, because staticness is tracked
    # positionally: static_lifetime_input_indices are positions among the
    # joint graph's primal placeholders, effect tokens included, and the
    # backward graph's input ordering destroys that correspondence. The meta
    # dict is shared by reference with the extracted fwd/bwd placeholder nodes
    # (_extract_graph_with_inputs_outputs), so the stamp is visible on
    # bw_module's placeholders regardless of how saving reorders them.
    #
    # TODO: staticness arguably belongs on the AOTInput descriptors
    # (meta["desc"]); today those cannot express it (the dynamo frontend
    # emits PlainAOTInput even for lifted params, and mark_static_address
    # lives on the tensor object), so we use a dedicated meta key.
    if static_lifetime_input_nodes is not None:
        for node in primal_inputs:
            node.meta["is_static_input"] = node in static_lifetime_input_nodes
    tangent_inputs = (
        [] if omit_aot_autograd_runtime else [*filter(_is_tangent, placeholders)]
    )
    fwd_seed_offset_inputs = [*filter(_is_fwd_seed_offset, placeholders)]
    bwd_seed_offset_inputs = [*filter(_is_bwd_seed_offset, placeholders)]
    backward_state_inputs = [*filter(_is_backward_state, placeholders)]

    if saved_opaque_nodes is None:
        saved_opaque_nodes = []

    candidate_bwd_inputs = (
        saved_sym_nodes
        + saved_opaque_nodes
        + saved_values
        + tangent_inputs
        + bwd_seed_offset_inputs
    )
    bwd_graph = _extract_graph_with_inputs_outputs(
        joint_module.graph,
        candidate_bwd_inputs,
        bwd_outputs,
        bwd_outputs_descs,
        "backward",
        ignore_must_be_in_fw_bw=ignore_must_be_in_fw_bw,
    )

    distributed_enabled = torch.distributed.is_available()

    for node in bwd_graph.find_nodes(op="placeholder"):
        # This is to filter out saved values that don't actually end up being used by the backwards pass
        if not node.users:
            _remove_by_name(saved_values, node.name)
            _remove_by_name(saved_sym_nodes, node.name)
            _remove_by_name(saved_opaque_nodes, node.name)
        # wait_tensor is a bit special: if we have a "dead activation" that is not used in the bw,
        # but this dead activation is actually a collective,
        # then the collective will generally by followed by a wait_tensor() call.
        # we need to peek one node further to see if this wait_tensor is dead as well.
        elif distributed_enabled and all(
            n.target
            in (
                torch.ops._c10d_functional.wait_tensor.default,
                torch.ops._c10d_functional.wait_tensors.default,
            )
            and len(n.users) == 0
            for n in node.users
        ):
            _remove_by_name(saved_values, node.name)
            _remove_by_name(saved_sym_nodes, node.name)
            _remove_by_name(saved_opaque_nodes, node.name)
        elif _is_backward_state(node):
            # BackwardState is saved directly
            _remove_by_name(saved_values, node.name)
            if not backward_state_inputs:
                raise AssertionError("backward_state_inputs must not be empty")

    # Now that we have the finalized list of saved values, we need to ensure
    # we propagate all symbols which are referenced by backwards inputs.
    # These are not directly used in the graph but are required for downstream
    # sizevar assignment
    saved_symbols: OrderedSet[sympy.Symbol] = OrderedSet()
    saved_sym_nodes_binding = []
    saved_sym_nodes_derived = []

    # Some symbols may already be bound in the directly saved_sym_nodes,
    # keep track of them so we don't re-bind them
    for node in saved_sym_nodes:
        symbol = is_symbol_binding_fx_node(node)
        if symbol:
            saved_symbols.add(symbol)
            saved_sym_nodes_binding.append(node)
        else:
            saved_sym_nodes_derived.append(node)

    # Now go through all of the prospective backward inputs and track any
    # other symbols we need to bind
    symbol_bindings = find_symbol_binding_fx_nodes(joint_module.graph)
    for node in itertools.chain(saved_sym_nodes_derived, saved_values, tangent_inputs):
        if "val" not in node.meta:
            continue
        # Bind both the unreplaced symbols (needed by runtime assertions, which
        # preserve raw placeholder expressions -- see #155468) and the replaced
        # symbols (needed by sizevar codegen and FxGraphCache guards, which use
        # ShapeEnv replacements). Binding only one side can leave the other's
        # symbols undefined in the backward: e.g. an offsets size that is a
        # symbol replaced to `s + 1` leaves the base symbol `s` unbound, which
        # surfaces as a KeyError during backward FxGraphCache guard evaluation.
        new_symbols = (
            _free_symbols_without_replacements(node.meta["val"])
            | free_symbols(node.meta["val"])
        ) - saved_symbols
        # NB: Deterministic order please!
        for s in sorted(new_symbols, key=lambda s: s.name):
            # NB: For well formed graphs, the symbol should always be present,
            # but we also have ways to produce ill-formed graphs, e.g., direct
            # make_fx usages, so don't choke in this case
            if s not in symbol_bindings:
                continue
            saved_sym_nodes_binding.append(symbol_bindings[s])
        saved_symbols |= new_symbols

    # Update saved_sym_nodes that are now reordered to have all bindings at
    # front. This can also be used later on to figure out the position of saved
    # sym nodes in the output of fwd graph.
    saved_sym_nodes.clear()
    saved_sym_nodes.extend(saved_sym_nodes_binding + saved_sym_nodes_derived)

    partitioner_saved_counts: tuple[int, int, int, int] | None = None
    if not omit_aot_autograd_runtime:
        # See Note [Activations with no version counter checks in eager]
        # Sort saved_values so that tensors with saved_tensor_with_no_vc_check=True
        # are at the end. This allows us to have two consecutive slices:
        # 1. tensors_saved_with_vc_check_slice - tensors saved via save_for_backward
        # 2. tensors_saved_with_no_vc_check_slice - tensors stashed on ctx without save_for_backward
        # The sort is stable, so the relative order within each group is preserved.
        #
        # Additionally, separate out opaque objects from tensors.
        # Opaque objects should be placed after tensors in the forward outputs.
        saved_values_with_vc_check = []
        saved_values_no_vc_check = []
        saved_opaque_objects = []
        for node in saved_values:
            # Check if this is an opaque object
            if is_opaque_node(node):
                saved_opaque_objects.append(node)
            elif node.meta.get("saved_tensor_with_no_vc_check", False):
                saved_values_no_vc_check.append(node)
            else:
                saved_values_with_vc_check.append(node)
        saved_values.clear()
        saved_values.extend(saved_values_with_vc_check + saved_values_no_vc_check)
        no_vc_check_start_idx = len(saved_values_with_vc_check)
        partitioner_saved_counts = (
            len(saved_values_with_vc_check),
            len(saved_values_no_vc_check),
            len(saved_opaque_objects) + len(saved_opaque_nodes),
            len(saved_sym_nodes),
        )

        # debug assert: given saved_values where the last k of them are expected to not
        # require VC checks, they should all have node metadata indicating so.
        for i, node in enumerate(saved_values):
            if i >= no_vc_check_start_idx:
                if not node.meta.get("saved_tensor_with_no_vc_check", False):
                    raise AssertionError(
                        f"i={i}, no_vc_check_start_idx={no_vc_check_start_idx}, len(saved_values)={len(saved_values)}"
                    )

        # Now, we re-generate the fwd graph, and the bwd graph if its inputs changed.
        # Convention for saved acts is (tensors_with_vc_check, tensors_no_vc_check, opaque_objects, symints, opaque_nodes)
        fwd_graph = _extract_graph_with_inputs_outputs(
            joint_module.graph,
            primal_inputs + fwd_seed_offset_inputs,
            fwd_outputs
            + saved_values
            + saved_opaque_objects
            + saved_opaque_nodes
            + saved_sym_nodes,
            fwd_outputs_descs
            + [
                SavedForBackwardsNoVcCheckAOTOutput(i)
                if i >= no_vc_check_start_idx and i < len(saved_values)
                else SavedForBackwardsAOTOutput(i)
                for i in range(
                    len(saved_values)
                    + len(saved_opaque_objects)
                    + len(saved_opaque_nodes)
                    + len(saved_sym_nodes)
                )
            ],
            "forward",
            ignore_must_be_in_fw_bw=ignore_must_be_in_fw_bw,
        )
        bwd_inputs = (
            saved_sym_nodes
            + saved_values
            + saved_opaque_objects
            + saved_opaque_nodes
            + tangent_inputs
            + bwd_seed_offset_inputs
            + backward_state_inputs
        )
        # With the same inputs, the graph extracted above is already the result.
        if bwd_inputs != candidate_bwd_inputs:
            bwd_graph = _extract_graph_with_inputs_outputs(
                joint_module.graph,
                bwd_inputs,
                bwd_outputs,
                bwd_outputs_descs,
                "backward",
                ignore_must_be_in_fw_bw=ignore_must_be_in_fw_bw,
            )
    else:
        # Raw fwd/bwd split for direct execution without autograd
        fwd_graph = _extract_graph_with_inputs_outputs(
            joint_module.graph,
            primal_inputs + fwd_seed_offset_inputs,
            fwd_outputs + saved_values + saved_sym_nodes,
            fwd_outputs_descs
            + [
                SavedForBackwardsAOTOutput(i)
                for i in range(len(saved_values) + len(saved_sym_nodes))
            ],
            "forward",
            ignore_must_be_in_fw_bw=ignore_must_be_in_fw_bw,
        )
        bwd_graph = _extract_graph_with_inputs_outputs(
            joint_module.graph,
            saved_values
            + saved_sym_nodes
            + bwd_seed_offset_inputs
            + backward_state_inputs,
            bwd_outputs,
            bwd_outputs_descs,
            "backward",
            ignore_must_be_in_fw_bw=ignore_must_be_in_fw_bw,
        )

    for node in bwd_graph.nodes:
        if node.op in ("call_function", "get_attr"):
            node.meta["autograd_backward"] = True

    fwd_module = fx._lazy_graph_module._make_graph_module(joint_module, fwd_graph)
    bwd_module = fx._lazy_graph_module._make_graph_module(joint_module, bwd_graph)
    if partitioner_saved_counts is not None:
        fwd_module.meta[PARTITIONER_SAVED_COUNTS_META_KEY] = partitioner_saved_counts
    if (
        inductor_config.post_grad_fusion_options.get(
            "activation_quantization_aten_pass", None
        )
        is not None
    ):
        enable_activation_quantization(
            saved_values,
            fwd_module,
            bwd_module,
            static_lifetime_input_nodes,
            num_fwd_outputs,
        )
    return fwd_module, bwd_module


def default_partition(
    joint_module: fx.GraphModule,
    _joint_inputs: Any,
    *,
    num_fwd_outputs: int,
    static_lifetime_input_indices: list[int] | None = None,
    static_lifetime_input_nodes: OrderedSet[fx.Node] | None = None,
) -> tuple[fx.GraphModule, fx.GraphModule]:
    """
    Partitions the :attr:`joint_module` in a manner that closely resembles the
    behavior observed in the original ``.forward()`` and ``.backward()`` of the
    callable, i.e., the resulting forward graph contains those operators that
    are executed in the original ``.forward()`` callable passed to
    :func:`aot_function`.

    The default partitioner collects the operators that are between the forward
    inputs and the forward outputs. This helps in finding the tensors which have
    to be stashed for the backward pass. These stashed tensors become the output
    of the generated forward graph. The remaining operators are then placed in
    the backward graph.

    .. warning::
        This API is experimental and likely to change.

    Args:
        joint_module(fx.GraphModule): The joint forward and backward graph. This
            is the result of AOT Autograd tracing.

    Returns:
        Returns the generated forward and backward Fx graph modules.
    """
    # Respect the original placement of ops rather than rely on dataflow.
    forward_nodes = []
    last_node = None
    for node in joint_module.graph.nodes:
        if _has_tag_is_forward(node) or _is_primal(node) or _is_fwd_seed_offset(node):
            last_node = node
    if last_node is None:
        raise AssertionError("last_node must not be None")
    for node in joint_module.graph.nodes:
        if not _is_tangent(node):
            forward_nodes.append(node)
        if node is last_node:
            break
    forward_node_names = OrderedSet(
        node.name for node in forward_nodes if node.op != "output"
    )
    graph_has_recomputable_ops = has_recomputable_ops(joint_module)
    graph_has_recomputable_rng_ops = has_recomputable_rng_ops(joint_module)
    if graph_has_recomputable_ops:
        if _is_functional_graph(joint_module.graph)[0] is not None:
            # Fall-back to previous behavior to avoid bc-breaking, although can
            # eventually flip the switch to make this a hard error.
            warnings.warn(
                "Trying to unsafely apply AC to a non-functional graph with the "
                "default partitioner. Falling back to min-cut partitioner."
            )
            return min_cut_rematerialization_partition(
                joint_module,
                _joint_inputs,
                num_fwd_outputs=num_fwd_outputs,
                static_lifetime_input_indices=static_lifetime_input_indices,
            )

        joint_module = cleanup_recompute_tags(joint_module, is_default_partition=True)

    if not config.unsafe_allow_optimization_of_collectives:
        force_save_collectives(joint_module)

    force_save_effectful_ops(joint_module)
    force_save_bw_mutation_src(joint_module)
    if not config.unsafe_allow_recompute_of_mutated_input_reads:
        force_save_fw_mutated_input_readers(joint_module)

    if static_lifetime_input_indices is None:
        static_lifetime_input_indices = []
    node_info = classify_nodes(
        joint_module, static_lifetime_input_indices, num_fwd_outputs
    )

    saved_values = []
    saved_sym_nodes = []
    saved_opaque_nodes = []

    distributed_enabled = torch.distributed.is_available()

    def is_tensor(node: fx.Node) -> bool:
        return "tensor_meta" in node.meta or is_fake_tensor(node.meta.get("val"))

    def is_impure(node: fx.Node) -> bool:
        # wait tensor is an "impure" op according to DCE's definition of impure
        # (see is_impure in torch/fx/node.py), but it survives past
        # functionalization and can be safely dup'd and reordered under the
        # assumption SPMD.
        return (
            node.is_impure(impure_random=False)
            and node.op
            not in (
                "placeholder",
                "output",
            )
            and (
                not distributed_enabled
                or node.target
                not in (
                    torch.ops._c10d_functional.wait_tensor.default,
                    torch.ops._c10d_functional.wait_tensors.default,
                )
            )
        )

    for node in joint_module.graph.nodes:
        if node.name not in forward_node_names:
            continue
        if node.op == "get_attr" and node.name in (
            k for k, v in joint_module.named_modules()
        ):
            continue
        if node.target in (
            torch.ops.aten._assert_scalar.default,
            torch.ops.aten._assert_async.default,
            torch.ops.aten._assert_async.msg,
            # Profiler record_function ops are technically impure (they set up
            # profiling spans), but they're safe to duplicate during AC recompute.
            # We skip both enter and exit to keep profiling spans balanced.
            torch.ops.profiler._record_function_enter_new.default,
            torch.ops.profiler._record_function_enter.default,
            torch.ops.profiler._record_function_exit.default,
            torch.ops.profiler._record_function_exit._RecordFunction,
        ):
            continue
        if is_sym_node(node):
            # Symints must be kept separate from tensors so that PythonFunction only calls
            # save_for_backward on tensors and stashes symints in autograd .ctx
            saved_sym_nodes.append(node)
            continue
        if _is_tuple_producer(node):
            # Must be ordered before MUST_SAVE tags to avoid saving tuples marked MUST_SAVE.
            continue
        if node.meta.get("recompute") == CheckpointPolicy.MUST_SAVE:
            if is_opaque_node(node):
                saved_opaque_nodes.append(node)
            else:
                saved_values.append(node)
            continue
        if is_impure(node):
            if graph_has_recomputable_ops:
                raise AssertionError(
                    f"Trying to apply AC on a graph with impure op: {node}, {node.target}"
                )
            if is_opaque_node(node):
                saved_opaque_nodes.append(node)
            else:
                saved_values.append(node)
            continue
        if is_opaque_node(node):
            saved_opaque_nodes.append(node)
            continue
        if not is_tensor(node) and node.op == "call_function":
            raise AssertionError(f"Expected {node} to be a tensor")
        backward_usages = [n for n in node.users if n.name not in forward_node_names]
        if all(is_sym_node(n) for n in backward_usages):
            # If we have a tensor in the forward, where only its sizes/strides are needed in the backward,
            # and not the actual tensor data,
            # then it will be a lot cheaper to save only the sizes/strides, and not the actual tensor.
            #
            # Note that saving the tensor could also cause compilation problems:
            # If the user mutated an input in the forward and uses its sizes/strides in the backward,
            # then we would be obligated to clone the input before saving it to appease autograd.
            # (This is how we originally found this bug).
            saved_sym_nodes.extend(backward_usages)
            continue
        if not must_recompute(node):
            saved_values.append(node)

    saved_values = list(dict.fromkeys(saved_values).keys())
    saved_sym_nodes = list(dict.fromkeys(saved_sym_nodes).keys())
    # Skip SymBool nodes whose only consumers are _assert_scalar calls.
    # These are runtime assertion intermediates and are not needed in backward
    # for any real computation.
    saved_sym_nodes = [
        node for node in saved_sym_nodes if not _is_assert_only_symbool(node)
    ]
    saved_opaque_nodes = list(dict.fromkeys(saved_opaque_nodes).keys())

    if config._sync_decision_cross_ranks:
        saved_values = _sync_decision_cross_ranks(joint_module.graph, saved_values)

    if static_lifetime_input_nodes is None:
        static_lifetime_input_nodes = node_info.static_lifetime_input_nodes
    fw_module, bw_module = _extract_fwd_bwd_modules(
        joint_module,
        saved_values,
        saved_sym_nodes=saved_sym_nodes,
        saved_opaque_nodes=saved_opaque_nodes,
        num_fwd_outputs=num_fwd_outputs,
        static_lifetime_input_nodes=static_lifetime_input_nodes,
    )

    # Run DCE while overriding the definition of is_impure_node
    fw_module.graph.eliminate_dead_code(is_impure_node=is_not_collective)
    bw_module.graph.eliminate_dead_code(is_impure_node=is_not_collective)

    if graph_has_recomputable_ops:
        if graph_has_recomputable_rng_ops:
            fw_module, bw_module = functionalize_rng_ops(
                joint_module,
                fw_module,
                bw_module,
                num_fwd_outputs=num_fwd_outputs,
            )
        bw_module = reordering_to_mimic_autograd_engine(bw_module)

    # pyrefly: ignore [unbound-name]
    if config.enable_activation_offloading:
        from ._activation_offloading.activation_offloading import (
            enable_activation_offloading,
        )

        enable_activation_offloading(
            fw_module,
            bw_module,
            num_fwd_outputs,
            static_lifetime_input_nodes,
        )

    # raise all getitem ops to as early as possible
    # this is helpful for memory, especially in the case of aot_eager backend
    fw_module = raise_getitems(fw_module)
    bw_module = raise_getitems(bw_module)

    fw_module = thread_graphsafe_rng_from_hops(fw_module, is_backward=False)
    if len(node_info.required_bw_nodes) > 0:
        bw_module = thread_graphsafe_rng_from_hops(bw_module, is_backward=True)

    return fw_module, bw_module


INT_INF = int(1e6)


def _tensor_nbytes(numel: int, dtype: torch.dtype) -> int:
    return numel * dtype.itemsize


def _size_of(node: fx.Node) -> int:
    def object_nbytes(x: object) -> int:
        if not isinstance(x, torch.Tensor):
            return 0
        return _tensor_nbytes(optimization_hint(x.numel(), fallback=4096), x.dtype)

    if "val" in node.meta:
        val = node.meta["val"]
        if isinstance(val, py_sym_types):
            return 1
        # NB: The fallback values here are meaningless, maybe we should respect
        # torch._inductor.config.unbacked_symint_fallback (but this is a
        # layering violation)
        elif isinstance(val, (list, tuple)):
            return sum(object_nbytes(n) for n in val)
        elif isinstance(val, dict):
            return sum(object_nbytes(n) for n in val.values())
        elif isinstance(val, torch.Tensor):
            return object_nbytes(val)
        elif isinstance(val, torch.device):
            # A device is metadata, not data: it holds no activation memory. Nodes
            # carrying one show up as operands to factory ops (e.g. the
            # current_device() node compile-on-one-rank substitutes for a baked
            # device), and the partitioner sizes a node's fx.Node args, so this is
            # reached during a normal partition.
            return 0
        elif isinstance(val, (torch.ScriptObject, FakeScriptObject)):
            # A (Fake)ScriptObject may hold tensors internally, so we cannot
            # soundly compute its size here. Only treat it as zero size when the
            # user has explicitly opted in via this escape hatch.
            if config.unsafe_treat_script_objects_as_zero_size:
                return 0
            raise RuntimeError(
                f"Cannot compute the size of {type(val)} on node {node}. A "
                "ScriptObject may hold tensors internally and the partitioner "
                "has no general way to measure its memory footprint. Set "
                "torch._functorch.config.unsafe_treat_script_objects_as_zero_size"
                " = True to assume such objects are zero size (unsound)."
            )

        raise RuntimeError(f"Unknown metadata type {type(val)} on node {node}")
    if node.op == "get_attr" or (
        isinstance(node.target, torch._ops.OpOverload)
        and len(node.target._schema.returns) == 0
    ):
        return 0
    raise RuntimeError(
        f"Node {node} didn't have `val` metadata; we should always have `val` metadata on the nodes."
    )


# Used for some investigative purposes
def _count_ops(graph: fx.Graph) -> None:
    from collections import defaultdict

    cnt: dict[str, int] = defaultdict(int)
    for node in graph.nodes:
        if node.op == "call_function":
            cnt[node.target.__name__] += 1
    log.info("%s", sorted(cnt.items(), key=operator.itemgetter(1), reverse=True))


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


def sort_depths(
    args: tuple[Any, ...], depth_map: dict[fx.Node, int]
) -> list[tuple[fx.Node, int]]:
    arg_depths = {
        arg: depth_map[arg] for arg in args if isinstance(arg, torch.fx.node.Node)
    }
    return sorted(arg_depths.items(), key=operator.itemgetter(1), reverse=True)


def reordering_to_mimic_autograd_engine(gm: fx.GraphModule) -> fx.GraphModule:
    """
    This pass finds the first bwd node in the graph (by looking at users of
    tangents) and then reorders the graph by walking from this node to all the
    way to the end of the graph. At each op in this traversal, we insert this op
    in a new graph and try to bring only the relevant subgraph from the other
    non-bwd edges relevant for this op. This closely mimics the behavior of
    autograd engine.

    Why is this pass required in the first place?

    This is an artifact of how partitioners work today. The starting point of
    partitioner is a joint graph, which is fwd and then bwd graph. In the case
    of checkpointing, we keep portions of fwd graph in their original place in
    the joint graph, while obtaining a bwd graph. As a result, the resulting bwd
    graph has copies of recomputed fwd subgraphs followed by the original bwd
    graph. If we run this naively, this leads to bad memory footprint, because
    the fwd subgraphs are live for way longer duration than necessary. This pass
    reorders the operations such that we prioritize the ops for the original bwd
    graph while only realizing those ops from the fwd graph that are necessary
    at any given point in the graph.
    """

    new_graph = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}

    # Add new placeholder nodes in the order specified by the inputs
    for node in gm.graph.find_nodes(op="placeholder"):
        env[node] = new_graph.node_copy(node, lambda x: env[x])

    order = {node: idx for idx, node in enumerate(gm.graph.nodes)}

    def insert_node_in_graph(node: fx.Node) -> None:
        cur_nodes = [node]
        insertable_nodes: OrderedSet[fx.Node] = OrderedSet()
        while len(cur_nodes) > 0:
            node = cur_nodes.pop()
            if node in insertable_nodes or node in env:
                continue
            insertable_nodes.add(node)

            # Bias traversal towards the nodes that have higher depth - prioritizes
            # critical path first.
            cur_nodes += node.all_input_nodes

        # pyrefly: ignore [bad-assignment]
        insertable_nodes = sorted(insertable_nodes, key=lambda n: order[n])
        for node in insertable_nodes:
            env[node] = new_graph.node_copy(node, lambda x: env[x])

    # Find first bwd node in the graph
    tangent_inputs = list(filter(_is_tangent, gm.graph.nodes))
    first_node_in_bwd = None
    minimum_order = math.inf
    for tangent in tangent_inputs:
        for user in tangent.users:
            if order[user] < minimum_order:
                minimum_order = order[user]
                first_node_in_bwd = user

    # If gradInp does not depend upon gradOut, we may not find any nodes in the "backwards pass"
    if first_node_in_bwd is None:
        return gm

    # Build the graph op-by-op by starting from the node all the way to the end
    # copy_ can be not using tangents at all, we must copy it.
    for node in list(gm.graph.nodes)[: order[first_node_in_bwd]]:
        if node.op == "call_function" and node.target is torch.ops.aten.copy_.default:
            insert_node_in_graph(node)

    for node in list(gm.graph.nodes)[order[first_node_in_bwd] :]:
        insert_node_in_graph(node)

    # The output node is already built by the traversal.
    return fx._lazy_graph_module._make_graph_module(gm, new_graph)


def _find_fw_graphsafe_rng_insert_after(
    placeholders: Sequence[fx.Node],
) -> fx.Node | None:
    """Return the last forward placeholder before fwd_seed/fwd_base_offset.

    Runtime forward wrappers append graphsafe RNG states before
    FunctionalizedRngRuntimeWrapper appends (seed, offset), so forward
    fwd_rng_state_* placeholders must sit before _is_fwd_seed_offset inputs.
    """
    last_before_seed: fx.Node | None = None
    for p in placeholders:
        if _is_fwd_seed_offset(p):
            break
        last_before_seed = p
    return last_before_seed


def apply_graphsafe_rng_functionalization(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    fw_node: torch.fx.Node,
    bw_node: torch.fx.Node,
    device: torch.device,
    rng_count: int,
    last_fwd_input: torch.fx.Node | None,
    last_bwd_input: torch.fx.Node,
) -> tuple[torch.fx.Node, torch.fx.Node]:
    """
    Note [CUDA Graph Safe RNG Functionalization]

    CUDA Graph capture doesn't work with get_rng_state and set_rng_state because these functions operate on CPU values,
    while CUDA Graph RNG capture uses on-device CUDA tensors. To solve this, we use graphsafe_set_state with a
    CUDA Generator registered to the CUDA Graph before capture begins. graphsafe_set_state updates the generator's pointer
    to reference a different GeneratorImpl, ensuring subsequent calls are correctly forwarded to the desired generator
    (and its cuda-tensor RNG state during graph capture).

    For each RNG operation's forward/backward pair:

    - We create two generators initialized with identical values
    - Each forward and backward call advances its respective generator equally
    - This keeps generators synchronized so forward and backward operations use matching RNG values

    When forward is called multiple times before backward (causing desynchronization):

    - We save the forward RNG state
    - We update the backward Generator's state before executing backward

    This function modifies both forward and backward computation graphs by:

    Creating RNG state placeholders for both passes
    Updating the forward node to use graph-safe RNG state
    Updating the backward node to use graph-safe RNG state

    For more details: https://github.com/pytorch/pytorch/issues/113541
    """
    device_idx = device.index
    if device_idx is None:
        raise AssertionError("device_idx must not be None")
    fw_graph = fw_module.graph
    bw_graph = bw_module.graph
    graphsafe_run_with_rng_state = torch._prims.rng_prims.graphsafe_run_with_rng_state

    # Handle forward pass

    # Note: [Generator arguments in AOTDispatcher]
    # Generator arguments in AOTDispatcher are added to support graphsafe rng
    # functionalization. See note above [CUDA Graph Safe RNG Functionalization]
    fw_insert_ctx = (
        fw_module.graph.inserting_after(last_fwd_input)
        if last_fwd_input is not None
        else fw_module.graph.inserting_before(next(iter(fw_module.graph.nodes)))
    )
    with fw_insert_ctx:
        fwd_rng_state = fw_module.graph.placeholder(f"fwd_rng_state_{rng_count}")
        fwd_rng_state.meta["val"] = get_default_generator(device).clone_state()
        last_fwd_input = fwd_rng_state

    # Handle backward pass
    with bw_module.graph.inserting_after(last_bwd_input):
        bwd_rng_state = bw_module.graph.placeholder(f"bwd_rng_state_{rng_count}")
        # as above, clone so that meta val generator will not contain tensors
        bwd_rng_state.meta["val"] = get_default_generator(device).clone_state()
        last_bwd_input = bwd_rng_state

    # Update forward node
    fw_kwargs = dict(fw_node.kwargs)
    fw_kwargs["rng_state"] = fwd_rng_state
    with fw_module.graph.inserting_after(fw_node):
        functional_fw_node = fw_graph.create_node(
            "call_function",
            graphsafe_run_with_rng_state,
            args=(fw_node.target, *fw_node.args),  # type: ignore[arg-type]
            kwargs=fw_kwargs,
        )
    fw_node.replace_all_uses_with(functional_fw_node)
    fw_graph.erase_node(fw_node)

    # Update backward node
    bwd_kwargs = dict(bw_node.kwargs)
    bwd_kwargs["rng_state"] = bwd_rng_state
    with bw_graph.inserting_before(bw_node):
        rng_output = bw_graph.create_node(
            "call_function",
            graphsafe_run_with_rng_state,
            args=(bw_node.target, *bw_node.args),  # type: ignore[arg-type]
            kwargs=bwd_kwargs,
        )
        bw_node.replace_all_uses_with(rng_output)
        bw_graph.erase_node(bw_node)

    return last_fwd_input, last_bwd_input


def functionalize_rng_ops(
    joint_module: fx.GraphModule,
    fw_module: fx.GraphModule,
    bw_module: fx.GraphModule,
    *,
    num_fwd_outputs: int,
) -> tuple[fx.GraphModule, fx.GraphModule]:
    # During user-driven activation checkpointing, we have to ensure that a rng
    # op in fwd yields the same output as the recomputed rng op in the bwd.  To
    # do this, we use functionalize wrappers to wrap the random ops and share
    # rng state between the fwd and bwd graphs.

    # There are 3 main steps to do this
    # Step 1 - Construct a mapping of rng node between the fwd and its counterpart in bwd.
    # Step 2 - Modify the fwd pass such that
    #   1) Replace rand with run_and_save_rng_state wrapper
    #   2) Replace the users of the original op with the output[1] of this op.
    #   3) Collect all the rng_state - output[0] of each op, and append them to
    #   the version-counter-checked saved tensors segment (before no_vc, opaque,
    #   and symint outputs, and never before num_fwd_outputs).
    # Step 3 - Modify the bwd pass such that
    #   1) Add the input nodes for the stashed rng states at the end of the
    #   version-counter-checked saved tensors segment (before no_vc, opaque,
    #   tangents, seed/offset, and BackwardState placeholders)
    #   2) Replace rand with run_with_save_rng_state wrappers
    #   3) Use the stashed states as inputs to these ops

    # Unique id to generate name
    uid = itertools.count()

    def get_rng_ops(gmod: fx.GraphModule) -> dict[str, fx.Node]:
        random_nodes: dict[str, fx.Node] = {}
        for node in gmod.graph.nodes:
            if node.op == "call_function" and is_rng_op(node):
                random_nodes[node.name] = node
        return random_nodes

    def get_device(node: fx.Node) -> torch.device | None:
        """
        Check the example value of the node outputs to find the device type.
        """
        if "val" not in node.meta:
            return None

        candidates = node.meta["val"]
        if not isinstance(candidates, tuple):
            candidates = (candidates,)

        tensor_devices = [c.device for c in candidates if isinstance(c, torch.Tensor)]
        for device in tensor_devices:
            if supports_graphsafe_rng(device):
                return device

        return tensor_devices[0] if tensor_devices else torch.device("cpu")

    def get_sample_rng_state(device: torch.device | None) -> torch.Tensor:
        from torch._guards import detect_fake_mode

        fake_mode = detect_fake_mode()
        if fake_mode is None:
            raise AssertionError("fake_mode must not be None")
        # Sample the RNG state of the op's own device, as run_and_save_rng_state
        # returns it; its size differs per device. The size is fixed, so keep it
        # static: a symbolic size could alias an input dim.
        with fake_mode:
            if device is None:
                rng_state = torch.get_rng_state()
            else:
                rng_state = get_device_rng_state(device)
            return fake_mode.from_tensor(rng_state, static_shapes=True)

    # Step 1 - Construct a mapping of rng node between the fwd and its counterpart in bwd.
    joint_graph_rng_ops = get_rng_ops(joint_module)
    fw_graph_rng_ops = get_rng_ops(fw_module)
    bw_graph_rng_ops = get_rng_ops(bw_module)
    recomputable_rng_ops_map = {}
    for node in joint_module.graph.nodes:
        if must_recompute(node) and is_rng_op(node):
            # Skip if the node doesn't exist in both forward and backward graphs.
            # This can happen when the RNG op's output is not needed for gradient
            # computation and gets eliminated by dead code elimination.
            if node.name not in fw_graph_rng_ops or node.name not in bw_graph_rng_ops:
                continue
            base_node = joint_graph_rng_ops[node.name]
            fw_node = fw_graph_rng_ops[node.name]
            bw_node = bw_graph_rng_ops[node.name]
            recomputable_rng_ops_map[base_node] = {"fwd": fw_node, "bwd": bw_node}

    run_and_save_rng = torch._prims.rng_prims.run_and_save_rng_state
    run_with_rng_state = torch._prims.rng_prims.run_with_rng_state

    bw_placeholders = list(bw_module.graph.find_nodes(op="placeholder"))
    bw_insert_before_node = _find_saved_tensors_vc_bw_insert_before(bw_placeholders)
    if bw_insert_before_node is None:
        raise RuntimeError(
            "Couldn't find a post-saved-tensors placeholder (e.g. no_vc, opaque, "
            "or tangent) in backward graph inputs. "
            "This is unexpected, please file a bug if you see this"
        )

    fw_rng_state_outputs: list[fx.Node] = []

    fw_placeholders = list(fw_module.graph.find_nodes(op="placeholder"))
    last_fwd_input = _find_fw_graphsafe_rng_insert_after(fw_placeholders)
    last_bwd_input = next(reversed(bw_module.graph.find_nodes(op="placeholder")))

    devices = OrderedSet(
        get_device(node_pair["fwd"]) for node_pair in recomputable_rng_ops_map.values()
    )
    # Devices without graphsafe RNG, cpu included, don't count towards the check below.
    devices = OrderedSet(d for d in devices if d is None or supports_graphsafe_rng(d))
    # multiple graphsafe devices won't work with cudagraphs anyway,
    # fallback to non graphsafe rng checkpointing
    multi_graphsafe_devices = len(devices) > 1

    # this changes numerics, so if fallback_random is set we will not use it
    # pyrefly: ignore [unbound-name]
    ind_config = torch._inductor.config
    use_rng_graphsafe_rng_functionalization = (
        config.graphsafe_rng_functionalization
        and not multi_graphsafe_devices
        and (
            not ind_config.fallback_random
            or ind_config.test_configs.graphsafe_rng_func_ignores_fallback_random
        )
    )

    for rng_count, node_pair in enumerate(recomputable_rng_ops_map.values()):
        # Step 2 - Modify the fwd pass such that
        fw_node = node_pair["fwd"]
        bw_node = node_pair["bwd"]
        device = get_device(fw_node)

        fw_graph = fw_module.graph
        bw_graph = bw_module.graph

        if (
            use_rng_graphsafe_rng_functionalization
            and device is not None
            and supports_graphsafe_rng(device)
        ):
            last_fwd_input, last_bwd_input = apply_graphsafe_rng_functionalization(
                fw_module,
                bw_module,
                fw_node,
                bw_node,
                device,
                rng_count,
                last_fwd_input,
                last_bwd_input,
            )
        else:
            with fw_graph.inserting_before(fw_node):
                functional_fw_node = fw_graph.create_node(
                    "call_function",
                    run_and_save_rng,
                    # pyrefly: ignore [bad-argument-type]
                    args=(
                        fw_node.target,
                        *fw_node.args,
                    ),  # pyrefly: ignore[bad-argument-type]
                    kwargs=fw_node.kwargs,
                )
                state = fw_graph.create_node(
                    "call_function",
                    operator.getitem,
                    args=(functional_fw_node, 0),
                    kwargs={},
                )
                state.meta["val"] = get_sample_rng_state(device)

                rng_output = fw_graph.create_node(
                    "call_function",
                    operator.getitem,
                    args=(
                        functional_fw_node,
                        1,
                    ),
                    kwargs={},
                )
                # Copy the meta data from the original node
                rng_output.meta = copy.copy(fw_node.meta)

                fw_node.replace_all_uses_with(rng_output)
                fw_graph.erase_node(fw_node)
                fw_rng_state_outputs.append(state)

            # Step 3 - Modify the bwd pass such that
            with bw_graph.inserting_before(bw_insert_before_node):
                state_name = f"rng_state_output_{next(uid)}"
                bw_rng_state_node = bw_graph.placeholder(state_name)
                bw_rng_state_node.meta["val"] = get_sample_rng_state(device)

            with bw_graph.inserting_before(bw_node):
                rng_output = bw_graph.create_node(
                    "call_function",
                    run_with_rng_state,
                    # pyrefly: ignore [bad-argument-type]
                    args=(
                        bw_rng_state_node,
                        bw_node.target,
                        *bw_node.args,
                    ),  # pyrefly: ignore[bad-argument-type]
                    kwargs=bw_node.kwargs,
                )

                bw_node.replace_all_uses_with(rng_output)
                bw_graph.erase_node(bw_node)

    # Add the rng states at the end of the version-counter-checked saved tensors
    # segment (before no_vc, opaque, and symints, and never before num_fwd_outputs).
    if fw_rng_state_outputs:
        fw_output_node = next(iter(fw_module.graph.find_nodes(op="output")))
        fw_outputs = fw_output_node.args[0]
        insert_idx = _find_saved_tensors_vc_fw_insert_idx(fw_outputs, num_fwd_outputs)
        outputs = (
            fw_outputs[:insert_idx]
            + tuple(fw_rng_state_outputs)
            + fw_outputs[insert_idx:]
        )
        _splice_saved_vc_output_meta(
            fw_output_node, len(fw_outputs), insert_idx, len(fw_rng_state_outputs)
        )
        fw_output_node.update_arg(0, outputs)
        if (
            saved_counts := fw_module.meta.get(PARTITIONER_SAVED_COUNTS_META_KEY)
        ) is not None:
            num_vc, num_no_vc, num_opaque, num_symints = saved_counts
            fw_module.meta[PARTITIONER_SAVED_COUNTS_META_KEY] = (
                num_vc + len(fw_rng_state_outputs),
                num_no_vc,
                num_opaque,
                num_symints,
            )
    fw_module.recompile()
    bw_module.recompile()
    return fw_module, bw_module


def _is_tuple_producer(node: fx.Node) -> bool:
    return bool(node.users) and next(iter(node.users)).target is operator.getitem


def _tensor_results(node: fx.Node) -> list[fx.Node]:
    # A tuple-producing op cannot be saved itself, so return it with every getitem
    # below it: min-cut never bans a getitem, and nested outputs such as Tensor[]
    # add levels that checkpoint tags individually.
    if not _is_tuple_producer(node):
        return [node]
    getitems = [user for user in node.users if user.target is operator.getitem]
    return [node, *(r for getitem in getitems for r in _tensor_results(getitem))]


def _leaf_results(node: fx.Node) -> list[fx.Node]:
    # The results of node that can be saved: the getitem leaves that hold tensors.
    leaves = [n for n in _tensor_results(node) if not _is_tuple_producer(n)]
    return [n for n in leaves if not isinstance(n.meta.get("val"), (tuple, list))]


def force_save_collectives(joint_module: fx.GraphModule) -> None:
    """
    By default, the partitioner is not allowed to recompute collectives
    unless they come from a user-annotated AC region.
    See Note [Recomputing collectives in the partitioner]
    """

    for node in joint_module.graph.nodes:
        if (
            isinstance(node.target, torch._ops.OpOverload)
            and node.target.namespace == "_c10d_functional"
            and not must_recompute(node)
        ):
            for leaf in _leaf_results(node):
                leaf.meta["recompute"] = CheckpointPolicy.MUST_SAVE


def force_save_effectful_ops(joint_module: fx.GraphModule) -> None:
    """
    Force save outputs from with_effects nodes wrapping effectful ops.

    Effectful ops (registered via _register_effectful_op) should not be recomputed
    because they may have arbitrary global side effects (I/O, RNG state, collectives,
    etc.). We mark the tensor outputs of with_effects as MUST_SAVE to prevent
    recomputation of the effectful op.

    The with_effects node returns a tuple (token, result). We recursively find all
    leaf outputs extracted via getitem and mark them as MUST_SAVE. Since these are
    saved, the with_effects op doesn't need to be recomputed in backward.

    AOTAutograd cannot rematerialize a forward effect because the backward token
    chain is established before partitioning. Reject an explicit MUST_RECOMPUTE
    policy instead of emitting an invalid saved-token calling convention.
    """

    for node in joint_module.graph.nodes:
        if not is_with_effects(node) or _has_tag_is_backward(node):
            continue
        if node.meta.get("recompute") == CheckpointPolicy.MUST_RECOMPUTE:
            raise RuntimeError(
                "AOTAutograd does not support MUST_RECOMPUTE for effectful "
                "operations because forward effects cannot join the backward "
                "effect-token chain."
            )
        for leaf in _leaf_results(node):
            leaf.meta["recompute"] = CheckpointPolicy.MUST_SAVE


def force_save_bw_mutation_src(joint_module: fx.GraphModule) -> None:
    # If we have mutations of the same primal in forward and backward,
    # We must not recompute the source of mutation to not apply twice.
    has_mutation_in_bw: OrderedSet[torch.fx.Node] = OrderedSet()
    for node in reversed(joint_module.graph.nodes):
        if node.op == "output":
            continue

        is_copy_ = node.target is torch.ops.aten.copy_.default
        if is_copy_:
            if _has_tag_must_be_in_backward(node):
                has_mutation_in_bw.add(node.args[0])

            if _has_tag_must_be_in_forward(node) and node.args[0] in has_mutation_in_bw:
                node.args[1].meta["recompute"] = CheckpointPolicy.MUST_SAVE
        else:
            # We use invariant of aotdispatch joint graph,
            # That we emit copy_ only in the end of it.
            # We do not want to iterate through all the joint graph,
            # so break at the first non-output, non-copy_ node.
            break


# Ops whose only tensor argument is read for its metadata, not its values.
_METADATA_ONLY_OPS = OrderedSet(
    [
        aten.empty_like.default,
        aten.zeros_like.default,
        aten.ones_like.default,
        aten.full_like.default,
        aten.new_empty.default,
        aten.new_empty_strided.default,
        aten.new_zeros.default,
        aten.new_ones.default,
        aten.new_full.default,
        aten.sym_size.int,
        aten.sym_stride.int,
        aten.sym_numel.default,
        aten.sym_storage_offset.default,
    ]
)


def _mutated_input_desc(desc: AOTOutput | None) -> AOTInput | None:
    match desc:
        case InputMutationAOTOutput(mutated_input=inp):
            return inp
        case SubclassGetAttrAOTOutput(base=base, attr=attr):
            inp = _mutated_input_desc(base)
            return None if inp is None else SubclassGetAttrAOTInput(inp, attr)
    return None


def force_save_fw_mutated_input_readers(joint_module: fx.GraphModule) -> None:
    # Recomputing a read of an input the forward mutates is not equivalent to
    # saving that read. Example, where x requires grad and buf does not:
    #
    #   def f(x, buf):
    #       y = (x * (buf.view(-1) * 2)).sum()
    #       buf.add_(1)
    #       return y
    #
    # Simplified joint graph after functionalization:
    #
    #   x, buf, tangent = placeholders
    #   view = aten.view(buf, [-1])
    #   scale = aten.mul(view, 2)
    #   loss = aten.sum(aten.mul(x, scale))
    #   updated_buf = aten.add(buf, 1)
    #   grad_x = aten.mul(aten.expand(tangent, x.shape), scale)
    #   aten.copy_(buf, updated_buf)  # forward mutation kept in the graph
    #   return loss, grad_x
    #
    # An incorrect partition saves buf and recomputes scale:
    #
    #   forward(x, buf):
    #       scale = aten.mul(aten.view(buf, [-1]), 2)
    #       loss = aten.sum(aten.mul(x, scale))
    #       aten.copy_(buf, aten.add(buf, 1))
    #       return loss, buf
    #
    #   backward(saved_buf, tangent):
    #       scale = aten.mul(aten.view(saved_buf, [-1]), 2)
    #       return aten.mul(aten.expand(tangent, scale.shape), scale)
    #
    # saved_buf aliases the updated buffer, so recomputation reads buf_old + 1.
    # With tangent = 1, this computes 2 * (buf_old + 1) instead of 2 * buf_old
    # (or raises a saved-tensor version-counter error).
    #
    # Starting from buf, this pass follows view because it shares buf's storage.
    # Saving view would have the same aliasing problem. scale has independent
    # storage, so we mark it MUST_SAVE and stop walking that path.
    #
    # A correct partition saves scale:
    #
    #   forward(x, buf):
    #       scale = aten.mul(aten.view(buf, [-1]), 2)
    #       loss = aten.sum(aten.mul(x, scale))
    #       aten.copy_(buf, aten.add(buf, 1))
    #       return loss, scale
    #
    #   backward(saved_scale, tangent):
    #       return aten.mul(aten.expand(tangent, saved_scale.shape), saved_scale)
    #
    # saved_scale still contains 2 * buf_old after the mutation. Backward no
    # longer needs buf or any view of it. At budget zero, scale is explicitly
    # included in the saved-value candidates to preserve this behavior.
    #
    # updated_buf is also a materializing read and gets marked MUST_SAVE, but
    # backward does not need it, so it does not become a saved activation.
    #
    # If the mutation is replayed outside the graph, forward returns updated_buf
    # for the runtime wrapper to copy into buf. The same protection is needed:
    # the copy still happens before backward.
    #
    # Mutations applied by the runtime epilogue (including metadata-only ones)
    # are forward outputs described by InputMutationAOTOutput; mutations kept in
    # the graph are trailing write-backs (copy_, set_, resize_storage_bytes_) tagged
    # must_be_in_forward, with the mutated input as args[0].
    placeholders = joint_module.graph.find_nodes(op="placeholder")
    by_desc = {p.meta["desc"]: p for p in placeholders if "desc" in p.meta}
    output = joint_module.graph.output_node()
    runtime = [
        p
        for d in output.meta.get("desc", [])
        if (p := by_desc.get(_mutated_input_desc(d))) is not None
    ]
    in_graph = [
        inp
        for n in joint_module.graph.nodes
        if _has_tag_must_be_in_forward(n) and isinstance(inp := n.args[0], fx.Node)
    ]
    mutated_inputs = OrderedSet((*runtime, *in_graph))
    if not mutated_inputs:
        return

    # Saving a view of a mutated input does not snapshot it. Walk through aliasing
    # ops and pin the first forward reads of its data. Aliasing is decided by
    # storage, not op schema, since the getitems of split/chunk/unbind have none.
    from torch._inductor.fx_utils import get_node_storage

    tainted_storages = OrderedSet(
        st for st in map(get_node_storage, mutated_inputs) if st is not None
    )

    def _aliases_mutated_input(node: fx.Node) -> bool:
        # Via the tensor results, so a tuple-producing view op like split is seen
        # as aliasing even though its own meta holds a list rather than a tensor.
        return any(
            st in tainted_storages
            for st in map(get_node_storage, _tensor_results(node))
        )

    tainted = OrderedSet(mutated_inputs)
    stack = list(mutated_inputs)
    honored: list[fx.Node] = []
    while stack:
        for user in stack.pop().users:
            if (
                user.op != "call_function"
                or user.target in _METADATA_ONLY_OPS
                or _has_tag_is_backward(user)
                or _has_tag_must_be_in_backward(user)
                or _has_tag_must_be_in_forward(user)
            ):
                continue
            if _aliases_mutated_input(user):
                if user not in tainted:
                    tainted.add(user)
                    stack.append(user)
            else:
                results = _tensor_results(user)
                if any(
                    n.meta.get("recompute") == CheckpointPolicy.MUST_RECOMPUTE
                    for n in results
                ):
                    honored.append(user)
                    continue
                for pinned in results:
                    pinned.meta["recompute"] = CheckpointPolicy.MUST_SAVE
                    pinned.meta["reads_fw_mutated_input"] = True
    if honored:
        warning_once(
            log,
            "Honoring MUST_RECOMPUTE on reads of inputs the forward mutates; the "
            "recompute sees the post-mutation value, so gradients may be wrong. "
            "To use the pre-mutation value, do not mark these ops MUST_RECOMPUTE, "
            "or clone the input before mutating it. Set "
            "TORCH_LOGS=+torch._functorch.partitioners to see the nodes.",
        )
        log.debug(
            "MUST_RECOMPUTE reads of forward-mutated inputs: %s",
            [n.name for n in honored],
        )


def is_getitem_of_multi_output(node: fx.Node) -> bool:
    if node.target != operator.getitem:
        return False
    parent = node.args[0]
    if type(parent) is not fx.Node:
        raise AssertionError(f"expected parent to be fx.Node, got {type(parent)}")
    return "tensor_meta" not in parent.meta and node.op == "call_function"


def cleanup_recompute_tags(
    joint_module: fx.GraphModule, *, is_default_partition: bool
) -> fx.GraphModule:
    """
    If there are two consecutive checkpointed blocks with no operator in
    between, we would still want to stash the tensor at the boundary of
    checkpointed blocks. The following pass makes the last output node
    non-recomputable to allow for that. It also saves the results of DTensor
    random ops, which can't be replayed.
    """
    for node in joint_module.graph.nodes:
        if node.target is torch._prims.rng_prims.run_dtensor_rng_op:
            # A DTensor random op draws from the generator's current state, so
            # rerunning it in the backward would draw different values, and
            # functionalize_rng_ops doesn't wrap it (it has no
            # nondeterministic_seeded tag). Save its results instead.
            if node.meta.get("recompute") == CheckpointPolicy.MUST_RECOMPUTE:
                raise RuntimeError(
                    "Activation checkpointing does not support MUST_RECOMPUTE for "
                    "a random op on a DTensor: recomputing it would draw a "
                    "different result. Use PREFER_RECOMPUTE or MUST_SAVE for it."
                )
            # Both the op and its getitems: the default partitioner saves through
            # the getitems (it skips tuple-valued nodes), and min-cut bans
            # recomputing through the op (it ignores tags on getitems).
            for n in (node, *node.users):
                if must_recompute(n) and (n is node or n.target is operator.getitem):
                    n.meta["recompute"] = CheckpointPolicy.MUST_SAVE
        if must_recompute(node):
            for user in node.users:
                if (
                    must_recompute(user)
                    and "ac_graph_id" in user.meta
                    and "ac_graph_id" in node.meta
                    and user.meta["ac_graph_id"] > node.meta["ac_graph_id"]
                ):
                    node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
            if node.meta.get("has_backward_hook", False) and not any(
                must_recompute(user) for user in node.users
            ):
                # If node is AC region output and has a backward hook on it, we intentionally choose to save it.
                # This is to work around circular dependencies with backward hooks + AC.
                # Example:
                # ```
                # out = fully_shard(utils.checkpoint(module))(x)
                # norm_out = layer_norm(out)
                # ```
                # Here there is a circular dependency:
                # 1. In backward, grad_input of layer_norm aka. `out_grad` is actually dependent on `out`.
                # 2. `out` depends on `out`'s backward hook created by FSDP2 (which does all-gather for `module` weights)
                #    in order to be recomputed.
                # 3. `out`'s backward hook, as is the case for all eager backward hooks, depends on `out_grad`
                #    -> circular dependency with (1)!
                #
                # Solution: check whether `out` has a backward hook, and if so, intentionally save `out`
                # in forward graph outputs. With this, we can break the above circular dependency.
                node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
        elif (
            "ac_graph_id" not in node.meta
            and any(must_recompute(user) for user in node.users)
            and not (
                # Avoid saving getitem nodes which are not labeled with "ac_graph_id"
                is_getitem_of_multi_output(node) and "ac_graph_id" in node.args[0].meta
            )
            and is_default_partition
        ):
            # This node is not part of the AC region and a user is marked as recompute.
            # This means it's an input to the AC region and we should save it.
            # For ease of landing, gate this to default partitioner only, but we should think
            # about flipping the switch in general as well.
            node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
    return joint_module


def solve_min_cut(
    joint_graph: fx.Graph,
    node_info: NodeInfo,
    min_cut_options: MinCutOptions,
    dont_ban: OrderedSet[fx.Node] | None = None,
) -> tuple[list[fx.Node], OrderedSet[fx.Node]]:
    if dont_ban is None:
        dont_ban = OrderedSet()
    op_types = get_default_op_list()

    if AOT_PARTITIONER_DEBUG:
        joint_module_ops = OrderedSet(
            str(node.target._overloadpacket)
            for node in joint_graph.nodes
            if node.op == "call_function" and hasattr(node.target, "_overloadpacket")
        )
        ops_ignored = joint_module_ops - OrderedSet(
            str(i) for i in op_types.recomputable_ops
        )
        log.info("Ops banned from re-materialization: %s", ops_ignored)

    def can_fuse_into_auto_functionalized(a: fx.Node, b: fx.Node) -> bool:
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

    def can_fuse_into_user_kernel_wrapper_functional(a: fx.Node, b: fx.Node) -> bool:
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

    def is_fusible(a: fx.Node, b: fx.Node) -> bool:
        # We can perform "memory fusion" into a cat, but cat cannot be a
        # producer to a fusion
        if get_aten_target(b) == aten.cat:
            return True
        if can_fuse_into_auto_functionalized(a, b):
            return True
        if can_fuse_into_user_kernel_wrapper_functional(a, b):
            return True
        if a.target is operator.getitem and is_user_kernel_functional_hop(
            a.args[0].target  # pyrefly: ignore [missing-attribute]
        ):
            # if a is the output of a user kernel,
            # then (by default) we will not be able to fuse b into it
            return False
        return op_types.is_fusible(a) and op_types.is_fusible(b)

    try:
        import networkx as nx

        from ._activation_checkpointing.min_cut import minimum_cut
    except ImportError as e:
        raise RuntimeError(
            "Need networkx installed to perform smart recomputation heuristics"
        ) from e

    def is_materialized_backwards(node: fx.Node) -> bool:
        if op_types.is_view(node):
            return False
        cur_nodes = OrderedSet([node])
        while len(cur_nodes) > 0:
            cur = cur_nodes.pop()
            for user in cur.users:
                if not node_info.is_required_fw(user) and not is_fusible(cur, user):
                    return True
                if op_types.is_view(user):
                    cur_nodes.add(user)

        return False

    def should_ban_recomputation(node: fx.Node) -> str | None:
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
        if config.recompute_views and op_types.is_view(node):
            return None
        if node.target in [aten.lift_fresh_copy.default, aten.lift_fresh.default]:
            return None

        if min_cut_options.ban_if_not_in_allowlist:
            if not op_types.is_recomputable(node):
                return "not in recomputable allowlist"
        else:
            if op_types.is_random(node):
                return "random op"
            if op_types.is_compute_intensive(node):
                return "compute intensive op"
            if is_non_builtin_to_include(node):
                return "non-builtin op"

        # If a node *must* be materialized in the backwards pass, then we
        # should never recompute it. This is a pretty subtle point.  In
        # general, the assumption we make is that recomputing a node in the
        # backwards pass is "free". However, if a node must be materialized
        # in the backwards pass, then recomputing it is never free.
        if min_cut_options.ban_if_materialized_backward and is_materialized_backwards(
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
        if min_cut_options.ban_if_reduction:
            input_tensors_size = sum(
                _size_of(i) for i in node.args if isinstance(i, fx.Node)
            )
            output_size = _size_of(node)
            if output_size * 4 < input_tensors_size:
                return "reduction op"
        return None

    def is_materialized(node: fx.Node) -> bool:
        if node.op == "placeholder":
            return True

        return not all(is_fusible(node, user) for user in node.users)

    def get_node_weight(
        node: fx.Node, static_lifetime_input_nodes: OrderedSet[fx.Node]
    ) -> tuple[float, str | None]:
        """Returns (weight, cannot_save_reason).

        cannot_save_reason is None for finite weights, or a string explaining
        why the node cannot be saved for infinite weights.
        """
        if node.meta.get("aot_runtime_epilogue_input_mutation", False):
            return math.inf, "input mutation replayed after forward"
        if (
            config.treat_parameters_as_free_to_save
            and node in static_lifetime_input_nodes
        ):
            return 0, None
        mem_sz = _size_of(node)
        if config.recompute_views and op_types.is_view(node):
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
        if is_materialized(node):
            return mem_sz, None
        else:
            return mem_sz * 2, None

    nx_graph = nx.DiGraph()
    banned_nodes: OrderedSet[fx.Node] = OrderedSet()

    def ban_recomputation_if_allowed(node: fx.Node, reason: str = "") -> bool:
        if op_types.is_view(node):
            return False
        if node in dont_ban:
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
        banned_nodes.add(node)
        # A node will only ever be recomputed if there is a path from an
        # ancestor of this node to the backwards path through this node that
        # doesn't go through any saved value. If this node is saved, then that
        # condition is not possible.
        nx_graph.add_edge(
            "source",
            node.name + "_in",
            capacity=math.inf,
            reason=f"cannot recompute: {reason}" if reason else "cannot recompute",
        )
        return True

    for node in joint_graph.nodes:
        if node.op == "output":
            continue

        if node in node_info.required_bw_nodes:
            # See Note: [tangents_closure vs required_bw_nodes]
            if node not in node_info.tangents_closure:
                nx_graph.add_edge(
                    node.name + "_out",
                    "sink",
                    capacity=math.inf,
                    reason="must be available for backward: input required for gradient",
                )
            else:
                nx_graph.add_edge(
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
            nx_graph.add_edge(
                node.name + "_in",
                "sink",
                capacity=math.inf,
                reason="must recompute: marked by checkpoint policy",
            )
            continue

        if _is_primal(node):
            ban_recomputation_if_allowed(node, "primal input")
        elif _is_fwd_seed_offset(node):
            ban_recomputation_if_allowed(node, "forward RNG seed")

        # If a node can't be recomputed (too expensive or involves randomness),
        # we prevent it from being recomputed by adding an inf edge to the source
        # We only need to ban nodes in the fw pass, as those are the only ones that would be recomputed.
        # Reads of forward-mutated inputs count even if only the backward uses them.
        ban_reason = should_ban_recomputation(node)
        fw = node_info.is_required_fw(node) or node.meta.get("reads_fw_mutated_input")
        if fw and ban_reason:
            ban_recomputation_if_allowed(node, ban_reason)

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
            weight, cannot_save_reason = get_node_weight(
                node, node_info.static_lifetime_input_nodes
            )

        # Creates the weights on the "node" edge
        if cannot_save_reason and (weight == math.inf or weight == INT_INF):
            nx_graph.add_edge(
                node.name + "_in",
                node.name + "_out",
                capacity=weight,
                reason=f"cannot save: {cannot_save_reason}",
            )
        else:
            nx_graph.add_edge(node.name + "_in", node.name + "_out", capacity=weight)

        for user in node.users:
            nx_graph.add_edge(
                node.name + "_out",
                user.name + "_in",
                capacity=math.inf,
                reason="data dependency",
            )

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

    def find_first_unfusible(start_nodes: list[fx.Node], max_range: int) -> int:
        """
        Finds the first unfusible node in the chain of nodes starting from
        `start_nodes` and returns its position.
        """
        sorted_nodes: list[tuple[int, fx.Node, bool]] = []
        for n in start_nodes:
            heapq.heappush(sorted_nodes, (node_info.get_fw_order(n), n, True))

        while len(sorted_nodes) > 0:
            _, node, node_is_fusible = heapq.heappop(sorted_nodes)
            if not node_is_fusible:
                return node_info.get_fw_order(node)
            for user in node.users:
                if node_info.is_required_fw(user):
                    if node_info.get_fw_order(user) > max_range:
                        continue
                    val: tuple[int, fx.Node, bool] = (
                        node_info.get_fw_order(user),
                        user,
                        is_fusible(node, user),
                    )
                    if val not in sorted_nodes:
                        heapq.heappush(sorted_nodes, val)
        return max_range

    if min_cut_options.ban_if_used_far_apart:
        for used_node in node_info.required_fw_nodes:
            orders = [
                node_info.get_fw_order(user)
                for user in used_node.users
                if node_info.is_required_fw(user)
            ]
            fw_users = [
                user for user in used_node.users if node_info.is_required_fw(user)
            ]
            if len(orders) > 0:
                first_unfusible_use = find_first_unfusible(fw_users, max(orders))
                for user in tuple(used_node.users):
                    if (
                        node_info.is_required_fw(user)
                        and node_info.get_fw_order(user) > first_unfusible_use
                        and is_fusible(used_node, user)
                    ):
                        if user in banned_nodes:
                            continue
                        log.info(
                            "used above/below fusible %s:(%s) -> %s -> %s:(%s)",
                            used_node,
                            node_info.get_fw_order(used_node),
                            first_unfusible_use,
                            user,
                            node_info.get_fw_order(user),
                        )
                        ban_recomputation_if_allowed(user)

    # This heuristic is fairly straightforward. The idea is that although it is
    # cheap to recompute bandwidth-bound ops, we don't want to end up in a situation
    # where we have a long chain of pointwise ops from the beginning to the end
    # of the model (like say, residual connections)

    # todo: I'm not totally sure why this heuristic matters. It's possible that this is
    # working around Inductor fusion decisions, or that it's a patch over
    # suboptimal partitioning decisions

    # Some models it improves perf on are cait_m36_384, mixer_b16_224, poolformer_m36

    if min_cut_options.ban_if_long_fusible_chains:
        visited: OrderedSet[fx.Node] = OrderedSet()
        for start_node in joint_graph.nodes:
            if not node_info.is_required_fw(start_node):
                continue
            fusible: list[tuple[int, fx.Node]] = [
                (node_info.get_fw_order(start_node), start_node)
            ]
            start_order = node_info.get_fw_order(start_node)
            while len(fusible) > 0:
                _, cur = heapq.heappop(fusible)
                if cur in visited:
                    continue
                visited.add(cur)
                # 100 is arbitrary choice to try and prevent degenerate cases
                if (
                    node_info.get_fw_order(cur) > start_order + 100
                    and len(fusible) == 0
                ):
                    log.info(
                        "too long %s %s %s %s",
                        cur,
                        start_node,
                        node_info.get_fw_order(cur),
                        node_info.get_fw_order(start_node),
                    )
                    ban_recomputation_if_allowed(cur)
                    break

                for user in cur.users:
                    if (
                        node_info.is_required_fw(user)
                        and is_fusible(cur, user)
                        and user not in banned_nodes
                    ):
                        heapq.heappush(fusible, (node_info.get_fw_order(user), user))

    try:
        cut_value, partition = minimum_cut(nx_graph, "source", "sink")
    except nx.NetworkXUnbounded as unbounded_exc:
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
        if inf_path:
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
                    node_constraints.setdefault(to_base, []).append(
                        f"depends on {from_base}"
                    )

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
            local_files_msg = (
                f"FX graph dump: {fx_graph_file}\n" if fx_graph_file else ""
            )
            if svg_path:
                local_files_msg += f"Min-cut graph visualization: {svg_path}\n"

            # Suggest tlparse if structured tracing is enabled
            tlparse_msg = ""
            if structured_tracing_enabled:
                tlparse_msg = (
                    "[Production debugging: Use tlparse to extract debug artifacts "
                    "(min_cut_failed_fx_graph, min_cut_failed_edge_list, min_cut_failed_svg)]\n"
                )

            raise RuntimeError(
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
            ) from unbounded_exc

        # Fallback if we couldn't find the path
        log.info("Failed to compute min-cut on following graph:")
        log.info(
            "%s",
            LazyString(
                lambda: "\n".join(nx.readwrite.edgelist.generate_edgelist(nx_graph))
            ),
        )
        visualize_min_cut_graph(nx_graph)
        raise
    except Exception:
        log.info("Failed to compute min-cut on following graph:")
        log.info(
            "%s",
            LazyString(
                lambda: "\n".join(nx.readwrite.edgelist.generate_edgelist(nx_graph))
            ),
        )
        visualize_min_cut_graph(nx_graph)
        raise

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
    saved_values = sorted(
        (name_to_node[node] for node in cut_nodes), key=lambda x: node_idx[x]
    )
    return saved_values, banned_nodes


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


def _optimize_runtime_with_given_memory(
    joint_graph: fx.Graph,
    memory: list[float],
    runtimes: list[float],
    max_memory: float,
    node_info: NodeInfo,
    all_recomputable_banned_nodes: list[fx.Node],
) -> tuple[float, list[int], list[int]]:
    SOLVER = config.activation_memory_budget_solver
    if SOLVER == "greedy":
        return greedy_knapsack(memory, runtimes, max_memory)
    elif SOLVER == "ilp":
        return ilp_knapsack(memory, runtimes, max_memory)
    elif SOLVER == "dp":
        return dp_knapsack(memory, runtimes, max_memory)
    elif SOLVER == "dp_knapsack_sliding_hirschberg":
        return dp_knapsack_sliding_hirschberg(memory, runtimes, max_memory)
    elif SOLVER == "dynamic_memory_budget_dp":
        log.warning(
            "dynamic_memory_budget_dp is an experimental solver. "
            "It does not guarantee performance improvements. "
            "Additionally, it is not guaranteed to be stable."
        )
        from ._activation_checkpointing.graph_info_provider import GraphInfoProvider
        from ._activation_checkpointing.knapsack_evaluator import KnapsackEvaluator

        graph_info_provider = GraphInfoProvider.inialize_from_graph(
            joint_graph=joint_graph,
            all_recomputable_banned_nodes=all_recomputable_banned_nodes,
            recorded_knapsack_input_memories=memory,
            recorded_knapsack_input_runtimes=runtimes,
        )
        return dp_knapsack(
            memory,
            runtimes,
            KnapsackEvaluator(
                graph_info_provider=graph_info_provider,
            ).get_knee_point_memory_budget(
                knapsack_algo=dp_knapsack,
                max_mem_budget=max_memory,
            ),
        )
    elif isinstance(SOLVER, CustomKnapsackSolver):
        saved_node_idx, recomp_node_idx = SOLVER(
            memory, joint_graph, max_memory, node_info, all_recomputable_banned_nodes
        )
        return (0.0, saved_node_idx, recomp_node_idx)
    else:
        raise RuntimeError(f"Not aware of memory budget knapsack solver: {SOLVER}")


from torch.utils._mode_utils import no_dispatch


# replace symbols in size and strides with their hints without guarding.
def _remove_symbols_without_guarding(x: torch.Tensor, fallback: int) -> torch.Tensor:
    def realize_symbol(d: torch.SymInt | int) -> int:
        return optimization_hint(d, fallback=fallback)

    shape = [realize_symbol(s) for s in x.shape]
    stride = [realize_symbol(s) for s in x.stride()]
    return x.new_empty_strided(shape, stride=stride)


def estimate_runtime(node: fx.Node) -> float:
    RUNTIME_MODE = config.activation_memory_budget_runtime_estimator

    def materialize_arg(x: Any) -> Any:
        if isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.Tensor):
            return _remove_symbols_without_guarding(x.meta["val"], fallback=4096)
        elif isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.SymInt):
            return optimization_hint(x.meta["val"], fallback=4096)
        elif isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.SymFloat):
            return 1.0
        elif isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.SymBool):
            return True
        elif isinstance(x, fx.Node) and isinstance(x.meta["val"], torch.device):
            return x.meta["val"]
        else:
            return x

    if RUNTIME_MODE == "testing":
        return 1

    elif RUNTIME_MODE == "profile":
        with no_dispatch():
            from torch._inductor.runtime.benchmarking import benchmarker

            args, kwargs = pytree.tree_map(materialize_arg, (node.args, node.kwargs))
            # pyrefly: ignore[not-callable]
            ms = benchmarker.benchmark_gpu(lambda: node.target(*args, **kwargs))
            return ms

    elif RUNTIME_MODE == "flops":
        # todo(chilli): Normalize this to also return ms
        from torch.utils.flop_counter import FlopCounterMode

        args, kwargs = pytree.tree_map(materialize_arg, (node.args, node.kwargs))
        with FlopCounterMode(display=False) as mode:
            # pyrefly: ignore[not-callable]
            node.target(*args, **kwargs)
        counted_flops = mode.get_total_flops()
        return max(counted_flops, 1)

    elif isinstance(RUNTIME_MODE, CustomRuntimeEstimator):
        return RUNTIME_MODE(node)

    else:
        raise RuntimeError(f"Not aware of runtime estimator: {RUNTIME_MODE}")


def choose_saved_values_set(
    joint_graph: fx.Graph,
    node_info: NodeInfo,
    memory_budget: float = 1,
) -> list[fx.Node]:
    if memory_budget > 1 or memory_budget < 0:
        raise RuntimeError(
            f"The valid ranges for memory budget are 0 <= m <= 1. The provided value is {memory_budget}"
        )
    min_cut_options = MinCutOptions(
        ban_if_used_far_apart=config.ban_recompute_used_far_apart,
        ban_if_long_fusible_chains=config.ban_recompute_long_fusible_chains,
        ban_if_materialized_backward=config.ban_recompute_materialized_backward,
        ban_if_not_in_allowlist=config.ban_recompute_not_in_allowlist,
        ban_if_reduction=config.ban_recompute_reductions,
    )

    if config.aggressive_recomputation:
        min_cut_options = replace(
            min_cut_options,
            ban_if_used_far_apart=False,
            ban_if_long_fusible_chains=False,
            ban_if_materialized_backward=False,
            ban_if_not_in_allowlist=False,
        )
    if memory_budget == 0 and not any(
        node.meta.get("aot_runtime_epilogue_input_mutation", False)
        for node in node_info.inputs
    ):
        # Recompute everything except reads of inputs the forward mutates, which a
        # recompute would see post-mutation. A read counts even if only the backward
        # uses it, like BatchNorm's save_mean.
        return node_info.inputs + [
            n
            for n in joint_graph.nodes
            if n.meta.get("reads_fw_mutated_input")
            and n not in node_info.tangents_closure
            and not _is_tuple_producer(n)
        ]

    runtime_optimized_saved_values, _ = solve_min_cut(
        joint_graph,
        node_info,
        min_cut_options,
    )
    # return runtime_optimized_saved_values
    if memory_budget == 1:
        return runtime_optimized_saved_values

    def estimate_activations_size(saved_values: list[fx.Node]) -> float:
        return sum(map(_size_of, saved_values)) / 1e9

    min_act_size = estimate_activations_size(node_info.inputs)
    max_act_size = estimate_activations_size(runtime_optimized_saved_values)
    # The optimized choice is smaller than the inputs anyways
    if max_act_size <= min_act_size:
        return runtime_optimized_saved_values

    def get_normalized_size(sz: float) -> float:
        return (sz / 1e9) / (max_act_size - min_act_size)

    def get_mem_ratio(activations: list[fx.Node]) -> float:
        return (estimate_activations_size(activations) - min_act_size) / (
            max_act_size - min_act_size
        )

    more_aggressive_options = replace(
        min_cut_options,
        ban_if_used_far_apart=False,
        ban_if_long_fusible_chains=False,
        ban_if_materialized_backward=False,
    )
    more_aggressive_saved_values, _ = solve_min_cut(
        joint_graph, node_info, more_aggressive_options
    )
    more_aggressive_saved_values_mem_ratio = get_mem_ratio(more_aggressive_saved_values)
    if more_aggressive_saved_values_mem_ratio < memory_budget:
        return more_aggressive_saved_values

    aggressive_options = replace(
        more_aggressive_options,
        ban_if_not_in_allowlist=False,
    )
    aggressive_recomputation_saved_values, banned_nodes = solve_min_cut(
        joint_graph, node_info, aggressive_options
    )

    aggressive_recomputation_saved_values_mem_ratio = get_mem_ratio(
        aggressive_recomputation_saved_values
    )
    if aggressive_recomputation_saved_values_mem_ratio < memory_budget:
        return aggressive_recomputation_saved_values

    from torch._inductor.fx_utils import get_node_storage

    input_storages = OrderedSet(get_node_storage(node) for node in node_info.inputs)

    def get_recomputable_banned_nodes(
        banned_nodes: OrderedSet[fx.Node],
    ) -> list[fx.Node]:
        return [
            i
            for i in banned_nodes
            if (
                # Only allow recomputing nodes that are actually required for BW
                i.dist_from_bw < int(1e9)  # type: ignore[attr-defined]
                and (
                    get_node_storage(i) not in input_storages
                    or is_non_builtin_to_include(i)
                )
            )
        ]

    recomputable_banned_nodes = get_recomputable_banned_nodes(banned_nodes)
    must_save_nodes = [
        i
        for i in recomputable_banned_nodes
        if i.meta.get("recompute", False) == CheckpointPolicy.MUST_SAVE
    ]
    recomputable_banned_nodes = [
        i for i in recomputable_banned_nodes if i not in must_save_nodes
    ]

    # default: runtime_optimized_saved_values
    # more aggressive: more_aggressive_saved_values
    # full aggressive: aggressive_recomputation_saved_values

    all_recomputable_banned_nodes = sorted(
        recomputable_banned_nodes, key=_size_of, reverse=True
    )
    if len(all_recomputable_banned_nodes) == 0:
        # Nothing left for the knapsack to trade off, so this is the same cut the
        # knapsack would return with an empty dont_ban.
        return aggressive_recomputation_saved_values
    memories_banned_nodes = [
        get_normalized_size(_size_of(i)) for i in all_recomputable_banned_nodes
    ]
    runtimes_banned_nodes = [
        estimate_runtime(node) for node in all_recomputable_banned_nodes
    ]
    from torch.utils._mode_utils import no_dispatch

    def get_saved_values_knapsack(
        memory_budget: float, node_info: NodeInfo, joint_graph: fx.Graph
    ) -> tuple[list[fx.Node], float]:
        with no_dispatch():
            (
                expected_runtime,
                saved_node_idxs,
                recomputable_node_idxs,
            ) = _optimize_runtime_with_given_memory(
                joint_graph,
                memories_banned_nodes,
                runtimes_banned_nodes,
                max(memory_budget, 0),
                node_info,
                all_recomputable_banned_nodes,
            )
        dont_ban: OrderedSet[fx.Node] = OrderedSet()
        for idx in recomputable_node_idxs:
            # if idx in all_recomputable_banned_nodes:
            try:
                dont_ban.add(all_recomputable_banned_nodes[idx])
            except BaseException:
                pass

        if not dont_ban.issubset(all_recomputable_banned_nodes):
            raise AssertionError(
                "dont_ban must be a subset of all_recomputable_banned_nodes"
            )

        saved_values, _ = solve_min_cut(
            joint_graph,
            node_info,
            aggressive_options,
            dont_ban,
        )
        if AOT_PARTITIONER_DEBUG:
            create_structured_trace_for_min_cut_info(
                joint_graph=joint_graph,
                all_recomputable_banned_nodes=all_recomputable_banned_nodes,
                saved_node_idxs=saved_node_idxs,
                recomputable_node_idxs=recomputable_node_idxs,
                expected_runtime=expected_runtime,
                memories_banned_nodes=[
                    _size_of(i) for i in all_recomputable_banned_nodes
                ],
                normalized_memories_banned_nodes=memories_banned_nodes,
                runtimes_banned_nodes=runtimes_banned_nodes,
                min_cut_saved_values=saved_values,
                memory_budget=memory_budget,
                min_act_size=min_act_size,
                max_act_size=max_act_size,
                saved_values_act_size=estimate_activations_size(saved_values),
                more_aggressive_saved_values_mem_ratio=more_aggressive_saved_values_mem_ratio,
                aggressive_recomputation_saved_values_mem_ratio=aggressive_recomputation_saved_values_mem_ratio,
            )
        return saved_values, expected_runtime

    if config.visualize_memory_budget_pareto:

        def estimate_for_budget(b: float) -> tuple[float, float, float]:
            saved_values, expected_runtime = get_saved_values_knapsack(
                b, node_info=node_info, joint_graph=joint_graph
            )
            return (
                b,
                sum(runtimes_banned_nodes) - expected_runtime,
                get_mem_ratio(saved_values),
            )

        options = [estimate_for_budget(0.0), estimate_for_budget(1.0)]

        if options[0][1:] != options[1][1:]:
            bisects = [(options[0], options[1])]
            while bisects:
                lhs, rhs = bisects.pop()
                if rhs[0] - lhs[0] < 1e-3:
                    options.append(lhs)
                    options.append(rhs)
                    continue
                mid = estimate_for_budget((lhs[0] + rhs[0]) / 2)
                if mid[1:] != lhs[1:]:
                    bisects.append((lhs, mid))
                if mid[1:] != rhs[1:]:
                    bisects.append((mid, rhs))
        options.sort()

        import matplotlib.pyplot as plt

        x_values = [item[2] for item in options]
        y_values = [item[1] for item in options]

        # Plotting the values with updated axis labels and chart title
        plt.figure(figsize=(10, 6))
        plt.plot(x_values, y_values, marker="o")

        # Adding labels for each point
        for i, txt in enumerate(x_values):
            plt.annotate(
                f"{txt:.4f}",
                (txt, y_values[i]),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
            )

        plt.xlabel("Memory Budget")
        plt.ylabel("Runtime of Recomputed Components")
        plt.title("Pareto Frontier of Memory Budget vs. Recomputation Runtime")
        plt.grid(True)
        fig = plt.gcf()
        plt.show()
        fig_dir = os.getcwd()
        if config.memory_budget_pareto_dir is not None:
            fig_dir = config.memory_budget_pareto_dir
            os.makedirs(fig_dir, exist_ok=True)
        rank_suffix = ""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank_suffix = f"_rank_{torch.distributed.get_rank()}"
        fig_name = os.path.join(
            fig_dir, f"memory_budget_pareto{rank_suffix}_{get_aot_graph_name()}.svg"
        )
        fig.savefig(fig_name)
        log.warning("Generated Pareto frontier curve at %s", fig_name)

    # todo(chilli): Estimated doesn't align exactly with actual - actual is
    # usually less memory than estimated. i'm guessing (actually quite
    # unsure about this) that's because estimated is just only including
    # tensors we actually banned from recompute, but there may be other
    # tensors that we choose to save.

    return get_saved_values_knapsack(
        memory_budget=memory_budget, node_info=node_info, joint_graph=joint_graph
    )[0]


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


def thread_graphsafe_rng_from_hops(
    module: fx.GraphModule, is_backward: bool
) -> fx.GraphModule:
    """
    Graph-safe RNG lets torch.compile use CUDA Graphs for graphs with RNG ops.
    For graphs without HOPs, the partitioner adds placeholder nodes
    fwd_rng_state_* and bw_rng_state_* to the forward and backward graphs. At
    runtime, the AOTDispatcher retrieves these RNG states and passes them to the
    compiled graphs.

    This works well for no-HOP graphs. With HOPs, the partitioner runs
    recursively: it first partitions the HOP (producing forward/backward HOP
    subgraphs) and then stitches them back into the outer joint graph. For HOPs
    that contain RNG ops, the outer joint graph now includes HOP subgraph
    modules with extra RNG placeholders. We must thread these placeholders
    through the outer module partitioned forward and backward graphs—this
    function does exactly that. It collects the RNG placeholder nodes from the
    HOPs and creates corresponding placeholders in the outer forward and
    backward graphs.

    There is a catch: for a short period, the joint graph is in a “bad” state.
    The HOP subgraphs expect additional inputs (because of the new
    placeholders), but the outer graph call sites don't yet provide them. We
    can't fix this in the joint graph because the joint graph's input signature
    is fixed (primals, tangents). As a compromise, we keep the joint graph in
    somewhat of a bad state for some time and, once the outer forward and
    backward graphs are partitioned, insert the corresponding RNG placeholders
    and wire up the calls.
    """

    rng_count = 0
    rng_string = "bwd_rng_state" if is_backward else "fwd_rng_state"
    placeholders = list(module.graph.find_nodes(op="placeholder"))
    if is_backward:
        last_input: fx.Node | None = placeholders[-1] if placeholders else None
    else:
        last_input = _find_fw_graphsafe_rng_insert_after(placeholders)
    for hop_node in module.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.invoke_subgraph
    ):
        subgraph = getattr(module, hop_node.args[0].target)
        if isinstance(subgraph, fx.GraphModule):
            new_rng_inputs: list[fx.Node] = []
            for placeholder_node in subgraph.graph.find_nodes(op="placeholder"):
                if rng_string in placeholder_node.name:
                    # Found a rng state placeholder in the hop graph, lets add
                    # the corresponding node in the outer graph
                    insert_ctx = (
                        module.graph.inserting_after(last_input)
                        if last_input is not None
                        else module.graph.inserting_before(
                            next(iter(module.graph.nodes))
                        )
                    )
                    with insert_ctx:
                        rng_state = module.graph.placeholder(
                            f"{rng_string}_{rng_count}"
                        )
                        rng_count += 1
                        rng_state.meta["val"] = placeholder_node.meta["val"]
                        last_input = rng_state
                        new_rng_inputs.append(rng_state)

            if new_rng_inputs:
                # Pass on the new args that include the new_rng_inputs
                with module.graph.inserting_after(hop_node):
                    new_hop_node_with_fixed_args = module.graph.create_node(
                        "call_function",
                        torch.ops.higher_order.invoke_subgraph,
                        (*hop_node.args, *new_rng_inputs),  # type: ignore[arg-type]
                        {},
                    )
                    hop_node.replace_all_uses_with(
                        new_hop_node_with_fixed_args, propagate_meta=True
                    )

                # Setup the eager_input_vals
                eager_vals = hop_node.meta.get("eager_input_vals")
                if eager_vals:
                    eager_args, eager_kwargs = eager_vals
                    new_eager_args = (
                        *eager_args,
                        *[inp.meta["val"] for inp in new_rng_inputs],
                    )
                    new_hop_node_with_fixed_args.meta["eager_input_vals"] = (
                        new_eager_args,
                        eager_kwargs,
                    )
                module.graph.erase_node(hop_node)

    return module


def classify_nodes(
    joint_module: fx.GraphModule,
    static_lifetime_input_indices: list[int],
    num_fwd_outputs: int,
) -> NodeInfo:
    name_to_node = get_name_to_node(joint_module.graph)
    required_bw_nodes: OrderedSet[fx.Node] = OrderedSet()
    for node in joint_module.graph.nodes:
        if node.op == "placeholder" and "tangents" in node.target:
            required_bw_nodes.add(node)
        elif _must_be_in_backward(node):
            required_bw_nodes.add(node)

        if node in required_bw_nodes:
            if node.op == "call_function" and node.target is control_deps_hop:
                # control_deps mixes forward and backward deps.  Only
                # propagate required_bw to getitem users that extract a
                # backward-only dep.  getitem(cd, k) with k>=1 maps to
                # deps[k-1] (args[k+1]).
                deps = node.args[2:]
                for user in node.users:
                    if (
                        user.target is operator.getitem
                        and isinstance(user.args[1], int)
                        and 1 <= user.args[1] <= len(deps)
                    ):
                        dep = deps[user.args[1] - 1]
                        if isinstance(dep, fx.Node) and dep in required_bw_nodes:
                            required_bw_nodes.add(user)
                    else:
                        # Chained control_deps (e.g. wait/sync cd depends on
                        # the record's cd via additional_deps) -- taint
                        # conservatively.
                        required_bw_nodes.add(user)
            else:
                required_bw_nodes.update(node.users)

    primal_inputs = list(filter(_is_primal, joint_module.graph.nodes))
    fwd_seed_offset_inputs = list(filter(_is_fwd_seed_offset, joint_module.graph.nodes))
    inputs = primal_inputs + fwd_seed_offset_inputs
    fwd_outputs, bwd_outputs, fwd_outputs_descs, bwd_outputs_descs = (
        _extract_fwd_bwd_outputs(joint_module, num_fwd_outputs=num_fwd_outputs)
    )
    # Note: [tangents_closure vs required_bw_nodes]
    #
    # required_bw_nodes is used to determine which nodes need edges to
    # the sink. It is important to also track tangents closure because
    # that determines whether you can save that tensor, i.e., whether you
    # want to connect x_in or x_out to the sink.
    tangents_closure = required_bw_nodes.copy()
    required_bw_nodes.update(
        o for o in bwd_outputs if o is not None and o.op != "output"
    )
    forward_only_graph = _extract_graph_with_inputs_outputs(
        joint_module.graph, inputs, fwd_outputs, fwd_outputs_descs, "forward"
    )
    required_fw_nodes: OrderedSet[fx.Node] = OrderedSet(
        name_to_node[node.name]
        for node in forward_only_graph.nodes
        if node.op != "output" and node.name in name_to_node
    )
    unclaimed_nodes: OrderedSet[fx.Node] = OrderedSet(
        node
        for node in joint_module.graph.nodes
        if node not in required_fw_nodes and node not in required_bw_nodes
    )
    static_lifetime_input_nodes = OrderedSet(
        p for i, p in enumerate(primal_inputs) if i in static_lifetime_input_indices
    )
    fw_cnt = 0
    fw_order = {}
    for node in joint_module.graph.nodes:
        if node in required_fw_nodes:
            fw_order[node] = fw_cnt
            fw_cnt += 1
    return NodeInfo(
        inputs,
        required_fw_nodes,
        required_bw_nodes,
        tangents_closure,
        unclaimed_nodes,
        fw_order,
        static_lifetime_input_nodes,
    )


def min_cut_rematerialization_partition(
    joint_module: fx.GraphModule,
    _joint_inputs: Any,
    compiler: str = "inductor",
    *,
    num_fwd_outputs: int,
    static_lifetime_input_indices: list[int] | None = None,
) -> tuple[fx.GraphModule, fx.GraphModule]:
    """
    Partitions the joint graph such that the backward recomputes the forward.
    Recomputing helps in trading off memory bandwidth with computation.

    To create the fwd and bwd graph, we copy the joint graph, manually set the
    outputs to just original forward or backward outputs. And then we run the
    resulting graphs through dead code elimination.

    .. warning::
        This API is experimental and likely to change.

    Args:
        joint_module(fx.GraphModule): The joint forward and backward graph. This
            is the result of AOT Autograd tracing.
        _joint_inputs: The inputs to the joint graph. This is unused.
        compiler: This option determines the default set of recomputable ops.
            Currently, there are two options: ``nvfuser`` and ``inductor``.
        recomputable_ops: This is an optional set of recomputable ops. If this
            is not None, then this set of ops will be used instead of the
            default set of ops.
        num_fwd_outputs: The number of outputs from the forward graph.

    Returns:
        Returns the generated forward and backward Fx graph modules.
    """

    joint_module.graph.eliminate_dead_code()
    joint_module.recompile()

    fx_g = joint_module.graph

    #  add the CSE pass
    if config.cse:
        # CSE runs before partitioning, so do not merge a forward-only value
        # with a value that is also needed by the backward graph. Otherwise the
        # partitioner may save the merged value as an extra forward output.
        _, bwd_outputs, _, _ = _extract_fwd_bwd_outputs(
            joint_module, num_fwd_outputs=num_fwd_outputs
        )
        backward_dependencies: OrderedSet[fx.Node] = OrderedSet()

        backward_dependency_stack = [
            output
            for output in bwd_outputs
            if output is not None and output.op != "output"
        ]
        while backward_dependency_stack:
            node = backward_dependency_stack.pop()
            if node in backward_dependencies:
                continue
            backward_dependencies.add(node)
            backward_dependency_stack.extend(node.all_input_nodes)

        def partition_key(node: fx.Node) -> bool:
            return node in backward_dependencies

        cse_graph = fx_graph_cse(fx_g, extra_node_key=partition_key)
        joint_module.graph = cse_graph
    joint_graph = joint_module.graph

    graph_has_recomputable_ops = has_recomputable_ops(joint_module)
    graph_has_recomputable_rng_ops = has_recomputable_rng_ops(joint_module)
    if graph_has_recomputable_ops:
        joint_module = cleanup_recompute_tags(joint_module, is_default_partition=False)
    if not config.unsafe_allow_optimization_of_collectives:
        force_save_collectives(joint_module)

    force_save_effectful_ops(joint_module)
    force_save_bw_mutation_src(joint_module)
    if not config.unsafe_allow_recompute_of_mutated_input_reads:
        force_save_fw_mutated_input_readers(joint_module)

    if static_lifetime_input_indices is None:
        static_lifetime_input_indices = []
    node_info = classify_nodes(
        joint_module, static_lifetime_input_indices, num_fwd_outputs
    )

    # networkx blows up on graphs with no required backward nodes
    # Since there's nothing to partition anyway, and the default partitioner can "handle"
    # this case, send our graph over to the default partitioner.
    if len(node_info.required_bw_nodes) == 0:
        return default_partition(
            joint_module,
            _joint_inputs,
            num_fwd_outputs=num_fwd_outputs,
            static_lifetime_input_indices=static_lifetime_input_indices,
            static_lifetime_input_nodes=node_info.static_lifetime_input_nodes,
        )

    for node in reversed(joint_module.graph.nodes):
        if node.op == "output":
            node.dist_from_bw = int(1e9)
        elif not node_info.is_required_fw(node):
            node.dist_from_bw = 0
        else:
            node.dist_from_bw = int(1e9)
            for user in node.users:
                node.dist_from_bw = min(node.dist_from_bw, user.dist_from_bw + 1)

    # memory_budget override resolution, in increasing precedence:
    #   1. config.activation_memory_budget (global default).
    #   2. Legacy node.meta["memory_budget"], set by the old
    #      `MemoryBudgetMode` / `set_memory_budget` allow_in_graph marker. First
    #      matching node wins (preserves prior behavior); we may want to remove
    #      this path later.
    #   3. `torch.autograd.graph.region_activation_memory_budget(...)`, read off
    #      node.meta["custom"] via `_get_memory_budget_annotation` and propagated
    #      onto every annotated node via _COPY_META_FIELDS["custom"]; overrides
    #      the legacy reader.
    memory_budget = config.activation_memory_budget
    for node in joint_graph.nodes:
        if isinstance(node.meta.get("memory_budget", None), float):
            memory_budget = node.meta["memory_budget"]
            break

    # The partitioner applies a single budget per joint graph, so all annotated
    # nodes must agree. By default the annotation must cover every forward op;
    # the full-coverage config can permit partial coverage and apply the budget
    # to the entire graph. Collect the budget and any unannotated forward ops in
    # one pass.
    region_budgets: OrderedSet[float] = OrderedSet()
    unannotated_fw_ops: list[fx.Node] = []
    for node in joint_graph.nodes:
        budget = _get_memory_budget_annotation(node)
        if budget is not None:
            region_budgets.add(budget)
        elif node.op == "call_function" and node_info.is_required_fw(node):
            unannotated_fw_ops.append(node)

    # Budget agreement and optional full-coverage checks include HOP bodies.
    # Recurse into nested subgraph modules to collect their budgets and any
    # unannotated call_function nodes. In a consistent graph every node in every
    # body carries the budget, so an unannotated body op means the budget did not
    # cover that HOP.
    all_budgets: OrderedSet[float] = OrderedSet(region_budgets)
    for _, sub in joint_module.named_modules():
        if isinstance(sub, fx.GraphModule) and sub.graph is not joint_graph:
            for node in sub.graph.nodes:
                b = _get_memory_budget_annotation(node)
                if b is not None:
                    all_budgets.add(b)
                elif node.op == "call_function":
                    unannotated_fw_ops.append(node)
    if len(all_budgets) > 1:
        raise RuntimeError(
            f"torch.autograd.graph.region_activation_memory_budget: "
            f"conflicting budgets within a single joint graph (including nested "
            f"subgraphs): {sorted(all_budgets)}. Use a graph break to separate "
            f"regions that need different budgets."
        )

    if all_budgets:
        if config.activation_memory_budget_require_full_coverage and unannotated_fw_ops:
            raise RuntimeError(
                f"torch.autograd.graph.region_activation_memory_budget: must "
                f"cover the entire forward of a graph (including HOP bodies), but "
                f"{len(unannotated_fw_ops)} forward op(s) are unannotated. Wrap "
                f"the whole forward in a single region, or set "
                f"torch._functorch.config."
                f"activation_memory_budget_require_full_coverage=False to apply "
                f"the budget to the entire graph. "
                f"Unannotated ops: {[n.name for n in unannotated_fw_ops]}."
            )
        memory_budget = next(iter(all_budgets))
    saved_values = choose_saved_values_set(
        joint_graph,
        node_info,
        memory_budget=memory_budget,
    )
    # pyrefly: ignore [unbound-name]
    if config._sync_decision_cross_ranks:
        saved_values = _sync_decision_cross_ranks(joint_graph, saved_values)

    saved_sym_nodes = list(
        filter(
            lambda n: is_sym_node(n) and not _is_assert_only_symbool(n), saved_values
        )
    )
    saved_opaque_nodes = list(filter(is_opaque_node, saved_values))
    saved_values = list(
        filter(lambda n: not is_sym_node(n) and not is_opaque_node(n), saved_values)
    )

    # NB: saved_sym_nodes will be mutated to reflect the actual saved symbols
    fw_module, bw_module = _extract_fwd_bwd_modules(
        joint_module,
        saved_values,
        # pyrefly: ignore [bad-argument-type]
        saved_sym_nodes=saved_sym_nodes,
        saved_opaque_nodes=saved_opaque_nodes,
        num_fwd_outputs=num_fwd_outputs,
        static_lifetime_input_nodes=node_info.static_lifetime_input_nodes,
    )
    if graph_has_recomputable_ops:
        if graph_has_recomputable_rng_ops:
            fw_module, bw_module = functionalize_rng_ops(
                joint_module,
                fw_module,
                bw_module,
                num_fwd_outputs=num_fwd_outputs,
            )
    bw_module = reordering_to_mimic_autograd_engine(bw_module)

    # pyrefly: ignore [unbound-name]
    if config.enable_activation_offloading:
        from ._activation_offloading.activation_offloading import (
            enable_activation_offloading,
        )

        enable_activation_offloading(
            fw_module,
            bw_module,
            num_fwd_outputs,
            node_info.static_lifetime_input_nodes,
        )

    # raise all getitem ops to as early as possible
    # this is helpful for memory, especially in the case of aot_eager backend
    fw_module = raise_getitems(fw_module)
    bw_module = raise_getitems(bw_module)

    fw_module = thread_graphsafe_rng_from_hops(fw_module, is_backward=False)
    bw_module = thread_graphsafe_rng_from_hops(bw_module, is_backward=True)

    if AOT_PARTITIONER_DEBUG:
        # Calculate sorted sizes of saved values
        sorted_sizes = sorted([(_size_of(i), str(i)) for i in saved_values])

        # Log total theoretical activations stored
        total_activations_size_gb = sum(_size_of(i) for i in saved_values) / 1e9
        log.info("Theoretical Activations Stored: %.2f GB", total_activations_size_gb)

        # Log theoretical per activation storage sizes
        log.info("Theoretical Per Activation Storage Sizes: %s", sorted_sizes)
        fw_module_nodes = OrderedSet(
            node.name for node in fw_module.graph.nodes if node.op == "call_function"
        )
        bw_module_nodes = OrderedSet(
            node.name for node in bw_module.graph.nodes if node.op == "call_function"
        )
        remat_nodes = fw_module_nodes & bw_module_nodes

        counts: dict[str, int] = defaultdict(int)
        for node in fw_module.graph.nodes:
            if node.name in remat_nodes and hasattr(node.target, "_overloadpacket"):
                counts[str(node.target._overloadpacket)] += 1
        log.info(
            "# remat/fw/bw: %d/%d/%d",
            len(remat_nodes),
            len(fw_module_nodes),
            len(bw_module_nodes),
        )
        rematerialized_ops = sorted(
            counts.items(), key=operator.itemgetter(1), reverse=True
        )
        log.info("Count of Ops Rematerialized: %s", rematerialized_ops)
    return fw_module, bw_module


def draw_graph(
    traced: torch.fx.GraphModule,
    fname: str,
    figname: str = "fx_graph",
    clear_meta: bool = True,
    prog: str | list[str] | None = None,
    parse_stack_trace: bool = False,
    dot_graph_shape: str | None = None,
) -> None:
    if clear_meta:
        new_graph = copy.deepcopy(traced.graph)
        traced = fx.GraphModule(traced, new_graph)
        for node in traced.graph.nodes:
            node.meta = {}  # pyrefly: ignore[implicit-any]
    base, ext = os.path.splitext(fname)
    if not ext:
        ext = "." + config.torch_compile_graph_format
    log.info("Writing FX graph to file: %s%s", base, ext)
    g = graph_drawer.FxGraphDrawer(
        traced,
        figname,
        parse_stack_trace=parse_stack_trace,
        dot_graph_shape=dot_graph_shape,
    )
    x = g.get_main_dot_graph()
    fname = f"{base}{ext}"
    graph_format = ext.lstrip(".")
    if graph_format in {"dot", "raw"}:
        # pydot's write_dot() invokes Graphviz with -Tdot.  For large FX graphs
        # that layout step can dominate compile debugging, so write raw DOT
        # source directly for text graph dumps.
        x.write(fname)
    elif prog is None:
        write_method = getattr(x, "write_" + graph_format)
        write_method(fname)
    else:
        write_method = getattr(x, "write_" + graph_format)
        write_method(fname, prog=prog)
