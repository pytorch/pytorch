"""Extracts the forward or the backward graph from the joint graph, and collects the symbols that the backward must bind."""

from __future__ import annotations

import itertools
import operator
from typing import Any, TYPE_CHECKING

import sympy

import torch
import torch.fx as fx
import torch.utils._pytree as pytree
from torch._inductor.fx_passes.control_dependencies import (
    control_deps as control_deps_hop,
    get_subgraph_name,
)
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import is_opaque_value
from torch._subclasses.meta_utils import is_sparse_any
from torch.fx.experimental.proxy_tensor import py_sym_types
from torch.fx.experimental.sym_node import SymNode
from torch.fx.experimental.symbolic_shapes import _get_placeholder_expr, is_symbolic
from torch.utils._ordered_set import OrderedSet

from ._partitioner_utils import (
    _has_tag_is_backward,
    _has_tag_must_be_in_backward,
    _must_be_in_backward,
    _must_be_in_forward,
)
from .streams import _SYNC_OPS


if TYPE_CHECKING:
    from collections.abc import Iterator

    from .descriptors import AOTOutput


class InvalidNodeBase:
    def __repr__(self) -> str:
        return "Invalid Node"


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
