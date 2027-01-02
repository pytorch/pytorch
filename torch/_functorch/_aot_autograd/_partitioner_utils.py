"""Questions about nodes of a joint graph that several of the partitioner's passes ask."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import torch
import torch.fx as fx
from torch._library.fake_class_registry import FakeScriptObject
from torch.fx.experimental.proxy_tensor import is_sym_node, py_sym_types
from torch.fx.experimental.symbolic_shapes import optimization_hint
from torch.utils.checkpoint import CheckpointPolicy

from .. import config
from .descriptors import (
    SAVED_FOR_BACKWARDS_OUTPUT_DESC_TYPES,
    SavedForBackwardsAOTOutput,
)
from .graph_compile import is_opaque_node
from .utils import _is_backward_state, _is_bwd_seed_offset, _is_tangent


if TYPE_CHECKING:
    from collections.abc import Sequence


def must_recompute(node: fx.Node) -> bool:
    return node.op != "placeholder" and node.meta.get("recompute", None) in [
        CheckpointPolicy.MUST_RECOMPUTE,
        CheckpointPolicy.PREFER_RECOMPUTE,
    ]


def _has_tag_is_backward(node: fx.Node) -> bool:
    return node.meta.get("partitioner_tag", None) == "is_backward"


def _has_tag_is_forward(node: fx.Node) -> bool:
    return node.meta.get("partitioner_tag", None) == "is_forward"


def _has_tag_must_be_in_forward(node: fx.Node) -> bool:
    return node.meta.get("partitioner_tag", None) == "must_be_in_forward"


def _has_tag_must_be_in_backward(node: fx.Node) -> bool:
    return node.meta.get("partitioner_tag", None) == "must_be_in_backward"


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


def _is_tuple_producer(node: fx.Node) -> bool:
    return bool(node.users) and next(iter(node.users)).target is operator.getitem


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


def _find_saved_tensors_vc_fw_insert_idx(
    fw_outputs: Sequence[fx.Node],
    num_fwd_outputs: int,
) -> int:
    # Forward outputs place saved activations as:
    #   [...fwd_outputs, saved_tensors_vc, saved_tensors_no_vc, saved_opaque, saved_symints]
    # Scan backward from the tail to the end of saved_tensors_vc (matching the
    # end of ViewAndMutationMeta.tensors_saved_for_backwards_with_vc_check_slice),
    # never crossing num_fwd_outputs.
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
    bw_graph: fx.Graph,
) -> fx.Node:
    # Backward inputs place saved activations as:
    #   [saved_symints, saved_tensors_vc, saved_tensors_no_vc, saved_opaque, tangents, ...]
    # Return the node to insert new saved_tensors_vc placeholders before so extra
    # saved tensors stay before no_vc, opaque, trailing symints, tangents,
    # seed/offset, BackwardState, and RNG inputs (falling back right after the
    # last placeholder, or the first node when there are no placeholders).
    bw_placeholders = list(bw_graph.find_nodes(op="placeholder"))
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
    return bw_placeholders[-1].next if bw_placeholders else next(iter(bw_graph.nodes))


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
        spliced = (
            old_desc[:insert_idx]
            + [SavedForBackwardsAOTOutput(0)] * num_added
            + old_desc[insert_idx:]
        )
        # Renumber saved-for-backwards descriptors sequentially so idx matches
        # position within the saved block, matching _extract_fwd_bwd_modules.
        saved_idx = 0
        renumbered: list[object] = []
        for d in spliced:
            if isinstance(d, SAVED_FOR_BACKWARDS_OUTPUT_DESC_TYPES):
                renumbered.append(type(d)(saved_idx))
                saved_idx += 1
            else:
                renumbered.append(d)
        output_node.meta["desc"] = renumbered
    else:
        output_node.meta.pop("desc", None)

    old_traces = output_node.meta.get("output_stack_traces")
    if isinstance(old_traces, list) and len(old_traces) == prev_len:
        output_node.meta["output_stack_traces"] = (
            old_traces[:insert_idx] + [None] * num_added + old_traces[insert_idx:]
        )
    else:
        output_node.meta.pop("output_stack_traces", None)
