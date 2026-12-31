"""Questions about nodes of a joint graph that several of the partitioner's passes ask."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import torch
import torch.fx as fx
from torch._library.fake_class_registry import FakeScriptObject
from torch.fx.experimental._backward_state import BackwardState
from torch.fx.experimental.proxy_tensor import is_sym_node, py_sym_types
from torch.fx.experimental.symbolic_shapes import optimization_hint
from torch.utils.checkpoint import CheckpointPolicy

from .. import config
from .descriptors import (
    DummyAOTOutput,
    SAVED_FOR_BACKWARDS_OUTPUT_DESC_TYPES,
    SavedForBackwardsAOTOutput,
    SavedForBackwardsNoVcCheckAOTOutput,
)
from .graph_compile import (
    _classify_saved_for_bw_node,
    _scan_saved_for_bw_counts,
    _SUBCLASS_OUTPUT_WRAPPERS,
    is_opaque_node,
)
from .layouts import BackwardInputLayout, BwIn, ForwardOutputLayout, FwOut
from .utils import _is_bwd_seed_offset, _is_tangent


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


def _is_bw_non_saved_placeholder(node: fx.Node) -> bool:
    """Return True for trailing non-saved backward placeholders (tangents, tokens, RNG, BackwardState)."""
    return (
        _is_tangent(node)
        or _is_bwd_seed_offset(node)
        or (
            node.op == "placeholder"
            and isinstance(node.meta.get("val"), (BackwardState, torch.Generator))
        )
    )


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
            or _is_bw_non_saved_placeholder(node)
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


_FW_TO_BW_SAVED_SEG = {
    FwOut.SAVED_SYMINTS: BwIn.SAVED_SYMINTS,
    FwOut.SAVED_TENSORS_VC: BwIn.SAVED_TENSORS_VC,
    FwOut.SAVED_TENSORS_NO_VC: BwIn.SAVED_TENSORS_NO_VC,
    FwOut.SAVED_OPAQUE: BwIn.SAVED_OPAQUE,
}

_BW_TO_FW_SAVED_SEG = {bw: fw for fw, bw in _FW_TO_BW_SAVED_SEG.items()}


def _debug_validate_partitioned_saved_outputs(
    fw_module: fx.GraphModule,
    bw_module: fx.GraphModule,
    num_fwd_outputs: int,
) -> None:
    """Validate canonical saved-segment ordering and fw/bw alignment at partition exit.

    Checks that:
    1. Forward saved outputs ``fw_outs[num_fwd_outputs:]`` are ordered
       ``(SAVED_TENSORS_VC, SAVED_TENSORS_NO_VC, SAVED_OPAQUE, SAVED_SYMINTS)``.
    2. Leading backward placeholders match the exact same segment counts and
       per-slot tensor ``(dtype, ndim)`` in ``BwIn`` order ``(SAVED_SYMINTS,
       SAVED_TENSORS_VC, SAVED_TENSORS_NO_VC, SAVED_OPAQUE)``, contain no
       trailing non-saved placeholders, and are followed (when more placeholders
       exist) by a trailing non-saved placeholder.
    3. When ``fw_out.meta["desc"]`` is present and length-matched, saved
       descriptors are sequentially indexed ``0..total_saved-1`` with
       ``SavedForBackwardsNoVcCheckAOTOutput`` on the no-vc range.
    """
    fw_out_node = next(reversed(fw_module.graph.find_nodes(op="output")))
    fw_outs = fw_out_node.args[0]
    if not isinstance(fw_outs, (list, tuple)) or len(fw_outs) < num_fwd_outputs:
        got = (
            len(fw_outs)
            if isinstance(fw_outs, (list, tuple))
            else type(fw_outs).__name__
        )
        raise AssertionError(
            f"partitioned forward graph has {got} outputs, "
            f"expected >= num_fwd_outputs ({num_fwd_outputs})"
        )
    fw_saved = fw_outs[num_fwd_outputs:]
    num_vc, num_no_vc, num_opaque, num_symints = _scan_saved_for_bw_counts(fw_saved)
    fw_saved_layout = ForwardOutputLayout(
        [
            (FwOut.SAVED_TENSORS_VC, num_vc),
            (FwOut.SAVED_TENSORS_NO_VC, num_no_vc),
            (FwOut.SAVED_OPAQUE, num_opaque),
            (FwOut.SAVED_SYMINTS, num_symints),
        ]
    )
    for fw_seg in fw_saved_layout.segments:
        for i, node in zip(
            fw_saved_layout[fw_seg].indices(), fw_saved_layout.extract(fw_seg, fw_saved)
        ):
            actual = _classify_saved_for_bw_node(node)
            if actual is not fw_seg:
                raise AssertionError(
                    f"partitioned forward saved output {i} ({node!r}) classified as "
                    f"FwOut.{actual.name}, expected FwOut.{fw_seg.name} "
                    f"({fw_saved_layout!r})"
                )

    bw_saved_layout = BackwardInputLayout(
        [
            (BwIn.SAVED_SYMINTS, num_symints),
            (BwIn.SAVED_TENSORS_VC, num_vc),
            (BwIn.SAVED_TENSORS_NO_VC, num_no_vc),
            (BwIn.SAVED_OPAQUE, num_opaque),
        ]
    )
    total_saved = bw_saved_layout.total
    bw_placeholders = bw_module.graph.find_nodes(op="placeholder")
    if len(bw_placeholders) < total_saved:
        raise AssertionError(
            f"partitioned backward graph has {len(bw_placeholders)} placeholders, "
            f"fewer than {bw_saved_layout!r} total ({total_saved})"
        )
    if len(bw_placeholders) > total_saved and not _is_bw_non_saved_placeholder(
        bw_placeholders[total_saved]
    ):
        extra = bw_placeholders[total_saved]
        raise AssertionError(
            f"partitioned backward placeholder {total_saved} ({extra.name!r}) after "
            f"{bw_saved_layout!r} looks like an extra saved input rather than a "
            "tangent/token/RNG/BackwardState placeholder"
        )

    for bw_seg in bw_saved_layout.segments:
        seg_slice = bw_saved_layout[bw_seg]
        fw_seg_nodes = fw_saved_layout.extract(_BW_TO_FW_SAVED_SEG[bw_seg], fw_saved)
        for local_i, (bw_idx, fw_n) in enumerate(
            zip(seg_slice.indices(), fw_seg_nodes)
        ):
            p = bw_placeholders[bw_idx]
            if _is_bw_non_saved_placeholder(p):
                raise AssertionError(
                    f"partitioned backward placeholder {bw_idx} ({p.name!r}) inside "
                    f"BwIn.{bw_seg.name} is a non-saved placeholder (missing saved "
                    f"backward input; {bw_saved_layout!r})"
                )
            actual_bw_seg = _FW_TO_BW_SAVED_SEG[_classify_saved_for_bw_node(p)]
            if actual_bw_seg is not bw_seg:
                raise AssertionError(
                    f"partitioned backward placeholder {bw_idx} ({p.name!r}) classified "
                    f"as BwIn.{actual_bw_seg.name}, expected BwIn.{bw_seg.name} "
                    f"({bw_saved_layout!r})"
                )
            if isinstance(fw_n, fx.Node):
                fw_val = fw_n.meta.get("val")
                bw_val = p.meta.get("val")
                if isinstance(fw_val, torch.Tensor) and isinstance(
                    bw_val, torch.Tensor
                ):
                    if fw_val.dtype != bw_val.dtype or fw_val.ndim != bw_val.ndim:
                        raise AssertionError(
                            f"partitioned saved tensor mismatch at BwIn.{bw_seg.name}[{local_i}]: "
                            f"fw {fw_n.name!r} ({fw_val.dtype}, ndim={fw_val.ndim}) != "
                            f"bw {p.name!r} ({bw_val.dtype}, ndim={bw_val.ndim})"
                        )

    descs = fw_out_node.meta.get("desc")
    if isinstance(descs, (list, tuple)) and len(descs) == len(fw_outs):
        no_vc_slice = fw_saved_layout.saved_tensors_no_vc()
        for saved_idx, d in enumerate(descs[num_fwd_outputs:]):
            if d is None:
                continue
            unwrapped = d
            while isinstance(unwrapped, _SUBCLASS_OUTPUT_WRAPPERS):
                unwrapped = unwrapped.base
            if isinstance(unwrapped, DummyAOTOutput):
                continue
            expected_cls = (
                SavedForBackwardsNoVcCheckAOTOutput
                if no_vc_slice.start <= saved_idx < no_vc_slice.stop
                else SavedForBackwardsAOTOutput
            )
            if type(unwrapped) is not expected_cls or unwrapped.idx != saved_idx:
                raise AssertionError(
                    f"partitioned forward saved desc[{saved_idx}] is {d!r}, "
                    f"expected {expected_cls.__name__}(idx={saved_idx})"
                )
