"""The partitioner's activation quantization: saves activations for the backward in fp8."""

from __future__ import annotations

import logging
import re
from typing import Any, TYPE_CHECKING

import torch
import torch._inductor.config
import torch.fx as fx
from torch._dynamo.utils import counters, is_node_meta_valid
from torch._logging import trace_structured
from torch._subclasses.fake_tensor import extract_tensor_metadata
from torch.fx.experimental.symbolic_shapes import (
    statically_known_false,
    statically_known_true,
)

from ._partitioner_utils import (
    _find_saved_tensors_vc_bw_insert_before,
    _find_saved_tensors_vc_fw_insert_idx,
    _splice_saved_vc_output_meta,
)
from .layouts import PARTITIONER_SAVED_COUNTS_META_KEY


if TYPE_CHECKING:
    from torch.utils._ordered_set import OrderedSet


# The partitioner's passes all log under its name.
log: logging.Logger = logging.getLogger("torch._functorch.partitioners")


def _insert_call_after(
    graph: fx.Graph,
    node: fx.Node,
    target: torch._ops.OpOverload,
    args: tuple[Any, ...],
    name: str | None = None,
) -> fx.Node:
    """Insert a call after node, with the metadata of its result."""
    with graph.inserting_after(node):
        call = graph.call_function(target, args=args, name=name)
    val = target(*(a.meta["val"] if isinstance(a, fx.Node) else a for a in args))
    call.meta["val"] = val
    call.meta["tensor_meta"] = extract_tensor_metadata(val)
    return call


def calculate_quantization_scaling(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    max: float = 57344.0,
    min: float = 1e-12,
    position: int = 0,
    *,
    insert_after: torch.fx.Node | None = None,
) -> torch.fx.Node:
    convert = torch.ops.prims.convert_element_type.default
    cur = _insert_call_after(
        graph, insert_after or node, torch.ops.aten.abs.default, (node,)
    )
    calls: list[tuple[torch._ops.OpOverload, tuple[Any, ...]]] = [
        (torch.ops.aten.amax.default, ([-1], True)),
        (convert, (torch.float64,)),
        (torch.ops.aten.clamp_min.default, (min,)),
        (torch.ops.aten.reciprocal.default, ()),
        (torch.ops.aten.mul.Tensor, (max,)),
    ]
    for target, args in calls:
        cur = _insert_call_after(graph, cur, target, (cur, *args))
    name = f"fp8_scale_pos_{position}_{node.name}"
    return _insert_call_after(graph, cur, convert, (cur, torch.float32), name)


def perform_quantization(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    scale_node: torch.fx.Node,
    quant_type: torch.dtype,
    clamp_min: float,
    clamp_max: float,
    position: int,
) -> torch.fx.Node:
    convert = torch.ops.prims.convert_element_type.default
    cur = _insert_call_after(graph, scale_node, convert, (node, torch.float32))
    calls: list[tuple[torch._ops.OpOverload, Any]] = [
        (torch.ops.aten.mul.Tensor, scale_node),
        (torch.ops.aten.clamp_min.default, clamp_min),
        (torch.ops.aten.clamp_max.default, clamp_max),
    ]
    for target, arg in calls:
        cur = _insert_call_after(graph, cur, target, (cur, arg))
    name = f"fp8_quant_pos_{position}_{node.name}"
    return _insert_call_after(graph, cur, convert, (cur, quant_type), name)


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
    convert = torch.ops.prims.convert_element_type.default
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
                name = f"fp8_quant_pos_{position}_{node.name}"
                quant_node = _insert_call_after(
                    graph, insert_after, convert, (node, quant_type), name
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
    convert = torch.ops.prims.convert_element_type.default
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
                # case: use scaling, find corresponding scale node
                scale_name = "fp8_scale_" + node.name.replace("fp8_quant_", "")
                scale_node = next(
                    bwd_input for bwd_input in bw_inputs if bwd_input.name == scale_name
                )
                activation_node = _insert_call_after(
                    graph, insert_after, convert, (node, dequant_type)
                )
                divided_node = _insert_call_after(
                    graph,
                    activation_node,
                    torch.ops.aten.div.Tensor,
                    (activation_node, scale_node),
                )
                dequant_node = _insert_call_after(
                    graph, divided_node, convert, (divided_node, dequant_type)
                )
            else:
                name = "dequant_" + str(node.name)
                dequant_node = _insert_call_after(
                    graph, insert_after, convert, (node, dequant_type), name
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
            else (
                quant_bwd_module_inputs[-1].next
                if quant_bwd_module_inputs
                else next(iter(bwd_module.graph.nodes))
            )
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
            # Skip no-vc-check activations: quantization replaces the saved node
            # without propagating saved_tensor_with_no_vc_check, which would
            # shift it out of the no-vc segment.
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
