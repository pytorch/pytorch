from __future__ import annotations

import itertools

import torch
import torch.export
import torch.fx
from torch._subclasses import fake_tensor
from torch.export import graph_signature
from torch.onnx._internal.exporter import _decomp, _registration
from torch.onnx._internal.fx import passes


def decompose_with_registry(
    exported_program: torch.export.ExportedProgram, registry: _registration.ONNXRegistry
) -> torch.export.ExportedProgram:
    """Decompose the exported program with the given registry.

    This function is needed so it shows clearly on the profiler results.
    """
    onnx_registered_ops = set(_decomp.get_onnx_implemented_overloads(registry))
    decomp_table = _decomp.create_onnx_friendly_decomposition_table(onnx_registered_ops)
    return exported_program.run_decompositions(decomp_table)


def fold_constant_dtype_views(
    exported_program: torch.export.ExportedProgram, registry: _registration.ONNXRegistry
) -> None:
    """Inplace pass to evaluate ``tensor.view(dtype)`` on parameters, buffers and constants.

    Each result is stored as a new lifted constant. Nothing is folded when the registry
    can translate the operator, for example with a function from the user.
    """
    if registry.is_registered(torch.ops.aten.view.dtype):
        return

    signature = exported_program.graph_signature
    graph_module = exported_program.graph_module
    graph = graph_module.graph

    # The value of a mutated tensor is not constant between runs
    mutated = {
        *signature.buffers_to_mutate.values(),
        *signature.parameters_to_mutate.values(),
    }
    tensors = {**exported_program.state_dict, **exported_program.constants}
    # Names of the nodes that hold a constant tensor, with the name of that tensor
    node_to_tensor = {
        name: target
        for name, target in itertools.chain(
            signature.inputs_to_parameters.items(),
            signature.inputs_to_buffers.items(),
            signature.inputs_to_lifted_tensor_constants.items(),
        )
        # Constants of nested subgraphs are in the signature but not in constants.
        # Fake and meta tensors have no value yet.
        if target in tensors
        and target not in mutated
        and not fake_tensor.is_fake(tensors[target])
        and not tensors[target].is_meta
    }

    # New constants are placed before the user inputs, like in torch.export
    position = next(
        (
            i
            for i, spec in enumerate(signature.input_specs)
            if spec.kind == graph_signature.InputKind.USER_INPUT
        ),
        len(signature.input_specs),
    )
    last_placeholder = list(graph.nodes)[position - 1]

    folded: dict[tuple[str, torch.dtype], torch.fx.Node] = {}
    new_constants: dict[str, torch.Tensor] = {}
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in {
            torch.ops.aten.view.dtype,
            torch.ops.aten.detach.default,
        }:
            continue
        source = node_to_tensor.get(node.args[0].name)
        if source is None:
            continue
        if node.target == torch.ops.aten.detach.default:
            # torch.export adds a detach after each view
            node_to_tensor[node.name] = source
            continue

        dtype = node.args[1]
        placeholder = folded.get((source, dtype))
        if placeholder is None:
            target = f"{source}_{str(dtype).removeprefix('torch.')}"
            while target in tensors:
                target += "_"
            with graph.inserting_after(last_placeholder):
                placeholder = graph.placeholder(f"c_{target.replace('.', '_')}")
            placeholder.target = placeholder.name
            placeholder.meta["val"] = node.meta["val"]
            signature.input_specs.insert(
                position,
                graph_signature.InputSpec(
                    kind=graph_signature.InputKind.CONSTANT_TENSOR,
                    arg=graph_signature.TensorArgument(name=placeholder.name),
                    target=target,
                ),
            )
            position += 1
            last_placeholder = placeholder
            tensors[target] = new_constants[target] = (
                tensors[source].detach().view(dtype)
            )
            node_to_tensor[placeholder.name] = target
            folded[source, dtype] = placeholder

        with graph_module._set_replace_hook(signature.get_replace_hook()):
            node.replace_all_uses_with(placeholder)
        graph.erase_node(node)

    if new_constants:
        # Create a new dict because it can be shared with the original program
        exported_program._constants = {**exported_program.constants, **new_constants}
        graph_module.recompile()


def insert_type_promotion_nodes(
    graph_module: torch.fx.GraphModule,
) -> None:
    """Inplace pass to insert explicit type promotion nodes, recursively through nested modules."""
    for module in graph_module.modules():
        if not isinstance(module, torch.fx.GraphModule):
            raise AssertionError(f"Expected GraphModule, got {type(module)}")
        passes.InsertTypePromotion(module).run()


def remove_assertion_nodes(graph_module: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Remove all assertion and check nodes from the FX graph"""
    aten_assertion_targets = {
        torch.ops.aten.sym_constrain_range_for_size.default,
        torch.ops.aten._assert_async.default,
        torch.ops.aten._assert_async.msg,
        torch.ops.aten._assert_scalar.default,
        torch.ops.aten._assert_tensor_metadata.default,
    }
    for gm in graph_module.modules():
        for node in gm.graph.nodes:  # type: ignore[union-attr]
            if node.op == "call_function" and node.target in aten_assertion_targets:
                gm.graph.erase_node(node)  # type: ignore[operator, union-attr]
        gm.recompile()  # type: ignore[operator]
    return graph_module
