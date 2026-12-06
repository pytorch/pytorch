from __future__ import annotations

import torch
import torch.export
import torch.fx
from torch.onnx._internal.exporter import _decomp, _registration
from torch.onnx._internal.fx import passes


_WINDOW_FACTORY_OPS = frozenset(
    {
        torch.ops.aten.hamming_window.default,
        torch.ops.aten.hamming_window.periodic,
        torch.ops.aten.hamming_window.periodic_alpha,
        torch.ops.aten.hamming_window.periodic_alpha_beta,
        torch.ops.aten.blackman_window.default,
        torch.ops.aten.blackman_window.periodic,
        torch.ops.aten.bartlett_window.default,
        torch.ops.aten.bartlett_window.periodic,
        torch.ops.aten.kaiser_window.default,
        torch.ops.aten.kaiser_window.periodic,
        torch.ops.aten.kaiser_window.beta,
    }
)


def decompose_with_registry(
    exported_program: torch.export.ExportedProgram, registry: _registration.ONNXRegistry
) -> torch.export.ExportedProgram:
    """Decompose the exported program with the given registry.

    This function is needed so it shows clearly on the profiler results.
    """
    onnx_registered_ops = set(_decomp.get_onnx_implemented_overloads(registry))
    decomp_table = _decomp.create_onnx_friendly_decomposition_table(onnx_registered_ops)
    # Materialize captured output dtypes on window factory nodes before
    # run_decompositions so a later torch.set_default_dtype change cannot alter
    # the dtype captured during torch.export.
    saved_kwargs: list[tuple[torch.fx.Node, dict]] = []
    for gm in exported_program.graph_module.modules():
        if not isinstance(gm, torch.fx.GraphModule):
            continue
        for node in gm.graph.nodes:
            if (
                node.op == "call_function"
                and node.target in _WINDOW_FACTORY_OPS
                and node.kwargs.get("dtype") is None
            ):
                meta_val = node.meta.get("val")
                if isinstance(meta_val, torch.Tensor):
                    saved_kwargs.append((node, dict(node.kwargs)))
                    node.kwargs = {**node.kwargs, "dtype": meta_val.dtype}
    try:
        return exported_program.run_decompositions(decomp_table)
    finally:
        for node, orig_kwargs in saved_kwargs:
            node.kwargs = orig_kwargs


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
