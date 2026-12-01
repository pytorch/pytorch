# mypy: allow-untyped-defs
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from torch.onnx._internal._lazy_import import onnx_ir as ir
from torch.onnx._internal.exporter import _constants, _errors


if TYPE_CHECKING:
    from collections.abc import Sequence


# The opset domain for ONNX operators
_ONNX_DOMAIN = ""

logger = logging.getLogger(__name__)


def rename_inputs(model: ir.Model, new_names: Sequence[str]) -> None:
    unique_names = frozenset(new_names)
    if len(unique_names) != len(new_names):
        seen = set()
        duplicates = []
        for name in new_names:
            if name in seen:
                duplicates.append(name)
            seen.add(name)
        raise ValueError(f"Input names cannot be duplicated: {duplicates}")

    for input, new_name in zip(model.graph.inputs, new_names):
        input.metadata_props["pkg.torch.onnx.original_node_name"] = str(input.name)
        input.name = new_name


def rename_outputs(model: ir.Model, new_names: Sequence[str]) -> None:
    unique_names = frozenset(new_names)
    if len(unique_names) != len(new_names):
        seen = set()
        duplicates = []
        for name in new_names:
            if name in seen:
                duplicates.append(name)
            seen.add(name)
        raise ValueError(f"Output names cannot be duplicated: {duplicates}")

    for output, new_name in zip(model.graph.outputs, new_names):
        output.metadata_props["pkg.torch.onnx.original_node_name"] = str(output.name)
        output.name = new_name


def _all_values(model: ir.Model):
    """Yield all values in a model."""
    # Yield all values in the model
    yield from model.graph.inputs
    yield from model.graph.initializers.values()
    for node in ir.traversal.RecursiveGraphIterator(model.graph):
        yield from node.outputs
    # Yield all values in functions
    for function in model.functions.values():
        yield from function.inputs
        for node in ir.traversal.RecursiveGraphIterator(function):
            yield from node.outputs


def _replace_names(shape_expr: str, rename_mapping: dict[str, str]) -> str:
    """Replace all known names in a shape expression with new names."""
    for old_name, new_name in rename_mapping.items():
        shape_expr = re.sub(
            rf"(?<!\w){re.escape(old_name)}(?!\w)", new_name, shape_expr
        )
    return shape_expr


def rename_axis(
    model: ir.Model, rename_mapping: dict[str | ir.SymbolicDim, str]
) -> None:
    """Rename dynamic axes in a model according to the specified dynamic_axes names."""

    # Create a mapping from string to string for easier replacement
    string_mapping: dict[str, str] = {}
    for key, value in tuple(rename_mapping.items()):
        if isinstance(key, ir.SymbolicDim):
            if isinstance(key.value, str):
                string_mapping[key.value] = value
            else:
                raise ValueError(
                    f"Invalid SymbolicDim value in rename_mapping: {key.value!r}. "
                    "Expected str."
                )
        elif isinstance(key, str):
            string_mapping[key] = value
        else:
            raise ValueError(
                f"Invalid key type in rename_mapping: {type(key)}({key!r}). Expected "
                "str or ir.SymbolicDim."
            )

    # NOTE: Mapping needs to be sorted by length because the shape expression
    # could have multiple ways to be expressed, for example,
    # {"s1": sequence_length, "s11": "past_sequence_length", "s1 + s11": "masked_sequence_length"}
    # We prefer the replacement starts from the longest match.
    sorted_rename_mapping = dict(
        sorted(string_mapping.items(), key=lambda item: len(item[0]), reverse=True)
    )
    for value in _all_values(model):
        if value.shape is None:
            continue
        new_shape = []
        changed = False
        for dim in value.shape:
            if not isinstance(dim, ir.SymbolicDim):
                new_shape.append(dim)
                continue
            dim_name = dim.value
            if dim_name in sorted_rename_mapping:
                new_shape.append(sorted_rename_mapping[dim_name])
                changed = True
            elif dim_name is not None:
                # For example: "2*s1", "s1+1", "s1-1", "s1*s2", "s1/s2"
                new_name = _replace_names(dim_name, sorted_rename_mapping)
                new_shape.append(new_name)
                if new_name != dim_name:
                    changed = True
            else:
                new_shape.append(None)
        if changed:
            value.shape = ir.Shape(new_shape)


def _maybe_set_opset_version(
    opset_imports: dict[str, int], domain: str, version: int | None
) -> None:
    """Set the opset version for the domain."""
    if domain in opset_imports and opset_imports[domain] != 1:
        # Already set
        return
    if domain == _ONNX_DOMAIN:
        opset_imports[domain] = _constants.TORCHLIB_OPSET
        return
    if version is None:
        # We don't know the opset version, so set it to 1
        # This is valid for the custom function domains like "pkg.torch.__subgraph__"
        opset_imports[domain] = 1
        return
    # Set the known opset version for the domain
    opset_imports[domain] = version


def add_opset_imports(model: ir.Model) -> None:
    """Collect all opsets used and add opset imports to the model and functions."""
    for node in ir.traversal.RecursiveGraphIterator(model.graph):
        domain = node.domain
        _maybe_set_opset_version(model.opset_imports, domain, node.version)

    for function in model.functions.values():
        for node in ir.traversal.RecursiveGraphIterator(function):
            domain = node.domain
            _maybe_set_opset_version(function.opset_imports, domain, node.version)
        for domain, version in function.opset_imports.items():
            # Add all opsets used in the function to the model, because ONNX Runtime
            # does not handle adding the opset imports to the model after inlining during inference.
            # This should happen after all opsets are collected for the function from its nodes.
            _maybe_set_opset_version(model.opset_imports, domain, version)


# Reduce operators that gained the `noop_with_empty_axes` attribute in opset 18.
# The attribute is not defined by the schemas of earlier opsets.
_REDUCE_OPS_WITH_NOOP_WITH_EMPTY_AXES = frozenset(
    {
        "ReduceLogSumExp",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceSum",
    }
)

_NOOP_WITH_EMPTY_AXES_OPSET = 18


def _axes_is_non_empty_constant(node: ir.Node) -> bool:
    """Return True if the reduction axes are a non-empty constant tensor."""
    if len(node.inputs) < 2:
        return False
    axes_value = node.inputs[1]
    if axes_value is None:
        return False
    axes = axes_value.const_value
    return axes is not None and axes.size > 0


def drop_noop_with_empty_axes_below_opset_18(model: ir.Model) -> None:
    """Drop `noop_with_empty_axes` from Reduce nodes targeting opsets below 18.

    The exporter builds the model at opset 18, where the Reduce operators define
    `noop_with_empty_axes`, and then down-converts it to the requested opset. The
    version converter keeps the attribute, but the schemas of opsets below 18 do
    not define it, so the exported file fails `onnx.checker.check_model` and
    cannot be loaded by ONNX Runtime (pytorch/pytorch#206988).

    Dropping the attribute preserves semantics when it is 0: with empty axes it
    means "reduce over all axes", which is also what opsets below 18 do with
    empty axes. When it is 1 and the axes may be empty, dropping it would turn a
    no-op into a full reduction, so the conversion fails loudly instead of
    producing a model with different semantics.
    """
    target_version = model.opset_imports.get(_ONNX_DOMAIN)
    if target_version is None or target_version >= _NOOP_WITH_EMPTY_AXES_OPSET:
        return
    for graph in [model.graph, *model.functions.values()]:
        for node in ir.traversal.RecursiveGraphIterator(graph):
            if (
                node.domain != _ONNX_DOMAIN
                or node.op_type not in _REDUCE_OPS_WITH_NOOP_WITH_EMPTY_AXES
                or "noop_with_empty_axes" not in node.attributes
            ):
                continue
            attr = node.attributes["noop_with_empty_axes"]
            if attr.is_ref():
                raise _errors.ConversionError(
                    f"Cannot convert {node.op_type} node '{node.name}' to opset "
                    f"{target_version}: its noop_with_empty_axes attribute is a "
                    "reference, so the exporter cannot verify that dropping it "
                    "preserves semantics. Export at opset 18 or later instead."
                )
            if attr.value == 0 or _axes_is_non_empty_constant(node):
                del node.attributes["noop_with_empty_axes"]
            else:
                raise _errors.ConversionError(
                    f"Cannot convert {node.op_type} node '{node.name}' to opset "
                    f"{target_version}: it sets noop_with_empty_axes=1 with axes "
                    "that may be empty, which cannot be represented below opset 18. "
                    "Export at opset 18 or later instead."
                )
