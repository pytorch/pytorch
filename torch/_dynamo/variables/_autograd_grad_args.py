"""
Helpers that inspect the ``outputs`` and ``inputs`` arguments of a traced
``torch.autograd.grad`` call.

``handle_autograd_grad`` in ``torch.py`` uses them to reject ``GradientEdge``
arguments created outside the compiled region and to collect the tensors (and
their ``grad_fn`` nodes) for its reachability check; the functorch
``_autograd_grad`` handler uses ``_collect_placeholder_nodes``.
"""

from typing import TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import is_fake_tensor
from torch.autograd.graph import GradientEdge

from .. import graph_break_hints
from ..exc import unimplemented
from .base import VariableTracker
from .user_defined import UserDefinedTupleVariable


if TYPE_CHECKING:
    from torch._custom_class_base import CustomClassBase


def _check_for_gradient_edge(var: VariableTracker, arg_name: str) -> None:
    """Check if var contains a GradientEdge from outside the compiled region.

    Used by handle_autograd_grad to reject external GradientEdge objects that
    cannot be traced through.
    """
    from .dicts import ConstDictVariable
    from .lists import BaseListVariable
    from .tuples import TupleVariable

    if isinstance(var, UserDefinedTupleVariable) and type(var.value) is GradientEdge:
        # Try to get source info for context
        source_info = var.source.name if var.source else None
        context = f"GradientEdge in {arg_name}"
        if source_info:
            context += f": {source_info}"

        unimplemented(
            gb_type="autograd.grad with external GradientEdge",
            context=context,
            explanation=(
                "torch.autograd.grad() cannot be used with GradientEdge inputs "
                "passed from outside the compiled region. The GradientEdge contains "
                "a reference to an autograd node that was created before torch.compile "
                "started tracing, so Dynamo cannot trace through its computation."
            ),
            hints=[
                "Move the autograd.grad() call outside the torch.compile region.",
                "Or use tensor inputs directly instead of GradientEdge objects.",
                *graph_break_hints.SUPPORTABLE,
            ],
        )
    elif isinstance(var, (BaseListVariable, TupleVariable)):
        for i, item in enumerate(var.items):
            _check_for_gradient_edge(item, f"{arg_name}[{i}]")
    elif isinstance(var, ConstDictVariable):
        for hash_key, item in var.items.items():
            if not hash_key.vt.is_python_constant():
                unimplemented(
                    gb_type="autograd.grad with non-constant dict key",
                    context=f"non-constant key in {arg_name}",
                    explanation="autograd.grad/backward dict inputs must have constant keys.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            key_repr = hash_key.vt.as_python_constant()
            _check_for_gradient_edge(item, f"{arg_name}[{key_repr!r}]")


def _collect_all_grad_fns(tensor: torch.Tensor) -> set[torch.autograd.graph.Node]:
    from torch._subclasses.fake_tensor import get_plain_tensors
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    grad_fns: set[torch.autograd.graph.Node] = set()

    plain_tensors: list[torch.SymInt | torch.Tensor | int | CustomClassBase] = []
    # Get all plain tensors (handles nested subclasses)
    if is_traceable_wrapper_subclass(tensor):
        get_plain_tensors(tensor, out=plain_tensors)
    else:
        plain_tensors.append(tensor)

    for t in plain_tensors:
        if not isinstance(t, torch.Tensor):
            continue

        if t.grad_fn is not None:
            grad_fns.add(t.grad_fn)

        # For views, also include the base tensor's grad_fn
        if t._base is not None and t._base.grad_fn is not None:
            grad_fns.add(t._base.grad_fn)

    return grad_fns


def _collect_tensors_with_sources(
    var: VariableTracker,
) -> list[tuple[torch.Tensor, str | None]]:
    """Extract (fake_tensor, source_name) pairs from a VariableTracker.

    Used by handle_autograd_grad to collect tensors from the outputs and inputs
    arguments for grad_fn reachability analysis.
    """
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    from .dicts import ConstDictVariable
    from .lazy import LazyVariableTracker
    from .lists import BaseListVariable
    from .tensor import TensorVariable
    from .tuples import TupleVariable

    results: list[tuple[torch.Tensor, str | None]] = []
    if isinstance(var, TensorVariable):
        fake_tensor = var.as_proxy().node.meta.get("example_value")
        if not isinstance(fake_tensor, torch.Tensor):
            raise AssertionError(
                f"Expected fake_tensor to be a torch.Tensor, got {type(fake_tensor)}"
            )
        if is_fake_tensor(fake_tensor):
            pass
        elif is_traceable_wrapper_subclass(fake_tensor):
            # For tensor subclasses (e.g. DTensor), verify the inner tensors
            # are FakeTensors but keep the original subclass for grad_fn
            # reachability analysis.
            plain: list[object] = []
            torch._subclasses.fake_tensor.get_plain_tensors(
                fake_tensor,  # pyrefly: ignore[bad-argument-type]
                out=plain,  # pyrefly: ignore[bad-argument-type]
            )
            if not all(is_fake_tensor(t) for t in plain if isinstance(t, torch.Tensor)):
                raise AssertionError(
                    f"Expected all plain tensors to be FakeTensors, got {[type(t) for t in plain]}"
                )
        else:
            raise AssertionError(
                f"Expected FakeTensor or subclass, got {type(fake_tensor)}"
            )
        source_name = var.source.name if var.source else None
        results.append((fake_tensor, source_name))
    elif isinstance(var, LazyVariableTracker):
        # Realize the lazy var to get the actual TensorVariable
        results.extend(_collect_tensors_with_sources(var.realize()))
    elif isinstance(var, (BaseListVariable, TupleVariable)):
        for item in var.items:
            results.extend(_collect_tensors_with_sources(item))
    elif isinstance(var, ConstDictVariable):
        for item in var.items.values():
            results.extend(_collect_tensors_with_sources(item))
    else:
        unimplemented(
            gb_type="autograd.grad with unsupported argument type",
            context=f"got {type(var).__name__}",
            explanation=(
                f"torch.autograd.grad() received an argument of type {type(var).__name__} "
                "which is not supported. Expected tensor or sequence of tensors."
            ),
            hints=[
                "Ensure outputs and inputs arguments are tensors or sequences of tensors.",
            ],
        )
    return results


def _collect_placeholder_nodes(var: "VariableTracker") -> list[torch.fx.Node]:
    """Recursively collect FX placeholder nodes from a VariableTracker.

    The returned placeholder nodes carry grapharg.example (real tensor) and
    example_value (FakeTensor) metadata — comparing these reveals lost
    autograd linkage (e.g., grad_fn dropped during tracing).
    See NOTE [Detecting lost autograd linkage in closure-captured tensors].
    """
    from .lazy import LazyVariableTracker
    from .lists import BaseListVariable
    from .tensor import TensorVariable
    from .tuples import TupleVariable

    result: list[torch.fx.Node] = []
    if isinstance(var, TensorVariable):
        node = var.as_proxy().node
        if node.op == "placeholder":
            result.append(node)
    elif isinstance(var, LazyVariableTracker):
        result.extend(_collect_placeholder_nodes(var.realize()))
    elif isinstance(var, (BaseListVariable, TupleVariable)):
        for item in var.items:
            result.extend(_collect_placeholder_nodes(item))
    else:
        unimplemented(
            gb_type="_autograd_grad with unsupported argument type",
            context=f"got {type(var).__name__}",
            explanation=(
                f"_autograd_grad() received an argument of type {type(var).__name__} "
                "which is not supported. Expected tensor or sequence of tensors."
            ),
            hints=[
                "Ensure outputs and inputs arguments are tensors or sequences of tensors.",
            ],
        )
    return result
