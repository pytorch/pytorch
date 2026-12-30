"""
What ``GuardBuilder.TENSOR_MATCH`` (``torch/_dynamo/guards.py``) checks of a
tensor: its sizes and strides as concrete values, whether its device index is
guarded as the current device, the code part that names all of it, and the
dimension markings (``mark_dynamic`` and the like) it was compiled with.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import torch
from torch._dynamo.source import GradSource, NumpyTensorSource
from torch.fx.experimental.sym_node import SymNode
from torch.fx.experimental.symbolic_shapes import (
    _get_placeholder_expr,
    has_free_unbacked_symbols,
    is_symbolic,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch._C import DispatchKeySet
    from torch._guards import Guard


def convert_int_to_concrete_values(dim: Any) -> int | None:
    if dim is None:
        return None
    if not is_symbolic(dim):
        return dim
    else:
        if not isinstance(dim, torch.SymInt):
            raise AssertionError(f"Expected torch.SymInt, got {type(dim)}")
        node = dim.node
        if isinstance(node, SymNode) and node.shape_env is not None:
            expr = _get_placeholder_expr(node)
            # An unbacked input dim refined to a constant (e.g. by
            # torch._check(x.shape[0] == 1)) stays None, so TENSOR_MATCH does not
            # check it and the runtime assert enforces the value instead.
            if expr.is_Symbol and has_free_unbacked_symbols(expr):
                return None
        return node.maybe_as_int()


def convert_to_concrete_values(size_or_stride: Sequence[Any]) -> list[int | None]:
    return [convert_int_to_concrete_values(dim) for dim in size_or_stride]


def _guard_device_index_is_current(
    value: torch.Tensor, compile_on_one_rank: bool
) -> bool:
    """Whether this tensor's device index may be guarded as "the current device".

    Only under compile_on_one_rank, and only for an accelerator tensor. There the
    index is just the compiling rank's and carries no information: any tensor on a
    different accelerator was already refused while tracing, by
    _coor_check_tensor_device. cpu is left alone -- it is portable across ranks
    already, and its index is not a rank identity. Outside CooR several accelerator
    devices can legitimately be live at once, so there the index stays pinned.

    *compile_on_one_rank* comes from the traced graph's recorded state, not from the
    ambient config. Loading a serialized guard rebuilds it through here, and the two
    kinds of guard are not interchangeable: a relaxed one reloaded with CooR off
    would be rebuilt pinned and reject the very device it was saved to accept, and a
    pinned one reloaded with CooR on would be rebuilt relaxed and accept a device it
    was saved to reject.

    This deliberately does not compare against the current index. Guards are rebuilt
    when a serialized state is loaded on another rank, where the saved tensor carries
    the *saving* rank's device; anything derived from that comparison would be the
    wrong answer there. Keyed on the device type alone, the answer is the same on
    every rank, so there is nothing to record and replay.
    """
    if not compile_on_one_rank:
        return False
    acc = torch.accelerator.current_accelerator()
    return acc is not None and value.device.type == acc.type


def get_tensor_guard_code_part(
    value: torch.Tensor,
    name: str,
    sizes: list[int | None],
    strides: list[int | None],
    pytype: type,
    dispatch_keys: DispatchKeySet,
    device_index_is_current: bool = False,
) -> str:
    dispatch_key = (
        dispatch_keys | torch._C._dispatch_tls_local_include_set()
    ) - torch._C._dispatch_tls_local_exclude_set()
    dtype = value.dtype
    # Render the relaxed form as "current" so diagnostics describe the
    # rank-relative runtime check rather than the compiling rank's device index.
    device_index: int | str | None = (
        "current" if device_index_is_current else value.device.index
    )
    requires_grad = value.requires_grad
    grad_dtype = torch._C._get_output_grad_dtype(value) if requires_grad else dtype
    grad_info = f", grad_dtype={grad_dtype}" if grad_dtype != dtype else ""
    guard_str = (
        f"check_tensor({name}, {pytype.__qualname__}, {dispatch_key}, {dtype}, "
        f"device={device_index}, requires_grad={requires_grad}{grad_info}, size={sizes}, stride={strides})"
    )
    return guard_str


def needs_grad_dtype_guard_on_id(value: torch.Tensor) -> bool:
    # A view keeps its identity across a rebase. Check it first because
    # reading is_leaf on a stale view can replay its history.
    return value.requires_grad and (value._is_view() or not value.is_leaf)


def _grad_dtype_guard_code(name: str, dtype: torch.dtype | None) -> str:
    expr = f"torch._C._get_output_grad_dtype({name})"
    return f"{expr} is None" if dtype is None else f"str({expr}) == {str(dtype)!r}"


def match_on_id_for_tensor(guard: Guard) -> bool:
    source = guard.originating_source
    # For numpy tensors, always use TENSOR_MATCH because __from_numpy leads
    # to a new tensor every time and therefore id differs.
    if isinstance(source, NumpyTensorSource):
        return False

    if guard.is_specialized_nn_module():
        return True

    return source.is_dict_key() and not isinstance(source, GradSource)


def dimension_marking_guard_parts(
    value: torch.Tensor, tensor_name: str, guard_tree_values: dict[int, Any] | None
) -> tuple[dict[str, set[int]], list[str], dict[str, tuple[Any, str]], list[str]]:
    """The markings a tensor was compiled with, the ones it lacks, the values
    compared under a gate attribute, and the code parts of the guard on them;
    see [Note: Dimension Marking Guards] in guards.py. A marking read is put
    into guard_tree_values when given."""
    code: list[str] = []
    dim_marking_attrs = (
        "_dynamo_dynamic_indices",
        "_dynamo_weak_dynamic_indices",
        "_dynamo_unbacked_indices",
        "_dynamo_strict_unbacked_indices",
        "_dynamo_static_indices",
    )

    def read_marking(attr_name: str) -> Any:
        marking = getattr(value, attr_name, None)
        if guard_tree_values is not None and marking is not None:
            guard_tree_values[id(marking)] = marking
        return marking

    expected_attrs: dict[str, set[int]] = {}
    absent_attrs: list[str] = []
    for attr_name in dim_marking_attrs:
        if hasattr(value, attr_name):
            expected_attrs[attr_name] = read_marking(attr_name)
            code_part = f"((getattr({tensor_name}, '{attr_name}', set()).issubset({expected_attrs[attr_name]!r})) if hasattr({tensor_name}, '{attr_name}') else True)"
            code.append(code_part)
        else:
            absent_attrs.append(attr_name)
            code_part = f"hasattr({tensor_name}, '{attr_name}') == False"
            code.append(code_part)

    # Dependent attributes: compared by value, and only when their gate
    # attribute is present.
    dependent_attrs: dict[str, tuple[Any, str]] = {}
    gated_attrs = (
        (
            "_dynamo_unbacked_indices",
            ("_dynamo_shape_ids", "_dynamo_unbacked_bounds"),
        ),
        ("_has_dynamo_dim_marking", ("_dynamo_dynamic_range",)),
    )
    for gate_attr, dep_attr_names in gated_attrs:
        if not hasattr(value, gate_attr):
            continue
        for attr_name in dep_attr_names:
            attr_value = read_marking(attr_name)
            dependent_attrs[attr_name] = (attr_value, gate_attr)
            code_part = f"((getattr({tensor_name}, '{attr_name}', None) == {attr_value!r}) if hasattr({tensor_name}, '{gate_attr}') else True)"
            code.append(code_part)
    return expected_attrs, absent_attrs, dependent_attrs, code
