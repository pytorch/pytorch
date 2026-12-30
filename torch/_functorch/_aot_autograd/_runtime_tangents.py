"""
The checks and conversions that a compiled backward applies to each incoming gradient.
The backward was traced for a certain subclass type and memory format, which the real
gradients don't always have.
"""

from typing import Any, TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import is_fake_tensor
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from .descriptors import AOTInput
from .schemas import MemoryFormatMeta, OpaqueMeta, PlainTensorMeta, SubclassCreationMeta


if TYPE_CHECKING:
    from collections.abc import Sequence


def coerce_to_expected_memory_format(
    x: torch.Tensor, memory_format: MemoryFormatMeta
) -> torch.Tensor:
    if memory_format.memory_format is not None:
        # Coerce to torch.memory_format
        if not x.is_contiguous(memory_format=memory_format.memory_format):
            x = x.contiguous(memory_format=memory_format.memory_format)
        return x

    expected_size = memory_format.size
    if expected_size is None:
        raise AssertionError("memory_format.size must not be None")
    expected_stride = memory_format.stride
    if expected_stride is None:
        raise AssertionError("memory_format.stride must not be None")
    # Expected size and stride are static ints
    # ok to use == to compare runtime tensor strides and shapes

    if x.shape == expected_size and x.stride() == expected_stride:
        # Runtime tangent size and stride are the same as expected, no need to coerce
        return x

    # Empty_strided creates a raw Tensor.
    # We are guaranteed that only raw Tensors has expected size and stride.
    # Subclasses have only expected memory_format.
    restrided = torch.empty_strided(
        size=expected_size,
        stride=expected_stride,
        dtype=x.dtype,
        device=x.device,
        layout=x.layout,
        requires_grad=x.requires_grad,
    )
    restrided.copy_(x)
    return restrided


def _tangent_metadata_error(
    expected_type: type | None,
    expected_meta: object,
    runtime_type: type,
    runtime_meta: object,
    orig_x: torch.Tensor,
    tangent_idx: int | None,
    tangent_desc: AOTInput | None,
    compile_id_str: str | None,
    tangent_stack_trace: str | None,
) -> RuntimeError:
    expected_subclass_got_plain_tensor = (
        expected_type is not None
        and expected_type is not torch.Tensor
        and runtime_type is torch.Tensor
    )
    if expected_subclass_got_plain_tensor:
        tangent_msg = ""
        if tangent_idx is not None:
            tangent_msg = f" (tangent index: {tangent_idx})"

        output_hint = ""
        if tangent_desc is not None:
            from .descriptors import PlainAOTOutput, TangentAOTInput

            if isinstance(tangent_desc, TangentAOTInput) and isinstance(
                tangent_desc.output, PlainAOTOutput
            ):
                idx = tangent_desc.output.idx
                output_hint = f"\n\nThe problematic output is: forward output at index {idx} (0-indexed)"
            else:
                output_hint = f"\n\nThe problematic output is: {tangent_desc.expr()}"

        graph_hint = ""
        if compile_id_str is not None:
            graph_hint = (
                f"\n\nThis error occurred in compiled graph [{compile_id_str}]."
            )

        stack_trace_hint = ""
        if tangent_stack_trace is not None:
            stack_trace_hint = (
                f"\n\nThe forward output was created here:\n{tangent_stack_trace}"
            )

        return RuntimeError(
            f"""
During the backward, we encountered a tensor subclass where we guessed its
metadata incorrectly.
Expected a {expected_type.__name__} tangent but got a plain Tensor{tangent_msg}.
This happens when a compiled function returns multiple outputs that
require gradients, but .backward() is only called on some of them.
To fix: call .detach() on forward outputs you don't need gradients for.{output_hint}{graph_hint}{stack_trace_hint}

This error is also more likely to occur if your compiled model is suffering
from a large number of graph breaks. For more advice on finding and fixing
graph breaks, see:
https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.graph_breaks_index.html

For more info about this error, see:
https://github.com/pytorch/pytorch/issues/172556"""
        )
    else:
        return RuntimeError(
            f"""
During the backward, we encountered a tensor subclass where we guessed its
metadata incorrectly.
Expected: {expected_meta} (type {expected_type}),
got: {runtime_meta} (type {runtime_type}), shape: {orig_x.shape}.
Your tensor subclass must implement __coerce_same_metadata_as_tangent__."""
        )


def process_runtime_tangent(
    x: Any,
    meta: PlainTensorMeta | SubclassCreationMeta,
    tangent_idx: int | None = None,
    tangent_desc: AOTInput | None = None,
    compile_id_str: str | None = None,
    tangent_stack_trace: str | None = None,
) -> tuple[Any, list[Any]]:
    if not isinstance(x, torch.Tensor):
        return x, [x]

    if is_fake_tensor(x):
        if not meta.memory_format:
            raise AssertionError("meta.memory_format must not be None for FakeTensor")
        x = coerce_to_expected_memory_format(x, meta.memory_format)
        return x, [x]

    expected_type: type | None = torch.Tensor
    expected_meta = None
    if isinstance(meta, SubclassCreationMeta):
        expected_type = meta.original_subclass_type
        expected_meta = meta.meta

    runtime_type = type(x)
    # When we're inside compiled autograd's AOTDispatcher step,
    # regular Tensors look like FunctionalTensors.
    # Tensor subclasses still look like Tensor subclasses though.
    if isinstance(x, torch._subclasses.functional_tensor.FunctionalTensor):
        runtime_type = torch.Tensor

    runtime_meta = None
    runtime_subclass_keys: Sequence[str] = []

    if is_traceable_wrapper_subclass(x):
        runtime_subclass_keys, runtime_meta = x.__tensor_flatten__()

    def maybe_coerce(x: torch.Tensor) -> torch.Tensor | None:
        same_type: bool = expected_type == runtime_type
        same_meta: bool = expected_meta == runtime_meta

        if same_type and same_meta:
            return x

        if not hasattr(x, "__coerce_same_metadata_as_tangent__"):
            return None

        if same_type:
            # Backward Compatibility, as some Subclass impls can have original 1-arg function.
            return x.__coerce_same_metadata_as_tangent__(expected_meta)

        return x.__coerce_same_metadata_as_tangent__(expected_meta, expected_type)

    # Coerce to expected type and metadata
    orig_x = x
    x = maybe_coerce(x)
    if x is None:
        raise _tangent_metadata_error(
            expected_type,
            expected_meta,
            runtime_type,
            runtime_meta,
            orig_x,
            tangent_idx,
            tangent_desc,
            compile_id_str,
            tangent_stack_trace,
        )

    # Coerce to expected memory format
    if not meta.memory_format:
        raise AssertionError("meta.memory_format must not be None")
    x = coerce_to_expected_memory_format(x, meta.memory_format)

    if not is_traceable_wrapper_subclass(x):
        return x, [x]

    if not isinstance(meta, SubclassCreationMeta):
        raise AssertionError(f"expected SubclassCreationMeta, got {type(meta)}")
    if orig_x is not x:
        runtime_subclass_keys = x.__tensor_flatten__()[0]

    if len(meta.attrs) != len(runtime_subclass_keys):
        raise AssertionError(
            f"expected len(meta.attrs) == len(runtime_subclass_keys), "
            f"got {len(meta.attrs)} != {len(runtime_subclass_keys)}"
        )
    leaves = []
    for attr, attr_meta in meta.attrs.items():
        if isinstance(attr_meta, OpaqueMeta):
            # Opaques aren't differentiable but occupy a flat arg slot.
            leaves.append(getattr(x, attr))
            continue
        elem = getattr(x, attr)
        new_elem, elem_leaves = process_runtime_tangent(elem, attr_meta)
        if new_elem is not elem:
            setattr(x, attr, new_elem)
        leaves.extend(elem_leaves)

    return x, leaves
