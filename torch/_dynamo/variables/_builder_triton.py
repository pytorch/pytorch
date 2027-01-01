"""
How VariableBuilder wraps sourced Triton objects: JIT functions and
autotuners, and the factories of tensor descriptors. `VariableBuilder._wrap`
decides which function to call.
"""

import types
from typing import Any

from torch._dynamo.utils import get_display_name_no_user_code

from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import AttrSource
from .base import VariableTracker
from .builder import VariableBuilder
from .functions import CreateTMADescriptorStableVariable, TritonKernelVariable


def wrap_triton_kernel(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the Triton JIT "
            f"function `{get_display_name_no_user_code(value)}`. A different kernel changes the "
            "compiled graph."
        ),
    )
    return TritonKernelVariable(
        value,
        None,  # No kernel idx provided
        None,  # No grid provided
        source=builder.source,
    )


def wrap_tensor_descriptor_from_tensor(
    builder: VariableBuilder, value: Any, descriptor_type: type[Any]
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.FUNCTION_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as `{get_display_name_no_user_code(value)}`. "
            "Replacing it changes how tensor descriptors are created."
        ),
    )
    return CreateTMADescriptorStableVariable(
        descriptor_type=descriptor_type, factory=value
    )


def wrap_tensor_descriptor_factory(
    builder: VariableBuilder, value: Any, descriptor_type: type[Any]
) -> VariableTracker:
    if isinstance(value, types.MethodType):
        install_guard(
            AttrSource(builder.source, "__func__").make_guard(
                GuardBuilder.FUNCTION_MATCH
            ),
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the "
                f"tensor-descriptor method `{get_display_name_no_user_code(value)}`. Replacing it "
                "changes descriptor creation."
            ),
        )
        owner_source = AttrSource(builder.source, "__self__")
        install_guard(
            owner_source.make_guard(GuardBuilder.ID_MATCH),
            recompile_hint=(
                f"Dynamo traced the receiver of `{strip_local_scope(builder.source.name)}` as "
                f"`{get_display_name_no_user_code(value.__self__)}`. Replacing the receiver changes "
                "which object the method operates on."
            ),
        )
        VariableTracker.build(
            builder.tx,
            value.__self__,
            owner_source,
        ).realize()
    else:
        builder.install_guards(
            GuardBuilder.FUNCTION_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the descriptor "
                f"factory `{get_display_name_no_user_code(value)}`. Replacing it changes descriptor "
                "creation."
            ),
        )
    return CreateTMADescriptorStableVariable(
        descriptor_type=descriptor_type,
        factory=value,
    )
