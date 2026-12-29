"""
Handlers for functions that ask if PyTorch is tracing or compiling, or that
wrap a function to compile it.
"""

import functools
from collections.abc import Callable
from typing import Any, TYPE_CHECKING, TypeVar

import torch

from .. import graph_break_hints
from ..exc import unimplemented
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

V = TypeVar("V")

registry = TorchHandlerRegistry()
register = registry.register


@functools.cache
def tracing_state_functions() -> dict[Callable[[], Any], bool | None]:
    # Defined as a function to avoid circular import like torch.onnx
    return {
        torch.jit.is_scripting: False,
        torch.jit.is_tracing: False,
        torch._C._get_tracing_state: None,
        torch._C._is_tracing: False,
        torch.fx._symbolic_trace.is_fx_tracing: False,
        torch.fx._symbolic_trace.is_fx_symbolic_tracing: False,
        torch.onnx.is_in_onnx_export: False,
        # pyrefly: ignore [deprecated]
        torch._dynamo.external_utils.is_compiling: True,
        # pyrefly: ignore [deprecated]
        torch._utils.is_compiling: True,
        torch.compiler.is_compiling: True,
        torch.compiler.is_dynamo_compiling: True,
        torch.compiler.is_exporting: True,
        torch._dynamo.eval_frame._is_in_optimized_module: True,
        # Look into https://github.com/pytorch/pytorch/pull/164721 why this is
        # turned to True for Dynamo.
        torch.nn.modules.activation._is_make_fx_tracing: True,
    }


@register(*tracing_state_functions())
def handle_tracing_state_functions(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if args:
        raise AssertionError(f"Tracing state functions expect no args, got {len(args)}")
    if kwargs:
        raise AssertionError(
            f"Tracing state functions expect no kwargs, got {len(kwargs)}"
        )
    # See: https://github.com/pytorch/pytorch/issues/110765
    if self.value in (
        # pyrefly: ignore [deprecated]
        torch._utils.is_compiling,
        # pyrefly: ignore [deprecated]
        torch._dynamo.external_utils.is_compiling,
        torch.compiler.is_compiling,
        torch.compiler.is_dynamo_compiling,
        torch.compiler.is_exporting,
        torch._dynamo.eval_frame._is_in_optimized_module,
    ):
        tx.mark_inconsistent_side_effects()
    # Read dynamically: the cached dict always has True, but
    # is_exporting() should only be True during torch.export.
    if self.value is torch.compiler.is_exporting:
        return VariableTracker.build(tx, torch.compiler.is_exporting())
    return VariableTracker.build(tx, tracing_state_functions()[self.value])


@register(torch.compile)
def handle_torch_compile(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if len(args) == 1:
        # torch.compile is a no-op in dynamo
        return args[0]

    unimplemented(
        gb_type="torch.compile call with > 1 args",
        context=f"args={args}, kwargs={kwargs}",
        explanation="Attempted to call `torch.compile` with > 1 args. Dynamo does not support this.",
        hints=[
            "Remove the torch.compile call or its additional args.",
            *graph_break_hints.SUPPORTABLE,
        ],
    )


@register(torch.library.wrap_triton, torch._library.capture_triton)
def handle_wrap_triton(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if len(args) == 1:
        # wrap_triton / capture_triton is a no-op in dynamo
        return args[0]

    unimplemented(
        gb_type="torch.library.wrap_triton call with > 1 args",
        context=f"args={args}, kwargs={kwargs}",
        explanation="Attempted to call `wrap_triton`/`capture_triton`"
        " with > 1 args. Dynamo does not support this.",
        hints=[
            "Remove the wrap_triton/capture_triton call or its additional args.",
            *graph_break_hints.SUPPORTABLE,
        ],
    )


@register(torch.jit.annotate)
def handle_jit_annotate(
    self, tx: "InstructionTranslatorBase", the_type: Any, the_value: V
) -> V:
    return the_value
