"""
Handlers for functions that read or change global state of PyTorch: grad mode,
inference mode, autocast, the levels of functorch and forward AD, and determinism.
"""

from typing import Any, NoReturn, TYPE_CHECKING

import torch
from torch._guards import Guard

from .. import graph_break_hints
from ..exc import unimplemented
from ..guards import GuardBuilder, install_guard
from ..source import GlobalStateSource
from . import ConstantVariable, GradModeVariable, InferenceModeVariable
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker
from .torch import FuncTorchInterpreterVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


@register(torch.is_inference_mode_enabled)
def handle_is_inference_mode_enabled(self, tx: "InstructionTranslatorBase") -> NoReturn:
    unimplemented(
        gb_type="Encountered torch.is_inference_mode_enabled during tracing",
        context="",
        explanation="torch.is_inference_mode_enabled() is not supported",
        hints=[
            *graph_break_hints.FUNDAMENTAL,
            *graph_break_hints.INFERENCE_MODE,
        ],
    )


@register(torch.is_grad_enabled)
def handle_is_grad_enabled(self, tx: "InstructionTranslatorBase") -> ConstantVariable:
    install_guard(GradModeVariable._guards_singleton)
    return VariableTracker.build(tx, torch.is_grad_enabled())


@register(torch.autograd.grad_mode._enter_inference_mode)
def handle_enter_inference_mode(
    self, tx: "InstructionTranslatorBase", mode: VariableTracker
) -> InferenceModeVariable:
    ctx = InferenceModeVariable.create(tx, mode.as_python_constant())
    ctx.enter(tx)
    return ctx


@register(torch.autograd.grad_mode._exit_inference_mode)
def handle_exit_inference_mode(
    self, tx: "InstructionTranslatorBase", mode: InferenceModeVariable
) -> VariableTracker:
    return mode.exit(tx)


@register(torch.use_deterministic_algorithms)
def handle_use_deterministic_algorithms(
    self,
    tx: "InstructionTranslatorBase",
    mode: Any,
    warn_only: VariableTracker | bool = False,
) -> VariableTracker:
    value = mode.as_python_constant()
    warn_only_value = (
        warn_only.as_python_constant()
        if isinstance(warn_only, VariableTracker)
        else warn_only
    )
    tx.output.create_node(
        "call_function",
        torch._C._set_deterministic_algorithms,
        (value,),
        {"warn_only": warn_only_value},
    )
    torch._C._set_deterministic_algorithms(value, warn_only=warn_only_value)
    return ConstantVariable.create(None)


@register(torch.autocast_increment_nesting)
def handle_autocast_increment_nesting(
    self, tx: "InstructionTranslatorBase"
) -> VariableTracker:
    tx.output.create_node("call_function", torch.autocast_increment_nesting, (), {})
    prev = torch.autocast_increment_nesting()
    tx.output.add_cleanup_hook(lambda: torch.autocast_decrement_nesting())
    return VariableTracker.build(tx, prev)


@register(torch.autocast_decrement_nesting)
def handle_autocast_decrement_nesting(
    self, tx: "InstructionTranslatorBase"
) -> VariableTracker:
    tx.output.create_node("call_function", torch.autocast_decrement_nesting, (), {})
    prev = torch.autocast_decrement_nesting()
    tx.output.add_cleanup_hook(lambda: torch.autocast_increment_nesting())
    return VariableTracker.build(tx, prev)


@register(torch.set_autocast_enabled)
def handle_set_autocast_enabled(
    self,
    tx: "InstructionTranslatorBase",
    device_type: VariableTracker,
    enabled: VariableTracker,
) -> VariableTracker:
    tx.output.create_node(
        "call_function",
        torch.set_autocast_enabled,
        (device_type.as_proxy(), enabled.as_proxy()),
    )
    dev_py_const = device_type.as_python_constant()
    prev = torch.is_autocast_enabled(dev_py_const)
    torch.set_autocast_enabled(dev_py_const, enabled.as_python_constant())
    tx.output.add_cleanup_hook(lambda: torch.set_autocast_enabled(dev_py_const, prev))
    return ConstantVariable.create(None)


@register(torch.set_autocast_dtype)
def handle_set_autocast_dtype(
    self,
    tx: "InstructionTranslatorBase",
    device_type: VariableTracker,
    dtype: VariableTracker,
) -> VariableTracker:
    tx.output.create_node(
        "call_function",
        torch.set_autocast_dtype,
        (device_type.as_proxy(), dtype.as_proxy()),
    )
    dev_py_const = device_type.as_python_constant()
    prev = torch.get_autocast_dtype(dev_py_const)
    torch.set_autocast_dtype(dev_py_const, dtype.as_python_constant())
    tx.output.add_cleanup_hook(lambda: torch.set_autocast_dtype(dev_py_const, prev))
    return ConstantVariable.create(None)


@register(torch.set_autocast_cache_enabled)
def handle_set_autocast_cache_enabled(
    self, tx: "InstructionTranslatorBase", enabled: VariableTracker
) -> VariableTracker:
    tx.output.create_node(
        "call_function", torch.set_autocast_cache_enabled, (enabled.as_proxy(),)
    )
    prev = torch.is_autocast_cache_enabled()
    torch.set_autocast_cache_enabled(enabled.as_python_constant())
    tx.output.add_cleanup_hook(lambda: torch.set_autocast_cache_enabled(prev))
    return ConstantVariable.create(None)


@register(torch._functorch.predispatch._jvp_increment_nesting)
def handle_jvp_increment_nesting(
    self, tx: "InstructionTranslatorBase"
) -> VariableTracker:
    tx.output.create_node(
        "call_function", torch._functorch.predispatch._jvp_increment_nesting
    )
    level = torch._functorch.predispatch._jvp_increment_nesting()
    tx.output.add_cleanup_hook(torch._functorch.predispatch._jvp_decrement_nesting)
    return VariableTracker.build(tx, level)


@register(torch._functorch.predispatch._jvp_decrement_nesting)
def handle_jvp_decrement_nesting(
    self, tx: "InstructionTranslatorBase"
) -> VariableTracker:
    tx.output.create_node(
        "call_function", torch._functorch.predispatch._jvp_decrement_nesting
    )
    level = torch._functorch.predispatch._jvp_decrement_nesting()
    tx.output.add_cleanup_hook(torch._functorch.predispatch._jvp_increment_nesting)
    return VariableTracker.build(tx, level)


@register(torch._functorch.predispatch._enter_dual_level)
def handle_enter_dual_level(self, tx: "InstructionTranslatorBase") -> VariableTracker:
    tx.output.create_node(
        "call_function", torch._functorch.predispatch._enter_dual_level
    )
    level = torch._functorch.predispatch._enter_dual_level()
    tx.output.add_cleanup_hook(
        lambda: torch._functorch.predispatch._exit_dual_level(level=level)
    )
    return VariableTracker.build(tx, level)


@register(torch._functorch.predispatch._exit_dual_level)
def handle_exit_dual_level(
    self, tx: "InstructionTranslatorBase", level: VariableTracker
) -> VariableTracker:
    level_const = level.as_python_constant()
    tx.output.create_node(
        "call_function",
        torch._functorch.predispatch._exit_dual_level,
        (),
        {
            "level": level_const,
        },
    )
    torch._functorch.predispatch._exit_dual_level(level=level_const)

    def cleanup():
        new_level = torch._functorch.predispatch._enter_dual_level()
        if new_level != level_const:
            raise AssertionError("Invalid _exit_dual_level")

    tx.output.add_cleanup_hook(cleanup)
    return ConstantVariable.create(None)


@register(torch._C._functorch._grad_increment_nesting)
def handle_grad_increment_nesting(
    self, tx: "InstructionTranslatorBase"
) -> VariableTracker:
    tx.output.create_node("call_function", torch._C._functorch._grad_increment_nesting)
    level = torch._C._functorch._grad_increment_nesting()
    tx.output.add_cleanup_hook(torch._C._functorch._grad_decrement_nesting)
    return VariableTracker.build(tx, level)


@register(torch._C._functorch._grad_decrement_nesting)
def handle_grad_decrement_nesting(
    self, tx: "InstructionTranslatorBase"
) -> VariableTracker:
    tx.output.create_node("call_function", torch._C._functorch._grad_decrement_nesting)
    level = torch._C._functorch._grad_decrement_nesting()
    tx.output.add_cleanup_hook(torch._C._functorch._grad_increment_nesting)
    return VariableTracker.build(tx, level)


@register(torch._C._functorch.set_inplace_requires_grad_allowed)
def handle_set_inplace_requires_grad_allowed(
    self, tx: "InstructionTranslatorBase", allowed: VariableTracker
) -> VariableTracker:
    tx.output.create_node(
        "call_function",
        torch._C._functorch.set_inplace_requires_grad_allowed,
        (allowed.as_proxy(),),
    )
    prev = torch._C._functorch.get_inplace_requires_grad_allowed()
    torch._C._functorch.set_inplace_requires_grad_allowed(allowed.as_python_constant())
    tx.output.add_cleanup_hook(
        lambda: torch._C._functorch.set_inplace_requires_grad_allowed(prev)
    )
    return ConstantVariable.create(None)


@register(torch.are_deterministic_algorithms_enabled)
def handle_are_deterministic_algorithms_enabled(
    self, tx: "InstructionTranslatorBase"
) -> ConstantVariable:
    guard = Guard(
        GlobalStateSource(),
        GuardBuilder.DETERMINISTIC_ALGORITHMS,  # type: ignore[arg-type]
    )
    install_guard(guard)
    return VariableTracker.build(tx, torch.are_deterministic_algorithms_enabled())


@register(torch._C._functorch.peek_interpreter_stack)
def handle_functorch_peek_interpreter_stack(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    # Wrap C++ interpreter (torch._C._functorch.CInterpreter) as UserDefinedObjectVariable,
    # but Python interpreter (torch._functorch.pyfunctorch.FuncTorchInterpreter) as FuncTorchInterpreterVariable.
    return VariableTracker.build(tx, torch._C._functorch.peek_interpreter_stack())


@register(torch._functorch.pyfunctorch.coerce_cinterpreter)
def handle_functorch_pyfunctorch_coerce_cinterpreter(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> FuncTorchInterpreterVariable:
    # pyrefly: ignore[missing-attribute]
    cinterpreter = args[0].value
    return VariableTracker.build(
        tx, torch._functorch.pyfunctorch.coerce_cinterpreter(cinterpreter)
    )
