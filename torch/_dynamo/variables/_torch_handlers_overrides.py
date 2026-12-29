"""
Handlers for ``torch.overrides``, the torch function mode stack and dispatch keys.
"""

from typing import TYPE_CHECKING

import torch
from torch._dynamo.variables.torch_function import TorchFunctionModeVariable

from .. import graph_break_hints
from ..exc import raise_type_error, unimplemented
from ..guards import install_guard
from ..utils import has_torch_function, unpack_iterable
from . import ConstantVariable
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker
from .ctx_manager import TorchFunctionDisableVariable
from .torch import DispatchKeySetVariable
from .torch_function import TorchFunctionModeStackVariable
from .tuples import TupleVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


dispatch_key_set_functions = {
    torch._C._dispatch_keys,
    torch._C._dispatch_tls_local_include_set,
    torch._C._dispatch_tls_local_exclude_set,
}


@register(*dispatch_key_set_functions)
def handle_dispatch_key_set_functions(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if kwargs:
        raise AssertionError(
            f"Dispatch key set functions expect no kwargs, got {len(kwargs)}"
        )
    if self.value is torch._C._dispatch_keys:
        if len(args) != 1:
            raise AssertionError(f"_dispatch_keys expects 1 arg, got {len(args)}")
        if not args[0].is_tensor():
            raise AssertionError(
                "Expected first argument to _dispatch_keys to be a tensor"
            )
        # pyrefly: ignore[missing-attribute]
        example_value = args[0].proxy.node.meta["example_value"]
        dks = self.value(example_value)
        # Remove the keys that come from the example value being fake:
        # Python and PythonTLSSnapshot from a Python FakeTensor, Fake
        # from a C++ fake. The real tensor would not have them.
        # This should only be done if the example_value is a fake.
        # However, if tensor subclasses are present,
        # it is reasonable for Python to remain in the dispatch key set.
        if torch._subclasses.fake_tensor.is_fake_tensor(example_value):
            dks = (
                dks
                - torch._C.DispatchKeySet(torch._C.DispatchKey.Fake)
                - torch._C.DispatchKeySet(torch._C.DispatchKey.Python)
                - torch._C.DispatchKeySet(torch._C.DispatchKey.PythonTLSSnapshot)
            )
        return DispatchKeySetVariable.create(dks)
    else:
        if args:
            raise AssertionError(
                f"Dispatch key set function expects no args, got {len(args)}"
            )
        return DispatchKeySetVariable.create(self.value())


@register(torch.overrides.get_default_nowrap_functions.__wrapped__)
def handle_get_default_nowrap_functions(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    # [Note: __torch_function__] we return empty here because we restrict
    # the set of functions that we trace __torch_function__ on to
    # functions outside of the actual set. Implementing this properly will require implementing
    # some variable types to track and compare tensor getset descriptors
    return VariableTracker.build(tx, torch.overrides.get_default_nowrap_functions())


@register(torch._C._is_torch_function_enabled)
def handle_is_torch_function_enabled(
    self, tx: "InstructionTranslatorBase"
) -> ConstantVariable:
    install_guard(TorchFunctionDisableVariable._guards_singleton)
    # see comment on SymbolicTorchFunctionState class as to why
    # this is not a bug
    return VariableTracker.build(
        tx, tx.symbolic_torch_function_state.torch_function_subclass_enabled
    )


@register(torch._C._is_torch_function_all_disabled)
def handle_is_torch_function_all_disabled(
    self, tx: "InstructionTranslatorBase"
) -> ConstantVariable:
    install_guard(TorchFunctionDisableVariable._guards_singleton)
    return VariableTracker.build(
        tx, not tx.symbolic_torch_function_state.torch_function_mode_enabled
    )


@register(torch._C._is_torch_function_mode_enabled)
def handle_is_torch_function_mode_enabled(
    self, tx: "InstructionTranslatorBase"
) -> ConstantVariable:
    install_guard(TorchFunctionDisableVariable._guards_singleton)
    # _is_torch_function_mode_enabled returns True only if:
    # 1. Torch function modes are not disabled (DisableTorchFunction not entered)
    # 2. There are actually modes on the stack
    return VariableTracker.build(
        tx,
        tx.symbolic_torch_function_state.torch_function_mode_enabled
        and tx.symbolic_torch_function_state.in_torch_function_mode(),
    )


@register(
    torch.overrides.has_torch_function,
    torch.overrides.has_torch_function_variadic,
    torch.overrides.has_torch_function_unary,
)
def handle_has_torch_function(
    self, tx: "InstructionTranslatorBase", *args: VariableTracker
) -> ConstantVariable:
    tf_state = tx.symbolic_torch_function_state
    if tf_state.skip_next:
        tf_state.skip_next = False
        return VariableTracker.build(tx, False)
    # Mirrors check_has_torch_function in C++: an active torch
    # function mode makes every argument "have" a torch function.
    if tf_state.torch_function_mode_enabled and tf_state.in_torch_function_mode():
        return VariableTracker.build(tx, True)
    if not tf_state.torch_function_subclass_enabled:
        return VariableTracker.build(tx, False)
    elems = (
        unpack_iterable(tx, args[0])
        if len(args) == 1 and isinstance(args[0], TupleVariable)
        else args
    )
    return VariableTracker.build(tx, any(has_torch_function(x) for x in elems))


@register(torch.overrides.handle_torch_function)
def handle_handle_torch_function(
    self,
    tx: "InstructionTranslatorBase",
    public_api: VariableTracker,
    relevant_args: VariableTracker,
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    from .torch_function import dispatch_torch_function

    return dispatch_torch_function(
        tx,
        public_api,
        list(args),
        kwargs,
        relevant_args=unpack_iterable(tx, relevant_args),
    )


@register(torch._C._skip_one_hop_torch_function)
def handle_skip_one_hop_torch_function(
    self,
    tx: "InstructionTranslatorBase",
    func: VariableTracker,
    types: VariableTracker,
    args: VariableTracker,
    kwargs: VariableTracker,
) -> VariableTracker:
    tf_state = tx.symbolic_torch_function_state
    if tf_state.skip_next:
        from torch._dynamo.exc import raise_observed_exception

        raise_observed_exception(
            RuntimeError,
            tx,
            args=[
                "you cannot skip two levels of __torch_function__, "
                "you need to run one level of __torch_function__ "
                "before being able to skip again."
            ],
        )
    tf_state.skip_next = True
    tx.skip_one_hop_torch_function_depth += 1
    try:
        return func.call_function(
            tx,
            unpack_iterable(tx, args),
            kwargs.keys_as_python_constant(),  # type: ignore[attr-defined]
        )
    finally:
        tx.skip_one_hop_torch_function_depth -= 1
        tf_state.skip_next = False


@register(torch._C._pop_torch_function_stack)
def handle_pop_torch_function(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> TorchFunctionModeVariable:
    if args:
        raise AssertionError(
            f"_pop_torch_function_stack expects no args, got {len(args)}"
        )
    if kwargs:
        raise AssertionError(
            f"_pop_torch_function_stack expects no kwargs, got {len(kwargs)}"
        )
    if not tx.symbolic_torch_function_state.mode_stack:
        unimplemented(
            gb_type="Attempted to pop from empty torch function mode stack",
            context="",
            explanation="Called `torch._C._pop_torch_function_stack` when torch function mode stack is empty.",
            hints=[
                "Do not pop from empty torch function mode stack.",
                *graph_break_hints.USER_ERROR,
            ],
        )
    TorchFunctionModeStackVariable.register_mutation(tx)
    return tx.symbolic_torch_function_state.pop_torch_function_mode()


@register(torch._C._push_on_torch_function_stack)
def handle_push_torch_function(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if len(args) != 1 or kwargs:
        raise_type_error(
            tx,
            f"push_torch_function takes exactly one argument ({len(args)} given)",
        )
    TorchFunctionModeStackVariable.register_mutation(tx)
    # type: ignore[arg-type]
    tx.symbolic_torch_function_state.push_torch_function_mode(args[0])
    return ConstantVariable.create(None)


@register(torch._C._len_torch_function_stack)
def handle_len_torch_function(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if args or kwargs:
        raise_type_error(tx, "len_torch_function_stack takes no arguments")
    return VariableTracker.build(tx, len(tx.symbolic_torch_function_state.mode_stack))


@register(torch._C._get_function_stack_at)
def handle_get_stack_at(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> TorchFunctionModeVariable:
    if len(args) != 1 or kwargs:
        raise_type_error(
            tx,
            f"get_function_stack_at takes exactly one argument ({len(args)} given)",
        )
    ind = args[0].as_python_constant()
    if ind < 0:
        raise AssertionError(
            f"Expected non-negative index for get_function_stack_at, got {ind}"
        )
    if ind >= len(tx.symbolic_torch_function_state.mode_stack):
        raise AssertionError(
            f"Index {ind} out of range for torch function mode stack "
            f"of length {len(tx.symbolic_torch_function_state.mode_stack)}"
        )
    return tx.symbolic_torch_function_state.mode_stack[ind]


@register(torch.utils._python_dispatch._get_current_dispatch_mode_stack)
def handle_get_current_dispatch_mode_stack(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if args or kwargs:
        raise_type_error(
            tx,
            "_get_current_dispatch_mode_stack() takes no arguments",
        )
    # During tracing, Dynamo runs with dispatch modes removed, so
    # the stack is always empty. Return [] as a constant instead
    # of graph-breaking.
    return VariableTracker.build(tx, [])
