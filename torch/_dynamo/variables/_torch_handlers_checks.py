"""
Handlers for ``torch._assert`` and the ``torch._check*`` functions.
"""

from typing import Any, TYPE_CHECKING

import torch

from .. import graph_break_hints, variables
from ..exc import raise_observed_exception, raise_type_error, unimplemented
from ..utils import proxy_args_kwargs
from . import ConstantVariable
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker
from .builder import wrap_fx_proxy
from .functions import (
    ClosureConversionError,
    NestedUserFunctionVariable,
    UserFunctionVariable,
)


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


@register(torch._assert)
def handle_assert(
    self,
    tx: "InstructionTranslatorBase",
    condition: VariableTracker,
    message: VariableTracker,
) -> VariableTracker | None:
    if (condition.is_python_constant() and condition.as_python_constant()) or (
        isinstance(condition, variables.SymNodeVariable) and condition.evaluate_expr()
    ):
        return ConstantVariable.create(None)
    if condition.is_tensor():
        tx.output.create_proxy(
            "call_function",
            torch._assert_async,
            *proxy_args_kwargs((condition, message), {}),
        )
        return ConstantVariable.create(None)
    return None


def check_impl(
    self,
    tx: "InstructionTranslatorBase",
    predicate_vt: VariableTracker | None,
    message_vt: VariableTracker | None,
    error_type: type[Exception] = RuntimeError,
) -> VariableTracker:
    if predicate_vt is None:
        raise_type_error(
            tx,
            f"{self.value.__name__}() missing 1 required positional argument: 'cond'",
        )

    if predicate_vt.is_tensor():
        raise_type_error(
            tx,
            "cond must be a bool, but got a Tensor. "
            "For tensor conditions, use torch._check_tensor_all() "
            "to assert that all elements are true.",
        )

    predicate_is_constant = predicate_vt.is_python_constant()
    if predicate_is_constant and predicate_vt.as_python_constant() is True:
        return ConstantVariable.create(None)

    message_eager = None
    message_graph_arg = None
    # Realize a possible LazyVariableTracker so the exact-type checks
    # below see the underlying VariableTracker rather than the wrapper.
    if message_vt is not None:
        message_vt = message_vt.realize()
    match message_vt:
        case None:
            pass
        case NestedUserFunctionVariable() | UserFunctionVariable() if type(
            message_vt
        ) in (NestedUserFunctionVariable, UserFunctionVariable):
            # These report is_python_constant() True (as_python_constant
            # returns the underlying fn), so this arm must precede the
            # constant arm below. Restrict to exact types: other
            # function-VT subclasses (e.g. bound methods, whose
            # get_function drops the receiver) cannot be faithfully
            # reconstructed as a zero-arg message callable, so they fall
            # through to the graph-break arm.
            try:
                message_eager = message_vt.get_function()
            except ClosureConversionError:
                unimplemented(
                    gb_type="Can't convert torch._check*() message closure",
                    context=str(message_vt),
                    explanation=(
                        "The message argument of torch._check*() must be a function "
                        "whose closure variables are Python constants."
                    ),
                    hints=[
                        "Remove closure variables that reference non-constant values, e.g. "
                        "remove references to tensor `x` in `lambda: f'{x} failed check'`",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )

            message_graph_arg = tx.output.register_static_attr_and_return_proxy(
                "_check_message", message_eager
            )
        case _ if message_vt.is_python_constant():
            # Mirror eager torch._check, which accepts any constant and
            # stringifies it; None means "use the default message".
            message_eager = message_vt.as_python_constant()
            if message_eager is not None:
                message_graph_arg = str(message_eager)
        case _:
            unimplemented(
                gb_type="Can't extract message from torch._check*()",
                context=str(message_vt),
                explanation=(
                    "The message argument of torch._check*() must be a string, None, "
                    "or a function."
                ),
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

    if predicate_is_constant:
        if predicate_vt.as_python_constant():
            return ConstantVariable.create(None)
        msg = (
            str(message_eager() if callable(message_eager) else message_eager)
            if message_eager is not None
            else ("Expected cond to be True, but got False.")
        )
        raise_observed_exception(error_type, tx, args=[msg])

    predicate_proxy = predicate_vt.as_proxy()

    proxy_args: tuple[Any, ...]
    if message_graph_arg is None:
        proxy_args = (predicate_proxy,)
    else:
        proxy_args = (predicate_proxy, message_graph_arg)

    return wrap_fx_proxy(
        tx=tx,
        proxy=tx.output.create_proxy(
            "call_function",
            torch._check,
            proxy_args,
            {},
        ),
    )


@register(torch._check)
def handle_check(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    predicate_vt = args[0] if args else kwargs.get("cond")
    rest_args = args[1:] if args else ()
    message_vt = rest_args[0] if rest_args else kwargs.get("message")
    return check_impl(self, tx, predicate_vt, message_vt)


@register(
    torch._check_with,
    torch._check_index,
    torch._check_value,
    torch._check_type,
    torch._check_not_implemented,
)
def handle_check_with(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if self.value is torch._check_with:
        error_type_vt = args[0] if args else kwargs.get("error_type")
        rest_args = args[1:] if args else ()
    else:
        error_type_vt = None
        rest_args = args

    _CHECK_ERROR_TYPES: dict[object, type[Exception]] = {
        torch._check_index: IndexError,
        torch._check_value: ValueError,
        torch._check_type: TypeError,
        torch._check_not_implemented: NotImplementedError,
    }

    error_type = (
        error_type_vt.as_python_constant()
        if error_type_vt is not None
        else _CHECK_ERROR_TYPES.get(self.value, RuntimeError)
    )

    predicate_vt = rest_args[0] if rest_args else kwargs.get("cond")
    rest_args = rest_args[1:] if rest_args else ()
    message_vt = rest_args[0] if rest_args else kwargs.get("message")
    return check_impl(self, tx, predicate_vt, message_vt, error_type)


@register(
    torch._check_tensor_all_with,
    torch._check_tensor_all,
)
def handle_check_tensor_all(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if self.value is torch._check_tensor_all_with:
        error_type_vt = args[0] if args else kwargs.get("error_type")
        rest_args = args[1:] if args else ()
        error_type = (
            error_type_vt.as_python_constant()
            if error_type_vt is not None
            else RuntimeError
        )
    else:
        rest_args = args
        error_type = RuntimeError

    cond_vt = rest_args[0] if rest_args else kwargs.get("cond")
    rest_args = rest_args[1:] if rest_args else ()
    message_vt = rest_args[0] if rest_args else kwargs.get("message")

    if cond_vt is None:
        return check_impl(self, tx, None, message_vt, error_type)

    scalar_vt = cond_vt.call_method(tx, "_is_all_true", [], {}).call_method(
        tx, "item", [], {}
    )

    return check_impl(self, tx, scalar_vt, message_vt, error_type)
