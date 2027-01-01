"""The handlers that BuiltinVariable tries for a binary operator, by the types of its two arguments. Only comparison operators have handlers."""

import functools
import operator
import typing
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import torch

from .. import variables
from ..exc import raise_observed_exception
from .base import VariableTracker
from .constant import ConstantVariable
from .deques import DequeVariable
from .dicts import ConstDictVariable
from .lists import ListVariable
from .object_protocol import generic_richcompare, vt_identity_compare
from .ranges import RangeVariable
from .tensor import supported_comparison_ops, SymNodeVariable, TensorVariable
from .tuples import TupleVariable
from .user_defined import UserDefinedConstantVariable, UserDefinedVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


_HandlerCallback = Callable[
    ["InstructionTranslatorBase", typing.Any, typing.Any], VariableTracker | None
]
_TrackersType = type[VariableTracker] | tuple[type[VariableTracker], ...]
_OPERATOR_TO_DUNDER: dict[Callable[..., Any], str] = {
    operator.eq: "__eq__",
    operator.ne: "__ne__",
    operator.lt: "__lt__",
    operator.le: "__le__",
    operator.gt: "__gt__",
    operator.ge: "__ge__",
}
_TypedHandlers = list[tuple[tuple[_TrackersType, _TrackersType], _HandlerCallback]]


def _compare_by_value(
    op: Callable[..., Any],
) -> Callable[
    ["InstructionTranslatorBase", VariableTracker, VariableTracker], VariableTracker
]:
    def compare_by_value(
        tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker:
        try:
            return VariableTracker.build(tx, op(a.value, b.value))  # type: ignore[attr-defined]
        except TypeError as exc:
            raise_observed_exception(
                type(exc),
                tx,
                args=list(exc.args),
            )

    return compare_by_value


def _rich_comparison_handlers(op: Callable[..., Any]) -> _TypedHandlers:
    from .builder import SourcelessBuilder

    compare_by_value = _compare_by_value(op)
    # For constants, speedup the comparison instead of going
    # through generic_richcompare. Removing this line causes
    # major regression for pr time benchmark - add_loop_eager.
    # Instances of int/str/... subclasses are ConstantVariables
    # too, but their class may override the dunder, so they take
    # the generic path below.
    dunder = _OPERATOR_TO_DUNDER[op]

    def compare_constants(
        tx: "InstructionTranslatorBase",
        a: VariableTracker,
        b: VariableTracker,
    ) -> VariableTracker:
        if isinstance(a, UserDefinedConstantVariable) or isinstance(
            b, UserDefinedConstantVariable
        ):
            return generic_richcompare(tx, a, b, dunder)
        return compare_by_value(tx, a, b)

    result: _TypedHandlers = [((ConstantVariable, ConstantVariable), compare_constants)]

    op_var = SourcelessBuilder.create_internal_builtin(op)
    # Special handling of SymNode variable
    result.extend(
        [
            (
                (SymNodeVariable, VariableTracker),
                op_var._comparison_with_symnode,
            ),
            (
                (VariableTracker, SymNodeVariable),
                op_var._comparison_with_symnode,
            ),
        ]
    )

    # COMPARE_OP (a == b) dispatches through generic_richcompare,
    # which implements do_richcompare via tp_richcompare_impl slots.
    # See object_protocol.py for details.
    def handler(
        tx: "InstructionTranslatorBase",
        a: VariableTracker,
        b: VariableTracker,
    ) -> VariableTracker:
        return generic_richcompare(tx, a, b, dunder)

    result.append(((VariableTracker, VariableTracker), handler))
    return result


def _identity_comparison_handlers(op: Callable[..., Any]) -> _TypedHandlers:
    from .builder import SourcelessBuilder
    from .functions import BaseUserFunctionVariable
    from .nn_module import NNModuleVariable
    from .torch import BaseTorchVariable

    compare_by_value = _compare_by_value(op)

    def compare_identity(
        tx: "InstructionTranslatorBase",
        a: VariableTracker,
        b: VariableTracker,
    ) -> VariableTracker | None:
        # Equality guards on frozen keys and values do not imply identity.
        if (
            a is not b
            and torch._has_frozendict
            and variables.FrozenDictVariable.has_member(tx, (a, b))
            and a.python_type() is b.python_type()
            and a.python_type() in (int, str, float, bytes, complex)
        ):
            variables.FrozenDictVariable.unsupported("scalar identity")
        if isinstance(a, SymNodeVariable) or isinstance(b, SymNodeVariable):
            return None
        return compare_by_value(tx, a, b)

    scalars = (ConstantVariable, SymNodeVariable)
    result: _TypedHandlers = [((scalars, scalars), compare_identity)]

    # Tensor is None, List is not None, etc
    none_result = op(object(), None)

    def never(
        tx: "InstructionTranslatorBase",
        a: VariableTracker,
        b: VariableTracker,
    ) -> VariableTracker:
        return VariableTracker.build(tx, none_result)

    obj_op_none = never
    none_op_obj = never

    types_that_are_never_none = (
        TensorVariable,
        SymNodeVariable,
        NNModuleVariable,
        ListVariable,
        TupleVariable,
        DequeVariable,
        RangeVariable,
        UserDefinedVariable,
        BaseUserFunctionVariable,
        ConstDictVariable,
        BaseTorchVariable,
    )
    result.extend(
        [
            (
                (types_that_are_never_none, ConstantVariable),
                obj_op_none,
            ),
            (
                (ConstantVariable, types_that_are_never_none),
                none_op_obj,
            ),
        ]
    )

    op_var = SourcelessBuilder.create_internal_builtin(op)
    result.extend(
        [
            (
                (TensorVariable, VariableTracker),
                op_var._comparison_with_tensor,
            ),
            (
                (VariableTracker, TensorVariable),
                op_var._comparison_with_tensor,
            ),
            (
                (SymNodeVariable, VariableTracker),
                op_var._comparison_with_symnode,
            ),
            (
                (VariableTracker, SymNodeVariable),
                op_var._comparison_with_symnode,
            ),
        ]
    )

    def handle_is(
        tx: "InstructionTranslatorBase",
        left: VariableTracker,
        right: VariableTracker,
    ) -> VariableTracker | None:
        result = vt_identity_compare(left, right)
        if result is None:
            return None
        is_same = result.as_python_constant()
        return VariableTracker.build(
            tx, is_same if op.__name__ == "is_" else not is_same
        )

    result.append(((VariableTracker, VariableTracker), handle_is))
    return result


def _comparison_handlers(op: Callable[..., Any]) -> _TypedHandlers:
    from .tensor import supported_const_comparison_ops

    if op in _OPERATOR_TO_DUNDER:
        return _rich_comparison_handlers(op)
    if op in supported_const_comparison_ops.values() and op.__name__.startswith("is_"):
        return _identity_comparison_handlers(op)
    return [((ConstantVariable, ConstantVariable), _compare_by_value(op))]


@functools.cache
def binop_handlers() -> dict[
    Callable[..., object],
    list[
        tuple[
            tuple[
                type[VariableTracker],
                _TrackersType,
            ],
            _HandlerCallback,
        ]
    ],
]:
    # Multiple dispatch mechanism defining custom binop behavior for certain type
    # combinations. Handlers are attempted in order, and will be used if the type checks
    # match. They are expected to have the signature:
    # fn(tx, arg0: VariableTracker, arg1: VariableTracker) -> VariableTracker

    # Override table contains: op_fn -> [list of handlers]
    op_handlers: dict[Any, list[Any]] = {}

    # Comparison ops - prefer these over constant folding
    for op in supported_comparison_ops.values():
        if not callable(op):
            raise AssertionError(f"comparison op {op} is not callable")
        if op in op_handlers:
            raise AssertionError(f"duplicate handler for op {op}")
        op_handlers[op] = _comparison_handlers(op)

    return op_handlers
