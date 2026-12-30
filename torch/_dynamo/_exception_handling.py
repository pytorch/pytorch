"""
Raising, matching and handling of user exceptions while tracing, behind the exception opcodes
of InstructionTranslatorBase. The functions take the translator as `self` and are bound as
methods of InstructionTranslatorBase.
"""

from __future__ import annotations

import unittest
from typing import Any, NoReturn, TYPE_CHECKING, TypeAlias

import torch
from torch._dynamo.exc import FakeTensorObservedException, get_dynamo_observed_exception

from . import exc, graph_break_hints, variables
from .exc import unimplemented
from .variables.base import VariableTracker
from .variables.builtin import BuiltinVariable
from .variables.constant import ConstantVariable
from .variables.exception import TracebackVariable
from .variables.object_protocol import (
    pyexception_class_check,
    pyexception_instance_check,
)
from .variables.tuples import TupleVariable
from .variables.user_defined import (
    UserDefinedExceptionClassVariable,
    UserDefinedExceptionObjectVariable,
)


if TYPE_CHECKING:
    from torch._dynamo.exc import ObservedException

    from .symbolic_convert import InstructionTranslatorBase


ExceptionVals: TypeAlias = (
    variables.ExceptionVariable | UserDefinedExceptionObjectVariable
)

ExceptionTypes: TypeAlias = (
    variables.BuiltinVariable | UserDefinedExceptionClassVariable
)


def _create_exception_instance(
    self: InstructionTranslatorBase, val: ExceptionTypes | ExceptionVals
) -> ExceptionVals:
    if pyexception_class_check(val):
        # Create the instance of the exception type
        # https://github.com/python/cpython/blob/3.11/Python/ceval.c#L6547-L6549
        type_name = val.python_type_name()
        val = val.call_function(self, [], {})  # type: ignore[arg-type]

        if not issubclass(val.python_type(), BaseException):
            exc.raise_type_error(
                self,
                f"calling {type_name} should have returned an instance of BaseException, not {val.python_type_name()}",
            )
    if not pyexception_instance_check(val):
        exc.raise_type_error(
            self,
            "exceptions must derive from BaseException",
        )
    return val


def set_exception_obj(
    self: InstructionTranslatorBase,
    exception: ExceptionTypes,
    value: VariableTracker | None,
) -> ExceptionVals:
    # Mirrors CPython PyErr_SetObject
    # Note: This function is here rather than in ExceptionStack because we
    # need an InstructionTranslator instance to create the exception instance

    # TODO(dynamo-team): check if exception is a subclass of BaseException

    # This function handles construction, normalization, implicit
    # __context__ chaining and traceback attach.
    # if value is specified, it can be either an exception instance or args
    # to exception ctor

    if (
        value
        and pyexception_instance_check(value)
        and issubclass(value.python_type(), exception.as_python_constant())
    ):
        instance = value
    else:
        instance = exception.call_function(self, [value] if value else [], {})

    if not isinstance(instance, ExceptionVals):
        raise AssertionError("expected instance to be an instance of ExceptionVals")

    self._attach_traceback_to_exception(instance)
    self.exn_vt_stack._set_context_and_break_context_reference_cycle(instance)
    self.exn_vt_stack.set_raised_exception(instance)
    return instance


def _attach_traceback_to_exception(
    self: InstructionTranslatorBase, exc: ExceptionVals
) -> None:
    # based on CPython's PyTraceBack_Here impl
    frame_summary = self.frame_summary()
    tb = exc.tp_getattro_impl(
        # pyrefly: ignore [bad-argument-type]
        self,
        "__traceback__",
    )
    if not isinstance(tb, (ConstantVariable, TracebackVariable)):
        raise AssertionError(
            "expected isinstance( tb, (ConstantVariable, TracebackVariable) ) to be true"
        )  # make pyrefly happy
    new_tb = TracebackVariable.from_frame_summary(frame_summary, tb)
    exc.call_method(
        self,  # type: ignore[bad-argument-type]
        "__setattr__",
        [VariableTracker.build(self, "__traceback__"), new_tb],
        {},
    )


def _raise_observed_exception(
    self: InstructionTranslatorBase, exc_: ExceptionVals
) -> NoReturn:
    # Propagate `exc_` as an ObservedException to unwind the tracer to the
    # handler, preserving the original raise location via python_stack.
    observed_exception_type = get_dynamo_observed_exception(exc_.exc_type)  # type: ignore[attr-defined, union-attr]
    python_stack = getattr(exc_, "python_stack", None)
    raise observed_exception_type(
        f"raised exception {exc_.debug_repr()}", real_stack=python_stack
    )


def do_raise(
    self: InstructionTranslatorBase,
    val: VariableTracker | None,
    cause: VariableTracker | None,
) -> NoReturn:
    # Mirrors CPython's `do_raise`
    # https://github.com/python/cpython/blob/704c4c79e8485c20fb59cea1acec005f365a4fca/Python/ceval.c#L1900

    # User can raise exception in 3 ways
    #   1) raise
    #   2) raise <instance>
    #   3) raise <type>

    # bare raise
    if val is None:
        # reraise the exception on top of the exception stack
        if not len(self.exn_vt_stack):
            exc.raise_observed_exception(
                RuntimeError, self, args=["No active exception to reraise"]
            )
        val = self.exn_vt_stack.get_topmost_exception()
        self.exn_vt_stack.set_raised_exception(val)
        self._raise_observed_exception(val)

    # normalize type/value
    if pyexception_class_check(val):
        type_ = val
        value = self._create_exception_instance(val)
    elif pyexception_instance_check(val):
        value = val
        type_ = VariableTracker.build(self, val.python_type())
    else:
        # not something we can raise
        exc.raise_type_error(self, "exceptions must derive from BaseException")

    # normalize cause (`raise <val> from <cause>`)
    if cause:
        if pyexception_class_check(cause):
            fixed_cause = self._create_exception_instance(cause)
        elif pyexception_instance_check(cause) or cause.is_constant_none():
            fixed_cause = cause
        else:
            exc.raise_type_error(
                self,
                "exception causes must derive from BaseException",
            )
        value.call_method(
            self,
            "__setattr__",
            [ConstantVariable.create("__cause__"), fixed_cause],
            {},
        )

    # Capture the python_stack when the exception is first raised.
    # This preserves the original exception location even if the exception
    # is later re-raised (e.g., in context manager cleanup).
    # ExceptionVariable and UserDefinedExceptionObjectVariable both have
    # a python_stack attribute.
    if getattr(value, "python_stack", None) is None:
        value.python_stack = torch._guards.TracingContext.extract_stack()  # type: ignore[union-attr]

    exc_instance = self.set_exception_obj(type_, value)
    self._raise_observed_exception(exc_instance)


def exception_handler(
    self: InstructionTranslatorBase, raised_exception: ObservedException
) -> None:
    try:
        observed_exn_gb_explanation = (
            "Dynamo found no exception handler at the top-level compiled function "
            "when encountering an exception. Exception will propagate outside the compiled region."
        )

        # Takes the exception as an argument rather than closing over it,
        # so that the `del` below actually drops the only reference.
        def bubble_exception_to_interpreter(
            raised_exception: ObservedException,
        ) -> None:
            # Bubble the exception to the interpreter
            if isinstance(raised_exception, FakeTensorObservedException):
                from .exc import format_graph_break_message

                msg = format_graph_break_message(
                    "RuntimeError when making fake tensor call",
                    "",
                    str(raised_exception),
                    [*graph_break_hints.USER_ERROR],
                )
                # Raised without binding to a local: a local would put this
                # frame on the new exception's traceback and keep the
                # exception alive from it, forming a cycle.
                raise exc.TorchRuntimeError(
                    msg, getattr(raised_exception, "real_stack", None)
                ).with_traceback(raised_exception.__traceback__) from None

            curr_exc = self.exn_vt_stack.get_raised_exception()
            exc_python_type = curr_exc.python_type()
            if (self.one_graph or self.error_on_graph_break) and issubclass(
                exc_python_type, unittest.SkipTest
            ):
                try:
                    skip_args: list[Any] = [
                        a.as_python_constant() for a in curr_exc.args
                    ]
                except NotImplementedError:
                    skip_args = []
                raise exc_python_type(*skip_args) from None

            dynamo_exc = exc.get_dynamo_observed_exception(exc_python_type)
            if not isinstance(raised_exception, dynamo_exc):
                raise AssertionError(
                    "expected isinstance(raised_exception, dynamo_exc) to be true"
                )  # sanity check
            unimplemented(
                gb_type="Observed exception",
                context=f"raised exception {curr_exc.debug_repr()}",
                explanation=observed_exn_gb_explanation,
                hints=[
                    *graph_break_hints.USER_ERROR,
                    *graph_break_hints.SUPPORTABLE,
                ],
                from_exc=raised_exception,
            )

        exn_tab_entry = self.current_instruction.exn_tab_entry
        if exn_tab_entry:
            # Implementation is based on https://github.com/python/cpython/blob/3.11/Objects/exception_handling_notes.txt

            # 1) pop values from the stack until it matches the stack depth
            # for the handler
            while len(self.stack) > exn_tab_entry.depth:
                self.pop()

            # 2) if 'lasti' is true, then push the offset that the exception was raised at
            if exn_tab_entry.lasti:
                self.push(VariableTracker.build(self, self.current_instruction.offset))

            # 3) push the exception to the stack
            self.push(self.exn_vt_stack.get_raised_exception())

            # 4) jump to the handler
            self.jump(exn_tab_entry)  # type: ignore[arg-type]
        else:
            # No handler found. Bubble the exception to the parent
            # instruction translator. We use special exception for this.
            self.stack.clear()

            # attach traceback to the exception and set it as current exception
            curr_exc = self.exn_vt_stack.get_raised_exception()
            self._attach_traceback_to_exception(curr_exc)

            from .symbolic_convert import InstructionTranslator

            if type(self) is InstructionTranslator:
                bubble_exception_to_interpreter(raised_exception)
            raise raised_exception
    finally:
        # This frame is on `raised_exception`'s traceback whenever the
        # exception escapes, so holding the argument here would form a
        # reference cycle that pins every frame on the stack (including
        # user frames) until the next gc pass. CPython does the same
        # implicit cleanup for `except ... as e`.
        del raised_exception


def check_if_exc_matches(self: InstructionTranslatorBase) -> bool:
    if not (len(self.stack) >= 2):
        raise AssertionError("expected len(self.stack) >= 2 to be true")
    expected_exc_types = self.pop()
    # CHECK_EXC_MATCH (which is used from 3.11 onwards) does not pop.
    # This is the description from the disassembly doc
    #
    # Performs exception matching for ``except``. Tests whether the ``STACK[-2]``
    # is an exception matching ``STACK[-1]``. Pops ``STACK[-1]`` and pushes the boolean
    # result of the test.
    exc_instance = self.stack[-1]

    # Users can check exception in 3 ways
    # 1) except NotImplementedError --> BuiltinVariable
    # 2) except CustomException --> UserDefinedExceptionClassVariable
    # 3) except (NotImplementedError, AttributeError) -> TupleVariable

    if not isinstance(
        expected_exc_types,
        (
            BuiltinVariable,
            TupleVariable,
            UserDefinedExceptionClassVariable,
            UserDefinedExceptionObjectVariable,
        ),
    ):
        exc.raise_type_error(
            self,
            "catching classes that do not inherit from BaseException is not allowed",
        )

    if not pyexception_instance_check(exc_instance):
        unimplemented(
            gb_type="Caught non-Exception value",
            context=str(exc_instance),
            explanation=f"Except expects to receive an object of Exception type but received {exc_instance}.",
            hints=[*graph_break_hints.USER_ERROR],
        )

    if isinstance(expected_exc_types, TupleVariable):
        expected_types = expected_exc_types.items
    else:
        expected_types = [
            expected_exc_types,
        ]

    # _PyEval_CheckExceptTypeValid checks every entry before matching.
    for expected_type in expected_types:
        if not isinstance(
            expected_type,
            (
                BuiltinVariable,
                UserDefinedExceptionObjectVariable,
                UserDefinedExceptionClassVariable,
            ),
        ):
            exc.raise_type_error(
                self,
                "catching classes that do not inherit from BaseException is not allowed",
            )

    for expected_type in expected_types:
        if pyexception_instance_check(exc_instance) and issubclass(
            exc_instance.python_type(),
            expected_type.fn,  # type: ignore[attr-defined]
        ):
            return True
        elif isinstance(exc_instance, variables.BuiltinVariable) and issubclass(
            exc_instance.fn,
            # pyrefly: ignore [invalid-argument, missing-attribute]
            expected_type.fn,
        ):
            return True

    return False
