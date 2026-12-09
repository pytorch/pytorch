"""
The exception stack Dynamo keeps while tracing, modeled on CPython's: one
ExceptionStack is shared by an InstructionTranslator and every frame it
inlines, and holds the current exception plus a linked list of Segments, one
per frame, mirroring CPython's _PyErr_StackItem chain. A generator keeps its own
Segment and pushes it on resume and pops it on suspend.
pyerr_given_exception_match and pygen_fetch_stopiteration_value mirror the
CPython helpers of the same names.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from .variables.constant import ConstantVariable
from .variables.object_protocol import (
    pyexception_class_check,
    pyexception_instance_check,
)


if TYPE_CHECKING:
    from .symbolic_convert import ExceptionVals
    from .variables.base import VariableTracker


def pyerr_given_exception_match(err: VariableTracker, exc: type[BaseException]) -> bool:
    # Mirror's PyErr_GivenExceptionMatch
    if pyexception_class_check(err):
        return issubclass(err.as_python_constant(), exc)
    if pyexception_instance_check(err):
        return issubclass(err.python_type(), exc)
    return False


def pygen_fetch_stopiteration_value(val: ExceptionVals) -> VariableTracker:
    # Mirror's CPython PyGen_FetchStopIterationValue
    if issubclass(val.exc_type, StopIteration):
        return val.args[0] if val.args else ConstantVariable.create(None)
    return ConstantVariable.create(None)


@dataclasses.dataclass
class Segment:
    """
    One frame's slice of the exception stack, mirroring CPython's
    `_PyErr_StackItem` (`gi_exc_state`).

    CPython represents the exc_state as a linked list of `_PyErr_StackItem`s,
    where each item contains the exception type, value, and traceback for the
    frame. We simulate this with a linked list of `Segment`s, where each
    `Segment` is a list of `ExceptionVals`
    """

    items: list[ExceptionVals] = dataclasses.field(default_factory=list)
    prev: Segment | None = dataclasses.field(default=None)


@dataclasses.dataclass
class ExceptionStack:
    """
    Exception stack that it is shared among all InstructionTranslator instances
    """

    # Exception handling in CPython is a bit confusing and some of the bytecode
    # have a slightly different behavior than what is documented. While reading
    # the documentation, is important to notice that the terms "current exception"
    # and "stack" sometimes refers to a C variable with the same name and the
    # exception stack, respectively.
    #
    # The lifetime of an exception is (Python 3.11+):
    #  + tx._raise_exception_variable(...) := sets the current_exception variable
    #  + PUSH_EXC_INFO := pushes the current_exception to the *exception stack*
    #  + POP_EXCEPT := pops TOS from the *exception stack*

    _exc_stack: Segment = dataclasses.field(default_factory=Segment)
    _current_exception: ExceptionVals | None = dataclasses.field(default=None)

    def push_segment(self, segment: Segment) -> None:
        """Make `segment` the head, linking it to the current head (resume)."""
        segment.prev = self._exc_stack
        self._exc_stack = segment

    def pop_segment(self) -> Segment:
        """Restore the head to the segment below (suspend)."""
        segment = self._exc_stack
        if segment.prev is None:
            raise AssertionError("cannot pop the base exception segment")
        self._exc_stack = segment.prev
        segment.prev = None
        return segment

    def clear_current_exception(self) -> None:
        self._current_exception = None

    def set_raised_exception(self, val: ExceptionVals) -> None:
        # Mirrors CPython's PyErr_SetRaisedException
        self._current_exception = val

    def get_topmost_exception(self) -> ExceptionVals:
        if not len(self):
            raise AssertionError("expected len(self.exn_vt_stack) to be true")
        return self.__getitem__(-1)

    def move_current_exception_to_stack(self) -> None:
        if self._current_exception is None:
            raise AssertionError(
                "expected self._current_exception is not None to be true"
            )
        self.append(self._current_exception)
        self.clear_current_exception()

    def get_raised_exception(self) -> ExceptionVals:
        # Mirrors CPython's PyErr_GetRaisedException()
        if self._current_exception is None:
            raise AssertionError(
                "expected self._current_exception is not None to be true"
            )
        return self._current_exception

    def _set_context_recursive(
        self, val: ExceptionVals, prev_idx: int
    ) -> ExceptionVals:
        if (ctx := val.__context__) and not ctx.is_constant_none():  # type: ignore[union-attr]
            return val
        if len(self) + prev_idx > 0:
            prev = self[prev_idx]
            self._set_context_recursive(prev, prev_idx - 1)
            if prev is not val:
                val.set_context(prev)  # type: ignore[union-attr, arg-type]
        return val

    def _break_context_reference_cycle(self, val: ExceptionVals) -> None:
        # See test_exceptions::test_raise_does_not_create_context_chain_cycle
        # Based on https://github.com/python/cpython/blob/e635bf2e49797ecb976ce45a67fce2201a25ca68/Python/errors.c#L207-L228
        # As noted on CPython, this is O(chain length) but the context chains
        # are usually very small
        o = slow_o = val
        slow_update_toggle = False  # floyd's algorithm for detecting cycle
        while True:
            context = o.__context__  # type: ignore[union-attr]
            if context.is_constant_none():
                break

            if context is val:
                o.set_context(ConstantVariable.create(None))  # type: ignore[union-attr, arg-type]
                break

            o = context  # type: ignore[assignment]
            if o is slow_o:
                # pre-existing cycle - all exceptions on the path were
                # visited and checked
                break

            if slow_update_toggle:
                # visited all exceptions
                slow_o = slow_o.__context__  # type: ignore[union-attr, assignment]
            slow_update_toggle = not slow_update_toggle

    def _set_context_and_break_context_reference_cycle(
        self, val: ExceptionVals
    ) -> None:
        # set Exception.__context__
        self._set_context_recursive(val, len(self) - 1)
        self._break_context_reference_cycle(val)

    def pop(self) -> ExceptionVals:
        return self._exc_stack.items.pop()

    def append(self, val: ExceptionVals) -> None:
        self._exc_stack.items.append(val)

    def __len__(self) -> int:
        n = 0
        segment: Segment | None = self._exc_stack
        while segment is not None:
            n += len(segment.items)
            segment = segment.prev
        return n

    def __getitem__(self, index: int) -> ExceptionVals:
        # Global indexing over the segment chain: `prev` segments (lower)
        # concatenated with the head segment (upper), so `[-1]` falls through
        # to the caller when the head segment is empty.
        n = len(self)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("exception stack index out of range")
        segment = self._exc_stack
        base = n - len(segment.items)
        while index < base:
            if segment.prev is None:
                raise AssertionError("expected segment.prev to not be None")
            segment = segment.prev
            base -= len(segment.items)
        return segment.items[index - base]

    def __str__(self) -> str:
        return f"{self._exc_stack=} - {self._current_exception=}"

    __repr__ = __str__
