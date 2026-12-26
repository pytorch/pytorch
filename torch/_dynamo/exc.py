from __future__ import annotations


"""Exception handling and error reporting for TorchDynamo.

This module provides a comprehensive set of exception classes and utilities for error
handling in TorchDynamo. It includes:

Base Exceptions:
    - TorchDynamoException: Base class for all TorchDynamo-specific exceptions
    - Various specialized subclasses for different error scenarios

User Error Handling:
    - UserError: Exceptions for user-facing errors in TorchDynamo usage
    - UserErrorType: Enumeration of different categories of user errors
    - Formatted error messages with debugging information

Observed Exceptions:
    - Classes for handling exceptions observed during tracing
    - Special handling for StopIteration, LookupError, etc.
    - Exception state management during compilation

    When an exception is raised inside a ``torch.compile`` region,
    TorchDynamo does **not** immediately propagate it to the caller.
    Instead, Dynamo symbolically traces the exception so that
    ``try``/``except`` blocks inside the compiled function can be
    captured in the FX graph and reasoned about statically.

    Common Python exception types are wrapped in ``ObservedException``
    subclasses (e.g. ``StopIteration`` → ``ObservedUserStopIteration``,
    ``KeyError`` → ``ObservedKeyError``).  The full mapping is defined in
    ``observed_exception_map``.  For exception types not present in that
    map, :func:`get_dynamo_observed_exception` creates a new
    ``ObservedException`` subclass dynamically at tracing time.

    If an observed exception is **not caught** inside the compiled region
    it propagates out and is re-raised as the original exception type in
    eager mode, preserving the original traceback for the user.

    .. note::
        This behaviour means that exception-based control flow (e.g.
        ``StopIteration`` from a custom iterator, ``KeyError`` from a
        dict access) is generally supported inside ``torch.compile``
        regions.  However, raising or catching exceptions that depend on
        *data-dependent* conditions may still cause a graph break because
        Dynamo cannot statically determine which branch will be taken at
        compile time.

Error Formatting:
    - Stack trace filtering and formatting
    - Error message augmentation
    - Debugging utilities for error reporting
"""

import json
import logging
import re
import sys
import textwrap
import types
import typing
from dataclasses import dataclass
from enum import auto, Enum
from functools import lru_cache
from itertools import islice
from pathlib import Path
from traceback import format_exc, format_list, FrameSummary, StackSummary
from typing import Any, NoReturn, TYPE_CHECKING

import torch._guards
from torch._utils_internal import get_file_path_2

from . import config
from ._source_range_format import format_source_range
from .utils import counters


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch._dynamo.variables import VariableTracker
    from torch._guards import CompileId, Guard, Source

    from .output_graph import DynamoTracerOutput
    from .symbolic_convert import InstructionTranslatorBase
    from .types import DynamoFrameType, FrameExecStrategy


def exportdb_error_message(case_name: str) -> str:
    return (
        "For more information about this error, see: "
        + "https://pytorch.org/docs/main/generated/exportdb/index.html#"
        + case_name.replace("_", "-")
    )


log = logging.getLogger(__name__)
graph_breaks_log = torch._logging.getArtifactLogger(__name__, "graph_breaks")


_EXCEPTION_STATE_ATTRS_TO_DROP = frozenset(
    (
        "_torch_dynamo_tracer_output",
        "first_useful_frame",
        "frame_exec_strategy",
        "input_realization_failure",
    )
)


class _SerializedException(RuntimeError):
    _dynamo_original_exception_type: str

    def __init__(self, exc: BaseException) -> None:
        super().__init__(str(exc))
        self._dynamo_original_exception_type = (
            f"{type(exc).__module__}.{type(exc).__qualname__}"
        )


def _safe_inner_exception(exc: BaseException) -> _SerializedException:
    return _SerializedException(exc)


def _safe_exception_state(state: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in state.items():
        if name in _EXCEPTION_STATE_ATTRS_TO_DROP or isinstance(value, types.FrameType):
            result[name] = None
        elif name == "inner_exception" and isinstance(value, BaseException):
            result[name] = _safe_inner_exception(value)
        else:
            result[name] = value
    return result


def _reconstruct_torch_dynamo_exception(
    exc_type: type[TorchDynamoException], args: tuple[object, ...]
) -> TorchDynamoException:
    exc = exc_type.__new__(exc_type)
    BaseException.__init__(exc, *args)
    return exc


class TorchDynamoException(RuntimeError):
    """Base exception class for all TorchDynamo-specific exceptions.

    Attributes:
        _torch_dynamo_tracer_output: Optional tracer output attached to the exception
        frame_exec_strategy: Optional frame execution strategy to control how convert_frame
            should handle this exception. When set, convert_frame will use this strategy
            instead of the default behavior. This allows exceptions to signal specific
            execution strategies (e.g., SKIP, RUN_ONLY) without requiring separate
            exception types for control flow.
        apply_to_code: Whether frame_exec_strategy should be cached on the code
            object and applied to future invocations. If frame_exec_strategy is
            unset, False requests a non-cached SKIP/DEFAULT strategy while True
            uses normal exception handling. If it is set, the supplied strategy
            is either cached or limited to the current invocation accordingly.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._torch_dynamo_tracer_output: DynamoTracerOutput | None = None
        self.frame_exec_strategy: FrameExecStrategy | None = None
        self.apply_to_code = True

    def __reduce__(self) -> tuple[object, ...]:
        return (
            _reconstruct_torch_dynamo_exception,
            (type(self), self.args),
            self.__getstate__(),
        )

    def __getstate__(self) -> dict[str, object]:
        return _safe_exception_state(self.__dict__)

    def __setstate__(self, state: Mapping[str, object] | None, /) -> None:
        if state is not None:
            self.__dict__.update(state)


class InternalTorchDynamoError(TorchDynamoException):
    pass


class ResumePrologueTracingError(TorchDynamoException):
    pass


class CompileOnOneRankUnsupported(TorchDynamoException):
    """Something a rank-portable graph cannot express under compile_on_one_rank.

    Deliberately not a graph break. Breaking out drops the frame back to eager,
    which silently forfeits the rank-portability the feature was turned on for, so
    these propagate whether or not graph breaks are allowed.
    """


class RestartAnalysis(TorchDynamoException):
    restart_reason: str | None

    def __init__(self, *args: object, restart_reason: str | None = None) -> None:
        self.restart_reason = restart_reason
        super().__init__(*args)


class SpeculationRestartAnalysis(RestartAnalysis):
    pass


class AutogradGradRestartAnalysis(RestartAnalysis):
    """Raised when autograd.grad consumed grad_fns that are returned.

    On restart, autograd.grad will graph break instead of being traced.
    """


class RequiresGradRestartAnalysis(RestartAnalysis):
    """Raised when a source-less requires_grad_() intermediate leaks as output.

    On restart, requires_grad_() will graph break instead of being traced,
    preserving partial acceleration for code before the call.
    """


class CellAliasRestartAnalysis(RestartAnalysis):
    """Raised when a cell shared with a class built during tracing may hold
    a value that differs between calls, or when a cell whose contents were
    copied into such a class is stored to.

    On restart, the class statement graph breaks instead of being traced.
    """


class UnspecializeRestartAnalysis(RestartAnalysis):
    pass


class CompileCollectiveRestartAnalysis(RestartAnalysis):
    pass


class TensorifyScalarRestartAnalysis(RestartAnalysis):
    pass


# Used (primarily for backends) to skip tracing the current frame
# and all future invocations of it.
# NOTE: this does NOT cause a graph break, and thus no graph break messages
# will be issued!
class SkipFrame(TorchDynamoException):
    pass


class TorchRuntimeError(TorchDynamoException):
    def __init__(self, msg: str, real_stack: StackSummary | None = None) -> None:
        super().__init__(msg)
        self.msg = msg
        self.real_stack = (
            real_stack
            if real_stack is not None
            else torch._guards.TracingContext.extract_stack()
        )


class InvalidBackend(TorchDynamoException):
    def __init__(self, name: str, suggestions: list[str] | None = None) -> None:
        msg = f"Invalid backend: {name!r}"
        msg += (
            f", did you mean: {', '.join(map(repr, suggestions))}?"
            if suggestions
            else "."
        )
        msg += " See `torch._dynamo.list_backends()` for available backends."
        super().__init__(msg)


class ResetRequired(TorchDynamoException):
    def __init__(self) -> None:
        super().__init__(
            textwrap.dedent(
                """
                Must call `torch._dynamo.reset()` before changing backends.  Detected two calls to
                `torch.compile()` with a different backend compiler arguments.
                """
            )
        )


class ShortenTraceback(TorchDynamoException):
    def __init__(
        self,
        *args: object,
        first_useful_frame: types.FrameType | None,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.first_useful_frame = first_useful_frame

    def remove_dynamo_frames(self) -> typing.Self:
        tb = self.__traceback__
        if self.first_useful_frame is None or tb is None or config.verbose:
            return self
        while tb.tb_frame is not self.first_useful_frame:
            tb = tb.tb_next
            if tb is None:
                raise AssertionError("internal error, please report a bug")
        return self.with_traceback(tb)


class BackendCompilerFailed(ShortenTraceback):
    def __init__(
        self,
        backend_fn: object,
        inner_exception: Exception,
        first_useful_frame: types.FrameType | None,
    ) -> None:
        self.backend_name: str = getattr(backend_fn, "__name__", "?")
        self.inner_exception = inner_exception
        msg = f"backend={self.backend_name!r} raised:\n{type(inner_exception).__name__}: {inner_exception}"
        super().__init__(msg, first_useful_frame=first_useful_frame)


@dataclass(frozen=True)
class InputRealizationFailure:
    source: Source
    value: object
    guards: tuple[Guard, ...]


# NOTE: important invariant! Almost any exception handler that handles Unsupported
# should NOT suppress the exception if skip_frame is set!
# skip_frame is used by symbolic_convert.py to bubble up Unsupported exceptions to convert_frame to cause
# a frame skip. Once the Unsupported exn is in convert_frame, we will always skip, so skip_frame
# won't be checked
class Unsupported(TorchDynamoException):
    input_realization_failure: InputRealizationFailure | None = None

    def __init__(
        self,
        msg: str,
        # TODO: make this argument required once we remove Unsupported subclasses
        gb_type: str = "",
        skip_frame: bool = False,
        *,
        case_name: str | None = None,
        real_stack: StackSummary | None = None,
        preserve_skip_frame_after_inline: bool = False,
        apply_to_code: bool = True,
        input_realization_failure: InputRealizationFailure | None = None,
    ) -> None:
        super().__init__(msg)
        if not real_stack:
            real_stack = torch._guards.TracingContext.extract_stack()
        self.real_stack = real_stack
        self.msg = msg
        self.skip_frame = skip_frame
        self.preserve_skip_frame_after_inline = preserve_skip_frame_after_inline
        self.apply_to_code = apply_to_code
        self.input_realization_failure = input_realization_failure
        self.category: str | None = None
        self.add_to_stats()
        self.gb_type: str | None = gb_type
        self.logged = False

    def remove_from_stats(self) -> None:
        if self.category is None:
            raise AssertionError("category must be set before removing from stats")
        counters[self.category][self.msg] -= 1
        if counters[self.category][self.msg] <= 0:
            del counters[self.category][self.msg]

    def add_to_stats(self, category: str = "unimplemented") -> None:
        self.category = category
        counters[category][self.msg] += 1


class UnknownPropertiesDuringBackwardTrace(TorchDynamoException):
    pass


class RecompileError(TorchDynamoException):
    pass


class InfiniteGeneratorError(TorchDynamoException):
    # Raised when the number of yielded values is greater than MAX_ITERATOR_LIMIT
    pass


class CondOpArgsMismatchError(TorchDynamoException):
    """
    Internal error from cond() due to arguments mismatch.
    """


class UserErrorType(Enum):
    DYNAMIC_CONTROL_FLOW = auto()
    ANTI_PATTERN = auto()
    STANDARD_LIBRARY = auto()
    CONSTRAINT_VIOLATION = auto()
    DYNAMIC_DIM = auto()
    INVALID_INPUT = auto()
    INVALID_OUTPUT = auto()
    UNSUPPORTED_ALIASED_MUTATED_DYNAMIC_INPUTS = auto()


class UserError(TorchDynamoException):
    def __init__(
        self, error_type: UserErrorType, msg: str, case_name: str | None = None
    ) -> None:
        """
        Type of errors that would be valid in Eager, but not supported in TorchDynamo.
        The error message should tell user about next actions.

        error_type: Type of user error
        msg: Actionable error message
        case_name: (Optional) Unique name (snake case) for the usage example in exportdb.
        """
        if case_name is not None:
            if not isinstance(case_name, str):
                raise AssertionError(f"case_name must be a str, got {type(case_name)}")
            if msg.endswith("."):
                msg += " "
            else:
                msg += "\n"
            msg += exportdb_error_message(case_name)
        super().__init__(msg)
        self.real_stack = torch._guards.TracingContext.extract_stack()
        self.skip_frame = False
        self.preserve_skip_frame_after_inline = False
        self.logged = False
        self.error_type = error_type
        self.msg = msg
        self.message = msg


# debug exception thrown when tracing torch._dynamo.step_unsupported()
class StepUnsupported(TorchDynamoException):
    def __init__(self, msg: str, real_stack: StackSummary | None = None) -> None:
        super().__init__(msg)
        self.msg = msg
        if not real_stack:
            real_stack = torch._guards.TracingContext.extract_stack()
        self.real_stack = real_stack
        self.logged = False


class UnsafeScriptObjectError(TorchDynamoException):
    pass


class UncapturedHigherOrderOpError(TorchDynamoException):
    def __init__(self, msg: str, real_stack: StackSummary | None = None) -> None:
        super().__init__(msg)
        self.msg = msg
        self.real_stack = (
            real_stack
            if real_stack is not None
            else torch._guards.TracingContext.extract_stack()
        )


# TODO: I'm a little uncertain about what error classification we should have
# for this.  This is potentially a user error, but regressions in
# specialization in PyTorch proper could also trigger this problem
class FailOnRecompileLimitHit(Exception):
    pass


class PackageError(TorchDynamoException):
    pass


class ObservedException(TorchDynamoException):
    # An exception observed during the tracing. This exception is used by Dynamo to handle exceptions.
    def __init__(
        self, *args: object, real_stack: StackSummary | None = None, **kwargs: object
    ) -> None:
        super().__init__(*args, **kwargs)
        self.real_stack: StackSummary = (
            real_stack
            if real_stack is not None
            else torch._guards.TracingContext.extract_stack()
        )


class ObservedUserStopIteration(ObservedException):
    # An UserStopIteration exception observed during the Dynamo tracing (e.g Dynamo tracing __next__)
    # Preserve CPython's value attribute for external inspection; Dynamo tracks the
    # symbolic payload separately through ExceptionVariable.args.
    value: object | None

    # Reference `StopIteration_init` in CPython
    # https://github.com/python/cpython/blob/3.11/Objects/exceptions.c#L568-L584
    def __init__(
        self, *args: object, real_stack: StackSummary | None = None, **kwargs: object
    ) -> None:
        super().__init__("unhandled `raise StopIteration`", real_stack=real_stack)
        if len(args) > 0:
            self.value = args[0]
        else:
            self.value = None


class ObservedLookupError(ObservedException):
    # A LookupError exception to be raised from inside Dynamo tracing. This can happen on __getitem__
    pass


class ObservedIndexError(ObservedLookupError):
    # An IndexError exception to be raised from inside Dynamo tracing. This can happen on list __getitem__
    pass


class ObservedKeyError(ObservedLookupError):
    # A KeyError exception to be raised from inside Dynamo tracing. This can happen on dict __getitem__
    pass


class ObservedGeneratorExit(ObservedException):
    pass


class ObservedAttributeError(ObservedException):
    # An AttributeError exception to be raised from inside Dynamo tracing. This can happen on user defined object __getattr__
    pass


class ObservedRuntimeError(ObservedException):
    # A RuntimeError exception to be raised from inside Dynamo tracing. This can happen on generator.throw(..) method
    pass


class ObservedNotImplementedError(ObservedException):
    pass


class ObservedTypeError(ObservedException):
    # A TypeError exception to be raised from inside Dynamo tracing. This can happen on generator.send(..) method
    pass


class FakeTensorObservedException(ObservedException):
    pass


observed_exception_map = {
    StopIteration: ObservedUserStopIteration,
    LookupError: ObservedLookupError,
    IndexError: ObservedIndexError,
    GeneratorExit: ObservedGeneratorExit,
    KeyError: ObservedKeyError,
    AttributeError: ObservedAttributeError,
    RuntimeError: ObservedRuntimeError,
    NotImplementedError: ObservedNotImplementedError,
    TypeError: ObservedTypeError,
}


class UnhandledDescriptorError(NotImplementedError):
    """Raised by object_generic_getattr when a descriptor type is not
    recognized by _resolve_descriptor_get.  Subclasses NotImplementedError
    so callers that catch NotImplementedError (e.g., generic_getattr's
    graph-break fallback) still work, but callers that want to
    distinguish unhandled descriptors from other NotImplementedErrors can
    catch this specifically.
    """


class TritonUnavailableError(RuntimeError):
    """
    Raised by DeviceInterface.raise_if_triton_unavailable to signal that a
    device cannot run Triton (e.g. no Triton backend was built for it).

    Subclasses RuntimeError so existing callers that catch RuntimeError keep
    working, while callers that only want to react to Triton unavailability -
    such as has_triton() - can catch this specific type instead of swallowing
    every RuntimeError, which would hide unrelated bugs.
    """


def get_dynamo_observed_exception(exc_type: type[Exception]) -> type[ObservedException]:
    if exc_type not in observed_exception_map:
        name = getattr(exc_type, "__name__", str(exc_type))
        observed_exception_map[exc_type] = type(  # type: ignore[assignment]
            f"Observed{name}Error", (ObservedException,), {}
        )
    # pyrefly: ignore [bad-index]
    return observed_exception_map[exc_type]


def raise_observed_exception(
    exc_type: type[Exception],
    tx: InstructionTranslatorBase,
    *,
    args: Sequence[object] | None = None,
    kwargs: dict[str, VariableTracker] | None = None,
) -> NoReturn:
    from .variables.base import VariableTracker
    from .variables.builder import SourcelessBuilder

    if args:
        # Callers commonly forward a real exception's .args, whose members are
        # not all strings (TypeError("msg", 42)). Anything that is not already
        # a VariableTracker has to be wrapped, or it reaches the VT machinery raw.
        args_ = [
            arg
            if isinstance(arg, VariableTracker)
            else SourcelessBuilder.create(tx, arg)
            for arg in args
        ]
    else:
        args_: list[VariableTracker] = []

    # CPython here raises an exception. Since there is no python code, we have to manually setup the exception
    # stack and raise the exception.
    exception_vt = SourcelessBuilder.create(tx, exc_type).call_function(
        tx, args_, kwargs or {}
    )
    tx.do_raise(exception_vt, None)


def raise_attribute_error(tx: InstructionTranslatorBase, msg: str) -> NoReturn:
    """Raise an AttributeError as an observed exception during tracing."""
    raise_observed_exception(AttributeError, tx, args=[msg])


def raise_type_error(tx: InstructionTranslatorBase, msg: str) -> NoReturn:
    """Raise a TypeError as an observed exception during tracing."""
    raise_observed_exception(TypeError, tx, args=[msg])


def raise_value_error(tx: InstructionTranslatorBase, msg: str) -> NoReturn:
    """Raise a ValueError as an observed exception during tracing."""
    raise_observed_exception(ValueError, tx, args=[msg])


def raise_name_error(tx: InstructionTranslatorBase, name: str) -> NoReturn:
    """Raise a NameError as an observed exception during tracing.

    `kwargs` keeps the built exception's `.name` set to `name`, matching what
    CPython sets; test_exceptions.py asserts it.
    """
    from .variables import ConstantVariable

    raise_observed_exception(
        NameError,
        tx,
        args=[f"name '{name}' is not defined"],
        kwargs={"name": ConstantVariable.create(name)},
    )


def handle_observed_exception(tx: Any) -> None:
    # This is essentially exception handling code, equivalent of this pseudo code
    #
    # try:
    #     ... somebody raising StopIteration
    # except StopIteration
    #     pass
    #
    # If this was going through the python code, we would have called exception_handler method, but FOR_ITER
    # handles the exception completely in CPython. For example for 3.11, the resulting bytecode is
    #
    #
    #   6          46 LOAD_GLOBAL              2 (StopIteration)
    #              58 RAISE_VARARGS            1
    #         >>   60 PUSH_EXC_INFO

    #   7          62 LOAD_GLOBAL              2 (StopIteration)
    #              74 CHECK_EXC_MATCH
    #              76 POP_JUMP_FORWARD_IF_FALSE     3 (to 84)
    #              78 POP_TOP

    #   8          80 POP_EXCEPT
    #

    # Fortunately this translates to a simple pop from the exn_vt_stack
    tx.exn_vt_stack.clear_current_exception()


# These exceptions are ok to fallback to eager/graph_break.
exceptions_allowed_to_be_fallback = (
    torch._subclasses.fake_tensor.DataDependentOutputException,
    torch._subclasses.fake_tensor.DynamicOutputShapeException,
    torch._subclasses.fake_tensor.UnsupportedOperatorException,
    torch._subclasses.fake_tensor.UnsupportedFakeTensorException,
    torch._subclasses.fake_tensor.UnsupportedMutationAliasingException,
)


def unimplemented_with_warning(
    e: Exception,
    code: types.CodeType,
    *,
    gb_type: str,
    context: str,
    explanation: str,
    hints: list[str],
    log_warning: bool = True,
) -> NoReturn:
    # This function calls unimplemented internally and eventually graph breaks
    # or falls to eager. unimplemented itself does not print any user warnings,
    # i.e., its very silent. This helper function is intended when an error is
    # encountered in the torch.compile stack which is worth showing as warning
    # to the user. For example, if AOT Autograd backend fails with a fake tensor
    # exception, its ok to fallback to eager but not silently. Here, we can use
    # this function to log the message and the stack trace. Callers can disable
    # the user warning while keeping structured/debug graph-break logging.
    graph_break_msg = format_error_msg_verbose(e, code)
    torch._logging.trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "dynamo_graph_break_reason",
            "encoding": "string",
        },
        payload_fn=lambda: graph_break_msg,
    )
    graph_breaks_log.debug("%s", graph_break_msg)
    _unimplemented = unimplemented
    # to prevent a graph break registry entry
    _unimplemented(
        gb_type=gb_type,
        context=context,
        explanation=explanation,
        hints=hints,
        from_exc=e,
        log_warning=log_warning,
    )


def format_graph_break_message(
    gb_type: str,
    context: str,
    explanation: str,
    hints: list[str],
) -> str:
    explanation = textwrap.indent(explanation, "    ").lstrip()
    hints_str = "\n".join(
        "  Hint: " + textwrap.indent(hint, "    ").lstrip() for hint in hints
    )
    context = textwrap.indent(context, "    ").lstrip()

    msg = f"""\
{gb_type}
  Explanation: {explanation}
{hints_str}

  Developer debug context: {context}"""
    documentation_link = get_gbid_documentation_link(gb_type)

    if documentation_link:
        msg += f"\n\n For more details about this graph break, please visit: {documentation_link}"

    return msg


@lru_cache(maxsize=1)
def _load_gb_type_to_gb_id_map() -> dict[str, Any]:
    """
    Loads the gb_type to gb_id map from the graph break registry from JSON file with caching.

    Includes historical gb_type (mapping behavior of duplicate gb_types with different gb_ids is undefined).
    """
    try:
        script_dir = Path(__file__).resolve().parent
        registry_path = get_file_path_2(
            "", str(script_dir), "graph_break_registry.json"
        )
        with open(registry_path) as f:
            registry = json.load(f)
    except Exception:
        log.exception("Error accessing the registry file")
        # pyrefly: ignore [implicit-any]
        registry = {}

    mapping = {}
    for k, v in registry.items():
        for entry in v:
            mapping[entry["Gb_type"]] = k

    return mapping


def get_gbid_documentation_link(gb_type: str) -> str | None:
    """
    Retrieves the GBID documentation link for a given graph break type.

    Args:
        gb_type: The graph break type to look up.

    Returns:
        A string containing the documentation URL if found, otherwise None.
    """
    GRAPH_BREAK_SITE_URL = (
        "https://meta-pytorch.github.io/compile-graph-break-site/gb/"  # @lint-ignore
    )

    gb_type_to_gb_id_map = _load_gb_type_to_gb_id_map()

    if gb_type in gb_type_to_gb_id_map:
        return (
            f"{GRAPH_BREAK_SITE_URL}gb{gb_type_to_gb_id_map[gb_type].lstrip('GB')}.html"
        )

    return None


_NOTHING = object()


def unimplemented(
    *,
    gb_type: str,
    context: str,
    explanation: str,
    hints: list[str],
    from_exc: Any = _NOTHING,
    log_warning: bool = False,
    skip_frame: bool = False,
    preserve_skip_frame_after_inline: bool = False,
    apply_to_code: bool = True,
    input_realization_failure: InputRealizationFailure | None = None,
) -> NoReturn:
    """
    Called within dynamo to cause a graph break.
    Args:
        gb_type: Context-free graph break type. It should be a short string without any
                 information specific to the tracing context (i.e. no dynamically-generated strings)
        context: Developer context for the graph break. It can contain tracing context/dynamic strings.
        explanation: User-facing context-dependent explanation for the graph break. Can be dynamic.
        hints: List of user-facing hints for the graph break.
        preserve_skip_frame_after_inline: Keep skip_frame=True if this graph break
                 is raised from an inlined function and bubbles to the parent frame.
        apply_to_code: Cache the resulting frame execution strategy on the code object.
    """

    msg = format_graph_break_message(gb_type, context, explanation, hints)

    if log_warning:
        log.warning(msg)
    options: dict[str, Any] = {
        "preserve_skip_frame_after_inline": preserve_skip_frame_after_inline,
        "apply_to_code": apply_to_code,
        "input_realization_failure": input_realization_failure,
    }
    if from_exc is not _NOTHING:
        past_real_stack = None
        if hasattr(from_exc, "real_stack"):
            past_real_stack = from_exc.real_stack
        options["real_stack"] = past_real_stack
        if isinstance(from_exc, (Unsupported, StepUnsupported)):
            msg = f"{from_exc.msg}\n\n*** While handling this graph break, another graph break occurred: ***\n\n{msg}"
        if isinstance(from_exc, Unsupported):
            # noqa: GB_REGISTRY
            raise Unsupported(msg, gb_type, skip_frame, **options)
        # noqa: GB_REGISTRY
        raise Unsupported(msg, gb_type, skip_frame, **options) from from_exc
    # noqa: GB_REGISTRY
    raise Unsupported(msg, gb_type, skip_frame, **options)


# KeyError has special handling for its args
# see https://github.com/python/cpython/blob/3.11/Objects/exceptions.c#L2534 for details
class KeyErrorMsg:
    def __init__(self, value: object) -> None:
        self.value = value

    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return self.__str__()


def augment_exc_message_with_hop_name(exc: Exception, msg: str) -> str:
    # Add HOP context right after before the explanation if present;
    # otherwise after the message
    if hasattr(exc, "_hop_name"):
        lines = msg.partition("\n  Explanation:")
        msg = (
            f"{lines[0]}\n  Higher Order Operator: {exc._hop_name}{lines[1]}{lines[2]}"  # type: ignore[attr-defined]
        )

    return msg


def augment_exc_message(exc: Exception, msg: str = "\n", export: bool = False) -> None:
    exc.innermost_user_frame_summary = None  # type: ignore[attr-defined]

    real_stack = get_real_stack(exc)
    if real_stack is not None and len(real_stack) > 0:
        exc.innermost_user_frame_summary = real_stack[-1]  # type: ignore[attr-defined]
        msg += f"\nfrom user code:\n {format_user_stack(real_stack)}"

    if config.replay_record_enabled and hasattr(exc, "record_filename"):
        msg += (
            f"\nLast frame execution written to {exc.record_filename}. To run only this frame while debugging, run\
 torch._dynamo.replay('{exc.record_filename}').\n"
        )

    show_verbose_hint = real_stack is not None or isinstance(exc, ShortenTraceback)
    if not config.verbose and show_verbose_hint:
        stack_trace = (
            "the full Dynamo stack trace"
            if isinstance(exc, ShortenTraceback)
            else "the internal stack trace"
        )
        msg += (
            f"\nSet TORCHDYNAMO_VERBOSE=1 for {stack_trace} "
            "(please do this especially if you're reporting a bug to PyTorch). "
            'For even more developer context, set TORCH_LOGS="+dynamo"\n'
        )

    if hasattr(exc, "inner_exception") and hasattr(
        exc.inner_exception, "minifier_path"
    ):
        if hasattr(exc.inner_exception, "buck_command"):
            msg += (
                f"\nMinifier script written to {exc.inner_exception.minifier_path}. Run "
                f"this buck command to find the smallest traced graph "
                f"which reproduces this error: {exc.inner_exception.buck_command}\n"
            )
        else:
            msg += (
                f"\nMinifier script written to {exc.inner_exception.minifier_path}. Run "
                "this script to find the smallest traced graph which reproduces this error.\n"
            )

    old_msg = "" if len(exc.args) == 0 else str(exc.args[0])

    old_msg = augment_exc_message_with_hop_name(exc, old_msg)

    if isinstance(exc, KeyError):
        exc.args = (KeyErrorMsg(old_msg + msg),) + exc.args[1:]
    else:
        new_msg = old_msg + msg
        exc.args = (new_msg,) + exc.args[1:]


_MAX_USER_STACK_SOURCE_LINES = 5


def _format_frame_summary(frame: FrameSummary) -> str:
    lineno = frame.lineno
    colno = getattr(frame, "colno", None)
    end_colno = getattr(frame, "end_colno", None)
    end_lineno = getattr(frame, "end_lineno", None)
    if end_lineno is None:
        end_lineno = lineno

    line_count = (
        end_lineno - lineno + 1
        if lineno is not None and end_lineno is not None
        else None
    )
    if (
        lineno is not None
        and colno is not None
        and end_colno is not None
        and line_count is not None
        and 1 <= line_count <= _MAX_USER_STACK_SOURCE_LINES
        and (end_lineno != lineno or end_colno > colno)
    ):
        source_range = format_source_range(
            frame.filename,
            lineno,
            end_lineno,
            colno,
            end_colno,
            function_name=frame.name,
        )
        if source_range:
            header = f'  File "{frame.filename}", line {lineno}, in {frame.name}\n'
            source_range = textwrap.dedent(source_range).rstrip("\n")
            return header + textwrap.indent(source_range, "    ") + "\n"

    if line_count is not None and line_count > _MAX_USER_STACK_SOURCE_LINES:
        # Keep the fallback bounded and avoid markers that bypass our display-width
        # handling.
        frame = FrameSummary(
            frame.filename,
            frame.lineno,
            frame.name,
            line=frame.line,
        )
    return "".join(format_list([frame]))


class _UserStackSummary(StackSummary):
    def format_frame_summary(self, frame_summary: FrameSummary, **kwargs: Any) -> str:
        return _format_frame_summary(frame_summary)


def format_user_stack(stack: StackSummary | list[FrameSummary]) -> str:
    summary = _UserStackSummary()
    # StackSummary.from_list() normalizes any legacy tuple entries, but it
    # constructs StackSummary directly rather than preserving subclasses.
    summary.extend(StackSummary.from_list(stack))
    return "".join(summary.format())


def get_exc_message(
    e: Exception, compile_id: CompileId
) -> tuple[str | None, int | None]:
    filename = None
    lineno = None
    if e.innermost_user_frame_summary is not None:  # type: ignore[attr-defined]
        filename = e.innermost_user_frame_summary.filename  # type: ignore[attr-defined]
        lineno = e.innermost_user_frame_summary.lineno  # type: ignore[attr-defined]
    e.compile_id = compile_id  # type: ignore[attr-defined]
    return filename, lineno


def _extract_stack_with_positions() -> StackSummary:
    # traceback.extract_stack() does not populate colno/end_colno on
    # FrameSummary, even though the data is available on live frames via
    # f_lasti + co_positions(). This means traceback.format_list() never
    # renders caret annotations for stacks captured this way. We do it
    # manually here so that "stack above dynamo" frames get carets.
    frames: list[types.FrameType] = []
    frame = sys._getframe(1)
    while frame is not None:
        # filter_stack would drop this frame and all those it called.
        if "convert_frame" in frame.f_code.co_filename:
            frames.clear()
        else:
            frames.append(frame)
        frame = frame.f_back

    stack = StackSummary()
    for frame in reversed(frames):
        code = frame.f_code
        kwargs: dict[str, Any] = {}
        lineno = frame.f_lineno
        if frame.f_lasti >= 0:
            # Take the one entry instead of listing them all: this runs for every
            # frame of the stack, and long functions have thousands of entries.
            idx = frame.f_lasti // 2
            position = next(islice(code.co_positions(), idx, None), None)
            if position is not None:
                start_lineno, end_lineno, colno, end_colno = position
                if start_lineno is not None:
                    lineno = start_lineno
                kwargs["end_lineno"] = end_lineno
                kwargs["colno"] = colno
                kwargs["end_colno"] = end_colno
        stack.append(
            FrameSummary(
                code.co_filename,
                lineno,
                code.co_name,
                lookup_line=False,
                **kwargs,
            )
        )
    return stack


def get_stack_above_dynamo() -> StackSummary:
    return filter_stack(_extract_stack_with_positions())


def get_real_stack(
    exc: Exception, frame: DynamoFrameType | None = None
) -> StackSummary | None:
    real_stack = getattr(exc, "real_stack", None)
    if real_stack is None:
        return None

    # NB: it's possible for real_stack to be []; we still attempt to
    # report a stack anyway because the stack_above_dynamo may still
    # be useful for debugging

    if frame is not None:
        # NB: frame is PyInterpreterFrame on Python 3.11 and later,
        # not a TRUE frame object.  You can't actually feed it
        # to traceback because it doesn't have enough information.
        # To solve this problem, we technically should just materialize
        # the frame, the same way _PyFrame_GetFrameObject would do
        # (but we cannot actually do this, because this populates
        # frame_obj field, which default eval frame doesn't like).
        #
        # Fortunately, in this case, we can hack it: there's no need
        # to actually use the truly top frame, we can just extract
        # from where we are right now and rely on filter_stack to
        # get rid of all the dynamo frames.  For ease of testing
        # we apply this behavior to ALL Python versions
        stack_above_dynamo = get_stack_above_dynamo()
    else:
        stack_above_dynamo = StackSummary()

    return StackSummary.from_list(stack_above_dynamo + real_stack)


# filter out all frames after entering dynamo
def filter_stack(stack: StackSummary) -> StackSummary:
    user_stack = StackSummary()
    for frame in stack:
        if frame.filename is None:
            continue
        if "convert_frame" in frame.filename:
            break
        if "eval_frame" in frame.filename or (
            frame.line and "torch._dynamo.optimize(" in frame.line
        ):
            continue
        user_stack.append(frame)

    return user_stack


def remove_resume_prefix(name: str) -> str:
    from .resume_execution import TORCH_DYNAMO_RESUME_IN_PREFIX

    match = re.match(f"{TORCH_DYNAMO_RESUME_IN_PREFIX}_(\\w+)_at_\\d+", name)
    if match:
        return match.group(1)
    return name


def collapse_resume_frames(stack: StackSummary | list[FrameSummary]) -> StackSummary:
    """
    When we graph break, we create a resume function and make a regular Python call
    to it, which gets intercepted by Dynamo. This behavior is normally shown in the
    traceback, which can be confusing to a user. So we can filter out resume frames
    for better traceback clarity.

    Example:
    File "..." line 3, in f
        <line 3>
    File "..." line 5, in torch_dynamo_resume_in_f_at_80
        <line 5>
    File "..." line 10, in torch_dynamo_resume_in_f_at_120
        <line 10>

    becomes
    File "..." line 10, in f
        <line 10>
    """

    new_stack = StackSummary()
    for frame in stack:
        if frame.filename is None:
            continue
        name = remove_resume_prefix(frame.name)
        if new_stack and name and new_stack[-1].name == name:
            new_stack[-1] = frame
            frame.name = name
        else:
            frame.name = name
            new_stack.append(frame)

    return new_stack


def format_error_msg_verbose(
    exc: Exception,
    code: types.CodeType,
    record_filename: str | None = None,
    frame: DynamoFrameType | None = None,
) -> str:
    msg = (
        f"WON'T CONVERT {code.co_name} {code.co_filename} line {code.co_firstlineno}\n"
    )
    msg += "=" * 10 + " TorchDynamo Stack Trace " + "=" * 10 + "\n"
    msg += format_exc()
    real_stack = get_real_stack(exc, frame)
    if real_stack is not None:
        msg += (
            "\n"
            + "=" * 10
            + " The above exception occurred while processing the following code "
            + "=" * 10
            + "\n\n"
        )
        msg += format_user_stack(real_stack)
        msg += "\n"
        msg += "=" * 10

    return msg


def format_frame_info(code: types.CodeType) -> str:
    return (
        f"{getattr(code, 'co_name', '<unknown>')} "
        f"({getattr(code, 'co_filename', '<unknown>')} "
        f"line {getattr(code, 'co_firstlineno', 0)})"
    )


def format_skip_frame_message(code: types.CodeType | None, reason: str) -> str:
    if code is not None:
        frame_info = format_frame_info(code)
        return (
            f"torch.compile intentionally decided to skip the frame {frame_info} and fall back to eager.\n"
            f"Reason: {reason}"
        )
    else:
        return (
            f"torch.compile intentionally decided to skip the frame and fall back to eager.\n"
            f"Reason: {reason}"
        )


def format_error_msg(
    exc: Exception,
    code: types.CodeType,
    record_filename: str | None = None,
    frame: DynamoFrameType | None = None,
) -> str:
    if config.verbose:
        return format_error_msg_verbose(exc, code, record_filename, frame)
    return f"WON'T CONVERT {code.co_name} {code.co_filename}\
 line {code.co_firstlineno} \ndue to: \n{format_exc()}"
