"""
Variable trackers for generator functions defined in traced code and the
generator objects they return, including functions decorated with
``@contextlib.contextmanager``.
"""

import sys
import types
from typing import Any, Literal, Never, TYPE_CHECKING

import torch

from .. import graph_break_hints, variables
from ..bytecode_transformation import is_generator
from ..exc import (
    get_dynamo_observed_exception,
    InfiniteGeneratorError,
    ObservedException,
    ObservedGeneratorExit,
    ObservedUserStopIteration,
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    unimplemented,
    Unsupported,
)
from ..utils import FrameState, unpack_iterable
from .base import GetSet, Method, readonly_setter, unmodeled_setter, VariableTracker
from .constant import ConstantVariable
from .exception import FrameVariable
from .functions import (
    BaseUserFunctionVariable,
    PT2_ISSUE_TRACKER_URL,
    SkipFunctionVariable,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import (
        InliningGeneratorInstructionTranslator,
        InliningInstructionTranslator,
        InstructionTranslatorBase,
    )


class LocalGeneratorObjectVariable(VariableTracker):
    # PyGen_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/genobject.c#L814
    _cpython_type = types.GeneratorType

    def __init__(
        self,
        code: types.CodeType,
        f_globals: dict[str, Any],
        inline_tracer: "InliningGeneratorInstructionTranslator",
        name: VariableTracker,
        qualname: VariableTracker,
        is_dynamo_polyfill_generator: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.code = code
        self.f_globals = f_globals
        # gen_new_with_qualname copies the function's __name__/__qualname__
        # when the generator is created.
        self.name = name
        self.qualname = qualname
        self.inline_tracer = inline_tracer
        self.remaining_items: list[VariableTracker] = []
        self.frame = FrameVariable(inline_tracer)  # noqa: RVT001
        inline_tracer.output.track_generator(self)
        self.is_dynamo_polyfill_generator = is_dynamo_polyfill_generator

    def get_code(self) -> types.CodeType:
        return self.code

    def get_filename(self) -> str:
        return self.get_code().co_filename

    def get_name(self) -> str:
        return self.get_code().co_name

    def get_function(self) -> Never:
        raise NotImplementedError("get_function")

    def has_self(self) -> bool:
        return False

    def is_dynamo_polyfill(self) -> bool:
        return self.is_dynamo_polyfill_generator

    def __name__(self) -> str:
        return self.get_name()

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.get_name()})"

    __repr__ = __str__

    def reconstruct(self, codegen: "PyCodegen") -> None:
        from torch._dynamo.side_effects import (
            disallow_side_effects_in_generator,
            GeneratorReconstructionMode,
        )
        from torch._dynamo.symbolic_convert import (
            save_and_restart_speculation_log,
            temporarely_allow_writes_to_output_graph,
        )

        tx = codegen.tx
        save = save_and_restart_speculation_log(tx)
        mode = (
            GeneratorReconstructionMode.TENSOR_ONLY
            if self.is_dynamo_polyfill()
            else GeneratorReconstructionMode.STRICT
        )
        disallow = disallow_side_effects_in_generator(
            tx,
            mode=mode,
        )
        temp = temporarely_allow_writes_to_output_graph(tx)

        with save, disallow, temp:
            if not self._frame_state_finished():
                self.remaining_items = unpack_iterable(tx, self)  # type: ignore[bad-argument-type]
            variables.ListIteratorVariable(self.remaining_items).reconstruct(codegen)

    def get_globals(self) -> dict[str, Any]:
        return self.f_globals

    def python_type(self) -> type:
        return types.GeneratorType

    def pygen_yf(self) -> VariableTracker | None:
        if self.inline_tracer.frame_state == FrameState.FRAME_SUSPENDED_YIELD_FROM:
            if sys.version_info >= (3, 15):
                ind = -2
            else:
                ind = -1
            return self.inline_tracer.stack[ind]
        return None

    def gen_send_ex2(
        self,
        tx: "InstructionTranslatorBase",
        arg: VariableTracker,
        exc: bool,
    ) -> VariableTracker:
        # https://github.com/python/cpython/blob/f31a89bb901067dd105b00cfa90523cf7ffdbbdd/Objects/genobject.c#L259
        tracer = self.inline_tracer

        if (
            tracer.frame_state == FrameState.FRAME_CREATED
            and not arg.is_constant_none()
        ):
            raise_type_error(
                tx,
                "can't send non-None value to a just-started generator",
            )

        if tracer.frame_state == FrameState.FRAME_EXECUTING:
            raise_value_error(tx, "generator already executing")

        if self._frame_state_finished():
            raise_observed_exception(StopIteration, tx)

        tracer.frame_state = FrameState.FRAME_EXECUTING

        try:
            # Hierarchically, tx can be seen as the parent of the inline tracer
            # created on call_function. Any exception needs to be propagated to tx
            # for Dynamo to behave correctly
            tracer.push(arg)
            tracer.exn_vt_stack.push_segment(tracer.gi_exc_state)
            try:
                if exc:
                    self.throw_pending()
                return tracer.inline_call_()
            finally:
                tracer.exn_vt_stack.pop_segment()
        except ObservedUserStopIteration:
            # PEP 479: pre-3.12 has no STOPITERATION_ERROR opcode, so convert a
            # StopIteration that escapes the generator body to RuntimeError here
            # at the frame boundary. https://github.com/python/cpython/pull/99006
            # A normal return sets FRAME_CLEARED and raises a synthetic
            # StopIteration to signal exhaustion; that one must stay a
            # StopIteration, so only convert when the body was still executing.
            was_executing = tracer.frame_state == FrameState.FRAME_EXECUTING
            tracer.frame_state = FrameState.FRAME_COMPLETED
            if sys.version_info < (3, 12) and was_executing:
                # Match CPython's _PyErr_FormatFromCause: set __context__ and
                # __cause__ directly rather than pushing onto the exception
                # stack (which must stay balanced -- genobject.c pops the
                # generator's gi_exc_state before the conversion runs, so the
                # caller's stack is left unchanged). do_raise sets __cause__;
                # set __context__ first so set_exception_obj's implicit chaining
                # leaves it untouched.
                prev = tracer.exn_vt_stack.get_raised_exception()
                rt = VariableTracker.build(tx, RuntimeError).call_function(
                    tx,
                    [VariableTracker.build(tx, "generator raised StopIteration")],
                    {},
                )
                rt.call_method(
                    tx,
                    "__setattr__",
                    [ConstantVariable.create("__context__"), prev],
                    {},
                )
                tx.do_raise(rt, prev)
            raise
        except ObservedException:
            # An exception propagating out of the generator frame finishes it,
            # mirroring CPython setting gi_frame_state = FRAME_CLEARED.
            tracer.frame_state = FrameState.FRAME_CLEARED
            raise
        except InfiniteGeneratorError:
            # test/dynamo/test_misc_iterators.py::test_iterator_limit
            unimplemented(
                gb_type="infinite generator detected",
                context="",
                explanation="Dynamo traced the YIELD_VALUE bytecode too many times. This could mean "
                "that we have attempted to trace an infinite generator.",
                hints=[
                    f"If you are sure that your generator is not infinite, please report a bug at {PT2_ISSUE_TRACKER_URL}.",
                    *graph_break_hints.USER_ERROR,
                ],
            )
        except Unsupported as e:
            torch._dynamo.eval_frame.skip_code(self.get_code())
            e.skip_frame = True
            if not tx.one_graph and not tx.error_on_graph_break:
                e.msg += "\n\nSkipping frame due to graph break in a generator's next() call."
            raise

    def gen_send_ex(
        self,
        tx: "InstructionTranslatorBase",
        arg: VariableTracker,
        exc: bool,
    ) -> VariableTracker:
        # rule of thumb for gen_send_ex2:
        # - PYGEN_RETURN => No exception raised
        # - PYGEN_ERROR => Exception raised
        # - PYGEN_NEXT => yielded - frame suspended
        # gen_send_ex raises StopIteration if gen_send_ex2 returns PYGEN_RETURN
        result = self.gen_send_ex2(tx, arg, exc)
        if self._frame_state_suspended():
            # PYGEN_NEXT
            return result
        else:
            # PYGEN_RETURN
            if result.is_constant_none():
                raise_observed_exception(StopIteration, tx)
            else:
                raise_observed_exception(StopIteration, tx, args=[result])

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/genobject.c#L832
        return self.gen_send_ex2(tx, ConstantVariable.create(None), False)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/genobject.c#L831
        return self

    # no nested graph breaks in generators
    def should_allow_nested_graph_breaks(self) -> Literal[False]:
        return False

    def _setup_exception(
        self, tx: "InstructionTranslatorBase", exc: VariableTracker
    ) -> None:
        # Set up the exception to be raised in the generator frame
        from torch._dynamo.symbolic_convert import ExceptionTypes, ExceptionVals

        # Instantiate if an exception type was passed (builtin or user-defined).
        if not isinstance(exc, (ExceptionTypes, ExceptionVals)):
            raise TypeError(
                f"Expected an exception type or instance, got {exc.python_type_name()}"
            )
        val = tx._create_exception_instance(exc)
        if not isinstance(val, ExceptionVals):
            raise AssertionError(f"Expected an exception variable, got {val}")
        self.inline_tracer.exn_vt_stack.set_raised_exception(val)

    def _frame_state_created(self) -> bool:
        return self.inline_tracer.frame_state == FrameState.FRAME_CREATED

    def _frame_state_finished(self) -> bool:
        state = self.inline_tracer.frame_state
        return state is FrameState.FRAME_COMPLETED or state is FrameState.FRAME_CLEARED

    def _frame_state_suspended(self) -> bool:
        return self.inline_tracer.frame_state in {
            FrameState.FRAME_SUSPENDED,
            FrameState.FRAME_SUSPENDED_YIELD_FROM,
        }

    def gen_send(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Sends a value into the generator function. Returns the next value
        # yielded by the generator, or raises StopIteration if the generator
        # exits without yielding another value
        return self.gen_send_ex(tx, args[0], False)

    def gen_close_iter(
        self, tx: "InstructionTranslatorBase", yf: VariableTracker
    ) -> bool:
        # https://github.com/python/cpython/blob/3.13/Objects/genobject.c (gen_close_iter)
        # Closes yf while this generator is marked as executing, like gen_close
        # and gen_throw do in CPython. Returns True if closing yf raised; the
        # exception is then the one currently raised in the generator frame.
        with self.inline_tracer.temporarily_set_frame_state(FrameState.FRAME_EXECUTING):
            try:
                # Only call yf.close() if it exists; e.g. tuple_iterator has no close().
                if isinstance(yf, LocalGeneratorObjectVariable):
                    yf.call_method(tx, "close", [], {})
                    return False
                from .object_protocol import generic_getattr

                meth = generic_getattr(tx, yf, "close", default=None)
                if meth is not None:
                    meth.call_function(tx, [], {})
            except ObservedException:
                return True
        return False

    def gen_close(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # * Raises a GeneratorExit at the point where the generator function was paused.
        # * If the generator function catches the exception and returns a
        # value, this value is returned from close() - Python 3.13+
        # * If the generator function is already closed, or raises GeneratorExit
        # (by not catching the exception), close() returns None.
        # * If the generator yields a value, a RuntimeError is raised.
        # * If the generator raises any other exception, it is propagated to the caller.
        # * If the generator has already exited due to an exception or normal
        # exit, close() returns None and has no other effect.

        # Return None if close is called on a just-started generator
        # See test GeneratorCloseCpythonTests::test_close_not_started

        tracer = self.inline_tracer
        if self._frame_state_created():
            tracer.frame_state = FrameState.FRAME_COMPLETED
            return ConstantVariable.create(None)

        if self._frame_state_finished():
            return ConstantVariable.create(None)

        yf = self.pygen_yf()
        err = self.gen_close_iter(tx, yf) if yf else False
        if not err:
            self._setup_exception(tx, VariableTracker.build(tx, GeneratorExit))

        try:
            self.gen_send_ex(tx, ConstantVariable.create(None), True)
        except ObservedGeneratorExit as e:
            # Drop the traceback to break the exception -> traceback -> frame ->
            # (raised_exception, self) reference cycle. Otherwise the generator's
            # inline_tracer (and the OutputGraph it points at) survives until
            # cyclic GC instead of being freed by refcount at frame exit.
            e.__traceback__ = None
            return ConstantVariable.create(None)
        except ObservedUserStopIteration:
            # generator returned a value while closing. gen_send_ex() raises
            # StopIteration with the value returned
            curr_exc = tracer.exn_vt_stack.get_raised_exception()
            if not isinstance(curr_exc, variables.ExceptionVariable):
                # make pyrefly happy
                raise AssertionError(
                    f"Expected current exception to be an ExceptionVariable, got {curr_exc}"
                ) from None
            if curr_exc.args:
                return curr_exc.args[0]
        else:
            # if it reaches here, the generator yielded a value while closing
            raise_observed_exception(
                RuntimeError,
                tx,
                args=["generator ignored GeneratorExit"],
            )
        return ConstantVariable.create(None)

    def throw_pending(self) -> None:
        tracer = self.inline_tracer
        curr_exc = tracer.exn_vt_stack.get_raised_exception()
        observed = get_dynamo_observed_exception(curr_exc.python_type())()
        curr_type = VariableTracker.build(tracer, curr_exc.exc_type)
        tracer.set_exception_obj(curr_type, curr_exc)
        tracer.exception_handler(observed)

    def gen_throw(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # * Raises an exception at the point where the generator was paused, and
        # returns the next value yielded by the generator.
        # * If the generator exits without yielding, raise StopIteration
        # * If the generator function does not catch the passed-in exception,
        # or raises a different exception, then that exception propagates to the caller.
        def throw_here():
            self._setup_exception(tx, arg)
            return self.gen_send_ex(tx, ConstantVariable.create(None), True)

        from torch._dynamo._exception_stack import pyerr_given_exception_match

        arg = args[1] if len(args) > 1 else args[0]
        yf = self.pygen_yf()
        tracer = self.inline_tracer

        if yf:
            # CPython has an extra flag for handling async generators
            if pyerr_given_exception_match(arg, GeneratorExit):
                self.gen_close_iter(tx, yf)
                return throw_here()

            try:
                with tracer.temporarily_set_frame_state(FrameState.FRAME_EXECUTING):
                    return yf.call_method(tx, "throw", [arg], {})
            except ObservedException:
                return self.gen_send_ex(tx, ConstantVariable.create(None), True)

        return throw_here()

    def _gen_getframe(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.0/Objects/genobject.c#L734
        if self._frame_state_finished():
            return ConstantVariable.create(None)
        return self.frame

    tp_methods = {
        "send": Method(gen_send),
        "close": Method(gen_close),
        "throw": Method(gen_throw),
    }
    # The generator is reconstructed as a list iterator, so a write to
    # __name__/__qualname__ could not be replayed.
    tp_getset = {
        "gi_frame": GetSet(_gen_getframe, readonly_setter),
        "__name__": GetSet(lambda self, tx: self.name, unmodeled_setter),
        "__qualname__": GetSet(lambda self, tx: self.qualname, unmodeled_setter),
    }


class ContextlibContextManagerLocalGeneratorObjectVariable(
    LocalGeneratorObjectVariable
):
    """
    .. note::

        This is only used when the function is annotated with @contextlib.contextmanager

        It is a special case of a generator function as we do not allow return a context manager
        from a torch.compile function.
    """


class LocalGeneratorFunctionVariable(BaseUserFunctionVariable):
    """functions that behaves like iterators

    .. note::

        This is a wrapper around (Nested)UserFunctionVariable
    """

    @classmethod
    def create(
        cls, vt: BaseUserFunctionVariable, **kwargs: Any
    ) -> "LocalGeneratorFunctionVariable":
        return cls(vt, **kwargs)

    def python_type(self) -> type:
        return types.FunctionType

    def __init__(
        self,
        vt: BaseUserFunctionVariable,
        *,
        generator_cls: type = LocalGeneratorObjectVariable,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.vt = vt
        self.generator_cls = generator_cls

    def __getattr__(self, name: str) -> Any:
        if name in self.__class__.__dict__:
            return getattr(self, name)
        return getattr(self.vt, name)

    # These need to be explicit so the custom __getattr__ doesn't fall back to the unimplemented base class version
    def bind_args(
        self,
        parent: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> dict[str, VariableTracker]:
        return self.vt.bind_args(parent, args, kwargs)

    def get_code(self) -> types.CodeType:
        return self.vt.get_code()

    def get_globals(self) -> dict[str, Any]:
        return self.vt.get_globals()

    def has_self(self) -> bool:
        return self.vt.has_self()

    def is_compiler_disabled(self) -> bool:
        return self.vt.is_compiler_disabled()

    def is_forbidden(self) -> bool:
        return self.vt.is_forbidden()

    def is_dynamo_polyfill(self) -> bool:
        return self.vt.is_dynamo_polyfill()

    def _build_inline_tracer(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "InliningInstructionTranslator":
        from torch._dynamo.symbolic_convert import InliningInstructionTranslator

        return InliningInstructionTranslator.build_inline_tracer(
            tx,
            self,
            args,
            kwargs,
        )

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if isinstance(self.vt, SkipFunctionVariable):
            unimplemented(
                gb_type="generator function over a skipped function",
                context=str(self.vt),
                explanation="Cannot trace a generator whose underlying function is skipped by Dynamo "
                "(e.g. defined in a skip-listed module), since its body cannot be symbolically traced.",
                hints=[*graph_break_hints.FUNDAMENTAL],
            )
        if not is_generator(self.vt.get_code()):
            unimplemented(
                gb_type="non-generator contextlib.contextmanager",
                context=str(self.vt.get_code()),
                explanation="Cannot compile function decorated with `@contextlib.contextmanager` that is not a generator"
                ", i.e. does not use `yield`",
                hints=[
                    "Use `yield` in the function body instead of `return`.",
                    "Remove the `@contextlib.contextmanager` decorator.",
                ],
            )

        inline_tracer = self._build_inline_tracer(tx, list(args), kwargs)
        code = self.vt.get_code()
        f_globals = self.vt.get_globals()

        from .object_protocol import generic_getattr

        name = generic_getattr(tx, self.vt, "__name__")
        qualname = generic_getattr(tx, self.vt, "__qualname__")
        inline_tracer.inline_call_()
        # calling a generator returns a generator object
        return self.generator_cls(
            code,
            f_globals,
            inline_tracer,  # type: ignore[arg-type]
            name,
            qualname,
            is_dynamo_polyfill_generator=self.is_dynamo_polyfill(),
            source=self.source,
        )

    def get_real_python_backed_value(self) -> object:
        return self.vt.get_real_python_backed_value()


class FunctionDecoratedByContextlibContextManagerVariable(
    LocalGeneratorFunctionVariable
):
    """
    .. note::

        This is only used when the function is annotated with @contextlib.contextmanager
    """

    def __init__(self, vt: BaseUserFunctionVariable, **kwargs: Any) -> None:
        super().__init__(
            vt,
            generator_cls=ContextlibContextManagerLocalGeneratorObjectVariable,
            **kwargs,
        )
