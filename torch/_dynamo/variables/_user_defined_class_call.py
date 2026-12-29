"""What calling a class does in Dynamo, for the classes that
UserDefinedClassVariable.call_function treats specially.

call_function keeps the ordered list of checks on the class; each function here
is the body of one of them. Those that use the class take its
UserDefinedClassVariable as `self`.
"""

import contextlib
import functools
import inspect
from collections.abc import Iterable
from typing import Any, TYPE_CHECKING

import torch

from .. import graph_break_hints, polyfills, variables
from ..exc import (
    CompileOnOneRankUnsupported,
    raise_observed_exception,
    raise_type_error,
    unimplemented,
)
from ..guards import GuardBuilder, install_guard
from ..utils import deque_rev_iterator, raise_args_mismatch, unpack_iterable
from .base import ValueMutationNew, VariableTracker


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .ctx_manager import GenericDeviceVariable
    from .user_defined import UserDefinedClassVariable


def construct_defaultdict(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # defaultdict construction — use track_new_user_defined_object
    # which creates DefaultDictVariable. __init__ handler extracts
    # default_factory and populates items.
    from .builder import SourcelessBuilder

    result = tx.output.side_effects.track_new_user_defined_object(
        SourcelessBuilder.create(tx, dict),
        self,
        [],
        tx=tx,
    )
    result.call_method(tx, "__init__", list(args), kwargs)
    return result


def construct_typeddict(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if self.value.__optional_keys__:  # type: ignore[attr-defined]
        unimplemented(
            gb_type="TypedDict with optional keys",
            context=str(self.value),
            explanation="Dynamo does not support tracing TypedDict with optional keys",
            hints=[
                "Avoid using TypedDict with optional keys",
                *graph_break_hints.SUPPORTABLE,
            ],
        )
    return variables.DictBuiltinVariable.call_custom_dict(tx, dict, *args, **kwargs)


def construct_deque(
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    maxlen = variables.ConstantVariable.create(None)

    def deque_signature(
        iterable: Iterable[Any] | None = None, maxlen: int | None = None
    ) -> Any:
        pass

    bound_args = None
    try:
        bound_args = inspect.signature(deque_signature).bind(*args, **kwargs)
    except TypeError as e:
        raise_observed_exception(TypeError, tx, args=list(e.args))
    if bound_args is None:
        raise AssertionError("bound_args is None after signature binding")
    if "iterable" in bound_args.arguments:
        items = unpack_iterable(tx, bound_args.arguments["iterable"])
    else:
        # pyrefly: ignore [implicit-any]
        items = []

    if "maxlen" in bound_args.arguments:
        maxlen = bound_args.arguments["maxlen"]

    maxlen = variables.deques.DequeVariable.validate_maxlen(tx, maxlen)
    return variables.deques.DequeVariable(
        items, maxlen=maxlen, mutation_type=ValueMutationNew()
    )


def construct_deque_iterator(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # _deque_iterator(deque[, index]) / _deque_reverse_iterator(deque[, index])
    # ref: dequeiter_new in Modules/_collectionsmodule.c
    name = self.value.__name__

    def deque_iterator_sig(deque: Any, index: Any = 0, /) -> tuple[Any, Any]:
        return deque, index

    try:
        deque_arg, index = deque_iterator_sig(*args, **kwargs)
    except TypeError:
        raise_args_mismatch(tx, name)
    if not isinstance(deque_arg, variables.deques.DequeVariable):
        raise_type_error(
            tx,
            f"{name}() argument 1 must be collections.deque, "
            f"not {deque_arg.python_type_name()}",
        )
    if not isinstance(index, int):
        index = index.as_python_constant()
    if self.value is deque_rev_iterator:
        cls = variables.deques.DequeReverseIteratorVariable
        snapshot = list(reversed(deque_arg.items))
    else:
        cls = variables.deques.DequeIteratorVariable
        snapshot = list(deque_arg.items)
    return cls(
        snapshot,
        deque_arg,
        deque_arg.state,
        index=index,
        mutation_type=ValueMutationNew(),
    )


def construct_partial(
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from .user_defined import UserDefinedObjectVariable

    if not args:
        unimplemented(
            gb_type="missing args to functools.partial",
            context="",
            explanation="functools.partial requires at least one argument",
            hints=[
                "Fix the functools.partial call.",
                *graph_break_hints.USER_ERROR,
            ],
        )
    # The first arg, a callable (the ctor below will assert on types)
    fn = args[0]
    rest_args = args[1:]
    if isinstance(fn, variables.functions.FunctoolsPartialVariable):
        inner_func, inner_args, inner_keywords = fn.native_fields or (
            fn.func,
            fn.args,
            fn.keywords,
        )
        if fn.dict_state_source is not None:
            # Guard the flatten decision both ways: the dict state is
            # None while the instance dict is unset, a dict once set.
            tx.output.current_tracer.traced_sources.add(fn.dict_state_source)
            install_guard(fn.dict_state_source.make_guard(GuardBuilder.TYPE_MATCH))
        # CPython fills an inner partial's functools.Placeholder slots
        # (3.14+) with the outer args. Dynamo does not model that, so
        # such partials are left wrapped.
        placeholder = getattr(functools, "Placeholder", None)
        if (
            fn.flattenable
            and not tx.output.side_effects.is_attribute_mutation(fn)
            and not (
                placeholder is not None
                and any(
                    isinstance(v := arg.realize(), UserDefinedObjectVariable)
                    and v.value is placeholder
                    for arg in inner_args
                )
            )
        ):
            # Like CPython's partial_new, merge a nested partial into
            # the new one instead of wrapping it.
            rest_args = inner_args + rest_args
            kwargs = {**inner_keywords, **kwargs}
            fn = inner_func
    # guards for the produced FunctoolsPartialVariable are installed in FunctoolsPartialVariable ctor from the
    # args and keywords
    # A partial created while tracing has no instance dict unless
    # setattr is traced on it, which the is_attribute_mutation check
    # above sees, so it is not flattened.
    return variables.functions.FunctoolsPartialVariable(  # noqa: RVT001
        fn, args=rest_args, keywords=kwargs, flattenable=True
    )


def construct_device_context_manager(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    variable_cls: "type[GenericDeviceVariable]",
) -> VariableTracker:
    from torch.fx.experimental.proxy_tensor import (
        _coor_current_accelerator,
        _coor_enabled,
    )

    from .ctx_manager import CurrentDeviceContextVariable
    from .tensor import CurrentDeviceVariable

    name = f"{self.value.__module__}.{self.value.__qualname__}"
    if variable_cls._accepts_device_object and isinstance(
        args[0], CurrentDeviceVariable
    ):
        # Validation only: raises when the device type does not match the
        # context manager, as eager does. The index it returns is the
        # compiling rank's, so it must not be captured.
        variable_cls._get_device_index_fn(args[0].value, optional=True)
        return CurrentDeviceContextVariable.create(args[0].value.type, self.value)
    if not args[0].is_python_constant():
        raise_type_error(tx, f"{name} requires a constant argument")
    arg = args[0].as_python_constant()
    if _coor_enabled():
        # The artifact runs on every rank, so an explicit index -- even the
        # compiling rank's own -- names a GPU that is wrong on other ranks.
        # Only an index-less device, which means the current one, may be
        # entered.
        dev = torch.device(arg) if isinstance(arg, str) else arg
        index = dev.index if isinstance(dev, torch.device) else dev
        if index is not None:
            raise CompileOnOneRankUnsupported(
                f"Cannot enter {name}({arg}) under compile_on_one_rank: an "
                "explicit device index names a specific GPU, but the compiled "
                "artifact runs on every rank.\n"
                "Next steps: pass a tensor's `.device` or an index-less device "
                "to follow the current device, or turn off "
                "compile_on_one_rank for this region."
            )
        cur = _coor_current_accelerator()
        if (
            cur is not None
            and variable_cls._accepts_device_object
            and getattr(torch.get_device_module(cur.type), "device", None) is self.value
        ):
            # Validation only, as in the CurrentDeviceVariable case above.
            variable_cls._get_device_index_fn(arg, optional=True)
            # Keep it rank-relative rather than resolving cur.index into the
            # graph. Dynamo's own reconstruct at a graph break re-enters
            # through here, so this is what stops a resumed frame from
            # pinning the compiling rank.
            return CurrentDeviceContextVariable.create(cur.type, self.value)
    return variable_cls.create(tx, arg)


def construct_context_manager(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from . import TorchCtxManagerClassVariable
    from .functions import (
        BaseUserFunctionVariable,
        FunctionDecoratedByContextlibContextManagerVariable,
    )

    # graph break on any contextlib.* that it is not contextlib.contextmanager
    # Some of the APIs below are not supported because they rely on features
    # that Dynamo doesn't play well with today (i.e. contextlib.suppress)
    if self.value in (
        contextlib._AsyncGeneratorContextManager,
        contextlib.redirect_stdout,
        contextlib.redirect_stderr,
        contextlib.AsyncExitStack,
    ):
        # We are not changing the behavior of Dynamo as these function were
        # already ignored on trace_rules.py before #136033 landed
        unimplemented(
            gb_type="unsupported contextlib.* API",
            context=f"{self.value}",
            explanation=f"{self.value} not supported. This may be due to its use of "
            "context-specific operations that are not supported in "
            "Dynamo yet (i.e. Exception handling)",
            hints=[
                *graph_break_hints.SUPPORTABLE,
            ],
        )
    arg_new = args
    if self.value is contextlib._GeneratorContextManager and isinstance(
        args[0], (BaseUserFunctionVariable, TorchCtxManagerClassVariable)
    ):
        if not torch._dynamo.config.enable_trace_contextlib:
            unimplemented(
                gb_type="attempted to trace contextlib.contextmanager",
                context=f"args={args}",
                explanation="Tracing contextlib.contextmanager is disabled.",
                hints=[
                    "Set torch._dynamo.config.enable_trace_contextlib = True",
                ],
            )

        # Special treatments for certain context managers created via
        # contextlib, because
        # 1. we (pytorch) own their impls
        # 2. it's tedious to trace through them, so we effectively
        #    "allow in graph" them without sacrificing soundness.
        #
        # We would typically reach here via either
        # 1. the instance construction in `with ctx_manager(...):`:
        #    https://github.com/python/cpython/blob/3.12/Lib/contextlib.py#L301
        # 2. calling a function decorated with a context manager:
        #    https://github.com/python/cpython/blob/3.12/Lib/contextlib.py#L122
        #
        # So we basically trace through the surface part of the
        # contextlib code, and then special case the shared remaining
        # logic (the actual context manager instance construction and
        # usage later on).
        if isinstance(args[0], TorchCtxManagerClassVariable):
            fn_var = args[0]
            args_list = args[1].items  # type: ignore[union-attr,attr-defined]
            kwargs_dict = args[2].keys_as_python_constant()  # type: ignore[union-attr,attr-defined]
            return fn_var.call_function(tx, args_list, kwargs_dict)

        # Wrap UserFunctionVariable in FunctionDecoratedByContextlibContextManagerVariable
        # if the function is annotated with @contextlib.contextmanager
        # This shouldn't be necessary once generator functions are fully
        # supported in dynamo
        # pyrefly: ignore[unsupported-operation]
        arg_new = [
            FunctionDecoratedByContextlibContextManagerVariable.create(
                args[0], source=args[0].source
            )
        ] + args[1:]

    return tx.inline_user_function_return(
        VariableTracker.build(tx, polyfills.instantiate_user_defined_class_object),
        [self, *arg_new],
        kwargs,
    )
