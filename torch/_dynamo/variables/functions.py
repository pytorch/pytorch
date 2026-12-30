"""
Function-related variable tracking classes for Dynamo's symbolic execution.

This module contains classes that track different types of functions during graph
compilation, including:
- User-defined functions and methods
- Built-in functions and methods
- Wrapped functions (e.g. from decorators)
- Special function types (e.g. functools.partial)
- Triton kernels and related function types

These classes are responsible for:
- Tracking function calls and their arguments
- Managing function closures and cell variables
- Handling function attributes and special methods
- Maintaining guards for function identity and closure contents
- Supporting function inlining and specialization
- Enabling proper symbolic execution of different function types

The variable trackers here work together with the rest of Dynamo to enable
accurate graph capture while handling Python's various function-related behaviors.
"""

import builtins
import collections
import dis
import functools
import importlib
import importlib.metadata
import importlib.util
import inspect
import itertools
import logging
import os
import re
import sys
import time
import traceback
import types
import typing
from collections.abc import Callable, Sequence
from types import CellType, FunctionType
from typing import Any, cast, Literal, Never, Optional, TYPE_CHECKING, TypeVar
from weakref import WeakKeyDictionary

import torch
from torch._dynamo.exc import get_stack_above_dynamo
from torch._guards import Source
from torch._utils import normalize_path_separator
from torch.utils._pytree import is_namedtuple_class

from .. import config, graph_break_hints, polyfills, variables
from .._fuse_batch_p2p_waits import _fuse_batch_p2p_waits
from ..bytecode_transformation import create_call_function, create_rot_n, is_generator
from ..exc import (
    CellAliasRestartAnalysis,
    CompileOnOneRankUnsupported,
    format_frame_info,
    get_dynamo_observed_exception,
    InfiniteGeneratorError,
    ObservedException,
    ObservedGeneratorExit,
    ObservedUserStopIteration,
    raise_attribute_error,
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    StepUnsupported,
    unimplemented,
    Unsupported,
)
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import (
    AttrSource,
    CellContentsSource,
    ClosureSource,
    ConstantSource,
    DefaultsSource,
    GetItemSource,
    ImportSource,
    TypeSource,
)
from ..utils import (
    check_constant_args,
    fast_getattr_static,
    FrameState,
    identity,
    is_function,
    is_lru_cache_wrapper_trace_without_warning_allowed,
    is_wrapper_or_member_descriptor,
    istype,
    make_cell,
    unpack_iterable,
)
from .base import (
    AsPythonConstantNotImplementedError,
    AttributeMutationNew,
    GetSet,
    getset_load_or_build,
    getset_set,
    load_pending_mutation,
    maybe_get_python_type,
    Member,
    Method,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    store_attr_mutation,
    unmodeled_get,
    unmodeled_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable
from .exception import FrameVariable
from .object_protocol import python_constant_repr_impl
from .user_defined import (
    is_reconstructable_decorator_ctx_manager_clone,
    maybe_reconstruct_decorator_ctx_manager_clone,
    UserDefinedObjectVariable,
)


try:
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group
except ModuleNotFoundError:
    _fsdp_param_group = None  # type: ignore[assignment]


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import (
        InliningGeneratorInstructionTranslator,
        InliningInstructionTranslator,
        InstructionTranslatorBase,
    )
    from torch._dynamo.variables.ctx_manager import ContextWrappingVariable
    from torch._higher_order_ops.triton_kernel_wrap import (
        TritonGridType,
        TritonKernelType,
    )

    from .descriptors import MethodDescriptorVariable
    from .lists import ListVariable
    from .tensor import TensorVariable
    from .tuples import TupleVariable


_F = TypeVar("_F", bound=Callable[..., Any])
CO_VARARGS = 0x04
CO_VARKEYWORDS = 0x08
_SUPPORTED_TREE_MAP_KWARGS = frozenset({"namespace", "none_is_leaf", "is_leaf"})
_TREE_MAP_ONLY_SUPPORTED_KWARGS = frozenset({"is_leaf"})

_TIME_FUNCTION_NAMES = (
    "clock_gettime",
    "clock_gettime_ns",
    "monotonic",
    "monotonic_ns",
    "perf_counter",
    "perf_counter_ns",
    "process_time",
    "process_time_ns",
    "thread_time",
    "thread_time_ns",
    "time",
    "time_ns",
)

PT2_ISSUE_TRACKER_URL = "https://github.com/pytorch/pytorch/issues/new?&labels=oncall%3A+pt2&projects=&template=pt2-bug-report.yml"

# Stub code objects for argument binding, keyed by the real code object
_stub_code_cache: WeakKeyDictionary[types.CodeType, types.CodeType] = (
    WeakKeyDictionary()
)
_BIND_STUB_GLOBALS = {"locals": locals}


def _nested_freevars(code: types.CodeType) -> set[str]:
    """Free variables of the code objects nested in `code`, at any depth."""
    names: set[str] = set()
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names.update(const.co_freevars)
            names |= _nested_freevars(const)
    return names


def _cell_stores(code: types.CodeType) -> set[str]:
    """Free variables of `code` that it, or code nested in it at any depth,
    rebinds or deletes (STORE_DEREF / DELETE_DEREF via nonlocal)."""
    names = {
        inst.argval
        for inst in dis.get_instructions(code)
        if inst.opname in ("STORE_DEREF", "DELETE_DEREF")
    }
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _cell_stores(const)
    return names & set(code.co_freevars)


# Raised when get_function() cannot convert a nested function to a Python function.
class ClosureConversionError(NotImplementedError):
    pass


@functools.lru_cache
def get_pytree_SUPPORTED_NODES_source() -> AttrSource:
    # Cached, so callers are responsible for installing the ID_MATCH guard on the
    # embedded ImportSource("torch") themselves.
    return AttrSource(
        AttrSource(AttrSource(ImportSource("torch"), "utils"), "_pytree"),
        "SUPPORTED_NODES",
    )


class _BindDefault:
    """Placeholder for a default in a stub call; `key` is an index into
    __defaults__ or a name in __kwdefaults__."""

    __slots__ = ("key",)

    def __init__(self, key: int | str) -> None:
        self.key = key


def _bind_template() -> dict[str, Any]:
    return locals()


_CO_GENERATOR_FLAGS = (
    inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ITERABLE_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
)


def _get_bind_stub_code(code: types.CodeType) -> types.CodeType:
    # The stub keeps the signature of `code` but its body is _bind_template's
    # `return locals()`. Calling it makes CPython bind the arguments (and raise
    # its exact TypeError) without running any user code.
    stub = _stub_code_cache.get(code)
    if stub is None:
        t = _bind_template.__code__
        body = {
            attr: getattr(t, attr)
            for attr in (
                "co_code",
                "co_consts",
                "co_names",
                "co_linetable",
                "co_exceptiontable",
            )
            if hasattr(t, attr)
        }
        stub = code.replace(
            **body,
            co_cellvars=(),
            co_freevars=(),
            co_flags=code.co_flags & ~_CO_GENERATOR_FLAGS,
            co_stacksize=max(code.co_stacksize, t.co_stacksize),
        )
        _stub_code_cache[code] = stub
    return stub


def bind_args_cached(
    vt: VariableTracker,
    func: FunctionType,
    tx: "InstructionTranslatorBase",
    fn_source: Source | None,
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> dict[str, VariableTracker]:
    se = tx.output.side_effects
    has_pending_defaults = se.has_pending_mutation_of_attr(vt, "__defaults__")
    has_pending_kwdefaults = se.has_pending_mutation_of_attr(vt, "__kwdefaults__")
    pending_defaults: tuple[object, ...] = func.__defaults__ or ()
    pending_kwdefaults: dict[str, object] = func.__kwdefaults__ or {}

    if has_pending_defaults:
        d = vt.tp_getattro_impl(tx, "__defaults__")
        pending_defaults = (
            tuple(d.items) if isinstance(d, variables.TupleVariable) else ()
        )
    if has_pending_kwdefaults:
        kd = vt.tp_getattro_impl(tx, "__kwdefaults__")
        pending_kwdefaults = (
            {key.vt.as_python_constant(): val for key, val in kd.items.items()}
            if isinstance(kd, variables.ConstDictVariable)
            else {}
        )

    return _bind_args(
        vt,
        func.__code__,
        tx,
        fn_source,
        has_pending_defaults,
        has_pending_kwdefaults,
        pending_defaults,
        pending_kwdefaults,
        args,
        kwargs,
    )


def bind_args_nested(
    vt: VariableTracker,
    tx: "InstructionTranslatorBase",
    code: types.CodeType,
    defaults: tuple[object, ...],
    kwdefaults: dict[str, object],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> dict[str, VariableTracker]:
    # Nested functions have no source and their defaults are already VTs, so
    # no guards or default sources are needed.
    return _bind_args(
        vt, code, tx, None, False, False, defaults, kwdefaults, args, kwargs
    )


def _bind_args(
    fn_vt: VariableTracker,
    code: types.CodeType,
    tx: "InstructionTranslatorBase",
    fn_source: Source | None,
    has_pending_defaults: bool,
    has_pending_kwdefaults: bool,
    defaults: tuple[object, ...],
    kwdefaults: dict[str, object],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> dict[str, VariableTracker]:
    # `tx` is the caller: binding errors are raised there. Bound values are
    # built on the root tx.
    root_tx = tx.output.root_tx
    # Fast path: simple positional-only, no defaults, no varargs/varkw
    # This is the common case for small utility functions called repeatedly.
    if (
        not defaults
        and not kwargs
        and not kwdefaults
        and len(args) == code.co_argcount
        and not code.co_kwonlyargcount
        and not code.co_flags & (CO_VARARGS | CO_VARKEYWORDS)
    ):
        return {
            name: wrap_bound_arg(root_tx, arg)
            for name, arg in zip(code.co_varnames, args)
        }

    stub = FunctionType(
        _get_bind_stub_code(code),
        _BIND_STUB_GLOBALS,
        code.co_name,
        tuple(_BindDefault(i) for i in range(len(defaults))),
    )
    stub.__kwdefaults__ = {name: _BindDefault(name) for name in kwdefaults}
    try:
        bound = stub(*args, **kwargs)
    except TypeError:
        # CPython's message uses the function's current __qualname__.
        from .object_protocol import generic_getattr

        qualname_vt = generic_getattr(tx, fn_vt, "__qualname__")
        if qualname_vt.is_python_constant():
            stub.__qualname__ = qualname_vt.as_python_constant()
        try:
            stub(*args, **kwargs)
        except TypeError as e:
            raise_type_error(tx, str(e))
        raise AssertionError("binding failed only once") from None

    ba = {}
    guarded_pos_defaults_len = False
    for name, val in bound.items():
        if type(val) is not _BindDefault:
            ba[name] = wrap_bound_arg(root_tx, val)
            continue
        key = val.key
        source = None
        if isinstance(key, str):
            if fn_source and not has_pending_kwdefaults:
                source = DefaultsSource(fn_source, key, is_kw=True)
            ba[name] = wrap_bound_arg(root_tx, kwdefaults[key], source)
            continue
        if fn_source and not has_pending_defaults and not guarded_pos_defaults_len:
            # The parameter-to-default mapping depends on __defaults__
            # length; guard it without wrapping every default value.
            install_guard(
                AttrSource(fn_source, "__defaults__").make_guard(
                    GuardBuilder.SEQUENCE_LENGTH
                ),
                recompile_hint=(
                    "Dynamo used a positional default while tracing this "
                    "function call. It guards the number of defaults because "
                    "that count determines which parameter receives each value; "
                    "a different count could change how the compiled call assigns "
                    "arguments. Adding a default for an argument this call already "
                    "supplies can trigger recompilation even if its result stays the "
                    "same. Pass omitted arguments explicitly to avoid this guard."
                ),
            )
            guarded_pos_defaults_len = True
        if (
            fn_source
            and not has_pending_defaults
            and not (
                ConstantVariable.is_literal(defaults[key])
                and config.skip_guards_on_constant_func_defaults
            )
        ):
            source = DefaultsSource(fn_source, key)
        ba[name] = wrap_bound_arg(root_tx, defaults[key], source)
    return ba


def wrap_bound_arg(
    tx: "InstructionTranslatorBase", val: Any, source: Source | None = None
) -> VariableTracker:
    # Source propagation is best effort since not every object we encounter has a source to begin with.
    if isinstance(val, VariableTracker):
        return val
    elif not source:
        return VariableTracker.build(tx, val)
    else:
        # Create a lazy variable to avoid guarding on __defaults__ unless really
        # needed.
        return variables.LazyVariableTracker.create(val, source, tx=tx)


def init_cellvars(
    parent: "InstructionTranslatorBase",
    result: dict[str, VariableTracker],
    code: types.CodeType,
) -> None:
    """
    Update `result` to add mapping from local name to new cells created
    directly by `code`, or update SideEffects in `parent` if a local cell is
    already in `result` (cell argument).
    """
    side_effects = parent.output.side_effects

    for name in code.co_cellvars:
        new_cell = side_effects.track_cell_new()
        if name in result:
            # This handles when a function argument is a cell (e.g., captured by
            # a nested func). See `MAKE_CELL` bytecode for more info.
            side_effects.store_cell(new_cell, result.pop(name))
        result[name] = new_cell


def _create_nested_fn(
    code: types.CodeType,
    f_globals: dict[str, Any],
    name: str,
    defaults: tuple[object, ...] | None,
    closure: tuple[CellType] | None,
    kwdefaults: dict[str, Any] | None,
    annotations: dict[str, Any] | None,
    annotate: Callable[[int], dict[str, Any]] | None,
) -> types.FunctionType:
    from types import FunctionType

    func = FunctionType(code, f_globals, name, defaults, closure)
    func.__kwdefaults__ = kwdefaults

    if isinstance(annotations, tuple):
        from itertools import pairwise

        annotations = dict(pairwise(annotations))

    # TypeError: __annotations__ must be set to a dict object
    if not (annotations is None or isinstance(annotations, dict)):
        raise AssertionError(
            f"annotations must be None or a dict, got {type(annotations)}"
        )
    func.__annotations__ = annotations  # type: ignore[assignment]
    if sys.version_info >= (3, 14):
        # After __annotations__, whose assignment clears __annotate__.
        func.__annotate__ = annotate  # type: ignore[attr-defined]

    return func


fn_known_dunder_attrs = {
    "__annotations__",
    "__builtins__",
    "__closure__",
    "__code__",
    "__defaults__",
    "__doc__",
    "__globals__",
    "__kwdefaults__",
    "__name__",
    "__module__",
}


# GetSet setters for the function slots whose write is the same for every
# function VT: the value goes to the side effects table, keyed on the VT.
def _set_name(
    vt: VariableTracker,
    tx: "InstructionTranslatorBase",
    value: "VariableTracker | None",
) -> None:
    if value is None or not issubclass(maybe_get_python_type(value), str):
        raise_type_error(tx, "__name__ must be set to a string object")
    store_attr_mutation(tx, vt, "__name__", value)


def _set_qualname(
    vt: VariableTracker,
    tx: "InstructionTranslatorBase",
    value: "VariableTracker | None",
) -> None:
    if value is None or not issubclass(maybe_get_python_type(value), str):
        raise_type_error(tx, "__qualname__ must be set to a string object")
    store_attr_mutation(tx, vt, "__qualname__", value)


class BaseUserFunctionVariable(VariableTracker):
    def self_args(self) -> list[VariableTracker]:
        return []

    def get_source(self) -> Source | None:
        return self.source

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/funcobject.c
        return VariableTracker.build(tx, repr(self.as_python_constant()))

    def get_filename(self) -> str:
        return self.get_code().co_filename

    def get_name(self) -> str:
        return self.get_code().co_name

    def get_qualname(self) -> str:
        return self.get_code().co_qualname

    def get_doc(self) -> str | None:
        # stored in code.co_consts[0]
        return self.get_code().co_consts[0]

    def get_globals(self) -> dict[str, Any]:
        raise NotImplementedError

    def get_code(self) -> types.CodeType:
        raise NotImplementedError

    def has_self(self) -> bool:
        raise NotImplementedError

    def get_function(self) -> types.FunctionType:
        raise NotImplementedError

    def is_compiler_disabled(self) -> bool:
        raise NotImplementedError

    def is_forbidden(self) -> bool:
        raise NotImplementedError

    def bind_args(
        self,
        parent: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> dict[str, VariableTracker]:
        raise NotImplementedError

    def get_module(self) -> str:
        return self.get_globals()["__name__"]

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        # Arbitrary attributes set on a function object live in its __dict__
        # (tp_dictoffset). Resolve them at the instance-dict step so getattr
        # finds them before call_getattr_fallback (which raises). Known dunder
        # slots are handled earlier via tp_getset/tp_members and never reach here.
        try:
            fn = self.get_function()
        except NotImplementedError:
            return None
        fn_dict = getattr(fn, "__dict__", None)
        if not fn_dict or name not in fn_dict:
            return None
        source = self.get_source()
        source = AttrSource(source, name) if source is not None else None
        if source is not None:
            return variables.LazyVariableTracker.create(fn_dict[name], source, tx=tx)
        return VariableTracker.build(tx, fn_dict[name])

    def call_getattr_fallback(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        # Functions have no __getattr__; reaching the fallback means the
        # attribute genuinely does not exist (CPython
        # _PyObject_GenericGetAttrWithDict step 7 raises AttributeError).
        raise_observed_exception(AttributeError, tx, args=[name])

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Ignore patch_track_step_called from torch/optim/lr_scheduler.py - it just patches
        # the optimizer.step method and we don't need to trace it
        if self.get_name() == "patch_track_step_called" and normalize_path_separator(
            self.get_filename()
        ).endswith("torch/optim/lr_scheduler.py"):
            return ConstantVariable.create(None)
        return tx.inline_user_function_return(
            self,
            [*self.self_args(), *args],
            kwargs,
            allow_nested_graph_breaks=True,
        )

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        se_result = self._hasattr_check_side_effects(tx, name)
        if se_result is not None:
            return se_result

        result = False

        if name in fn_known_dunder_attrs or name == "__dict__":
            result = True
        else:
            try:
                result = hasattr(self.get_function(), name)  # type: ignore[attr-defined]
            except NotImplementedError:
                result = False
        return VariableTracker.build(tx, result)

    def closure_vars(
        self, tx: "InstructionTranslatorBase"
    ) -> dict[str, VariableTracker]:
        return {}

    # Override to set whether or not nested graph breaks should be allowed
    # if we create an inlining tx for this BaseUserFunctionVariable.
    # See symbolic_convert.py for where this function is called.
    def should_allow_nested_graph_breaks(self) -> bool:
        return True

    def is_dynamo_polyfill(self) -> bool:
        return False


class UserFunctionVariable(BaseUserFunctionVariable):
    """Some unsupported user-defined global function"""

    # PyFunction_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/funcobject.c#L1046
    _cpython_type = types.FunctionType

    _nonvar_fields = {
        "fn",
        "is_constant",
        "is_dynamo_polyfill_function",
        *BaseUserFunctionVariable._nonvar_fields,
    }

    _TREE_MAP_MODULES = frozenset(
        {
            "optree",
            "optree.ops",
            "torch.utils._pytree",
            "torch.utils._cxx_pytree",
        }
    )

    @classmethod
    def create_with_source(cls, value: Any, source: Any) -> "UserFunctionVariable":
        install_guard(source.make_guard(GuardBuilder.CLOSURE_MATCH))
        return cls(value, source=source)

    def __init__(
        self,
        fn: types.FunctionType | torch.jit.ScriptFunction,  # type: ignore[type-arg]
        is_constant: bool = False,
        is_dynamo_polyfill_function: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.is_dynamo_polyfill_function = is_dynamo_polyfill_function
        if getattr(fn, "_dynamo_marked_constant", False):
            # This method should be treated as a constant for the purposes of compilation
            self.is_constant = True
        else:
            self.is_constant = False

        # TODO putting this here to avoid duplication, because we could hit this
        # from several paths (e.g., SuperVariable or `tp_getattro_impl`s).
        if not isinstance(fn, (types.FunctionType, torch.jit.ScriptFunction)):
            unimplemented(
                gb_type="can't handle functions not implemented in python ",
                context=f"{fn}",
                explanation="Dynamo can only handle functions defined in python",
                hints=[
                    "Move usage of this function out of `torch.compile` region",
                    *graph_break_hints.INFERENCE_MODE,
                ],
            )
        # TODO(anijain2305) - Replace directly calling UserFunctionVariable with
        # VariableBuilder, which handles the wrapping of _torchdynamo_inline.
        # unpack @torch._dynamo.optimize()(fn) wrapped function
        fn = fast_getattr_static(fn, "_torchdynamo_inline", fn)
        self.fn = fn

    def as_python_constant(self) -> Any:
        if istype(self, UserFunctionVariable):
            return self.fn
        # istype, not isinstance: the wrapper subclasses below stand for a
        # decorated callable, not for `fn` itself. Methods are no longer
        # subclasses of this class at all.
        return super().as_python_constant()

    def reconstruct_pycode(self, codegen):
        if self.source:
            return self.source.reconstruct_pycode(codegen)
        raise NotImplementedError(
            "Python codegen not implemented for sourceless UserFunctionVariable"
        )

    def get_real_python_backed_value(self) -> Any:
        # Same istype reasoning as as_python_constant above.
        if istype(self, UserFunctionVariable):
            return self.fn
        return super().get_real_python_backed_value()

    def self_args(self) -> list[VariableTracker]:
        return []

    def get_function(self) -> types.FunctionType:
        return self.fn

    def is_compiler_disabled(self) -> bool:
        return fast_getattr_static(self.fn, "_torchdynamo_disable", False)

    def is_forbidden(self) -> bool:
        return torch._dynamo.trace_rules.is_forbidden(self.fn)

    def get_name(self) -> str:
        # A function's __name__ is a writable attribute (e.g. set by
        # functools.wraps) and can differ from its code object's co_name.
        return self.fn.__name__

    def get_qualname(self) -> str:
        return self.fn.__qualname__

    def get_code(self) -> types.CodeType:
        return self.fn.__code__

    def python_type(self) -> type:
        return types.FunctionType

    def has_self(self) -> bool:
        return getattr(self.fn, "__self__", None) is not None

    def get_globals(self) -> dict[str, Any]:
        return self.fn.__globals__

    def should_allow_nested_graph_breaks(self) -> bool:
        trace_rules = torch._dynamo.trace_rules
        filename = self.get_filename()
        if trace_rules._is_builtin_inline_when_called(
            filename, trace_rules.BUILTIN_INLINE_WHEN_CALLED
        ):
            return False
        if trace_rules.is_ngb_suppressed_module(filename):
            return False
        module = self.fn.__module__
        if type(module) is str:
            names = trace_rules.NGB_SUPPRESS_FUNCTION_NAMES.get(module)
            if names is not None:
                qualname = self.fn.__qualname__
                return type(qualname) is not str or qualname not in names
        return True

    def is_dynamo_polyfill(self) -> bool:
        return self.is_dynamo_polyfill_function

    def bind_args(
        self,
        parent: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> dict[str, VariableTracker]:
        """
        Assume `args` and `kwargs` are VariableTracker arguments for a call to
        this function, create new bindings for initial locals.
        """
        if self.is_constant:
            raise AssertionError(
                "bind_args should not be called on a constant function"
            )

        fn: types.FunctionType = self.fn

        if not isinstance(fn, FunctionType):
            raise TypeError("Only supports regular Python functions.")
        source = self.get_source()
        result = bind_args_cached(self, fn, parent, source, args, kwargs)

        init_cellvars(parent, result, fn.__code__)
        closure = self.fn.__closure__ or ()
        if len(closure) != len(self.fn.__code__.co_freevars):
            raise AssertionError(
                f"closure length {len(closure)} does not match "
                f"co_freevars length {len(self.fn.__code__.co_freevars)}"
            )
        for idx, name, cell in zip(
            itertools.count(), self.fn.__code__.co_freevars, closure
        ):
            # TODO refactor these 3 branches.
            side_effects = parent.output.side_effects
            if cell in side_effects:
                cell_var = side_effects[cell]

            elif source:
                closure_cell = GetItemSource(ClosureSource(source), idx)
                closure_cell_contents = CellContentsSource(
                    closure_cell, "cell_contents", freevar_name=name
                )
                try:
                    contents_var = VariableTracker.build(
                        parent, cell.cell_contents, closure_cell_contents
                    )
                except ValueError:
                    # Cell has not yet been assigned
                    contents_var = variables.DeletedVariable()
                cell_var = side_effects.track_cell_existing(
                    closure_cell, cell, contents_var
                )

            else:
                # TODO figure out why source isn't available here, and whether
                # we can fix that and remove this branch.
                try:
                    contents_var = VariableTracker.build(parent, cell.cell_contents)
                except ValueError:
                    # Cell has not yet been assigned
                    contents_var = variables.DeletedVariable()
                cell_var = side_effects.track_cell_existing(None, cell, contents_var)

            result[name] = cell_var

        return result

    # func.__get__ binds the function to an instance via the tp_descr_get slot
    # wrapper. https://github.com/python/cpython/blob/v3.13.0/Objects/funcobject.c#L1119
    def _get_dunder_get(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        source = self.get_source()
        source = AttrSource(source, "__get__") if source is not None else None
        return VariableTracker.build(tx, self.fn.__get__, source)

    # These slots live on a real pre-existing function, so a write goes to the
    # side effects table to be replayed onto it after the graph.

    def _set_defaults(
        self, tx: "InstructionTranslatorBase", value: "VariableTracker | None"
    ) -> "VariableTracker":
        # func_set_defaults accepts None as well as a tuple; del is the same as None.
        if value is None:
            value = ConstantVariable.create(None)
        if not value.is_constant_match(None) and not issubclass(
            maybe_get_python_type(value), tuple
        ):
            raise_type_error(tx, "__defaults__ must be set to a tuple object")
        store_attr_mutation(tx, self, "__defaults__", value)
        return ConstantVariable.create(None)

    def _set_kwdefaults(
        self, tx: "InstructionTranslatorBase", value: "VariableTracker | None"
    ) -> "VariableTracker":
        # func_set_kwdefaults accepts None as well as a dict; del is the same as None.
        if value is None:
            value = ConstantVariable.create(None)
        if not value.is_constant_match(None) and not issubclass(
            maybe_get_python_type(value), dict
        ):
            raise_type_error(tx, "__kwdefaults__ must be set to a dict object")
        store_attr_mutation(tx, self, "__kwdefaults__", value)
        return ConstantVariable.create(None)

    def _set_type_params(
        self, tx: "InstructionTranslatorBase", value: "VariableTracker | None"
    ) -> "VariableTracker":
        # func_set_type_params: del (NULL) is rejected too.
        if value is None or not issubclass(maybe_get_python_type(value), tuple):
            raise_type_error(tx, "__type_params__ must be set to a tuple")
        store_attr_mutation(tx, self, "__type_params__", value)
        return ConstantVariable.create(None)

    def _get_annotations(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        pending = load_pending_mutation(tx, self, "__annotations__")
        if pending is not None:
            return pending
        return VariableTracker.build(
            tx,
            self.fn.__annotations__,
            self.source and AttrSource(self.source, "__annotations__"),
        )

    def _set_annotations(
        self, tx: "InstructionTranslatorBase", value: "VariableTracker | None"
    ) -> "VariableTracker":
        # func_set_annotations: deletion and None both clear the slot, so the
        # next read lazily rebuilds an empty dict; any other non-dict is a
        # TypeError.
        if value is not None and value.is_constant_match(None):
            value = None
        if value is not None and not issubclass(maybe_get_python_type(value), dict):
            raise_type_error(tx, "__annotations__ must be set to a dict object")
        store_attr_mutation(tx, self, "__annotations__", value)
        return ConstantVariable.create(None)

    def _get_closure(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return VariableTracker.build(
            tx,
            self.fn.__closure__,
            self.source and AttrSource(self.source, "__closure__"),
        )

    tp_members = {
        "__doc__": Member(
            getset_load_or_build(lambda vt: vt.fn.__doc__, "__doc__"),
            getset_set("__doc__"),
        ),
        "__module__": Member(
            getset_load_or_build(lambda vt: vt.fn.__module__, "__module__"),
            getset_set("__module__"),
        ),
        "__closure__": Member(_get_closure, readonly_setter),
        # func_memberlist marks these READONLY; reads keep the existing path.
        "__globals__": Member(unmodeled_get, readonly_setter),
        "__builtins__": Member(unmodeled_get, readonly_setter),
    }

    tp_getset = {
        "__get__": GetSet(_get_dunder_get, readonly_setter),
        "__name__": GetSet(
            getset_load_or_build(lambda vt: vt.fn.__name__, "__name__"),
            _set_name,
        ),
        "__qualname__": GetSet(
            getset_load_or_build(lambda vt: vt.fn.__qualname__, "__qualname__"),
            _set_qualname,
        ),
        "__code__": GetSet(
            getset_load_or_build(lambda vt: vt.get_code(), "__code__"),
            unmodeled_setter,
        ),
        "__dict__": GetSet(
            lambda s, tx: s.get_dict_vt(tx),
            unmodeled_setter,
        ),
        "__defaults__": GetSet(
            getset_load_or_build(lambda vt: vt.fn.__defaults__, "__defaults__"),
            _set_defaults,
        ),
        "__kwdefaults__": GetSet(
            getset_load_or_build(lambda vt: vt.fn.__kwdefaults__, "__kwdefaults__"),
            _set_kwdefaults,
        ),
        "__annotations__": GetSet(_get_annotations, _set_annotations),
        "__type_params__": GetSet(
            getset_load_or_build(lambda vt: vt.fn.__type_params__, "__type_params__"),
            _set_type_params,
        ),
    }

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # Mirrors func_descr_get which calls PyMethod_New to bind
        # the function to an instance, and returns the function itself when
        # there is no instance.
        # https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1119
        if obj is None:
            return self
        source = obj.source and AttrSource(obj.source, self.fn.__name__)
        return UserMethodVariable(self, obj, source=source)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Handle patch_dynamo_config call
        if self.fn is torch._dynamo.patch_dynamo_config:
            try:
                args_const = [arg.as_python_constant() for arg in args]
                kwargs_const = {
                    key: val.as_python_constant() for key, val in kwargs.items()
                }
                changes = torch._dynamo.patch_dynamo_config(
                    *args_const, **kwargs_const
                ).changes
                return variables.DynamoConfigPatchVariable(changes)  # noqa: RVT001
            except AsPythonConstantNotImplementedError as e:
                raise RuntimeError(
                    "Cannot convert patch_dynamo_config args/kwargs to constants. "
                    "Please fix your call to patch_dynamo_config by using simpler inputs. "
                    f"args: {args}, kwargs: {kwargs}"
                ) from e
        elif self.fn is torch._dynamo.error_on_graph_break:
            try:
                bound = inspect.signature(self.fn).bind(*args, **kwargs)
                error_on_graph_break = bound.arguments[
                    "error_on_graph_break"
                ].as_python_constant()
                if not isinstance(error_on_graph_break, bool):
                    raise AssertionError(
                        f"error_on_graph_break must be a bool, got {type(error_on_graph_break)}"
                    )
                # noqa: RVT001
                return variables.ErrorOnGraphBreakVariable(error_on_graph_break)
            except Exception as e:
                raise RuntimeError(
                    "Improper error_on_graph_break() call. Please fix your call to error_on_graph_break(). "
                    f"args: {args}, kwargs: {kwargs}"
                ) from e
        elif self.fn is torch._dynamo.override_cudagraphs:
            try:
                bound = inspect.signature(self.fn).bind(*args, **kwargs)
                bound.apply_defaults()
                fwd = bound.arguments["fwd"]
                bwd = bound.arguments["bwd"]
                if isinstance(fwd, VariableTracker):
                    fwd = fwd.as_python_constant()
                if isinstance(bwd, VariableTracker):
                    bwd = bwd.as_python_constant()
                return variables.CudagraphOverrideVariable(fwd, bwd)  # noqa: RVT001
            except Exception as e:
                raise RuntimeError(
                    "Improper override_cudagraphs() call. Please fix your call to override_cudagraphs(). "
                    f"args: {args}, kwargs: {kwargs}"
                ) from e
        elif self.fn is torch._dynamo.bytecode_debugger.breakpoint:
            tx.output._emit_debugger_breakpoint = True
            return variables.ConstantVariable.create(None)
        # Handle a `nonstrict_trace(fn)` call
        elif self.fn is torch._dynamo.nonstrict_trace:
            from .builder import SourcelessBuilder

            bound = inspect.signature(self.fn).bind(*args, **kwargs)
            fn_var = bound.args[0]
            if not isinstance(fn_var, BaseUserFunctionVariable):
                typ = fn_var.python_type()
                msg = f"`nonstrict_trace` expects a callable, but got value of type <{typ.__name__}>"
                unimplemented(
                    gb_type="TypeError from user code",
                    context=f"call_function({self.value}, {args}, {kwargs})",  # type: ignore[attr-defined]
                    explanation=msg,
                    hints=[
                        *graph_break_hints.USER_ERROR,
                    ],
                )

            if isinstance(fn_var, UserMethodVariable):
                # Trace the *bound* method, so the receiver is captured rather
                # than passed as an argument. That matches what decorating a
                # bound method outside the region already does: the wrapper
                # closes over `self` and nonstrict_trace only ever sees the
                # explicit arguments, which is what its input-type restriction
                # expects.
                #
                # Two consequences of capturing rather than passing: the
                # receiver never reaches nonstrict_trace's graphable-input
                # check, which the decorated path applies to everything it is
                # handed, and nothing guards type(obj).m, so rebinding the
                # method on the class is not detected. guard_as_python_constant
                # does install ID_MATCH on the receiver itself.
                return SourcelessBuilder.create_internal_torch_function(
                    fn_var.guard_as_python_constant(),
                    kind=variables.torch.AllowInGraphKind.NONSTRICT_TRACE,
                )

            if not isinstance(fn_var, UserFunctionVariable):
                fn_name = fn_var.get_name()
                msg = f"Applying `nonstrict_trace` to function <{fn_name}>; however, `nonstrict_trace` currently requires the function to be defined outside `torch.compile` region."
                unimplemented(
                    gb_type="Limitation of `nonstrict_trace",
                    context=f"{self}",
                    explanation=msg,
                    hints=[
                        f"make sure definition of {fn_name} is outside ",
                        "`torch.compile` region",
                    ],
                )

            fn = fn_var.fn
            return SourcelessBuilder.create_internal_torch_function(
                fn, kind=variables.torch.AllowInGraphKind.NONSTRICT_TRACE
            )

        if self.is_constant:
            return invoke_and_store_as_constant(
                tx, self.fn, self.get_name(), args, kwargs
            )

        if (
            not tx.output.current_tracer.unsafe_allow_externally_visible_side_effects
            and self.fn
            is torch._dynamo.utils._disable_side_effect_safety_checks_for_current_subtracer
        ):
            with torch._dynamo.side_effects.allow_externally_visible_side_effects_in_subtracer(
                tx
            ):
                return super().call_function(tx, args, kwargs)

        # FSDP2 registers _pre_forward/_post_forward as bound methods, but a
        # UserMethodVariable never reaches this branch: its call_function chains
        # to BaseUserFunctionVariable, not here, and module-hook dispatch unwraps
        # the bound method before the call. Instrumenting the branch over an
        # FSDP2 + activation-checkpointing run, every arrival was a
        # UserFunctionVariable and none was a method VT, so widening the check
        # to method VTs would be dead code.
        if (
            getattr(tx.output.current_tracer, "description", None)
            == "torch.utils.checkpoint.checkpoint"
            and not tx.output.current_tracer.allow_side_effects_in_hop
        ):
            try:
                from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
            except Exception:
                FSDPState = None  # type: ignore[assignment, misc]
            if FSDPState is not None and self.fn in [
                FSDPState._pre_forward,
                FSDPState._post_forward,
            ]:
                with torch._dynamo.side_effects.allow_side_effects_in_hop(tx):
                    return super().call_function(tx, args, kwargs)

        tree_map_result = self._maybe_call_tree_map_fastpath(tx, args, kwargs)
        if tree_map_result is not None:
            return tree_map_result

        return super().call_function(tx, args, kwargs)

    def _maybe_call_tree_map_fastpath(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        rewrite = self._rewrite_tree_map_only_call(tx, args, kwargs)
        if rewrite is not None:
            tree_map_fn, tree_map_args, tree_map_kwargs = rewrite
        else:
            tree_map_fn = self
            tree_map_args = args
            tree_map_kwargs = kwargs

        is_tree_map = (
            isinstance(tree_map_fn, UserFunctionVariable)
            and tree_map_fn._is_tree_map_function()
        )
        is_tree_map_with_path = (
            isinstance(tree_map_fn, UserFunctionVariable)
            and tree_map_fn._is_tree_map_with_path_function()
        )

        if not (is_tree_map or is_tree_map_with_path):
            return None
        if {*tree_map_kwargs} - _SUPPORTED_TREE_MAP_KWARGS:
            return None
        if len(tree_map_args) < 2:
            return None

        map_fn = tree_map_args[0]
        first_tree = tree_map_args[1]
        rest = tree_map_args[2:]

        # The tree_map fast path doesn't create an InliningIT for tree_map,
        # so NGB resume functions would miss the tree_map continuation.
        with torch._dynamo.disable_nested_graph_breaks():
            if is_tree_map_with_path:
                return first_tree.call_tree_map_with_path(
                    tx,
                    tree_map_fn,
                    map_fn,
                    rest,
                    tree_map_kwargs,
                    keypath=(),
                )
            else:
                return first_tree.call_tree_map(
                    tx,
                    tree_map_fn,
                    map_fn,
                    rest,
                    tree_map_kwargs,
                )

    def _is_tree_map_function(self) -> bool:
        return (
            getattr(self.fn, "__name__", None) == "tree_map"
            and getattr(self.fn, "__module__", None) in self._TREE_MAP_MODULES
        )

    def _is_tree_map_with_path_function(self) -> bool:
        return (
            getattr(self.fn, "__name__", None) == "tree_map_with_path"
            and getattr(self.fn, "__module__", None) in self._TREE_MAP_MODULES
        )

    def _is_tree_map_only_function(self) -> bool:
        return (
            getattr(self.fn, "__name__", None) == "tree_map_only"
            and getattr(self.fn, "__module__", None) in self._TREE_MAP_MODULES
        )

    def _rewrite_tree_map_only_call(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> (
        tuple[
            "UserFunctionVariable",
            list[VariableTracker],
            dict[str, VariableTracker],
        ]
        | None
    ):
        if not self._is_tree_map_only_function():
            return None

        if len(args) != 3:
            return None
        if {*kwargs} - _TREE_MAP_ONLY_SUPPORTED_KWARGS:
            return None

        type_selector, map_fn, tree_arg = args
        allowed_types = self._extract_tree_map_only_types(type_selector)
        if allowed_types is None:
            return None

        tree_map_callable = self._lookup_tree_map_function()
        if tree_map_callable is None:
            return None

        wrapped_map_fn = TreeMapOnlyFunctionVariable(  # noqa: RVT001
            allowed_types,
            map_fn,
            source=getattr(map_fn, "source", None),
        )
        tree_map_variable = VariableTracker.build(tx, tree_map_callable)
        return tree_map_variable, [wrapped_map_fn, tree_arg], dict(kwargs)

    def _lookup_tree_map_function(self) -> types.FunctionType | None:
        module_name = getattr(self.fn, "__module__", None)
        if not module_name:
            return None
        module = sys.modules.get(module_name)
        if module is None:
            return None
        tree_map = getattr(module, "tree_map", None)
        if isinstance(tree_map, types.FunctionType):
            return tree_map
        return None

    def _extract_tree_map_only_types(
        self, selector: VariableTracker
    ) -> tuple[type, ...] | None:
        if not selector.is_python_constant():
            return None
        try:
            raw_value = selector.as_python_constant()
        except NotImplementedError:
            return None

        flattened = self._flatten_type_spec(raw_value)
        if not flattened:
            return None
        if not all(isinstance(typ, type) for typ in flattened):
            return None
        return tuple(dict.fromkeys(flattened))

    def _flatten_type_spec(self, value: Any) -> list[type] | None:
        if isinstance(value, type):
            return [value]
        if isinstance(value, tuple):
            collected: list[type] = []
            for entry in value:
                flat = self._flatten_type_spec(entry)
                if flat is None:
                    return None
                collected.extend(flat)
            return collected
        if isinstance(value, types.UnionType):
            collected = []
            for entry in typing.get_args(value):
                flat = self._flatten_type_spec(entry)
                if flat is None:
                    return None
                collected.extend(flat)
            return collected
        return None


class InspectSignatureVariable(UserFunctionVariable):
    """
    Variable tracker for inspect.signature with caching support.

    inspect.Signature is expensive to trace. When inspect.signature is called
    repeatedly on the same function during tracing, we cache the result to avoid
    retracing the signature construction each time. Although this is different
    from CPython behavior, it is safe to do so because inspect.signature does
    not change across different calls to the same function.
    """

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Fast path: cache results for repeated calls on the same function
        if len(args) == 1 and not kwargs:
            target_arg = args[0]
            cache_key = None

            if isinstance(target_arg, (UserFunctionVariable, UserMethodVariable)):
                cache_key = target_arg.get_function()

            if cache_key is not None:
                if cache_key in tx.output.signature_cache:
                    return tx.output.signature_cache[cache_key]

                result = super().call_function(tx, args, kwargs)
                tx.output.signature_cache[cache_key] = result
                return result

        return super().call_function(tx, args, kwargs)


class TreeMapOnlyFunctionVariable(BaseUserFunctionVariable):
    _nonvar_fields = {
        "allowed_types",
        *BaseUserFunctionVariable._nonvar_fields,
    }

    def __init__(
        self,
        allowed_types: tuple[type, ...],
        map_fn: VariableTracker,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.allowed_types = allowed_types
        self.map_fn = map_fn

    def python_type(self) -> type:
        return FunctionType

    def is_forbidden(self) -> bool:
        # Forwards every call to map_fn; it has no function of its own.
        return False

    def _matches_allowed_type(self, node: VariableTracker) -> bool:
        try:
            node_type = node.python_type()
        except NotImplementedError:
            return False
        return any(issubclass(node_type, allowed) for allowed in self.allowed_types)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not args:
            return self.map_fn.call_function(tx, args, kwargs)
        leaf = args[0]
        if self._matches_allowed_type(leaf):
            return self.map_fn.call_function(tx, args, kwargs)
        if len(args) != 1 or kwargs:
            # Defer to the original map function so we fall back to normal
            # tracing instead of triggering a graph break.
            return self.map_fn.call_function(tx, args, kwargs)
        return leaf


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
            # test/dynamo/test_misc.py::test_iterator_limit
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
    ) -> None:
        # https://github.com/python/cpython/blob/3.13/Objects/genobject.c (gen_close_iter)
        # Only call yf.close() if it exists; e.g. tuple_iterator has no close().
        if isinstance(yf, LocalGeneratorObjectVariable):
            yf.call_method(tx, "close", [], {})
            return
        from .object_protocol import generic_getattr

        meth = generic_getattr(tx, yf, "close", default=None)
        if meth is not None:
            meth.call_function(tx, [], {})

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

        err = False
        yf = self.pygen_yf()
        if yf:
            with tracer.temporarily_set_frame_state(FrameState.FRAME_EXECUTING):
                try:
                    self.gen_close_iter(tx, yf)
                except ObservedException:
                    err = True

        if err is False:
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
                try:
                    with tracer.temporarily_set_frame_state(FrameState.FRAME_EXECUTING):
                        self.gen_close_iter(tx, yf)
                except ObservedException:
                    pass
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


def unimplemented_undecidable_method_receiver(
    self: VariableTracker, other: VariableTracker, op: str
) -> Never:
    # Receiver identity is not decidable at trace time. Returning
    # NotImplemented would fall back to comparing the method objects by
    # identity, which is always False for two separate attribute reads, so
    # break instead of answering wrongly.
    unimplemented(
        gb_type="method comparison with undecidable receiver",
        context=f"{self} {op} {other}",
        explanation="Dynamo cannot tell at trace time whether the "
        "two bound methods share a receiver.",
        hints=[*graph_break_hints.DIFFICULT],
    )


class UserMethodVariable(BaseUserFunctionVariable):  # noqa: RVT001
    """Some unsupported user-defined method"""

    # PyMethod_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/classobject.c#L332
    # Mirrors PyMethodObject, which composes im_func/im_self rather than
    # subclassing the function type (MethodType is not a FunctionType subclass).
    _cpython_type = types.MethodType

    def __init__(
        self,
        im_func: "BaseUserFunctionVariable",
        im_self: VariableTracker,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # `source` denotes the bound method; im_func carries the source of the
        # underlying function, which is what guards and bind_args operate on.
        self.im_func = im_func
        self.im_self = im_self

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.get_function()}, {self.im_self})"

    # A method delegates to its function for everything the function object
    # backs; ref method_getattro / method_call in CPython classobject.c.
    def get_function(self) -> types.FunctionType:
        return self.im_func.get_function()

    def is_compiler_disabled(self) -> bool:
        return self.im_func.is_compiler_disabled()

    def is_forbidden(self) -> bool:
        return self.im_func.is_forbidden()

    def get_code(self) -> types.CodeType:
        return self.im_func.get_code()

    def get_globals(self) -> dict[str, Any]:
        return self.im_func.get_globals()

    def has_self(self) -> bool:
        # Reports the *function's* __self__, not the binding: Dynamo decomposes
        # method calls into function calls with an explicit self argument, and
        # check_inlineable refuses to inline anything reporting True here.
        return self.im_func.has_self()

    def bind_args(
        self,
        parent: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> dict[str, VariableTracker]:
        return self.im_func.bind_args(parent, args, kwargs)

    def should_allow_nested_graph_breaks(self) -> bool:
        return self.im_func.should_allow_nested_graph_breaks()

    @property
    def is_constant(self) -> bool:
        # Only UserFunctionVariable tracks constant-ness; other function VTs
        # (nested, generator, wrapper) never do.
        fn_vt = self.im_func
        return isinstance(fn_vt, UserFunctionVariable) and fn_vt.is_constant

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # CPython method_hash: hash(self) ^ hash(func)
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/classobject.c#L304
        if self.source:
            real_val = tx.output.resolve_source_value(self.source)
            return hash(real_val), False
        # Sourceless: compute method_hash from components.
        from .object_protocol import generic_hash_impl

        self_hash, self_fake = generic_hash_impl(tx, self.im_self)
        func_hash = hash(self.get_function())
        h = self_hash ^ func_hash
        if h == -1:
            h = -2
        return h, self_fake

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # method_richcompare: only == and != are handled, and only against
        # another method; anything else is NotImplemented, which is why
        # `obj.m < obj.m` is a TypeError. im_func is compared by equality and
        # im_self by identity. Ref method_richcompare in CPython
        # Objects/classobject.c.
        if op not in ("__eq__", "__ne__") or not isinstance(other, UserMethodVariable):
            return variables.ConstantVariable.create(NotImplemented)

        if self.get_function() is not other.get_function():
            equal = False
        else:
            from .object_protocol import vt_identity_compare

            same_self = vt_identity_compare(self.im_self, other.im_self)
            if same_self is None:
                unimplemented_undecidable_method_receiver(self, other, op)
            equal = same_self.as_python_constant()

        return variables.ConstantVariable.create(equal if op == "__eq__" else not equal)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # method_repr in CPython Objects/classobject.c: the function's
        # __qualname__ ("?" if it is not a str) and repr(im_self).
        from .object_protocol import generic_getattr, generic_repr

        qualname = generic_getattr(tx, self.im_func, "__qualname__")
        name = (
            qualname.as_python_constant()
            if issubclass(maybe_get_python_type(qualname), str)
            else "?"
        )
        self_repr = generic_repr(tx, self.im_self).as_python_constant()
        return VariableTracker.build(tx, f"<bound method {name} of {self_repr}>")

    def self_args(self) -> list[VariableTracker]:
        return [self.im_self]

    def get_source(self) -> Source | None:
        return self.im_func.get_source()

    def reconstruct_pycode(self, codegen):
        # `source` denotes the bound method itself, which is the expression
        # that regenerates it. im_func's source is the plain function and
        # would drop the binding.
        if self.source:
            return self.source.reconstruct_pycode(codegen)
        raise NotImplementedError(
            "Python codegen not implemented for sourceless UserMethodVariable"
        )

    def guard_as_python_constant(self) -> Any:
        # A bound method is rebuilt on every attribute access, so it has no
        # stable identity and as_python_constant() declines. Call sites that
        # need a real callable (comptime, checkpoint's context_fn) can still
        # have one by binding the guarded receiver, which is what the
        # equivalent functools.partial(func, obj) already does here.
        return self.get_function().__get__(self.im_self.guard_as_python_constant())

    def python_type(self) -> type[types.MethodType]:
        return types.MethodType

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # NOTE this is to handle methods annotated by `nonstrict_trace`.
        # a `nonstrict_trace`-ed function will be wrapped by
        # `VariableTracker.build` and route to `TorchInGraphFunctionVariable`,
        # but in the case of method, we manually wrap it with `UserMethodVariable`
        # inside `UserDefinedObjectVariable.tp_getattro_impl`.
        #
        # We might be able to simplify this away by canonicalizing the
        # function/method wrapping code paths.
        from ..trace_rules import is_leaf_function, is_nonstrict_trace_callable
        from .builder import SourcelessBuilder

        # A nested function matches none of the special cases below.
        if isinstance(self.im_func, NestedUserFunctionVariable):
            return super().call_function(tx, args, kwargs)

        func = self.get_function()

        if is_nonstrict_trace_callable(func):
            call_args = [*self.self_args(), *args]
            var = SourcelessBuilder.create_internal_torch_function(
                func, kind=variables.torch.AllowInGraphKind.NONSTRICT_TRACE
            )
            return var.call_function(tx, call_args, kwargs)

        if is_leaf_function(func):
            call_args = [*self.self_args(), *args]
            var = SourcelessBuilder.create_internal_torch_function(
                func, kind=variables.torch.AllowInGraphKind.LEAF_FUNCTION
            )
            return var.call_function(tx, call_args, kwargs)

        # For nn.Module methods, redirecting to NNModuleVariable.call_method for optimized solution
        # rather than simple inlining. E.g, putting `call_method` op in FX graph for `forward` method
        # since we ensure `forward` of allowed modules can be traced by AOT safely.
        # Note this is not only for allowed modules, as user customized modules can extend from
        # allowed modules but using parent's `forward` method, which is also covered by this branch.

        # If we are tracing the higher order op, we want Dynamo to step inside
        # the module call so that Dynamo can see the underlying parameters and
        # buffers and raise them as inputs to the graph. The is_root_tracer
        # check bypasses the if condition for non-root tracers and directly
        # delegates to im_func at the end, which is basically equivalent of
        # inlining the method.
        if tx.output.is_root_tracer() and isinstance(
            self.im_self, variables.NNModuleVariable
        ):
            module_attr = getattr(func, "__module__", "")
            # inline torch.nn.utils.parametrize
            if (
                module_attr is not None
                and module_attr.startswith("torch.nn.")
                and module_attr != "torch.nn.utils.parametrize"
                or self.is_constant
            ):
                return self.im_self.call_method(
                    tx, func.__name__, list(args), kwargs, constant=self.is_constant
                )
        elif (
            _fsdp_param_group is not None
            and func is _fsdp_param_group.FSDPParamGroup.use_training_state  # type: ignore[attr-defined]
        ):
            return SourcelessBuilder.create_internal_torch_ctx_manager(
                func
            ).call_function(tx, [self.im_self, *args], kwargs)
        elif func is torch.cuda.use_mem_pool._recreate_cm:
            # A function decorated with use_mem_pool: rebuild the context from
            # the decorator's arguments, as for the `with` form.
            args_var = self.im_self.tp_getattro_impl(tx, "_args")
            no_grow = self.im_self.tp_getattro_impl(tx, "_no_grow")
            if not (
                no_grow.is_python_constant() and no_grow.as_python_constant() is False
            ):
                unimplemented(
                    gb_type="torch.cuda.use_mem_pool with no_grow",
                    context=f"no_grow={no_grow}",
                    explanation="Dynamo doesn't support torch.cuda.use_mem_pool(no_grow=True).",
                    hints=["Enter the context outside the compiled region."],
                )
            use_mem_pool = torch.cuda.use_mem_pool
            ctx = SourcelessBuilder.create_internal_torch_ctx_manager(use_mem_pool)
            return ctx.call_function(tx, args_var.unpack_var_sequence(tx), {})
        if self.is_constant:
            fn = getattr(self.im_self.value, func.__name__)  # type: ignore[attr-defined]
            return invoke_and_store_as_constant(tx, fn, self.get_name(), args, kwargs)
        if (
            self.source is None
            and isinstance(self.im_self, variables.UserDefinedObjectVariable)
            and isinstance(
                self.im_self.value, torch.utils._contextlib._DecoratorContextManager
            )
            and is_reconstructable_decorator_ctx_manager_clone(
                self.get_function(), type(self.im_self.value)
            )
        ):
            # A bound `clone` method reached with no source -- e.g. via a
            # closure cell wrapping a context manager created outside the
            # traced region (see gh-194763) -- can't be inlined the normal
            # way: constructing a fresh instance requires a `source` on the
            # class reference (see UserDefinedClassVariable.call_function's
            # generic-construction gate). maybe_reconstruct_decorator_ctx_manager_clone
            # handles this the same way UserDefinedObjectVariable.call_function
            # already does for a bound `clone` reached as a plain callable
            # value. The predicate guarantees a supported function/class
            # pair; only source-dependent reconstruction can still decline.
            reconstructed = maybe_reconstruct_decorator_ctx_manager_clone(
                tx,
                self.get_function(),
                self.im_self.value,
                self.im_self.source,
                args,
                kwargs,
            )
            if reconstructed is not None:
                return reconstructed
        if isinstance(self.im_func, FunctionWrapperVariable):
            # E.g. a classmethod over a torch.compile-wrapped function: binding
            # it puts the wrapper here, and the inlining below needs has_self,
            # which FunctionWrapperVariable does not implement. Graph break
            # instead of failing inside Dynamo.
            unimplemented(
                gb_type="Call to a wrapped bound method",
                context=f"{self.im_func}",
                explanation="Dynamo does not support calling this wrapped bound method.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        # method_call calls im_func with im_self prepended. Inline this VT
        # rather than im_func so a nested graph break resumes the bound method;
        # self_args() supplies im_self.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/classobject.c#L61
        return super().call_function(tx, args, kwargs)

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # method_descr_get: a bound method does not re-bind. Only reached where
        # method has tp_descr_get (3.13+); see tp_getset below.
        return self

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        # method_getattro: a name defined on the method type resolves there;
        # anything else (__name__, __defaults__, __dict__, ...) is read off
        # __func__.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/classobject.c
        from .object_protocol import generic_getattr

        if any(name in t.__dict__ for t in types.MethodType.__mro__):
            return super().tp_getattro_impl(tx, name)
        return generic_getattr(tx, self.im_func, name)

    def _get_doc(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .object_protocol import generic_getattr

        # method_get_doc returns __func__.__doc__.
        return generic_getattr(tx, self.im_func, "__doc__")

    def _set_doc(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> Never:
        # A getset with a NULL setter (getset_set).
        msg = "attribute '__doc__' of 'method' objects is not writable"
        raise_attribute_error(tx, msg)

    # The members and getsets of the method type itself.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/classobject.c#L20-L24
    tp_members = {
        "__self__": Member(lambda s, _: s.im_self, readonly_setter),
        "__func__": Member(lambda s, _: s.im_func, readonly_setter),
    }

    tp_getset = {
        "__doc__": GetSet(_get_doc, _set_doc),
    }

    if "__get__" not in types.MethodType.__dict__:
        # 3.11 and 3.12: method has no __get__, so method_getattro forwards the
        # attribute to __func__, whose __get__ re-binds.
        tp_getset["__get__"] = GetSet(
            lambda s, tx: s.im_func._get_dunder_get(tx), readonly_setter
        )


class ContextWrappedFunctionMixin(VariableTracker):
    wrapped: VariableTracker
    context: "ContextWrappingVariable"
    _always_trace_context: typing.ClassVar[bool] = False

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        if config.nested_graph_breaks or self._always_trace_context:
            wrapper_fn = SourcelessBuilder.create_internal_user_function(
                polyfills._fn_with_ctx
            )
            return wrapper_fn.call_function(
                tx, [self.context, self.wrapped] + list(args), kwargs
            )
        self.context.enter(tx)
        result = self._call_function_without_context(tx, args, kwargs)
        self.context.exit(tx)
        return result

    def _call_function_without_context(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Call the wrapped VT, not this copy of it, so writes to the wrapped
        # function's slots (e.g. __defaults__) after wrapping are seen.
        return self.wrapped.call_function(tx, args, kwargs)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen(self.context))
        codegen(self.wrapped)
        codegen.extend_output(create_call_function(1, False))


class WrappedUserMethodVariable(ContextWrappedFunctionMixin, UserMethodVariable):
    def __init__(
        self,
        wrapped: UserMethodVariable,
        context: "ContextWrappingVariable",
        **kwargs: Any,
    ) -> None:
        kwargs.pop("im_func", None)
        kwargs.pop("im_self", None)
        super().__init__(wrapped.im_func, wrapped.im_self, **kwargs)
        self.wrapped = wrapped
        self.context = context


class WrappedUserFunctionVariable(ContextWrappedFunctionMixin, UserFunctionVariable):
    def __init__(
        self,
        wrapped: UserFunctionVariable,
        context: "ContextWrappingVariable",
        **kwargs: Any,
    ) -> None:
        kwargs.pop("fn", None)
        super().__init__(wrapped.fn, **kwargs)
        self.wrapped = wrapped
        self.context = context


def invoke_and_store_as_constant(
    tx: "InstructionTranslatorBase",
    fn: Callable[..., Any],
    name: str,
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    def convert(x: VariableTracker) -> Any:
        if x.is_tensor():
            return cast("TensorVariable", x).get_real_value()
        if isinstance(x, UserDefinedObjectVariable):
            if x.source is not None:
                install_guard(x.make_guard(GuardBuilder.ID_MATCH))
            return x.value
        try:
            return x.as_python_constant()
        except AsPythonConstantNotImplementedError:
            unimplemented(
                gb_type="assume_constant_result argument conversion failed",
                context=f"function {name}, variable type {type(x).__name__}",
                explanation=f"Cannot convert argument of type {type(x).__name__} to a Python constant "
                f"for function {name} marked with torch._dynamo.assume_constant_result. "
                f"The variable tracker does not support constant conversion.",
                hints=[
                    "Remove torch._dynamo.assume_constant_result from this function",
                    "Ensure all arguments passed to the function can be converted to constants",
                ],
            )

    args = [convert(x) for x in args]
    kwargs = {k: convert(v) for k, v in kwargs.items()}
    res = fn(*args, **kwargs)
    if isinstance(res, torch.Tensor):
        # ConstantSource reconstructs with LOAD_GLOBAL. Unlike the non-tensor
        # branch of register_attr_or_module, the tensor branch does not install
        # its source name as a global.
        source_name = tx.output.install_global_by_id(name, res)
        tx.output.update_co_names(source_name)
        source = ConstantSource(source_name)
    else:
        source = ConstantSource(name)
    return tx.output.register_attr_or_module(
        res,
        name,
        source=source,
    )


class NestedUserFunctionVariable(BaseUserFunctionVariable):
    _nonvar_fields = {
        "f_globals",
        "is_dynamo_polyfill_function",
        *BaseUserFunctionVariable._nonvar_fields,
    }

    def __init__(
        self,
        fn_name: VariableTracker,
        code: VariableTracker,
        f_globals: dict[str, Any],
        defaults: VariableTracker | None,
        kwdefaults: VariableTracker | None,
        closure: VariableTracker | None,
        annotations: VariableTracker | None = None,
        # This is present when this function is created by
        # `functools.wrap(wrapped_fn)(this_fn)`.
        wrapped_fn: VariableTracker | None = None,
        annotate: VariableTracker | None = None,
        is_dynamo_polyfill_function: bool = False,
        **kwargs: Any,
    ) -> None:
        if kwargs.get("mutation_type") is None:
            kwargs.update(mutation_type=AttributeMutationNew())
        super().__init__(**kwargs)
        if not isinstance(fn_name.as_python_constant(), str):
            raise AssertionError(
                f"fn_name must be a str, got {type(fn_name.as_python_constant())}"
            )
        if not isinstance(code.as_python_constant(), types.CodeType):
            raise AssertionError(
                f"code must be a CodeType, got {type(code.as_python_constant())}"
            )
        if not isinstance(f_globals, dict):
            raise AssertionError(f"f_globals must be a dict, got {type(f_globals)}")
        self.fn_name = fn_name
        self.code = code
        self.f_globals = f_globals
        self.defaults = defaults
        self.kwdefaults = kwdefaults
        self.closure = closure
        self.annotations = annotations
        self.wrapped_fn: VariableTracker | None = wrapped_fn
        # func_annotate (3.14+); None is the NULL slot.
        self.annotate = annotate
        self.is_dynamo_polyfill_function = is_dynamo_polyfill_function

    def _set_defaults(
        self, tx: "InstructionTranslatorBase", value: "VariableTracker | None"
    ) -> "VariableTracker":
        # func_set_defaults accepts None as well as a tuple.
        if (
            value is not None
            and not value.is_constant_match(None)
            and not issubclass(maybe_get_python_type(value), tuple)
        ):
            raise_type_error(tx, "__defaults__ must be set to a tuple object")
        # None and del both clear the slot; keep the field None, not a None VT.
        if value is not None and value.is_constant_match(None):
            value = None
        self.defaults = value
        return ConstantVariable.create(None)

    def _set_kwdefaults(
        self, tx: "InstructionTranslatorBase", value: "VariableTracker | None"
    ) -> "VariableTracker":
        # func_set_kwdefaults accepts None as well as a dict.
        if (
            value is not None
            and not value.is_constant_match(None)
            and not issubclass(maybe_get_python_type(value), dict)
        ):
            raise_type_error(tx, "__kwdefaults__ must be set to a dict object")
        # None and del both clear the slot; keep the field None, not a None VT.
        if value is not None and value.is_constant_match(None):
            value = None
        self.kwdefaults = value
        return ConstantVariable.create(None)

    # No pre-existing object to write back to: reconstruct rebuilds the function
    # from these fields via _create_nested_fn, so the field is the mutation record.
    def _get_defaults(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        d = self.defaults
        return d if d is not None else ConstantVariable.create(None)

    def _get_kwdefaults(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        d = self.kwdefaults
        return d if d is not None else ConstantVariable.create(None)

    def _get_annotations(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # func_get_annotations lazily creates and stores an empty dict. The dict
        # is a fresh value (ValueMutationNew), so it must carry no source.
        if (
            sys.version_info >= (3, 14)
            and self.annotations is None
            and self.annotate is not None
        ):
            ann = self.annotate.call_function(tx, [ConstantVariable.create(1)], {})
            if not issubclass(ann.python_type(), dict):
                raise_type_error(
                    tx,
                    f"__annotate__ returned non-dict of type '{ann.python_type_name()}'",
                )
            self.annotations = ann
        if self.annotations is None:
            self.annotations = variables.ConstDictVariable(
                {}, mutation_type=ValueMutationNew()
            )
        return self.annotations

    def _set_annotations(
        self, tx: "InstructionTranslatorBase", value: "VariableTracker | None"
    ) -> "VariableTracker":
        # func_set_annotations: deletion and None both clear the slot, so the
        # next read lazily rebuilds an empty dict; any other non-dict is a
        # TypeError.
        if value is not None and value.is_constant_match(None):
            value = None
        if value is not None and not issubclass(maybe_get_python_type(value), dict):
            raise_type_error(tx, "__annotations__ must be set to a dict object")
        self.annotations = value
        # function___annotations___set_impl also clears func_annotate.
        self.annotate = None
        return ConstantVariable.create(None)

    def _get_type_params(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return variables.TupleVariable([], mutation_type=ValueMutationNew())

    def _get_annotate(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        a = self.annotate
        return a if a is not None else ConstantVariable.create(None)

    def _set_annotate(
        self, tx: "InstructionTranslatorBase", value: "VariableTracker | None"
    ) -> "VariableTracker":
        # function___annotate___set_impl
        from .object_protocol import pycallable_check

        if value is None:
            raise_type_error(tx, "__annotate__ cannot be deleted")
        if value.is_constant_match(None):
            self.annotate = None
        elif pycallable_check(maybe_get_python_type(value)):
            self.annotate = value
            self.annotations = None
        else:
            raise_type_error(tx, "__annotate__ must be callable or None")
        return ConstantVariable.create(None)

    def _set_type_params(
        self,
        tx: "InstructionTranslatorBase",
        value: "VariableTracker | None",
    ) -> None:
        # func_set_type_params: del (NULL) is rejected too.
        if value is None or not issubclass(maybe_get_python_type(value), tuple):
            raise_type_error(tx, "__type_params__ must be set to a tuple")
        store_attr_mutation(tx, self, "__type_params__", value)

    def _get_closure(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        c = self.closure
        return c if c is not None else ConstantVariable.create(None)

    tp_members = {
        "__doc__": Member(
            getset_load_or_build(lambda vt: vt.get_doc(), "__doc__"),
            getset_set("__doc__"),
        ),
        "__module__": Member(
            getset_load_or_build(lambda vt: vt.get_module(), "__module__"),
            getset_set("__module__"),
        ),
        "__closure__": Member(_get_closure, readonly_setter),
        # func_memberlist marks these READONLY; reads keep the existing path.
        "__globals__": Member(unmodeled_get, readonly_setter),
        "__builtins__": Member(unmodeled_get, readonly_setter),
    }

    tp_getset = {
        "__defaults__": GetSet(_get_defaults, _set_defaults),
        "__name__": GetSet(
            getset_load_or_build(lambda vt: vt.get_name(), "__name__"),
            _set_name,
        ),
        "__qualname__": GetSet(
            getset_load_or_build(lambda vt: vt.get_qualname(), "__qualname__"),
            _set_qualname,
        ),
        "__code__": GetSet(
            getset_load_or_build(lambda vt: vt.get_code(), "__code__"),
            unmodeled_setter,
        ),
        "__dict__": GetSet(
            lambda s, tx: s.get_dict_vt(tx),
            unmodeled_setter,
        ),
        "__kwdefaults__": GetSet(_get_kwdefaults, _set_kwdefaults),
        "__annotations__": GetSet(_get_annotations, _set_annotations),
        "__type_params__": GetSet(_get_type_params, _set_type_params),
    }

    if sys.version_info >= (3, 14):
        tp_getset["__annotate__"] = GetSet(_get_annotate, _set_annotate)

    def self_args(self) -> list[VariableTracker]:
        return []

    def as_python_constant(self) -> types.FunctionType:
        return self.get_function()

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        try:
            return super().tp_repr_impl(tx)
        except ClosureConversionError as e:
            unimplemented(
                gb_type="repr() on nested function with non-constructible closure",
                context=f"repr() on nested function {self.fn_name.as_python_constant()}: {e}",
                explanation="Dynamo could not safely evaluate repr() for this "
                "nested function because it could not reconstruct its closure "
                "as Python constants.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

    def get_code(self) -> types.CodeType:
        return self.code.as_python_constant()

    def python_type(self) -> type[types.FunctionType]:
        return types.FunctionType

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # func_descr_get, as in UserFunctionVariable.tp_descr_get_impl.
        if obj is None:
            return self
        return UserMethodVariable(self, obj)

    def is_compiler_disabled(self) -> bool:
        # Created during tracing, so torch.compiler.disable never marked it.
        return False

    def is_forbidden(self) -> bool:
        # Created during tracing, so forbid_in_graph never marked it.
        return False

    def get_function(
        self,
        _converting: set[int] | None = None,
        *,
        allow_sourced_cells: bool = False,
    ) -> types.FunctionType:
        # _converting is used a way to break cycles when
        # two nested_functions refer to each other.
        from .base import AsPythonConstantNotImplementedError

        self_id = id(self)
        if _converting is None:
            _converting = set()
        if self_id in _converting:
            raise ClosureConversionError(
                "cycle detected in mutually recursive closures"
            )
        _converting.add(self_id)
        try:
            return self._get_function_impl(_converting, allow_sourced_cells)
        except AsPythonConstantNotImplementedError as e:
            raise ClosureConversionError(
                "failed to convert closure cell to Python constant"
            ) from e
        finally:
            _converting.discard(self_id)

    def is_python_constant(self) -> bool:
        try:
            self.as_python_constant()
            return True
        except (NotImplementedError, Unsupported):
            return False

    def _get_function_impl(
        self, _converting: set[int], allow_sourced_cells: bool
    ) -> types.FunctionType:
        closure_cells = None
        if self.closure:
            from torch._dynamo.symbolic_convert import InstructionTranslator

            tx = InstructionTranslator.current_tx()
            cells = []

            code = self.code.as_python_constant()
            # Names that a function created by this one closes over, e.g. the
            # methods created by a class body. A class body itself runs right
            # away, so its other cells are read only while the class is built.
            # A function converted for one of its cells (_converting has more
            # than one entry) keeps all its cells.
            kept_names = (
                _nested_freevars(code) if len(_converting) == 1 else code.co_freevars
            )
            # Names the class body, or a function it creates (a method,
            # __init_subclass__), rebinds when it runs for real. Those stores
            # bypass the tracer, so such cells are never linked: they are
            # copied, or, if still empty, the class statement graph breaks.
            # A copy loses the stores of a function created by the class
            # body, which may run after the class is built, so for those
            # names the class statement graph breaks too.
            body_stores = _cell_stores(code)
            nested_stores: set[str] = set()
            for const in code.co_consts:
                if isinstance(const, types.CodeType):
                    nested_stores |= _cell_stores(const)

            for name, cell_var in zip(code.co_freevars, self.closure.items):  # type: ignore[attr-defined]
                # A class body can close over a name that is only bound after
                # the class is created, e.g. a method referring to the class
                # itself, or rebound after it. Hand the real function a cell
                # that stays linked to cell_var (see track_cell_alias), so its
                # methods see later stores. Without an alias (a cell the class
                # body rebinds, a cell that existed before tracing, a value that
                # may differ between calls, or after a restart), an empty cell
                # makes the class statement graph break below: load_cell
                # rejects a cell created during tracing, and the DeletedVariable
                # of a pre-existing one fails to convert to a constant.
                contents = (
                    cell_var._current_contents(tx) if allow_sourced_cells else None
                )
                if contents is not None and name in nested_stores:
                    # (An empty cell graph breaks in load_cell below.)
                    raise ClosureConversionError(
                        "closure cell is rebound by a function the class body creates"
                    )
                if (
                    allow_sourced_cells
                    and name not in body_stores
                    and (
                        contents is None
                        or cell_var.linked_cell is not None
                        or name in kept_names
                    )
                ):
                    alias_cell = tx.output.side_effects.track_cell_alias(cell_var)
                    if alias_cell is not None:
                        if contents is not None:
                            # The class body runs for real and may read it.
                            alias_cell.cell_contents = contents.as_python_constant()
                        cells.append(alias_cell)
                        continue

                # Otherwise the real function gets a new cell holding the
                # current contents, which later stores to cell_var do not
                # reach. If a function created by the class body keeps that
                # cell, mark cell_var so that such a store retraces and graph
                # breaks here instead (see SideEffects.store_cell). After a
                # restart, graph break here too, since the alias is gone.
                if (
                    allow_sourced_cells
                    and name in kept_names
                    and isinstance(cell_var, variables.CellVariable)
                ):
                    log = tx.speculation_log
                    if (
                        log.graph_break_on_cell_snapshot
                        or log.graph_break_on_cell_alias
                    ):
                        raise ClosureConversionError(
                            "closure cell is rebound after the class is built"
                        )
                    cell_var.snapshot_by_class = True

                # An empty cell the class body rebinds graph breaks in load_cell
                # below instead, since the tracer would miss that store.
                if not (
                    allow_sourced_cells
                    and (name in body_stores or name in nested_stores)
                ) and tx.output.side_effects.is_deleted_cell(cell_var):
                    cells.append(types.CellType())
                    continue
                # Get the cell contents from side_effects or pre_existing_contents
                # load_cell will replay the side-effects
                cell_contents = tx.output.side_effects.load_cell(cell_var)

                # Check for self-referential closure (function capturing itself for recursion)
                # For example:
                # def outer():
                #     def helper(n):
                #         if n <= 0:
                #             return 0
                #         return n + helper(n - 1)  # helper calls itself
                #     return helper
                if cell_contents is self:
                    raise ClosureConversionError("self-referential nested function")

                # If the cell contents is a NestedUserFunctionVariable, call get_function
                # directly to properly propagate the _converting set for cycle detection
                if isinstance(cell_contents, NestedUserFunctionVariable):
                    value = cell_contents.get_function(
                        _converting,
                        allow_sourced_cells=allow_sourced_cells,
                    )
                    cells.append(make_cell(value))
                    continue

                try:
                    value = cell_contents.as_python_constant()
                    cell = make_cell(value)
                    if allow_sourced_cells:
                        needs_tracking = False

                        def check_mutation(var):
                            nonlocal needs_tracking
                            if var.mutation_type is not None:
                                needs_tracking = True

                        VariableTracker.visit(check_mutation, cell_contents)
                        if needs_tracking:
                            # Preserve tracked mutable contents, including
                            # those nested inside immutable containers.
                            tx.output.side_effects.track_cell_existing(
                                None, cell, cell_contents
                            )
                    cells.append(cell)
                    continue
                except (NotImplementedError, Unsupported):
                    if not allow_sourced_cells:
                        raise ClosureConversionError(
                            "failed to convert closure cell to Python constant"
                        ) from None

                # Non-constant closure cell (e.g. a class defined in a compiled
                # region closing over a real object such as a TestCase
                # instance). Only allow source-backed objects that have not
                # been mutated during the trace, and pin their identity with
                # an ID_MATCH guard. Materialize a real cell from the backing
                # object and register it in side_effects mapping back to the
                # traced VT, so that when methods of the built class are
                # later inlined, bind_args reuses the original VT (preserving
                # its source, guards, and identity) via load_cell. Only the
                # __build_class__ path opts in; as_python_constant
                # conversions must stay strict.
                if not (
                    isinstance(cell_contents, UserDefinedObjectVariable)
                    and cell_contents.source is not None
                    and not tx.output.side_effects.is_modified(cell_contents)
                ):
                    raise ClosureConversionError(
                        "failed to convert closure cell to Python constant"
                    )
                value = cell_contents.guard_as_python_constant()
                cell = make_cell(value)
                tx.output.side_effects.track_cell_existing(None, cell, cell_contents)
                cells.append(cell)
            closure_cells = tuple(cells)

        code = self.code.as_python_constant()
        # MAKE_FUNCTION takes __name__ from co_name; fn_name is the qualname.
        func = types.FunctionType(
            code, self.f_globals, code.co_name, argdefs=None, closure=closure_cells
        )
        func.__qualname__ = self.fn_name.as_python_constant()
        if self.defaults:
            func.__defaults__ = self.defaults.as_python_constant()
        if self.kwdefaults:
            func.__kwdefaults__ = self.kwdefaults.as_python_constant()
        if self.annotations:
            annotations = self.annotations.as_python_constant()
            if isinstance(annotations, tuple):
                from itertools import pairwise

                annotations = dict(pairwise(annotations))

            # TypeError: __annotations__ must be set to a dict object
            if not isinstance(annotations, dict):
                raise AssertionError(
                    f"annotations must be a dict, got {type(annotations)}"
                )
            func.__annotations__ = annotations
        return func

    def has_closure(self) -> bool:
        return self.closure is not None

    def const_getattr(self, tx: "InstructionTranslatorBase", name: str) -> Any:
        if name == "__name__":
            return self.get_name()
        if name == "__code__":
            return self.get_code()
        if name == "__defaults__":
            d = getattr(self, "defaults", None)
            return d.as_python_constant() if d else None
        return super().const_getattr(tx, name)

    def has_self(self) -> bool:
        return False

    def is_dynamo_polyfill(self) -> bool:
        return self.is_dynamo_polyfill_function

    def get_globals(self) -> dict[str, Any]:
        return self.f_globals

    def bind_args(
        self,
        parent: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> dict[str, VariableTracker]:
        code = self.get_code()
        defaults = tuple(self.defaults.items) if self.defaults else ()  # type: ignore[attr-defined]
        kwdefaults = (
            self.kwdefaults.keys_as_python_constant() if self.kwdefaults else {}  # type: ignore[missing-attribute]
        )
        result = bind_args_nested(
            self,
            parent,
            code,
            defaults,
            kwdefaults,
            args,
            kwargs,  # type: ignore[arg-type]
        )
        # Match inspect.signature(), which renames a comprehension's ".N"
        # iterator argument to "implicitN"; symbolic_convert expects that key.
        if code.co_argcount and code.co_varnames[0].startswith("."):
            result = {
                k.replace(".", "implicit") if k.startswith(".") else k: v
                for k, v in result.items()
            }
        init_cellvars(parent, result, code)

        for idx, name in enumerate(code.co_freevars):
            if name in result:
                raise AssertionError(f"free variable {name!r} already in result")
            cell = self.closure.items[idx]  # type: ignore[attr-defined, union-attr]
            result[name] = cell

        return result

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.closure and any(
            isinstance(c, variables.CellVariable) and c.linked_cell is not None
            for c in self.closure.items  # type: ignore[attr-defined]
        ):
            # This function outlives the trace and could bind a class closure
            # cell (see SideEffects.track_cell_alias) to anything later, so
            # retrace and graph break at the class statement instead.
            codegen.tx.speculation_log.graph_break_on_cell_alias = True
            raise CellAliasRestartAnalysis(
                restart_reason="escaping closure over a class closure cell"
            )
        codegen.add_push_null(
            lambda: codegen.load_import_from(__name__, "_create_nested_fn")
        )
        codegen(self.code)
        codegen.extend_output([codegen.create_load_const_unchecked(self.f_globals)])
        codegen(ConstantVariable.create(self.code.value.co_name))  # type: ignore[attr-defined]

        if self.defaults:
            codegen(self.defaults)
        else:
            codegen.extend_output([codegen.create_load_const(None)])

        if self.closure:
            codegen(self.closure)
        else:
            codegen.extend_output([codegen.create_load_const(None)])

        if self.kwdefaults:
            codegen(self.kwdefaults)
        else:
            codegen.extend_output([codegen.create_load_const(None)])

        if self.annotations is not None:
            try:
                annotations = self.annotations.as_python_constant()
                codegen.extend_output(
                    [codegen.create_load_const_unchecked(annotations)]
                )
            except NotImplementedError:
                codegen(self.annotations)
        else:
            codegen.extend_output([codegen.create_load_const(None)])

        if sys.version_info >= (3, 14) and self.annotate is not None:
            codegen(self.annotate)
        else:
            codegen.extend_output([codegen.create_load_const(None)])

        codegen.extend_output(create_call_function(8, False))

        if self.wrapped_fn:
            codegen.add_push_null(
                lambda: codegen.load_import_from("functools", "wraps")
            )
            codegen(self.wrapped_fn)
            codegen.extend_output(create_call_function(1, False))
            codegen.extend_output(create_rot_n(2))
            codegen.extend_output(create_call_function(1, True))

        # codegen attributes
        tx = codegen.tx
        if tx.output.side_effects.has_pending_mutation(self):
            for name, value in tx.output.side_effects.store_attr_mutations[
                self
            ].items():
                codegen.dup_top()
                codegen(value)
                codegen.extend_output(create_rot_n(2))
                codegen.store_attr(name)


class WrappedNestedUserFunctionVariable(
    ContextWrappedFunctionMixin, NestedUserFunctionVariable
):
    def __init__(
        self,
        wrapped: NestedUserFunctionVariable,
        context: "ContextWrappingVariable",
        **kwargs: Any,
    ) -> None:
        kwargs.pop("fn_name", None)
        kwargs.pop("code", None)
        kwargs.pop("f_globals", None)
        kwargs.pop("defaults", None)
        kwargs.pop("kwdefaults", None)
        kwargs.pop("annotations", None)
        kwargs.pop("closure", None)
        kwargs.pop("wrapped_fn", None)
        super().__init__(
            wrapped.fn_name,
            wrapped.code,
            wrapped.f_globals,
            wrapped.defaults,
            wrapped.kwdefaults,
            wrapped.closure,
            wrapped.annotations,
            wrapped_fn=wrapped.wrapped_fn,
        )
        self.annotate = wrapped.annotate
        self.wrapped = wrapped
        self.context = context


RE_CONSTANT_FOLD_FNS = {
    re.search,
    re.match,
    re.fullmatch,
    re.compile,
    re.sub,
    re.subn,
    re.split,
    re.findall,
    re.escape,
}


@functools.cache
def _device_setters() -> dict[Any, str]:
    """Functions that move the rank off whatever device it is currently on."""
    return {
        torch.cuda.set_device: "torch.cuda.set_device",
        torch.xpu.set_device: "torch.xpu.set_device",
        torch.accelerator.set_device_index: "torch.accelerator.set_device_index",
        torch.accelerator.set_device_idx: "torch.accelerator.set_device_idx",
        torch.mtia.set_device: "torch.mtia.set_device",
    }


class SkipFunctionVariable(VariableTracker):
    _nonvar_fields = {
        "value",
        "reason",
        *VariableTracker._nonvar_fields,
    }

    def __init__(self, value: object, reason: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value
        self.reason = reason

    def as_python_constant(self) -> Any:
        return self.value

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def get_source(self) -> Source | None:
        return self.source

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        if not isinstance(self.value, types.FunctionType):
            return None
        fn_dict = self.value.__dict__
        if name not in fn_dict:
            return None
        source = self.get_source()
        source = AttrSource(source, name) if source is not None else None
        if source is not None:
            return variables.LazyVariableTracker.create(fn_dict[name], source, tx=tx)
        return VariableTracker.build(tx, fn_dict[name])

    def call_getattr_fallback(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        if not is_function(self.value):
            return None
        source = self.get_source()
        if source is not None:
            install_guard(
                source.make_guard(functools.partial(GuardBuilder.HASATTR, attr=name)),
                recompile_hint=(
                    f"Dynamo traced a lookup for attribute {name!r} on function "
                    f"{self.value.__qualname__!r} while that attribute was missing. "
                    "The compiled trace assumes this attribute remains absent; "
                    "adding it could change the lookup's result."
                ),
            )
        msg = f"'{type(self.value).__name__}' object has no attribute '{name}'"
        raise_observed_exception(
            AttributeError,
            tx,
            args=[msg],
            kwargs={"name": ConstantVariable.create(name), "obj": self},
        )

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        from .object_protocol import python_constant_richcompare_impl

        return python_constant_richcompare_impl(self, tx, other, op)

    @classmethod
    def create_with_source(cls, value: Any, source: Source) -> "SkipFunctionVariable":
        # Use closure match guard (i.e. guard on __code__ object instead of
        # function id) to avoid guarding on nested functions.
        if fast_getattr_static(value, "_torchdynamo_disable", False):
            # For torch._dynamo.disable function, ensure that the original
            # function is guarded. Otherwise, the else branch will guard on the
            # _dynamo.disable.__code__
            guard_on_source = source
            guard_on_value = value

            while inspect.getattr_static(
                guard_on_value, "_torchdynamo_orig_callable", False
            ):
                guard_on_value = guard_on_value._torchdynamo_orig_callable
                guard_on_source = AttrSource(
                    guard_on_source, "_torchdynamo_orig_callable"
                )

            guard_on_source.make_guard(GuardBuilder.CLOSURE_MATCH)
        elif inspect.isbuiltin(value):
            # Bound builtin methods (e.g. obj.__reduce_ex__) are created fresh
            # on every attribute access, so their id() is unstable.  Skip the
            # id-based BUILTIN_MATCH guard for them — the type guard on
            # the owner object is sufficient.
            if not hasattr(value, "__self__") or isinstance(
                value.__self__, types.ModuleType
            ):
                install_guard(
                    source.make_guard(GuardBuilder.BUILTIN_MATCH),
                    recompile_hint=(
                        f"Dynamo recognized {source.name} as a C built-in function "
                        "and did not trace inside it. It guards that "
                        f"{source.name} still refers to the same function. Replacing it "
                        "can trigger recompilation even when the call's result "
                        "is ignored."
                    ),
                )
        elif not is_wrapper_or_member_descriptor(value):
            # These descriptors are not guaranteed to return the same object on
            # attribute lookup. They are unlikely to be changed, so we can skip
            # guarding them.
            install_guard(source.make_guard(GuardBuilder.CLOSURE_MATCH))
        return cls(value, source=source)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.value in _device_setters():
            from torch.fx.experimental.proxy_tensor import (
                _coor_current_accelerator,
                _coor_enabled,
            )

            # Under CooR a rank owns exactly one accelerator, and device contexts are
            # traced as no-ops on that basis. Moving off it would leave the rest of
            # the frame's rank-relative devices pointing at the wrong GPU, and no
            # graph break undoes it, so refuse rather than diverge from eager.
            cur = _coor_current_accelerator() if _coor_enabled() else None
            if cur is not None:
                name = _device_setters()[self.value]
                raise CompileOnOneRankUnsupported(
                    f"Cannot call {name} under compile_on_one_rank: this rank is on "
                    f"{cur} and CooR gives it a single accelerator, so changing the "
                    "current device invalidates every rank-relative device in the "
                    "frame.\n"
                    "Next steps: drop the call, or turn off compile_on_one_rank "
                    "for this region."
                )

        if self.value is torch.autograd.backward:
            inputs = args[5] if len(args) > 5 else kwargs.get("inputs")
            inputs = inputs.realize() if inputs is not None else None
            if isinstance(inputs, variables.MappingProxyVariable) and inputs.source:
                unimplemented(
                    gb_type="autograd inputs from an external mapping proxy",
                    context="",
                    explanation="Dynamo cannot identify the underlying mapping or its items/values overrides.",
                    hints=["Construct the mapping proxy inside the compiled region."],
                    skip_frame=True,
                    preserve_skip_frame_after_inline=True,
                )

        # The importlib and re functions Dynamo cannot trace into are
        # deterministic on constant args, so constant-fold them. constant_fold
        # raises their errors (an unknown package, a bad pattern) as observed
        # exceptions.
        importlib_fns = (importlib.util.find_spec, importlib.metadata.version)
        if (
            (self.value in importlib_fns or self.value in RE_CONSTANT_FOLD_FNS)
            and all(a.is_python_constant() for a in args)
            and all(v.is_python_constant() for v in kwargs.values())
        ):
            from .builtin import constant_fold

            return constant_fold(cast(Callable[..., Any], self.value), tx, args, kwargs)

        def unimplemented_direct_disable_call(api_name: str) -> Never:
            # The registry linter keys off this helper name and records concrete
            # entries from the call sites below. Use an alias here so the
            # parameterized helper body is not recorded as a generic
            # `{api_name}` entry.
            _unimplemented = unimplemented
            _unimplemented(
                gb_type=f"Call to `{api_name}()`",
                context=f"Called `{api_name}()` with args `{args}`, kwargs `{kwargs}`",
                explanation=f"`{api_name}()` was called inside a compiled region. "
                "This API disables compilation when used as a decorator or wrapper "
                "outside the compiled region.",
                hints=[
                    f"Move the `{api_name}()` call outside the compiled function and apply it to the function that should run eagerly.",
                    "Use `torch._dynamo.graph_break()` to intentionally insert a graph break at this point.",
                ],
            )

        if self.value is torch._dynamo.disable:
            unimplemented_direct_disable_call("torch._dynamo.disable")
        elif self.value is torch.compiler.disable:
            unimplemented_direct_disable_call("torch.compiler.disable")
        elif fast_getattr_static(self.value, "_torchdynamo_disable", False):
            msg = inspect.getattr_static(self.value, "_torchdynamo_disable_msg", None)
            unimplemented(
                gb_type="Skip calling `torch.compiler.disable()`d function",
                context=str(self.value),
                explanation=f"Skip calling function `{self.value}` since it was wrapped "
                f"with `torch.compiler.disable` (reason: {msg})",
                hints=[
                    "Remove the `torch.compiler.disable` call",
                ],
            )
        # Module-level C functions keep their defining module in read-only
        # __self__, so this is unaffected by monkey-patched time attributes.
        elif (
            type(self.value) is types.BuiltinFunctionType
            and self.value.__self__ is time
            and self.value.__name__ in _TIME_FUNCTION_NAMES
        ):
            time_fn = cast(Callable[..., Any], self.value)
            fn_name = f"time.{time_fn.__name__}"
            unimplemented(
                gb_type="Call to a time function",
                context=f"Called `{fn_name}()` inside a compiled region",
                explanation=(
                    f"Dynamo graph breaks on `{fn_name}()` so that the clock read "
                    "occurs at the correct point relative to compiled operations."
                ),
                hints=[
                    f"Move the `{fn_name}()` call outside the compiled function if the graph break is undesirable.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        elif self.value is torch._dynamo.graph_break:
            graph_break_msg = kwargs.get("msg")
            if graph_break_msg:
                graph_break_msg = graph_break_msg.as_python_constant()
            unimplemented(
                gb_type="Call to `torch._dynamo.graph_break()`",
                context=f"Called `torch._dynamo.graph_break()` with args `{args}`, kwargs `{kwargs}`",
                explanation=f"User-inserted graph break. Message: {graph_break_msg}",
                hints=[
                    "Remove the `torch._dynamo.graph_break()` call.",
                ],
            )
        elif self.value is torch._dynamo.skip_frame:
            skip_frame_msg = kwargs.get("msg")
            if skip_frame_msg:
                skip_frame_msg = skip_frame_msg.as_python_constant()
            else:
                skip_frame_msg = ""
            unimplemented(
                gb_type="Call to `torch._dynamo.skip_frame()`",
                context=f"Called `torch._dynamo.skip_frame()` with args `{args}`, kwargs `{kwargs}`. "
                f"Skipping frame {format_frame_info(tx.f_code)}.",
                explanation=f"User-inserted skip frame. Message: {skip_frame_msg}",
                hints=[
                    "Remove the `torch._dynamo.skip_frame()` call.",
                ],
                skip_frame=True,
            )
        elif self.value is torch._dynamo.step_unsupported:
            try:
                unimplemented(
                    gb_type="Call to `torch._dynamo.step_unsupported()`",
                    context="",
                    explanation="User-inserted step_unsupported.",
                    hints=[
                        "Remove the `torch._dynamo.step_unsupported()` call.",
                    ],
                )
            except Unsupported as e:
                raise StepUnsupported(e.msg) from None
        elif self.value is types.FunctionType.__get__:
            # function.__get__(func, obj[, cls]) produces a bound method.
            # This is called by inspect._descriptor_get when resolving
            # descriptors during inspect.signature().
            # Note that function.__get__ does not use the 3rd argument. The
            # reason it still has the 3rd argument is because descriptors follow
            # a function signature that takes 3 arguments, and other descriptors
            # (not function.__get__) can use the 3rd argument.
            if len(args) in (2, 3) and not kwargs:
                func_var = args[0]
                obj_var = args[1]
                if isinstance(func_var, UserFunctionVariable):
                    return UserMethodVariable(func_var, obj_var)
            unimplemented(
                gb_type="unsupported function.__get__ call",
                context=f"call_function {self}, args: {args}, kwargs: {kwargs}",
                explanation="Dynamo only supports function.__get__(func, obj[, cls]) "
                "where func is a user-defined function.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        else:
            if config.dont_skip_tracing:
                from .. import trace_rules

                # Re-run the trace rules under the patched config. Not
                # SourcelessBuilder.create: it would return the VT side effects
                # already track for this function, i.e. this skipped VT.
                fn = cast(Callable[..., Any], self.value)
                rule = trace_rules.lookup_callable(fn) or trace_rules.lookup(fn)
                # if we still get SkipFunctionVariable, then we *really* should skip this function
                if rule is not None and not issubclass(rule, SkipFunctionVariable):
                    # pyrefly: ignore[bad-argument-count]
                    return rule(self.value).call_function(tx, args, kwargs)
            qualname = getattr(self.value, "__qualname__", "<unknown qualname>")
            module_or = getattr(self.value, "__module__", None)
            module_name = "<unknown module>" if module_or is None else str(module_or)
            try:
                path = inspect.getfile(cast(Callable[..., Any], self.value))
                explanation = (
                    f"Dynamo developers have intentionally marked that the function `{qualname}` "
                    f"in file `{path}` should not be traced."
                )
                hints = [
                    f"Avoid calling the function `{qualname}`.",
                ]
                # TODO improve trace_rules reasoning to provide better hints.
                # How do we tell that a function/file should NOT be removed from skip files?
                # Do a very basic check for now.
                if "_dynamo" not in path:
                    hints += [
                        f"Apply `@torch._dynamo.dont_skip_tracing` to the function `{qualname}` "
                        "to force tracing into the function. "
                        "More graph breaks may occur as a result of attempting to trace into the function.",
                        "Please file an issue to PyTorch.",
                    ]
            except TypeError:
                known_python_builtin_modules = {"_abc", "_warnings"}
                if module_or in known_python_builtin_modules:
                    explanation = (
                        f"Dynamo does not know how to trace the Python builtin "
                        f"`{module_name}.{qualname}`."
                    )
                    hints = [
                        "If you are attempting to call a logging function (e.g. `_warnings.warn`), "
                        "you can try adding it to `torch._dynamo.config.reorderable_logging_functions`.",
                        "Please file an issue on GitHub "
                        "so the PyTorch team can add support for it. ",
                    ]
                elif module_or is not None and module_or.startswith("optree"):
                    explanation = f"Dynamo cannot trace optree C/C++ function {module_name}.{qualname}."
                    hints = [
                        " Consider using torch.utils._pytree - "
                        "https://github.com/pytorch/pytorch/blob/main/torch/utils/_pytree.py"
                    ]
                    # also warn on it because most users won't see the graph break message
                    torch._dynamo.utils.warn_once(explanation + "\n" + "\n".join(hints))
                else:
                    explanation = (
                        f"Dynamo does not know how to trace the builtin `{module_name}.{qualname}.` "
                        f"This function is either a Python builtin (e.g. _warnings.warn) "
                        f"or a third-party C/C++ Python extension (perhaps created with pybind)."
                    )
                    hints = [
                        "If it is a Python builtin, please file an issue on GitHub "
                        "so the PyTorch team can add support for it and see the next case for a workaround.",
                        "If it is a third-party C/C++ Python extension, please "
                        "either wrap it into a PyTorch-understood custom operator "
                        "(see https://pytorch.org/tutorials/advanced/custom_ops_landing_page.html "
                        "for more details) or, if it is traceable, use "
                        "`torch.compiler.allow_in_graph`.",
                    ]
                    # also warn on it because most users won't see the graph break message
                    torch._dynamo.utils.warn_once(explanation + "\n" + "\n".join(hints))
            if qualname == "allow_in_graph":
                explanation = (
                    "torch.compiler.allow_in_graph (or torch._dynamo.allow_in_graph) "
                    "was called inside a compiled region. Dynamically annotating functions "
                    "inside a compiled region is not supported."
                )
                hints = [
                    "Apply @torch.compiler.allow_in_graph as a decorator before compilation, "
                    "not inside the compiled function.",
                ]
            if self.reason:
                reason = self.reason
            else:
                from ..trace_rules import get_skip_reason

                reason = get_skip_reason(self.value)
            unimplemented(
                gb_type="Attempted to call function marked as skipped",
                context=f"module: {module_name}, qualname: {qualname}, skip reason: {reason}",
                explanation=explanation,
                hints=hints,
            )

    def reconstruct_pycode(self, codegen):
        if self.source:
            return self.source.reconstruct_pycode(codegen)
        raise NotImplementedError(
            "Python codegen not implemented for sourceless SkipFunctionVariable"
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class _WrappedSkipFunctionMethodDescriptorCommonVariable(ContextWrappedFunctionMixin):
    _cpython_type = types.FunctionType

    _nonvar_fields = {
        "value",
        *VariableTracker._nonvar_fields,
    }

    def _get_copied_attr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker | None:
        if not hasattr(self.value, name):
            return None
        return self.wrapped.tp_getattro_impl(tx, name)

    # functools.wraps copies these attributes, not the function's backing object.
    tp_getset = {
        "__name__": GetSet(
            lambda s, tx: s._get_copied_attr(tx, "__name__"), unmodeled_setter
        ),
        "__qualname__": GetSet(
            lambda s, tx: s._get_copied_attr(tx, "__qualname__"), unmodeled_setter
        ),
    }
    tp_members = {
        "__module__": Member(
            lambda s, tx: s._get_copied_attr(tx, "__module__"), unmodeled_setter
        ),
        "__doc__": Member(
            lambda s, tx: s._get_copied_attr(tx, "__doc__"), unmodeled_setter
        ),
    }

    def __init__(
        self,
        value: object,
        wrapped: VariableTracker,
        context: "ContextWrappingVariable",
        **kwargs: Any,
    ) -> None:
        kwargs.pop("reason", None)
        VariableTracker.__init__(self, **kwargs)
        self.value = value
        self.wrapped = wrapped
        self.context = context

    def get_source(self) -> Source | None:
        wrapped = cast(
            "SkipFunctionVariable | _WrappedSkipFunctionMethodDescriptorCommonVariable",
            self.wrapped,
        )
        return wrapped.get_source()

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        if name == "__wrapped__":
            return self.wrapped
        return super().lookup_instance_dict(tx, name)

    def call_getattr_fallback(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        source = self.get_source()
        if source is not None:
            install_guard(
                source.make_guard(functools.partial(GuardBuilder.HASATTR, attr=name)),
                recompile_hint=(
                    f"Dynamo traced a missing {name!r} attribute on a wrapper "
                    f"around {self.value.__qualname__}. When a context decorator "
                    "such as torch.no_grad() creates a wrapper, it can copy "
                    "attributes from the callable being wrapped. Dynamo checks "
                    "that the callable lacks this attribute because adding it "
                    "could make the next wrapper expose it. This recompiles "
                    "even if the wrapper is never called."
                ),
            )
        msg = f"'{self.python_type_name()}' object has no attribute '{name}'"
        raise_observed_exception(
            AttributeError,
            tx,
            args=[msg],
            kwargs={"name": ConstantVariable.create(name), "obj": self},
        )

    def get_real_python_backed_value(self) -> object:
        return NO_SUCH_SUBOBJ

    def as_python_constant(self) -> Never:
        raise AsPythonConstantNotImplementedError(self)

    def python_type(self) -> type:
        return types.FunctionType

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # Wrapped functions are FunctionType, which inherits object's
        # tp_richcompare; don't pick up SkipFunctionVariable's via the MRO.
        return VariableTracker.tp_richcompare_impl(self, tx, other, op)

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if name == "__dict__":
            unimplemented(
                gb_type="Skipped function wrapper __dict__ access",
                context=f"{self}",
                explanation="Dynamo does not model the copied dictionary of this function wrapper.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return super().tp_getattro_impl(tx, name)


class WrappedMethodDescriptorVariable(
    _WrappedSkipFunctionMethodDescriptorCommonVariable
):
    # Modeled C-call exceptions need bytecode context cleanup even without NGB.
    _always_trace_context = True

    def __init__(
        self,
        wrapped: "MethodDescriptorVariable | WrappedMethodDescriptorVariable",
        context: "ContextWrappingVariable",
        **kwargs: Any,
    ) -> None:
        from .descriptors import MethodDescriptorVariable

        kwargs.pop("value", None)
        value = (
            wrapped.descriptor
            if isinstance(wrapped, MethodDescriptorVariable)
            else wrapped.value
        )
        super().__init__(value, wrapped, context, **kwargs)

    def get_source(self) -> Source | None:
        from .descriptors import MethodDescriptorVariable

        wrapped = cast(
            "MethodDescriptorVariable | WrappedMethodDescriptorVariable", self.wrapped
        )
        if isinstance(wrapped, MethodDescriptorVariable):
            return wrapped.realize().source
        return wrapped.get_source()


class WrappedSkipFunctionVariable(
    _WrappedSkipFunctionMethodDescriptorCommonVariable, SkipFunctionVariable
):
    _nonvar_fields = {
        "reason",
        *_WrappedSkipFunctionMethodDescriptorCommonVariable._nonvar_fields,
    }

    def __init__(
        self,
        wrapped: "SkipFunctionVariable",
        context: "ContextWrappingVariable",
        **kwargs: Any,
    ) -> None:
        kwargs.pop("value", None)
        super().__init__(wrapped.value, wrapped, context, **kwargs)
        self.reason = wrapped.reason

    def _call_function_without_context(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.wrapped.call_function(tx, args, kwargs)


class WrapperUserFunctionVariable(BaseUserFunctionVariable):
    """
    Used to represent a wrapper object that contains the actual callable as an
    attribute. For example, torch.jit.script/trace have the original function at
    their _torchdynamo_inline attribute. Similarly, functions with
    __script_if_tracing_wrapper have the original attr at "__original_fn".

    The VT stands for the wrapper, not the inline target: attributes resolve
    through the wrapper's real type and instance __dict__, as in CPython.
    get_function()/get_code() return the inline target, for Dynamo's own use.
    """

    def __init__(self, wrapper_obj: Any, attr_to_trace: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.wrapper_obj = wrapper_obj
        self.attr_to_trace = attr_to_trace

    def python_type(self) -> type:
        return type(self.wrapper_obj)

    def get_name(self) -> str:
        return self.wrapper_obj.__name__

    def get_qualname(self) -> str:
        # Before 3.11 the base falls back to co_name, since code objects have no
        # co_qualname; the wrapper carries the real qualname either way.
        qualname = getattr(self.wrapper_obj, "__qualname__", None)
        return super().get_qualname() if qualname is None else qualname

    def get_code(self) -> types.CodeType:
        return self.get_function().__code__

    tp_getset = {
        "__dict__": GetSet(
            lambda s, tx: s.get_dict_vt(tx),
            unmodeled_setter,
        ),
    }

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if name == self.attr_to_trace:
            val = getattr(self.wrapper_obj, self.attr_to_trace)
            source = self.source and AttrSource(self.source, name)
            return VariableTracker.build(tx, val, source)
        return super().tp_getattro_impl(tx, name)

    def get_function(self):
        return getattr(self.wrapper_obj, self.attr_to_trace)

    def is_compiler_disabled(self) -> bool:
        return inspect.getattr_static(
            self.get_function(), "_torchdynamo_disable", False
        )

    def is_forbidden(self) -> bool:
        return torch._dynamo.trace_rules.is_forbidden(self.get_function())

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        se_result = self._hasattr_check_side_effects(tx, name)
        if se_result is not None:
            return se_result
        return VariableTracker.build(tx, hasattr(self.wrapper_obj, name))

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        # self.source denotes the wrapper, not the inline target reached via
        # attr_to_trace. Resolve instance-dict attrs (e.g. functools.wraps'
        # __wrapped__) against the wrapper so the built value matches the source;
        # the base impl reflects on get_function() (the inline target), which
        # would pair the inline target's value with the wrapper's source and
        # yield a self-inconsistent guard (issue: swap/getfullargspec repro).
        wrapper_dict = getattr(self.wrapper_obj, "__dict__", None)
        if not wrapper_dict or name not in wrapper_dict:
            return None
        source = self.get_source()
        source = AttrSource(source, name) if source is not None else None
        if source is not None:
            return variables.LazyVariableTracker.create(
                wrapper_dict[name], source, tx=tx
            )
        return VariableTracker.build(tx, wrapper_dict[name])

    def self_args(self) -> list[VariableTracker]:
        return []

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if hasattr(self.wrapper_obj, "cache_info"):
            target_fn = getattr(self.wrapper_obj, self.attr_to_trace, None)
            module_name = getattr(target_fn, "__module__", "") or ""
            is_allowed_lru_cache_wrapper = (
                is_lru_cache_wrapper_trace_without_warning_allowed(self.wrapper_obj)
            )

            if (
                module_name.split(".", maxsplit=1)[0] != "torch"
                and not is_allowed_lru_cache_wrapper
            ):
                frame_summary = tx.frame_summary()
                filename = os.path.basename(frame_summary.filename)
                lineno = frame_summary.lineno
                msg = (
                    "Dynamo detected a call to a `functools.lru_cache`-wrapped "
                    f"function at '{filename}:{lineno}'. Dynamo ignores the "
                    "cache wrapper and directly traces the wrapped function. "
                    "Silent incorrectness is only a *potential* risk, not "
                    "something we have observed. "
                    "Enable TORCH_LOGS=+dynamo for a DEBUG stack trace.\n\n"
                    "This call originates from:\n"
                    f"{''.join(traceback.format_list([frame_summary]))}"
                )

                torch._dynamo.utils.warn_once(msg)

                dynamo_logger = torch._dynamo.utils.logging.getLogger("torch._dynamo")
                if dynamo_logger.isEnabledFor(logging.DEBUG):
                    user_stack = torch._guards.TracingContext.extract_stack()
                    user_stack = get_stack_above_dynamo() + user_stack
                    frame_loc = (user_stack[-1].filename, user_stack[-1].lineno)
                    user_stack_formatted = "".join(traceback.format_list(user_stack))
                    user_stack_trace = f"call to a lru_cache wrapped function at: {frame_loc[0]}:{frame_loc[1]}\n"
                    user_stack_trace += str(user_stack_formatted)
                    dynamo_logger.debug(user_stack_trace)

        all_args = self.self_args() + list(args)
        # Do not resume inside _torchdynamo_inline when the wrapper changes call
        # semantics. Inner torch.compile preserves options such as fullgraph,
        # while ScriptFunction must preserve TorchScript semantics.
        # Skip this for recursive calls to the same compiled function
        # (the wrapper's original callable matches the root frame's code).
        is_inner_torch_compile = (
            self.attr_to_trace == "_torchdynamo_inline"
            and inspect.getattr_static(self.wrapper_obj, "_is_torch_compile", False)
            and getattr(
                inspect.getattr_static(
                    self.wrapper_obj, "_torchdynamo_orig_callable", None
                ),
                "__code__",
                None,
            )
            is not tx.output.root_tx.f_code
        )
        polyfill = (
            polyfills.getattr_and_trace_no_nested_graph_breaks
            if (
                is_inner_torch_compile
                or isinstance(self.wrapper_obj, torch.jit.ScriptFunction)
            )
            else polyfills.getattr_and_trace
        )
        return VariableTracker.build(
            tx,
            polyfill,  # type: ignore[arg-type]
        ).call_function(
            tx,
            [self, VariableTracker.build(tx, self.attr_to_trace), *all_args],
            kwargs,
        )

    def get_real_python_backed_value(self) -> object:
        # This VT stands for the wrapper, which is also what self.source
        # denotes. The inline target is reached via attr_to_trace and is a
        # different object.
        return self.wrapper_obj


class FunctionWrapperVariable(WrapperUserFunctionVariable):
    """A wrapper that is itself a function (torch.compile, script_if_tracing)."""

    _cpython_type = types.FunctionType

    tp_getset = {
        "__name__": GetSet(
            getset_load_or_build(lambda vt: vt.get_name(), "__name__"),
            _set_name,
        ),
        "__qualname__": GetSet(
            getset_load_or_build(lambda vt: vt.get_qualname(), "__qualname__"),
            _set_qualname,
        ),
    }


class LruCacheWrapperVariable(WrapperUserFunctionVariable):
    """functools.lru_cache wrapper: update_wrapper copies the function attrs
    into its instance __dict__, and its type defines no other slot."""

    _cpython_type = functools._lru_cache_wrapper


class WrapperUserMethodVariable(BaseUserFunctionVariable):
    """
    Similar to WrapperUserFunctionVariable, but for methods. Sibling class
    inheriting from BaseUserFunctionVariable so that
    issubclass(WrapperUserMethodVariable, WrapperUserFunctionVariable) is False,
    matching CPython (MethodType is not a FunctionType).
    """

    _cpython_type = types.MethodType

    @staticmethod
    def create(
        fn: WrapperUserFunctionVariable,
        self_obj: VariableTracker,
        *,
        source: Source | None = None,
    ) -> "WrapperUserMethodVariable":
        return WrapperUserMethodVariable(fn, self_obj, source=source)

    def __init__(
        self,
        fn: WrapperUserFunctionVariable,
        self_obj: VariableTracker,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.fn = fn
        self.obj = self_obj

    def python_type(self) -> type:
        return types.MethodType

    def self_args(self) -> list[VariableTracker]:
        return [self.obj]

    def get_name(self) -> str:
        return self.fn.get_name()

    def get_qualname(self) -> str:
        return self.fn.get_qualname()

    def get_code(self) -> types.CodeType:
        return self.fn.get_code()

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        return self.fn.tp_getattro_impl(tx, name)

    def get_function(self):
        return self.fn.get_function()

    def is_compiler_disabled(self) -> bool:
        return self.fn.is_compiler_disabled()

    def is_forbidden(self) -> bool:
        return self.fn.is_forbidden()

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        return self.fn.lookup_instance_dict(tx, name)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.fn.call_function(tx, self.self_args() + list(args), kwargs)

    def get_real_python_backed_value(self) -> object:
        return self.fn.get_real_python_backed_value()


class MethodTypeVariable(VariableTracker):  # noqa: RVT001
    """A method created by an explicit types.MethodType(fn, obj) call, where
    fn can be any callable VT."""

    _cpython_type = types.MethodType

    def __init__(
        self, fn: VariableTracker, obj: VariableTracker, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.fn = fn
        self.obj = obj

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.fn}, {self.obj})"

    def python_type(self) -> type:
        return types.MethodType

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.fn.call_function(tx, [self.obj, *args], kwargs)

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        # Same as UserMethodVariable: method_getattro forwards to __func__.
        from .object_protocol import generic_getattr

        if any(name in t.__dict__ for t in types.MethodType.__mro__):
            return super().tp_getattro_impl(tx, name)
        return generic_getattr(tx, self.fn, name)

    tp_members = {
        "__self__": Member(lambda s, _: s.obj, readonly_setter),
        "__func__": Member(lambda s, _: s.fn, readonly_setter),
    }

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # method_richcompare (Objects/classobject.c): only == and != against
        # another method; functions by PyObject_RichCompareBool, then
        # receivers by identity.
        if op not in ("__eq__", "__ne__"):
            return variables.ConstantVariable.create(NotImplemented)
        if isinstance(other, MethodTypeVariable):
            other_fn, other_self = other.fn, other.obj
        elif isinstance(other, UserMethodVariable):
            other_fn, other_self = other.im_func, other.im_self
        else:
            return variables.ConstantVariable.create(NotImplemented)

        from .object_protocol import generic_richcompare_bool, vt_identity_compare

        same_fn = generic_richcompare_bool(tx, self.fn, other_fn, "__eq__")
        equal = same_fn.as_python_constant()
        if equal:
            same_self = vt_identity_compare(self.obj, other_self)
            if same_self is None:
                unimplemented_undecidable_method_receiver(self, other, op)
            equal = same_self.as_python_constant()
        return variables.ConstantVariable.create(equal if op == "__eq__" else not equal)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("types", "MethodType"))
        codegen(self.fn)
        codegen(self.obj)
        codegen.extend_output(create_call_function(2, False))


def _traceable_collective_remaps() -> dict[Any, Any]:
    # We can't rely on importing from distributed, since it's not always built
    if torch.distributed.is_available():
        from torch.distributed._functional_collectives import (
            traceable_collective_remaps,
        )

        return traceable_collective_remaps
    return {}


def _traceable_collectives_source(
    tx: "InstructionTranslatorBase", fn: Callable[..., Any]
) -> AttrSource:
    if not torch.distributed.is_available():
        raise AssertionError("Illegal invocation.")
    if fn not in _traceable_collective_remaps().values():
        raise AssertionError(f"{fn} is not a traceable collective remap")

    inner_name = fn.__name__
    path_source = tx.import_source("torch.distributed._functional_collectives")
    return AttrSource(path_source, inner_name)


class CollectiveFunctionRewriteVariable(UserFunctionVariable):
    """
    Some of the torch.distributed.* collective APIs are possible to rewrite to 'traceable' collectives.

    This class provides both a way to check if a function is remappable, and perform the remapping.

    In the case that a function is 'remappable' but only for some combinations of call-time arguments,
    we check the args at `call_function` time and fall back to graph-breaking if needed.  This is no worse
    than status-quo as we currently graph-break on all distributed.* collectives.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        replacement_var: UserFunctionVariable,
        **kwargs: Any,
    ) -> None:
        super().__init__(fn, **kwargs)  # type: ignore[arg-type]
        if not isinstance(replacement_var, UserFunctionVariable):
            raise AssertionError(
                f"replacement_var must be a UserFunctionVariable, got {type(replacement_var)}"
            )
        self.replacement_var = replacement_var

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase",
        old_fn: Callable[..., Any],
        source: Source,
        **options: Any,
    ) -> "CollectiveFunctionRewriteVariable":
        from .builder import VariableBuilder

        new_fn, new_source = CollectiveFunctionRewriteVariable.rewrite(tx, old_fn)
        return CollectiveFunctionRewriteVariable(
            old_fn,
            replacement_var=VariableBuilder.create_internal_user_function(
                new_fn, source=new_source, **options
            ),
            source=source,
            **options,
        )

    @staticmethod
    def can_rewrite(variable: Any) -> bool:
        return (
            inspect.isfunction(variable) and variable in _traceable_collective_remaps()
        )

    @staticmethod
    def rewrite(
        tx: "InstructionTranslatorBase", fn: Callable[..., Any]
    ) -> tuple[Any, AttrSource]:
        new_fn = _traceable_collective_remaps()[fn]
        return new_fn, _traceable_collectives_source(tx, new_fn)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # call_function must check any unsupported arguments and graph-break.
        # It's safe to assume args/kwargs from orig_fn map 1:1 to args/kwargs of remapped_fn,
        # since that's the contract for putting a mapping in `traceable_collective_remaps`
        import torch.distributed as dist
        from torch.distributed._functional_collectives import (
            _ASYNC_OP_REMAP_ERROR,
            REDUCE_OP_TO_STR,
        )

        # Merge args into kwargs so positional and keyword args
        # can be processed the same way.
        signature = inspect.signature(self.fn)
        kwargs = dict(signature.bind(*args, **kwargs).arguments)
        args = []

        if "async_op" in kwargs and kwargs["async_op"].as_python_constant():
            unimplemented(
                gb_type="async_op=True for distributed collectives",
                context=f"{self.fn}, {args=}, {kwargs=}",
                explanation=_ASYNC_OP_REMAP_ERROR,
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        if self.fn == dist.batch_isend_irecv:
            if not config.enable_p2p_compilation:
                unimplemented(
                    gb_type="P2P compilation disabled for batch_isend_irecv",
                    context=f"{self.fn}",
                    explanation="P2P compilation is disabled.",
                    hints=[
                        "Set TORCHDYNAMO_ENABLE_P2P_COMPILATION=1 to enable.",
                    ],
                )

            p2p_ops = kwargs["p2p_op_list"]
            if not isinstance(p2p_ops, variables.ListVariable):
                raise torch._dynamo.exc.InternalTorchDynamoError(
                    "`P2POp` used incorrectly"
                )

            ops: list[VariableTracker] = list()
            peers = list()
            tags = list()
            tensors = list()
            group_var: VariableTracker | None = None

            for item in p2p_ops.items:
                if item.python_type() is not dist.P2POp:
                    raise torch._dynamo.exc.InternalTorchDynamoError(
                        "`P2POp` used incorrectly"
                    )

                op_var = item.tp_getattro_impl(tx, "op")
                if op_var.is_python_constant():
                    op = op_var.as_python_constant()
                    if op not in (dist.isend, dist.irecv):
                        raise torch._dynamo.exc.InternalTorchDynamoError(
                            f"unexpected P2POp op {op}"
                        )
                    op_var = variables.ConstantVariable.create(op.__name__)
                elif hasattr(op_var, "get_name"):
                    op_var = variables.ConstantVariable.create(op_var.get_name())
                else:
                    raise torch._dynamo.exc.InternalTorchDynamoError(
                        f"unexpected P2POp op variable {op_var}"
                    )

                ops.append(op_var)
                tensors.append(item.tp_getattro_impl(tx, "tensor"))
                # batch_p2p_ops expects a group-local rank, which is what
                # P2POp.group_peer provides.
                peers.append(item.tp_getattro_impl(tx, "group_peer"))
                tags.append(item.tp_getattro_impl(tx, "tag"))
                if group_var is None:
                    group_var = item.tp_getattro_impl(tx, "group")

            if group_var is None:
                raise AssertionError("group_var must be set from P2POp items")
            new_args: list[VariableTracker] = []
            new_kwargs: dict[str, VariableTracker] = {
                "op_list": variables.ListVariable(ops),
                "peer_list": variables.ListVariable(peers),
                "tag_list": variables.ListVariable(tags),
                "tensors": variables.ListVariable(tensors),
                "group_name": group_var,
            }
            result = self.replacement_var.call_function(tx, new_args, new_kwargs)
            if _fuse_batch_p2p_waits not in tx.output.register_finalizer_fns:
                tx.output.add_graph_finalizer(_fuse_batch_p2p_waits)
            return result

        if self.fn in (dist.isend, dist.irecv):
            if not config.enable_p2p_compilation:
                unimplemented(
                    gb_type="P2P compilation disabled for isend/irecv",
                    context=f"{self.fn}",
                    explanation="P2P compilation is disabled.",
                    hints=[
                        "Set TORCHDYNAMO_ENABLE_P2P_COMPILATION=1 to enable.",
                    ],
                )

            return self.replacement_var.call_function(tx, args, kwargs)

        if self.fn in (
            dist.all_reduce,
            dist.reduce_scatter,
            dist.reduce_scatter_single,
            dist.reduce_scatter_tensor,
            # pyrefly: ignore [deprecated]
            dist._reduce_scatter_base,
        ):
            reduce_op_var = kwargs.get("op")
            reduce_op = (
                reduce_op_var.value  # type: ignore[attr-defined]
                if reduce_op_var is not None
                else signature.parameters["op"].default
            )
            if reduce_op not in REDUCE_OP_TO_STR:
                raise ValueError(f"Unsupported all_reduce op: {reduce_op}")
            kwargs["op"] = VariableTracker.build(tx, REDUCE_OP_TO_STR[reduce_op])
        return self.replacement_var.call_function(tx, args, kwargs)


class CollectionsNamedTupleFunction(UserFunctionVariable):
    def as_python_constant(self) -> Any:
        return self.fn

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        constant_args = check_constant_args(args, kwargs)
        if constant_args:
            try:
                value = self.fn(
                    *[x.as_python_constant() for x in args],
                    **{k: v.as_python_constant() for k, v in kwargs.items()},
                )
            except TypeError as exc:
                raise_observed_exception(
                    type(exc),
                    tx,
                    args=list(exc.args),
                )
            return variables.UserDefinedClassVariable.create_new(value)
        unimplemented(
            gb_type="namedtuple construction",
            context=f"{args=}, {kwargs=}",
            explanation="`torch.compile` only support certain input types for namedtuple",
            hints=[
                *graph_break_hints.SUPPORTABLE,
            ],
        )


class FunctoolsPartialVariable(VariableTracker):
    # partial_type_spec: https://github.com/python/cpython/blob/v3.13.0/Modules/_functoolsmodule.c#L538
    _cpython_type = functools.partial

    _nonvar_fields = {
        "original_cache_hash",
        "flattenable",
        "dict_state_source",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        func: VariableTracker,
        args: list[VariableTracker],
        keywords: dict[str, VariableTracker],
        original_cache_hash: Any = None,
        flattenable: bool = False,
        dict_state_source: Source | None = None,
        native_fields: tuple[
            VariableTracker, list[VariableTracker], dict[str, VariableTracker]
        ]
        | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.func = func
        if not isinstance(args, list):
            raise AssertionError(f"args must be a list, got {type(args)}")
        self.args = args
        if not isinstance(keywords, dict):
            raise AssertionError(f"keywords must be a dict, got {type(keywords)}")
        self.keywords = keywords
        # Store cache_hash from the original partial for SAC context_fn caching
        self.original_cache_hash = original_cache_hash
        # Whether functools.partial(self, ...) unwraps self, as CPython's
        # partial_new does for a partial whose instance dict was never created.
        # Callers opt in only when they know the dict is unset.
        self.flattenable = flattenable
        # For a partial built from a real object, the source of its dict state
        # (None while unset), which flattenable was computed from.
        self.dict_state_source = dict_state_source
        # Public member projections can differ from the fields partial_new merges.
        self.native_fields = native_fields

    def python_type(self) -> type:
        return functools.partial

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("functools", "partial"))
        codegen(self.func)
        if self.args:
            codegen.foreach(self.args)
        if not self.keywords:
            codegen.extend_output(create_call_function(len(self.args) + 1, False))
            return

        codegen.foreach(self.keywords.values())
        keys = tuple(self.keywords.keys())
        codegen.extend_output(
            codegen.create_call_function_kw(len(keys) + len(self.args) + 1, keys, False)
        )

    def get_function(self) -> Any:
        return self.as_python_constant()

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        merged_args = self.args + args
        merged_kwargs = {**self.keywords, **kwargs}
        return self.func.call_function(tx, merged_args, merged_kwargs)

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # partial_descr_get (3.14+): binds like a function, but a None instance
        # also returns the partial itself.
        # https://github.com/python/cpython/blob/v3.14.0/Modules/_functoolsmodule.c
        if obj is None or obj.is_constant_none():
            return self
        return variables.MethodTypeVariable(self, obj)

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        # functools.partial uses slots, so attributes are constant
        if name == "__dict__":
            unimplemented(
                gb_type="functools.partial instance dictionary",
                context="partial.__dict__",
                explanation="Accessing functools.partial.__dict__ can create the instance dictionary, which torch.compile cannot replay.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return VariableTracker.build(tx, hasattr(functools.partial(identity), name))

    # func / args / keywords are read-only members on partial objects.
    # https://github.com/python/cpython/blob/v3.13.0/Modules/_functoolsmodule.c#L295-L299
    def _get_func(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.func

    def _get_args(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        source = self.source and AttrSource(self.source, "args")
        return variables.TupleVariable(self.args, source=source)

    def _get_keywords(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        source = self.source and AttrSource(self.source, "keywords")
        items = {VariableTracker.build(tx, k): v for k, v in self.keywords.items()}
        return variables.ConstDictVariable(items, source=source)

    tp_members = {
        "func": Member(_get_func, readonly_setter),
        "args": Member(_get_args, readonly_setter),
        "keywords": Member(_get_keywords, readonly_setter),
    }

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if name == "__dict__":
            unimplemented(
                gb_type="functools.partial instance dictionary",
                context="partial.__dict__",
                explanation="Accessing functools.partial.__dict__ can create the instance dictionary, which torch.compile cannot replay.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        try:
            return super().tp_getattro_impl(tx, name)
        except NotImplementedError:
            if hasattr(functools.partial(identity), name):
                raise
            raise_observed_exception(AttributeError, tx, args=[name])

    def as_python_constant(self) -> Any:
        return functools.partial(
            self.func.as_python_constant(),
            *[arg.as_python_constant() for arg in self.args],
            **{k: v.as_python_constant() for k, v in self.keywords.items()},
        )

    def guard_as_python_constant(self) -> Any:
        """Similar to as_python_constant(), but add ID_MATCH guards to try to force things to become constants"""
        result = functools.partial(
            self.func.guard_as_python_constant(),
            *[v.guard_as_python_constant() for v in self.args],
            **{k: v.guard_as_python_constant() for k, v in self.keywords.items()},
        )
        # Preserve cache_hash for SAC context_fn caching
        if self.original_cache_hash is not None:
            result.cache_hash = self.original_cache_hash  # type: ignore[missing-attribute]
        return result

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class PolyfilledFunctionVariable(VariableTracker):
    _nonvar_fields = {
        "fn",
        "wrapped_fn",
        "traceable_fn",
        *VariableTracker._nonvar_fields,
    }

    @classmethod
    @functools.cache
    def _get_polyfill_handlers(cls) -> dict[Callable[..., Any], types.FunctionType]:
        return {}

    @classmethod
    def create_with_source(
        cls, value: Any, source: Source
    ) -> "PolyfilledFunctionVariable":
        install_guard(source.make_guard(GuardBuilder.CLOSURE_MATCH))

        return cls(value, source=source)

    def __init__(self, fn: _F, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # pyrefly: ignore[invalid-type-var]
        self.fn: _F = fn

        handler = self._get_polyfill_handlers().get(fn, fn)
        traceable_fn = None
        if not callable(handler):
            raise AssertionError(f"Polyfill handler {handler} is not callable for {fn}")
        for candidate_attr in (
            "__torch_dynamo_polyfill__",  # registered polyfill
            "__python_implementation__",  # self handler from third-party libraries
        ):
            candidate = getattr(handler, candidate_attr, None)
            if candidate:
                if not callable(candidate):
                    raise AssertionError(
                        f"Polyfill candidate {candidate} is not callable"
                    )
                traceable_fn = candidate
                break
        else:
            raise RuntimeError(
                f"Polyfill handler {handler} does not have a traceable function"
            )

        self.wrapped_fn = handler
        # pyrefly: ignore[invalid-type-var]
        self.traceable_fn: _F = traceable_fn

    @property
    def polyfill_fn(self) -> Callable[..., Any]:
        return self.traceable_fn

    def can_constant_fold_through(self) -> bool:
        return getattr(
            self.wrapped_fn, "__torch_dynamo_can_constant_fold_through__", False
        )

    def get_function(self) -> Any:
        return self.as_python_constant()

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.can_constant_fold_through() and check_constant_args(args, kwargs):
            const_args = [x.as_python_constant() for x in args]
            const_kwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
            try:
                # use the original function which is faster than the polyfill
                result = self.fn(*const_args, **const_kwargs)
            except Exception as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
            return VariableTracker.build(tx, result)

        # Special case for sum on tuple/list of ints
        if (
            self.fn is builtins.sum
            and len(args) == 1
            and not kwargs
            and isinstance(args[0], (variables.ListVariable, variables.TupleVariable))
            and all(
                (x.is_python_constant() and isinstance(x.as_python_constant(), int))
                or (isinstance(x, variables.SymNodeVariable) and x.python_type() is int)
                for x in args[0].items
            )
        ):
            return variables.SymNodeVariable.create(
                tx,
                tx.output.create_proxy(
                    "call_function",
                    torch.sym_sum,
                    (tuple(a.as_proxy() for a in args[0].items),),
                    {},
                ),
                sym_num=torch.sym_sum(
                    [
                        (
                            x.as_python_constant()
                            if x.is_python_constant()
                            else x.sym_num  # type: ignore[attr-defined]
                        )
                        for x in args[0].items
                    ]
                ),
            )

        traceable_function_variable = UserFunctionVariable(  # noqa: RVT001
            self.traceable_fn, is_dynamo_polyfill_function=True
        )
        return tx.inline_user_function_return(
            traceable_function_variable,
            list(args),
            dict(kwargs),
        )

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if name == "__call__":
            return self.call_function(tx, args, kwargs)

        method = getattr(self.fn, name, None)
        if not (method or is_function(method)):
            raise_type_error(tx, f"Cannot find callable {name} in {self.fn}")
        source = AttrSource(self.source, name) if self.source else None
        method_variable = VariableTracker.build(tx, method, source=source)
        return method_variable.call_function(tx, args, kwargs)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        from .object_protocol import python_constant_richcompare_impl

        return python_constant_richcompare_impl(self, tx, other, op)

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        try:
            # CPython wrapper_hash
            return hash(self.as_python_constant()), False
        except NotImplementedError:
            return super().tp_hash_impl(tx)

    def as_python_constant(self) -> Any:
        return self.fn

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class SysFunctionVariable(VariableTracker):
    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def python_type(self) -> type:
        return types.BuiltinFunctionType

    def exc_info(self, tx: "InstructionTranslatorBase") -> "variables.TupleVariable":
        if len(tx.exn_vt_stack):
            exn = tx.exn_vt_stack[-1]
            typ = exn.exc_type  # type: ignore[union-attr]
            tb = exn.tp_getattro_impl(tx, "__traceback__")
            items = [VariableTracker.build(tx, typ), exn, tb]
        else:
            items = [
                ConstantVariable.create(None),
                ConstantVariable.create(None),
                ConstantVariable.create(None),
            ]
        return variables.TupleVariable(items)  # type: ignore[arg-type]

    def exception(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.exc_info(tx).items[1]

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.value is sys.exc_info:
            return self.exc_info(tx)

        if self.value is not sys.exception:
            raise AssertionError(f"expected sys.exception, got {self.value}")
        return self.exception(tx)


from torch._higher_order_ops.triton_kernel_wrap import (
    bind_tma_descriptor_factory_call,
    create_tma_experimental_metadata,
    create_tma_stable_metadata,
    get_importable_tma_descriptor_path,
    TMADescriptorMetadata,
    TritonHOPifier,
)


class DynamoTritonHOPifier(TritonHOPifier):
    def raise_unsupported(self, msg: str) -> Never:
        unimplemented(
            gb_type="triton kernel unsupported feature",
            context="",
            explanation=f"Encountered triton kernel unsupported feature: {msg}",
            hints=[],
        )

    def is_callable(self, maybe_callable: object) -> bool:
        # functions and methods are both valid triton grid callables
        return isinstance(
            maybe_callable,
            (NestedUserFunctionVariable, UserFunctionVariable, UserMethodVariable),
        )

    def get_value(self, val: VariableTracker) -> Any:
        return val.value  # type: ignore[attr-defined]

    def check_grid(
        self, grid: "ListVariable | TupleVariable"
    ) -> tuple[torch.fx.proxy.Proxy, ...]:
        from .lists import ListVariable
        from .tuples import TupleVariable

        if isinstance(grid, (ListVariable, TupleVariable)):
            return grid.as_proxy()
        else:
            unimplemented(
                gb_type="unsupported grid type for triton hop check_grid",
                context=f"grid type = {type(grid)}",
                explanation="`torch.compile` only supports list-like grid for check_grid",
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

    def call_grid(
        self, grid: Any, meta: dict[str, Any], tx: "InstructionTranslatorBase"
    ) -> Any:
        meta_var = {VariableTracker.build(tx, k): v for k, v in meta.items()}
        grid = grid.call_function(tx, [meta_var], {})
        return grid

    # We use this function to wrap call_prune_configs
    def call_user_defined_fn(
        self,
        user_fn: Callable[..., Any],
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        tx: Optional["InstructionTranslatorBase"],
        variable: Any,
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        wrapped_user_function = SourcelessBuilder.create(tx, user_fn)  # type: ignore[arg-type]
        result = wrapped_user_function.call_function(tx, args, kwargs)
        return result

    def wrap_user_defined_obj(
        self,
        user_obj: Any,
        tx: Optional["InstructionTranslatorBase"],
        variable: Any,
        name: str,
    ) -> VariableTracker:
        from .builder import VariableBuilder

        if tx is None:
            raise AssertionError("tx must not be None")
        # Route through VariableBuilder.__call__ so already-tracked mutable
        # objects (for example autotuner config lists) are reused instead of
        # being registered for mutation twice in the same trace.
        wrapped_user_obj = VariableBuilder(
            tx, AttrSource(variable.kernel_source, f"{name}")
        )(user_obj)
        return wrapped_user_obj

    def maybe_unpack_configs(
        self, configs: Any, tx: Optional["InstructionTranslatorBase"]
    ) -> list[Any]:
        # unpack the list of configs
        if tx is None:
            raise AssertionError("tx must not be None")
        configs = unpack_iterable(tx, configs)

        # guard_as_python_constant inserts guards for Dynamo to check if the configs object changed.
        configs = [config.guard_as_python_constant() for config in configs]

        return configs

    def maybe_unpack_heuristic_result(self, result: VariableTracker) -> Any:
        if not result.is_python_constant():
            self.raise_unsupported(
                "@triton.heuristics must return constant values because configs can only contain constant values."
            )

        return result.guard_as_python_constant()

    # We need to override call_getitem here so that we can add the source in the case
    # where we call the triton kernel with a grid
    def call_getitem(  # type: ignore[override]
        self,
        variable: "TritonKernelVariable",
        args: Sequence[Any],
    ) -> "TritonKernelVariable":
        # __getitem__ should only be called if we don't already have a grid
        # Only grid needs to be passed
        if variable.grid is not None or len(args) != 1:
            self.raise_unsupported(
                "Triton kernels should be called with only a single grid"
            )
        return type(variable)(
            kernel=variable.kernel,
            kernel_idx=variable.kernel_idx,
            grid=args[0],
            kernel_source=variable.kernel_source,
        )

    def call_HOP(
        self,
        variable: "TritonKernelVariable",
        grids: Any,
        combined_args: dict[str, Any],
        launch_kwargs: tuple[str, ...],
        kernel_arg_names: set[str],
        tx: "InstructionTranslatorBase",
    ) -> ConstantVariable | None:
        from .dicts import ConstDictVariable

        # as we can only pass tensors as non-const args in fx graph,
        # here we replace TMA descriptors
        # (TMADescriptorExperimentalVariable and TMADescriptorStableVariable
        # instances) with the underlying tensors, while moving the
        # TMA descriptor-related metadata to a separate argument,
        # so that we can reconstruct the TMA descriptors downstream
        tma_descriptor_metadata: TMADescriptorMetadata = {}
        for k in list(combined_args.keys()):
            v = combined_args[k]
            if isinstance(
                v, (TMADescriptorExperimentalVariable, TMADescriptorStableVariable)
            ):
                tma_descriptor_metadata[k] = v.to_metadata()
                combined_args[k] = v.get_tensor()

        combined_args_vt = {
            VariableTracker.build(tx, k): v for k, v in combined_args.items()
        }

        from torch._higher_order_ops.triton_kernel_wrap import (
            kernel_side_table,
            triton_kernel_wrapper_mutation,
        )

        # Combine args and kwargs and pass as a dict so that if user defined triton
        # kernel uses variables as 'grid' or 'kernel', it does not conflict with
        # parameters of the wrapper function
        constant_args = {
            k: v.as_python_constant()
            for k, v in combined_args.items()
            if isinstance(v, VariableTracker) and v.is_python_constant()
        }
        non_constant_args = {
            k: v
            for k, v in combined_args_vt.items()
            if not (isinstance(v, VariableTracker) and v.is_python_constant())
        }
        # launch_kwargs records the names passed as kwargs at the Triton launch
        # site. A non-kernel launch kwarg can only be a compiler option, so it
        # must be a Python constant before entering the graph. Kernel launch
        # kwargs may also be compiler options, but that target-specific check
        # happens in Inductor after the triton backend is determined and
        # backend.parse_options() is called.
        non_const_options: list[str] = []
        for k in launch_kwargs:
            if k in kernel_arg_names:
                continue
            v = combined_args[k]
            if not (isinstance(v, VariableTracker) and v.is_python_constant()):
                non_const_options.append(k)
        if non_const_options:
            self.raise_unsupported(
                "Triton backend options must be Python constants: "
                f"{sorted(non_const_options)!r}."
            )

        for v in non_constant_args.values():
            v = v.realize()
            if not (v.is_tensor() or v.is_symnode_like()):
                self.raise_unsupported(
                    f"Unexpected argument type for a Triton kernel: {repr(v)}."
                )

        constant_args_idx = kernel_side_table.add_constant_args(constant_args)
        meta = ConstDictVariable(non_constant_args)
        tx.output.create_proxy(
            "call_function",
            triton_kernel_wrapper_mutation,
            (),
            {
                "kernel_idx": variable.kernel_idx,
                "constant_args_idx": constant_args_idx,
                "grid": grids,
                "tma_descriptor_metadata": tma_descriptor_metadata,
                "kwargs": meta.as_proxy(),
                "launch_kwargs": launch_kwargs,
            },
        )

        return VariableTracker.build(
            tx,
            None,
        )


dynamo_triton_hopifier_singleton = DynamoTritonHOPifier()


class TritonKernelVariable(VariableTracker):
    grid: "TritonGridType"
    kernel: "TritonKernelType"
    kernel_idx: int | None
    kernel_source: Source | None

    def __init__(
        self, kernel: Any, kernel_idx: int | None, grid: Any, **kwargs: Any
    ) -> None:
        self.kernel_source = kwargs.pop("kernel_source", kwargs.get("source"))
        super().__init__(**kwargs)
        dynamo_triton_hopifier_singleton.init_variable(self, kernel, kernel_idx, grid)

    def python_type(self) -> type:
        return type(self.kernel)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return dynamo_triton_hopifier_singleton.call_triton_kernel(  # type: ignore[return-value]
            self, args, kwargs, tx
        )

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # Triton kernel[grid] — triton-specific, not a CPython slot.
        return dynamo_triton_hopifier_singleton.call_getitem(self, [key])

    def run(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return dynamo_triton_hopifier_singleton.call_run(self, args, kwargs, tx)  # type: ignore[return-value]

    def specialize_symbolic(self, arg: Any) -> Any:
        from .constant import ConstantVariable
        from .tensor import SymNodeVariable

        # See [Note: Specialize tl.constexpr args in user-defined triton kernels]
        if isinstance(arg, SymNodeVariable):
            return ConstantVariable.create(arg.evaluate_expr())
        return arg

    tp_methods = {"run": Method(run)}


class TMADescriptorExperimentalVariable(VariableTracker):
    def __init__(
        self,
        data_ptr: "variables.DataPtrVariable",
        dims: list[VariableTracker],
        block_dims: list[VariableTracker],
        element_size: VariableTracker,
        **kwargs: Any,
    ) -> None:
        if not isinstance(data_ptr, variables.DataPtrVariable):
            raise AssertionError(
                f"data_ptr must be a DataPtrVariable, got {type(data_ptr)}"
            )
        super().__init__(**kwargs)
        self.data_ptr = data_ptr
        self.dims = dims
        self.block_dims = block_dims
        self.element_size = element_size

    def to_metadata(self) -> Any:
        return create_tma_experimental_metadata(
            [dim.as_proxy() for dim in self.dims],
            [dim.as_proxy() for dim in self.block_dims],
            self.element_size.as_proxy(),
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(
                "triton.tools.experimental_descriptor",
                f"create_{len(self.dims)}d_tma_descriptor",
            )
        )
        self.data_ptr.reconstruct(codegen)
        args = [*self.dims, *self.block_dims, self.element_size]
        codegen.foreach(args)
        codegen.call_function(len(args) + 1, False)

    def get_tensor(self) -> VariableTracker:
        return self.data_ptr.from_tensor


class TMADescriptorStableVariable(VariableTracker):
    def __init__(
        self,
        tensor: "TensorVariable",
        block_shape: "ListVariable",
        descriptor_module: str,
        descriptor_class: str,
        **kwargs: Any,
    ) -> None:
        if not tensor.is_tensor():
            raise AssertionError("tensor argument must be a tensor")
        super().__init__(**kwargs)
        self.tensor = tensor
        self.block_shape = block_shape
        self.descriptor_module = descriptor_module
        self.descriptor_class = descriptor_class

    def to_metadata(self) -> Any:
        return create_tma_stable_metadata(
            self.block_shape.as_proxy(),
            self.descriptor_module,
            self.descriptor_class,
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.load_import_from(
            self.descriptor_module,
            self.descriptor_class,
        )
        codegen.load_method("from_tensor")
        codegen(self.tensor)
        codegen(self.block_shape)
        codegen.call_method(2)

    def get_tensor(self) -> Any:
        return self.tensor


class CreateTMADescriptorExperimentalVariable(VariableTracker):
    def __init__(
        self,
        rank: int,
        **kwargs: Any,
    ) -> None:
        if rank not in (1, 2):
            raise AssertionError(f"rank must be 1 or 2, got {rank}")
        super().__init__(**kwargs)
        self.rank = rank

    def python_type(self) -> type:
        return types.FunctionType

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        ptr = kwargs["ptr"] if "ptr" in kwargs else args[0]

        if not isinstance(ptr, variables.DataPtrVariable):
            unimplemented(
                gb_type="invalid ptr argument for create_tma_descriptor",
                context=f"args = {args}, kwargs = {kwargs}",
                explanation=f"Expected `ptr` argument of `create_{self.rank}d_tma_descriptor`"
                "to be from a `.data_ptr()` call, represented internally by `DataPtrVariable`",
                hints=[
                    "`torch.compile` may fail to internally represent result of `.data_ptr()` "
                    "with `DataPtrVariable` due to a graph break between the `.data_ptr()` call and "
                    f"`create_{self.rank}d_tma_descriptor`. Please ensure there were no graph breaks "
                    "between these two calls.",
                ],
            )

        if self.rank == 1:
            if len(args) + len(kwargs) != 4:
                raise_type_error(
                    tx,
                    f"TMA metadata rank=1 requires exactly 4 arguments, got {len(args) + len(kwargs)}",
                )
            dims = [
                kwargs["dim"] if "dim" in kwargs else args[1],
            ]
            block_dims = [
                kwargs["block_dim"] if "block_dim" in kwargs else args[2],
            ]
        else:
            if len(args) + len(kwargs) != 6:
                raise_type_error(
                    tx,
                    f"TMA metadata rank=2 requires exactly 6 arguments, got {len(args) + len(kwargs)}",
                )
            dims = [
                kwargs["dim1"] if "dim1" in kwargs else args[1],
                kwargs["dim0"] if "dim0" in kwargs else args[2],
            ]
            block_dims = [
                kwargs["block_dim1"] if "block_dim1" in kwargs else args[3],
                kwargs["block_dim0"] if "block_dim0" in kwargs else args[4],
            ]
        element_size = kwargs["element_size"] if "element_size" in kwargs else args[-1]

        # to make pyrefy happy
        if not isinstance(ptr, variables.DataPtrVariable):
            raise AssertionError(f"ptr must be a DataPtrVariable, got {type(ptr)}")

        return TMADescriptorExperimentalVariable(  # noqa: RVT001
            data_ptr=ptr,
            dims=dims,
            block_dims=block_dims,
            element_size=element_size,
        )


def _get_tma_descriptor_import_path(
    tx: "InstructionTranslatorBase",
    descriptor_type: type[Any],
    factory: Callable[..., Any],
) -> tuple[str, str]:
    descriptor_module = descriptor_type.__module__
    descriptor_class = descriptor_type.__name__
    descriptor_path = f"{descriptor_module}.{descriptor_class}"

    if get_importable_tma_descriptor_path(descriptor_type) is None:
        unimplemented(
            gb_type="TMA descriptor class is not importable",
            context=f"descriptor_type={descriptor_type!r}, path={descriptor_path}",
            explanation=(
                f"Triton tensor descriptor class {descriptor_type.__qualname__} must "
                f"be importable as {descriptor_path} so compiled code can reconstruct it."
            ),
            hints=[
                "Define the descriptor class at module scope and export it under its class name."
            ],
        )

    descriptor_source = AttrSource(
        tx.import_source(descriptor_module), descriptor_class
    )
    # The class may already be tracked under another source, so build can reuse it.
    install_guard(descriptor_source.make_guard(GuardBuilder.ID_MATCH))
    VariableTracker.build(tx, descriptor_type, descriptor_source).realize()

    reconstruction_factory = descriptor_type.from_tensor
    reconstruction_function = getattr(
        reconstruction_factory, "__func__", reconstruction_factory
    )
    captured_function = getattr(factory, "__func__", factory)
    reconstruction_owner = getattr(reconstruction_factory, "__self__", None)
    captured_owner = getattr(factory, "__self__", None)
    if (
        reconstruction_function is not captured_function
        or reconstruction_owner is not captured_owner
    ):
        unimplemented(
            gb_type="TMA descriptor reconstruction factory mismatch",
            context=f"descriptor_type={descriptor_type!r}, factory={factory!r}",
            explanation=(
                "The captured TMA descriptor factory no longer matches the class's "
                "from_tensor attribute used to reconstruct compiled descriptors."
            ),
            hints=["Use the descriptor class's current from_tensor factory."],
        )

    factory_source = AttrSource(descriptor_source, "from_tensor")
    if isinstance(factory, types.MethodType):
        install_guard(
            AttrSource(factory_source, "__self__").make_guard(GuardBuilder.ID_MATCH)
        )
        factory_source = AttrSource(factory_source, "__func__")
    install_guard(factory_source.make_guard(GuardBuilder.FUNCTION_MATCH))
    install_guard(factory_source.make_guard(GuardBuilder.CLOSURE_MATCH))
    return descriptor_module, descriptor_class


class CreateTMADescriptorStableVariable(VariableTracker):
    def __init__(
        self,
        descriptor_type: type[Any],
        factory: Callable[..., Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor_type = descriptor_type
        self.factory = factory

    def python_type(self) -> type:
        return type(self.factory)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        bound_call = bind_tma_descriptor_factory_call(self.factory, args, kwargs)
        if bound_call is None:
            unimplemented(
                gb_type="Unsupported TMA descriptor factory call",
                context="from_tensor() arguments must match its signature and defaults",
                explanation=(
                    "Dynamo supports stable TMA descriptor factories with tensor and "
                    "block_shape, plus optional scalar arguments equal to their defaults."
                ),
                hints=[
                    "Call from_tensor(tensor, block_shape) or pass only default values "
                    "for optional arguments."
                ],
            )

        tensor, block_shape, supplied_options = bound_call
        descriptor_module, descriptor_class = _get_tma_descriptor_import_path(
            tx, self.descriptor_type, self.factory
        )
        factory_source = AttrSource(
            AttrSource(tx.import_source(descriptor_module), descriptor_class),
            "from_tensor",
        )
        if isinstance(self.factory, types.MethodType):
            factory_source = AttrSource(factory_source, "__func__")
        if any(default_index is not None for _, default_index in supplied_options):
            install_guard(
                AttrSource(factory_source, "__defaults__").make_guard(
                    GuardBuilder.SEQUENCE_LENGTH
                )
            )
        for name, default_index in supplied_options:
            if default_index is None:
                default_source = DefaultsSource(factory_source, name, is_kw=True)
            else:
                default_source = DefaultsSource(factory_source, default_index)
            install_guard(
                default_source.make_guard(GuardBuilder.CONSTANT_MATCH),
                recompile_hint=(
                    f"Dynamo traced {descriptor_module}.{descriptor_class}.from_tensor "
                    f"with {name!r} equal to its default. The compiled descriptor is "
                    "reconstructed by calling from_tensor with only the tensor and "
                    "block shape, so that default must stay the same. Changing it  "
                    f"recompiles even when this call explicitly supplies {name!r}."
                ),
            )
        return TMADescriptorStableVariable(  # noqa: RVT001
            tensor=cast("TensorVariable", tensor),
            block_shape=cast("ListVariable", block_shape),
            descriptor_module=descriptor_module,
            descriptor_class=descriptor_class,
        )


class PyTreeGetNodeTypeFunctionVariable(UserFunctionVariable):
    """
    `torch.utils._pytree._get_node_type` function is very hot function. We want to special case it to reduce Dynamo tracing time.

    def _get_node_type(tree: Any) -> Any:
        node_type = type(tree)
        # All namedtuple types are implicitly registered as pytree nodes.
        # XXX: Other parts of the codebase expect namedtuple types always return
        #      `namedtuple` instead of the actual namedtuple type. Even if the type
        #      is explicitly registered.
        if is_namedtuple_class(node_type):
            return collections.namedtuple
        return node_type
    """

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if len(args) != 1:
            raise_type_error(
                tx, f"pytree_get_node_type requires exactly 1 argument, got {len(args)}"
            )
        type_source = None
        if arg_source := args[0].source:
            install_guard(
                arg_source.make_guard(GuardBuilder.TYPE_MATCH),
                recompile_hint=(
                    f"Dynamo resolved the type of {strip_local_scope(arg_source.name)!r} "
                    "while tracing torch.utils._pytree._get_node_type. The traced "
                    "code may depend on that type, so changing it requires "
                    "recompilation."
                ),
            )
            type_source = TypeSource(arg_source)
        python_type = args[0].python_type()
        if is_namedtuple_class(python_type):
            collections_source = ImportSource("collections")
            install_guard(collections_source.make_guard(GuardBuilder.ID_MATCH))
            type_source = AttrSource(collections_source, "namedtuple")
            return VariableTracker.build(
                tx, vars(collections)["namedtuple"], type_source
            )
        return VariableTracker.build(tx, python_type, source=type_source)


class PyTreeTreeIsLeafFunctionVariable(UserFunctionVariable):
    """
    `torch.utils._pytree.tree_is_leaf` function is a hot function. We want to special case it to reduce Dynamo tracing time.

    def tree_is_leaf(
        tree: PyTree,
        is_leaf: Callable[[PyTree], bool] | None = None,
    ) -> bool:
        if is_leaf is not None and is_leaf(tree):
            return True
        node_type = type(tree)
        if node_type in SUPPORTED_NODES:
            return False
        return not (issubclass(node_type, tuple) and is_namedtuple_class(node_type))

    When is_leaf is None (the common case), we can optimize by not tracing into the function.
    When is_leaf is not None, we fall back to regular tracing since it requires executing user code.
    """

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # tree_is_leaf(tree, is_leaf=None)
        if len(args) < 1 or len(args) > 2:
            raise_type_error(
                tx, f"tree_is_leaf requires 1 or 2 arguments, got {len(args)}"
            )

        # Check if is_leaf parameter is provided
        is_leaf = kwargs.get("is_leaf", ConstantVariable.create(None))
        if len(args) == 2:
            is_leaf = args[1]

        if not is_leaf.is_constant_none():
            return super().call_function(tx, args, kwargs)

        # Optimize the case where is_leaf is None. The result is the same as
        # _get_node_type(tree) not in SUPPORTED_NODES
        tree = args[0]
        from .builder import SourcelessBuilder

        node_type_var = SourcelessBuilder.create_internal_pytree_get_node_type()
        node_type_var = node_type_var.call_function(tx, [tree], {})

        # If the SUPPORTED_NODES was seen earlier and mutated, there would be a
        # source and that will give us the mutated SUPPORTED_NODES.
        # get_pytree_SUPPORTED_NODES_source is cached, so install its
        # ImportSource("torch") ID_MATCH guard here.
        install_guard(ImportSource("torch").make_guard(GuardBuilder.ID_MATCH))
        supported_nodes_var = VariableTracker.build(
            tx,
            torch.utils._pytree.SUPPORTED_NODES,
            source=get_pytree_SUPPORTED_NODES_source(),
        )
        out = supported_nodes_var.call_method(tx, "__contains__", [node_type_var], {})
        return VariableTracker.build(tx, not out.value)


class SparseTensorCreationSkipVariable(SkipFunctionVariable):
    """
    Skip variable for sparse tensor factory functions with clear messaging regarding lack of support.
    """

    def __init__(self, value: object, **kwargs: Any) -> None:
        reason = "sparse tensor creation is not supported in torch.compile"
        super().__init__(value, reason=reason, **kwargs)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .. import graph_break_hints

        fn_name = getattr(self.value, "__name__", str(self.value))
        unimplemented(
            gb_type="Sparse tensor creation not supported",
            context=f"function: {fn_name}",
            explanation=(
                f"torch.compile does not support sparse tensor creation functions like {fn_name}. "
                "Sparse tensors require specialized handling that is not yet implemented in the compiler."
            ),
            hints=[*graph_break_hints.SPARSE_TENSOR],
        )


def emit_noargs_leaf_function_to_graph(
    tx: "InstructionTranslatorBase",
    real_impl: Callable[[], None],
    name: str,
) -> None:
    """Emit an invoke_leaf_function node for a side-effectful function with no
    tensor inputs or outputs.

    The function is captured as a closure inside _LeafCallable objects and
    registered as a static attribute on the graph module.  Because
    invoke_leaf_function is registered as EffectType.ORDERED, effect tokens
    prevent DCE and maintain execution ordering relative to other ops.

    Use this when Dynamo needs to preserve a pure-side-effect call (like
    setting global runtime state) in the compiled graph so that it replays
    at the correct position at runtime.
    """
    import torch.utils._pytree as pytree
    from torch._higher_order_ops.invoke_leaf_function import (
        _LeafCallable,
        invoke_leaf_function,
        make_leaf_function_wrappers,
    )

    def fake_impl():
        return None

    captured_out_spec: list[pytree.TreeSpec | None] = [None]
    wrapped_real, wrapped_fake = make_leaf_function_wrappers(
        real_impl, fake_impl, captured_out_spec
    )

    real_callable = _LeafCallable(wrapped_real)
    fake_callable = _LeafCallable(wrapped_fake)
    input_spec = pytree.tree_flatten(((), {}))[1]

    def make_proxy(attr_name: str, val: Any) -> Any:
        proxy = tx.output.register_static_attr_and_return_proxy(attr_name, val)
        proxy.node.type = type(val)
        return proxy

    invoke_args = (
        make_proxy(f"{name}_real_fn", real_callable),
        make_proxy(f"{name}_fake_fn", fake_callable),
        make_proxy(f"{name}_input_spec", input_spec),
        "",  # mutated_flat_indices
    )
    tx.output.create_proxy("call_function", invoke_leaf_function, invoke_args, {})


class TritonSetAllocatorVariable(VariableTracker):
    """Trace triton.set_allocator as an invoke_leaf_function node in the
    graph so that it executes at the right point at runtime, ordered by
    effect tokens."""

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def python_type(self) -> type:
        return type(self.value)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if len(args) != 1:
            raise AssertionError(f"expected exactly 1 arg, got {len(args)}")
        if kwargs:
            raise AssertionError("unexpected kwargs")
        alloc_fn = args[0].as_python_constant()

        # Emit an invoke_leaf_function node so it runs at runtime.
        # The builder only produces this VT for triton.set_allocator itself.
        set_allocator = cast(Callable[..., Any], self.value)

        def real_impl():
            set_allocator(alloc_fn)
            return None

        emit_noargs_leaf_function_to_graph(tx, real_impl, "set_alloc")

        return ConstantVariable.create(None)
