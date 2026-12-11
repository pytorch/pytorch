"""
Trace-time guard checks for reusing a traced subgraph.

Each ``GuardBuilder`` guard method (``torch/_dynamo/guards.py``) carries a
``GuardCheckSpec``, attached by ``register_guard_check_spec``,
``skip_guard_check_spec`` or ``unsupported_guard_check_spec``, that
``invoke_subgraph`` evaluates mid-trace against a new value. The ``extract_*`` /
``check_*`` pairs are the metadata capture and comparison those specs use.
"""

from __future__ import annotations

import collections
import functools
import types
from copy import deepcopy
from typing import Any, cast, NamedTuple, TYPE_CHECKING

import torch
from torch._library.opaque_object import get_opaque_obj_info
from torch.utils import _pytree as pytree

from . import exc


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._guards import Guard, Source
    from torch.utils._python_dispatch import TraceableWrapperSubclass

    GuardCheckGetMetadataFn = Callable[[Guard, Any], Any]
    GuardCheckEvalFn = Callable[[Any, Any], bool]


class GuardCheckSpec(NamedTuple):
    """Lightweight guard evaluation for subgraph reuse during tracing.

    WHY IS THIS NEEDED?
    Normal guards are collected during tracing, installed via GuardBuilder, and
    evaluated in C++ at runtime. GuardCheckSpec serves a different purpose: we
    want to evaluate a guard *during tracing* to check whether a previously
    traced partial subgraph can be reused. The guard is collected during the
    first trace of subgraph and then evaluated with a new source value before we
    begin tracing the second subgraph.

    Existing C++ guards don't satisfy this need because they're designed for
    runtime evaluation, not mid-trace comparisons with different source values.

    NB - This separate spec table *increases maintenance burden*, but each
    handler is small and the number of guard types is finite, so it's tractable.

    get_metadata_fn: (guard, value) -> metadata  — captures the minimum
        information from the guarded value at build time.
    eval_fn: (value, metadata) -> bool  — re-evaluates the guard at lookup
        time using a fresh value and the previously saved metadata.
    get_extra_sources_fn: optional ordered dependencies. Both functions receive the
        tuple (originating value, *dependency values) for a relational check.
    """

    get_metadata_fn: GuardCheckGetMetadataFn
    eval_fn: GuardCheckEvalFn
    # Relational checks receive (originating value, *dependency values).
    get_extra_sources_fn: Callable[[Guard], tuple[Source, ...]] | None = None


SKIP_GUARD = object()


# Used by TENSOR_MATCH guard check spec
def extract_tensor_metadata(t: torch.Tensor) -> tuple[Any, ...]:
    return (t.shape, t.stride(), t.dtype, t.device, t.requires_grad)


def _subclass_metadata_contains_tensor(metadata: Any) -> bool:
    if isinstance(metadata, torch.Tensor):
        return True

    node_type = pytree._get_node_type(metadata)
    if node_type not in pytree.SUPPORTED_NODES:
        return False

    if isinstance(metadata, collections.abc.Mapping):
        for key in metadata:
            if _subclass_metadata_contains_tensor(key):
                return True

    children, _ = pytree.SUPPORTED_NODES[node_type].flatten_fn(metadata)
    for child in children:
        if _subclass_metadata_contains_tensor(child):
            return True
    return False


def _validate_default_subclass_metadata_guard(metadata: Any, cls: type[Any]) -> None:
    if not _subclass_metadata_contains_tensor(metadata):
        return

    raise exc.InternalTorchDynamoError(
        f"Tensor subclass {cls.__module__}.{cls.__qualname__} returned Tensor "
        "metadata from __tensor_flatten__() but does not define "
        "__metadata_guard__. Dynamo's default tensor subclass metadata guard "
        "uses Python equality, which is not valid for Tensor metadata. Move "
        "tensor values to the inner tensor names returned by "
        "__tensor_flatten__(), or define a classmethod __metadata_guard__"
        "(original_metadata, current_metadata) to compare tensor metadata "
        "explicitly."
    )


# Used by TENSOR_SUBCLASS_METADATA_MATCH guard check spec.
# Unlike check_dtensor_spec below, this pair is only reached at trace time:
# TENSOR_SUBCLASS_METADATA_MATCH has its own inlined metadata_checker closure
# for the C++ path, so narrowing with a typing.cast is free here.
def extract_subclass_metadata(guard: Any, value: object) -> tuple[Any, ...]:
    cls = type(value)
    has_custom_guard = hasattr(value, "__metadata_guard__")
    metadata = cast("TraceableWrapperSubclass", value).__tensor_flatten__()[1]
    if not has_custom_guard:
        _validate_default_subclass_metadata_guard(metadata, cls)
    metadata = deepcopy(metadata)
    return (metadata, cls, has_custom_guard)


# Used by TENSOR_SUBCLASS_METADATA_MATCH guard check spec
def check_subclass_metadata(value: object, metadata: tuple[Any, ...]) -> bool:
    saved_metadata, cls, has_custom_guard = metadata
    subclass_metadata = cast("TraceableWrapperSubclass", value).__tensor_flatten__()[1]
    if has_custom_guard:
        return cls.__metadata_guard__(saved_metadata, subclass_metadata)
    return subclass_metadata == saved_metadata


# Used by DTENSOR_SPEC_MATCH guard check spec
def extract_dtensor_spec(guard: Any, value: object) -> Any:
    return deepcopy(value)


# Used by DTENSOR_SPEC_MATCH guard check spec
def check_dtensor_spec(value: object, metadata: Any) -> bool:
    # DTENSOR_SPEC_MATCH's lambda guard calls this on every guard evaluation,
    # so narrow with a suppression rather than a typing.cast, which would be a
    # real call on the check path.
    # pyrefly: ignore[missing-attribute]
    return value._check_equals(metadata, skip_shapes=True)


# Used by OPAQUE_OBJ_GUARD_FN_MATCH guard check spec
def extract_opaque_obj(guard: Any, value: object) -> Any:
    opaque_info = get_opaque_obj_info(type(value))
    if not opaque_info or not opaque_info.guard_fn:
        return None
    return deepcopy(opaque_info.guard_fn(value))


# Used by OPAQUE_OBJ_GUARD_FN_MATCH guard check spec
def check_opaque_obj(value: object, metadata: Any) -> bool:
    if metadata is None:
        return True
    opaque_info = get_opaque_obj_info(type(value))
    if not opaque_info or not opaque_info.guard_fn:
        return metadata is None
    return opaque_info.guard_fn(value) == metadata


# Used by CLOSURE_MATCH guard check spec
def extract_closure(guard: Any, value: object) -> Any:
    if type(value) is types.FunctionType and hasattr(value, "__code__"):
        return value.__code__
    return id(value)


# Used by CLOSURE_MATCH guard check spec
def check_closure(value: object, metadata: Any) -> bool:
    if type(value) is types.FunctionType and hasattr(value, "__code__"):
        return value.__code__ is metadata
    return id(value) == metadata


def _constant_subclass_converter(value: object) -> Callable[[Any], Any]:
    """Return the converter used for a constant subclass value guard."""
    from .variables.user_defined import _CONSTANT_BASE_TYPES

    for t in _CONSTANT_BASE_TYPES:
        if isinstance(value, t):
            # PyLong stores the value independently of an overridden __int__.
            return int.__int__ if t is int else t
    raise TypeError(f"Not a constant subclass: {type(value)}")


def _guard_create_fn_keyword(guard: Guard, name: str) -> Any:
    """Read a keyword bound into a guard's create_fn functools.partial."""
    create_fn = guard.create_fn
    if not isinstance(create_fn, functools.partial):
        raise TypeError(f"Guard create_fn is not a functools.partial: {create_fn}")
    return create_fn.keywords[name]


def register_guard_check_spec(
    get_metadata_fn: GuardCheckGetMetadataFn,
    eval_fn: GuardCheckEvalFn,
    *,
    get_extra_sources_fn: Callable[[Guard], tuple[Source, ...]] | None = None,
):
    """Attach a GuardCheckSpec to a guard method for auto-dispatch."""
    handler = GuardCheckSpec(
        get_metadata_fn=get_metadata_fn,
        eval_fn=eval_fn,
        get_extra_sources_fn=get_extra_sources_fn,
    )

    def decorator(fn):
        fn.guard_check_spec = handler
        return fn

    return decorator


def skip_guard_check_spec(fn):
    """Mark a guard method as skipped during auto-cache dispatch."""
    fn.guard_check_spec = SKIP_GUARD
    return fn


class UnsupportedGuardCheckSpec:
    """Sentinel for guards with no check spec yet.

    Raises NotImplementedError if get_metadata_fn/eval_fn are accidentally called.
    """

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def get_metadata_fn(self):
        raise NotImplementedError(f"Guard check spec not implemented for {self._name}")

    @property
    def eval_fn(self):
        raise NotImplementedError(f"Guard check spec not implemented for {self._name}")


def unsupported_guard_check_spec(fn):
    """Mark a guard method as unsupported for auto-cache dispatch."""
    fn.guard_check_spec = UnsupportedGuardCheckSpec(fn.__name__)
    return fn
