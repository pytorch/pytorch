"""
Telling a guard source that no longer exists apart from one whose lookup broke.

``recompilation_reason_for_no_tensor_aliasing_guard`` (``torch/_dynamo/_recompile_reasons.py``)
re-evaluates each aliasing guard's source to explain a recompile; it passes
``_raise_if_unavailable_guard_source`` as the ``on_error`` hook, which raises
``_GuardSourceLookupError`` only when the error means the source path is gone
(a missing key, attribute or index), so the explanation can name that source and
move on to the others.
"""

import collections
import inspect
from typing import Any

from torch._guards import Source

from .source import (
    AttrSource,
    ConstDictKeySource,
    ConstDictValueSource,
    DefaultsSource,
    DictGetItemSource,
    DictSubclassGetItemSource,
    GetItemSource,
    GlobalSource,
    ListGetItemSource,
    LocalSource,
    NonSerializableSetGetItemSource,
    TupleIteratorGetItemSource,
    TupleStorageItemSource,
)


_MISSING_SOURCE_MEMBER = object()
_BUILTIN_GETITEM_METHODS = (
    bytearray.__getitem__,
    bytes.__getitem__,
    collections.deque.__getitem__,
    collections.OrderedDict.__getitem__,
    dict.__getitem__,
    list.__getitem__,
    range.__getitem__,
    str.__getitem__,
    tuple.__getitem__,
)
_TUPLE_ITERATOR_TYPE = type(iter(()))


class _GuardSourceLookupError(Exception):
    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


def _has_builtin_getitem(value: Any) -> bool:
    getitem = inspect.getattr_static(type(value), "__getitem__", None)
    if not any(getitem is method for method in _BUILTIN_GETITEM_METHODS):
        return False
    return not (
        isinstance(value, dict)
        and inspect.getattr_static(type(value), "__missing__", None) is not None
    )


def _is_unavailable_getitem_error(value: Any, error: Exception) -> bool:
    return isinstance(error, (LookupError, TypeError)) and (
        _has_builtin_getitem(value)
        or (
            isinstance(error, TypeError)
            and inspect.getattr_static(type(value), "__getitem__", None) is None
        )
    )


def _is_statically_missing_attribute(value: Any, member: str) -> bool:
    return (
        inspect.getattr_static(value, member, _MISSING_SOURCE_MEMBER)
        is _MISSING_SOURCE_MEMBER
        and inspect.getattr_static(type(value), "__getattr__", None) is None
        and inspect.getattr_static(
            type(value), "__getattribute__", object.__getattribute__
        )
        is object.__getattribute__
    )


def _raise_if_unavailable_guard_source(
    source: Source,
    base_value: Any,
    error: Exception,
) -> None:
    unavailable = False
    if isinstance(source, (GlobalSource, LocalSource)) and isinstance(error, KeyError):
        unavailable = True
    elif isinstance(source, AttrSource) and isinstance(error, AttributeError):
        unavailable = _is_statically_missing_attribute(base_value, source.member)
    elif isinstance(source, DefaultsSource):
        if isinstance(error, AttributeError):
            unavailable = _is_statically_missing_attribute(base_value, source.field)
        else:
            unavailable = isinstance(error, (LookupError, TypeError)) and (
                base_value is None or _has_builtin_getitem(base_value)
            )
    elif isinstance(
        source,
        (
            ConstDictKeySource,
            ConstDictValueSource,
            ListGetItemSource,
            TupleStorageItemSource,
        ),
    ):
        unavailable = isinstance(error, (LookupError, TypeError))
    elif isinstance(source, NonSerializableSetGetItemSource):
        unavailable = isinstance(error, (LookupError, TypeError)) and (
            isinstance(base_value, (frozenset, set))
            or (
                isinstance(error, TypeError)
                and inspect.getattr_static(type(base_value), "__iter__", None) is None
            )
        )
    elif isinstance(source, TupleIteratorGetItemSource):
        unavailable = isinstance(error, (LookupError, TypeError)) and isinstance(
            base_value, _TUPLE_ITERATOR_TYPE
        )
    elif isinstance(source, DictSubclassGetItemSource):
        if isinstance(source.index, Source):
            unavailable = isinstance(error, TypeError) and not isinstance(
                base_value, dict
            )
        else:
            unavailable = _is_unavailable_getitem_error(base_value, error)
    elif isinstance(source, DictGetItemSource):
        if isinstance(source.index, Source):
            unavailable = (
                isinstance(error, TypeError)
                and inspect.getattr_static(type(base_value), "__getitem__", None)
                is None
            )
        else:
            unavailable = _is_unavailable_getitem_error(base_value, error)
    elif isinstance(source, GetItemSource):
        unavailable = _is_unavailable_getitem_error(base_value, error)

    if unavailable:
        raise _GuardSourceLookupError(error) from error
