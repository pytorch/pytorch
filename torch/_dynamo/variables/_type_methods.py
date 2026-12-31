"""Dynamo's analogs of CPython's PyMethodDef, PyGetSetDef and PyMemberDef: the
entries of a VariableTracker's tp_methods, tp_getset and tp_members tables, and
the getters and setters that build them."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from enum import IntFlag
from typing import Any, NoReturn, TYPE_CHECKING, TypeAlias

from .. import graph_break_hints, variables
from ..exc import raise_attribute_error, raise_type_error, unimplemented
from ..source import AttrSource


if TYPE_CHECKING:
    from ..source import Source
    from ..symbolic_convert import InstructionTranslatorBase
    from .base import VariableTracker


class MethodFlags(IntFlag):
    """Calling convention for a `Method` handler, mirroring CPython's
    PyMethodDef ml_flags. `call_method` enforces arity from these before
    invoking the handler, centralizing the arity-check boilerplate."""

    VARARGS = 1  # any positional args; kwargs rejected unless KEYWORDS is set
    KEYWORDS = 2  # kwargs allowed (combine with VARARGS)
    NOARGS = 4  # exactly zero args and zero kwargs
    O = 8  # exactly one positional arg, no kwargs


def _check_method_arity(
    vt: VariableTracker,
    tx: InstructionTranslatorBase,
    name: str,
    flags: MethodFlags,
    args: Any,
    kwargs: Any,
) -> None:
    # Centralized arity check for a tp_methods handler, driven by MethodFlags,
    # raising the same TypeErrors CPython raises for builtin methods. Shared by
    # Method and callers that run the handler directly (e.g. tensor.py).
    n = len(args)
    qualname = f"{vt.python_type_name()}.{name}"
    if kwargs and not (flags & MethodFlags.KEYWORDS):
        raise_type_error(tx, f"{qualname}() takes no keyword arguments")
    if flags & (MethodFlags.NOARGS | MethodFlags.O):
        if flags & MethodFlags.NOARGS and args:
            raise_type_error(tx, f"{qualname}() takes no arguments ({n} given)")
        if flags & MethodFlags.O and n != 1:
            raise_type_error(tx, f"{qualname}() takes exactly one argument ({n} given)")


# CPython PyMethodDef.ml_flags bits (Include/methodobject.h); MethodFlags above
# deliberately mirrors the low four so the mapping is near-identity.
_METH_VARARGS, _METH_KEYWORDS, _METH_NOARGS, _METH_O, _METH_FASTCALL = 1, 2, 4, 8, 0x80


@functools.cache
def _flags_from_ml_flags(python_type: type, name: str) -> MethodFlags:
    """Arity convention for `python_type.name`, read from its CPython
    PyMethodDef.ml_flags. Falls back to VARARGS|KEYWORDS when python_type has no
    such attribute or it carries no ml_flags (slot wrappers, pure-Python
    functions)."""
    import torch

    default = MethodFlags.VARARGS | MethodFlags.KEYWORDS
    fn = getattr(python_type, name, None)
    ml = None if fn is None else torch._C._dynamo.eval_frame.get_method_ml_flags(fn)
    if ml is None:
        return default
    flags = MethodFlags(0)
    if ml & _METH_NOARGS:
        flags |= MethodFlags.NOARGS
    if ml & _METH_O:
        flags |= MethodFlags.O
    if ml & (_METH_VARARGS | _METH_FASTCALL):
        flags |= MethodFlags.VARARGS
    if ml & _METH_KEYWORDS:
        flags |= MethodFlags.KEYWORDS
    return flags or default


def _derive_method_flags(vt: VariableTracker, name: str) -> MethodFlags:
    """Resolve the arity flags for method `name` from the VT's arity-reference
    type (see VariableTracker.method_flags_type)."""
    return _flags_from_ml_flags(vt.method_flags_type(), name)


@dataclasses.dataclass(slots=True)
class Method:
    """Declarative entry in a VariableTracker's `tp_methods` table, analogous
    to CPython's PyMethodDef.

    Handlers have signature `(self, tx, args, kwargs)` and return the result
    VariableTracker, or None to decline the call (the equivalent of the old
    `super().call_method` fall-through) so `call_method` continues to the
    object-protocol dispatch below. The method name is the tp_methods key this
    entry is stored under; its arity convention is derived
    on demand from that method's ml_flags (see _derive_method_flags)."""

    handler: Callable[..., VariableTracker | None]

    @classmethod
    def from_slot(cls, slot_impl: Callable[..., VariableTracker | None]) -> Method:
        """Expose a `(self, tx, *args)` slot impl as a METH_COEXIST method.
        The impl is bound when the table is built, so a subclass override of
        the slot is not used, like CPython calling e.g. dict_subscript directly."""
        return cls(lambda self, tx, args, kwargs: slot_impl(self, tx, *args))

    def __call__(
        self,
        vt: VariableTracker,
        tx: InstructionTranslatorBase,
        name: str,
        args: Any,
        kwargs: Any,
    ) -> VariableTracker | None:
        flags = _derive_method_flags(vt, name)
        _check_method_arity(vt, tx, name, flags, args, kwargs)
        return self.handler(vt, tx, args, kwargs)


Getter: TypeAlias = Callable[
    [Any, "InstructionTranslatorBase"], "VariableTracker | None"
]

Setter: TypeAlias = Callable[
    [Any, "InstructionTranslatorBase", "VariableTracker | None"],
    "VariableTracker | None",
]


@dataclasses.dataclass(slots=True)
class GetSet:
    """`tp_getset` entry, analogous to CPython's PyGetSetDef. `getter`
    `(self, tx) -> VT | None` (None declines); `setter`
    `(self, tx, value) -> VT | None` (None declines). An attribute whose
    PyGetSetDef has a NULL setter uses `readonly_setter`; one CPython lets you
    write but Dynamo does not model uses `unmodeled_setter`."""

    getter: Getter
    setter: Setter


@dataclasses.dataclass(slots=True)
class Member:
    """`tp_members` entry, analogous to CPython's PyMemberDef. Same shape as
    GetSet; a distinct type so members and getsets never share a class. A
    PyMemberDef flagged READONLY uses `readonly_setter`."""

    getter: Getter
    setter: Setter


def unmodeled_get(self: Any, tx: InstructionTranslatorBase) -> None:
    """Getter for a tp_getset/tp_members entry whose read half is not modeled
    here: returning None declines, so the read falls through to the VT's
    tp_getattro_impl. Used by entries that exist only to model the setter."""
    return None


def readonly_setter(
    self: Any, tx: InstructionTranslatorBase, value: VariableTracker | None
) -> NoReturn:
    """Setter for an attribute CPython declares read-only: a PyMemberDef flagged
    READONLY, or a PyGetSetDef with a NULL setter.

    Doubles as a marker. Dispatch sites that know the attribute name raise
    CPython's more specific getset_set wording instead of calling this; the
    message here is PyMember_SetOne's.
    """
    raise_attribute_error(tx, "readonly attribute")


def unmodeled_setter(
    self: Any, tx: InstructionTranslatorBase, value: VariableTracker | None
) -> NoReturn:
    """Setter for an attribute CPython lets you write but Dynamo does not model.

    Eager accepts the write, so raising AttributeError would diverge; graph break
    instead and let the write happen outside the graph.
    """
    unimplemented(
        gb_type="Write to unmodeled getset/member attribute",
        context=f"{self}",
        explanation="Dynamo does not model writes to this attribute, which is "
        "writable in eager.",
        hints=[*graph_break_hints.SUPPORTABLE],
    )


def _object_format(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from .object_protocol import object_format

    return object_format(tx, self, args[0])


def type_qualified_name(type_: type) -> str:
    """Equivalent to _PyType_GetFullyQualifiedName, for a raw type object.

    See https://github.com/python/cpython/blob/v3.15.0b4/Objects/typeobject.c#L1658
    """
    mod = type_.__module__
    qn = type_.__qualname__
    if mod not in ("__main__", "builtins"):
        return f"{mod}.{qn}"
    else:
        return qn


def getset_read(
    accessor: Callable[[Any], VariableTracker],
) -> Getter:
    """Getter for a GetSet/Member whose value is an already-built VT."""
    return lambda self, tx: accessor(self)


def getset_build(
    accessor: Callable[[Any], Any],
) -> Getter:
    """Getter that builds a VT from the raw value returned by `accessor`."""
    return lambda self, tx: variables.VariableTracker.build(tx, accessor(self))


def graph_break_on_untracked_vt(
    obj: VariableTracker, name: str, value: VariableTracker | None
) -> None:
    unimplemented(
        gb_type="Attribute mutation on a sourced but untracked user-defined object",
        context=f"object={obj}, name={name}, value={value}",
        explanation="Dynamo encountered a sourced user-defined object that supports mutation tracking but was not registered for it.",
        hints=[*graph_break_hints.DYNAMO_BUG],
        log_warning=True,
    )


def store_attr_mutation(
    tx: InstructionTranslatorBase,
    item: VariableTracker,
    name: str,
    value: VariableTracker | None,
) -> None:
    """Store an attribute mutation in the side effects tracker."""
    se = tx.output.side_effects
    item = item.realize()
    if not se.is_attribute_mutation(item):
        # This helper's callers model writable function and descriptor slots.
        # Their sourced owners must already be tracked; unlike generic Python
        # setattr, this closed path has no valid sourced-untracked fallback.
        if item.source is not None:
            # ref: https://github.com/pytorch/pytorch/pull/196865/
            graph_break_on_untracked_vt(item, name, value)
        se.track_attribute_mutation_new(item)
    value_to_store = variables.DeletedVariable() if value is None else value
    se.store_attr(item, name, value_to_store)


def load_pending_mutation(
    tx: InstructionTranslatorBase, self: Any, name: str
) -> VariableTracker | None:
    """Returns the pending side-effect mutation of `self`'s attribute `name`,
    or None if there isn't one. Shared by every writable getter that must
    prefer an in-progress mutation over re-deriving the value from source."""
    se = tx.output.side_effects
    if se.has_pending_mutation_of_attr(self, name):
        return se.load_attr(self, name)
    return None


def getset_load_or_build(
    accessor: Callable[[Any], Any],
    name: str,
    source: Callable[[Any], Source | None] | None = None,
) -> Getter:
    """Getter that builds a VT from the raw value returned by `accessor`,
    attaching the Source returned by `source` (defaults to `self.source.name`)."""

    def default_source(self: Any) -> Source | None:
        return self.source and AttrSource(self.source, name)

    get_source = default_source if source is None else source

    def getter(self, tx: InstructionTranslatorBase) -> VariableTracker:
        pending = load_pending_mutation(tx, self, name)
        if pending is not None:
            return pending
        return variables.VariableTracker.build(tx, accessor(self), get_source(self))

    return getter


def getset_set(name: str) -> Callable[..., None]:
    """Setter for a GetSet/Member whose value is an already-built VT."""

    def setter(
        vt: VariableTracker,
        tx: InstructionTranslatorBase,
        value: VariableTracker | None,
    ) -> None:
        if value is None:
            from .constant import ConstantVariable

            value = ConstantVariable.create(None)
        store_attr_mutation(tx, vt, name, value)

    return setter


def attr_getset(name: str, obj: Callable[[Any], Any]) -> GetSet:
    """GetSet for a plain writable attribute: read via getattr(obj(self), name),
    written through store_attr_mutation."""
    getter = getset_load_or_build(lambda vt: getattr(obj(vt), name), name)
    return GetSet(getter, getset_set(name))
