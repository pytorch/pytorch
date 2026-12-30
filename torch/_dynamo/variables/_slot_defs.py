"""Dynamo's model of CPython's type slots: the slot groups, the PyTypeObject,
PyNumberMethods, PySequenceMethods and PyMappingMethods structs whose fields
say which VariableTracker slot method implements a slot, and SlotDef, one entry
of the slotdefs table."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from enum import Enum
from typing import Any, NamedTuple, TYPE_CHECKING, TypeAlias

from torch._C._dynamo import (
    get_type_slots,
    has_slot,
    PyMappingSlots,
    PyNumberSlots,
    PySequenceSlots,
    PyTypeSlots,
)


if TYPE_CHECKING:
    from ..symbolic_convert import InstructionTranslatorBase
    from .base import VariableTracker


class SlotGroup(Enum):
    """A CPython slot group.  The value is the group's index into
    get_type_slots()'s 4-tuple."""

    SEQUENCE = 0
    MAPPING = 1
    NUMBER = 2
    TYPE = 3


@dataclasses.dataclass(frozen=True)
class Slot:
    """A CPython type slot: the name of the VariableTracker method implementing
    the slot function.
    """

    impl: str

    def __call__(
        self,
        vt: VariableTracker,
        tx: InstructionTranslatorBase,
        *args: Any,
        **kwargs: Any,
    ) -> VariableTracker:
        return getattr(type(vt), self.impl)(vt, tx, *args, **kwargs)


class PyNumberMethods(NamedTuple):
    nb_bool: Slot | None
    nb_index: Slot | None
    nb_int: Slot | None
    nb_float: Slot | None
    nb_negative: Slot | None
    nb_positive: Slot | None
    nb_absolute: Slot | None
    nb_invert: Slot | None
    nb_add: Slot | None
    nb_inplace_add: Slot | None
    nb_subtract: Slot | None
    nb_inplace_subtract: Slot | None
    nb_multiply: Slot | None
    nb_inplace_multiply: Slot | None
    nb_remainder: Slot | None
    nb_inplace_remainder: Slot | None
    nb_power: Slot | None
    nb_inplace_power: Slot | None
    nb_lshift: Slot | None
    nb_inplace_lshift: Slot | None
    nb_rshift: Slot | None
    nb_inplace_rshift: Slot | None
    nb_and: Slot | None
    nb_inplace_and: Slot | None
    nb_xor: Slot | None
    nb_inplace_xor: Slot | None
    nb_or: Slot | None
    nb_inplace_or: Slot | None
    nb_floor_divide: Slot | None
    nb_inplace_floor_divide: Slot | None
    nb_true_divide: Slot | None
    nb_inplace_true_divide: Slot | None
    nb_divmod: Slot | None
    nb_matrix_multiply: Slot | None
    nb_inplace_matrix_multiply: Slot | None


class PySequenceMethods(NamedTuple):
    sq_length: Slot | None
    sq_concat: Slot | None
    sq_repeat: Slot | None
    sq_item: Slot | None
    sq_ass_item: Slot | None
    sq_contains: Slot | None
    sq_inplace_concat: Slot | None
    sq_inplace_repeat: Slot | None


class PyMappingMethods(NamedTuple):
    mp_length: Slot | None
    mp_subscript: Slot | None
    mp_ass_subscript: Slot | None


class PyTypeObject(NamedTuple):
    tp_repr: Slot | None
    tp_hash: Slot | None
    tp_call: Slot | None
    tp_str: Slot | None
    tp_getattro: Slot | None
    tp_setattro: Slot | None
    tp_richcompare: Slot | None
    tp_iter: Slot | None
    tp_iternext: Slot | None
    tp_descr_get: Slot | None
    tp_descr_set: Slot | None
    tp_init: Slot | None
    tp_as_number: PyNumberMethods
    tp_as_sequence: PySequenceMethods
    tp_as_mapping: PyMappingMethods


# The tp_ slot fields of PyTypeObject (everything but the sub-struct pointers).
_TYPE_FIELDS = tuple(f for f in PyTypeObject._fields if not f.startswith("tp_as_"))

# Per group: C slot bit -> struct field name, keyed via the enum's UPPERCASE name.
_BIT_FIELD: dict[SlotGroup, dict[int, str]] = {
    SlotGroup.NUMBER: {
        getattr(PyNumberSlots, f.upper()): f for f in PyNumberMethods._fields
    },
    SlotGroup.SEQUENCE: {
        getattr(PySequenceSlots, f.upper()): f for f in PySequenceMethods._fields
    },
    SlotGroup.MAPPING: {
        getattr(PyMappingSlots, f.upper()): f for f in PyMappingMethods._fields
    },
    SlotGroup.TYPE: {getattr(PyTypeSlots, f.upper()): f for f in _TYPE_FIELDS},
}


# The actual slot function (a VariableTracker method) each struct field dispatches to
_SLOT_FN: dict[SlotGroup, dict[str, str]] = {
    SlotGroup.NUMBER: {f: f"{f}_impl" for f in PyNumberMethods._fields},
    SlotGroup.SEQUENCE: {f: f"{f}_impl" for f in PySequenceMethods._fields},
    SlotGroup.MAPPING: {f: f"{f}_impl" for f in PyMappingMethods._fields},
    SlotGroup.TYPE: {
        **{f: f"{f}_impl" for f in _TYPE_FIELDS},
        "tp_call": "call_function",
    },
}

# _SLOT_FN must name a slot fn for exactly each struct field.
for _group, _fns in _SLOT_FN.items():
    if set(_fns) != set(_BIT_FIELD[_group].values()):
        raise AssertionError(f"{_group.name}: _SLOT_FN fields != struct fields")


def _fill(group: SlotGroup, masks: tuple[int, int, int, int]) -> dict[str, Any]:
    # {field -> Slot(slot fn) if the type fills the slot, else None}
    mask = masks[group.value]
    fn_map = _SLOT_FN[group]
    return {
        field: Slot(fn_map[field]) if has_slot(mask, bit) else None
        for bit, field in _BIT_FIELD[group].items()
    }


@functools.cache
def _tp_type(obj_type: type) -> PyTypeObject:
    # obj_type's whole slot table (PyTypeObject-like).  Independent of _tp_dict's
    # cross-group collapse, so a type with both sq_length and mp_length shows up in
    # both the sequence and mapping views (as CPython's separate sub-structs do).
    masks = get_type_slots(obj_type)
    return PyTypeObject(
        tp_as_number=PyNumberMethods(**_fill(SlotGroup.NUMBER, masks)),
        tp_as_sequence=PySequenceMethods(**_fill(SlotGroup.SEQUENCE, masks)),
        tp_as_mapping=PyMappingMethods(**_fill(SlotGroup.MAPPING, masks)),
        **_fill(SlotGroup.TYPE, masks),
    )


WrapperType: TypeAlias = Callable[
    [
        "VariableTracker",
        "InstructionTranslatorBase",
        Callable[..., "VariableTracker"],
        list["VariableTracker"],
        dict[str, "VariableTracker"],
    ],
    "VariableTracker",
]


@dataclasses.dataclass(frozen=True)
class SlotDef:
    """One slotdefs entry: dunder name -> (impl method, call wrapper).

    ``impl`` is the VariableTracker method implementing the behavior; ``wrapper``
    adapts a generic ``(self, tx, args)`` call to it (arity + operand order).  A
    reflected op reuses the forward impl with ``_wrap_binaryfunc_r``; an in-place
    op is a plain binary call into its own ``nb_inplace_*`` impl -- so no
    reverse/inplace flags are needed.

    ``group`` is the CPython slot group (``SlotGroup``) the entry lives in and
    ``slot`` is the bit within it; together they decide whether a real type
    implements the slot.
    """

    name: str
    impl: str
    group: SlotGroup
    slot: int
    wrapper: WrapperType

    def __call__(
        self,
        vt: VariableTracker,
        tx: InstructionTranslatorBase,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        """Call the impl via the wrapper, passing self, tx, and args."""
        vt = vt.realize()
        func = getattr(type(vt), self.impl)
        return self.wrapper(vt, tx, func, args, kwargs)


def SQSLOT(name: str, impl: str, slot: int, wrapper: WrapperType) -> SlotDef:
    return SlotDef(name, impl, SlotGroup.SEQUENCE, slot, wrapper)


def MPSLOT(name: str, impl: str, slot: int, wrapper: WrapperType) -> SlotDef:
    return SlotDef(name, impl, SlotGroup.MAPPING, slot, wrapper)


def NBSLOT(name: str, impl: str, slot: int, wrapper: WrapperType) -> SlotDef:
    return SlotDef(name, impl, SlotGroup.NUMBER, slot, wrapper)


def TPSLOT(name: str, impl: str, slot: int, wrapper: WrapperType) -> SlotDef:
    return SlotDef(name, impl, SlotGroup.TYPE, slot, wrapper)
