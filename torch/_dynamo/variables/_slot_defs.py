"""Dynamo's model of CPython's type slots: the slot groups, the PyTypeObject,
PyNumberMethods, PySequenceMethods and PyMappingMethods structs whose fields
say which VariableTracker slot method implements a slot, and the slotdefs
table of SlotDef entries."""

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

from ._slot_wrappers import (
    _wrap_binaryfunc,
    _wrap_binaryfunc_r,
    _wrap_delattr,
    _wrap_delitem,
    _wrap_descr_delete,
    _wrap_descr_get,
    _wrap_descr_set,
    _wrap_getattro,
    _wrap_hashfunc,
    _wrap_indexargfunc,
    _wrap_init,
    _wrap_new,
    _wrap_objobjargproc,
    _wrap_objobjproc,
    _wrap_setattr,
    _wrap_sq_delitem,
    _wrap_sq_item,
    _wrap_sq_setitem,
    _wrap_ternaryfunc,
    _wrap_ternaryfunc_r,
    _wrap_unaryfunc,
    richcmp_eq,
    richcmp_ge,
    richcmp_gt,
    richcmp_le,
    richcmp_lt,
    richcmp_ne,
    wrap_call,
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


# ---------------------------------------------------------------------------
# SLOTDEFS: Dynamo's analog of CPython's static slotdefs[] table
# (Objects/typeobject.c).  One global table, shared by every type, mapping a
# dunder name to the VariableTracker method that implements it (``impl``, the
# slotdefs "function" column) and a ``wrapper`` that adapts a generic call into
# the right impl invocation (the slotdefs "wrapper" column: arity + operand
# order).  CPython also stores a slot offset per entry; Dynamo does not need it
# -- dispatch only cares which impl to call, and MRO lookup already tells us
# whether a name resolves.  Per-VT variation is which impl method is overridden;
# the table itself never varies.  Consumers reach it through
# ``VariableTracker.lookup_slotdefs`` and ``_compute_slotdefs``.
# ---------------------------------------------------------------------------


# The declarative slot table (mirrors CPython's static slotdefs[] array).  Each
# entry: dunder name, impl method, ``group`` + ``slot`` (which slot sub-struct
# and bit -- reflected ops share the forward slot's group/slot), and wrapper
# (call shape).
_SLOTDEFS: list[SlotDef] = [
    # SlotDef("__getattribute__", ),
    # SlotDef("__getattr__", ),
    # SlotDef("__setattr__", ),
    # SlotDef("__delattr__", ),
    TPSLOT("__repr__", "tp_repr_impl", PyTypeSlots.TP_REPR, _wrap_unaryfunc),
    # tp_hash_impl returns (int, bool), not a VariableTracker like other impls.
    TPSLOT(
        "__hash__",
        "tp_hash_impl",
        PyTypeSlots.TP_HASH,
        _wrap_hashfunc,  # pyrefly: ignore[bad-argument-type]
    ),
    TPSLOT("__call__", "call_function", PyTypeSlots.TP_CALL, wrap_call),
    TPSLOT("__str__", "tp_str_impl", PyTypeSlots.TP_STR, _wrap_unaryfunc),
    TPSLOT(
        "__getattribute__",
        "tp_getattro_impl",
        PyTypeSlots.TP_GETATTRO,
        _wrap_getattro,
    ),
    TPSLOT(
        "__getattr__",
        "tp_getattro_impl",
        PyTypeSlots.TP_GETATTRO,
        _wrap_getattro,
    ),
    TPSLOT(
        "__setattr__",
        "tp_setattro_impl",
        PyTypeSlots.TP_SETATTRO,
        _wrap_setattr,
    ),
    TPSLOT(
        "__delattr__",
        "tp_setattro_impl",
        PyTypeSlots.TP_SETATTRO,
        _wrap_delattr,
    ),
    TPSLOT(
        "__lt__",
        "tp_richcompare_impl",
        PyTypeSlots.TP_RICHCOMPARE,
        richcmp_lt,
    ),
    TPSLOT(
        "__le__",
        "tp_richcompare_impl",
        PyTypeSlots.TP_RICHCOMPARE,
        richcmp_le,
    ),
    TPSLOT(
        "__eq__",
        "tp_richcompare_impl",
        PyTypeSlots.TP_RICHCOMPARE,
        richcmp_eq,
    ),
    TPSLOT(
        "__ne__",
        "tp_richcompare_impl",
        PyTypeSlots.TP_RICHCOMPARE,
        richcmp_ne,
    ),
    TPSLOT(
        "__gt__",
        "tp_richcompare_impl",
        PyTypeSlots.TP_RICHCOMPARE,
        richcmp_gt,
    ),
    TPSLOT(
        "__ge__",
        "tp_richcompare_impl",
        PyTypeSlots.TP_RICHCOMPARE,
        richcmp_ge,
    ),
    TPSLOT("__iter__", "tp_iter_impl", PyTypeSlots.TP_ITER, _wrap_unaryfunc),
    TPSLOT(
        "__next__",
        "tp_iternext_impl",
        PyTypeSlots.TP_ITERNEXT,
        _wrap_unaryfunc,
    ),
    TPSLOT(
        "__get__",
        "tp_descr_get_impl",
        PyTypeSlots.TP_DESCR_GET,
        _wrap_descr_get,
    ),
    TPSLOT(
        "__set__",
        "tp_descr_set_impl",
        PyTypeSlots.TP_DESCR_SET,
        _wrap_descr_set,
    ),
    TPSLOT(
        "__delete__",
        "tp_descr_set_impl",
        PyTypeSlots.TP_DESCR_SET,
        _wrap_descr_delete,
    ),
    TPSLOT("__init__", "tp_init_impl", PyTypeSlots.TP_INIT, _wrap_init),
    TPSLOT("__new__", "tp_new_impl", PyTypeSlots.TP_NEW, _wrap_new),
    # SlotDef("__del__", ...), # missing
    # SlotDef("__buffer__", ...), # missing
    # SlotDef("__release_buffer__", ...), # missing
    # SlotDef("__await__", ...), # missing
    # SlotDef("__aiter__", ...), # missing
    # SlotDef("__anext__", ...), # missing
    NBSLOT(
        "__add__",
        "nb_add_impl",
        PyNumberSlots.NB_ADD,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__radd__",
        "nb_add_impl",
        PyNumberSlots.NB_ADD,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__sub__",
        "nb_subtract_impl",
        PyNumberSlots.NB_SUBTRACT,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rsub__",
        "nb_subtract_impl",
        PyNumberSlots.NB_SUBTRACT,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__mul__",
        "nb_multiply_impl",
        PyNumberSlots.NB_MULTIPLY,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rmul__",
        "nb_multiply_impl",
        PyNumberSlots.NB_MULTIPLY,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__mod__",
        "nb_remainder_impl",
        PyNumberSlots.NB_REMAINDER,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rmod__",
        "nb_remainder_impl",
        PyNumberSlots.NB_REMAINDER,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__divmod__",
        "nb_divmod_impl",
        PyNumberSlots.NB_DIVMOD,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rdivmod__",
        "nb_divmod_impl",
        PyNumberSlots.NB_DIVMOD,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__pow__",
        "nb_power_impl",
        PyNumberSlots.NB_POWER,
        _wrap_ternaryfunc,
    ),
    NBSLOT(
        "__rpow__",
        "nb_power_impl",
        PyNumberSlots.NB_POWER,
        _wrap_ternaryfunc_r,
    ),
    NBSLOT(
        "__neg__",
        "nb_negative_impl",
        PyNumberSlots.NB_NEGATIVE,
        _wrap_unaryfunc,
    ),
    NBSLOT(
        "__pos__",
        "nb_positive_impl",
        PyNumberSlots.NB_POSITIVE,
        _wrap_unaryfunc,
    ),
    NBSLOT(
        "__abs__",
        "nb_absolute_impl",
        PyNumberSlots.NB_ABSOLUTE,
        _wrap_unaryfunc,
    ),
    NBSLOT(
        "__bool__",
        "nb_bool_impl",
        PyNumberSlots.NB_BOOL,
        _wrap_unaryfunc,
    ),
    NBSLOT(
        "__invert__",
        "nb_invert_impl",
        PyNumberSlots.NB_INVERT,
        _wrap_unaryfunc,
    ),
    NBSLOT(
        "__lshift__",
        "nb_lshift_impl",
        PyNumberSlots.NB_LSHIFT,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rlshift__",
        "nb_lshift_impl",
        PyNumberSlots.NB_LSHIFT,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__rshift__",
        "nb_rshift_impl",
        PyNumberSlots.NB_RSHIFT,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rrshift__",
        "nb_rshift_impl",
        PyNumberSlots.NB_RSHIFT,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__and__",
        "nb_and_impl",
        PyNumberSlots.NB_AND,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rand__",
        "nb_and_impl",
        PyNumberSlots.NB_AND,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__xor__",
        "nb_xor_impl",
        PyNumberSlots.NB_XOR,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rxor__",
        "nb_xor_impl",
        PyNumberSlots.NB_XOR,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__or__",
        "nb_or_impl",
        PyNumberSlots.NB_OR,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__ror__",
        "nb_or_impl",
        PyNumberSlots.NB_OR,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__int__",
        "nb_int_impl",
        PyNumberSlots.NB_INT,
        _wrap_unaryfunc,
    ),
    NBSLOT(
        "__float__",
        "nb_float_impl",
        PyNumberSlots.NB_FLOAT,
        _wrap_unaryfunc,
    ),
    NBSLOT(
        "__iadd__",
        "nb_inplace_add_impl",
        PyNumberSlots.NB_INPLACE_ADD,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__isub__",
        "nb_inplace_subtract_impl",
        PyNumberSlots.NB_INPLACE_SUBTRACT,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__imul__",
        "nb_inplace_multiply_impl",
        PyNumberSlots.NB_INPLACE_MULTIPLY,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__imod__",
        "nb_inplace_remainder_impl",
        PyNumberSlots.NB_INPLACE_REMAINDER,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__ipow__",
        "nb_inplace_power_impl",
        PyNumberSlots.NB_INPLACE_POWER,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__ilshift__",
        "nb_inplace_lshift_impl",
        PyNumberSlots.NB_INPLACE_LSHIFT,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__irshift__",
        "nb_inplace_rshift_impl",
        PyNumberSlots.NB_INPLACE_RSHIFT,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__iand__",
        "nb_inplace_and_impl",
        PyNumberSlots.NB_INPLACE_AND,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__ixor__",
        "nb_inplace_xor_impl",
        PyNumberSlots.NB_INPLACE_XOR,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__ior__",
        "nb_inplace_or_impl",
        PyNumberSlots.NB_INPLACE_OR,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__floordiv__",
        "nb_floor_divide_impl",
        PyNumberSlots.NB_FLOOR_DIVIDE,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rfloordiv__",
        "nb_floor_divide_impl",
        PyNumberSlots.NB_FLOOR_DIVIDE,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__truediv__",
        "nb_true_divide_impl",
        PyNumberSlots.NB_TRUE_DIVIDE,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rtruediv__",
        "nb_true_divide_impl",
        PyNumberSlots.NB_TRUE_DIVIDE,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__ifloordiv__",
        "nb_inplace_floor_divide_impl",
        PyNumberSlots.NB_INPLACE_FLOOR_DIVIDE,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__itruediv__",
        "nb_inplace_true_divide_impl",
        PyNumberSlots.NB_INPLACE_TRUE_DIVIDE,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__index__",
        "nb_index_impl",
        PyNumberSlots.NB_INDEX,
        _wrap_unaryfunc,
    ),
    NBSLOT(
        "__matmul__",
        "nb_matrix_multiply_impl",
        PyNumberSlots.NB_MATRIX_MULTIPLY,
        _wrap_binaryfunc,
    ),
    NBSLOT(
        "__rmatmul__",
        "nb_matrix_multiply_impl",
        PyNumberSlots.NB_MATRIX_MULTIPLY,
        _wrap_binaryfunc_r,
    ),
    NBSLOT(
        "__imatmul__",
        "nb_inplace_matrix_multiply_impl",
        PyNumberSlots.NB_INPLACE_MATRIX_MULTIPLY,
        _wrap_binaryfunc,
    ),
    # Mapping
    MPSLOT(
        "__len__",
        "mp_length_impl",
        PyMappingSlots.MP_LENGTH,
        _wrap_unaryfunc,
    ),
    MPSLOT(
        "__getitem__",
        "mp_subscript_impl",
        PyMappingSlots.MP_SUBSCRIPT,
        _wrap_binaryfunc,
    ),
    MPSLOT(
        "__setitem__",
        "mp_ass_subscript_impl",
        PyMappingSlots.MP_ASS_SUBSCRIPT,
        _wrap_objobjargproc,
    ),
    MPSLOT(
        "__delitem__",
        "mp_ass_subscript_impl",
        PyMappingSlots.MP_ASS_SUBSCRIPT,
        _wrap_delitem,
    ),
    # Sequence
    SQSLOT(
        "__len__",
        "sq_length_impl",
        PySequenceSlots.SQ_LENGTH,
        _wrap_unaryfunc,
    ),
    SQSLOT(
        "__add__",
        "sq_concat_impl",
        PySequenceSlots.SQ_CONCAT,
        _wrap_binaryfunc,
    ),
    SQSLOT(
        "__mul__",
        "sq_repeat_impl",
        PySequenceSlots.SQ_REPEAT,
        _wrap_indexargfunc,
    ),
    SQSLOT(
        "__rmul__",
        "sq_repeat_impl",
        PySequenceSlots.SQ_REPEAT,
        _wrap_indexargfunc,
    ),
    SQSLOT(
        "__getitem__",
        "sq_item_impl",
        PySequenceSlots.SQ_ITEM,
        _wrap_sq_item,
    ),
    SQSLOT(
        "__setitem__",
        "sq_ass_item_impl",
        PySequenceSlots.SQ_ASS_ITEM,
        _wrap_sq_setitem,
    ),
    SQSLOT(
        "__delitem__",
        "sq_ass_item_impl",
        PySequenceSlots.SQ_ASS_ITEM,
        _wrap_sq_delitem,
    ),
    SQSLOT(
        "__contains__",
        "sq_contains_impl",
        PySequenceSlots.SQ_CONTAINS,
        _wrap_objobjproc,
    ),
    SQSLOT(
        "__iadd__",
        "sq_inplace_concat_impl",
        PySequenceSlots.SQ_INPLACE_CONCAT,
        _wrap_binaryfunc,
    ),
    SQSLOT(
        "__imul__",
        "sq_inplace_repeat_impl",
        PySequenceSlots.SQ_INPLACE_REPEAT,
        _wrap_indexargfunc,
    ),
]


@functools.cache
def _compute_slotdefs(obj_type: type) -> dict[str, SlotDef]:
    masks = get_type_slots(obj_type)
    d: dict[str, SlotDef] = {}
    for sd in _SLOTDEFS:
        if sd.name in d:
            continue
        if has_slot(masks[sd.group.value], sd.slot):
            d[sd.name] = sd
    return d
