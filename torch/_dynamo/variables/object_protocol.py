"""
Dynamo implementations of CPython's PyObject_* default slot algorithms.

Analogous to CPython's Objects/object.c, this module holds the general
dispatch machinery that is independent of any specific type.
Per-type hook implementations (nb_bool_impl, tp_richcompare_impl, tp_getattro_impl,
etc.) live in their respective VT files.
"""

import abc
import collections
import contextlib
import enum
import functools
import inspect
import operator
import sys
import threading
import types
import typing
from collections.abc import Callable, Generator
from functools import lru_cache, partial
from typing import Any, cast, NoReturn, TYPE_CHECKING
from typing_extensions import TypeIs

import torch
from torch._C._dynamo import (
    get_type_slots,
    get_type_tp_name,
    has_slot,
    is_generic_getattr,
    PyMappingSlots,
    PyNumberSlots,
    PySequenceSlots,
    PyTypeSlots,
)
from torch._guards import CompileContext
from torch._library.fake_class_registry import FakeScriptObject
from torch.fx.experimental.symbolic_shapes import guard_or_false

from .. import config, graph_break_hints, polyfills, variables
from ..current_scope_id import current_scope_id
from ..exc import (
    handle_observed_exception,
    ObservedAttributeError,
    ObservedException,
    ObservedTypeError,
    raise_attribute_error,
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    UnhandledDescriptorError,
    unimplemented,
    unimplemented_identity,
)
from ..guards import GuardBuilder, install_guard, install_slot_binding_guard
from ..source import (
    AttrSource,
    CallFunctionNoArgsSource,
    ConstDictKeySource,
    DictGetItemSource,
    GenericAttrSource,
    GetItemSource,
    GlobalSource,
    is_constant_source,
    is_from_local_source,
    is_from_skip_guard_source,
    ObjectHashSource,
    Source,
    TypeDictSource,
    TypeMROSource,
    TypeSource,
    WeakRefCallSource,
)
from ..utils import (
    common_constant_types,
    get_type_mro_no_user_code,
    has_custom_metaclass_accessor,
    iter_mro_static_attrs,
    iter_mro_static_dicts,
    specialize_symnode,
)
from .base import (
    AsPythonConstantNotImplementedError,
    AttrMutationKind,
    GetSet,
    graph_break_on_untracked_vt,
    maybe_get_python_type,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    type_qualified_name,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable


if TYPE_CHECKING:
    from ..symbolic_convert import (
        ExceptionTypes,
        ExceptionVals,
        InstructionTranslatorBase,
    )
    from .dicts import ConstDictVariable, FrozenDictVariable
    from .lists import SliceVariable
    from .sets import BaseSetVariable, SetVariable


def _nested_region_identity(
    left: VariableTracker, right: VariableTracker, a: Source | None, b: Source | None
) -> ConstantVariable | None:
    from ..symbolic_convert import InstructionTranslator

    tx = InstructionTranslator.current_tx()
    tracer = tx.output.current_tracer
    if not tracer.in_nested_compile_region:
        return None
    from .dicts import ConstDictVariable
    from .lists import BaseListVariable, SliceVariable
    from .sets import BaseSetVariable

    left, right = left.realize(), right.realize()
    kind = type(left)
    if kind is not type(right):
        return None
    families = (BaseListVariable, ConstDictVariable, BaseSetVariable, SliceVariable)
    container = isinstance(left, families)
    tracer.has_container_identity |= container
    if a is None or b is None or a == b or any(map(is_constant_source, (a, b))):
        return None
    if container or kind is variables.UserFunctionVariable:
        # Containers can be reconstructed and function VTs can unwrap decorators.
        same = tx.output.resolve_source_value(a) is tx.output.resolve_source_value(b)
    elif kind is VariableTracker or isinstance(left, variables.UserDefinedVariable):
        same = left.value is right.value
    else:
        return None
    check = GuardBuilder.DUPLICATE_INPUT if same else GuardBuilder.NOT_DUPLICATE_INPUT
    install_guard(a.make_guard(partial(check, source_b=b)))
    tracer.traced_sources.add(a)
    return ConstantVariable.create(same)


def vt_identity_compare(
    left: VariableTracker,
    right: VariableTracker,
    *,
    guard_identity: bool = True,
) -> "VariableTracker | None":
    """Try to determine Python identity (left is right) at trace time.

    Returns ConstantVariable(True/False) if determinable, else None.
    Mirrors the logic in BuiltinVariable's handle_is handler.
    """
    a, b = left.source, right.source
    # Binding equality permits fresh wrappers; identity observations do not.
    if guard_identity:
        left, right = left.unwrap(), right.unwrap()
        if (
            a
            and b
            and a != b
            and (isinstance(a, ConstDictKeySource) or isinstance(b, ConstDictKeySource))
            and not is_constant_source(a)
            and not is_constant_source(b)
            and type(left) is type(right)
            and isinstance(
                left, (variables.NamedTupleVariable, variables.FrozenDataClassVariable)
            )
        ):
            from ..symbolic_convert import InstructionTranslator

            tx = InstructionTranslator.current_tx()
            same = tx.output.resolve_source_value(a) is tx.output.resolve_source_value(
                b
            )
            check = (
                GuardBuilder.DUPLICATE_INPUT
                if same
                else GuardBuilder.NOT_DUPLICATE_INPUT
            )
            install_guard(a.make_guard(partial(check, source_b=b)))
            return ConstantVariable.create(same)
        if (
            isinstance(left, variables.BoundBuiltinMethodVariable)
            and isinstance(right, variables.BoundBuiltinMethodVariable)
            and type(left.value) is type(right.value) is types.BuiltinMethodType
            and left.value == right.value
        ):
            from ..symbolic_convert import InstructionTranslator

            tx = InstructionTranslator.current_tx()
            for arg in (left, right):
                if arg.source is not None:
                    arg.get_id(tx)
                    install_guard(arg.source.make_guard(GuardBuilder.ID_MATCH))
    if current_scope_id() > 1:
        result = _nested_region_identity(left, right, a, b)
        if result is not None:
            return result
    if left is right:
        return ConstantVariable.create(True)

    left_val = left.get_real_python_backed_value()
    right_val = right.get_real_python_backed_value()
    left_known = left_val is not NO_SUCH_SUBOBJ
    right_known = right_val is not NO_SUCH_SUBOBJ

    if left_known and right_known:
        return (
            ConstantVariable.create(True)
            if left_val is right_val
            else ConstantVariable.create(False)
        )

    # One side has a concrete backing object, the other doesn't — they can't
    # be the same object.
    if left_known != right_known:
        return ConstantVariable.create(False)

    # Objects created during tracing: VT identity = Python identity. Exception
    # instances are mutable objects built during tracing, so two distinct VTs
    # (already known not to be `left is right`) are distinct Python objects.
    # A bound method is materialized afresh by every attribute access, so it
    # behaves the same way: `obj.m is obj.m` is False in CPython. So is a device
    # read off a tensor: `x.device is x.device` is False there too.
    from .dicts import (
        ConstDictVariable,
        DictKeysVariable,
        FrozenDictVariable,
        MappingProxyVariable,
    )
    from .exception import ExceptionVariable, TracebackVariable
    from .functions import (
        _WrappedSkipFunctionMethodDescriptorCommonVariable,
        UserMethodVariable,
    )
    from .lists import ListVariable
    from .sets import (
        DictKeySetVariable,
        FrozensetVariable,
        OrderedSetVariable,
        SetVariable,
    )
    from .tensor import CurrentDeviceVariable

    if (
        isinstance(left, MappingProxyVariable)
        and isinstance(right, MappingProxyVariable)
        and left.source is None
        and right.source is None
    ):
        return ConstantVariable.create(False)

    trace_created_types = (
        ConstDictVariable,
        FrozenDictVariable,
        ListVariable,
        SetVariable,
        FrozensetVariable,
        DictKeySetVariable,
        DictKeysVariable,
        OrderedSetVariable,
        TracebackVariable,
        ExceptionVariable,
        UserMethodVariable,
        _WrappedSkipFunctionMethodDescriptorCommonVariable,
        CurrentDeviceVariable,
    )
    if isinstance(left, trace_created_types) or isinstance(right, trace_created_types):
        return ConstantVariable.create(False)

    # Different Python types can never be the same object.
    try:
        if left.python_type() is not right.python_type():
            return ConstantVariable.create(False)
    except NotImplementedError:
        pass

    return None


def binop_type_error(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    op_symbol: str,
) -> NoReturn:
    raise_type_error(
        tx,
        f"unsupported operand type(s) for {op_symbol}: '{v.python_type_name()}' and '{w.python_type_name()}'",
    )


@lru_cache(maxsize=256)
def _get_cached_slots(obj_type: type) -> tuple[int, int, int, int]:
    """Get all type slots for a type (cached)."""
    return get_type_slots(obj_type)


def type_implements_sq_slot(obj_type: type, slot: int) -> bool:
    """Check whether obj_type implements the given sq slot."""
    seq_slots, _, _, _ = _get_cached_slots(obj_type)
    return has_slot(seq_slots, slot)


def type_implements_mp_slot(obj_type: type, slot: int) -> bool:
    """Check whether obj_type implements the given mp slot."""
    _, map_slots, _, _ = _get_cached_slots(obj_type)
    return has_slot(map_slots, slot)


# Flag Include/object.h
Py_TPFLAGS_SEQUENCE = 1 << 5
Py_TPFLAGS_MAPPING = 1 << 6
Py_TPFLAGS_DISALLOW_INSTANTIATION = 1 << 7
Py_TPFLAGS_IMMUTABLETYPE = 1 << 8
Py_TPFLAGS_HEAPTYPE = 1 << 9
Py_TPFLAGS_BASETYPE = 1 << 10


def type_is_immutable(obj_type: type, /) -> bool:
    return bool(
        type.__dict__["__flags__"].__get__(obj_type, type(obj_type))
        & Py_TPFLAGS_IMMUTABLETYPE
    )


def guarded_type_name(
    tx: "InstructionTranslatorBase", cls: type, source: Source | None
) -> str:
    """Read the raw ``tp_name``, including a traced write to ``__name__``."""
    effects = tx.output.side_effects
    if cls in effects and effects.has_pending_mutation_of_attr(
        effects[cls], "__name__"
    ):
        written = effects.load_attr(effects[cls], "__name__")
        return str.__str__(written.guard_as_python_constant())
    name = get_type_tp_name(cls)
    if not type_is_immutable(cls):
        if source is None or is_constant_source(source):
            source = GlobalSource(tx.output.install_global_by_id("type", cls))
        guard = partial(GuardBuilder.TYPE_NAME_MATCH, name=name)
        install_guard(source.make_guard(guard))
    return name


def type_disallows_instantiation(obj_type: type) -> bool:
    """Check whether obj_type's tp_new is NULL (see CPython's type_call)."""
    return bool(obj_type.__flags__ & Py_TPFLAGS_DISALLOW_INSTANTIATION)


# PySequenceSlots
type_implements_sq_item = partial(type_implements_sq_slot, slot=PySequenceSlots.SQ_ITEM)
type_implements_sq_length = partial(
    type_implements_sq_slot, slot=PySequenceSlots.SQ_LENGTH
)
type_implements_sq_concat = partial(
    type_implements_sq_slot, slot=PySequenceSlots.SQ_CONCAT
)
type_implements_sq_inplace_concat = partial(
    type_implements_sq_slot, slot=PySequenceSlots.SQ_INPLACE_CONCAT
)
type_implements_sq_contains = partial(
    type_implements_sq_slot, slot=PySequenceSlots.SQ_CONTAINS
)
type_implements_sq_ass_item = partial(
    type_implements_sq_slot, slot=PySequenceSlots.SQ_ASS_ITEM
)
type_implements_sq_repeat = partial(
    type_implements_sq_slot, slot=PySequenceSlots.SQ_REPEAT
)

type_implements_sq_inplace_repeat = partial(
    type_implements_sq_slot, slot=PySequenceSlots.SQ_INPLACE_REPEAT
)

# PyMappingSlots
type_implements_mp_length = partial(
    type_implements_mp_slot, slot=PyMappingSlots.MP_LENGTH
)
type_implements_mp_subscript = partial(
    type_implements_mp_slot, slot=PyMappingSlots.MP_SUBSCRIPT
)
type_implements_mp_ass_subscript = partial(
    type_implements_mp_slot, slot=PyMappingSlots.MP_ASS_SUBSCRIPT
)
type_implements_mp_length = partial(
    type_implements_mp_slot, slot=PyMappingSlots.MP_LENGTH
)


def type_implements_nb_slot(obj_type: type, slot: int) -> bool:
    """Check whether obj_type implements the nb slot."""
    _, _, number_slots, _ = _get_cached_slots(obj_type)
    return has_slot(number_slots, slot)


type_implements_nb_add = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_ADD)
type_implements_nb_subtract = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_SUBTRACT
)
type_implements_nb_multiply = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_MULTIPLY
)
type_implements_nb_remainder = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_REMAINDER
)
type_implements_nb_power = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_POWER)
type_implements_nb_negative = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_NEGATIVE
)
type_implements_nb_positive = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_POSITIVE
)
type_implements_nb_absolute = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_ABSOLUTE
)
type_implements_nb_bool = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_BOOL)
type_implements_nb_invert = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INVERT
)
type_implements_nb_lshift = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_LSHIFT
)
type_implements_nb_rshift = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_RSHIFT
)
type_implements_nb_and = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_AND)
type_implements_nb_xor = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_XOR)
type_implements_nb_or = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_OR)
type_implements_nb_int = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_INT)
type_implements_nb_float = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_FLOAT)
type_implements_nb_inplace_add = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_ADD
)
type_implements_nb_inplace_subtract = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_SUBTRACT
)
type_implements_nb_inplace_multiply = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_MULTIPLY
)
type_implements_nb_inplace_remainder = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_REMAINDER
)
type_implements_nb_inplace_power = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_POWER
)
type_implements_nb_inplace_lshift = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_LSHIFT
)
type_implements_nb_inplace_rshift = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_RSHIFT
)
type_implements_nb_inplace_and = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_AND
)
type_implements_nb_inplace_xor = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_XOR
)
type_implements_nb_inplace_or = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_OR
)
type_implements_nb_floor_divide = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_FLOOR_DIVIDE
)
type_implements_nb_true_divide = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_TRUE_DIVIDE
)
type_implements_nb_inplace_floor_divide = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_FLOOR_DIVIDE
)
type_implements_nb_inplace_true_divide = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_TRUE_DIVIDE
)
type_implements_nb_index = partial(type_implements_nb_slot, slot=PyNumberSlots.NB_INDEX)
type_implements_nb_matrix_multiply = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_MATRIX_MULTIPLY
)
type_implements_nb_inplace_matrix_multiply = partial(
    type_implements_nb_slot, slot=PyNumberSlots.NB_INPLACE_MATRIX_MULTIPLY
)


def type_implements_tp_iter(obj_type: type) -> bool:
    _, _, _, type_slot = _get_cached_slots(obj_type)
    return has_slot(type_slot, PyTypeSlots.TP_ITER)


def type_implements_tp_iternext(obj_type: type) -> bool:
    _, _, _, type_slot = _get_cached_slots(obj_type)
    return has_slot(type_slot, PyTypeSlots.TP_ITERNEXT)


def type_implements_tp_repr(obj_type: type) -> bool:
    """Check whether obj_type implements the tp_repr slot."""
    _, _, _, type_slot = _get_cached_slots(obj_type)
    return has_slot(type_slot, PyTypeSlots.TP_REPR)


def type_implements_tp_str(obj_type: type) -> bool:
    """Check whether obj_type implements the tp_str slot."""
    _, _, _, type_slot = _get_cached_slots(obj_type)
    return has_slot(type_slot, PyTypeSlots.TP_STR)


def type_implements_tp_call(obj_type: type) -> bool:
    """Check whether obj_type implements the tp_call slot."""
    _, _, _, type_slot = _get_cached_slots(obj_type)
    return has_slot(type_slot, PyTypeSlots.TP_CALL)


def type_implements_tp_descr_set(obj_type: type) -> bool:
    """Check whether obj_type implements the tp_descr_set slot."""
    _, _, _, type_slot = _get_cached_slots(obj_type)
    return has_slot(type_slot, PyTypeSlots.TP_DESCR_SET)


def pyiter_check(obj_type: type) -> bool:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L2891-L2897
    # CPython checks if tp_iternext != _PyObject_NextNotImplemented
    # Dynamo only sets the bit if __next__ is actually defined
    return type_implements_tp_iternext(obj_type)


def pysequence_check(obj_type: type) -> bool:
    """Implements PySequence_Check semantics for VariableTracker objects."""
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1714-L1721
    if issubclass(obj_type, dict):
        return False
    return type_implements_sq_item(obj_type)


def pymapping_check(obj: VariableTracker) -> bool:
    """Implements PyMapping_Check semantics for VariableTracker objects."""
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c (PyMapping_Check)
    return obj.tp_as_mapping.mp_subscript is not None


def pylist_check(obj: VariableTracker) -> bool:
    """Implements PyList_Check semantics for VariableTracker objects."""
    return issubclass(obj.python_type(), list)


def pytuple_check(obj: VariableTracker) -> bool:
    """Implements PyTuple_Check semantics for VariableTracker objects."""
    return issubclass(obj.python_type(), tuple)


def pytuple_checkexact(obj: VariableTracker) -> bool:
    return obj.python_type() is tuple


def pylist_checkexact(obj: VariableTracker) -> bool:
    return obj.python_type() is list


def pyslice_check(obj: VariableTracker) -> TypeIs["SliceVariable"]:
    # ref: https://github.com/python/cpython/blob/v3.13.0/Include/sliceobject.h (PySlice_Check)
    return obj.python_type() is slice


def pydict_check(obj: VariableTracker) -> TypeIs["ConstDictVariable"]:
    # This is a simplified version of the CPython's PyDict_Check function:
    return issubclass(obj.python_type(), dict)


def pydict_checkexact(obj: VariableTracker) -> TypeIs["ConstDictVariable"]:
    return obj.python_type() is dict


# Mirror the frozen/any-dict Check and CheckExact macros in Include/cpython/dictobject.h.
def pyfrozendict_check(obj: VariableTracker) -> TypeIs["FrozenDictVariable"]:
    return torch._has_frozendict and issubclass(obj.python_type(), torch._frozendict)


def pyfrozendict_checkexact(obj: VariableTracker) -> TypeIs["FrozenDictVariable"]:
    return torch._has_frozendict and obj.python_type() is torch._frozendict


def pyanydict_check(
    obj: VariableTracker,
) -> TypeIs["ConstDictVariable | FrozenDictVariable"]:
    return pydict_check(obj) or pyfrozendict_check(obj)


def pyanydict_checkexact(
    obj: VariableTracker,
) -> TypeIs["ConstDictVariable | FrozenDictVariable"]:
    return pydict_checkexact(obj) or pyfrozendict_checkexact(obj)


# Mirror PyODict_CheckExact in Include/cpython/odictobject.h.
def pyodict_checkexact(obj: VariableTracker) -> TypeIs["variables.OrderedDictVariable"]:
    return obj.python_type() is collections.OrderedDict


def pyanyset_check(obj: VariableTracker) -> TypeIs["BaseSetVariable"]:
    return issubclass(obj.python_type(), (set, frozenset))


def pyanyset_checkexact(obj: VariableTracker) -> TypeIs["BaseSetVariable"]:
    # ref: https://github.com/python/cpython/blob/v3.13.0/Include/setobject.h#L28-L29
    return obj.python_type() in (set, frozenset)


def pyset_check(obj: VariableTracker) -> TypeIs["SetVariable"]:
    # ref: https://github.com/python/cpython/blob/v3.13.0/Include/setobject.h#L36-L38
    return issubclass(obj.python_type(), set)


def pyexception_class_check(val: VariableTracker) -> TypeIs["ExceptionTypes"]:
    # Mirror's CPython PyExceptionClass_Check: PyType_Check(x) && PyType_FastSubclass(x, ...)
    # https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Include/pyerrors.h#L60-L62
    if not issubclass(maybe_get_python_type(val), type):
        return False
    return issubclass(val.as_python_constant(), BaseException)


def pyexception_instance_check(val: VariableTracker) -> TypeIs["ExceptionVals"]:
    # Mirror's CPython PyExceptionInstance_Check: PyType_FastSubclass(Py_TYPE(x), ...)
    # https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Include/pyerrors.h#L64-L65
    return issubclass(maybe_get_python_type(val), BaseException)


def mappingproxy_check_mapping(
    tx: "InstructionTranslatorBase", mapping: VariableTracker
) -> None:
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/descrobject.c (mappingproxy_check_mapping)
    if not pymapping_check(mapping) or pylist_check(mapping) or pytuple_check(mapping):
        raise_type_error(
            tx,
            "mappingproxy() argument must be a mapping, not "
            f"{mapping.python_type_name()}",
        )


def pylong_check(obj_type: type) -> bool:
    """Implements PyLong_Check semantics for VariableTracker objects."""
    # ref: https://github.com/python/cpython/blob/v3.13.0/Include/longobject.h#L12-L13
    return issubclass(obj_type, int)


def pyindex_check(obj_type: type) -> bool:
    """Implements _PyIndex_Check semantics for VariableTracker objects."""
    # ref: https://github.com/python/cpython/blob/3.13/Include/internal/pycore_abstract.h#L11-L17
    return type_implements_nb_index(obj_type)


def pycallable_check(obj_type: type) -> bool:
    """Implements PyCallable_Check: type(x)->tp_call != NULL.

    obj_type is the object's Python type (Py_TYPE(x)); a non-NULL tp_call
    slot on it means instances are callable.

    ref: https://github.com/python/cpython/blob/v3.13.0/Objects/call.c#L52-L57
    """
    return type_implements_tp_call(obj_type)


def wrapper_check(obj_type: type) -> bool:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L1306
    return obj_type is types.MethodWrapperType


def pyiter_send(
    tx: "InstructionTranslatorBase", iter_: VariableTracker, arg: VariableTracker
) -> VariableTracker:
    """Implements PyIter_Send semantics for VariableTracker objects.

    ref: https://github.com/python/cpython/blob/51b511d7299f91a458e40d1ea997bd7e6cd3deef/Objects/abstract.c#L2930-L2953
    """

    tp_iternext = iter_.tp_iternext
    if arg.is_constant_none() and tp_iternext is not None:
        return iter_.tp_iternext_impl(tx)
    else:
        return iter_.call_method(tx, "send", [arg], {})


def pymapping_size(
    tx: "InstructionTranslatorBase", obj: "VariableTracker"
) -> "VariableTracker":
    # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/abstract.c#L2308-L2330
    if obj.tp_as_mapping.mp_length:
        return obj.mp_length_impl(tx)

    if obj.tp_as_sequence.sq_length is not None:
        raise_type_error(tx, f"{obj.python_type_name()} is not a mapping")

    raise_type_error(tx, f"object of type {obj.python_type_name()} has no len()")


def generic_size(
    tx: "InstructionTranslatorBase", obj: "VariableTracker"
) -> "VariableTracker":
    # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/abstract.c#L53-L69
    """
    Implements PyObject_Size/PyObject_Length semantics for VariableTracker objects.
    Dispatches to sq_length (sequences) or mp_length (mappings) depending on the VT type.
    """

    if obj.tp_as_sequence.sq_length:
        return obj.sq_length_impl(tx)
    return pymapping_size(tx, obj)


def pyobject_length_hint(
    tx: "InstructionTranslatorBase", obj: VariableTracker, default: int
) -> VariableTracker:
    """Mirrors PyObject_LengthHint: try __len__, then __length_hint__, falling
    back to default for a missing slot, a TypeError raised by the slot, or a
    NotImplemented result.

    ref: https://github.com/python/cpython/blob/v3.13.3/Objects/abstract.c#L88-L150
    """
    from .tensor import SymNodeVariable

    obj_type = maybe_get_python_type(obj)
    if obj.tp_as_sequence.sq_length or obj.tp_as_mapping.mp_length:
        try:
            return generic_size(tx, obj)
        except ObservedException:
            if not issubclass(
                tx.exn_vt_stack.get_raised_exception().python_type(), TypeError
            ):
                raise
            handle_observed_exception(tx)

    if mro_lookup(obj_type, "__length_hint__") is NO_SUCH_SUBOBJ:
        return ConstantVariable.create(default)
    try:
        hint = obj.call_method(tx, "__length_hint__", [], {})
    except ObservedException:
        if not issubclass(
            tx.exn_vt_stack.get_raised_exception().python_type(), TypeError
        ):
            raise
        handle_observed_exception(tx)
        return ConstantVariable.create(default)

    if hint.is_constant_match(NotImplemented):
        return ConstantVariable.create(default)
    hint_type = maybe_get_python_type(hint)
    if not issubclass(hint_type, int):
        if sys.version_info >= (3, 15):
            err_msg = f"{obj.python_qualified_name()}.__length_hint__() must return an int, not {hint.python_qualified_name()}"
        else:
            err_msg = f"__length_hint__ must be an integer, not {hint_type.__name__}"
        raise_type_error(tx, err_msg)
    if sys.version_info >= (3, 15):
        negative_msg = f"{obj.python_qualified_name()}.__length_hint__() must return a non-negative int"
    else:
        negative_msg = "__length_hint__() should return >= 0"
    if isinstance(hint, SymNodeVariable) and isinstance(hint.sym_num, torch.SymInt):
        # Stay symbolic so a size-derived hint does not recompile per size.
        if guard_or_false(hint.sym_num < 0):
            raise_value_error(tx, negative_msg)
        return hint
    hint = specialize_symnode(hint)
    if not hint.is_python_constant():
        # e.g. a compile-time-only id(): cannot be range-checked, so unchecked.
        return hint
    val = pylong_as_ssize_t(tx, hint)
    if val < 0:
        raise_value_error(tx, negative_msg)
    return ConstantVariable.create(val)


def generic_is_true(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyObject_IsTrue.

    https://github.com/python/cpython/blob/c09ccd9c429/Objects/object.c#L2135-L2158

    Resolution order: constants → nb_bool → mp_length/sq_length → truthy.
    """
    from .constant import ConstantVariable
    from .dicts import NNModuleHooksDictVariable

    if obj.is_python_constant():
        if isinstance(obj, NNModuleHooksDictVariable):
            length = obj.mp_length_impl(tx).as_python_constant()
            return ConstantVariable.create(bool(length))
        try:
            return ConstantVariable.create(bool(obj.as_python_constant()))
        except Exception as e:
            raise_observed_exception(type(e), tx, args=[str(e)])

    if obj.tp_as_number.nb_bool:
        return obj.nb_bool_impl(tx)

    try:
        length = generic_size(tx, obj)
        from .tensor import SymNodeVariable

        if isinstance(length, SymNodeVariable):
            return SymNodeVariable.create(tx, length.as_proxy() > 0)
        length_val = length.as_python_constant()
        if length_val < 0:
            raise_observed_exception(
                ValueError, tx, args=["__len__() should return >= 0"]
            )
        return ConstantVariable.create(length_val > 0)
    except ObservedTypeError:
        handle_observed_exception(tx)

    return ConstantVariable.create(True)


_repr_running: set[int] = set()


@contextlib.contextmanager
def repr_guard(obj: VariableTracker) -> Generator[bool]:
    """Py_ReprEnter/Py_ReprLeave: yields True if obj's repr is already running.

    https://github.com/python/cpython/blob/v3.13.3/Objects/object.c#L2803-L2875

    Like CPython, only the tp_repr of containers that can be self-referential
    (list, dict, set, ...) use this, writing their own placeholder on a cycle.
    """
    key = id(obj)
    if key in _repr_running:
        yield True
        return
    _repr_running.add(key)
    try:
        yield False
    finally:
        _repr_running.discard(key)


def generic_repr(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyObject_Repr.

    https://github.com/python/cpython/blob/v3.13.3/Objects/object.c#L745-L778

    Resolution order: tp_repr -> TypeError if the result is not str.
    """
    if obj.tp_repr is None:
        raise_type_error(tx, f"object of type '{obj.python_type_name()}' has no repr")

    result = obj.tp_repr_impl(tx)
    result_type = maybe_get_python_type(result)
    if not issubclass(result_type, str):
        if sys.version_info >= (3, 15):
            err_str = f"{obj.python_qualified_name()}.__repr__() must return a str, not {result.python_qualified_name()}"
        else:
            err_str = f"__repr__ returned non-string (type {result_type.__name__})"
        raise_type_error(tx, err_str)
    return result


def generic_str(
    tx: "InstructionTranslatorBase", obj: "VariableTracker"
) -> "VariableTracker":
    """Mirrors PyObject_Str semantics in Dynamo.

    https://github.com/python/cpython/blob/v3.13.3/Objects/object.c#L781-L829

    Resolution order: str identity check -> tp_str (tp_str_impl) -> tp_repr fallback.
    """
    from ..exc import TorchDynamoException

    if maybe_get_python_type(obj) is str:
        return obj

    try:
        if obj.tp_str:
            result = obj.tp_str_impl(tx)
        else:
            result = generic_repr(tx, obj)
    except TorchDynamoException:
        raise
    except Exception as exc:
        raise_observed_exception(type(exc), tx, args=list(exc.args))

    result_type = maybe_get_python_type(result)
    if not issubclass(result_type, str):
        if sys.version_info >= (3, 15):
            err_str = f"{obj.python_qualified_name()}.__str__() must return a str, not {result.python_qualified_name()}"
        else:
            err_str = f"__str__ returned non-string (type {result_type.__name__})"
        raise_type_error(tx, err_str)
    return result


def object_format(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    format_spec: VariableTracker,
) -> VariableTracker:
    """Mirrors object.__format__: str(obj) for an empty spec, TypeError otherwise.

    https://github.com/python/cpython/blob/v3.13.3/Objects/typeobject.c#L7143-L7157
    """
    if not issubclass(format_spec.python_type(), str):
        raise_type_error(
            tx,
            f"__format__() argument must be str, not {format_spec.python_type_name()}",
        )
    if format_spec.as_python_constant():
        tp_name = get_type_tp_name(obj.python_type())
        msg = f"unsupported format string passed to {tp_name}.__format__"
        raise_type_error(tx, msg)
    return generic_str(tx, obj)


def pyobject_format(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    format_spec: VariableTracker,
) -> VariableTracker:
    if isinstance(obj, (variables.TensorVariable, variables.SymNodeVariable)):
        fmt = "{:" + format_spec.as_python_constant() + "}"
        return variables.StringFormatVariable.create(tx, fmt, [obj], {})
    obj_type = maybe_get_python_type(obj)
    if format_spec.as_python_constant() == "":
        if obj_type is str:
            return obj
        if obj_type is int:
            return generic_str(tx, obj)
    result = obj.call_method(tx, "__format__", [format_spec], {})
    if not issubclass(maybe_get_python_type(result), str):
        msg = f"__format__ must return a str, not {result.python_type_name()}"
        raise_type_error(tx, msg)
    return result


def generic_getitem(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    key: VariableTracker,
) -> VariableTracker:
    """CPython's PyObject_GetItem — dispatch to the type's mp_subscript/sq_item.

    PyObject_GetItem: https://github.com/python/cpython/blob/62a6e898e01/Objects/abstract.c#L155-L206

    CPython checks three branches in order:
      1. tp_as_mapping->mp_subscript  (L161-166)
      2. tp_as_sequence->sq_item      (L168-181) — only if key passes _PyIndex_Check
      3. PyType_Check(o)              (L183-203) — type[int] → GenericAlias/__class_getitem__

    Branch 1 is the common path (list, tuple, dict, range all have mp_subscript).
    Branch 2 fires for types with only sq_item (e.g. deque).
    Branch 3 delegates to mp_subscript_impl for type objects (__class_getitem__).
    """
    obj_type = maybe_get_python_type(obj)
    # Branch 1: mp_subscript
    if obj.tp_as_mapping.mp_subscript:
        return obj.mp_subscript_impl(tx, key)
    # Branch 2: sq_item (only if mp_subscript is absent)
    # CPython: abstract.c L168-181 — _PyIndex_Check(key) → PyNumber_AsSsize_t
    #          → PySequence_GetItem (wraps negative, calls sq_item)
    if obj.tp_as_sequence.sq_item is not None:
        key_type = maybe_get_python_type(key)
        if pyindex_check(key_type):
            key = pynumber_as_ssize_t(tx, key, IndexError)
            return pysequence_getitem(tx, obj, key)
        raise_type_error(
            tx,
            f"{obj_type.__name__} indices must be integers, not {key_type.__name__}",
        )
    # Branch 3: PyType_Check → __class_getitem__ (abstract.c L183-203)
    # In 3.10+ type.__getitem__ sets mp_subscript so this is normally caught
    # by Branch 1, but we check explicitly for safety.
    if issubclass(obj_type, type):
        return obj.mp_subscript_impl(tx, key)
    # CPython: abstract.c L205
    raise_type_error(tx, f"'{obj_type.__name__}' object is not subscriptable")


def pysequence_getitem(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    index: VariableTracker,
) -> VariableTracker:
    """CPython's PySequence_GetItem — always sq_item, never mp_subscript.

    ref: https://github.com/python/cpython/blob/v3.13.3/Objects/abstract.c#L1874-L1902

    Called by PyObject_GetItem branch 2, reversed() fallback, and the old
    iteration protocol.  Wraps negative indices via sq_length before
    dispatching to sq_item.
    """
    sq_item = obj.tp_as_sequence.sq_item
    if sq_item is not None:
        # Negative index wrapping (abstract.c L2175-2183)
        if isinstance(index, ConstantVariable):
            index_val = index.as_python_constant()
            if isinstance(index_val, int) and index_val < 0:
                if obj.tp_as_sequence.sq_length is not None:
                    length = obj.sq_length_impl(tx)
                    index = ConstantVariable.create(
                        index_val + length.as_python_constant()
                    )
        return obj.sq_item_impl(tx, index)

    if obj.tp_as_mapping.mp_subscript is not None:
        raise_type_error(tx, f"'{obj.python_type_name()}' is not a sequence")

    raise_type_error(tx, f"'{obj.python_type_name()}' object does not support indexing")


def pysequence_setitem(
    tx: "InstructionTranslatorBase",
    s: VariableTracker,
    i: VariableTracker,
    o: VariableTracker,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L1926-L1957 (PySequence_SetItem)
    sq_ass_item = s.tp_as_sequence.sq_ass_item
    if sq_ass_item is not None:
        # Negative index wrapping (abstract.c L1944-1952)
        if isinstance(i, ConstantVariable):
            index_val = i.as_python_constant()
            if isinstance(index_val, int) and index_val < 0:
                if s.tp_as_sequence.sq_length is not None:
                    length = s.sq_length_impl(tx)
                    i = ConstantVariable.create(index_val + length.as_python_constant())
        return s.sq_ass_item_impl(tx, i, o)

    if s.tp_as_mapping.mp_ass_subscript is not None:
        raise_type_error(tx, f"'{s.python_type_name()}' is not a sequence")

    raise_type_error(
        tx, f"'{s.python_type_name()}' object does not support item assignment"
    )


def generic_setitem(
    tx: "InstructionTranslatorBase",
    o: VariableTracker,
    key: VariableTracker,
    value: VariableTracker,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L222-L254
    mp_ass_subscript = o.tp_as_mapping.mp_ass_subscript
    if mp_ass_subscript is not None:
        return o.mp_ass_subscript_impl(tx, key, value)

    if o.tp_as_sequence.sq_ass_item is not None:
        key_type = maybe_get_python_type(key)
        if pyindex_check(key_type):
            key_value = pynumber_as_ssize_t(tx, key, err=IndexError)
            return pysequence_setitem(tx, o, key_value, value)
        raise_type_error(
            tx, f"sequence index must be integer, not '{key.python_type_name()}'"
        )
    raise_type_error(
        tx, f"'{o.python_type_name()}' object does not support item assignment"
    )


def pysequence_delitem(
    tx: "InstructionTranslatorBase",
    s: VariableTracker,
    i: VariableTracker,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L1959-L1990

    sq_ass_item = s.tp_as_sequence.sq_ass_item
    if sq_ass_item is not None:
        if isinstance(i, ConstantVariable):
            idx = i.as_python_constant()
            if idx < 0:
                if s.tp_as_sequence.sq_length is not None:
                    length = s.sq_length_impl(tx)
                    i = pynumber_add(tx, i, length)
        return s.sq_ass_item_impl(tx, i, None)

    if s.tp_as_mapping.mp_ass_subscript is not None:
        raise_type_error(tx, f"'{s.python_type_name()}' is not a sequence")

    raise_type_error(
        tx, f"'{s.python_type_name()}' object doesn't support item deletion"
    )


def generic_delitem(
    tx: "InstructionTranslatorBase",
    o: VariableTracker,
    key: VariableTracker,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L256-L288

    mp_ass_subscript = o.tp_as_mapping.mp_ass_subscript
    if mp_ass_subscript is not None:
        return o.mp_ass_subscript_impl(tx, key, None)

    # Heap types always get a tp_as_sequence struct; static types only when
    # they fill one of its slots (int, float, object have none).
    o_type = maybe_get_python_type(o)
    is_heap_type = o_type.__flags__ & Py_TPFLAGS_HEAPTYPE
    if is_heap_type or any(slot is not None for slot in o.tp_as_sequence):
        if pyindex_check(maybe_get_python_type(key)):
            key_value = key.nb_index_impl(tx)
            return pysequence_delitem(tx, o, key_value)
        elif o.tp_as_sequence.sq_ass_item is not None:
            raise_type_error(
                tx, f"sequence index must be integer, not '{key.python_type_name()}'"
            )

    raise_type_error(
        tx, f"'{o.python_type_name()}' object does not support item deletion"
    )


def pynumber_int(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyNumber_Long (int(x) dispatch).

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1520-L1632

    Resolution: nb_int → nb_index → str/bytes/bytearray parsing → TypeError.
    """
    from .constant import ConstantVariable

    # Fast path for int (sub)class instances — mirrors PyLong_Check at the
    # top of PyNumber_Long (abstract.c:1531). Avoids infinite recursion for
    # int subclasses like IntEnum whose __int__ calls int() again.
    if obj.is_python_constant():
        value = obj.as_python_constant()
        if isinstance(value, int) and type(value).__int__ is int.__int__:
            return ConstantVariable.create(int(value))

    if obj.tp_as_number.nb_int is not None:
        res = obj.nb_int_impl(tx)
        if res.python_type() is not int:
            raise_type_error(
                tx,
                f"__int__ returned non-int (type {res.python_type_name()})",
            )
        return res

    if obj.tp_as_number.nb_index is not None:
        return obj.nb_index_impl(tx)

    # String/bytes/bytearray parsing fallback.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1598-L1612
    if obj.is_python_constant() and isinstance(
        obj.as_python_constant(), (str, bytes, bytearray)
    ):
        try:
            return ConstantVariable.create(int(obj.as_python_constant()))
        except ValueError as e:
            raise_observed_exception(ValueError, tx, args=[str(e)])

    raise_type_error(
        tx,
        f"int() argument must be a string, a bytes-like object "
        f"or a real number, not '{obj.python_type_name()}'",
    )


def pylong_from_base(
    tx: "InstructionTranslatorBase", x: VariableTracker, obase: VariableTracker
) -> VariableTracker | None:
    """Mirrors the explicit-base path of long_new_impl (int(x, base)).

    https://github.com/python/cpython/blob/v3.13.0/Objects/longobject.c#L5879-L5922

    The base is resolved via PyNumber_AsSsize_t, which consults __index__, so
    any __index__-able object is accepted. Returns None (graph break) when the
    inputs cannot be resolved to Python constants.
    """
    # base = PyNumber_AsSsize_t(obase, NULL) -> nb_index.
    if obase.is_python_constant() and issubclass(obase.python_type(), int):
        base_vt = obase
    elif obase.tp_as_number.nb_index is not None:
        base_vt = obase.nb_index_impl(tx)
    else:
        raise_type_error(
            tx,
            f"'{obase.python_type_name()}' object cannot be interpreted as an integer",
        )
    if not (base_vt.is_python_constant() and issubclass(base_vt.python_type(), int)):
        return None
    base = base_vt.as_python_constant()
    if (base != 0 and base < 2) or base > 36:
        raise_observed_exception(
            ValueError, tx, args=["int() base must be >= 2 and <= 36, or 0"]
        )
    if not issubclass(x.python_type(), (str, bytes, bytearray)):
        raise_type_error(tx, "int() can't convert non-string with explicit base")
    if not x.is_python_constant():
        return None
    try:
        return ConstantVariable.create(int(x.as_python_constant(), base))
    except ValueError as e:
        raise_observed_exception(ValueError, tx, args=list(e.args))


def pynumber_float(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyNumber_Float (float(x) dispatch).

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1635-L1692

    Resolution: nb_float → nb_index → str parsing → TypeError.
    """
    from .constant import ConstantVariable

    # Fast path: if the value is already a float constant, return it directly.
    # Mirrors PyFloat_CheckExact fast path at the top of PyNumber_Float
    # (abstract.c:1641-1643).
    if obj.is_python_constant() and isinstance(obj.as_python_constant(), float):
        return ConstantVariable.create(float(obj.as_python_constant()))

    if obj.tp_as_number.nb_float is not None:
        res = obj.nb_float_impl(tx)
        if res.python_type() is not float:
            raise_type_error(
                tx,
                f"__float__ returned non-float (type {res.python_type_name()})",
            )
        return res

    # https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1674-L1685
    if obj.tp_as_number.nb_index is not None:
        return obj.nb_index_impl(tx)

    # PyFloat_FromString fallback — handles str and bytes.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1691
    if issubclass(obj.python_type(), (str, bytes)):
        try:
            return ConstantVariable.create(float(obj.as_python_constant()))
        except ValueError as e:
            raise_observed_exception(ValueError, tx, args=[str(e)])

    raise_type_error(
        tx,
        f"float() argument must be a string or a real number, "
        f"not '{obj.python_type_name()}'",
    )


def pyfloat_as_double_macro(obj: VariableTracker) -> float:
    """Mirrors PyFloat_AS_DOUBLE without redispatching __float__.

    https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Include/cpython/floatobject.h#L15-L18
    """
    return float.__float__(obj.as_python_constant())


def pyfloat_as_double(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyFloat_AsDouble.

    https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/floatobject.c#L282-L339

    CPython warns when __float__ returns a strict float subclass; Dynamo
    currently accepts the value without modeling that warning.
    """
    if issubclass(obj.python_type(), float):
        result = obj
    elif obj.tp_as_number.nb_float is not None:
        result = obj.nb_float_impl(tx)
        if result.python_type() is not float:
            # Outer gate mirrors PyFloat_CheckExact; strict subclasses still fall through.
            if not issubclass(result.python_type(), float):
                if sys.version_info >= (3, 15):
                    err_msg = f"{obj.python_qualified_name()}.__float__() must return a float, not {result.python_qualified_name()}"
                else:
                    err_msg = f"{obj.python_type_name()}.__float__ returned non-float (type {result.python_type_name()})"
                raise_type_error(tx, err_msg)
    elif obj.tp_as_number.nb_index is not None:
        index = pynumber_index(tx, obj)
        if index.is_python_constant():
            return ConstantVariable.create(pylong_as_double(tx, index))
        return index.nb_float_impl(tx)
    else:
        raise_type_error(tx, f"must be real number, not {obj.python_type_name()}")

    if result.is_python_constant():
        return ConstantVariable.create(pyfloat_as_double_macro(result))
    return result


def getindex(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    arg: VariableTracker,
) -> VariableTracker:
    """Mirrors typeobject.c::getindex: calls PyNumber_AsSsize_t then tp_as_sequence.sq_length"""
    obj_type = maybe_get_python_type(obj)

    i = pynumber_as_ssize_t(tx, arg, err=OverflowError)
    if i.as_python_constant() < 0:
        if type_implements_sq_length(obj_type):
            length = obj.sq_length_impl(tx)
            i = pynumber_add(tx, i, length)
    return i


def pylong_as_double(tx: "InstructionTranslatorBase", obj: VariableTracker) -> float:
    """Mirrors PyLong_AsDouble.

    https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/longobject.c#L3512-L3543
    """
    if not issubclass(obj.python_type(), int):
        raise_type_error(tx, "an integer is required")
    try:
        # Read the int payload without dispatching subclass overrides.
        return int.__float__(obj.as_python_constant())
    except OverflowError as exc:
        raise_observed_exception(OverflowError, tx, args=list(exc.args))


def pylong_as_ssize_t(tx: "InstructionTranslatorBase", obj: VariableTracker) -> int:
    """Mirrors PyLong_AsSsize_t: requires an int (or subclass).
    values outside the Py_ssize_t range raise OverflowError.

    https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/longobject.c#L576
    """
    # Starting on Python 3.16, this will explicitly require an integer instance
    # https://docs.python.org/3/deprecations/index.html#pending-removal-in-python-3-16
    if not pylong_check(obj.python_type()):
        raise_type_error(tx, "an integer is required")
    # A Py_ssize_t holds no symbol, so a backed SymInt has to specialize here.
    val = specialize_symnode(obj).guard_as_python_constant()
    if not -sys.maxsize - 1 <= val <= sys.maxsize:
        raise_observed_exception(
            OverflowError,
            tx,
            args=["Python int too large to convert to C ssize_t"],
        )
    # A C ssize_t, so a bool or an int subclass comes back as a plain int.
    return int(val)


def pynumber_as_ssize_t(
    tx: "InstructionTranslatorBase",
    item: VariableTracker,
    err: type[Exception] | None = IndexError,
) -> VariableTracker:
    """Mirrors PyNumber_AsSsize_t: _PyNumber_Index(item) then PyLong_AsSsize_t.

    On overflow (value outside the Py_ssize_t range) CPython remaps the
    OverflowError to `err`, or clips to the Py_ssize_t bounds when err is None.

    https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/abstract.c#L1469
    """
    from .tensor import SymNodeVariable

    value = pynumber_index(tx, item)

    # PyLong_AsSsize_t: a symbolic int must be specialized to a concrete
    # ssize_t (with guard) to be usable as a C index.
    if isinstance(value, SymNodeVariable):
        val = value.evaluate_expr(tx.output)
    else:
        val = value.guard_as_python_constant()

    if not isinstance(val, int):
        raise AssertionError("pynumber_index did not return an int-like value")

    if -sys.maxsize - 1 <= val <= sys.maxsize:
        return ConstantVariable.create(int(val))
    if err is None:
        r = sys.maxsize if val > 0 else -sys.maxsize - 1
        return ConstantVariable.create(r)
    raise_observed_exception(
        err,
        tx,
        args=[f"cannot fit '{item.python_type_name()}' into an index-sized integer"],
    )


def pynumber_index(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> "VariableTracker":
    """Mirrors PyNumber_Index (index(x) dispatch)."""

    # An int or subclass never sees its own __index__, then normalizes to an
    # exact int. A SymInt is not constant: nb_index is where it specializes.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1417-L1419
    # https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1456-L1464
    if obj.is_python_constant() and pylong_check(obj.python_type()):
        return ConstantVariable.create(operator.index(obj.as_python_constant()))

    if obj.tp_as_number.nb_index is None:
        raise_type_error(
            tx,
            f"'{obj.python_type_name()}' object cannot be interpreted as an integer",
        )

    result = obj.nb_index_impl(tx)

    if not pylong_check(result.python_type()):
        if sys.version_info >= (3, 15):
            err_msg = f"{obj.python_qualified_name()}.__index__() must return an int, not {result.python_qualified_name()}"
        else:
            err_msg = f"__index__ returned non-int (type {result.python_type_name()})"
        raise_type_error(tx, err_msg)

    if result.python_type() is not int:
        # PyNumber_Index copies strict int subclasses without calling their numeric slots.
        return ConstantVariable.create(
            operator.index(result.guard_as_python_constant())
        )
    return result


def pynumber_tobase(
    tx: "InstructionTranslatorBase", obj: VariableTracker, base: int
) -> VariableTracker | None:
    """Mirrors PyNumber_ToBase (bin/oct/hex dispatch).

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1653-L1666

    Resolves __index__ (raising TypeError if absent), then formats the
    resulting int in the requested base. Returns None (graph break) when the
    index result is not a Python constant.
    """
    index = pynumber_index(tx, obj)
    format_fn = {2: bin, 8: oct, 16: hex}[base]
    return ConstantVariable.create(format_fn(index.guard_as_python_constant()))


def pyiter_next(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> "VariableTracker":
    """
    Implements PyIter_Next / tp_iternext semantics for VariableTracker objects.

    Calls obj.tp_iternext_impl(tx) if the object is an iterator, otherwise raises
    TypeError. StopIteration propagation is left to the caller (mirrors
    CPython's iternext contract where NULL return signals exhaustion).
    """
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L2865

    tp_iternext = obj.tp_iternext
    if tp_iternext is None:
        raise_type_error(tx, f"expected an iterator, got '{obj.python_type_name()}'")

    return obj.tp_iternext_impl(tx)


def pynumber_negative(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyNumber_Negative.

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1375-L1392

    Algorithm:
    1. If type has nb_negative slot, call obj.nb_negative_impl(tx)
    2. Otherwise, raise TypeError
    """

    nb_negative = obj.tp_as_number.nb_negative
    if nb_negative is not None:
        return obj.nb_negative_impl(tx)

    raise_type_error(
        tx,
        f"bad operand type for unary -: '{obj.python_type_name()}'",
    )


def pynumber_positive(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyNumber_Positive.

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1375-L1393

    Algorithm:
    1. If type has nb_positive slot, call obj.nb_positive_impl(tx)
    2. Otherwise, raise TypeError
    """

    nb_positive = obj.tp_as_number.nb_positive
    if nb_positive is not None:
        return obj.nb_positive_impl(tx)

    raise_type_error(
        tx,
        f"bad operand type for unary +: '{obj.python_type_name()}'",
    )


def pynumber_absolute(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyNumber_Absolute.

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1375-L1395

    Algorithm:
    1. If type has nb_absolute slot, call obj.nb_absolute_impl(tx)
    2. Otherwise, raise TypeError
    """

    nb_absolute = obj.tp_as_number.nb_absolute
    if nb_absolute is not None:
        return obj.nb_absolute_impl(tx)

    raise_type_error(
        tx,
        f"bad operand type for abs(): '{obj.python_type_name()}'",
    )


def vt_is_iterable(obj: VariableTracker) -> bool:
    """Check if the object supports iteration (i.e. has tp_iter or sequence protocol)."""
    T = maybe_get_python_type(obj)
    return obj.tp_iter is not None or pysequence_check(T)


def pynumber_invert(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """Mirrors PyNumber_Invert.

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1375-L1394

    Algorithm:
    1. If type has nb_invert slot, call obj.nb_invert_impl(tx)
    2. Otherwise, raise TypeError
    """

    nb_invert = obj.tp_as_number.nb_invert
    if nb_invert is not None:
        return obj.nb_invert_impl(tx)

    raise_type_error(
        tx,
        f"bad operand type for unary ~: '{obj.python_type_name()}'",
    )


# This host-side protocol dispatch and validation has no resumable frame.
@config.patch(nested_graph_breaks=False)
def generic_getiter(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> "VariableTracker":
    """
    Implements PyObject_GetIter semantics for VariableTracker objects.
    Routes to obj.tp_iter_impl(tx), the tp_iter slot on the object's type.
    """

    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L2847-L2870
    # The algorithm for PyObject_GetIter works as follows: Steps:
    # 1. If the object has tp_iter slot, call it and return the result. The
    #    return object must be an iterator (it must have a tp_iternext slot)
    # 2. If the object implements the sequence protocol - implements __getitem__
    #    then create a sequence iterator for the object and return it
    # 3. Otherwise, raise a TypeError

    T = maybe_get_python_type(obj)
    tp_iter = obj.tp_iter
    if tp_iter is not None:
        res = obj.tp_iter_impl(tx)
        res_T = maybe_get_python_type(res)
        if not pyiter_check(res_T):
            if sys.version_info >= (3, 15):
                err_str = f"{obj.python_qualified_name()}.__iter__() must return an iterator, not {res.python_qualified_name()}"
            else:
                err_str = (
                    f"iter() returned non-iterator of type '{res.python_type_name()}'"
                )
            raise_type_error(tx, err_str)
        return res
    elif pysequence_check(T):
        from .builder import SourcelessBuilder

        return SourcelessBuilder.create_internal_user_function(
            polyfills.builtins.sequence_iterator
        ).call_function(tx, [obj], {})
    else:
        raise_type_error(tx, f"'{obj.python_type_name()}' object is not iterable")


# ---------------------------------------------------------------------------
# Binary-op dispatch (CPython's abstract.c: binary_op1 / binary_op)
# https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L927 (binary_op1)
# ---------------------------------------------------------------------------

NB_SLOT_MAPPING = {
    "nb_lshift": PyNumberSlots.NB_LSHIFT,
    "nb_inplace_lshift": PyNumberSlots.NB_INPLACE_LSHIFT,
    "nb_inplace_rshift": PyNumberSlots.NB_INPLACE_RSHIFT,
    "nb_rshift": PyNumberSlots.NB_RSHIFT,
    "nb_or": PyNumberSlots.NB_OR,
    "nb_inplace_or": PyNumberSlots.NB_INPLACE_OR,
    "nb_subtract": PyNumberSlots.NB_SUBTRACT,
    "nb_inplace_subtract": PyNumberSlots.NB_INPLACE_SUBTRACT,
    "nb_add": PyNumberSlots.NB_ADD,
    "nb_inplace_add": PyNumberSlots.NB_INPLACE_ADD,
    "nb_multiply": PyNumberSlots.NB_MULTIPLY,
    "nb_inplace_multiply": PyNumberSlots.NB_INPLACE_MULTIPLY,
    "nb_matrix_multiply": PyNumberSlots.NB_MATRIX_MULTIPLY,
    "nb_inplace_matrix_multiply": PyNumberSlots.NB_INPLACE_MATRIX_MULTIPLY,
    "nb_and": PyNumberSlots.NB_AND,
    "nb_inplace_and": PyNumberSlots.NB_INPLACE_AND,
    "nb_xor": PyNumberSlots.NB_XOR,
    "nb_inplace_xor": PyNumberSlots.NB_INPLACE_XOR,
    "nb_floor_divide": PyNumberSlots.NB_FLOOR_DIVIDE,
    "nb_inplace_floor_divide": PyNumberSlots.NB_INPLACE_FLOOR_DIVIDE,
    "nb_true_divide": PyNumberSlots.NB_TRUE_DIVIDE,
    "nb_inplace_true_divide": PyNumberSlots.NB_INPLACE_TRUE_DIVIDE,
    "nb_remainder": PyNumberSlots.NB_REMAINDER,
    "nb_inplace_remainder": PyNumberSlots.NB_INPLACE_REMAINDER,
    "nb_divmod": PyNumberSlots.NB_DIVMOD,
    "nb_power": PyNumberSlots.NB_POWER,
    "nb_inplace_power": PyNumberSlots.NB_INPLACE_POWER,
}


def is_nb_not_implemented(result: VariableTracker) -> bool:
    return result.is_constant_match(NotImplemented)


def is_python_subtype(w: VariableTracker, v: VariableTracker) -> bool:
    """Check if w's underlying Python type is a subtype of v's (PyType_IsSubtype).

    Uses the MRO, not issubclass, so ABC virtual subclasses do not count.
    """
    try:
        return v.python_type() in w.python_type().__mro__
    except NotImplementedError:
        return False


#   Calling scheme used for binary operations:
#
#   Order operations are tried until either a valid result or error:
#     w.op(v,w)[*], v.op(v,w), w.op(v,w)
#
#   [*] only when Py_TYPE(v) != Py_TYPE(w) && Py_TYPE(w) is a subclass of
#       Py_TYPE(v)


def binary_op1(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    op_slot: str,
) -> VariableTracker:
    """CPython's binary_op1: try v's slot, then w's slot with subclass priority.

    Each VT that participates provides a ``<op_slot>_impl(self, tx, other,
    reverse)`` method. ``reverse=False`` means "self is left operand" (forward,
    e.g. ``__or__``), ``reverse=True`` means "self is right operand" (reverse,
    e.g. ``__ror__``). For built-in types the flag is ignored because their
    slots check both operands symmetrically.

    CPython splits the check into two steps: ``Py_TYPE(v)->tp_as_number !=
    NULL`` (does the type have a number-protocol struct), then read the
    slot pointer (which may itself be NULL).  We collapse both into a
    single :func:`type_implements_nb_slot` query — its bit is set only
    when the specific slot is non-NULL, which already implies
    ``tp_as_number`` is non-NULL.  Treating a missing slot as "no impl"
    is what keeps the base ``VariableTracker.nb_*_impl`` graph-break
    out of the path for types that genuinely lack the slot in C.

    https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L926-L977
    """
    impl_attr = f"{op_slot}_impl"
    nb_slot_bit = NB_SLOT_MAPPING[op_slot]

    v_type = maybe_get_python_type(v)
    w_type = maybe_get_python_type(w)

    v_slot = (
        getattr(type(v), impl_attr, None)
        if type_implements_nb_slot(v_type, nb_slot_bit)
        else None
    )
    w_slot = (
        getattr(type(w), impl_attr, None)
        if type_implements_nb_slot(w_type, nb_slot_bit)
        else None
    )

    # CPython skips slotw if Py_TYPE(w) == Py_TYPE(v) (one C type, one slot
    # function).  In Dynamo two VT subclasses can share a Python type — e.g.
    # ConstantVariable(3) and SymNodeVariable both report ``int`` — yet have
    # different ``nb_*_impl`` methods.  Comparing the slots themselves
    # captures both "literally the same function" (CPython's check) and
    # "different VT subclasses sharing a python_type", so we drop the type
    # equality check.
    if v_slot is w_slot:
        # UDOVs with inheritance may not have the same slot even when the if above is True:
        #    class Derived(set):
        #        ...
        #    class Custom(set):
        #        def __ror__(self, other):
        #            return "reversed"
        # Both Derived and Custom have the same slot but the former inherits it from set
        # TODO(dynamo-team): This is a known bug in the codebase
        w_slot = None

    if v_slot is not None:
        # Subclass priority: if w's Python type is a proper subtype of v's
        # Python type and overrides the slot, try w first (CPython abstract.c:952-960).
        if w_slot is not None and is_python_subtype(w, v):
            # CPython ALWAYS calls the slot with (v, w), even for reverse slots.
            # Since w_slot is a method call, we use reverse=True to indicate w
            # is the right operand, matching CPython's semantics.
            result = w_slot(w, tx, v, True)
            if not is_nb_not_implemented(result):
                return result
            w_slot = None
        result = v_slot(v, tx, w, False)
        if not is_nb_not_implemented(result):
            return result
    if w_slot is not None:
        result = w_slot(w, tx, v, True)
        if not is_nb_not_implemented(result):
            return result
    return ConstantVariable.create(NotImplemented)


def binary_op(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    op_slot: str,
    op_symbol: str,
) -> VariableTracker:
    """CPython's binary_op: binary_op1 + TypeError fallback.
    https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L997-L1020
    """

    result = binary_op1(tx, v, w, op_slot)
    if is_nb_not_implemented(result):
        binop_type_error(tx, v, w, op_symbol)
    return result


def ternary_op(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    z: VariableTracker | None,
    op_slot: str,
    op_name: str,
) -> VariableTracker:
    impl_attr = f"{op_slot}_impl"
    nb_slot_bit = NB_SLOT_MAPPING[op_slot]

    v_type = maybe_get_python_type(v)
    w_type = maybe_get_python_type(w)

    v_slot = (
        getattr(type(v), impl_attr, None)
        if type_implements_nb_slot(v_type, nb_slot_bit)
        else None
    )

    w_slot = (
        getattr(type(w), impl_attr, None)
        if type_implements_nb_slot(w_type, nb_slot_bit)
        else None
    )

    if v_slot is w_slot:
        w_slot = None

    if v_slot:
        if w_slot and is_python_subtype(w, v):
            result = w_slot(w, tx, v, z, True)
            if not is_nb_not_implemented(result):
                return result
            w_slot = None
        result = v_slot(v, tx, w, z, False)
        if not is_nb_not_implemented(result):
            return result
    if w_slot:
        result = w_slot(w, tx, v, z, True)
        if not is_nb_not_implemented(result):
            return result

    if z:
        z_type = maybe_get_python_type(z)
        if type_implements_nb_slot(z_type, nb_slot_bit):
            z_impl_attr = f"{op_slot}_z_impl"
            z_slot = getattr(type(z), z_impl_attr, None)
            if z_slot in (v_slot, w_slot):
                z_slot = None
            if z_slot:
                result = z_slot(z, tx, v, w)
                if not is_nb_not_implemented(result):
                    return result

    if z is None:
        binop_type_error(tx, v, w, op_name)
    else:
        raise_type_error(
            tx,
            f"unsupported operand type(s) for {op_name}: "
            f"'{v.python_type_name()}', '{w.python_type_name()}', '{z.python_type_name()}'",
        )


def ternary_iop(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    z: VariableTracker | None,
    iop_slot: str,
    op_slot: str,
    op_name: str,
) -> VariableTracker:
    v_type = maybe_get_python_type(v)
    if type_implements_nb_slot(v_type, NB_SLOT_MAPPING[iop_slot]):
        impl_attr = f"{iop_slot}_impl"
        slot = getattr(type(v), impl_attr)
        result = slot(v, tx, w, z)
        if not is_nb_not_implemented(result):
            return result

    return ternary_op(tx, v, w, z, op_slot, op_name)


#  Binary in-place operators
#
#    The in-place operators are defined to fall back to the 'normal', non
#    in-place operations, if the in-place methods are not in place.
#
#    - If the left hand object has the appropriate struct members, and they are
#      filled, call the appropriate function and return the result.  No coercion
#      is done on the arguments; the left-hand object is the one the operation
#      is performed on, and it's up to the function to deal with the right-hand
#      object.
#
#    - Otherwise, in-place modification is not supported. Handle it exactly as a
#      non in-place operation of the same kind.


def binary_iop1(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    iop_slot: str,
    op_slot: str,
) -> VariableTracker:
    v_type = maybe_get_python_type(v)

    if type_implements_nb_slot(v_type, NB_SLOT_MAPPING[iop_slot]):
        impl_attr = f"{iop_slot}_impl"
        slot = getattr(type(v), impl_attr)
        result = slot(v, tx, w)
        if not is_nb_not_implemented(result):
            return result

    return binary_op1(tx, v, w, op_slot)


def binary_iop(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    iop_slot: str,
    op_slot: str,
    op_symbol: str,
) -> VariableTracker:
    """CPython's binary_iop: try inplace slot, fallback to binary_op1.

    Combines binary_iop1 + TypeError fallback from binary_iop.
    https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L1229-L1270 (binary_iop1, binary_iop)
    """
    result = binary_iop1(tx, v, w, iop_slot, op_slot)
    if is_nb_not_implemented(result):
        binop_type_error(tx, v, w, op_symbol)
    return result


# add / inplace add needs special handling
def pynumber_add(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
) -> VariableTracker:
    """Implements addition via nb_add / nb_inplace_add with binary_op dispatch."""
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1138-L1155
    result = binary_op1(tx, v, w, "nb_add")
    if not is_nb_not_implemented(result):
        return result

    sq_concat = v.tp_as_sequence.sq_concat
    if sq_concat is not None:
        return v.sq_concat_impl(tx, w)
    binop_type_error(tx, v, w, "+")


def pynumber_inplace_add(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
) -> VariableTracker:
    """Implements in-place addition via nb_inplace_add with binary_iop dispatch."""
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1307-L1328
    result = binary_iop1(tx, v, w, "nb_inplace_add", "nb_add")
    if is_nb_not_implemented(result):
        sq_inplace_concat = v.tp_as_sequence.sq_inplace_concat
        sq_concat = v.tp_as_sequence.sq_concat
        if sq_inplace_concat is not None:
            return v.sq_inplace_concat_impl(tx, w)
        elif sq_concat is not None:
            return v.sq_concat_impl(tx, w)
        else:
            binop_type_error(tx, v, w, "+=")
    return result


# ---------------------------------------------------------------------------
# Multiplication: PyNumber_Multiply / PyNumber_InPlaceMultiply
#
# Multiplication is special because numeric types implement nb_multiply but
# sequence types (list, tuple, str, bytes, bytearray) implement only sq_repeat.
# CPython's PyNumber_Multiply tries nb_multiply first (via binary_op1) and on
# NotImplemented falls back to sq_repeat on either operand.
#
# https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1156-L1193
# ---------------------------------------------------------------------------


def pysequence_repeat(
    tx: "InstructionTranslatorBase",
    seq: VariableTracker,
    n: VariableTracker,
) -> VariableTracker:
    """Mirrors CPython's sequence_repeat helper.

    Validates that ``n`` is index-like, converts it to an int, and dispatches
    to ``seq.sq_repeat_impl(tx, count)``.

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1156-L1174
    """
    n_type = maybe_get_python_type(n)
    if not pyindex_check(n_type):
        raise_type_error(
            tx,
            f"can't multiply sequence by non-int of type '{n.python_type_name()}'",
        )
    count = n.nb_index_impl(tx)
    validate_sequence_repeat_count(tx, count)
    return seq.sq_repeat_impl(tx, count)


def pysequence_inplace_repeat(
    tx: "InstructionTranslatorBase",
    seq: VariableTracker,
    n: VariableTracker,
) -> VariableTracker:
    """pysequence_repeat using sq_inplace_repeat.

    The validation step is identical to ``pysequence_repeat``; only the
    target slot differs.
    """
    n_type = maybe_get_python_type(n)
    if not pyindex_check(n_type):
        raise_type_error(
            tx,
            f"can't multiply sequence by non-int of type '{n.python_type_name()}'",
        )
    count = n.nb_index_impl(tx)
    validate_sequence_repeat_count(tx, count)
    return seq.sq_inplace_repeat_impl(tx, count)


def validate_sequence_repeat_count(
    tx: "InstructionTranslatorBase",
    count: VariableTracker,
) -> None:
    n = count.guard_as_python_constant()
    if n < -sys.maxsize - 1 or n > sys.maxsize:
        raise_observed_exception(
            OverflowError,
            tx,
            args=["cannot fit 'int' into an index-sized integer"],
        )


def pynumber_multiply(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
) -> VariableTracker:
    """Mirrors CPython's PyNumber_Multiply.

    Try nb_multiply via binary_op1; on NotImplemented fall back to sq_repeat
    on either operand.  TypeError if no path works.

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1176-L1193
    """
    result = binary_op1(tx, v, w, "nb_multiply")
    if not is_nb_not_implemented(result):
        return result

    if v.tp_as_sequence.sq_repeat is not None:
        return pysequence_repeat(tx, v, w)
    if w.tp_as_sequence.sq_repeat is not None:
        return pysequence_repeat(tx, w, v)

    raise_type_error(
        tx,
        f"unsupported operand type(s) for *: "
        f"'{v.python_type_name()}' and '{w.python_type_name()}'",
    )


def pynumber_inplace_multiply(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
) -> VariableTracker:
    """Mirrors CPython's PyNumber_InPlaceMultiply.

    Try nb_inplace_multiply / nb_multiply via binary_iop1; on NotImplemented
    fall back to sq_inplace_repeat (preferred), then sq_repeat.

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1330-L1357
    """
    result = binary_iop1(tx, v, w, "nb_inplace_multiply", "nb_multiply")
    if not is_nb_not_implemented(result):
        return result

    if v.tp_as_sequence.sq_inplace_repeat is not None:
        return pysequence_inplace_repeat(tx, v, w)
    if v.tp_as_sequence.sq_repeat is not None:
        return pysequence_repeat(tx, v, w)
    # Cannot mutate w in-place — abstract.c L1348-1352 explicitly avoids
    # sq_inplace_repeat on the right-hand operand.
    if w.tp_as_sequence.sq_repeat is not None:
        return pysequence_repeat(tx, w, v)

    raise_type_error(
        tx,
        f"unsupported operand type(s) for *=: "
        f"'{v.python_type_name()}' and '{w.python_type_name()}'",
    )


def pynumber_matrix_multiply(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
) -> VariableTracker:
    """Mirrors CPython's PyNumber_MatrixMultiply."""
    return binary_op(tx, v, w, "nb_matrix_multiply", "@")


def pynumber_inplace_matrix_multiply(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
) -> VariableTracker:
    """Mirrors CPython's PyNumber_InPlaceMatrixMultiply."""
    return binary_iop(
        tx,
        v,
        w,
        "nb_inplace_matrix_multiply",
        "nb_matrix_multiply",
        "@=",
    )


# ---------------------------------------------------------------------------
# Type-object slot wrappers for ``__mul__`` / ``__rmul__`` / ``__imul__``
#
# These mirror the *type object*'s installation of ``__mul__`` etc. as a
# method, not the operator dispatch.  In CPython the user-visible
# ``int.__mul__`` and ``list.__mul__`` are different functions, each
# generated at type-construction time from ``Objects/typeobject.c``'s
# ``slotdefs[]`` table:
#
#   slotdefs[]:
#     BINSLOT(__mul__, nb_multiply, slot_nb_multiply, "*")    [L10323]
#     SQSLOT (__mul__, sq_repeat,   NULL, wrap_indexargfunc)  [L10419]
#     RBINSLOT(__rmul__, nb_multiply, slot_nb_multiply, "*")  [L10325]
#     SQSLOT (__rmul__, sq_repeat,   NULL, wrap_indexargfunc) [L10421]
#     IBSLOT (__imul__, nb_inplace_multiply, ...)             [L10364]
#     SQSLOT (__imul__, sq_inplace_repeat, NULL, ...)         [L10434]
#
# https://github.com/python/cpython/blob/v3.13.13/Objects/typeobject.c#L10244 (slotdefs[])
# https://github.com/python/cpython/blob/v3.13.13/Objects/typeobject.c#L10412-L10416 (rationale comment)
#
# ``add_operators`` walks ``slotdefs[]`` and inserts a method into the
# type's ``__dict__`` for whichever slot the type fills.  As the comment
# at L10412 notes, types fill at most one of ``nb_multiply`` /
# ``sq_repeat`` per op; nb_* takes priority because its slotdef appears
# first.  ``slot_wrapper_mul``/``slot_wrapper_imul`` reproduce that
# selection so that ``call_method`` routing for direct dunder calls
# (``[1, 2].__mul__(3)``) reaches the correct slot.
#
# Distinct from ``pynumber_multiply`` / ``pynumber_inplace_multiply``, which
# mirror the operator-level algorithm in ``Objects/abstract.c``
# (``PyNumber_Multiply``) — cross-operand subclass priority and the
# ``sq_repeat`` fallback when ``nb_multiply`` returns ``NotImplemented``.
# ---------------------------------------------------------------------------


def slot_wrapper_mul(
    tx: "InstructionTranslatorBase",
    self: VariableTracker,
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    """``self.__mul__(other)`` / ``self.__rmul__(other)`` slot wrapper."""
    nb_multiply = self.tp_as_number.nb_multiply
    if nb_multiply is not None:
        return self.nb_multiply_impl(tx, other, reverse=reverse)
    if self.tp_as_sequence.sq_repeat is not None:
        # SQSLOT for __mul__ and __rmul__ both use ``wrap_indexargfunc`` —
        # the wrapper ignores the reverse flag because sq_repeat takes
        # ``(seq, count)`` regardless of which side ``self`` is on.
        return pysequence_repeat(tx, self, other)
    raise_type_error(
        tx,
        f"unsupported operand type(s) for *: "
        f"'{self.python_type_name()}' and '{other.python_type_name()}'",
    )


def slot_wrapper_imul(
    tx: "InstructionTranslatorBase",
    self: VariableTracker,
    other: VariableTracker,
) -> VariableTracker:
    """``self.__imul__(other)`` slot wrapper.

    When neither ``nb_inplace_multiply`` nor ``sq_inplace_repeat`` is
    installed, the slotdef machinery doesn't generate ``__imul__`` at all
    — but the operator-level fallback in ``slot_nb_inplace_multiply``
    (typeobject.c) does try the non-inplace slot.  We mirror that here so
    method lookups don't graph-break on (e.g.) tuple, even though tuple
    has no ``__imul__`` attribute in standard CPython.
    """
    nb_inplace_multiply = self.tp_as_number.nb_inplace_multiply
    if nb_inplace_multiply is not None:
        return self.nb_inplace_multiply_impl(tx, other)
    if self.tp_as_sequence.sq_inplace_repeat is not None:
        return pysequence_inplace_repeat(tx, self, other)
    return slot_wrapper_mul(tx, self, other)


# ---------------------------------------------------------------------------
# Type-object slot wrappers for ``__add__`` / ``__radd__`` / ``__iadd__``

#   BINSLOT (__add__,  nb_add,      slot_nb_add, "+")           [typeobject.c L10915]
#   RBINSLOT(__radd__, nb_add,      slot_nb_add, "+")           [L10917]
#   SQSLOT  (__add__,  sq_concat,   NULL, wrap_binaryfunc)      [L11017]
#   IBSLOT  (__iadd__, nb_inplace_add, ...)                     [L10960]
#   SQSLOT  (__iadd__, sq_inplace_concat, NULL, ...)            [L11031]
#
# Distinct from ``pynumber_add`` / ``pynumber_inplace_add``, which mirror the
# operator-level ``PyNumber_Add`` (cross-operand priority, sq_concat fallback).
# ---------------------------------------------------------------------------


def slot_wrapper_add(
    tx: "InstructionTranslatorBase",
    self: VariableTracker,
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    """``self.__add__(other)`` / ``self.__radd__(other)`` slot wrapper."""
    nb_add = self.tp_as_number.nb_add
    if nb_add is not None:
        return self.nb_add_impl(tx, other, reverse=reverse)
    # No SQSLOT(__radd__): sq_concat backs only the forward __add__.
    sq_concat = self.tp_as_sequence.sq_concat
    if not reverse and sq_concat is not None:
        return self.sq_concat_impl(tx, other)
    raise_type_error(
        tx,
        f"unsupported operand type(s) for +: "
        f"'{self.python_type_name()}' and '{other.python_type_name()}'",
    )


def slot_wrapper_iadd(
    tx: "InstructionTranslatorBase",
    self: VariableTracker,
    other: VariableTracker,
) -> VariableTracker:
    """``self.__iadd__(other)`` slot wrapper.

    Mirrors ``slot_wrapper_imul``: when neither ``nb_inplace_add`` nor
    ``sq_inplace_concat`` is installed, fall back to the non-inplace slot.
    """
    nb_inplace_add = self.tp_as_number.nb_inplace_add
    if nb_inplace_add is not None:
        return self.nb_inplace_add_impl(tx, other)
    sq_inplace_concat = self.tp_as_sequence.sq_inplace_concat
    if sq_inplace_concat is not None:
        return self.sq_inplace_concat_impl(tx, other)
    return slot_wrapper_add(tx, self, other)


# ---------------------------------------------------------------------------
# tp_richcompare -- comparison dispatch
#
# CPython comparison architecture (Objects/object.c, Objects/typeobject.c):
#
#   a == b  (COMPARE_OP bytecode)
#     -> PyObject_RichCompare(a, b, Py_EQ)
#       -> do_richcompare(a, b, Py_EQ)            # the 4-step algorithm
#         -> type(a)->tp_richcompare(a, b, Py_EQ)  # per-type slot
#
#   a.__eq__(b)  (attribute access)
#     -> type(a)->tp_getattro(a, "__eq__")          # descriptor protocol
#     -> returns wrapper bound to tp_richcompare
#     -> calling wrapper invokes tp_richcompare(a, b, Py_EQ) directly
#
# do_richcompare algorithm (Objects/object.c#L901-L955):
#   1. Subclass priority: if type(b) is a proper subclass of type(a),
#      try type(b)->tp_richcompare(b, a, swapped_op) first
#   2. Forward: type(a)->tp_richcompare(a, b, op)
#   3. Reflected: type(b)->tp_richcompare(b, a, swapped_op)
#   4. Fallback: identity for eq/ne, TypeError for ordering
#
# Dynamo implementation:
#
#   tp_richcompare_impl(self, tx, other, op) -- per-VT slot, analogous to
#     tp_richcompare.  Returns ConstantVariable(NotImplemented) when the
#     type does not handle the comparison.
#
#   generic_richcompare(tx, lhs, rhs, op) -- analogous to do_richcompare.
#     Implements the 4-step algorithm directly using tp_richcompare_impl
#     slots.  If a user comparison method graph-breaks, the Unsupported
#     exception propagates to COMPARE_OP (which has
#     @break_graph_if_unsupported) and runs the comparison eagerly.
#     UDOV.tp_richcompare_impl disables nested graph breaks on the resolved
#     funcvar so the InliningInstructionTranslator does not try to split
#     the inlined user method mid-function.
#
# Two entry points converge on tp_richcompare_impl:
#
#   COMPARE_OP (a == b):
#     -> BuiltinVariable dispatch -> generic_richcompare
#       -> tp_richcompare_impl (4-step: subclass priority, forward, reflected, fallback)
#
#   call_method("__eq__") (a.__eq__(b) in user code):
#     -> base.py call_method -> tp_richcompare_impl directly
#
# The call_method path calls tp_richcompare_impl directly (not
# generic_richcompare) to match CPython semantics: a.__eq__(b) invokes
# the type's tp_richcompare slot without do_richcompare's reflected-
# operand protocol, and may return NotImplemented.
# ---------------------------------------------------------------------------


is_richcompare_not_implemented = is_nb_not_implemented


def python_constant_richcompare_impl(
    self: VariableTracker,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    op: str,
) -> VariableTracker:
    """Constant-fold comparison for types with as_python_constant()."""
    if not self.is_python_constant() or not other.is_python_constant():
        return ConstantVariable.create(NotImplemented)
    self_val = self.as_python_constant()
    other_val = other.as_python_constant()
    try:
        result = getattr(type(self_val), op)(self_val, other_val)
    except TypeError as e:
        raise_observed_exception(TypeError, tx, args=list(e.args))
    return ConstantVariable.create(result)


def python_constant_repr_impl(
    self: VariableTracker,
    tx: "InstructionTranslatorBase",
    fn: Callable[[object], str] = repr,
) -> VariableTracker:
    """Constant-fold tp_repr (or tp_str with fn=str) by calling the real type's slot.

    For VTs wrapping a known Python object whose C repr/str Dynamo does not model.
    """
    value = self.get_real_python_backed_value()
    if value is NO_SUCH_SUBOBJ:
        unimplemented(
            gb_type="repr() on object without a known value",
            context=f"{fn.__name__}() on {self}",
            explanation=f"Dynamo cannot compute {fn.__name__}() of {self.python_type_name()} "
            "because the underlying Python object is not known at trace time.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )
    try:
        return ConstantVariable.create(fn(value))
    except Exception as e:
        raise_observed_exception(type(e), tx, args=list(e.args))


def type_init(
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    """type_init (a class's tp_init): only validates the arguments.

    https://github.com/python/cpython/blob/v3.13.3/Objects/typeobject.c#L3385-L3405
    """
    if len(args) == 1 and kwargs:
        raise_type_error(tx, "type.__init__() takes no keyword arguments")
    if len(args) not in (1, 3):
        raise_type_error(tx, "type.__init__() takes 1 or 3 arguments")
    return ConstantVariable.create(None)


# _Py_SwappedOp: https://github.com/python/cpython/blob/e76aa128fe/Objects/object.c#L987
_REFLECTED_OP: dict[str, str] = {
    "__lt__": "__gt__",
    "__gt__": "__lt__",
    "__le__": "__ge__",
    "__ge__": "__le__",
    "__eq__": "__eq__",
    "__ne__": "__ne__",
}

_OP_STR: dict[str, str] = {
    "__lt__": "<",
    "__le__": "<=",
    "__eq__": "==",
    "__ne__": "!=",
    "__gt__": ">",
    "__ge__": ">=",
}


def generic_richcompare(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    op: str,
) -> VariableTracker:
    """Dynamo's do_richcompare.

    https://github.com/python/cpython/blob/e76aa128fe/Objects/object.c#L994-L1039

    Implements the 4-step algorithm directly using tp_richcompare_impl slots.
    Graph breaks inside user comparison methods propagate to COMPARE_OP
    (which runs eagerly) because UDOV.tp_richcompare_impl disables nested
    graph breaks on the resolved funcvar.
    """
    reflected = _REFLECTED_OP[op]

    try:
        v_type = v.python_type()
    except NotImplementedError:
        v_type = None
    try:
        w_type = w.python_type()
    except NotImplementedError:
        w_type = None

    checked_reverse = False

    # Step 1: subclass priority
    if (
        v_type is not None
        and w_type is not None
        and v_type is not w_type
        and v_type in w_type.__mro__
    ):
        checked_reverse = True
        result = w.tp_richcompare_impl(tx, v, reflected)
        if not is_richcompare_not_implemented(result):
            return result

    # Step 2: forward
    result = v.tp_richcompare_impl(tx, w, op)
    if not is_richcompare_not_implemented(result):
        return result

    # Step 3: reflected (if not already tried)
    if not checked_reverse:
        result = w.tp_richcompare_impl(tx, v, reflected)
        if not is_richcompare_not_implemented(result):
            return result

    # Step 4: fallback
    if op in ("__eq__", "__ne__"):
        identity = vt_identity_compare(v, w)
        if identity is not None:
            if op == "__ne__":
                return ConstantVariable.create(not identity.as_python_constant())
            return identity
        unimplemented(
            gb_type="richcompare identity fallback undetermined",
            context=f"generic_richcompare({v}, {w}, {op})",
            explanation="Cannot determine object identity for comparison fallback.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )
    else:
        raise_type_error(
            tx,
            f"'{_OP_STR[op]}' not supported between instances of "
            f"'{v.python_type_name()}' and '{w.python_type_name()}'",
        )


def generic_richcompare_bool(
    tx: "InstructionTranslatorBase",
    v: VariableTracker,
    w: VariableTracker,
    op: str,
) -> VariableTracker:
    """Dynamo's PyObject_RichCompareBool for eq/ne.

    https://github.com/python/cpython/blob/e76aa128fe/Objects/object.c#L1046-L1080

    Like generic_richcompare, but with an identity shortcut first: if v
    and w are the same Python object, eq is True and ne is False. This
    matters for NaN (nan is nan -> True, but nan == nan -> False). Used by
    container comparisons (list_richcompare, tuplerichcompare) which call
    PyObject_RichCompareBool per element in CPython.
    """
    if op not in ("__eq__", "__ne__"):
        raise AssertionError(f"generic_richcompare_bool only supports eq/ne, got {op}")
    identity = vt_identity_compare(v, w, guard_identity=False)
    if identity is not None and identity.as_python_constant():
        return ConstantVariable.create(op == "__eq__")
    return generic_richcompare(tx, v, w, op)


def _has_intrinsic_hash(value_type: type) -> bool:
    # Mutable types can change __hash__; module instances can change __class__.
    return (
        type_is_immutable(value_type)
        and not issubclass(value_type, types.ModuleType)
        and mro_lookup(value_type, "__hash__") is object.__hash__
    )


def has_unsafe_hash(value: Any) -> bool:
    seen = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        kind = type(item)
        if kind is tuple or kind is frozenset:
            pending.extend(item)
        elif torch._has_frozendict and kind is torch._frozendict:
            for pair in torch._frozendict.items(item):
                pending.extend(pair)
        elif not (
            type_is_immutable(kind)
            and (
                any(kind is literal for literal in common_constant_types)
                or _has_intrinsic_hash(kind)
            )
        ):
            # Mutable types, including enums, can change their stored hashes.
            return True
    return False


def check_hash_inputs(value: Any, *, check_history: bool = False) -> bool:
    """Guard hash inputs and report whether user code may participate in their hash."""
    from .dicts import _guard_nan_key

    found = False

    def visit(item: VariableTracker) -> None:
        nonlocal found
        item = item.realize()
        if isinstance(
            item,
            (
                variables.UserDefinedObjectVariable,
                variables.UserDefinedClassVariable,
            ),
        ):
            found |= not _has_intrinsic_hash(item.python_type())
        elif isinstance(item, ConstantVariable):
            found |= has_unsafe_hash(item.value)
            if check_history:
                _guard_nan_key(item)
        elif check_history and isinstance(
            item, (variables.TensorVariable, variables.PythonModuleVariable)
        ):
            # These instances can change __class__ after their hash was cached.
            found = True

    VariableTracker.visit(visit, value)
    return found


def generic_hash_impl(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> tuple[int, bool]:
    """Internal API: compute hash as (value, is_fake).

    Dispatches to the VT's tp_hash_impl.  Called by generic_hash (which wraps
    the result in a VT), container hash_impls (which propagate is_fake),
    and HashableTracker (which just needs the int).
    """
    return obj.tp_hash_impl(tx)


def portable_hash_capture(tx: "InstructionTranslatorBase") -> bool:
    context = CompileContext.try_get()
    return torch._has_frozendict and (
        tx.output.package is not None
        or tx.export
        or bool(context and context.is_aot_capture)
    )


def check_portable_hash(tx: "InstructionTranslatorBase", obj: VariableTracker) -> None:
    """Check a Python-visible hash before embedding it in a portable artifact."""
    if not portable_hash_capture(tx) or not isinstance(
        obj,
        (
            variables.FrozenDictVariable,
            variables.FrozensetVariable,
            variables.TupleVariable,
            variables.SliceVariable,
            variables.MappingProxyVariable,
            variables.FrozenDataClassVariable,
        ),
    ):
        return

    # Inspect actual hash inputs without rehashing keys or invoking user callbacks.
    pending: list[VariableTracker] = [obj]
    seen: set[int] = set()
    has_frozendict = has_process_local_hash = False
    while pending:
        item = pending.pop().realize()
        if id(item) in seen:
            continue
        seen.add(id(item))
        storage_type = None
        if isinstance(item, variables.FrozenDictVariable):
            storage_type = torch._frozendict
            has_frozendict = True
            pending.extend(key.vt for key in item.items)
            pending.extend(item.items.values())
        elif isinstance(item, variables.MappingProxyVariable):
            pending.append(item.dv_dict)
        elif (
            isinstance(item, variables.FrozenDataClassVariable)
            and item.hash_fields is not None
        ):
            pending.extend(item.hash_fields)
        elif isinstance(item, (variables.TupleVariable, variables.SliceVariable)):
            storage_type = tuple if isinstance(item, variables.TupleVariable) else slice
            pending.extend(item.items)
        elif isinstance(item, variables.FrozensetVariable):
            storage_type = frozenset
            pending.extend(key.vt for key in item.items)
        elif ConstantVariable.is_constant_vt(item):
            leaf = item.value
            kind = type(leaf)
            # A numeric leaf can itself have been folded from a process-dependent hash.
            if not item.is_bytecode_literal and (
                item.source is None
                or not is_from_local_source(item.source, only_allow_input=True)
            ):
                has_process_local_hash = True
            if kind is float or kind is complex:
                has_process_local_hash |= leaf != leaf  # NaNs hash by identity.
            elif kind is str or kind is bytes:
                has_process_local_hash |= bool(leaf)
            else:
                has_process_local_hash |= (
                    leaf is not None and kind is not int and kind is not bool
                )
        else:
            has_process_local_hash = True
        if storage_type is not None and isinstance(
            item, variables.UserDefinedObjectVariable
        ):
            # An override can mix process-specific state into otherwise portable contents.
            has_process_local_hash |= (
                mro_lookup(item.python_type(), "__hash__") is not storage_type.__hash__
            )
        if has_frozendict and has_process_local_hash:
            unimplemented(
                gb_type="Process-dependent frozendict hash in a compiled artifact",
                context="specializing a frozendict hash",
                explanation="The hash can differ in the loading process. Embedding its value would change the result.",
                hints=["Pass the computed hash as an input to the compiled function."],
            )


def generic_hash(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> VariableTracker:
    """User-facing API: mirrors PyObject_Hash, returns a VariableTracker.

    https://github.com/python/cpython/blob/e76aa128fe/Objects/object.c#L1101-L1115

    Read supported identity hashes from their live inputs. Other fake hashes
    may only be used internally, for example as dictionary keys.
    """
    from .builder import SourcelessBuilder
    from .constant import FakeValueKind

    if isinstance(obj, variables.WeakRefVariable):
        # Hashing a live weakref mutates its cache. A direct return can emit the
        # call on the original ref after the graph, without predicting its value.
        source = WeakRefCallSource(obj.source) if obj.source is not None else None
        referent = obj.referent_vt
        if (
            source is not None
            and isinstance(referent, variables.UserDefinedObjectVariable)
            and mro_lookup(klass := type(referent.value), "__hash__") is object.__hash__
            and _can_guard_mro(tx, source)
            and not is_constant_source(source)
            and tx.output.is_root_tracer()
            and tx.output.side_effects.is_empty()
            and not (tx.export or tx.output.package or config.caching_precompile)
        ):
            frame = tx
            while (
                frame.next_instruction.opname == "RETURN_VALUE"
                and not frame.block_stack
            ):
                if frame.parent is None:
                    slot = mro_attr_source(tx, klass, TypeSource(source), "__hash__")
                    if slot is not None:
                        install_guard(slot.make_guard(GuardBuilder.FUNCTION_MATCH))
                    call = CallFunctionNoArgsSource(AttrSource(source.base, "__hash__"))
                    return variables.UnknownVariable(source=call)
                frame = frame.parent
        unimplemented_identity("hashing a weak reference can populate its cached hash")

    if (
        type(obj) is variables.TupleVariable
        and tx.f_code.co_name == "__hash__"
        and tx.f_code.co_argcount
        and portable_hash_capture(tx)
        and isinstance(
            receiver := tx.symbolic_locals.get(tx.f_code.co_varnames[0]),
            variables.FrozenDataClassVariable,
        )
    ):
        receiver.record_hash_fields(tx, obj)
    h, is_fake = generic_hash_impl(tx, obj)
    check_portable_hash(tx, obj)
    if (
        is_fake
        and isinstance(obj, variables.UserDefinedObjectVariable)
        and obj.source
        and not is_constant_source(obj.source)
        and not is_from_skip_guard_source(obj.source)
    ):
        from .lazy import LazyConstantVariable

        klass = type(obj.value)
        if mro_lookup(klass, "__hash__") is object.__hash__ and not any(
            "__hash__" in attrs or "__bases__" in attrs
            for attrs in tx.output.side_effects.store_attr_mutations.values()
        ):
            if not type_is_immutable(klass):
                mro_attr_source(tx, klass, TypeSource(obj.source), "__hash__")
            return LazyConstantVariable.create(h, ObjectHashSource(obj.source))
    if is_fake:
        # Rebinding a native method and hashing it cannot invoke user code.
        # Retain the operand so a graph break can resume with the runtime hash.
        obj = obj.realize()
        method = None
        if type(obj) is variables.BoundBuiltinMethodVariable:
            method = obj
        elif type(obj) is variables.CallMethodVariable:
            method = obj.as_bound_builtin_method(tx)
        return SourcelessBuilder.create_internal_fake_id(
            h, kind=FakeValueKind.HASH, obj=method
        )
    return ConstantVariable.create(h)


def pysequence_contains(
    tx: "InstructionTranslatorBase", obj: "VariableTracker", item: "VariableTracker"
) -> "VariableTracker":
    """
    Implements PySequence_Contains semantics for VariableTracker objects.

    If the object has sq_contains (i.e., __contains__), calls obj.sq_contains_impl(tx, item).
    Otherwise falls back to iterating over obj and comparing each element.
    """
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L2272-L2283
    sq_contains = obj.tp_as_sequence.sq_contains
    if sq_contains is not None:
        return obj.sq_contains_impl(tx, item)
    else:
        # iter fallback handles both __iter__ and __getitem__ sequence protocol cases
        it = generic_getiter(tx, obj)
        return VariableTracker.build(
            tx, polyfills.impl_CONTAINS_OP_fallback
        ).call_function(tx, [item, it], {})


# Metaclasses whose __subclasscheck__ Dynamo can't trace but whose
# behavior we're willing to observe at trace time via Python's issubclass.
# Each entry trades fidelity to the metaclass's side effects (e.g. ABC's
# subclass cache mutation) for coverage of the common case.
_CONSTANT_FOLD_SUBCLASSCHECK_METACLASSES: tuple[type, ...] = (
    abc.ABCMeta,
    torch._C._TensorMeta,  # actually just type.__subclasscheck__, but easier to list it here
    enum.EnumMeta,
)


def guard_mro_identity(
    tx: "InstructionTranslatorBase", klass: type, klass_source: Source | None
) -> None:
    if (
        klass_source is not None
        and not is_constant_source(klass_source)
        and not type_is_immutable(klass)
        and _can_guard_mro(tx, klass_source)
    ):
        install_guard(TypeMROSource(klass_source).make_guard(GuardBuilder.MRO_IDENTITY))


def call_python_type_check(
    tx: "InstructionTranslatorBase",
    cls: VariableTracker,
    arg: VariableTracker,
    name: str,
    hook: types.FunctionType,
) -> VariableTracker:
    # Special method lookup starts at the metaclass, even if cls shadows the name.
    meta = type(cls.as_python_constant())
    source = cls.source and mro_attr_source(tx, meta, TypeSource(cls.source), name)
    result = VariableTracker.build(tx, hook, source).call_function(tx, [cls, arg], {})
    return generic_is_true(tx, result)


def generic_issubclass(
    tx: "InstructionTranslatorBase",
    derived: VariableTracker,
    cls: VariableTracker,
) -> VariableTracker:
    """Mirrors CPython's PyObject_IsSubclass / object_issubclass.

    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L2766-L2823

    This only attempts to replicate object_issubclass, otherwise we delegate to cpython
    """
    derived_py = derived.get_real_python_backed_value()
    cls_py = cls.get_real_python_backed_value()
    if derived_py is NO_SUCH_SUBOBJ or cls_py is NO_SUCH_SUBOBJ:
        unimplemented(
            gb_type="issubclass() with unsupported arguments",
            context=f"issubclass({derived}, {cls})",
            explanation="Arguments to issubclass() must be backed by python values.",
            hints=[
                "Make sure your arguments are types.",
                *graph_break_hints.USER_ERROR,
                *graph_break_hints.SUPPORTABLE,
            ],
        )
    cls_type = maybe_get_python_type(cls)

    if isinstance(derived_py, type):
        guard_mro_identity(tx, derived_py, derived.source)

    # Step 1: PyType_CheckExact fast path — abstract.c L2772
    if cls_type is type:
        try:
            return ConstantVariable.create(
                issubclass(
                    derived_py,  # pyrefly: ignore [bad-argument-type]
                    cls_py,  # pyrefly: ignore [invalid-argument]
                )
            )
        except TypeError as e:
            raise_observed_exception(TypeError, tx, args=list(e.args))

    # Step 2: PEP 604 Union (e.g. ``int | str``) — abstract.c L2779-2781.
    union_types = {types.UnionType}
    if sys.version_info < (3, 14):
        union_types.add(
            typing._UnionGenericAlias  # pyrefly: ignore [missing-attribute]
        )
    if cls_type in union_types:
        # TODO can trace this once TypingVariable is removed
        args = typing.get_args(cls_py)
        cls = VariableTracker.build(tx, args)

    # Step 3: tuple of classes — abstract.c L2783-2799.  Check for
    # TupleVariable instead of tuple to make the type checker happy.
    from .lists import TupleVariable

    if isinstance(cls, TupleVariable):
        for item in cls.items:
            r = generic_issubclass(tx, derived, item)
            if isinstance(r, ConstantVariable) and r.value:
                return ConstantVariable.create(True)
        return ConstantVariable.create(False)

    subclasscheck = mro_lookup(type(cls_py), "__subclasscheck__")
    if (
        isinstance(subclasscheck, types.FunctionType)
        and subclasscheck is not abc.ABCMeta.__subclasscheck__
    ):
        return call_python_type_check(
            tx, cls, derived, "__subclasscheck__", subclasscheck
        )

    # Allowlist short-circuit for Step 4: constant-fold via Python's
    # issubclass for metaclasses whose ``__subclasscheck__`` Dynamo can't
    # trace (see _CONSTANT_FOLD_SUBCLASSCHECK_METACLASSES).  Note that ABCMeta
    # is problematic in particular since it caches registered subclasses.
    # Ideally this should be traced or guarded
    if isinstance(cls_py, type) and issubclass(
        type(cls_py), _CONSTANT_FOLD_SUBCLASSCHECK_METACLASSES
    ):
        try:
            return ConstantVariable.create(
                issubclass(
                    derived_py,  # pyrefly: ignore [bad-argument-type]
                    cls_py,
                )
            )
        except TypeError as e:
            raise_observed_exception(TypeError, tx, args=list(e.args))

    # TypeError gate, mirroring abstract.c L2822 ``recursive_issubclass``:
    # CPython reaches that fallback when ``_PyObject_LookupSpecial`` for
    # ``__subclasscheck__`` returns NULL, and its first action is
    # ``check_class(cls, ...)`` which raises this TypeError.  We check
    # eagerly because Dynamo's ``call_method`` below would graph-break
    # rather than cleanly signal "no such method".
    if not isinstance(cls_py, type):
        raise_type_error(
            tx,
            "issubclass() arg 2 must be a class, a tuple of classes, or a union",
        )

    # Step 4: general case — call ``__subclasscheck__`` on cls's metaclass
    # (abstract.c L2801-2815).  Runs user code on a custom metaclass.
    result = cls.call_method(tx, "__subclasscheck__", [derived], {})

    # Coerce to bool (PyObject_IsTrue, abstract.c L2812).
    return generic_is_true(tx, result)


# ── tp_getattro ──────────────────────────────────────────────────────
#
# Dynamo's PyObject_GetAttr / PyObject_GenericGetAttr.
#
# CPython references:
#   PyObject_GetAttr:        Objects/object.c#L1259-L1283
#   PyObject_GenericGetAttr: Objects/object.c#L1611-L1683
#   _PyType_LookupRef:       Objects/typeobject.c#L5208-L5262
#
# PyObject_GetAttr(obj, name):
#     tp = Py_TYPE(obj)
#     if tp->tp_getattro:
#         return tp->tp_getattro(obj, name)
#     ...
#     raise AttributeError
#
# Dispatch path:
#     LOAD_ATTR / getattr() -> GetAttrBuiltinVariable -> generic_getattr
#         -> obj.tp_getattro_impl(tx, name)
#
# The base VariableTracker.tp_getattro_impl tries object_generic_getattr()
# first (MRO walk + descriptor protocol), falling back to const_getattr
# on _UnhandledDescriptorError.  Callers of object_generic_getattr
# directly must handle _UnhandledDescriptorError at every step (2, 4,
# and 7), not just for unrecognized descriptor types.
#
# VTs with custom tp_getattro (TensorVariable, NNModuleVariable,
# UserDefinedClassVariable, SuperVariable) override tp_getattro_impl.

_NO_DEFAULT = object()


_UnhandledDescriptorError = UnhandledDescriptorError


def mro_lookup(py_type: type, name: str) -> object:
    """Walk py_type.__mro__ to find *name* in the class hierarchy.

    Mirrors CPython's _PyType_LookupRef (Objects/typeobject.c).
    Searches only the class chain (py_type.__mro__), NOT the metaclass
    chain.  Returns the raw descriptor/value from the class __dict__,
    or NO_SUCH_SUBOBJ if not found.
    """
    for value in iter_mro_static_attrs(py_type, name):
        return value
    return NO_SUCH_SUBOBJ


def _mro_entry_source(klass: type, klass_source: Source, idx: int) -> Source:
    r"""Source for ``klass.__mro__[idx]``.

    Entry 0 is spelled as the class itself when it is the class, which it is for
    every MRO CPython computes. A metaclass overriding ``mro()`` can put
    something else there, so check rather than assume.
    """
    base = get_type_mro_no_user_code(klass)[idx]
    if not idx and base is klass:
        return klass_source
    return GetItemSource(TypeMROSource(klass_source), idx)


def _can_guard_mro(tx: "InstructionTranslatorBase", source: Source) -> bool:
    return (
        not tx.output.tracing_context.guards_context.skip_install
        and not is_from_skip_guard_source(source)
    )


def guard_mro_absent(
    tx: "InstructionTranslatorBase",
    klass: type,
    klass_source: Source,
    name: str,
    stop: int,
) -> None:
    """Guard that *name* stays out of the ``__dict__`` of ``klass.__mro__[:stop]``."""
    if not _can_guard_mro(tx, klass_source):
        return
    for idx in range(stop):
        absent_key = (id(klass), idx, name)
        if absent_key in tx.output.guarded_mro_absent_keys:
            continue
        install_guard(
            TypeDictSource(_mro_entry_source(klass, klass_source, idx)).make_guard(
                partial(GuardBuilder.DICT_NOT_CONTAINS, key=name)
            )
        )
        tx.output.guarded_mro_absent_keys.add(absent_key)


def guard_mro_attribute_dispatch(
    tx: "InstructionTranslatorBase", klass: type, klass_source: Source
) -> None:
    # Pin the effective hooks through the raw namespaces. Missing hooks are
    # significant: a same-length reparent can introduce either one.
    for name in ("__getattribute__", "__getattr__"):
        for idx, (base, namespace) in enumerate(iter_mro_static_dicts(klass)):
            if name not in namespace:
                continue
            guard_mro_absent(tx, klass, klass_source, name, idx)
            if not type_is_immutable(base):
                source = DictGetItemSource(
                    TypeDictSource(_mro_entry_source(klass, klass_source, idx)), name
                )
                install_guard(source.make_guard(GuardBuilder.FUNCTION_MATCH))
            break
        else:
            guard_mro_absent(
                tx, klass, klass_source, name, len(get_type_mro_no_user_code(klass))
            )


def mro_attr_source(
    tx: "InstructionTranslatorBase",
    klass: type,
    klass_source: Source,
    name: str,
    *,
    plain_class_attribute: bool = False,
    raw_metadata: bool = False,
) -> "DictGetItemSource | None":
    r"""Source naming the raw descriptor *name* resolves to in ``klass.__mro__``.

    Reading the attribute back as ``klass_source.name`` would go through
    ``type.__getattribute__``, where a data descriptor on the metaclass wins over
    the class chain -- a different object than `mro_lookup` returned. Index the
    owning class's ``__dict__`` instead.

    Guards absence in every skipped class, including a complete MRO miss.
    Returns None on a complete miss; callers decide whether that is an error.
    Use raw_metadata for instance lookup that reads type dictionaries directly,
    even if the metaclass customizes ordinary class attribute access.
    """
    mro = get_type_mro_no_user_code(klass)
    constant_root = is_constant_source(klass_source)
    can_guard = not constant_root and _can_guard_mro(tx, klass_source)
    if can_guard and not type_is_immutable(klass):
        field_lookup = plain_class_attribute and type(klass) is type
        seen = (
            tx.output.guarded_mro_lookup_ids
            if field_lookup
            else tx.output.guarded_mro_type_ids
        )
        if id(klass) not in seen:
            mro_source = TypeMROSource(klass_source)
            install_guard(mro_source.make_guard(GuardBuilder.SEQUENCE_LENGTH))
            first = 1 if type(klass) is type else 0
            skipped_mutable_base = False
            for index in range(first, len(mro)):
                if field_lookup and not type_is_immutable(mro[index]):
                    skipped_mutable_base = True
                else:
                    install_guard(
                        GetItemSource(mro_source, index).make_guard(
                            GuardBuilder.CLASS_MATCH
                        )
                    )
            if skipped_mutable_base:
                # The raw field is guarded below. Also protect the lookup that reached it.
                guard_mro_attribute_dispatch(tx, klass, klass_source)
            seen.add(id(klass))
    for idx, (base, namespace) in enumerate(iter_mro_static_dicts(klass)):
        if not constant_root and not raw_metadata:
            direct = not idx and base is klass
            attr = None
            if has_custom_metaclass_accessor(base, "__dict__"):
                attr = "__dict__"
            elif not direct and has_custom_metaclass_accessor(klass, "__mro__"):
                attr = "__mro__"
            if attr is not None:
                unimplemented(
                    gb_type="Custom metaclass metadata access",
                    context=f"metadata={attr}, name={name}",
                    explanation="Dynamo cannot safely construct a class metadata source "
                    "through custom metaclass accessors.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
        if name not in namespace:
            continue

        # Guard the classes we walked past, so the owner stays the owner if one
        # of them later gains *name*.
        guard_mro_absent(tx, klass, klass_source, name, idx)

        # Different classes can reach the same owner today and be reparented independently.
        cache_key = (id(klass), id(base), name)
        cache = tx.output.mro_source_cache
        if can_guard and cache_key in cache:
            return cache[cache_key]

        source = DictGetItemSource(
            TypeDictSource(_mro_entry_source(klass, klass_source, idx)), name
        )
        if can_guard:
            # An aliased object keeps its first tracker for pending side effects.
            # Pin this live slot if that tracker came from an unguardable constant.
            value = namespace[name]
            effects = tx.output.side_effects
            tracked = effects[value].source if value in effects else None
            if isinstance(tracked, DictGetItemSource) and is_constant_source(tracked):
                install_guard(source.make_guard(GuardBuilder.ID_MATCH))
                return tracked
            cache[cache_key] = source
        return source

    guard_mro_absent(tx, klass, klass_source, name, len(mro))
    return None


def _resolve_descriptor_set(  # noqa: RVT001
    tx: "InstructionTranslatorBase",
    descriptor: object,
    obj: VariableTracker,
    value: VariableTracker | None,
    source: "Source | None",
) -> "VariableTracker | None":
    if isinstance(descriptor, property):
        prop_vt = variables.PropertyVariable(descriptor, source=source)
        return prop_vt.tp_descr_set_impl(tx, obj, value)
    if isinstance(descriptor, types.GetSetDescriptorType):
        gs_vt = variables.GetSetDescriptorVariable(descriptor, source=source)
        return gs_vt.tp_descr_set_impl(tx, obj, value)
    if isinstance(descriptor, types.MemberDescriptorType):
        md_vt = variables.MemberDescriptorVariable(descriptor, source=source)
        return md_vt.tp_descr_set_impl(tx, obj, value, from_attribute=True)
    _tuplegetter = collections._tuplegetter  # pyrefly: ignore[missing-attribute]
    if isinstance(descriptor, _tuplegetter):
        tg_vt = variables.TupleGetterVariable(descriptor, source=source)
        return tg_vt.tp_descr_set_impl(tx, obj, value)
    # Any other type with a non-NULL tp_descr_set, e.g. a descriptor class
    if type_implements_tp_descr_set(type(descriptor)):
        if source is None:
            descr_vt: VariableTracker = variables.UserDefinedObjectVariable(descriptor)
        else:
            descr_vt = VariableTracker.build(tx, descriptor, source)
        return descr_vt.tp_descr_set_impl(tx, obj, value)
    return None


def _can_guard_lookup_hooks(cls: type) -> bool:
    return type(cls) is type or (
        not has_custom_metaclass_accessor(cls, "__mro__")
        and all(
            not has_custom_metaclass_accessor(base, "__dict__")
            for base in get_type_mro_no_user_code(cls)
        )
    )


def guard_slot_bindings(
    tx: "InstructionTranslatorBase", cls: type, cls_source: Source | None, *names: str
) -> None:
    if not cls_source or not _can_guard_mro(tx, cls_source):
        unimplemented_identity("member descriptor bindings for pending slot writes")
    for name in dict.fromkeys(names):
        source = mro_attr_source(tx, cls, cls_source, name, raw_metadata=True)
        if source:
            install_slot_binding_guard(tx, source, name)


def _guard_getattribute(
    tx: "InstructionTranslatorBase", cls: type, source: Source
) -> None:
    if is_constant_source(source):
        return
    hook = mro_attr_source(tx, cls, source, "__getattribute__", raw_metadata=True)
    if hook is not None:
        owner = next(
            base for base, ns in iter_mro_static_dicts(cls) if "__getattribute__" in ns
        )
        if not type_is_immutable(owner):
            install_guard(hook.make_guard(GuardBuilder.ID_MATCH))


def _modeled_class_source(
    tx: "InstructionTranslatorBase", obj: VariableTracker, cls: type
) -> Source:
    if obj.source:
        return TypeSource(obj.source)
    module = sys.modules.get(cls.__module__)
    if module is None or vars(module).get(cls.__name__) is not cls:
        raise _UnhandledDescriptorError(f"No source for mutable type {cls}")
    source = AttrSource(tx.import_source(module.__name__), cls.__name__)
    install_guard(source.make_guard(GuardBuilder.CLASS_MATCH))
    return source


def _is_skipped_constant_property(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    name: str,
) -> bool:
    if type(name) is not str:
        return False
    obj = obj.realize()
    if (
        not variables.ConstantVariable.is_constant_vt(obj)
        or tx.output.side_effects.has_pending_mutation_of_attr(obj, name)
        or obj.lookup_tp_getset_member(name) is not None
    ):
        return False
    type_attr = mro_lookup(obj.python_type(), name)
    if type(type_attr) is not property:
        return False
    # Python getters can have specialized SkipFunctionVariable handlers.
    if isinstance(type_attr.fget, types.FunctionType):
        return False
    prop_source = (
        mro_attr_source(tx, obj.python_type(), TypeSource(obj.source), name)
        if obj.source
        else None
    )
    prop_vt = variables.PropertyVariable.create(type_attr, prop_source)
    fget_vt = prop_vt.tp_getattro_impl(tx, "fget").realize()
    return isinstance(fget_vt, variables.SkipFunctionVariable)


def _resolve_descriptor_get(
    tx: "InstructionTranslatorBase",
    type_attr: object,
    obj: VariableTracker | None,
    class_vt: VariableTracker,
    source: "Source | None",
    name: str,
) -> "VariableTracker | None":
    """Invoke tp_descr_get on a type attribute if it's a descriptor. obj is
    None for access through class_vt itself (C NULL).

    Handles all descriptor types that have dedicated VTs with
    tp_descr_get_impl.  Returns None if type_attr is not a recognized
    descriptor type (plain class variable).
    """
    import types as _types

    from .builder import VariableBuilder

    if isinstance(type_attr, property):
        # The property object lives on the type, not the instance: anchoring it at
        # obj.source would make PropertyVariable's fget source read the *result* of
        # the getter and then ask an int for .fget.
        prop_source = (
            mro_attr_source(tx, obj.python_type(), TypeSource(obj.source), name)
            if obj is not None and obj.source
            else None
        )
        prop_vt = variables.PropertyVariable.create(type_attr, prop_source)
        return prop_vt.tp_descr_get_impl(tx, obj, class_vt)
    if isinstance(type_attr, _types.MemberDescriptorType):
        md_vt = variables.MemberDescriptorVariable.create(type_attr, source)
        return md_vt.tp_descr_get_impl(tx, obj, class_vt, from_attribute=True)
    if isinstance(type_attr, _types.GetSetDescriptorType):
        gs_vt = variables.GetSetDescriptorVariable.create(type_attr, source)
        return gs_vt.tp_descr_get_impl(tx, obj, class_vt)
    _tuplegetter = collections._tuplegetter  # pyrefly: ignore[missing-attribute]
    if isinstance(type_attr, _tuplegetter):
        tg_vt = variables.TupleGetterVariable.create(type_attr, source)
        return tg_vt.tp_descr_get_impl(tx, obj, class_vt)
    if isinstance(type_attr, staticmethod):
        sm_vt = variables.StaticMethodVariable.from_descriptor(
            tx, type_attr, source=source
        )
        return sm_vt.tp_descr_get_impl(tx, obj, class_vt)
    if isinstance(type_attr, classmethod):
        cm_vt = variables.ClassMethodVariable.from_descriptor(
            tx, type_attr, name, source=source
        )
        return cm_vt.tp_descr_get_impl(tx, obj, class_vt)
    if isinstance(type_attr, _types.ClassMethodDescriptorType):
        cmd_vt = variables.ClassMethodDescriptorVariable.create(type_attr, source)
        return cmd_vt.tp_descr_get_impl(tx, obj, class_vt)
    if isinstance(type_attr, _types.WrapperDescriptorType):
        wd_vt = VariableBuilder.create_internal_wrapper_descriptor(
            type_attr, owner=class_vt, source=source
        )
        return wd_vt.tp_descr_get_impl(tx, obj, class_vt)
    if isinstance(type_attr, _types.MethodDescriptorType):
        md_vt = VariableBuilder.create_internal_method_descriptor(
            type_attr, owner=class_vt, source=source
        )
        return md_vt.tp_descr_get_impl(tx, obj, class_vt)
    if isinstance(type_attr, _types.FunctionType):
        if obj is None:
            return VariableBuilder.create_internal_user_function(
                type_attr, source=source
            )
        return variables.UserMethodVariable(
            VariableBuilder.create_internal_user_function(
                type_attr, source=source and AttrSource(source, "__func__")
            ),
            obj,
            source=source,
        )

    return None


# BuiltinFunctionType is intentionally excluded: _resolve_descriptor_get
# does not handle it, so it falls through to _UnhandledDescriptorError
# and generic_getattr's GetAttrVariable fallback.
_METHOD_TYPES = (
    types.FunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
)


def _is_method_type(type_attr: object) -> bool:
    return isinstance(type_attr, _METHOD_TYPES)


def _has_custom_call_method(obj: VariableTracker) -> bool:
    for cls in type(obj).__mro__:
        if cls is VariableTracker:
            return False
        if "call_method" in cls.__dict__:
            return True
    return False


def object_generic_getattr(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    name: str,
) -> VariableTracker:
    """Dynamo's PyObject_GenericGetAttr.

    https://github.com/python/cpython/blob/e76aa128fe/Objects/object.c#L1611-L1683

    Implements the standard attribute lookup algorithm using the VT's
    python_type() for MRO walking, and hooks on the VT for instance dict
    and __getattr__ fallback.

    Steps:
      1. MRO walk on python_type() for type_attr
      2. Data descriptor -> invoke tp_descr_get
      3. Instance dict -> obj.lookup_instance_dict(tx, name)
      4. Non-data descriptor -> invoke tp_descr_get
      5. Plain class variable -> wrap in VT
      6. __getattr__ fallback -> obj.call_getattr_fallback(tx, name)
      7. AttributeError for a known runtime type, or defer to tracker-specific lookup.
    """
    from .user_defined import is_data_descriptor

    py_type = obj.python_type()
    source: Source | None = obj.source and AttrSource(obj.source, name)

    # Step 1: MRO walk.
    type_attr = mro_lookup(py_type, name)

    # Step 2: Data descriptor takes priority over instance dict.
    if type_attr is not NO_SUCH_SUBOBJ and is_data_descriptor(type_attr):
        class_vt = VariableTracker.build(tx, py_type)
        result = _resolve_descriptor_get(tx, type_attr, obj, class_vt, source, name)
        if result is not None:
            return result
        raise _UnhandledDescriptorError(
            f"object_generic_getattr: unhandled data descriptor "
            f"{type(type_attr)} for {name}"
        )

    # Step 3: Instance dict (tp_dictoffset).
    instance_result = obj.lookup_instance_dict(tx, name)
    if instance_result is not None:
        return instance_result

    # Step 4: Non-data descriptor with __get__.
    if type_attr is not NO_SUCH_SUBOBJ and hasattr(type(type_attr), "__get__"):
        # If the VT dispatches this method through call_method (a hand-written
        # override or a tp_methods entry), return a CallMethodVariable that
        # dispatches through call_method instead of inlining the resolved
        # method directly.  This preserves custom tracing logic (side effects,
        # graph nodes, suppression) that MRO-based resolution via
        # UserMethodVariable would bypass.
        if _is_method_type(type_attr) and (
            obj.lookup_tp_method(name) is not None or _has_custom_call_method(obj)
        ):
            return variables.CallMethodVariable(obj, name, source=source)

        class_vt = VariableTracker.build(tx, py_type)
        result = _resolve_descriptor_get(tx, type_attr, obj, class_vt, source, name)
        if result is not None:
            return result
        raise _UnhandledDescriptorError(
            f"object_generic_getattr: unhandled non-data descriptor "
            f"{type(type_attr)} for {name}"
        )

    # Step 5: Plain class variable (no __get__).
    if type_attr is not NO_SUCH_SUBOBJ:
        if (
            source is None
            and obj._cpython_type is py_type
            and not type_is_immutable(py_type)
        ):
            source = mro_attr_source(
                tx, py_type, _modeled_class_source(tx, obj, py_type), name
            )
        return VariableTracker.build(tx, type_attr, source)

    # Step 6: __getattr__ fallback.
    getattr_result = obj.call_getattr_fallback(tx, name)
    if getattr_result is not None:
        return getattr_result

    if type(obj) is variables.OrderedDictVariable or isinstance(
        obj, variables.BaseDictViewVariable
    ):
        raise_observed_exception(
            AttributeError,
            tx,
            args=[f"'{type_qualified_name(py_type)}' object has no attribute '{name}'"],
            kwargs={"name": ConstantVariable.create(name), "obj": obj},
        )

    # Step 7: Attribute not found. With generic tp_getattro, no instance
    # __dict__ and no __getattr__, the MRO walk was the whole lookup, so this
    # is CPython's AttributeError; otherwise signal the caller to fall back.
    if (
        not type.__dict__["__dictoffset__"].__get__(py_type)
        and is_generic_getattr(py_type)
        and mro_lookup(py_type, "__getattr__") is NO_SUCH_SUBOBJ
    ):
        modeled = obj._cpython_type
        flags = type.__dict__["__flags__"].__get__(py_type)
        exact_type = not (flags & Py_TPFLAGS_BASETYPE) or (
            any(py_type is t for t in modeled)
            if isinstance(modeled, tuple)
            else py_type is modeled
        )
        if (
            obj.source
            and (actual_type := tx.output.source_types.get(obj.source)) is not None
        ):
            exact_type = actual_type is py_type
        if exact_type:
            if not type_is_immutable(py_type):
                cls_source = _modeled_class_source(tx, obj, py_type)
                mro_attr_source(tx, py_type, cls_source, name)
                mro_attr_source(tx, py_type, cls_source, "__getattr__")
                _guard_getattribute(tx, py_type, cls_source)
            raise_observed_exception(
                AttributeError,
                tx,
                args=[
                    f"'{get_type_tp_name(py_type)}' object has no attribute '{name}'"
                ],
                kwargs={"name": ConstantVariable.create(name), "obj": obj},
            )

    # Attribute absence was not proven -- signal to the caller to fall back.
    raise _UnhandledDescriptorError(
        f"object_generic_getattr: '{py_type.__name__}' has no attribute '{name}'"
    )


def generic_getattr(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    name: str,
    default: "VariableTracker | object" = _NO_DEFAULT,
    *,
    _attach_error_context: bool = True,
) -> VariableTracker:
    """Dynamo's PyObject_GetAttr: attribute access dispatch.

    Checks side effects for pending attribute mutations, then dispatches
    to obj.tp_getattro_impl(tx, name).  On NotImplementedError, falls back
    to GetAttrVariable (deferred resolution).
    """
    from .user_defined import is_data_descriptor

    # NOTE [Tensor "grad" and "_grad" attr]
    if obj.is_tensor() and name == "_grad":
        name = "grad"

    # Opaque fake wrappers have a different class from the runtime source.
    user_obj = (
        obj
        if default is not _NO_DEFAULT
        and isinstance(obj, variables.UserDefinedObjectVariable)
        and type(obj.value) is not FakeScriptObject
        else None
    )
    if user_obj and user_obj.cls_source:
        if not user_obj.source or _can_guard_lookup_hooks(user_obj.python_type()):
            _guard_getattribute(tx, user_obj.python_type(), user_obj.cls_source)

    # Side effects: check for pending attribute mutations.
    if tx.output.side_effects.has_pending_mutation_of_attr(obj, name):
        if not isinstance(obj, variables.UserDefinedObjectVariable):
            is_module = isinstance(obj, variables.PythonModuleVariable)
            value = tx.output.side_effects.load_attr(obj, name, deleted_ok=is_module)
            if isinstance(value, variables.DeletedVariable):
                if default is _NO_DEFAULT:
                    raise_observed_exception(AttributeError, tx)
                return default  # type: ignore[return-value]
            # A pending store of a descriptor onto a class lands in cls.__dict__,
            # so reading it back has to run tp_descr_get the way type_getattro
            # does -- otherwise `C.h = staticmethod(f); type(C.h)` reports
            # staticmethod instead of function.
            if isinstance(
                value, (variables.StaticMethodVariable, variables.ClassMethodVariable)
            ):
                return value.tp_descr_get_impl(tx, obj, obj)
            return value
        if tx.output.side_effects.has_pending_mutation_of_attr(
            obj, name, AttrMutationKind.INSTANCE_DICT
        ):
            value = tx.output.side_effects.load_attr(obj, name, deleted_ok=True)
            type_attr = obj.lookup_class_mro_attr(name)
            if not isinstance(value, variables.DeletedVariable) and (
                type_attr is NO_SUCH_SUBOBJ or not is_data_descriptor(type_attr)
            ):
                return value

    # A user descriptor must run once; hasattr followed by getattr runs it twice.
    namespace = user_obj.lookup_class_mro_attr("__dict__") if user_obj else None
    if (
        user_obj is not None
        and (
            namespace is NO_SUCH_SUBOBJ
            or isinstance(namespace, types.GetSetDescriptorType)
            or is_data_descriptor(user_obj.lookup_class_mro_attr(name))
        )
    ) or (default is not _NO_DEFAULT and isinstance(obj, variables.NNModuleVariable)):
        try:
            result = generic_getattr(tx, obj, name, _attach_error_context=False)
        except ObservedAttributeError:
            handle_observed_exception(tx)
            if user_obj and (
                user_obj.lookup_class_mro_attr(name) is not NO_SUCH_SUBOBJ
                or user_obj._check_for_getattr() is not None
            ):
                # A descriptor or __getattr__ can raise before the ordinary miss installs guards.
                user_obj.guard_attribute_absence(tx, name)
            return cast(VariableTracker, default)
        if not user_obj or result.is_realized():
            return result
        if (
            user_obj.source
            and result.source == AttrSource(user_obj.source, name)
            and isinstance(namespace, types.GetSetDescriptorType)
            and name in object.__getattribute__(user_obj.value, "__dict__")
        ):
            # A lazy return reads the attribute at runtime; deletion must select the default.
            storage = GenericAttrSource(user_obj.source, "__dict__")
            install_guard(
                storage.make_guard(partial(GuardBuilder.DICT_CONTAINS, key=name))
            )
        elif (
            isinstance(result.source, DictGetItemSource)
            and isinstance(result.source.base, TypeDictSource)
            and result.source.index == name
        ):
            install_guard(result.source.make_guard(GuardBuilder.TYPE_MATCH))
        return result

    # Handle default for getattr(obj, name, default).
    if default is not _NO_DEFAULT:
        if not generic_hasattr_str(tx, obj, name):
            return cast(VariableTracker, default)

    # tp_getset/tp_members are data descriptors: resolve ahead of the VT's
    # tp_getattro so a tp_getattro_impl override need not repeat the consult.
    getset = obj.lookup_tp_getset_member(name)
    if getset is not None and getset.getter is not None:
        result = getset.getter(obj, tx)
        if result is not None:
            return result

    # Core dispatch: call the VT's tp_getattro_impl (tp_getattro).
    source = obj.source and AttrSource(obj.source, name)
    try:
        return obj.tp_getattro_impl(tx, name)
    except ObservedAttributeError:
        if _attach_error_context and default is _NO_DEFAULT:
            error = tx.exn_vt_stack.get_raised_exception()
            if isinstance(error, variables.AttributeErrorVariable):
                error.set_attribute_error_context(name, obj)
        raise
    except AsPythonConstantNotImplementedError:
        raise
    except NotImplementedError:
        return variables.GetAttrVariable(obj, name, source=source)


def generic_hasattr(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    name: VariableTracker,
) -> ConstantVariable:
    """Dynamo's PyObject_HasAttr: validate the name, then delegate.

    https://github.com/python/cpython/blob/848cb25624ab44c9fef2966c777419376b65af1b/Objects/object.c#L1414
    """
    if not issubclass(name.python_type(), str):
        raise_type_error(
            tx, f"attribute name must be string, not '{name.python_type_name()}'"
        )
    attr_name = name.as_python_constant()
    return ConstantVariable.create(generic_hasattr_str(tx, obj, attr_name))


def generic_hasattr_str(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    name: str,
) -> bool:
    """Dynamo's PyObject_GetOptionalAttrString: call tp_getattro, suppress AttributeError.

    CPython has no tp_hasattr slot. hasattr() is PyObject_GetOptionalAttr over
    tp_getattro, so it cannot disagree with getattr();
    https://github.com/python/cpython/blob/848cb25624ab44c9fef2966c777419376b65af1b/Objects/object.c#L1321
    """
    if type(obj).call_obj_hasattr is not VariableTracker.call_obj_hasattr:
        try:
            return obj.call_obj_hasattr(tx, name).as_python_constant()
        except NotImplementedError:
            pass

    try:
        # generic_getattr, not tp_getattro_impl, so pending in-frame stores
        # and tp_getset/tp_members resolve the same way getattr() sees them.
        # A typed GetAttrVariable is built only after a real getattr found the
        # value, so it proves the attribute exists; an untyped one is a
        # deferred read and no evidence, so fall through to the graph break.
        # A lazy VT wraps a real value, and realizing it would install guards
        # on a value hasattr never reads.
        value = generic_getattr(tx, obj, name, _attach_error_context=False)
        if (
            isinstance(value, variables.LazyVariableTracker)
            or not isinstance(value, variables.GetAttrVariable)
            or value.py_type is not None
        ):
            # A lazy read installs no guards, so HASATTR keeps a True answer
            # valid. Skip it when only a user __getattr__ found the name:
            # HASATTR runs the real hasattr() when guards are built, which would
            # call that __getattr__, and it may mutate the object
            # (tempfile._TemporaryFileWrapper caches into __dict__). The traced
            # __getattr__ already guarded its own reads.
            found_by_user_getattr = (
                isinstance(obj, variables.UserDefinedObjectVariable)
                and isinstance(obj._check_for_getattr(), types.FunctionType)
                and inspect.getattr_static(obj.value, name, NO_SUCH_SUBOBJ)
                is NO_SUCH_SUBOBJ
            )
            if (
                obj.source
                and not is_constant_source(obj.source)
                and not found_by_user_getattr
            ):
                install_guard(
                    obj.source.make_guard(
                        functools.partial(GuardBuilder.HASATTR, attr=name)
                    )
                )
            return True
    except ObservedAttributeError:
        tx.exn_vt_stack.clear_current_exception()
        # No CPython analogue. A False answer rests on the attribute staying
        # absent, and nothing else guards that.
        if obj.source and not is_constant_source(obj.source):
            install_guard(
                obj.source.make_guard(
                    functools.partial(GuardBuilder.HASATTR, attr=name)
                )
            )
        return False
    except NotImplementedError:
        pass

    unimplemented(
        gb_type="Unsupported hasattr call",
        context=f"generic_hasattr {obj} {name}",
        explanation=f"Dynamo does not know how to trace the function `{obj.debug_repr()}`",
        hints=[
            f"Avoid calling `hasattr({obj.__class__.__name__}, {name})` in your code.",
            *graph_break_hints.SUPPORTABLE,
        ],
    )


def object_generic_setattr(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    name: VariableTracker,
    value: "VariableTracker | None",
) -> VariableTracker:
    return object_generic_setattr_str(tx, obj, name.as_python_constant(), value)


def object_generic_setattr_str(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    name: str,
    value: "VariableTracker | None",
) -> VariableTracker:
    """Dynamo's PyObject_GenericSetAttr.

    ``value is None`` means delete (CPython passes NULL for __delattr__).

    Steps:
      1. tp_getset/tp_members -> the type's data descriptors, as modeled
      2. Data descriptor -> obj.setattr_descriptor(tx, name, value)
      3. Instance dict
      4. AttributeError
    """

    if (
        torch.distributed.is_available()
        and isinstance(obj, variables.UserDefinedObjectVariable)
        and type(obj.value) is torch.distributed.P2POp
        and (
            tx.output.side_effects.has_pending_mutation_of_attr(obj, name)
            or name in obj.value.__dict__
        )
    ):
        unimplemented(
            gb_type="P2POp mutation",
            context=f"object={obj}, name={name}, value={value}",
            explanation="Dynamo does not support mutating torch.distributed.P2POp instances.",
            hints=[
                "Construct a new torch.distributed.P2POp instead of mutating an existing one inside torch.compile.",
            ],
        )

    if isinstance(obj, variables.UserDefinedObjectVariable):
        guard_mro_identity(tx, obj.value_type, obj.cls_source)
    py_type = maybe_get_python_type(obj)
    getset = obj.lookup_tp_getset_member(name)
    if getset is not None:
        # getset_set's wording; a READONLY tp_members entry keeps
        # PyMember_SetOne's "readonly attribute" from readonly_setter itself.
        if getset.setter is None or (
            isinstance(getset, GetSet) and getset.setter is readonly_setter
        ):
            raise_attribute_error(
                tx,
                f"attribute '{name}' of '{type_qualified_name(py_type)}' objects is not writable",
            )
        else:
            result = getset.setter(obj, tx, value)
            if result is not None:
                return result

    # Heap types can have data descriptors that override instance dict
    if tx.output.side_effects.store_attr_mutations and isinstance(
        obj, variables.UserDefinedObjectVariable
    ):
        tx.output.side_effects.check_slot_mutations(py_type, {name}, write=True)
    attr = mro_lookup(py_type, name)

    if attr is not NO_SUCH_SUBOBJ:
        # The descriptor lives in a class __dict__ along the MRO, so it is
        # sourced by walking it (as the getattr path does).  AttrSource(
        # obj.source, name) would instead name the value it computes.  An
        # object built during tracing has no source, but its class may.
        cls_source = getattr(obj, "cls_source", None) or (
            TypeSource(obj.source) if obj.source else None
        )
        descr_source = (
            mro_attr_source(tx, py_type, cls_source, name) if cls_source else None
        )

        if type(attr) is types.MemberDescriptorType and name != attr.__name__:
            # The descriptor writes its declared slot; replay uses that spelling.
            guard_slot_bindings(tx, py_type, cls_source, name, attr.__name__)
            if mro_lookup(py_type, attr.__name__) is not attr:
                unimplemented_identity("shadowed member descriptor during slot replay")
        result = _resolve_descriptor_set(tx, attr, obj, value, descr_source)
        if result is not None:
            return result

    has_dict = py_type.__dictoffset__ != 0 or isinstance(
        getattr(obj, "value", None), threading.local
    )

    if has_dict is False:
        # _PyObject_GenericSetAttrWithDict: the message depends on whether
        # _PyType_Lookup found anything, then on whether tp_setattro is generic.
        if attr is not NO_SUCH_SUBOBJ:
            raise_attribute_error(
                tx,
                f"'{obj.python_type_name()}' object attribute '{name}' is read-only",
            )
        if py_type.__setattr__ is object.__setattr__:
            raise_attribute_error(
                tx,
                f"'{obj.python_type_name()}' object has no attribute '{name}' and no __dict__ for setting new attributes",
            )
        raise_attribute_error(
            tx,
            f"'{obj.python_type_name()}' object has no attribute '{name}'",
        )
    else:
        se = tx.output.side_effects
        obj = obj.realize()
        if not se.is_attribute_mutation(obj):
            if isinstance(obj, variables.UserDefinedObjectVariable):
                # A user-defined object reaches a write untracked only when it
                # predates tracing but arrived without a source, so there is no
                # way to reload it afterwards and replay the write onto it.
                from ..side_effects import SideEffects

                if SideEffects.cls_supports_mutation_side_effects(type(obj.value)):
                    if obj.source is not None:
                        graph_break_on_untracked_vt(obj, name, value)
                    unimplemented(
                        gb_type="Attribute mutation on an untracked user-defined object",
                        context=f"object={obj}, name={name}, value={value}",
                        explanation="Dynamo cannot replay this mutation after the "
                        "graph: the object predates tracing but has no source to "
                        "reload it from.",
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
            if type(obj) is variables.OrderedDictVariable and not isinstance(
                obj.mutation_type, ValueMutationNew
            ):
                obj.unsupported_instance_state(
                    "attribute mutation",
                    f"cannot replay a change to input attribute {name!r}",
                    hint="Set or delete the attribute outside the compiled region.",
                )
            if obj.is_tensor() or isinstance(obj, variables.PythonModuleVariable):
                # handle_traced_output leaves aliased Tensor outputs untracked
                # (repeated objects, returned inputs): replaying onto them as
                # new objects would be wrong.
                unimplemented(
                    gb_type="setattr() on unsupported type",
                    context=f"setattr({obj}, {name}, {value})",
                    explanation=f"setattr() is not supported on type {obj.python_type_name()}",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            se.track_attribute_mutation_new(obj)

        if value is None:
            # Can only delete attributes that exists
            def raise_missing_attr():
                raise_attribute_error(
                    tx,
                    f"'{obj.python_type_name()}' object has no attribute '{name}'",
                )

            if se.has_pending_mutation_of_attr(obj, name):
                attr = se.load_attr(obj, name, deleted_ok=True)
                if isinstance(attr, variables.DeletedVariable):
                    raise_missing_attr()
            elif not obj.get_dict_vt(tx).contains(name):
                raise_missing_attr()

        se.store_attr(
            obj,
            name,
            variables.DeletedVariable() if value is None else value,
            AttrMutationKind.INSTANCE_DICT,
        )
    return ConstantVariable.create(None)


def generic_setattr(
    tx: "InstructionTranslatorBase",
    obj: VariableTracker,
    name: VariableTracker,
    value: "VariableTracker | None",
) -> VariableTracker:
    """Dynamo's PyObject_SetAttr / PyObject_DelAttr: assignment dispatch.

    Resolves the name to a str and calls the VT's tp_setattro_impl.  Returns
    None (the value of a `setattr()` call), not the stored value.
    """
    obj = obj.realize()
    if value is not None:
        value = value.realize()
    if not issubclass(name.python_type(), str):
        raise_type_error(
            tx,
            f"attribute name must be string, not '{name.python_type_name()}'",
        )
    obj.tp_setattro_impl(tx, name, value)
    return ConstantVariable.create(None)
