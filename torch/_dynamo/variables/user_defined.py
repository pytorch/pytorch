"""
This module contains variable classes for handling user-defined objects in Dynamo's tracing system.

The key classes are:
- UserDefinedVariable: Base class for representing custom Python objects
- UserDefinedClassVariable: Handles Python class objects/types
- UserDefinedObjectVariable: Fallback class for instance objects, with support for method calls,
  attribute access, and other Python object behaviors.
- Specialized subclasses for common patterns:
  - UserDefinedDictVariable: For dict subclasses
  - UserDefinedSetVariable: For set subclasses
  - UserDefinedTupleVariable: For tuple subclasses
  - UserDefinedExceptionObjectVariable: For exception subclasses
  - FrozenDataClassVariable: Special handling of frozen dataclasses

Dynamo specializes to VariableTracker subclasses like FrozenDataClassVariable if available; if no
subclass qualifies, it falls back to UserDefinedObjectVariable.

These classes help Dynamo track and handle arbitrary Python objects during tracing,
maintaining proper semantics while enabling optimizations where possible.
"""

import _collections  # type: ignore[import-not-found]
import builtins
import collections
import contextlib
import dataclasses
import enum
import functools
import inspect
import random
import sys
import threading
import types
import typing
import warnings
import weakref
from collections.abc import Callable, Iterable, Sequence
from typing import Any, cast, TYPE_CHECKING, TypeVar
from typing_extensions import is_typeddict

import torch._dynamo.config
import torch.nn
from torch._C._dynamo import PyNumberSlots
from torch._guards import Source, TracingContext
from torch.utils._ordered_set import OrderedSet
from torch.utils._python_dispatch import is_traceable_wrapper_subclass_type
from torch.utils._pytree import GetAttrKey, is_structseq_class

from .. import config, graph_break_hints, polyfills, variables
from ..bytecode_transformation import create_build_tuple, create_call_function
from ..create_parameter_op import do_not_convert_to_tracable_parameter
from ..device_interface import get_registered_device_interfaces
from ..exc import (
    CompileOnOneRankUnsupported,
    handle_observed_exception,
    ObservedAttributeError,
    raise_attribute_error,
    raise_observed_exception,
    raise_type_error,
    unimplemented,
)
from ..graph_bytecode_inputs import get_external_object_by_index
from ..guards import (
    _set_copy_order,
    _slot_is_set,
    GuardBuilder,
    install_guard,
    install_not_in_instance_dict_guard,
    is_portable_function_guard,
    strip_local_scope,
)
from ..source import (
    AttrSource,
    CallFunctionNoArgsSource,
    DictGetItemSource,
    GenericAttrSource,
    GetItemSource,
    is_constant_source,
    RandomValueSource,
    TypeDictSource,
    TypeMROSource,
    TypeSource,
    UnspecializedParamBufferSource,
)
from ..utils import (
    base_exception_methods,
    check_constant_args,
    check_positional,
    cmp_name_to_op_mapping,
    complex_methods,
    defaultdict_methods,
    deque_iterator,
    deque_methods,
    deque_rev_iterator,
    dict_methods,
    float_methods,
    frozenset_methods,
    get_custom_getattr,
    has_torch_function,
    int_methods,
    is_lru_cache_wrapped_function,
    is_namedtuple_cls,
    is_pybind11_enum_member,
    is_torch_class,
    istype,
    iter_mro_static_dicts,
    list_methods,
    namedtuple_fields,
    no_keywords,
    no_positional,
    object_has_getattribute,
    proxy_args_kwargs,
    raise_args_mismatch,
    set_methods,
    str_methods,
    tensortype_to_dtype,
    tracked_repr,
    tuple_methods,
    unpack_iterable,
    unpatched_nn_module_getattr,
)
from .base import (
    AsPythonConstantNotImplementedError,
    attr_getset,
    AttrMutationKind,
    GetSet,
    maybe_get_python_type,
    Member,
    Method,
    MutationType,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    REPR_ADDRESS_PLACEHOLDER,
    store_attr_mutation,
    unmodeled_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import (
    ComplexConstantVariable,
    ConstantVariable,
    FloatConstantVariable,
    IntConstantVariable,
    StrConstantVariable,
)
from .dicts import ConstDictVariable, FrozenDictVariable, OrderedDictVariable
from .exception import ExceptionVariable
from .hashable import HashableTracker, ordered_key_iteration
from .lists import DequeVariable, ListVariable, TupleVariable
from .object_protocol import (
    _can_guard_lookup_hooks,
    _can_guard_mro,
    _guard_getattribute,
    _mro_entry_source,
    _resolve_descriptor_get,
    generic_is_true,
    guard_mro_absent,
    guard_slot_bindings,
    is_nb_not_implemented,
    mappingproxy_check_mapping,
    mro_attr_source,
    mro_lookup,
    pyanydict_check,
    pyanydict_checkexact,
    pycallable_check,
    pyfrozendict_checkexact,
    pynumber_as_ssize_t,
    pynumber_index,
    repr_guard,
    type_disallows_instantiation,
    type_implements_nb_slot,
    type_implements_sq_inplace_concat,
    type_is_immutable,
)
from .sets import FrozensetVariable, SetVariable


try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # type: ignore[assignment]

try:
    from torch.utils._cxx_pytree import PyTreeSpec
except ImportError:
    PyTreeSpec = type(None)  # type: ignore[misc, assignment]


_SAFE_C_SLOTS: OrderedSet[object] | None = None


def _safe_c_slots() -> OrderedSet[object]:
    """C slot wrappers known to be safe to call at trace time.

    Covers tp_hash and tp_richcompare slots for C extension types, used by
    UDOV's tp_hash_impl and tp_richcompare_impl MRO walks.
    """
    global _SAFE_C_SLOTS
    if _SAFE_C_SLOTS is None:
        import datetime
        import decimal
        import re

        _SAFE_C_SLOTS = OrderedSet()
        for tp in (
            datetime.datetime,
            datetime.date,
            datetime.time,
            datetime.timedelta,
            datetime.timezone,
            decimal.Decimal,
            re.Pattern,
        ):
            _SAFE_C_SLOTS.add(tp.__hash__)
            for dunder in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
                if hasattr(tp, dunder):
                    _SAFE_C_SLOTS.add(getattr(tp, dunder))
    return _SAFE_C_SLOTS


def _normalize_custom_hash(value: int) -> int:
    # slot_tp_hash preserves in-range Py_hash_t values, hashes overflowing
    # integers, and reserves -1 for errors. Bypass int-subclass overrides.
    value = int.__index__(value)
    if not -sys.maxsize - 1 <= value <= sys.maxsize:
        value = int.__hash__(value)
    return -2 if value == -1 else value


def _safe_c_tp_hash_funcs() -> OrderedSet[object]:
    """Backward compat: returns the unified set (hash funcs are a subset)."""
    return _safe_c_slots()


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


_STANDARD_SETATTRS: tuple[Any, ...] = (object.__setattr__, BaseException.__setattr__)
_STANDARD_DELATTRS: tuple[Any, ...] = (object.__delattr__, BaseException.__delattr__)
if sys.version_info < (3, 13):
    # Types that name tp_setattro in their static struct get their own
    # __setattr__/__delattr__ wrappers from PyType_Ready before 3.13, even when
    # the slot is PyObject_GenericSetAttr. BaseException above is the same case.
    _STANDARD_SETATTRS += (
        types.SimpleNamespace.__setattr__,
        types.MethodType.__setattr__,
    )
    _STANDARD_DELATTRS += (
        types.SimpleNamespace.__delattr__,
        types.MethodType.__delattr__,
    )


def is_standard_setattr(val: object) -> bool:
    return val in _STANDARD_SETATTRS


def setattr_hackcheck(
    tx: "InstructionTranslatorBase", obj: VariableTracker, slot_wrapper: Any
) -> None:
    """Reject a receiver whose nearest C-level __setattr__/__delattr__ is not
    *slot_wrapper*'s slot (e.g. `object.__setattr__(cls, ...)`).

    ref: https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L9040-L9086
    """
    name = slot_wrapper.__name__
    standard = _STANDARD_SETATTRS if name == "__setattr__" else _STANDARD_DELATTRS
    for base in obj.python_type().__mro__:
        slot = base.__dict__.get(name)
        if isinstance(slot, types.WrapperDescriptorType):
            if slot is not slot_wrapper and not (
                slot in standard and slot_wrapper in standard
            ):
                raise_observed_exception(
                    TypeError,
                    tx,
                    args=[
                        f"can't apply this {name} to {obj.python_type_name()} object"
                    ],
                )
            return


def is_forbidden_context_manager(ctx: object) -> bool:
    f_ctxs: list[Any] = []

    # pytest >= 8.4 moved RaisesContext into _pytest.raises and renamed it to RaisesExc,
    # also adding RaisesGroup for ExceptionGroup matching. Keep both old and new names
    # in independent try blocks so that one missing symbol doesn't drop the others.
    try:
        from _pytest.raises import RaisesExc, RaisesGroup  # type: ignore[attr-defined]

        f_ctxs.append(RaisesExc)
        f_ctxs.append(RaisesGroup)
    except ImportError:
        pass

    try:
        from _pytest.python_api import RaisesContext  # type: ignore[attr-defined]

        f_ctxs.append(RaisesContext)
    except ImportError:
        pass

    try:
        from _pytest.recwarn import WarningsChecker  # type: ignore[attr-defined]

        f_ctxs.append(WarningsChecker)
    except ImportError:
        pass

    return ctx in f_ctxs


def is_reconstructable_decorator_ctx_manager_clone(
    func: Callable[..., Any], obj_cls: type[Any]
) -> bool:
    return (
        func is torch.utils._contextlib._DecoratorContextManager.clone
        and obj_cls
        in (
            torch.no_grad,
            torch.enable_grad,
            torch.autograd.forward_ad.dual_level,
        )
    ) or (
        func is torch.autograd.grad_mode.inference_mode.clone
        and obj_cls is torch.autograd.grad_mode.inference_mode
    )


def maybe_reconstruct_decorator_ctx_manager_clone(
    tx: "InstructionTranslatorBase",
    func: Callable[..., Any],
    obj: Any,
    obj_source: "Source | None",
    args: "list[VariableTracker]",
    kwargs: "dict[str, VariableTracker]",
    /,
) -> "VariableTracker | None":
    """Reconstruct an allowlisted bound _DecoratorContextManager.clone call.

    The positive allowlist excludes subclasses whose constructor arity is not
    compatible with clone(). inference_mode.clone also requires obj_source so
    self.mode can be guarded rather than baked into the graph. Unsupported
    cases return None for the caller to handle.
    """
    from .builder import SourcelessBuilder

    if (
        args
        or kwargs
        or not is_reconstructable_decorator_ctx_manager_clone(func, obj.__class__)
    ):
        return None
    if func is torch.utils._contextlib._DecoratorContextManager.clone:
        return SourcelessBuilder.create_internal_torch_ctx_manager(
            obj.__class__
        ).call_function(tx, [], {})
    if obj_source is None:
        return None
    mode_var = VariableTracker.build(tx, obj.mode, AttrSource(obj_source, "mode"))
    return SourcelessBuilder.create_internal_torch_ctx_manager(
        obj.__class__
    ).call_function(tx, [mode_var], {})


def is_generic_ctx_manager_cls(cls: type) -> bool:
    # A class is wrapped/entered as a GenericContextWrappingVariable only when
    # its __enter__/__exit__ are plain Python-function methods: GCWV.enter/exit
    # take `.__func__`, which only a regular bound method has. getattr_static
    # (not getattr) inspects the raw descriptor, so staticmethod/classmethod
    # descriptors and C-level slots (threading.Lock, file objects) are rejected
    # -- those fall back to UserDefinedObjectVariable and cleanly graph-break on
    # `with` instead of raising. Used at both wrap sites (VariableBuilder for
    # sourced objects and SideEffects.get_variable_cls for in-trace ones) so a
    # ctx manager wraps identically however it is encountered.
    return (
        inspect.isfunction(inspect.getattr_static(cls, "__enter__", None))
        and inspect.isfunction(inspect.getattr_static(cls, "__exit__", None))
        and not is_forbidden_context_manager(cls)
    )


def is_cython_function(obj: object) -> bool:
    return (
        callable(obj)
        and hasattr(type(obj), "__name__")
        and type(obj).__name__ == "cython_function_or_method"
    )


def is_pydantic_dataclass_cls(value: object) -> bool:
    return (
        inspect.isclass(value)
        and dataclasses.is_dataclass(value)
        and "__is_pydantic_dataclass__" in getattr(value, "__dict__", {})
    )


# Types whose instances are data descriptors (have __get__ + (__set__ or __delete__)).
# CPython invokes data descriptors found on the type MRO *before* checking
# the instance __dict__.  This set is used by is_data_descriptor for a fast
# O(1) check before walking a descriptor type's MRO.
KNOWN_DATA_DESCRIPTOR_TYPES: frozenset[type] = frozenset(
    {
        property,
        _collections._tuplegetter,
        types.MemberDescriptorType,
        types.GetSetDescriptorType,
    }
)

# A metaclass whose MRO resolves __getattribute__ to anything else replaces
# type_getattro, including one that only inherits the override.
_type_getattribute = type.__getattribute__


def is_data_descriptor(obj: object) -> bool:
    """Return True if *obj* is a data descriptor (has __get__ and (__set__ or __delete__))."""
    tp = type(obj)
    if type(tp) is type and tp in KNOWN_DATA_DESCRIPTOR_TYPES:
        return True
    return mro_lookup(tp, "__get__") is not NO_SUCH_SUBOBJ and (
        mro_lookup(tp, "__set__") is not NO_SUCH_SUBOBJ
        or mro_lookup(tp, "__delete__") is not NO_SUCH_SUBOBJ
    )


def is_hashable(obj: object) -> bool:
    try:
        hash(obj)
        return True
    except TypeError:
        return False


class UserDefinedVariable(VariableTracker):
    value: object

    def _maybe_get_baseclass_method(self, name: str) -> Any:
        """Get method from the base class if not overridden in value's __dict__."""
        if name not in getattr(self.value, "__dict__", {}):
            try:
                return inspect.getattr_static(type(self.value), name)
            except AttributeError:
                pass
        return None


class UserDefinedClassVariable(UserDefinedVariable):
    # pyrefly: ignore[bad-override]
    value: type[object]

    tp_getset = {
        "__name__": attr_getset("__name__", lambda vt: vt.value),
        "__qualname__": attr_getset("__qualname__", lambda vt: vt.value),
        "__module__": attr_getset("__module__", lambda vt: vt.value),
        "__doc__": attr_getset("__doc__", lambda vt: vt.value),
        # missing:
        # "__bases__": GetSet(...),
        # "__mro__": GetSet(...),
        # "__abstractmethods__": GetSet(...),
        # "__dict__": GetSet(...),
        # "__text_signature__": GetSet(...),
        # "__annotations__": GetSet(...),
        # "__annotate__": GetSet(...),
        # "__type_params__": GetSet(...),
    }

    def __init__(self, value: type[object], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value
        # Used when we materialize class.__dict__ to a MappingProxyObject. In
        # this case, we don't want to allow mutation in the class because there
        # is no way to reflect it in the created MappingProxyVariable.
        self.ban_mutation = False

    @classmethod
    def create_new(cls, value: type[object]) -> "UserDefinedClassVariable":
        return cls(value, mutation_type=ValueMutationNew())

    def tp_setattro_impl(
        self,
        tx: "InstructionTranslatorBase",
        name: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        if self.ban_mutation:
            unimplemented(
                gb_type="Class attribute mutation when the __dict__ was already materialized",
                context=str(self.value),
                explanation="Dynamo does not support tracing mutations on a class when its __dict__ is materialized",
                hints=graph_break_hints.SUPPORTABLE,
            )
        mod = getattr(self.value, "__module__", None) or ""
        if mod == "torch" or mod.startswith(("torch.", "torch_")):
            # Writing a class attribute of a torch-owned class mutates library
            # state for every user of it, not just the compiled region.
            unimplemented(
                gb_type="Class attribute mutation on a torch-owned class",
                context=f"class={self.value}, name={name}, value={value}",
                explanation="Dynamo does not support mutating attributes of "
                "classes owned by torch.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return super().tp_setattro_impl(tx, name, value)

    def get_id_guard_type(self) -> Callable[..., Any] | None:
        if self.source:
            return GuardBuilder.CLASS_MATCH
        return None

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        if self.source:
            try:
                install_guard(self.source.make_guard(GuardBuilder.CLASS_MATCH))
                return hash(self.value), False
            except NotImplementedError:
                pass
        return hash(self.value), True

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        from .constant import ConstantVariable

        if not hasattr(other, "value"):
            return ConstantVariable.create(NotImplemented)
        if op in ("__eq__", "__ne__"):
            try:
                result = (
                    (self.value == other.value)
                    if op == "__eq__"
                    else (self.value != other.value)
                )
                return ConstantVariable.create(result)
            except Exception:
                return ConstantVariable.create(NotImplemented)
        return ConstantVariable.create(NotImplemented)

    def as_python_constant(self) -> type[object]:
        return self.value

    def as_proxy(self) -> object:
        return self.value

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.value})"

    @staticmethod
    @functools.cache
    def _constant_fold_classes() -> set[type[object]]:
        return {
            torch.device,
            torch.finfo,
            torch.iinfo,
            torch.Size,
        }

    @staticmethod
    @functools.cache
    def _in_graph_classes() -> set[type[object]]:
        _in_graph_class_list = {
            torch.Tensor,
            torch.cuda.FloatTensor,  # type: ignore[attr-defined]
            torch.cuda.DoubleTensor,  # type: ignore[attr-defined]
            torch.cuda.HalfTensor,  # type: ignore[attr-defined]
            torch.cuda.BFloat16Tensor,  # type: ignore[attr-defined]
            torch.cuda.ByteTensor,  # type: ignore[attr-defined]
            torch.cuda.CharTensor,  # type: ignore[attr-defined]
            torch.cuda.IntTensor,  # type: ignore[attr-defined]
            torch.cuda.ShortTensor,  # type: ignore[attr-defined]
            torch.cuda.LongTensor,  # type: ignore[attr-defined]
            torch.Stream,
            torch.Event,
        }
        if hasattr(torch, "hpu"):
            _in_graph_class_list.update(
                {
                    torch.hpu.Stream,
                    torch.hpu.Event,
                }
            )

        for _, device_interface in get_registered_device_interfaces():
            stream_class = getattr(device_interface, "Stream", None)
            if isinstance(stream_class, type) and issubclass(
                stream_class, torch.Stream
            ):
                _in_graph_class_list.add(stream_class)

            event_class = getattr(device_interface, "Event", None)
            if isinstance(event_class, type) and issubclass(event_class, torch.Event):
                _in_graph_class_list.add(event_class)

        return set(tensortype_to_dtype.keys()) | _in_graph_class_list

    @staticmethod
    def _is_privateuse1_tensor_class(value: type[object]) -> bool:
        privateuse1_module = getattr(
            torch, torch._C._get_privateuse1_backend_name(), None
        )
        return privateuse1_module is not None and any(
            value is getattr(privateuse1_module, tensor_type.__name__, None)
            for tensor_type in tensortype_to_dtype
        )

    @staticmethod
    @functools.cache
    def supported_c_new_functions() -> set[Any]:
        exceptions: set[Any] = {
            getattr(builtins, name).__new__
            for name in dir(builtins)
            if isinstance(getattr(builtins, name), type)
            and issubclass(getattr(builtins, name), BaseException)
        }
        c_new_fns: set[Any] = {
            object.__new__,
            dict.__new__,
            set.__new__,
            frozenset.__new__,
            tuple.__new__,
            list.__new__,
            int.__new__,
            float.__new__,
            complex.__new__,
            str.__new__,
            bytes.__new__,
            collections.deque.__new__,
            types.SimpleNamespace.__new__,
        }
        if torch._has_frozendict:
            c_new_fns.add(torch._frozendict.__new__)
        return c_new_fns.union(exceptions)

    @staticmethod
    def is_supported_new_method(value: object) -> bool:
        if not is_hashable(value):
            return False
        if value in UserDefinedClassVariable.supported_c_new_functions():
            return True
        # Structseq types each define their own C tp_new.
        owner = getattr(value, "__self__", None)
        return isinstance(owner, type) and is_structseq_class(owner)

    def can_constant_fold_through(self) -> bool:
        if self.value in self._constant_fold_classes():
            return True
        # Enum class calls (e.g., Color(1)) are value lookups that return
        # existing singleton members, so they can always be constant-folded.
        return isinstance(self.value, type) and issubclass(self.value, enum.Enum)

    def lookup_cls_mro_attr(self, name: str) -> object:
        """Walk cls.__mro__ only (not the metaclass chain) to find *name*."""
        return mro_lookup(self.value, name)

    def get_source_by_walking_mro(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> DictGetItemSource:
        source = self.source
        if source is None:
            raise RuntimeError("get_source_by_walking_mro requires source")

        out_source = mro_attr_source(tx, self.value, source, name)
        if out_source is None:
            raise RuntimeError(f"Attribute {name} not found in MRO of {self.value}")
        return out_source

    def lookup_metaclass_attr(self, name: str) -> object:
        """Walk type(cls).__mro__ (the metaclass chain) to find *name*."""
        return mro_lookup(type(self.value), name)

    def nb_bool_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> "VariableTracker":
        from .constant import ConstantVariable

        # bool() on a class consults the metaclass __bool__.
        # If the metaclass is the default `type`, all classes are truthy.
        metaclass = type(self.value)
        if hasattr(metaclass, "__bool__") and metaclass is not type:
            return self.call_method(tx, "__bool__", [], {})
        return ConstantVariable.create(True)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L2379-L2408
        metaclass = type(self.value)
        if metaclass is type or metaclass.__repr__ is type.__repr__:
            return VariableTracker.build(tx, repr(self.value))

        type_attr = self.lookup_metaclass_attr("__repr__")
        if type_attr is None:
            raise_type_error(tx, "'NoneType' object is not callable")
        return self.call_method(tx, "__repr__", [], {})

    def tp_str_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # type has no tp_str of its own: unless the metaclass defines __str__,
        # this is object_str, which calls tp_repr.
        metaclass = type(self.value)
        if metaclass.__str__ is object.__str__:
            return super().tp_str_impl(tx)

        type_attr = self.lookup_metaclass_attr("__str__")
        if type_attr is None:
            raise_type_error(tx, "'NoneType' object is not callable")
        return self.call_method(tx, "__str__", [], {})

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # CPython's type.__or__ implements _Py_union_type_or (type unions).
        try:
            other_val = other.as_python_constant()
        except NotImplementedError:
            return VariableTracker.build(tx, NotImplemented)
        # pyrefly: ignore[bad-argument-count]
        result = type(self.value).__or__(self.value, other_val)
        if result is NotImplemented:
            return VariableTracker.build(tx, NotImplemented)
        return VariableTracker.build(tx, result)

    def pending_setattr_owner(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker | None:
        """The class in this class's MRO whose pending setattr of *name* a lookup
        sees, or None.

        In eager the store would already be in that class's ``__dict__``, so it
        wins unless a class earlier in the MRO defines *name*. The classes walked
        past and the owner's place in the MRO are guarded to keep it that way, as
        ``__bases__`` can be reassigned between calls.
        """
        side_effects = tx.output.side_effects
        for idx, (klass, namespace) in enumerate(iter_mro_static_dicts(self.value)):
            if klass is self.value:
                klass_vt = self
            elif klass in side_effects:
                klass_vt = side_effects[klass]
            else:
                klass_vt = None
            if klass_vt is not None and side_effects.has_pending_mutation_of_attr(
                klass_vt, name
            ):
                if self.source is not None:
                    guard_mro_absent(tx, self.value, self.source, name, idx)
                    if klass_vt is not self:
                        mro_entry = GetItemSource(TypeMROSource(self.source), idx)
                        install_guard(mro_entry.make_guard(GuardBuilder.CLASS_MATCH))
                return klass_vt
            if name in namespace:
                return None
        return None

    def getattr_needs_tracing(self, tx: "InstructionTranslatorBase", name: str) -> bool:
        """Whether a real ``getattr`` cannot stand in for tracing the lookup.

        It would run a user-defined ``__get__`` at trace time and bake its result
        into the graph, or miss a setattr still pending in this frame.
        """
        cls_attr = self.lookup_cls_mro_attr(name)
        descr_get = inspect.getattr_static(type(cls_attr), "__get__", None)
        if isinstance(descr_get, types.FunctionType):
            return True
        return self.pending_setattr_owner(tx, name) is not None

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        source = AttrSource(self.source, name) if self.source is not None else None

        # --- Dynamo-specific pre-checks ---

        # Custom metaclasses that override __getattribute__ replace the entire
        # lookup algorithm; bail out for those. Standard metaclasses (ABCMeta,
        # EnumType, etc.) that don't override __getattribute__ use
        # type.__getattribute__ which is the algorithm we implement below.
        metacls = type(self.value)
        if self.lookup_metaclass_attr("__getattribute__") is not _type_getattribute:
            unimplemented(
                gb_type="Custom metaclass with __getattribute__",
                context=f"type({self.value}) = {metacls}",
                explanation="Dynamo does not trace attribute access on classes whose "
                "metaclass overrides __getattribute__",
                hints=graph_break_hints.SUPPORTABLE,
            )

        # ---- CPython type_getattro algorithm ----
        # https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L5417-L5505
        # 1. meta_attr = lookup name in type(cls).__mro__  (metaclass chain)
        # 2. if meta_attr is a DATA descriptor → invoke
        # 3. cls_attr = lookup name in cls.__mro__  (class chain)
        # 4. if cls_attr has __get__ → invoke cls_attr.__get__(None, cls)
        # 5. if cls_attr exists (plain) → return as-is
        # 6. if meta_attr is a non-data descriptor or plain → return
        # 7. raise AttributeError

        # Step 1-2: Metaclass data descriptors.
        # For type(cls) is type, these are C-level getset/member descriptors
        # for __dict__, __mro__, __name__, __qualname__, __doc__, etc.
        meta_attr = self.lookup_metaclass_attr(name)
        if meta_attr is not NO_SUCH_SUBOBJ and is_data_descriptor(meta_attr):
            return self.resolve_meta_data_descriptor(tx, name, meta_attr, source)

        class_attr = self.resolve_class_mro_attr(tx, name, source)
        if class_attr is not None:
            return class_attr

        # Step 6: Metaclass non-data descriptor or plain attr.
        # For C-level descriptors with proper VTs, invoke tp_descr_get to
        # produce a bound method. For everything else, defer to GetAttrVariable
        # which routes call_function through call_method at runtime.
        if meta_attr is not NO_SUCH_SUBOBJ:
            metacls_source = TypeSource(self.source) if self.source else None
            metacls_vt = VariableTracker.build(tx, type(self.value), metacls_source)
            result = _resolve_descriptor_get(
                tx, meta_attr, self, metacls_vt, source, name
            )
            if result is not None:
                return result
            return variables.GetAttrVariable(self, name, type(meta_attr), source=source)

        # __getattr__ on metaclass (not part of type_getattro proper —
        # CPython handles this via slot_tp_getattr_hook).
        metacls = type(self.value)
        if metacls is not type:
            meta_getattr = self.lookup_metaclass_attr("__getattr__")
            if meta_getattr is not NO_SUCH_SUBOBJ and isinstance(
                meta_getattr, types.FunctionType
            ):
                from .builder import SourcelessBuilder

                return SourcelessBuilder.create(tx, meta_getattr).call_function(
                    tx,
                    [self, variables.ConstantVariable.create(name)],
                    {},
                )

        # Step 7: AttributeError.
        raise_observed_exception(
            AttributeError,
            tx,
            args=[f"type object '{self.value.__name__}' has no attribute '{name}'"],
        )

    def resolve_class_mro_attr(
        self, tx: "InstructionTranslatorBase", name: str, source: Source | None
    ) -> VariableTracker | None:
        # Check for pending mutations from setattr on the class or a base
        # during tracing.
        owner = self.pending_setattr_owner(tx, name)
        if owner is not None:
            value = tx.output.side_effects.load_attr(owner, name)
            # The store sits in owner.__dict__, so a descriptor is bound to this
            # class, as in step 4 below.
            if isinstance(
                value, (variables.StaticMethodVariable, variables.ClassMethodVariable)
            ):
                return value.tp_descr_get_impl(tx, self, self)
            if isinstance(value, UserDefinedVariable) and (
                mro_lookup(value.python_type(), "__get__") is not NO_SUCH_SUBOBJ
            ):
                none = variables.ConstantVariable.create(None)
                return value.call_method(tx, "__get__", [none, self], {})
            return value

        # Step 3-5: Class MRO lookup.
        cls_attr = self.lookup_cls_mro_attr(name)
        if cls_attr is not NO_SUCH_SUBOBJ:
            if mro_lookup(type(cls_attr), "__get__") is not NO_SUCH_SUBOBJ:
                # Step 4: Descriptor — invoke __get__(None, cls).
                return self.resolve_cls_descriptor(tx, name, cls_attr, source)
            # Step 5: Plain attribute.
            return self.resolve_cls_plain_attr(tx, name, cls_attr, source)

        return None

    def resolve_meta_data_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        meta_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        """Handle data descriptors from the metaclass MRO (type.__dict__ slots)."""
        if name == "__dict__":
            return VariableTracker.build(
                tx,
                self.value.__dict__,
                source=self.source and AttrSource(self.source, "__dict__"),
            )
        if name == "__mro__":
            if meta_attr is type.__dict__["__mro__"]:
                attr_source = self.source and TypeMROSource(self.source)
            else:
                attr_source = source
            return VariableTracker.build(tx, self.value.__mro__, attr_source)
        if name == "__bases__":
            bases = self.value.__bases__
            items = [
                VariableTracker.build(tx, b, source and GetItemSource(source, i))
                for i, b in enumerate(bases)
            ]
            return variables.TupleVariable(items, source=source)
        if name == "__base__":
            return VariableTracker.build(tx, self.value.__base__, source)
        entry = self.lookup_tp_getset_member(name)
        if entry is not None and meta_attr is type.__dict__.get(name):
            result = entry.getter(self, tx)
            if result is not None:
                return result
        # __name__, __qualname__, __doc__, __module__,
        # __abstractmethods__, etc. — all C-level getset descriptors on type.
        try:
            resolved = type.__getattribute__(self.value, name)
        except AttributeError as e:
            raise_observed_exception(
                AttributeError,
                tx,
                args=list(e.args),
            )

        if source:
            return VariableTracker.build(tx, resolved, source)
        from . import ConstantVariable

        if ConstantVariable.is_literal(resolved):
            return VariableTracker.build(tx, resolved)
        return variables.GetAttrVariable(self, name, type(resolved), source=source)

    def _descriptor_defining_class_vt(
        self,
        tx: "InstructionTranslatorBase",
        descriptor: types.WrapperDescriptorType | types.MethodDescriptorType,
    ) -> VariableTracker:
        """VT for the class that actually implements an unbound C descriptor.

        Consider the following example:

            # Metaclass defines __neg__, so `-SomeClass` would call Meta.__neg__(cls).
            class Meta(type):
                def __neg__(cls):
                    return 999


            class Base(metaclass=Meta):
                # Alias int's unary __neg__ slot wrapper into this class's dict under a
                # different name. __objclass__ == int, __name__ == '__neg__', but looked
                # up on Base, whose metaclass separately defines __neg__.
                sneaky = int.__neg__

        This helper function determines the correct owner of the descriptor based on the `__objclass__` attribute.

            class Foo(int):
                ...

            assert Foo.__neg__ == int.__neg__
            assert Foo.__neg__.__objclass__ is int
        """
        objclass = descriptor.__objclass__
        if objclass is self.value:
            return self
        return VariableTracker.build(tx, objclass)

    def resolve_cls_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        cls_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        """Handle descriptors found in cls.__mro__."""
        from .builder import VariableBuilder

        if (
            source is not None
            and name == "from_tensor"
            and isinstance(cls_attr, (staticmethod, classmethod))
        ):
            from torch.utils._triton import has_triton_tensor_descriptor_host_tma

            if has_triton_tensor_descriptor_host_tma():
                from triton.tools.tensor_descriptor import TensorDescriptor

                if issubclass(self.value, TensorDescriptor):
                    factory = cls_attr.__get__(None, self.value)
                    return VariableTracker.build(tx, factory, source)

        if isinstance(cls_attr, staticmethod):
            # Source points to the descriptor in the class __dict__ via MRO
            # walk, not via AttrSource(cls, name) which would trigger the
            # descriptor protocol and skip past the staticmethod wrapper.
            descriptor_source = (
                self.get_source_by_walking_mro(tx, name)
                if self.source is not None
                else None
            )
            sm_vt = variables.StaticMethodVariable.from_descriptor(
                tx, cls_attr, source=descriptor_source
            )
            return sm_vt.tp_descr_get_impl(tx, self, self)

        if isinstance(cls_attr, classmethod):
            if isinstance(cls_attr.__func__, property):
                fget_vt = VariableTracker.build(tx, cls_attr.__func__.fget)
                return fget_vt.call_function(tx, [self], {})
            # Source points to the descriptor in the class __dict__ via MRO
            # walk, not via AttrSource(cls, name) which would trigger the
            # descriptor protocol and skip past the classmethod wrapper.
            descriptor_source = (
                self.get_source_by_walking_mro(tx, name)
                if self.source is not None
                else None
            )
            cm_vt = variables.ClassMethodVariable.from_descriptor(
                tx, cls_attr, name, source=descriptor_source
            )
            return cm_vt.tp_descr_get_impl(tx, self, self)

        if isinstance(cls_attr, types.ClassMethodDescriptorType):
            cmd_vt = variables.ClassMethodDescriptorVariable.create(cls_attr, source)
            return cmd_vt.tp_descr_get_impl(tx, self, self)

        # property_descr_get with obj=NULL returns self.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L1662-L1663
        if isinstance(cls_attr, property) and (
            mro_lookup(type(cls_attr), "__get__") is property.__get__
        ):
            descriptor_source = (
                self.get_source_by_walking_mro(tx, name)
                if self.source is not None and not isinstance(source, DictGetItemSource)
                else source
            )
            return variables.PropertyVariable.create(cls_attr, descriptor_source)

        # member_get with obj=NULL returns self.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L162-L164
        if isinstance(cls_attr, types.MemberDescriptorType):
            descriptor_source = (
                self.get_source_by_walking_mro(tx, name)
                if self.source is not None
                else None
            )
            return variables.MemberDescriptorVariable.create(
                cls_attr, descriptor_source
            )

        if isinstance(cls_attr, _collections._tuplegetter):
            descriptor_source = (
                self.get_source_by_walking_mro(tx, name)
                if self.source is not None
                else None
            )
            tg_vt = variables.TupleGetterVariable.create(cls_attr, descriptor_source)
            return tg_vt.tp_descr_get_impl(tx, None, self)

        # TODO(tp_descr_get) - Comparison dunders must be checked before
        # WrapperDescriptor/MethodDescriptor to avoid VT type mismatches in
        # identity checks. Revisit once we implement tp_richcompare slot.
        if name in cmp_name_to_op_mapping and not isinstance(
            cls_attr, types.FunctionType
        ):
            return variables.GetAttrVariable(
                self, name, py_type=type(cls_attr), source=source
            )

        # wrapperdescr_get/method_get with obj=NULL returns the
        # descriptor itself.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L206-L207
        if (
            isinstance(cls_attr, types.WrapperDescriptorType)
            and not is_torch_class(self.value)
            and name not in ("__get__", "__set__", "__delete__")
        ):
            # A constant root keeps its attribute source; its MRO cannot be guarded.
            descriptor_source = (
                self.get_source_by_walking_mro(tx, name)
                if self.source is not None and not is_constant_source(self.source)
                else source
            )
            return VariableBuilder.create_internal_wrapper_descriptor(
                cls_attr,
                owner=self._descriptor_defining_class_vt(tx, cls_attr),
                source=descriptor_source,
            )

        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L140-L141
        if (
            isinstance(cls_attr, types.MethodDescriptorType)
            and not is_torch_class(self.value)
            and name not in ("__get__", "__set__", "__delete__")
        ):
            descriptor_source = (
                self.get_source_by_walking_mro(tx, name)
                if self.source is not None and not is_constant_source(self.source)
                else source
            )
            return VariableBuilder.create_internal_method_descriptor(
                cls_attr,
                owner=self._descriptor_defining_class_vt(tx, cls_attr),
                source=descriptor_source,
            )

        # User-defined descriptor with Python __get__.
        # For torch-internal classes, defer descriptor invocation to runtime via
        # VariableTracker.build to avoid compile-time side effects (e.g.
        # deprecation warnings from _ClassPropertyDescriptor on
        # torch.FloatStorage.dtype).
        get_fn = inspect.getattr_static(type(cls_attr), "__get__", None)
        if isinstance(get_fn, types.FunctionType):
            if source and is_torch_class(self.value):
                return VariableTracker.build(tx, cls_attr, source)
            return self.invoke_cls_descriptor_get(tx, name, cls_attr, get_fn, source)

        # TODO(tp_descr_get) - C-level descriptors not matched above (e.g.
        # instancemethod, or wrapper/method descriptors on torch classes that
        # need trace_rules). OrderedDict's C-level methods are handled at
        # runtime.
        if inspect.ismethoddescriptor(cls_attr):
            if (
                source
                and self.value is not collections.OrderedDict
                and (
                    name in getattr(self.value, "__dict__", {})
                    or self.value.__module__.startswith("torch.")
                    or self.value.__module__ == "torch"
                )
            ):
                return VariableTracker.build(tx, cls_attr, source)
            return variables.GetAttrVariable(self, name, type(cls_attr), source=source)

        # Everything else: FunctionType, etc.
        return VariableTracker.build(tx, cls_attr, source)

    def resolve_cls_plain_attr(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        cls_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        """Handle non-descriptor attributes from cls.__mro__."""
        if name == "__new__" and UserDefinedClassVariable.is_supported_new_method(
            cls_attr
        ):
            return variables.GetAttrVariable(self, name, source=source)
        if self.value is collections.OrderedDict:
            return variables.GetAttrVariable(self, name, py_type=type(cls_attr))
        return VariableTracker.build(tx, cls_attr, source)

    def invoke_cls_descriptor_get(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        descriptor: object,
        get_fn: types.FunctionType,
        source: Source | None,
    ) -> VariableTracker:
        """Trace a class-MRO descriptor's __get__(None, cls) call."""
        from .builder import VariableBuilder
        from .constant import ConstantVariable

        descriptor_source = None
        descriptor_get_source = None
        if self.source:
            descriptor_source = (
                source
                if isinstance(source, DictGetItemSource)
                else self.get_source_by_walking_mro(tx, name)
            )
            descriptor_get_source = mro_attr_source(
                tx,
                type(descriptor),
                TypeSource(descriptor_source),
                "__get__",
                raw_metadata=True,
            )
            descriptor_var = VariableTracker.build(tx, descriptor, descriptor_source)
        else:
            descriptor_var = VariableBuilder.create_internal_user_defined_object(
                descriptor
            )

        none_var = ConstantVariable.create(None)
        return variables.UserMethodVariable(
            VariableBuilder.create_internal_user_function(
                get_fn,
                source=descriptor_get_source,
            ),
            descriptor_var,
            source=descriptor_get_source,
        ).call_function(tx, [none_var, self], {})

    def len_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .builder import VariableBuilder

        m = self._maybe_get_baseclass_method("__len__")
        if m:
            source = self.source and AttrSource(TypeSource(self.source), "__len__")
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(m, source=source),
                self,
            ).call_function(tx, [], {})
        raise_type_error(tx, f"object of type {self.python_type_name()} has no length")

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.len_impl(tx)

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.len_impl(tx)

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        m = self._maybe_get_baseclass_method("__contains__")
        if m:
            return self.call_method(tx, "__contains__", [item], {})
        return super().sq_contains_impl(tx, item)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .builder import VariableBuilder

        m = self._maybe_get_baseclass_method("__iter__")
        if m:
            source = self.source and AttrSource(TypeSource(self.source), "__iter__")
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(m, source=source),
                self,
            ).call_function(tx, [], {})
        return super().tp_iter_impl(tx)

    def nb_negative_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .builder import VariableBuilder

        m = self._maybe_get_baseclass_method("__neg__")
        if m:
            source = self.source and AttrSource(TypeSource(self.source), "__neg__")
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(m, source=source),
                self,
            ).call_function(tx, [], {})
        raise_type_error(
            tx, f"bad operand type for unary -: '{self.python_type_name()}'"
        )

    def nb_positive_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .builder import VariableBuilder

        m = self._maybe_get_baseclass_method("__pos__")
        if m:
            source = self.source and AttrSource(TypeSource(self.source), "__pos__")
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(m, source=source),
                self,
            ).call_function(tx, [], {})
        raise_type_error(
            tx, f"bad operand type for unary +: '{self.python_type_name()}'"
        )

    def nb_absolute_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .builder import VariableBuilder

        m = self._maybe_get_baseclass_method("__abs__")
        if m:
            source = self.source and AttrSource(TypeSource(self.source), "__abs__")
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(m, source=source),
                self,
            ).call_function(tx, [], {})
        raise_type_error(
            tx,
            f"bad operand type for abs(): '{self.python_type_name()}'",
        )

    def nb_invert_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .builder import VariableBuilder

        m = self._maybe_get_baseclass_method("__invert__")
        if m:
            source = self.source and AttrSource(TypeSource(self.source), "__invert__")
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(m, source=source),
                self,
            ).call_function(tx, [], {})
        raise_type_error(
            tx,
            f"bad operand type for unary ~: '{self.python_type_name()}'",
        )

    def mp_ass_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        from .builder import VariableBuilder

        # Class-level __setitem__ / __delitem__: looked up on the metaclass.
        # `cls[k] = v` invokes type(cls).__setitem__(cls, k, v); `del cls[k]`
        # invokes __delitem__. value=None signals delete (CPython NULL).
        is_delete = value is None
        attr = "__delitem__" if is_delete else "__setitem__"
        m = self._maybe_get_baseclass_method(attr)
        if isinstance(m, types.FunctionType):
            source = self.source and AttrSource(TypeSource(self.source), attr)
            args = [key] if is_delete else [key, value]
            variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(m, source=source),
                self,
            ).call_function(tx, args, {})
            return variables.ConstantVariable.create(None)
        return super().mp_ass_subscript_impl(tx, key, value)

    sq_ass_item_impl = mp_ass_subscript_impl

    def _call_cross_entropy_loss(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        """
        functional: input, target, weight=None, size_average=None, ignore_index=- 100, reduce=None, reduction='mean',
        label_smoothing=0.0

        non functional ctor: weight=None, size_average=None, ignore_index=- 100, reduce=None, reduction='mean',
        label_smoothing=0.0

        non functional loss call: input, target, optional_output
        """
        from . import ConstantVariable

        def normalize_args(
            weight: VariableTracker = ConstantVariable.create(None),
            size_average: VariableTracker = ConstantVariable.create(None),
            ignore_index: VariableTracker = ConstantVariable.create(-100),
            reduce: VariableTracker = ConstantVariable.create(None),
            reduction: VariableTracker = ConstantVariable.create("mean"),
            label_smoothing: VariableTracker = ConstantVariable.create(0.0),
        ) -> tuple[VariableTracker, ...]:
            return (
                weight,
                size_average,
                ignore_index,
                reduce,
                reduction,
                label_smoothing,
            )

        (
            weight,
            size_average,
            ignore_index,
            reduce_arg,
            reduction,
            label_smoothing,
        ) = normalize_args(*args, **kwargs)

        def fake_cross_entropy_loss(
            input: VariableTracker, target: VariableTracker
        ) -> VariableTracker:
            from .builder import wrap_fx_proxy

            return wrap_fx_proxy(
                tx=tx,
                proxy=tx.output.create_proxy(
                    "call_function",
                    torch.nn.functional.cross_entropy,
                    *proxy_args_kwargs(
                        [
                            input,
                            target,
                            weight,
                            size_average,
                            ignore_index,
                            reduce_arg,
                            reduction,
                            label_smoothing,
                        ],
                        {},
                    ),
                ),
            )

        return variables.LambdaVariable(fake_cross_entropy_loss)

    # tp_new slot inheritance (CPython slot_tp_new): a subtype's __new__
    # slot is whatever the closest ancestor that actually *declares*
    # __new__ in its own __dict__ provides -- not necessarily an immediate
    # base. This finds that ancestor so callers can delegate to its own
    # tp_new_impl instead of re-deriving per-type arg-handling rules here.
    _new_slot_owners_with_choke_points: set[type] = {
        dict,
        tuple,
        set,
        frozenset,
        list,
        object,
    }
    if torch._has_frozendict:
        _new_slot_owners_with_choke_points.add(torch._frozendict)

    @staticmethod
    def new_slot_owner(cls: type) -> type:
        for klass in cls.__mro__:
            if "__new__" in klass.__dict__:
                return klass
        raise AssertionError(f"no class in the MRO of {cls} declares __new__")

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # tp_new_impl is reachable two ways: (1) the explicit `__new__`
        # branch in call_method below, which already gates on
        # is_supported_new_method, and (2) the generic TPSLOT/slotdef
        # dispatch (base.py's SLOTDEFS table maps "__new__" to
        # tp_new_impl unconditionally for every VariableTracker, e.g. via
        # `cls.__new__(cls, ...)` resolving to a BoundBuiltinMethodVariable
        # whose call_function forwards to call_method("__new__", ...)).
        # Re-check here so unsupported C-level __new__ methods (e.g. a
        # pybind11 extension type's own __new__) gracefully graph-break
        # instead of reaching track_new_user_defined_object with a
        # base_cls whose __new__ get_example_value cannot safely invoke.
        if not UserDefinedClassVariable.is_supported_new_method(self.value.__new__):
            unimplemented(
                gb_type="unsupported __new__ method",
                context=f"tp_new_impl for {self.value}",
                explanation=(
                    f"Dynamo does not know how to construct `{self.value}` "
                    f"via `{self.value.__new__}`, which is not a supported "
                    "constructor (not a plain Python __new__, and not one "
                    "of the recognized C-level __new__ methods)."
                ),
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        if self.value is collections.OrderedDict:
            return OrderedDictVariable({}, mutation_type=ValueMutationNew())
        owner = self.new_slot_owner(self.value)
        if owner in self._new_slot_owners_with_choke_points:
            # Delegate to the VariableTracker that already implements this
            # type's real tp_new (arg handling + track_new_user_defined_object
            # wiring), instead of re-deriving the same rules here.
            owner_vt = VariableTracker.build(tx, owner)
            return owner_vt.tp_new_impl(tx, args, kwargs)
        # Remaining owners have no dedicated choke-point VT. Some C-level
        # tp_new functions (collections.deque.__new__,
        # types.SimpleNamespace.__new__) ignore extra args -- only the type
        # arg matters. Pass init_args=[] for those so reconstruction emits
        # base_cls.__new__(cls) without unreconstructable args (e.g.
        # generators). Everything else (object.__new__, BaseException
        # subclasses, structseq classes) uses the extra args.
        if owner in (collections.deque, types.SimpleNamespace):
            init_args: list[VariableTracker] = []
        else:
            init_args = list(args[1:])
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], init_args, tx=tx
        )

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import SourcelessBuilder, VariableBuilder

        if (
            name == "__subclasses__"
            and len(args) == 0
            and not kwargs
            and "__subclasses__" not in self.value.__dict__
        ):
            source = self.source
            if self.source:
                source = AttrSource(self.source, "__subclasses__")
                source = CallFunctionNoArgsSource(source)
            return VariableTracker.build(tx, self.value.__subclasses__(), source)
        elif (
            name == "mro"
            and len(args) == 0
            and not kwargs
            and type(self.value) is type
            and self.lookup_cls_mro_attr("mro") is NO_SUCH_SUBOBJ
        ):
            # type.mro() returns a new list. With metaclass type, CPython
            # recomputes __mro__ with the same C3 whenever a base changes, so
            # the two always match. A custom metaclass can leave __mro__ stale.
            # https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L2935-L2945
            # https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L3001-L3014
            if self.source is not None:
                # cls.mro is type.mro while no class in the MRO defines mro.
                guard_mro_absent(
                    tx, self.value, self.source, "mro", len(self.value.__mro__)
                )
            mro_source = self.source and TypeMROSource(self.source)
            mro = VariableTracker.build(tx, self.value.__mro__, mro_source)
            items = mro.unpack_var_sequence(tx)
            return variables.ListVariable(items, mutation_type=ValueMutationNew())
        elif name == "fromkeys" and issubclass(self.value, dict):
            if issubclass(self.value, collections.OrderedDict):
                return tx.inline_user_function_return(
                    VariableTracker.build(tx, polyfills.odict_fromkeys),
                    [self, *args],
                    kwargs,
                )
            no_keywords(tx, f"{self.value.__name__}.fromkeys", kwargs)
            check_positional(tx, "fromkeys", len(args), 1, 2)
            return variables.DictBuiltinVariable.call_custom_dict_fromkeys(
                tx, self, *args
            )
        elif self.value is collections.OrderedDict and name == "move_to_end":
            return args[0].call_method(tx, name, [*args[1:]], kwargs)
        elif (
            self.value in {collections.defaultdict, collections.deque}
            and name == "__copy__"
            and len(args) == 1
            and not kwargs
        ):
            # copy.copy(x) resolves type(x).__copy__ and calls it with the
            # instance as the sole argument; dispatch to the instance so the
            # contents (and defaultdict default_factory / deque maxlen) are
            # preserved.
            return args[0].call_method(tx, name, [], kwargs)
        elif (
            name == "__replace__"
            and args
            and issubclass(self.value, types.SimpleNamespace)
        ):
            # copy.replace(ns) resolves type(ns).__replace__ and calls it with
            # the instance as the sole positional argument.
            return args[0].call_method(tx, name, [*args[1:]], kwargs)
        elif (
            args
            # Only for plain classes (metaclass `type`): a custom metaclass
            # (e.g. EnumMeta) may define `name` itself, which must be looked
            # up via the metaclass MRO below, not misread here as an unbound
            # call to a descriptor inherited into self.value's own MRO (e.g.
            # `x in SomeStrEnum` hitting `str.__contains__` via the StrEnum
            # mixin instead of EnumMeta.__contains__).
            and type(self.value) is type
            and isinstance(
                inspect.getattr_static(self.value, name, None),
                (types.WrapperDescriptorType, types.MethodDescriptorType),
            )
            and any(name in klass.__dict__ for klass in self.value.__mro__)
        ):
            if isinstance(args[0], UserDefinedObjectVariable):
                return args[0].call_base_method(tx, name, args[1:], kwargs)
            return args[0].call_method(tx, name, args[1:], kwargs)
        elif name == "__len__" and len(args) == 1 and not kwargs:
            from .object_protocol import generic_size

            return generic_size(tx, args[0])
        elif issubclass(self.value, dict) and name != "__new__":
            # __new__ is handled below
            return SourcelessBuilder.create(tx, dict).call_method(
                tx, name, args, kwargs
            )
        elif issubclass(self.value, (set, frozenset)) and name != "__new__":
            # __new__ is handled below
            return SourcelessBuilder.create(tx, set).call_method(tx, name, args, kwargs)
        elif (
            len(args) == 1
            and isinstance(args[0], variables.GenericContextWrappingVariable)
            and name == "__enter__"
        ):
            return args[0].enter(tx)
        elif (
            torch._has_frozendict
            and issubclass(self.value, torch._frozendict)
            and name == "fromkeys"
            and self.lookup_cls_mro_attr(name) is torch._frozendict.__dict__[name]
        ):
            builtin = cast(
                variables.FrozenDictBuiltinVariable,
                VariableTracker.build(tx, torch._frozendict),
            )
            return builtin.fromkeys(tx, args, kwargs, cls=self)

        # Unbound C method call on a builtin iterator type: the pure-Python
        # Lib/operator.py::length_hint resolves `type(obj).__length_hint__` and
        # calls it with the instance.  The class VT has no per-type method table,
        # while the instance VT owns the slot implementation.
        #
        # `Base.method(instance)` runs Base's C slot, so only an instance whose
        # type is exactly that class may reach here: obj.call_method resolves
        # from type(obj) and would run a subclass override instead.
        if name == "__length_hint__" and args:
            descriptor = inspect.getattr_static(self.value, name, None)
            if (
                isinstance(descriptor, types.MethodDescriptorType)
                and descriptor.__objclass__ is self.value
            ):
                try:
                    obj_type = args[0].python_type()
                except NotImplementedError:
                    obj_type = None
                if obj_type is self.value:
                    return args[0].call_method(tx, name, args[1:], kwargs)

        # Dispatch dunder methods defined on the metaclass (e.g., EnumType.__contains__).
        # In Python, `x in Color` calls `type(Color).__contains__(Color, x)`.
        metaclass = type(self.value)
        if metaclass is not type:
            # Look up the method on the metaclass MRO, not the class MRO
            for klass in metaclass.__mro__:
                if name in klass.__dict__:
                    method = klass.__dict__[name]
                    if isinstance(method, types.FunctionType):
                        # `method` comes from the metaclass MRO, so
                        # type(cls).name denotes it exactly. cls.name does not:
                        # it resolves through cls.__mro__ first and can land on
                        # a different object (object.__repr__ rather than the
                        # metaclass __repr__). There is no expression for the
                        # bound method itself, and tp_hash_impl and
                        # reconstruct_pycode both read the method VT's source,
                        # so leave it unset rather than give them cls.name.
                        fn_source = self.source and AttrSource(
                            TypeSource(self.source), name
                        )
                        return variables.UserMethodVariable(
                            VariableBuilder.create_internal_user_function(
                                method, source=fn_source
                            ),
                            self,
                        ).call_function(tx, args, kwargs)
                    break

        return super().call_method(tx, name, args, kwargs)

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list["VariableTracker"]:
        if isinstance(self.value, type) and issubclass(self.value, enum.Enum):
            return [VariableTracker.build(tx, item) for item in self.value]
        raise NotImplementedError

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from torch.fx.experimental.proxy_tensor import (
            _coor_current_accelerator,
            _coor_enabled,
        )

        from ..side_effects import SideEffects
        from .builder import (
            SourcelessBuilder,
            SourcelessUserDefinedObjectBuilder,
            VariableBuilder,
            wrap_fx_proxy,
        )
        from .ctx_manager import (
            CurrentDeviceContextVariable,
            GenericContextWrappingVariable,
            get_device_context_manager,
        )
        from .tensor import CurrentDeviceVariable

        constant_args = check_constant_args(args, kwargs)

        if isinstance(self.value, type) and type_disallows_instantiation(self.value):
            raise_type_error(tx, f"cannot create '{self.value.__name__}' instances")

        if torch.distributed.is_available() and self.value is torch.distributed.P2POp:
            if not config.enable_p2p_compilation:
                unimplemented(
                    gb_type="P2P compilation disabled for P2POp construction",
                    context="torch.distributed.P2POp",
                    explanation="P2P compilation is disabled.",
                    hints=[
                        "Set TORCHDYNAMO_ENABLE_P2P_COMPILATION=1 to enable.",
                    ],
                )
            var = tx.output.side_effects.track_new_user_defined_object(
                SourcelessBuilder.create(tx, object),
                self,
                [],
                tx=tx,
            )
            var.call_method(tx, "__init__", list(args), kwargs)  # type: ignore[arg-type]
            return var

        if self.value is torch.device:
            device_arg = None
            if len(args) == 1 and not kwargs:
                device_arg = args[0]
            elif not args and set(kwargs) == {"device"}:
                device_arg = kwargs["device"]
            if isinstance(device_arg, CurrentDeviceVariable):
                # torch.device(d) copies d -- equal to it, but a distinct object, so
                # `torch.device(d) is d` is False. Hand back a fresh variable rather
                # than device_arg itself to keep that true. The rank-relative device
                # is not a constant, so without this branch the call falls through to
                # device.__new__, which Dynamo skips.
                return CurrentDeviceVariable.create(device_arg.value)

        if self.can_constant_fold_through() and constant_args:
            # Constant-folded constructors can consume mapping insertion order.
            for arg in [*args, *kwargs.values()]:
                if isinstance(arg, variables.ConstDictVariable):
                    name = strip_local_scope(arg.source.name) if arg.source else "dict"
                    arg.install_dict_order_guard(
                        tx,
                        recompile_hint=(
                            f"`Dynamo specialized on the result of the "
                            f"`{self.value.__qualname__}(...)` call evaluated with `{name}`. "
                            f"`{name}` must keep the same keys in the same order for that "
                            "specialization to apply."
                        ),
                    )
            # constant fold
            result = VariableTracker.build(
                tx,
                self.as_python_constant()(  # type: ignore[operator]
                    *[x.as_python_constant() for x in args],
                    **{k: v.as_python_constant() for k, v in kwargs.items()},
                ),
            )
            if (
                isinstance(result, UserDefinedObjectVariable)
                and isinstance(result.value, enum.Enum)
                and type(result.value) is self.value
                and result.cls_source is None
            ):
                result.cls_source = self.source
            return result
        elif self.value is torch.nn.CrossEntropyLoss:
            return self._call_cross_entropy_loss(tx, args, kwargs)
        elif self.value is contextlib.nullcontext:
            # import here to avoid circular dependency
            from .ctx_manager import NullContextVariable

            return NullContextVariable(*args, **kwargs)  # noqa: RVT001
        elif self.value is collections.defaultdict:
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
        elif is_typeddict(self.value):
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
            return variables.DictBuiltinVariable.construct_dict(tx, *args, **kwargs)
        elif self.value is collections.deque:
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

            maxlen = variables.lists.DequeVariable.validate_maxlen(tx, maxlen)
            return variables.lists.DequeVariable(
                items, maxlen=maxlen, mutation_type=ValueMutationNew()
            )
        elif self.value in (
            deque_iterator,
            deque_rev_iterator,
        ):
            # _deque_iterator(deque[, index]) / _deque_reverse_iterator(deque[, index])
            # ref: dequeiter_new in Modules/_collectionsmodule.c
            name = self.value.__name__

            def deque_iterator_sig(deque: Any, index: Any = 0, /) -> tuple[Any, Any]:
                return deque, index

            try:
                deque_arg, index = deque_iterator_sig(*args, **kwargs)
            except TypeError:
                raise_args_mismatch(tx, name)
            if not isinstance(deque_arg, variables.lists.DequeVariable):
                raise_type_error(
                    tx,
                    f"{name}() argument 1 must be collections.deque, "
                    f"not {deque_arg.python_type_name()}",
                )
            if not isinstance(index, int):
                index = index.as_python_constant()
            if self.value is deque_rev_iterator:
                cls = variables.lists.DequeReverseIteratorVariable
                snapshot = list(reversed(deque_arg.items))
            else:
                cls = variables.lists.DequeIteratorVariable
                snapshot = list(deque_arg.items)
            return cls(
                snapshot,
                deque_arg,
                deque_arg.state,
                index=index,
                mutation_type=ValueMutationNew(),
            )
        elif (
            # https://github.com/python/cpython/blob/33efd7178e269cbd04233856261fd0aabbf35447/Lib/contextlib.py#L475-L477
            self.value is types.MethodType
            and len(args) == 2
            and isinstance(args[0], variables.UserFunctionVariable)
            and isinstance(args[1], GenericContextWrappingVariable)
            and args[0].get_name() in ("__enter__", "__exit__")
        ):
            cm_obj = args[1].cm_obj
            fn = getattr(cm_obj, args[0].get_name()).__func__
            return variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(
                    fn, source=self.source and AttrSource(self.source, "__func__")
                ),
                args[1],
                source=self.source,
            )
        elif self.value is weakref.ref:
            if len(args) > 1:
                callback = args[1]
            else:
                callback = variables.ConstantVariable.create(None)
            return variables.WeakRefVariable.create(args[0], callback)
        elif self.value is functools.partial:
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
                    install_guard(
                        fn.dict_state_source.make_guard(GuardBuilder.TYPE_MATCH)
                    )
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
        elif self.value is warnings.catch_warnings and not args:
            return variables.CatchWarningsCtxManagerVariable.create(tx, kwargs)
        elif (
            not kwargs
            and len(args) == 1
            and (variable_cls := get_device_context_manager(self.value)) is not None
        ):
            name = f"{self.value.__module__}.{self.value.__qualname__}"
            if variable_cls._accepts_device_object and isinstance(
                args[0], CurrentDeviceVariable
            ):
                # Validation only: raises when the device type does not match the
                # context manager, as eager does. The index it returns is the
                # compiling rank's, so it must not be captured.
                variable_cls._get_device_index_fn(args[0].value, optional=True)
                return CurrentDeviceContextVariable.create(
                    args[0].value.type, self.value
                )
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
                    and getattr(torch.get_device_module(cur.type), "device", None)
                    is self.value
                ):
                    # Validation only, as in the CurrentDeviceVariable case above.
                    variable_cls._get_device_index_fn(arg, optional=True)
                    # Keep it rank-relative rather than resolving cur.index into the
                    # graph. Dynamo's own reconstruct at a graph break re-enters
                    # through here, so this is what stops a resumed frame from
                    # pinning the compiling rank.
                    return CurrentDeviceContextVariable.create(cur.type, self.value)
            return variable_cls.create(tx, arg)
        elif (
            issubclass(type(self.value), type)
            and hasattr(
                self.value, "__enter__"
            )  # TODO(voz): These can invoke user code!
            and hasattr(
                self.value, "__exit__"
            )  # TODO(voz): These can invoke user code!
            and self.is_standard_new()
            and SideEffects.cls_supports_mutation_side_effects(self.value)
            and self.source
            and not is_forbidden_context_manager(self.value)
        ):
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
                VariableTracker.build(
                    tx, polyfills.instantiate_user_defined_class_object
                ),
                [self, *arg_new],
                kwargs,
            )
        elif is_namedtuple_cls(self.value):
            if is_structseq_class(self.value):
                if kwargs or len(args) != 1:
                    raise_args_mismatch(
                        tx,
                        "torch.return_types",
                        "1 args and 0 kwargs",
                        f"{len(args)} args and {len(kwargs)} kwargs",
                    )
                # Structseq tp_new is a C function, so we can't trace into
                # it like namedtuples. Use track_new_user_defined_object
                # directly with self as both base_cls_vt and cls_vt.
                return tx.output.side_effects.track_new_user_defined_object(
                    self,
                    self,
                    list(args),
                    tx=tx,
                )
            else:
                # Namedtuple __new__ is a Python function that calls
                # tuple.__new__(cls, (field_values,)). Let Dynamo trace
                # into it so default values and kwargs are handled by
                # the generated __new__ itself.
                return tx.inline_user_function_return(
                    VariableTracker.build(
                        tx, polyfills.instantiate_user_defined_class_object
                    ),
                    [self, *args],
                    kwargs,
                )
        elif self.value is torch.Size:
            # This simulates `THPSize_pynew`, the C impl for `Size.__new__`.
            from .lists import SizeVariable

            tup = SourcelessBuilder.create(tx, tuple).call_function(tx, args, kwargs)
            return SizeVariable(tup.items)  # type: ignore[missing-attribute]
        elif is_pydantic_dataclass_cls(self.value):
            # Pydantic populates dataclass fields through an external validator,
            # so tracing through the constructor misses the instance mutations.
            unimplemented(
                gb_type="Pydantic dataclass constructor",
                context=f"{self.value}",
                explanation="Dynamo graph breaks on pydantic dataclass constructors "
                "because validation mutates the instance outside traced bytecode.",
                hints=graph_break_hints.SUPPORTABLE,
            )
        elif (
            self.value in self._in_graph_classes()
            or self._is_privateuse1_tensor_class(self.value)
            or is_traceable_wrapper_subclass_type(self.value)
        ):
            # torch.LongTensor cannot accept a list of FakeTensors.
            # So we stack the list of FakeTensors instead.
            from .lists import ListVariable, SizeVariable

            if (
                self.value is torch.Tensor
                and len(args) == 1
                and isinstance(args[0], SizeVariable)
                and "size" not in kwargs
            ):
                # FX normalizes torch.Size to tuple; keep the size overload explicit.
                kwargs = {**kwargs, "size": args[0]}
                args = []

            if (
                np
                and (
                    self.value in tensortype_to_dtype
                    or self._is_privateuse1_tensor_class(self.value)
                )
                and len(args) == 1
                and isinstance(args[0], ListVariable)
                and len(args[0].items) > 1
                and all(x.is_tensor() for x in args[0].items)
            ):
                # Stack FakeTensor
                stacked = wrap_fx_proxy(
                    tx=tx,
                    proxy=tx.output.create_proxy(
                        "call_function",
                        torch.stack,
                        *proxy_args_kwargs(args, kwargs),
                    ),
                )
                args = [stacked]

            if issubclass(self.value, torch.Stream):
                from .lists import TupleVariable

                if _coor_enabled():
                    # As with device contexts, an explicit index names a GPU that
                    # is wrong on every other rank.
                    device_arg = args[0] if args else kwargs.get("device")
                    index = None
                    if device_arg is not None and device_arg.is_python_constant():
                        dev = device_arg.as_python_constant()
                        dev = torch.device(dev) if isinstance(dev, str) else dev
                        index = dev.index if isinstance(dev, torch.device) else dev
                    if index is not None or "device_index" in kwargs:
                        name = f"{self.value.__module__}.{self.value.__qualname__}"
                        raise CompileOnOneRankUnsupported(
                            f"Cannot construct {name} with an explicit device index "
                            "under compile_on_one_rank: the index names a specific "
                            "GPU, but the compiled artifact runs on every rank.\n"
                            "Next steps: pass a tensor's `.device` or an index-less "
                            "device to follow the current device, or turn off "
                            "compile_on_one_rank for this region."
                        )

                example_args: list[Any] = [
                    arg.value
                    if isinstance(arg, CurrentDeviceVariable)
                    else arg.as_python_constant()
                    for arg in args
                ]
                example_kwargs: dict[str, Any] = {
                    key: (
                        value.value
                        if isinstance(value, CurrentDeviceVariable)
                        else value.as_python_constant()
                    )
                    for key, value in kwargs.items()
                }
                stream = self.value(
                    *example_args,
                    **example_kwargs,
                )
                current_device = next(
                    (
                        arg
                        for arg in (*args, *kwargs.values())
                        if isinstance(arg, CurrentDeviceVariable)
                    ),
                    None,
                )
                has_public_device_arg = len(args) < 3 and "device_index" not in kwargs
                if current_device is None and has_public_device_arg:
                    from torch.fx.experimental.proxy_tensor import (
                        _coor_device_index_is_current,
                    )

                    device_arg = args[0] if args else kwargs.get("device")
                    device_value = (
                        None if device_arg is None else device_arg.as_python_constant()
                    )
                    uses_current_device = device_value is None or (
                        isinstance(device_value, (str, torch.device))
                        and torch.device(device_value).index is None
                    )
                    if uses_current_device and _coor_device_index_is_current(
                        stream.device
                    ):
                        current_device = CurrentDeviceVariable.create(
                            torch.device(stream.device.type)
                        )
                reconstruct_args = list(args)
                reconstruct_kwargs = dict(kwargs)
                if current_device is not None and has_public_device_arg:
                    if args:
                        reconstruct_args[0] = current_device
                    elif "device" in kwargs:
                        reconstruct_kwargs["device"] = current_device
                var_args = TupleVariable(reconstruct_args)
                var_kwargs = ConstDictVariable(
                    {
                        VariableTracker.build(tx, key): value
                        for key, value in reconstruct_kwargs.items()
                    }
                )
                from ..graph_bytecode_inputs import register_graph_created_object
                from .streams import StreamVariable

                ind = register_graph_created_object(
                    stream,
                    StreamVariable.make_construct_in_graph_stream_fn(
                        var_args, var_kwargs, self.value
                    ),
                )
                tensor_variable = wrap_fx_proxy(
                    tx=tx,
                    proxy=tx.output.create_proxy(
                        "call_function", get_external_object_by_index, (ind,), {}
                    ),
                    current_device=current_device,
                )
            elif issubclass(self.value, torch.Event):
                from .lists import TupleVariable

                # Register newly created event for reconstruction
                var_kwargs = ConstDictVariable(
                    {VariableTracker.build(tx, k): v for k, v in kwargs.items()}
                )
                var_args = TupleVariable(list(args))
                event = self.value(
                    *(var_args.as_python_constant()),
                    **(var_kwargs.as_python_constant()),
                )
                from ..graph_bytecode_inputs import register_graph_created_object
                from .streams import EventVariable

                ind = register_graph_created_object(
                    event,
                    EventVariable.make_construct_in_graph_event_fn(
                        var_args, var_kwargs, self.value
                    ),
                )
                tensor_variable = wrap_fx_proxy(
                    tx=tx,
                    proxy=tx.output.create_proxy(
                        "call_function", get_external_object_by_index, (ind,), {}
                    ),
                )
            else:
                tensor_variable = wrap_fx_proxy(
                    tx=tx,
                    proxy=tx.output.create_proxy(
                        "call_function",
                        self.value,
                        *proxy_args_kwargs(args, kwargs),
                    ),
                )

            return tensor_variable
        elif self.value is random.Random:
            if len(args) == 1 and args[0].is_python_constant():
                seed = args[0].as_python_constant()
            else:
                seed = None
            random_object = random.Random(seed)
            return SourcelessUserDefinedObjectBuilder.create(tx, random_object)
        elif self.value is typing.TypeVar and constant_args:
            try:
                type_var = self.value(
                    *[x.as_python_constant() for x in args],
                    **{k: v.as_python_constant() for k, v in kwargs.items()},
                )
            except Exception as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
            # CPython's typevar_new sets __module__ from the calling function;
            # at trace time that would be Dynamo's frame, not the user's.
            module: Any = tx.f_globals.get("__name__")
            type_var.__module__ = module
            return VariableTracker.build(tx, type_var)
        elif self.value is types.MappingProxyType and len(args) == 1 and not kwargs:
            # mappingproxy_new: a read-only view of any mapping, so changes to
            # the mapping show through the proxy.
            # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/descrobject.c (mappingproxy_new)
            mappingproxy_check_mapping(tx, args[0])
            return variables.MappingProxyVariable(args[0])
        elif SideEffects.cls_supports_mutation_side_effects(self.value) and (
            self.source or torch._dynamo.config.enable_trace_load_build_class
        ):
            if self.value.__new__ is object.__new__:
                # Graph-break before inlining the class-instantiation polyfill
                # for extension types where object.__new__ cannot allocate an
                # example object. SideEffects keeps a matching backstop for
                # direct construction paths. This allocates one temporary
                # instance for classes that pass the check.
                try:
                    object.__new__(self.value)
                except TypeError as exc:
                    unimplemented(
                        gb_type="Unsupported object.__new__ user-defined class construction",
                        context=f"class={self.value}, error={exc}",
                        explanation=(
                            "Dynamo could not construct an example object for "
                            "side-effect replay using object.__new__."
                        ),
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
            with do_not_convert_to_tracable_parameter():
                result = tx.inline_user_function_return(
                    VariableTracker.build(
                        tx, polyfills.instantiate_user_defined_class_object
                    ),
                    [self, *args],
                    kwargs,
                )
                return result

        return super().call_function(tx, args, kwargs)

    def is_standard_new(self) -> bool:
        """Check for __new__ being overridden"""
        new_fn = inspect.getattr_static(self.value, "__new__", None)
        if isinstance(new_fn, staticmethod):
            new_fn = new_fn.__func__
        return new_fn is object.__new__

    def _hasattr_check_side_effects(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "ConstantVariable | None":
        # A metaclass data descriptor wins over the MRO, as in tp_getattro_impl.
        meta_attr = self.lookup_metaclass_attr(name)
        if meta_attr is not NO_SUCH_SUBOBJ and is_data_descriptor(meta_attr):
            return super()._hasattr_check_side_effects(tx, name)
        owner = self.pending_setattr_owner(tx, name)
        if owner is None:
            return None
        value = tx.output.side_effects.load_attr(owner, name, deleted_ok=True)
        # The lookup would run a metaclass __getattribute__ or the stored value's
        # __get__, and either may raise AttributeError. Tracing that here would
        # run it twice for getattr(cls, name, default), which looks the attribute
        # up again after hasattr.
        if self.lookup_metaclass_attr("__getattribute__") is not _type_getattribute or (
            isinstance(value, UserDefinedVariable)
            and mro_lookup(value.python_type(), "__get__") is not NO_SUCH_SUBOBJ
        ):
            unimplemented(
                gb_type="hasattr on a class attribute set earlier in the frame",
                context=f"hasattr({self.value}, {name!r}), value {value}",
                explanation="Dynamo cannot tell whether the lookup raises "
                "AttributeError without running the stored value's __get__ "
                "or the metaclass __getattribute__.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return variables.ConstantVariable.create(
            not isinstance(value, variables.DeletedVariable)
        )

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "ConstantVariable":
        se_result = self._hasattr_check_side_effects(tx, name)
        if se_result is not None:
            return se_result
        if self.source:
            install_guard(
                self.source.make_guard(
                    functools.partial(GuardBuilder.HASATTR, attr=name)
                )
            )
        return VariableTracker.build(tx, hasattr(self.value, name))

    def const_getattr(self, tx: "InstructionTranslatorBase", name: str) -> Any:
        if name == "__name__":
            return self.value.__name__
        return super().const_getattr(tx, name)

    def reconstruct_pycode(self, codegen) -> str:
        if self.source:
            return self.source.reconstruct_pycode(codegen)
        raise NotImplementedError(
            "Python codegen not implemented yet for sourceless UserDefinedClassVariable."
        )

    def get_real_python_backed_value(self) -> object:
        return self.value


class UserDefinedExceptionClassVariable(UserDefinedClassVariable):
    @property
    def fn(self) -> type[object]:
        return self.value

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        if self.source is None:
            # NB: If source is added via side effects, create the exception
            # object through side_effects as well. See FrozenDataClass creation
            var = tx.output.side_effects.track_new_user_defined_object(
                SourcelessBuilder.create(tx, BaseException),
                self,
                list(args),
                tx=tx,
            )
            var.call_method(tx, "__init__", list(args), dict(kwargs))
            return var
        return super().call_function(tx, args, kwargs)


class RemovableHandleClass:
    # Dummy class to pass to python_type of
    # RemovableHandleVariable
    # Useful for isinstance check on hooks
    pass


class RandomCallOnSource:
    """random_calls entry replayed on the runtime random.Random object at
    `source`, so the draw reads and advances that object's live state."""

    def __init__(self, source: Source, method_name: str) -> None:
        self.source = source
        self.method_name = method_name


def call_random_fn(
    tx: "InstructionTranslatorBase",
    fn: Callable[..., Any],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
    replay_fn: RandomCallOnSource | None = None,
) -> VariableTracker:
    from .builder import VariableBuilder

    random_obj = getattr(fn, "__self__", None)
    if random_obj in tx.output.side_effects:
        random_var = tx.output.side_effects[random_obj]
        if isinstance(random_var, variables.RandomVariable):
            return random_var.call_method(tx, fn.__name__, args, kwargs)

    args = [x.as_python_constant() for x in args]
    kwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
    random_call_index = len(tx.output.random_calls)
    # NB: it is probably not important for the example_value to be exactly correct,
    # we just need the right type
    example_value = fn(*args, **kwargs)
    source = RandomValueSource(random_call_index)
    tx.output.random_calls.append((replay_fn or fn, args, kwargs))  # type: ignore[arg-type]
    # TODO: arguably, this should route to wrap_symint/wrap_symfloat
    # (currently hypothetical), but I'm not going to poke my hand in
    # this nest for now
    return VariableBuilder(tx, source).wrap_unspecialized_primitive(example_value)


def can_guard_class_function_code(tx: "InstructionTranslatorBase", fn: object) -> bool:
    """Whether a function reached through an instance's class can get its
    CLOSURE_MATCH. A package must serialize every guard it keeps, and a function
    whose globals no importable module owns (one exec'd into a plain dict) has
    no portable form of that guard: under strict_precompile it would fail the
    compile. Under a package such a function stays unguarded, as it was before
    this guard existed."""
    return tx.output.package is None or is_portable_function_guard("CLOSURE_MATCH", fn)


def build_mro_method(
    tx: "InstructionTranslatorBase",
    fn: types.FunctionType,
    fn_source: Source,
    im_self: VariableTracker,
    method_source: Source | None,
) -> VariableTracker:
    """Bind fn, a function found on the class MRO of an object constructed
    during tracing.

    Such an object has no source of its own, so its methods are sourced through
    its class: fn_source is the function's entry in the defining class's
    __dict__, which lets bind_args track the function's closure cells. Guard the
    function's code as resolve_type_attr does, so that rebinding it on the class
    recompiles instead of replaying the traced body. A torch.compile wrapper is
    traced through its _torchdynamo_inline target, whose closure is not the
    wrapper's, so it gets a wrapper VT (as in resolve_type_attr) instead.
    """
    from .builder import VariableBuilder

    if inspect.getattr_static(fn, "_torchdynamo_inline", False):
        wrapper_vt = VariableBuilder.create_internal_wrapper_user_function(
            fn, "_torchdynamo_inline", source=fn_source
        )
        return variables.WrapperUserMethodVariable.create(
            wrapper_vt, im_self, source=method_source
        )
    if can_guard_class_function_code(tx, fn):
        fn_vt = variables.UserFunctionVariable.create_with_source(fn, fn_source)
    else:
        fn_vt = VariableBuilder.create_internal_user_function(fn, source=fn_source)
    return variables.UserMethodVariable(fn_vt, im_self, source=method_source)


class UserDefinedObjectVariable(UserDefinedVariable):
    """
    Mostly objects of defined type.  Catch-all for something where we only know the type.
    """

    # Set of base class methods that can be delegated to super() in user defined
    # vars. Used to check whether a method is overridden before delegating.
    _base_methods: set[Any] | None = None

    _nonvar_fields = {
        "value",
        "value_type",
        *UserDefinedVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: object,
        *,
        value_type: type | None = None,
        cls_source: Source | None = None,
        base_cls_vt: VariableTracker | None = None,
        init_args: list[VariableTracker] | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("tx", None)
        super().__init__(**kwargs)
        self.value = value
        self.value_type = value_type or type(value)
        if type(value) is not self.value_type:
            raise AssertionError(f"Expected type {self.value_type}, got {type(value)}")
        # This is used with __new__, when the new object is sourceless but the user class can be sourceful.
        self.cls_source = cls_source
        if cls_source is None and self.source is not None:
            self.cls_source = TypeSource(self.source)

        # These attributes are used to reconstruct the user defined object. The
        # pseudo code looks like this. Builtin C __new__ do not support kwargs,
        # so init_args is sufficient.
        #   obj = base_cls.__new__(user_cls, *args)
        self.base_cls_vt = base_cls_vt
        self.init_args = init_args

        # Cache inspect.getattr_static outputs for the same name. This is fine
        # because if there is a mutation for the name, we use side-effects infra
        # to early return the mutated value.
        self._looked_up_attrs: dict[str, object] = {}

        # This is to avoid getattr_static calls to look up the subobj from the self.value.__class__
        self._subobj_from_class: dict[str, object] = {}

        import torch.utils._pytree as pytree

        self.is_pytree_constant_class = pytree.is_constant_class(self.value_type)
        if pytree.is_constant_class(self.value_type) and self.source:
            install_guard(self.source.make_guard(GuardBuilder.EQUALS_MATCH))

        self._object_has_getattribute = object_has_getattribute(self.value)

    def __str__(self) -> str:
        inner = self.value_type.__name__
        if inner in [
            "builtin_function_or_method",
            "getset_descriptor",
            "method_descriptor",
            "method",
        ]:
            inner = str(getattr(self.value, "__name__", None))
        return f"{self.__class__.__name__}({inner})"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.value_type.__name__})"

    def reconstruct_pycode(self, codegen):
        if self.source:
            return self.source.reconstruct_pycode(codegen)
        raise NotImplementedError(
            "Python codegen not implemented yet for sourceless UserDefinedObjectVariable"
        )

    def python_type(self) -> type:
        return self.value_type  # type: ignore[return-value]

    def get_real_python_backed_value(self) -> object:
        return self.value

    def is_python_constant(self) -> bool:
        # The container base infers constness from the elements without probing
        # as_python_constant(), so it would report a user subclass as a constant
        # that as_python_constant() below refuses to build.
        return VariableTracker.is_python_constant(self)

    def as_python_constant(self) -> object:
        from ..utils import is_pybind11_enum_member

        if isinstance(
            self.value,
            (enum.Enum, torch.DispatchKey, torch._C._functorch.TransformType),
        ) or is_pybind11_enum_member(self.value):
            return self.value

        from torch.utils._triton import has_triton_package

        if has_triton_package():
            import triton.language as tl

            if isinstance(self.value, tl.constexpr):
                return self.value.value

        if self.is_pytree_constant_class and self.source:
            # NOTE pytree constants created in the torch.compile region will
            # NOT be guarded (even though they have a source set)
            return self.value
            # TODO else try reconstructing the object by, e.g., leveraging side
            # effects and `as_python_constant`.

        # Special case for _MaskModWrapper during legacy export: Dynamo creates
        # objects via __new__ without calling __init__, so self.value.fn is unset.
        # Reconstruct from the tracked side-effect attribute instead.
        from torch.nn.attention.flex_attention import _MaskModWrapper

        if isinstance(self.value, _MaskModWrapper):
            from torch._dynamo.symbolic_convert import InstructionTranslator

            tx = InstructionTranslator.current_tx()
            if tx is not None and tx.export:
                fn_vt = tx.output.side_effects.load_attr(self, "fn", deleted_ok=True)
                if fn_vt is not None:
                    # Let as_python_constant() raise the proper exception
                    # (e.g., ClosureConversionError for non-constant closures)
                    fn = fn_vt.as_python_constant()
                    return _MaskModWrapper(fn)

        return VariableTracker.as_python_constant(self)

    def as_proxy(self) -> object:
        if isinstance(self.value, enum.Enum):
            if isinstance(self.value, int):
                return int(self.value)
            return self.value
        # Same reason as as_python_constant above: the container base would
        # rebuild through python_type(), i.e. the user subclass.
        return VariableTracker.as_proxy(self)

    def guard_as_python_constant(self) -> object:
        if self.source:
            install_guard(self.source.make_guard(GuardBuilder.ID_MATCH))
            return self.value
        return super().guard_as_python_constant()

    def call_base_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        slotdef = self.lookup_slotdefs(name)
        if slotdef is None:
            return super(UserDefinedObjectVariable, self).call_method(  # noqa: UP008
                tx, name, args, kwargs
            )
        if name == "__getattribute__":
            # object.__getattribute__(obj, name) mirrors PyObject_GenericGetAttr,
            # which is implemented here by generic_getattr
            return slotdef.wrapper(
                self, tx, UserDefinedObjectVariable.generic_getattr, args, kwargs
            )
        mro = type(self).__mro__
        start = mro.index(UserDefinedObjectVariable) + 1
        owner = next(c for c in mro[start:] if slotdef.impl in c.__dict__)
        func = getattr(owner, slotdef.impl)
        return slotdef.wrapper(self, tx, func, args, kwargs)

    def nb_bool_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> "VariableTracker":
        # Mirrors slot_nb_bool:
        # https://github.com/python/cpython/blob/c09ccd9c429/Objects/typeobject.c#L9408-L9458
        res = self._maybe_call_special(tx, "__bool__", [])
        type_attr = self.lookup_class_mro_attr("__bool__")
        using_len = False

        if type_attr is None:
            raise_type_error(
                tx,
                f"'{self.python_type_name()}' cannot be interpreted as a boolean",
            )
        elif res is None:
            res = self._maybe_call_special(tx, "__len__", [])
            using_len = True

        if res is None:
            raise AssertionError("'res' should not be None")

        if using_len:
            return generic_is_true(tx, res)
        elif res.python_type() is bool:  # pybool_check
            return res
        else:
            if sys.version_info >= (3, 15):
                err_str = f"{self.python_qualified_name()}.__bool__() must return a bool, not {res.python_qualified_name()}"
            else:
                err_str = (
                    f"__bool__ should return bool, returned {res.python_type_name()}"
                )

            raise_type_error(tx, err_str)

    def tp_repr_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        if id(type(self.value)) in tx.output.created_enum_classes:
            variables.BuiltinVariable.check_format_slots(tx, self, ("__repr__",))
        # The type's tp_repr is its C base's or object_repr unless the class
        # defines __repr__, which installs slot_tp_repr.
        cls = type(self.value)
        if self.inherits_base_slot("__repr__") or cls.__repr__ is object.__repr__:
            return super().tp_repr_impl(tx)
        # slot_tp_repr: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10687-L10698
        res = self._maybe_call_special(tx, "__repr__", [])
        if res is not None:
            return res
        return VariableTracker.build(
            tx, f"<{cls.__name__} object at {REPR_ADDRESS_PLACEHOLDER}>"
        )

    def tp_str_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/typeobject.c#L9475
        if id(type(self.value)) in tx.output.created_enum_classes:
            slots = ("__str__", "__repr__")
            variables.BuiltinVariable.check_format_slots(tx, self, slots)
        if type(self.value).__str__ is object.__str__ or self.inherits_base_slot(
            "__str__"
        ):
            return super().tp_str_impl(tx)
        return self.SLOT0(tx, "__str__")

    def nb_index_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: PyNumber_Index checks tp_as_number->nb_index.
        if self.inherits_base_slot("__index__"):
            return super().nb_index_impl(tx)
        return self.SLOT0(tx, "__index__")

    def nb_int_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: slot_nb_int calls __int__(), PyNumber_Long validates the return type.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1538-L1550
        if self.inherits_base_slot("__int__"):
            return super().nb_int_impl(tx)
        return self.SLOT0(tx, "__int__")

    def nb_float_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: slot_nb_float calls __float__(), PyNumber_Float validates the return type.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1647-L1658
        if self.inherits_base_slot("__float__"):
            return super().nb_float_impl(tx)
        return self.SLOT0(tx, "__float__")

    def nb_negative_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: slot_nb_negative calls __neg__() via vectorcall_method.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L9361
        if self.inherits_base_slot("__neg__"):
            return super().nb_negative_impl(tx)
        return self.SLOT0(tx, "__neg__")

    def nb_positive_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: slot_nb_positive calls __pos__() via vectorcall_method.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L9361
        if self.inherits_base_slot("__pos__"):
            return super().nb_positive_impl(tx)
        return self.SLOT0(tx, "__pos__")

    def nb_absolute_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: slot_nb_absolute calls __abs__() via vectorcall_method.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L9406
        if self.inherits_base_slot("__abs__"):
            return super().nb_absolute_impl(tx)
        return self.SLOT0(tx, "__abs__")

    def nb_invert_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: slot_nb_invert calls __invert__() via vectorcall_method.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L9426
        if self.inherits_base_slot("__invert__"):
            return super().nb_invert_impl(tx)
        return self.SLOT0(tx, "__invert__")

    def torch_function_check(self) -> None:
        if not has_torch_function(self):
            raise AssertionError(
                f"calling torch function on object without __torch_function__ {self}"
            )

    def get_torch_fn(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self.torch_function_check()
        from .torch_function import get_torch_function_fn

        return get_torch_function_fn(tx, self)

    def call_torch_function(
        self,
        tx: "InstructionTranslatorBase",
        fn: VariableTracker,
        types: "TupleVariable",
        args: Sequence[Any],
        kwargs: dict[str, Any],
    ) -> VariableTracker:
        self.torch_function_check()

        from .torch_function import call_torch_function

        return call_torch_function(
            tx,
            self.get_torch_fn(tx),
            fn,
            types,
            args,
            kwargs,
        )

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/4833e1cc666375454e4f86aff11b6587968b3333/Objects/typeobject.c#L9337
        if self.inherits_base_slot("__contains__"):
            return super().sq_contains_impl(tx, item)

        type_attr = self.lookup_class_mro_attr("__contains__")
        if type_attr is NO_SUCH_SUBOBJ:
            raise_type_error(
                tx,
                f"'{self.python_type_name()}' object is not iterable",
            )
        if type_attr is None:
            raise_type_error(tx, f"{self.python_type_name()} is not a container")

        res = self._maybe_call_special(tx, "__contains__", [item])
        if res is None:
            # PySequenceIterSearch
            PySeqIterSearch = VariableTracker.build(
                tx, polyfills.impl_CONTAINS_OP_fallback
            )
            res = PySeqIterSearch.call_function(tx, [self, item], {})
        return generic_is_true(tx, res)

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/1ad0eef8ce8ec3db548be89c40fa427494e82814/Objects/typeobject.c#L10517
        if self.inherits_base_slot("__next__"):
            return super().tp_iternext_impl(tx)

        return self._vectorcall_method(tx, "__next__", [], {})

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/1ad0eef8ce8ec3db548be89c40fa427494e82814/Objects/typeobject.c#L10496
        if self.inherits_base_slot("__iter__"):
            return super().tp_iter_impl(tx)

        type_attr = self.lookup_class_mro_attr("__iter__")
        if type_attr is None:
            raise_type_error(
                tx,
                f"'{self.python_type_name()}' object is not iterable",
            )

        res = self._maybe_call_special(tx, "__iter__", [])
        has_dunder_getitem = type_attr and type_attr is not NO_SUCH_SUBOBJ

        if res:
            return res

        if not has_dunder_getitem:
            raise_type_error(
                tx,
                f"'{self.python_type_name()}' object is not iterable",
            )

        SeqIter = VariableTracker.build(tx, polyfills.builtins.sequence_iterator)
        return SeqIter.call_function(tx, [self], {})

    @staticmethod
    @functools.cache
    def _supported_random_functions() -> set[Any]:
        fns = {
            random.random,
            random.randint,
            random.randrange,
            random.uniform,
        }
        return fns

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/4833e1cc666375454e4f86aff11b6587968b3333/Objects/typeobject.c#L9370
        if self.inherits_base_slot("__getitem__"):
            return super().mp_subscript_impl(tx, key)
        return self.SLOT1(tx, "__getitem__", key)

    def inherits_base_slot(self, name: str) -> bool:
        method = self._maybe_get_baseclass_method(name)
        return self._base_methods is not None and method in self._base_methods

    def sq_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__mul__"):
            return super().sq_repeat_impl(tx, count)
        return self.nb_multiply_impl(tx, count)

    def sq_inplace_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__imul__"):
            return super().sq_inplace_repeat_impl(tx, count)
        return self.nb_inplace_multiply_impl(tx, count)

    def mp_ass_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/4833e1cc666375454e4f86aff11b6587968b3333/Objects/typeobject.c#L9373
        is_delete = value is None
        if self.inherits_base_slot("__delitem__" if is_delete else "__setitem__"):
            return super().mp_ass_subscript_impl(tx, key, value)
        if is_delete:
            return self._vectorcall_method(tx, "__delitem__", [key], {})
        else:
            return self._vectorcall_method(tx, "__setitem__", [key, value], {})

    def sq_ass_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/4833e1cc666375454e4f86aff11b6587968b3333/Objects/typeobject.c#L9373
        is_delete = value is None
        if self.inherits_base_slot("__delitem__" if is_delete else "__setitem__"):
            return super().sq_ass_item_impl(tx, key, value)
        if is_delete:
            return self._vectorcall_method(tx, "__delitem__", [key], {})
        else:
            return self._vectorcall_method(tx, "__setitem__", [key, value], {})

    def tp_descr_set_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L9455-L9477
        if value is None:
            return self._vectorcall_method(tx, "__delete__", [obj], {})
        else:
            return self._vectorcall_method(tx, "__set__", [obj, value], {})

    def _maybe_lookup_method(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker | None:
        type_attr = self.lookup_class_mro_attr(name)
        if type_attr is NO_SUCH_SUBOBJ:
            # The method doesn't exist
            return None
        if type_attr is None:
            # Method exists but it is set to None
            return variables.ConstantVariable.create(None)
        source = self.get_source_by_walking_mro(tx, name) if self.source else None

        # C slot wrapper / C method as a dunder: no Python body to trace.
        # pybind11 exposes methods as CPython instancemethods wrapping a builtin
        # function (e.g. ScriptDict.__repr__); those are equally untraceable,
        # detected by a __func__ that is not a Python function.
        is_c_special_method = isinstance(
            type_attr, (types.WrapperDescriptorType, types.MethodDescriptorType)
        ) or (
            torch._C._dynamo.utils.is_instancemethod(type_attr)  # type: ignore[attr-defined]
            and not isinstance(getattr(type_attr, "__func__", None), types.FunctionType)
        )
        if is_c_special_method:
            if not (self._base_methods is not None and type_attr in self._base_methods):
                unimplemented(
                    gb_type="C-implemented special method without VariableTracker model",
                    context=f"name={name}, type={self.python_type_name()}, attr={type_attr}",
                    explanation=(
                        f"'{self.python_type_name()}' implements '{name}' in C "
                        f"and Dynamo has no model for it."
                    ),
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            if isinstance(type_attr, types.WrapperDescriptorType):
                # WrapperDescriptor.tp_descr_get -> MethodWrapper
                return variables.MethodWrapperVariable(type_attr, self, source=source)
            elif isinstance(type_attr, types.MethodDescriptorType):
                # MethodDescriptor.tp_descr_get -> BuiltinMethod
                return variables.BoundBuiltinMethodVariable(
                    type_attr, self, source=source
                )

        if is_cython_function(type_attr):
            raise AssertionError(
                f"Cannot trace Cython function {name} on user-defined type {self.python_type_name()}"
            )
        elif (
            torch._C._dynamo.utils.is_instancemethod(type_attr)  # type: ignore[attr-defined]
            or is_data_descriptor(type_attr)
        ):
            return self.resolve_data_descriptor(tx, name, type_attr, source)
        else:
            return self.resolve_type_attr(tx, name, type_attr, source)

    def _lookup_method(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L2543-L2551
        m = self._maybe_lookup_method(tx, name)
        if m is None:
            raise_attribute_error(tx, name)
        return m

    def _vectorcall_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Mirrors CPython variant of vectorcall_method.
        # NOTE: Dynamo does not IMPLEMENT the vectorcall protocol, but we keep
        # the name for consistency with CPython's typeobject.c
        m = self._lookup_method(tx, name)
        return m.call_function(tx, args, kwargs)

    def _maybe_call_special(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
    ) -> VariableTracker | None:
        # Mirrors CPython variants of maybe_call_special_no_args and maybe_call_special_one_arg
        m = self._maybe_lookup_method(tx, name)
        if m is None:
            return None
        return m.call_function(tx, args, {})

    def _vectorcall_maybe(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
    ) -> VariableTracker:
        # Mirrors CPython's vectorcall_maybe: lookup `name` on the type's MRO
        # (NOT the instance), bind via the descriptor protocol, and call.
        # Returns NotImplemented if the attribute is missing.
        #
        # Crucially, this must NOT route through `call_method`, since
        # `call_method` re-dispatches dunders like __add__ back through
        # nb_<op>_impl -> SLOT1BIN, causing infinite recursion when the
        # type's __<op>__ is a C-implemented slot wrapper that has no
        # Python override.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L2968-L2989

        if self.inherits_base_slot(name):
            return self.call_base_method(tx, name, args, {})

        m = self._maybe_lookup_method(tx, name)
        if m is None:
            return variables.ConstantVariable.create(NotImplemented)
        return m.call_function(tx, args, {})

    def SLOT0(
        self,
        tx: "InstructionTranslatorBase",
        dunder: str,
    ) -> VariableTracker:
        # Mirrors CPython's SLOT0 macro (Objects/typeobject.c).
        return self._vectorcall_method(tx, dunder, [], {})

    def SLOT1(
        self,
        tx: "InstructionTranslatorBase",
        dunder: str,
        other: VariableTracker,
    ) -> VariableTracker:
        # Mirrors CPython's SLOT1 macro (Objects/typeobject.c).
        return self._vectorcall_method(tx, dunder, [other], {})

    def SLOT1BIN(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        dunder: str,
        rdunder: str,
        nb_slot: int,  # NB_OR, NB_AND, etc
        reverse: bool,
    ) -> VariableTracker:
        # Implement SLOT1BIN semantics from CPython
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L9202-L9246
        #
        # Direct translation of CPython's SLOT1BINFULL macro (Objects/typeobject.c).
        # The logic is a bit convoluted, but the main idea remains the same.
        # While implementing this I had some questions that might be worth
        # answering here:
        #
        # Q1) What does SLOT1BIN do?
        #
        # It bridges a C nb_slot to the corresponding Python-level dunder
        # methods, handling dispatch order (subclass priority, reflected calls)
        # correctly.
        #
        # Q2) Why does this macro exist?
        #
        # For built-in types, CPython dispatches binary operations through
        # C-level tp_as_number slots (e.g., nb_or). User-defined types don't
        # have a native C slot implementation, so CPython installs a wrapper
        # function (e.g., slot_nb_or) that maps the C slot interface to the
        # Python-level dunder methods (e.g., __or__ / __ror__). SLOT1BINFULL is
        # the body of that wrapper.
        #
        # Q3) Does SLOT1BIN implement the same logic as binary_op1?
        #
        # Not quite. binary_op1 (Objects/abstract.c) reads C slot pointers and
        # dispatches based on pointer identity. SLOT1BINFULL runs *inside* a
        # slot call and handles Python-level dispatch (MRO lookup, subclass
        # priority, NotImplemented fallthrough). They are complementary layers.
        #
        # Q4) What types can self and other be?
        #
        # SLOT1BINFULL is installed as the C slot for Python-defined types, so
        # at least one operand always has the slot wrapper (e.g., slot_nb_or).
        # The do_other / TESTFUNC checks determine if the *other* operand also
        # has a Python-defined slot:
        #
        #     int do_other = !Py_IS_TYPE(self, Py_TYPE(other)) &&
        #         Py_TYPE(other)->tp_as_number != NULL &&
        #         Py_TYPE(other)->tp_as_number->SLOTNAME == TESTFUNC;
        #     if (Py_TYPE(self)->tp_as_number != NULL &&
        #         Py_TYPE(self)->tp_as_number->SLOTNAME == TESTFUNC) { ... }
        #
        # TESTFUNC == slot_nb_or (for the | operator), so this is basically
        # asking "does this operand's type have a Python-defined dunder?" Native
        # C types (e.g., int) fail the check and are skipped.
        #
        # Q5) Can this cause infinite recursion?
        #
        # Not if the dunder methods are called directly (MRO lookup + direct
        # call), which is what CPython's vectorcall_maybe does. This is
        # equivalent to calling a.__or__(b) directly, NOT a | b, which would
        # re-enter the C slot layer and loop.

        def py_is_type(w_type: type, v_type: type) -> bool:
            return w_type is v_type

        def py_is_subtype(w_type: type, v_type: type) -> bool:
            return issubclass(w_type, v_type)

        self_, other_ = (other, self) if reverse else (self, other)

        s_type = self_.python_type()
        o_type = other_.python_type()

        # Check if other is a different type and has the number slots
        do_other = (
            not py_is_type(s_type, o_type)
            and type_implements_nb_slot(o_type, nb_slot)
            and isinstance(other_, UserDefinedObjectVariable)
        )

        if isinstance(self_, UserDefinedObjectVariable) and type_implements_nb_slot(
            s_type, nb_slot
        ):
            if do_other and py_is_subtype(o_type, s_type):
                # TODO: missing method_is_overloaded
                method_is_overloaded = self_._maybe_get_baseclass_method(
                    rdunder
                ) != other_._maybe_get_baseclass_method(rdunder)
                if method_is_overloaded:
                    r = other_._vectorcall_maybe(tx, rdunder, [self_])
                    if not is_nb_not_implemented(r):
                        return r
                    do_other = False

            r = self_._vectorcall_maybe(tx, dunder, [other_])
            if not is_nb_not_implemented(r) or py_is_type(o_type, s_type):
                return r

        if do_other:
            if not isinstance(other_, UserDefinedObjectVariable):
                raise AssertionError(
                    f"Expected UserDefinedObjectVariable, got {type(other_)}"
                )
            if other_._maybe_get_baseclass_method(rdunder):
                r = other_._vectorcall_maybe(tx, rdunder, [self_])
                if not is_nb_not_implemented(r):
                    return r

        return variables.ConstantVariable.create(NotImplemented)

    def nb_multiply_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self.SLOT1BIN(
            tx,
            other,
            "__mul__",
            "__rmul__",
            nb_slot=PyNumberSlots.NB_MULTIPLY,
            reverse=reverse,
        )

    def nb_matrix_multiply_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self.SLOT1BIN(
            tx,
            other,
            "__matmul__",
            "__rmatmul__",
            nb_slot=PyNumberSlots.NB_MATRIX_MULTIPLY,
            reverse=reverse,
        )

    def nb_inplace_matrix_multiply_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__imatmul__"):
            return super().nb_inplace_matrix_multiply_impl(tx, other)
        return self.SLOT1(tx, "__imatmul__", other)

    def nb_lshift_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10337-L10340
        return self.SLOT1BIN(
            tx,
            other,
            "__lshift__",
            "__rlshift__",
            nb_slot=PyNumberSlots.NB_LSHIFT,
            reverse=reverse,
        )

    def nb_inplace_lshift_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__ilshift__"):
            return super().nb_inplace_lshift_impl(tx, other)
        return self.SLOT1(tx, "__ilshift__", other)

    def nb_rshift_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10341-L10344
        return self.SLOT1BIN(
            tx,
            other,
            "__rshift__",
            "__rrshift__",
            nb_slot=PyNumberSlots.NB_RSHIFT,
            reverse=reverse,
        )

    def nb_inplace_rshift_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__irshift__"):
            return super().nb_inplace_rshift_impl(tx, other)
        return self.SLOT1(tx, "__irshift__", other)

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10354-L10355
        return self.SLOT1BIN(
            tx,
            other,
            "__or__",
            "__ror__",
            nb_slot=PyNumberSlots.NB_OR,
            reverse=reverse,
        )

    def nb_inplace_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L9494
        if self.inherits_base_slot("__ior__"):
            return super().nb_inplace_or_impl(tx, other)
        return self.SLOT1(tx, "__ior__", other)

    def nb_and_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L9472 (slot_nb_and)
        return self.SLOT1BIN(
            tx,
            other,
            "__and__",
            "__rand__",
            nb_slot=PyNumberSlots.NB_AND,
            reverse=reverse,
        )

    def nb_inplace_and_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__iand__"):
            return super().nb_inplace_and_impl(tx, other)
        return self.SLOT1(tx, "__iand__", other)

    def nb_xor_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L9473 (slot_nb_xor)
        return self.SLOT1BIN(
            tx,
            other,
            "__xor__",
            "__rxor__",
            nb_slot=PyNumberSlots.NB_XOR,
            reverse=reverse,
        )

    def nb_inplace_xor_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__ixor__"):
            return super().nb_inplace_xor_impl(tx, other)
        return self.SLOT1(tx, "__ixor__", other)

    def nb_add_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10315-L10318
        return self.SLOT1BIN(
            tx,
            other,
            "__add__",
            "__radd__",
            nb_slot=PyNumberSlots.NB_ADD,
            reverse=reverse,
        )

    def nb_inplace_add_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L9494
        if self.inherits_base_slot("__iadd__"):
            # update_one_slot copies an inherited sq_inplace_concat wrapper into
            # nb_inplace_add (both use wrap_binaryfunc), so a list/deque
            # subclass gets nb_inplace_add = list_inplace_concat.
            if type_implements_sq_inplace_concat(self.python_type()):
                return super().sq_inplace_concat_impl(tx, other)
            return super().nb_inplace_add_impl(tx, other)
        return self.SLOT1(tx, "__iadd__", other)

    def nb_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10319-L10322
        return self.SLOT1BIN(
            tx,
            other,
            "__sub__",
            "__rsub__",
            nb_slot=PyNumberSlots.NB_SUBTRACT,
            reverse=reverse,
        )

    def nb_inplace_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10362-L10363
        if self.inherits_base_slot("__isub__"):
            return super().nb_inplace_subtract_impl(tx, other)
        return self.SLOT1(tx, "__isub__", other)

    def nb_inplace_multiply_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__imul__"):
            return super().nb_inplace_multiply_impl(tx, other)
        return self.SLOT1(tx, "__imul__", other)

    def nb_floor_divide_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10323-L10326
        return self.SLOT1BIN(
            tx,
            other,
            "__floordiv__",
            "__rfloordiv__",
            nb_slot=PyNumberSlots.NB_FLOOR_DIVIDE,
            reverse=reverse,
        )

    def nb_inplace_floor_divide_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__ifloordiv__"):
            return super().nb_inplace_floor_divide_impl(tx, other)
        return self.SLOT1(tx, "__ifloordiv__", other)

    def nb_true_divide_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10327-L10330
        return self.SLOT1BIN(
            tx,
            other,
            "__truediv__",
            "__rtruediv__",
            nb_slot=PyNumberSlots.NB_TRUE_DIVIDE,
            reverse=reverse,
        )

    def nb_inplace_true_divide_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__itruediv__"):
            return super().nb_inplace_true_divide_impl(tx, other)
        return self.SLOT1(tx, "__itruediv__", other)

    def nb_remainder_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10331-L10334
        return self.SLOT1BIN(
            tx,
            other,
            "__mod__",
            "__rmod__",
            nb_slot=PyNumberSlots.NB_REMAINDER,
            reverse=reverse,
        )

    def nb_inplace_remainder_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if self.inherits_base_slot("__imod__"):
            return super().nb_inplace_remainder_impl(tx, other)
        return self.SLOT1(tx, "__imod__", other)

    def nb_divmod_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10335-L10336
        return self.SLOT1BIN(
            tx,
            other,
            "__divmod__",
            "__rdivmod__",
            nb_slot=PyNumberSlots.NB_DIVMOD,
            reverse=reverse,
        )

    def nb_power_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        z: VariableTracker | None,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L10319-L10322
        if z is not None:
            # Ternary pow(x, y, mod): __rpow__ is never called for 3-arg pow.
            if self.inherits_base_slot("__pow__"):
                return super().nb_power_impl(tx, other, z, reverse)
            base, exp = (other, self) if reverse else (self, other)
            return base.call_method(tx, "__pow__", [exp, z], {})
        return self.SLOT1BIN(
            tx,
            other,
            "__pow__",
            "__rpow__",
            nb_slot=PyNumberSlots.NB_POWER,
            reverse=reverse,
        )

    def nb_inplace_power_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        z: VariableTracker | None,
    ) -> VariableTracker:
        if self.inherits_base_slot("__ipow__"):
            return super().nb_inplace_power_impl(tx, other, z)
        return self.SLOT1(tx, "__ipow__", other)

    def nb_power_z_impl(
        self,
        tx: "InstructionTranslatorBase",
        v: VariableTracker,
        w: VariableTracker,
    ) -> VariableTracker:
        # CPython: type(z)->nb_power(v, w, z) for a Python class calls v.__pow__(w, z).
        if self.inherits_base_slot("__pow__"):
            return super().nb_power_z_impl(tx, v, w)
        return v.call_method(tx, "__pow__", [w, self], {})

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .. import trace_rules

        method = self._maybe_get_baseclass_method(name)
        if method is not None:
            if method is object.__init__:
                return VariableTracker.tp_init_impl(self, tx, args, kwargs)

            if isinstance(self.value, types.GeneratorType):
                unimplemented(
                    gb_type="call_method on generator",
                    context=f"object={self.value}, method={name}, args={args}, kwargs={kwargs}",
                    explanation="Detected a method call to a user-defined generator object. "
                    "This is not fully supported.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

            # torch.Generator methods like manual_seed(), get_state(), etc.
            # are stateful RNG operations that cannot be soundly traced.
            if (
                isinstance(self.value, torch._C.Generator)
                and name in trace_rules._GENERATOR_METHODS_THAT_GRAPH_BREAK
            ):
                unimplemented(
                    gb_type="torch.Generator method",
                    context=f"torch.Generator.{name}",
                    explanation=f"torch.Generator.{name}() is a stateful RNG "
                    "operation that cannot be soundly traced in the FX graph.",
                    hints=[*graph_break_hints.FUNDAMENTAL],
                )

            if isinstance(self, ConstDictVariable) and isinstance(
                method, types.MethodDescriptorType
            ):
                result = self.call_method_descriptor(tx, method, args, kwargs)
                if result is not None:
                    return result
            if self._base_methods is not None:
                overloaded = method not in self._base_methods
            else:
                base = getattr(object, name, None)
                overloaded = base is not None and method is not base
            tp_method = self.lookup_tp_method(name)
            if tp_method is not None and not overloaded:
                result = tp_method(self, tx, name, args, kwargs)
                if result is not None:
                    return result

            # Non-overridden base-class methods dispatch to the base VT via super()
            # (self is-a base VT under multiple inheritance).  Skip comparison ops:
            # they go through tp_richcompare_impl on the UserDefined*Variable
            # subclass, which avoids tracing tensor elements via list_cmp.
            if (
                self._base_methods is not None
                and method in self._base_methods
                and name not in self._slotdefs
            ):
                return super().call_method(tx, name, args, kwargs)

            # check for methods implemented in C++
            if isinstance(method, types.FunctionType):
                source = self.source
                source_fn = None
                if source:
                    source_fn = self.get_source_by_walking_mro(tx, name)
                # TODO(jansel): add a guard to check for monkey patching?
                from ..mutation_guard import unpatched_nn_module_init

                if method is torch.nn.Module.__init__:
                    method = unpatched_nn_module_init
                # Preserve the MRO-selected function and source. GenerationTracker
                # intentionally makes them differ for torch.nn.Module.__init__.
                return self.bind_class_function(
                    tx,
                    name,
                    method,
                    method_source=source,
                    fn_source=source_fn or (source and AttrSource(source, "__func__")),
                ).call_function(tx, args, kwargs)

            if method is list.__len__ and self.source and not (args or kwargs):
                install_guard(self.source.make_guard(GuardBuilder.SEQUENCE_LENGTH))
                return VariableTracker.build(tx, len(self.value))  # type: ignore[arg-type]

            if trace_rules.is_polyfilled_callable(method):  # type: ignore[arg-type]
                from .functions import PolyfilledFunctionVariable

                polyfill_handlers = PolyfilledFunctionVariable._get_polyfill_handlers()
                wrapped: Any = polyfill_handlers.get(method)  # type: ignore[arg-type]
                if wrapped is not None:
                    traceable_fn = wrapped.__torch_dynamo_polyfill__
                    from .builder import SourcelessBuilder

                    return SourcelessBuilder.create(tx, traceable_fn).call_function(
                        tx, [self, *args], kwargs
                    )

        if name == "__call__":
            unimplemented(
                gb_type="call to a callable object with no traceable __call__",
                context=f"object={self.value}",
                explanation="Dynamo could not trace a Python `__call__` method on "
                "this object.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

        return super().call_method(tx, name, args, kwargs)

    def sq_item_impl(
        self, tx: "InstructionTranslatorBase", key: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/4833e1cc666375454e4f86aff11b6587968b3333/Objects/typeobject.c#L9294
        if self.inherits_base_slot("__getitem__"):
            return super().sq_item_impl(tx, key)
        return self._vectorcall_method(tx, "__getitem__", [key], {})

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.inherits_base_slot("__init__"):
            return super().tp_init_impl(tx, args, kwargs)
        method = self._maybe_get_baseclass_method("__init__")
        if method is object.__init__:
            return VariableTracker.tp_init_impl(self, tx, args, kwargs)
        res = self._vectorcall_method(tx, "__init__", args, kwargs)
        if not res.is_constant_none():
            raise_type_error(
                tx, f"__init__() should return None, not {res.python_type_name()!r}"
            )
        return res

    def sq_concat_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L10373-L10374
        if self.inherits_base_slot("__add__"):
            return super().sq_concat_impl(tx, other)
        return self.nb_add_impl(tx, other)

    def sq_inplace_concat_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/typeobject.c#L10387-L10389
        if self.inherits_base_slot("__iadd__"):
            return super().sq_inplace_concat_impl(tx, other)
        return self.nb_inplace_add_impl(tx, other)

    def _length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/4833e1cc666375454e4f86aff11b6587968b3333/Objects/typeobject.c#L9266
        if self.inherits_base_slot("__len__"):
            return super().sq_length_impl(tx)

        res = self._vectorcall_method(tx, "__len__", [], {})

        # A symbolic length must stay symbolic: coercing it via __index__ /
        # PyNumber_AsSsize_t would specialize the shape to a constant and
        # defeat dynamic shapes. The runtime non-negativity check is skipped.
        if isinstance(res, variables.SymNodeVariable):
            return res

        res = pynumber_index(tx, res)
        if res.as_python_constant() < 0:
            raise_observed_exception(
                ValueError,
                tx,
                args=["__len__() should return >= 0"],
            )

        return pynumber_as_ssize_t(tx, res, OverflowError)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.inherits_base_slot("__len__"):
            return super().sq_length_impl(tx)
        return self._length_impl(tx)

    # ref: https://github.com/python/cpython/blob/4833e1cc666375454e4f86aff11b6587968b3333/Objects/typeobject.c#L9368
    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.inherits_base_slot("__len__"):
            return super().mp_length_impl(tx)
        return self._length_impl(tx)

    def tp_setattro_impl(
        self,
        tx: "InstructionTranslatorBase",
        name: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        dunder = "__delattr__" if value is None else "__setattr__"
        if self.inherits_base_slot(dunder):
            return super().tp_setattro_impl(tx, name, value)

        standard = _STANDARD_DELATTRS if value is None else _STANDARD_SETATTRS
        if getattr(type(self.value), dunder) in standard:
            return super().tp_setattro_impl(tx, name, value)

        if getattr(type(self.value), dunder) is getattr(threading.local, dunder):
            # local_setattro: __dict__ is read-only; anything else is the generic
            # setattr on the calling thread's dict (Modules/_threadmodule.c).
            if name.is_constant_match("__dict__"):
                raise_attribute_error(
                    tx,
                    f"'{self.python_type_name()}' object attribute '__dict__' is read-only",
                )
            return super().tp_setattro_impl(tx, name, value)

        args_ = [name] if value is None else [name, value]
        return self._vectorcall_method(tx, dunder, args_, {})

    def needs_slow_setattr(self) -> bool:
        return not is_standard_setattr(
            inspect.getattr_static(self.value, "__setattr__", None)
        ) and not isinstance(self.value, threading.local)

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return unpack_iterable(tx, self)

    def is_supported_random(self) -> bool:
        try:
            return self.value in self._supported_random_functions()
        except (TypeError, AttributeError):
            # TypeError: unhashable type
            # AttributeError: backing object may not be fully initialized
            return False

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if (
            self.is_supported_random()
            and all(k.is_python_constant() for k in args)
            and all(v.is_python_constant() for v in kwargs.values())
        ):
            return call_random_fn(tx, self.value, args, kwargs)  # type: ignore[arg-type]
        elif istype(self.value, types.MethodType):
            func = self.value.__func__
            obj = self.value.__self__
            obj_source = (
                AttrSource(self.source, "__self__") if self.source is not None else None
            )
            reconstructed = maybe_reconstruct_decorator_ctx_manager_clone(
                tx, func, obj, obj_source, args, kwargs
            )
            if reconstructed is not None:
                return reconstructed

            if self.source is None:
                unimplemented(
                    gb_type="attempted to call sourceless user-defined object as a method",
                    context=f"object={self.value}, function={func}, args={args}, kwargs={kwargs}",
                    explanation="Dynamo does not support this.",
                    hints=[
                        f"Ensure the user-defined object {self.value} is constructed outside the compiled region.",
                    ],
                )
            if self.source is None:
                raise AssertionError("source must not be None for bound method call")
            func_src = AttrSource(self.source, "__func__")
            func_var = VariableTracker.build(tx, func, func_src, realize=True)
            obj_src = AttrSource(self.source, "__self__")
            obj_var = VariableTracker.build(tx, obj, obj_src)
            return func_var.call_function(tx, [obj_var] + args, kwargs)  # type: ignore[arg-type]
        elif callable(self.value):
            if self.source:
                if self.cls_source is None:
                    raise AssertionError(
                        "cls_source must not be None for callable with source"
                    )
                source_attr = AttrSource(self.cls_source, "__call__")
                install_guard(source_attr.make_guard(GuardBuilder.CLOSURE_MATCH))
            return self.call_method(tx, "__call__", args, kwargs)  # type: ignore[arg-type]

        return super().call_function(tx, args, kwargs)

    def _check_for_getattr(self) -> object:
        return get_custom_getattr(self.value)

    def _is_c_defined_property(self, subobj: object) -> bool:
        if not isinstance(subobj, property):
            return False

        # pybind def_readwrite is implemented via PyCFunction. At the python level, it is visible as a property whose
        # fget is an instancemethod wrapper - https://docs.python.org/3/c-api/method.html#c.PyInstanceMethod_Check

        # If we have a PyCFunction, we make an assumption that there is no side effect.
        return isinstance(
            subobj.fget, types.BuiltinFunctionType
        ) or torch._C._dynamo.utils.is_instancemethod(subobj.fget)  # type: ignore[attr-defined]

    def _getattr_static(self, name: str) -> object:
        if name in self._looked_up_attrs:
            return self._looked_up_attrs[name]

        subobj = inspect.getattr_static(self.value, name, NO_SUCH_SUBOBJ)

        # In some cases, we have to do dynamic lookup because getattr_static is not enough. For example, threading.local
        # has side-effect free __getattribute__ and the attribute is not visible without a dynamic lookup.
        # NOTE we assume the following descriptors are side-effect-free as far
        # as Dynamo tracing is concerned.
        #
        # C-level descriptors (getset_descriptor for __dict__, member_descriptor
        # for __slots__) are always safe to resolve — their __get__ is
        # implemented in C and doesn't run user code, so __getattribute__
        # overrides are irrelevant.  The NO_SUCH_SUBOBJ and
        # _is_c_defined_property cases DO require the absence of a custom
        # __getattribute__ because they fall back to
        # type(self.value).__getattribute__ which could be user-overridden.
        if inspect.ismemberdescriptor(subobj) or inspect.isgetsetdescriptor(subobj):
            subobj = type(self.value).__getattribute__(self.value, name)
        elif not self._object_has_getattribute and (
            subobj is NO_SUCH_SUBOBJ  # e.g., threading.local
            or self._is_c_defined_property(subobj)
        ):
            # Call __getattribute__, we have already checked that this is not overridden and side-effect free. We don't
            # want to call getattr because it can be user-overridden.
            subobj = type(self.value).__getattribute__(self.value, name)
        elif self._object_has_getattribute and subobj is NO_SUCH_SUBOBJ:
            # If the object has an overridden getattribute method, Dynamo has
            # already tried tracing it, and encountered an AttributeError. We
            # call getattr_static only when the __getattribute__ tracing fails
            # (check tp_getattro_impl impl). So, it is safe here to raise the
            # AttributeError.
            raise AttributeError

        self._looked_up_attrs[name] = subobj
        return subobj

    def lookup_class_mro_attr(self, name: str) -> object:
        """Walk type(obj).__mro__ to find *name* in the class hierarchy.

        Cached wrapper around mro_lookup() for UDOV.  Only searches the
        class chain (type(obj).__mro__), NOT the metaclass chain.
        """
        if name in self._subobj_from_class:
            return self._subobj_from_class[name]

        result = mro_lookup(type(self.value), name)
        self._subobj_from_class[name] = result
        return result

    def bind_class_function(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        fn: types.FunctionType,
        *,
        method_source: Source | None,
        fn_source: Source | None,
    ) -> VariableTracker:
        """Bind fn, the function that `name` resolves to on type(self.value), to self.

        An object constructed during tracing has no source of its own, so when
        fn is the entry for `name` on its class MRO, the method is sourced
        through the class (see build_mro_method). The lookup reads the class
        dicts without running user code. It skips a function found only on the
        metaclass (e.g. EnumType's __getattr__ on Python < 3.12), which no MRO
        source can name, and a caller's substitute for the class entry (e.g.
        call_method's unpatched_nn_module_init), whose code and closure the
        class entry's source would not describe. Every other case keeps building
        fn off the builder with fn_source, so the accessor guard is not
        installed eagerly.
        """
        from .builder import VariableBuilder

        if (
            self.source is None
            and self.cls_source is not None
            and self.lookup_class_mro_attr(name) is fn
        ):
            return build_mro_method(
                tx, fn, self.get_source_by_walking_mro(tx, name), self, method_source
            )
        return variables.UserMethodVariable(
            VariableBuilder.create_internal_user_function(fn, source=fn_source),
            self,
            source=method_source,
        )

    def has_key_in_generic_dict(
        self, tx: "InstructionTranslatorBase", key: str
    ) -> bool:
        if tx.output.side_effects.has_pending_mutation_of_attr(
            self, key, AttrMutationKind.INSTANCE_DICT
        ):
            mutated_attr = tx.output.side_effects.load_attr(self, key, deleted_ok=True)
            return not isinstance(mutated_attr, variables.DeletedVariable)

        # TODO(guilhermeleobas): This can trigger a side effect
        return key in self.value.__dict__

    def get_source_by_walking_mro(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        *,
        plain_class_attribute: bool = False,
    ) -> DictGetItemSource:
        if self.cls_source is None:
            raise AssertionError("cls_source must not be None for MRO walk")

        descriptor = mro_lookup(type(self.value), name)
        if descriptor is not NO_SUCH_SUBOBJ:
            # Guard that the instance __dict__ does not shadow the
            # class attribute.  Skipped for data descriptors (those
            # with __set__, e.g. property) because Python gives data
            # descriptors priority over instance __dict__ in attribute
            # lookup — the instance dict can only be populated by
            # directly writing to obj.__dict__, not via setattr.
            if (
                self.source
                and hasattr(self.value, "__dict__")
                and name not in self.value.__dict__
                and not hasattr(descriptor, "__set__")
            ):
                install_guard(
                    self.source.make_guard(
                        functools.partial(
                            GuardBuilder.NOT_PRESENT_IN_GENERIC_DICT, attr=name
                        )
                    )
                )

            out_source = mro_attr_source(
                tx,
                type(self.value),
                self.cls_source,
                name,
                plain_class_attribute=plain_class_attribute,
                raw_metadata=isinstance(self, UserDefinedDictVariable),
            )
            if out_source is not None:
                return out_source

        unimplemented(
            gb_type="could not find name in object's mro",
            context=f"name={name}, object type={type(self.value)}, mro={type(self.value).__mro__}",
            explanation=f"Could not find name `{name}` in mro {type(self.value).__mro__}",
            hints=[
                f"Ensure the name `{name}` is defined somewhere in {self.value}'s type hierarchy.",
                *graph_break_hints.USER_ERROR,
            ],
        )

    def _class_vt(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.source:
            cls_source: Source | None = AttrSource(self.source, "__class__")
        else:
            # An instance built during tracing has no source of its own, but its
            # class can still be sourced (see cls_source in __init__). Keeping
            # that provenance is what makes constructing from `obj.__class__`
            # (e.g. dataclasses.replace) traceable.
            cls_source = self.cls_source
        return VariableTracker.build(tx, self.python_type(), cls_source)

    def _dict_is_c_descriptor(self) -> bool:
        # A class body may define __dict__ itself (e.g. as a property). type_ready
        # adds the per-type __dict__ getset with SetDefault, so the class body's
        # definition is what _PyType_Lookup finds; the modeled getset must then
        # decline and let the descriptor path handle it. Static C types declare
        # __dict__ as a PyMemberDef (e.g. SimpleNamespace), hence both kinds.
        attr = self.lookup_class_mro_attr("__dict__")
        return attr is NO_SUCH_SUBOBJ or isinstance(
            attr, (types.GetSetDescriptorType, types.MemberDescriptorType)
        )

    def _get_dict(self, tx: "InstructionTranslatorBase") -> VariableTracker | None:
        if isinstance(self, UserDefinedOrderedDictVariable):
            self.track_instance_namespace(tx, "__dict__")
            if self._object_has_getattribute:
                return None
        if not self._dict_is_c_descriptor():
            return None
        # threading.local has tp_dictoffset == 0 but a per-thread dict.
        if self.value_type.__dictoffset__ == 0 and not isinstance(
            self.value, threading.local
        ):
            raise_attribute_error(
                tx, f"'{self.python_type_name()}' object has no __dict__"
            )
        return self.get_dict_vt(tx)

    def _set_dict(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> VariableTracker | None:
        if not self._dict_is_c_descriptor():
            return None
        if self.value_type.__dictoffset__ == 0:
            raise_attribute_error(
                tx, f"'{self.python_type_name()}' object has no __dict__"
            )
        se = tx.output.side_effects
        names = [
            name
            for name, kind in se.attr_mutation_kinds.get(self, {}).items()
            if kind is AttrMutationKind.INSTANCE_DICT
        ]
        # Pending per-key writes target the old dict; replay would apply them
        # to the new one.
        # Resuming at the assignment would reload the source object's original
        # namespace, so a rebound source requires running the whole frame eagerly.
        rebound = isinstance(
            value, variables.DunderDictVariable
        ) and se.has_pending_mutation_of_attr(
            value.items.item, "__dict__", AttrMutationKind.GENERIC_SETATTR
        )
        if names or rebound:
            unimplemented(
                gb_type="Replacing an instance dictionary with pending mutations",
                context=f"source __dict__ rebound={rebound}, pending target writes={names}",
                explanation="Dynamo cannot replay the dictionary replacement and pending mutations in order.",
                hints=[*graph_break_hints.SUPPORTABLE],
                skip_frame=rebound,
                preserve_skip_frame_after_inline=rebound,
            )
        self.dict_vt = None
        store_attr_mutation(tx, self, "__dict__", value)
        return ConstantVariable.create(None)

    tp_getset = {
        "__class__": GetSet(_class_vt, unmodeled_setter),
        "__dict__": GetSet(_get_dict, _set_dict),
    }

    def slot_state(
        self, tx: "InstructionTranslatorBase", name: str, storage: str
    ) -> tuple[bool | None, VariableTracker | None]:
        effects = tx.output.side_effects
        if effects.has_pending_mutation_of_attr(
            self, storage, AttrMutationKind.GENERIC_SETATTR
        ):
            value = effects.load_attr(self, storage, deleted_ok=True)
            return not isinstance(value, variables.DeletedVariable), value
        present = _slot_is_set(self.value, name)
        if present is not None and self.source and not is_constant_source(self.source):
            guard = functools.partial(
                GuardBuilder.SLOT_PRESENCE, name=name, present=present
            )
            install_guard(self.source.make_guard(guard))
        return present, None

    def guard_attribute_absence(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> None:
        cls = type(self.value)
        guard_mro = _can_guard_lookup_hooks(cls)
        if (
            self.cls_source
            and not is_constant_source(self.cls_source)
            and (guard_mro or not self.source)
        ):
            # A new instance has only a class source to guard changes to its lookup hooks.
            if not self.source:
                _guard_getattribute(tx, cls, self.cls_source)
            mro_attr_source(tx, cls, self.cls_source, name, raw_metadata=True)
            mro_attr_source(tx, cls, self.cls_source, "__getattr__", raw_metadata=True)
        effects = tx.output.side_effects
        if not self.source or is_constant_source(self.source):
            return
        if any(
            effects.has_pending_mutation_of_attr(self, attr)
            for attr in (name, "__dict__")
        ):
            return
        offset = type.__dict__["__dictoffset__"].__get__(cls)
        namespace = self.lookup_class_mro_attr("__dict__")
        if (
            guard_mro
            and offset
            and not isinstance(namespace, types.GetSetDescriptorType)
            and self.cls_source is not None
            and not is_constant_source(self.cls_source)
            and not self._object_has_getattribute
            and type(self.lookup_class_mro_attr(name)) is property
        ):
            # The guarded data descriptor preempts the namespace, even when
            # its traced getter raises. HASATTR would call the getter again.
            return
        if issubclass(cls, threading.local) and not self._object_has_getattribute:
            # A per-thread namespace is guarded when lookup_instance_dict reads it.
            return
        if not guard_mro or (
            offset and not isinstance(namespace, types.GetSetDescriptorType)
        ):
            guard = functools.partial(GuardBuilder.HASATTR, attr=name)
            install_guard(self.source.make_guard(guard))
        elif offset and name not in object.__getattribute__(self.value, "__dict__"):
            # Guard ordinary instance storage without re-running a user getter.
            install_not_in_instance_dict_guard(self.source, name)

    def generic_getattr(
        self, tx: "InstructionTranslatorBase", name: str, *, call_getattr: bool = False
    ) -> VariableTracker:
        """Dynamo implementation of CPython's PyObject_GenericGetAttr.

        This mirrors object.__getattribute__ and is called from:
        - tp_getattro_impl (for objects without a custom __getattribute__)
        - SuperVariable.call_method (when super().__getattribute__() resolves
          to object.__getattribute__)
        - call_base_method for an explicit object.__getattribute__ call

        The algorithm: MRO walk → data descriptor → instance __dict__ →
        non-data descriptor / plain class attr → dynamic fallback →
        __getattr__ → AttributeError. Only tp_getattro_impl opts into the __getattr__ hook.
        """
        source: Source | None = AttrSource(self.source, name) if self.source else None

        if name == "__dict__" and self._dict_is_c_descriptor():
            if isinstance(self, UserDefinedOrderedDictVariable):
                self.track_instance_namespace(tx, name)
            elif not hasattr(self.value, name):
                raise_observed_exception(AttributeError, tx)
            return self.get_dict_vt(tx)

        # TODO(anijain2305) - Investigate if we need specialization for more
        # dunder attrs. inspect.getattr_static does not return correct value for
        # them.
        if name == "__class__":
            return self._class_vt(tx)

        from ..mutation_guard import unpatched_nn_module_init

        # ---- CPython attribute lookup algorithm ----
        # Mirror object.__getattribute__ (PyObject_GenericGetAttr):
        #   1. type_attr = lookup name in type(obj).__mro__
        #   2. if type_attr is a DATA descriptor → invoke it
        #   3. if name in obj.__dict__ → return as-is (no descriptor invocation)
        #   4. if type_attr is a non-data descriptor → invoke it
        #   5. if type_attr is a plain class variable → return it
        #   6. __getattr__ fallback
        #   7. raise AttributeError
        #
        # Between steps 5 and 6, we also handle objects with custom storage
        # that aren't visible via the MRO walk or instance __dict__ (step 5b).
        #
        # Step 1: Single MRO walk on the type (cached).
        type_attr = self.lookup_class_mro_attr(name)

        # Dynamo patches nn.Module.__init__ at import time to inject tracing
        # hooks.  Undo that here so the unpatched original is traced instead.
        if type_attr is torch.nn.Module.__init__:
            type_attr = unpatched_nn_module_init

        # Step 2: Data descriptors on the type take priority over instance dict.
        if type_attr is not NO_SUCH_SUBOBJ and is_data_descriptor(type_attr):
            if (
                call_getattr
                and istype(type_attr, property)
                and isinstance(self, variables.UnspecializedNNModuleVariable)
                and not self._is_c_defined_property(type_attr)
            ):
                out = variables.nn_module.module_property_getattr(
                    tx, self, self.cls_source, name, type_attr
                )
                if out is not None:
                    return out
            if isinstance(type_attr, types.MemberDescriptorType):
                effects = tx.output.side_effects
                storage = type_attr.__name__
                if writes := effects.attr_mutation_kinds.get(self):
                    # Only STORE_ATTR replay can resolve a later binding to this slot.
                    pending = [
                        key
                        for key, kind in writes.items()
                        if kind is AttrMutationKind.GENERIC_SETATTR
                    ]
                    if pending and (self.source or name != storage):
                        guard_slot_bindings(
                            tx,
                            self.value_type,
                            self.cls_source,
                            name,
                            storage,
                            *pending,
                        )
                    if self.lookup_class_mro_attr(storage) is not type_attr:
                        storage = name
                present, pending = self.slot_state(tx, name, storage)
                if effects.store_attr_mutations:
                    keys = {name, storage, "__getattribute__"}
                    if call_getattr and present is False:
                        keys.add("__getattr__")
                    effects.check_slot_mutations(self.value_type, keys)
                if present is False:
                    self.guard_attribute_absence(tx, name)
                    if call_getattr:
                        fallback = self.call_getattr_fallback(tx, name)
                        if fallback is not None:
                            return fallback
                if pending is not None:
                    name = storage
                elif present and name != type_attr.__name__ and self.source:
                    source = GenericAttrSource(self.source, name)
                    return VariableTracker.build(
                        tx, type_attr.__get__(self.value), source
                    )
            try:
                return self.resolve_data_descriptor(tx, name, type_attr, source)
            except ObservedAttributeError as exc:
                if not call_getattr:
                    raise
                return self._getattr_after_error(tx, name, exc)

        # Step 3: Instance __dict__ — return as-is, no descriptor invocation.
        ordered = isinstance(self, UserDefinedOrderedDictVariable)
        if ordered and self.lookup_tp_method(name) is not None:
            ns = self.track_instance_namespace(tx, name)
            if self._object_has_getattribute:
                supported = (types.MethodDescriptorType, types.FunctionType)
                pending = tx.output.side_effects.has_pending_mutation(self)
                if not self.source or pending or not isinstance(type_attr, supported):
                    self.unsupported_instance_state(name, "custom __getattribute__")
                # Re-entering the delegated getter could hide an instance shadow.
                attrs = GenericAttrSource(self.source, "__dict__")
                if type(ns) is not dict or any(type(key) is not str for key in ns):
                    self.unsupported_instance_state(name, "opaque instance keys")
                install_guard(attrs.make_guard(GuardBuilder.TYPE_MATCH))
                # Positional checks reject colliding keys without calling user equality.
                tx.output.guard_on_key_order.add(attrs)
                install_guard(attrs.make_guard(GuardBuilder.DICT_KEYS_MATCH))
                if name in ns:
                    shadow = DictGetItemSource(attrs, name)
                    return VariableTracker.build(tx, ns[name], shadow)
                cls = TypeSource(self.source)
                if not (selected := mro_attr_source(tx, self.value_type, cls, name)):
                    self.unsupported_instance_state(name, "unresolved owner")
                descriptor = VariableTracker.build(tx, type_attr, selected)
                owner = VariableTracker.build(tx, self.value_type, cls)
                return descriptor.tp_descr_get_impl(tx, self, owner)
        result = self.lookup_instance_dict(tx, name)
        if result is not None:
            return result

        # Step 4-5: Non-data descriptor or plain class attribute.
        if type_attr is not NO_SUCH_SUBOBJ:
            try:
                return self.resolve_type_attr(tx, name, type_attr, source)
            except ObservedAttributeError as exc:
                if not call_getattr:
                    raise
                return self._getattr_after_error(tx, name, exc)

        # Step 5b: Dynamic fallback for attributes that exist on the live
        # object but aren't visible to the static MRO walk or instance
        # __dict__ check above.  This covers objects with custom storage
        # backends (e.g. threading.local uses a per-thread dict not
        # accessible via obj.__dict__) and C extensions that store data
        # outside the normal Python object layout.
        #
        # This is NOT the same as the C-level data descriptor fallback in
        # resolve_data_descriptor (step 2): that handles descriptors found
        # on the type MRO (like member_descriptor for __slots__), while this
        # handles attributes that aren't on the type MRO at all.
        #
        # Only safe when the class doesn't override __getattribute__,
        # otherwise we'd run arbitrary user code.
        # Skip if side effects have mutations that supersede the live object.
        has_instance_mutations = tx.output.side_effects.has_pending_mutation_of_attr(
            self,
            name,
            (AttrMutationKind.INSTANCE_DICT, AttrMutationKind.GENERIC_SETATTR),
        ) or tx.output.side_effects.has_pending_mutation_of_attr(
            self, "__dict__", AttrMutationKind.GENERIC_SETATTR
        )
        if not self._object_has_getattribute and not has_instance_mutations:
            try:
                resolved = type(self.value).__getattribute__(self.value, name)
                source = self.maybe_wrap_nn_module_source_for_instance(tx, name, source)
                return VariableTracker.build(tx, resolved, source)
            except AttributeError:
                pass

        # Step 6: __getattr__ fallback.
        result = self.call_getattr_fallback(tx, name) if call_getattr else None
        if result is not None:
            return result

        # Step 7: AttributeError.
        self.guard_attribute_absence(tx, name)
        raise_observed_exception(
            AttributeError,
            tx,
            args=[f"'{type(self.value).__name__}' object has no attribute '{name}'"],
            kwargs={"name": variables.ConstantVariable.create(name), "obj": self},
        )

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        from .builder import VariableBuilder

        if self._object_has_getattribute:
            getattribute_fn = inspect.getattr_static(
                type(self.value), "__getattribute__"
            )
            new_source: AttrSource | None = (
                AttrSource(self.source, "__getattribute__") if self.source else None
            )

            try:
                return variables.UserMethodVariable(
                    # Keep this off VariableTracker.build. The builder installs
                    # a guard on the accessor eagerly; constructing directly
                    # records the source and leaves the guard to whoever
                    # consumes it. This path is generic, but an nn.Module
                    # reaching it with an eager guard here made the guard
                    # manager tag-unsafe (test/dynamo/test_guard_manager.py,
                    # test_nn_module_tag_overridden_getattr_safe).
                    VariableBuilder.create_internal_user_function(
                        getattribute_fn,
                        source=new_source and AttrSource(new_source, "__func__"),
                    ),
                    self,
                    source=new_source,
                ).call_function(tx, [VariableTracker.build(tx, name)], {})
            except ObservedAttributeError as exc:
                return self._getattr_after_error(tx, name, exc)

        return self.generic_getattr(tx, name, call_getattr=True)

    def resolve_data_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        type_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        """Handle data descriptors found on the type MRO (property, _tuplegetter, etc.)."""

        # TODO - Check what is this _is_c_defined_property and if this handling should be moved inside the PropertyVariable.
        if isinstance(type_attr, property) and not self._is_c_defined_property(
            type_attr
        ):
            # Source points to the descriptor in the class __dict__ via MRO
            # walk, not via AttrSource(cls, name) which would trigger the
            # descriptor protocol and skip past the property wrapper.
            if self.cls_source is not None:
                source = self.get_source_by_walking_mro(tx, name)
            prop_vt = variables.PropertyVariable.create(type_attr, source)
            return prop_vt.tp_descr_get_impl(
                tx, self, self.tp_getattro_impl(tx, "__class__")
            )
        if isinstance(type_attr, types.MemberDescriptorType):
            if tx.output.side_effects.has_pending_mutation_of_attr(
                self, name, AttrMutationKind.GENERIC_SETATTR
            ):
                result = tx.output.side_effects.load_attr(self, name, deleted_ok=True)
                if isinstance(result, variables.DeletedVariable):
                    raise_observed_exception(
                        AttributeError,
                        tx,
                        args=[
                            f"'{type(self.value).__name__}' object has no attribute '{name}'"
                        ],
                    )
                return result
            md_vt = variables.MemberDescriptorVariable.create(type_attr, source)
            return md_vt.tp_descr_get_impl(
                tx, self, self.tp_getattro_impl(tx, "__class__"), from_attribute=True
            )

        if isinstance(type_attr, types.GetSetDescriptorType):
            if tx.output.side_effects.has_pending_mutation_of_attr(
                self, name, AttrMutationKind.GENERIC_SETATTR
            ):
                result = tx.output.side_effects.load_attr(self, name, deleted_ok=True)
                if isinstance(result, variables.DeletedVariable):
                    raise_observed_exception(
                        AttributeError,
                        tx,
                        args=[
                            f"'{type(self.value).__name__}' object has no attribute '{name}'"
                        ],
                    )
                return result
            gs_vt = variables.GetSetDescriptorVariable.create(type_attr, source)
            return gs_vt.tp_descr_get_impl(
                tx, self, self.tp_getattro_impl(tx, "__class__")
            )

        if isinstance(type_attr, _collections._tuplegetter):
            tg_vt = variables.TupleGetterVariable.create(type_attr, source)
            return tg_vt.tp_descr_get_impl(
                tx, self, self.tp_getattro_impl(tx, "__class__")
            )

        get_fn = inspect.getattr_static(type(type_attr), "__get__", None)
        if isinstance(get_fn, types.FunctionType):
            # User-defined data descriptor with a Python __get__.
            return self.invoke_descriptor_get(tx, name, type_attr, source)

        # TODO - Check when are these called - and if we need to create new VTs.
        # Remaining C-level data descriptors (Cython attrs, etc.)
        # -- resolve via __getattribute__.
        try:
            resolved = type(self.value).__getattribute__(self.value, name)
        except AttributeError:
            raise_observed_exception(
                AttributeError,
                tx,
                args=[
                    f"'{type(self.value).__name__}' object has no attribute '{name}'"
                ],
            )
        return VariableTracker.build(tx, resolved, source)

    def resolve_type_attr(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        type_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        """Handle non-data descriptors and plain class attributes from the type MRO."""
        from ..mutation_guard import unpatched_nn_module_init
        from .builder import VariableBuilder

        if (
            type_attr is unpatched_nn_module_init
            or type_attr is torch.nn.Module.__init__
        ):
            type_attr = unpatched_nn_module_init

        can_use_mro_source = self.cls_source is not None

        # LOAD_ATTR + CALL (3.11+) never hits call_method unless getattr
        # returns CallMethodVariable. object_generic_getattr already does this;
        # UDOV must too, or tp_methods handlers are skipped and the class
        # function is inlined. That breaks when Dynamo has replaced the method
        # (Optimizer._init_group is wrapped with torch.compiler.disable).
        from .object_protocol import _is_method_type

        if self.lookup_tp_method(name) is not None and (
            _is_method_type(type_attr)
            or getattr(type_attr, "_torchdynamo_disable", False)
        ):
            if can_use_mro_source and isinstance(
                self,
                (UserDefinedOrderedDictVariable, variables.NNModuleHooksDictVariable),
            ):
                # Pin the class attribute selected by the MRO lookup.
                selected = self.get_source_by_walking_mro(tx, name)
                if ConstDictVariable.is_view_descriptor(type_attr):
                    install_guard(selected.make_guard(GuardBuilder.BUILTIN_MATCH))
                elif not isinstance(type_attr, types.FunctionType):
                    install_guard(selected.make_guard(GuardBuilder.ID_MATCH))
                elif can_guard_class_function_code(tx, type_attr):
                    install_guard(selected.make_guard(GuardBuilder.CLOSURE_MATCH))
            return variables.CallMethodVariable(self, name, source=source)

        if isinstance(type_attr, staticmethod):
            # Source points to the descriptor in the class __dict__ via MRO
            # walk, not via AttrSource(cls, name) which would trigger the
            # descriptor protocol and skip past the staticmethod wrapper.
            if can_use_mro_source:
                source = self.get_source_by_walking_mro(tx, name)
            sm_vt = variables.StaticMethodVariable.from_descriptor(
                tx, type_attr, source=source
            )
            return sm_vt.tp_descr_get_impl(
                tx, self, self.tp_getattro_impl(tx, "__class__")
            )
        elif isinstance(type_attr, classmethod):
            # Source points to the descriptor in the class __dict__ via MRO
            # walk, not via AttrSource(cls, name) which would trigger the
            # descriptor protocol and skip past the classmethod wrapper.
            if can_use_mro_source:
                source = self.get_source_by_walking_mro(tx, name)
            cm_vt = variables.ClassMethodVariable.from_descriptor(
                tx, type_attr, name, source=source
            )
            return cm_vt.tp_descr_get_impl(
                tx, self, self.tp_getattro_impl(tx, "__class__")
            )
        elif isinstance(type_attr, types.ClassMethodDescriptorType):
            cmd_vt = variables.ClassMethodDescriptorVariable.create(type_attr, source)
            return cmd_vt.tp_descr_get_impl(
                tx, self, self.tp_getattro_impl(tx, "__class__")
            )
        elif isinstance(type_attr, types.WrapperDescriptorType):
            class_vt = self.tp_getattro_impl(tx, "__class__")
            wd_vt = VariableBuilder.create_internal_wrapper_descriptor(
                type_attr, owner=class_vt, source=source
            )
            return wd_vt.tp_descr_get_impl(tx, self, class_vt)
        elif isinstance(type_attr, types.MethodDescriptorType):
            class_vt = self.tp_getattro_impl(tx, "__class__")
            md_vt = VariableBuilder.create_internal_method_descriptor(
                type_attr, owner=class_vt, source=source
            )
            return md_vt.tp_descr_get_impl(tx, self, class_vt)
        elif is_lru_cache_wrapped_function(type_attr):
            fn_source = source
            # An object constructed during tracing has no attribute source; give
            # the wrapped function its MRO source (see build_mro_method).
            if can_use_mro_source and self.source is None:
                fn_source = self.get_source_by_walking_mro(tx, name)
            fn_vt = VariableBuilder.create_internal_wrapper_user_function(
                type_attr, "__wrapped__", source=fn_source
            )
            return variables.WrapperUserMethodVariable.create(
                fn_vt, self, source=source
            )
        elif isinstance(type_attr, types.FunctionType):
            if inspect.getattr_static(type_attr, "_torchdynamo_inline", False):
                # Only the wrapper function gets the MRO source (the unbound
                # Cls.__dict__[name]). The bound method keeps the attribute
                # source, which is None for an object constructed during
                # tracing, so reconstructing the method can never rebuild the
                # unbound function in its place.
                fn_source = source
                if can_use_mro_source:
                    fn_source = self.get_source_by_walking_mro(tx, name)
                fn_vt = VariableBuilder.create_internal_wrapper_user_function(
                    type_attr, "_torchdynamo_inline", source=fn_source
                )
                return variables.WrapperUserMethodVariable.create(
                    fn_vt, self, source=source
                )
            # Function on the type MRO + not in instance dict → bound method.
            var_source = None
            if can_use_mro_source:
                var_source = self.get_source_by_walking_mro(tx, name)
            # The MRO walk is not always available: can_use_mro_source also
            # requires cls_source, and a torch function mode reaches here with
            # self.source set but cls_source None, for __torch_function__. Do
            # not drop this fallback - without a source here, bind_args builds
            # the method's closure sourcelessly and SourcelessBuilder fails on
            # a captured tensor (test_modes.py,
            # test_nested_torch_function_mode).
            fn_source = var_source or (
                self.source and AttrSource(TypeSource(self.source), name)
            )
            # A.m and a.m.__func__ must share one VT, so that a write to
            # A.m.__defaults__ is seen by a.m, before or after a.m is read.
            se = tx.output.side_effects
            if fn_source and type_attr in se:
                fn_vt = VariableTracker.build(tx, type_attr, fn_source)
            else:
                from .. import trace_rules

                # Guard __code__ only via the cls.__dict__ source; a GetAttr accessor
                # off TypeSource is not tag-safe.
                guard_code = can_guard_class_function_code(tx, type_attr)
                if var_source is not None and guard_code:
                    fn_vt = variables.UserFunctionVariable.create_with_source(
                        type_attr, var_source
                    )
                else:
                    fn_vt = VariableBuilder.create_internal_user_function(
                        type_attr, source=fn_source
                    )
                # Track only what the builder would build too, or a later
                # global read of an allow_in_graph function inlines it.
                if fn_source and trace_rules.lookup_callable(type_attr) is None:
                    fn_vt = se.track_object_existing(type_attr, fn_vt)
            if not isinstance(fn_vt, variables.BaseUserFunctionVariable):
                raise AssertionError(f"expected a function VT for {name}, got {fn_vt}")
            return variables.UserMethodVariable(fn_vt, self, source=source)
        # Check for a Python-level __get__ (non-data descriptor with traceable __get__).
        get_fn = inspect.getattr_static(type(type_attr), "__get__", None)
        if isinstance(get_fn, types.FunctionType):
            return self.invoke_descriptor_get(tx, name, type_attr, source)

        # TODO(tp_descr_get) - Investigate if we need a separate descriptor
        # VT for instancemethod and cython functions.
        if (
            torch._C._dynamo.utils.is_instancemethod(type_attr)  # type: ignore[attr-defined]
            or is_cython_function(type_attr)
        ):
            return variables.GetAttrVariable(self, name, type(type_attr), source=source)

        if inspect.ismethoddescriptor(type_attr):
            return variables.GetAttrVariable(self, name, source=source)

        # Plain class variable (or MethodType, C-level non-data descriptor
        # without __get__, etc.).
        if not self.source and self.cls_source is not None:
            source = mro_attr_source(
                tx, type(self.value), self.cls_source, name, raw_metadata=True
            )
        elif can_use_mro_source:
            source = self.get_source_by_walking_mro(
                tx,
                name,
                plain_class_attribute=(
                    not self._object_has_getattribute
                    and mro_lookup(type(type_attr), "__get__") is NO_SUCH_SUBOBJ
                ),
            )
        return VariableTracker.build(tx, type_attr, source)

    def invoke_descriptor_get(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        descriptor: object,
        source: Source | None,
    ) -> VariableTracker:
        """Trace a descriptor's __get__(instance, owner) call."""
        from .builder import VariableBuilder

        descriptor_source = None
        descriptor_get_source = None
        if self.cls_source:
            descriptor_source = self.get_source_by_walking_mro(tx, name)
            descriptor_get_source = AttrSource(TypeSource(descriptor_source), "__get__")
            descriptor_var = VariableTracker.build(tx, descriptor, descriptor_source)
        else:
            descriptor_var = VariableBuilder.create_internal_user_defined_object(
                descriptor
            )

        owner_var = VariableTracker.build(tx, type(self.value))
        # descriptor_get_source is type(descriptor).__get__, which is already
        # the function; it has no __func__ to unwrap.
        get_fn = descriptor.__get__.__func__  # type: ignore[union-attr]
        if descriptor_source is not None and self.source is None:
            # An object constructed during tracing (see build_mro_method). Name
            # __get__ through type(descriptor).__dict__: its code guard then sits
            # on a tag-safe TypeDict source, not on a GetAttr accessor off
            # TypeSource.
            get_fn_source = mro_attr_source(
                tx, type(descriptor), TypeSource(descriptor_source), "__get__"
            )
            if get_fn_source is not None:
                return build_mro_method(
                    tx,
                    get_fn,
                    get_fn_source,
                    descriptor_var,
                    AttrSource(descriptor_source, "__get__"),
                ).call_function(tx, [self, owner_var], {})
        return variables.UserMethodVariable(
            VariableBuilder.create_internal_user_function(
                get_fn, source=descriptor_get_source
            ),
            descriptor_var,
            source=descriptor_get_source,
        ).call_function(tx, [self, owner_var], {})

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker | None:
        source: Source | None = AttrSource(self.source, name) if self.source else None

        if tx.output.side_effects.has_pending_mutation_of_attr(
            self,
            name,
            (AttrMutationKind.INSTANCE_DICT, AttrMutationKind.GENERIC_SETATTR),
        ):
            result = tx.output.side_effects.load_attr(self, name, deleted_ok=True)
            if not isinstance(result, variables.DeletedVariable):
                return result
            return None

        if tx.output.side_effects.has_pending_mutation_of_attr(
            self, "__dict__", AttrMutationKind.GENERIC_SETATTR
        ):
            dict_vt = self.get_dict_vt(tx)
            if dict_vt.contains(name):
                return dict_vt.getitem(name)
            return None

        if (
            self.source
            and issubclass(self.value_type, threading.local)
            and not self._object_has_getattribute
        ):
            namespace = self.value.__dict__
            attrs = AttrSource(self.source, "__dict__")
            present = name in namespace
            if not is_constant_source(self.source):
                check = (
                    GuardBuilder.DICT_CONTAINS
                    if present
                    else GuardBuilder.DICT_NOT_CONTAINS
                )
                install_guard(attrs.make_guard(functools.partial(check, key=name)))
            if present:
                return VariableTracker.build(
                    tx, namespace[name], DictGetItemSource(attrs, name)
                )
            return None

        if hasattr(self.value, "__dict__") and name in self.value.__dict__:
            subobj = self.value.__dict__[name]
            source = self.maybe_wrap_nn_module_source_for_instance(tx, name, source)
            return VariableTracker.build(tx, subobj, source)

        return None

    def _getattr_after_error(
        self, tx: "InstructionTranslatorBase", name: str, exc: ObservedAttributeError
    ) -> VariableTracker:
        result = self.call_getattr_fallback(tx, name, exc=exc)
        if result is None:
            raise exc
        return result

    def call_getattr_fallback(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        *,
        exc: ObservedAttributeError | None = None,
    ) -> VariableTracker | None:
        pending = None
        effects = tx.output.side_effects
        if any(
            "__getattr__" in changes
            for changes in effects.store_attr_mutations.values()
        ):
            cls = VariableTracker.build(
                tx, self.value_type, self.cls_source, realize=True
            )
            if isinstance(cls, UserDefinedClassVariable) and (
                owner := cls.pending_setattr_owner(tx, "__getattr__")
            ):
                if exc is not None:
                    handle_observed_exception(tx)
                pending = effects.load_attr(owner, "__getattr__")
                if hasattr(pending.python_type(), "__get__"):
                    pending = pending.tp_descr_get_impl(tx, self, cls)
        getattr_fn = self._check_for_getattr() if pending is None else None
        if exc is not None and getattr_fn is not None:
            handle_observed_exception(tx)
        if pending is not None or isinstance(getattr_fn, types.FunctionType):
            if not self._object_has_getattribute:
                if self.cls_source is not None and not is_constant_source(
                    self.cls_source
                ):
                    mro_attr_source(tx, self.value_type, self.cls_source, name)
                # Install before inlining so nested graph breaks preserve the guard.
                # A traced deletion may leave the name present in the live dict.
                if (
                    self.source
                    and not is_constant_source(self.source)
                    and isinstance(
                        self.lookup_class_mro_attr("__dict__"),
                        types.GetSetDescriptorType,
                    )
                    and name not in object.__getattribute__(self.value, "__dict__")
                ):
                    install_not_in_instance_dict_guard(self.source, name)
            if pending is not None:
                out = pending.call_function(tx, [ConstantVariable.create(name)], {})
            elif (
                getattr_fn is unpatched_nn_module_getattr
                and isinstance(self, variables.UnspecializedNNModuleVariable)
                and istype(self.value._parameters, dict)  # type: ignore[attr-defined]
                and istype(self.value._buffers, dict)  # type: ignore[attr-defined]
                and istype(self.value._modules, dict)  # type: ignore[attr-defined]
            ):
                out = self.manually_trace_nn_module_getattr(tx, name)
            else:
                new_source = None
                if self.source:
                    new_source = AttrSource(self.source, "__getattr__")
                # For an object with a source, bind_class_function builds the
                # function off the builder (see the note in tp_getattro_impl
                # above), so the accessor guard is not installed eagerly.
                out = self.bind_class_function(
                    tx,
                    "__getattr__",
                    cast(types.FunctionType, getattr_fn),
                    method_source=new_source,
                    fn_source=new_source and AttrSource(new_source, "__func__"),
                ).call_function(tx, [variables.ConstantVariable.create(name)], {})

            if self.source and getattr_fn is torch.nn.Module.__getattr__:
                if isinstance(
                    out,
                    (
                        variables.UnspecializedNNModuleVariable,
                        variables.NNModuleVariable,
                    ),
                ):
                    out.set_nn_module_stack_source(  # type: ignore[attr-defined]
                        AttrSource(self.get_nn_module_stack_source(), name)  # type: ignore[attr-defined]
                    )
            if (
                self.source
                and self._object_has_getattribute
                and isinstance(self, variables.UnspecializedNNModuleVariable)
                and hasattr(self.value, "__dict__")
                and name not in self.value.__dict__
            ):
                # A pending deletion in the traced code can reach here with the
                # name still in the live dict; guarding absence then would fail
                # on the frame it was created.
                install_not_in_instance_dict_guard(self.source, name)
            return out

        elif getattr_fn is not None:
            unimplemented(
                gb_type="User-defined object with non-function __getattr__",
                context=f"object={self.value}, name={name}, getattr_fn={getattr_fn}",
                explanation=f"Found a non-function __getattr__ {getattr_fn} from a user-defined object {self.value} "
                f" when attempting to getattr `{name}`",
                hints=[
                    "Ensure the object's __getattr__ is a function type.",
                ],
            )

        return None

    def maybe_wrap_nn_module_source_for_instance(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        source: Source | None,
    ) -> Source | None:
        """Wrap source for nn.Module instance dict attribute access if needed."""
        if (
            source
            and isinstance(self, variables.UnspecializedNNModuleVariable)
            and (not tx.output.export or torch._dynamo.config.install_free_tensors)
        ):
            if name in ("_buffers", "_parameters"):
                if self.source is None:
                    raise AssertionError(
                        "source must not be None for _buffers/_parameters access"
                    )
                source = UnspecializedParamBufferSource(self.source, name)
            source = self._wrap_source(source)
        return source

    def is_hashable(self) -> bool:
        # Mirrors the __hash__ is None check in tp_hash_impl's MRO walk.
        # Returns "Is this hashable in CPython?", not "can Dynamo trace the hash?".
        # Unknown C hashes are hashable but graph-break in tp_hash_impl.
        return type(self.value).__hash__ is not None

    def hash_pending_slot(
        self, tx: "InstructionTranslatorBase"
    ) -> tuple[int, bool] | None:
        effects = tx.output.side_effects
        if not effects.store_attr_mutations:
            return None
        cls = self.python_type()
        changed = False
        source = None
        for index, (base, namespace) in enumerate(iter_mro_static_dicts(cls)):
            if base in effects and effects.has_pending_mutation_of_attr(
                effects[base], "__hash__"
            ):
                if (
                    not changed
                    and self.cls_source is not None
                    and not is_constant_source(self.cls_source)
                ):
                    source = self.cls_source
                    # Pin the MRO and classes skipped before the first pending write.
                    mro_attr_source(tx, cls, source, "__hash__")
                changed = True
                method = effects.load_attr(effects[base], "__hash__", deleted_ok=True)
                if isinstance(method, variables.DeletedVariable):
                    continue
                break
            if "__hash__" in namespace:
                if not changed:
                    return None
                slot_source = (
                    DictGetItemSource(
                        TypeDictSource(_mro_entry_source(cls, source, index)),
                        "__hash__",
                    )
                    if source is not None
                    else None
                )
                method = VariableTracker.build(tx, namespace["__hash__"], slot_source)
                break
            if source is not None:
                namespace_source = TypeDictSource(_mro_entry_source(cls, source, index))
                install_guard(
                    namespace_source.make_guard(
                        functools.partial(
                            GuardBuilder.DICT_NOT_CONTAINS, key="__hash__"
                        )
                    )
                )
        else:
            return None
        if method.is_constant_none():
            raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")
        if isinstance(method, variables.SkipFunctionVariable) and isinstance(
            descriptor := method.value, types.WrapperDescriptorType
        ):
            from .builder import VariableBuilder

            method = VariableBuilder.create_internal_wrapper_descriptor(
                descriptor,
                VariableTracker.build(tx, descriptor.__objclass__),
                method.source,
            )
        if (
            isinstance(method, variables.WrapperDescriptorVariable)
            or method.python_type() is types.FunctionType
        ):
            result = method.call_function(tx, [self], {})
        else:
            if mro_lookup(method.python_type(), "__get__") is not NO_SUCH_SUBOBJ:
                method = method.tp_descr_get_impl(tx, self, self._class_vt(tx))
            result = method.call_function(tx, [], {})
        return self._custom_hash_result(tx, result)

    def _custom_hash_result(
        self, tx: "InstructionTranslatorBase", result: VariableTracker
    ) -> tuple[int, bool]:
        from .constant import FakeIdVariable

        if isinstance(result, FakeIdVariable):
            return result.value, True
        if isinstance(result, variables.SymNodeVariable):
            return _normalize_custom_hash(int(result.evaluate_expr())), False
        # CPython's slot_tp_hash validates PyLong_Check(res):
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/typeobject.c#L9543-L9548
        try:
            result_type = result.python_type()
        except NotImplementedError:
            result_type = None
        if result_type is not None and not issubclass(result_type, int):
            raise_observed_exception(
                TypeError,
                tx,
                args=[
                    f"__hash__ method should return an integer, "
                    f"not '{result_type.__name__}'"
                ],
            )
        if not result.is_python_constant():
            unimplemented(
                gb_type="Non-constant __hash__ return",
                context=f"tp_hash_impl {self}",
                explanation=f"__hash__ returned a non-constant "
                f"{type(result).__name__}.",
                hints=[
                    "Ensure that your custom __hash__ function returns an integer.",
                    *graph_break_hints.USER_ERROR,
                ],
            )
        return _normalize_custom_hash(result.as_python_constant()), False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # Mirrors CPython's slot_tp_hash which looks up __hash__ via the MRO:
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/typeobject.c#L9521-L9565
        # __hash__ = None → PyObject_HashNotImplemented:
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/typeobject.c#L8066-L8085

        if (pending := self.hash_pending_slot(tx)) is not None:
            return pending

        if self.inherits_base_slot("__hash__"):
            # self is-a base VT (multiple inheritance); use its hash on self.
            return super().tp_hash_impl(tx)

        obj_type = type(self.value)

        # Walk the MRO to find the class that defines __hash__.
        for cls in obj_type.__mro__:
            if "__hash__" not in cls.__dict__:
                continue
            type_hash = cls.__dict__["__hash__"]
            if type_hash is None:
                raise_type_error(tx, f"unhashable type: '{obj_type.__name__}'")
            if cls is object:
                return super().tp_hash_impl(tx)
            if isinstance(type_hash, types.FunctionType):
                # Python __hash__: trace into it via resolve_type_attr.
                method_var = self.resolve_type_attr(
                    tx, "__hash__", type_hash, source=None
                )
                return self._custom_hash_result(
                    tx, method_var.call_function(tx, [], {})
                )
            try:
                in_allowlist = type_hash in _safe_c_tp_hash_funcs()
            except TypeError:
                in_allowlist = False
            if (
                cls.__module__ == "builtins"
                or in_allowlist
                or is_pybind11_enum_member(self.value)
            ):
                # C hash we know is safe to call at trace time.
                break
            unimplemented(
                gb_type="Untraceable C tp_hash",
                context=f"tp_hash_impl {self}",
                explanation=f"{cls.__name__} defines a C __hash__ that "
                f"Dynamo cannot trace into.",
                hints=[
                    f"Use torch._dynamo.allow_c_slot({cls.__name__}) to "
                    f"register it as safe if its slots are pure and "
                    f"deterministic.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        if self._base_methods is not None:
            # self is-a base VT (multiple inheritance); use its hash on self.
            return super().tp_hash_impl(tx)
        return hash(self.value), False

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        """MRO walk for tp_richcompare, analogous to slot_tp_richcompare.

        https://github.com/python/cpython/blob/3.13/Objects/typeobject.c#L9421-L9468
        """
        from .constant import ConstantVariable

        obj_type = type(self.value)

        for cls in obj_type.__mro__:
            if op not in cls.__dict__:
                continue

            if cls is object:
                break

            method = cls.__dict__[op]

            if isinstance(method, types.FunctionType):
                resolved = self.resolve_type_attr(tx, op, method, source=None)
                if resolved is not None:
                    # Disable nested graph breaks so that if the user's
                    # comparison method graph-breaks, it propagates to
                    # COMPARE_OP (which runs eagerly) instead of splitting
                    # mid-method.  Once PR #179844 lands (which defaults
                    # allow_nested_graph_breaks=False on
                    # inline_user_function_return), this override becomes
                    # unnecessary.
                    from unittest.mock import patch

                    with patch.object(
                        resolved, "should_allow_nested_graph_breaks", lambda: False
                    ):
                        return resolved.call_function(tx, [other], {})
                break

            # C comparison method. For a builtin-container subclass (multiple
            # inheritance) the base VT already implements this type's C-level
            # comparison (e.g. ConstDictVariable for dict, SetVariable for set).
            # Delegate to it (below) instead of constant-folding or graph-breaking.
            if self._base_methods is not None:
                break

            in_allowlist = False
            try:
                in_allowlist = method in _safe_c_slots()
            except TypeError:
                pass
            if (
                cls.__module__ == "builtins"
                or in_allowlist
                or is_pybind11_enum_member(self.value)
            ):
                other_val = other.get_real_python_backed_value()
                if other_val is not NO_SUCH_SUBOBJ:
                    try:
                        result = method(self.value, other_val)
                        return ConstantVariable.create(result)
                    except Exception:
                        pass
                return ConstantVariable.create(NotImplemented)
            unimplemented(
                gb_type="Untraceable C tp_richcompare",
                context=f"tp_richcompare_impl {self} {op}",
                explanation=f"{cls.__name__} defines a C comparison method "
                f"that Dynamo cannot trace into.",
                hints=[
                    f"Use torch._dynamo.allow_c_slot({cls.__name__}) to "
                    f"register it as safe if its comparison methods are pure "
                    f"and deterministic.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        if self._base_methods is not None:
            return super().tp_richcompare_impl(tx, other, op)

        return VariableTracker.tp_richcompare_impl(self, tx, other, op)

    def call_tree_map_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "variables.functions.UserFunctionVariable",
        map_fn: "VariableTracker",
        rest: "list[VariableTracker]",
        tree_map_kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        """Emulate tree_map behavior for user-defined objects.

        In pytree, a type is a leaf if it is NOT in SUPPORTED_NODES.
        User-defined objects (that are not registered with register_pytree_node)
        are always treated as leaves. This works for both torch.utils._pytree
        and optree implementations.
        """
        # Determine which tree_map implementation is being used
        tree_map_module = getattr(getattr(tree_map_fn, "fn", None), "__module__", "")
        is_optree = tree_map_module.startswith("optree")

        if is_optree:
            # Check optree's registry - need to handle namespaces
            # In optree, types can be registered globally (type in registry)
            # or with a namespace ((namespace, type) in registry)
            try:
                import optree
                from optree.registry import _NODETYPE_REGISTRY

                # Check if registered globally
                # Namedtuples and structseqs are implicitly pytree nodes
                is_registered = (
                    self.value_type in _NODETYPE_REGISTRY
                    or optree.is_namedtuple_class(self.value_type)
                    or optree.is_structseq_class(self.value_type)
                )

                # Also check if registered with a namespace that's being used
                if not is_registered:
                    namespace_var = tree_map_kwargs.get("namespace")
                    if namespace_var is not None:
                        try:
                            namespace = namespace_var.as_python_constant()
                            # Check for namespaced registration
                            is_registered = (
                                namespace,
                                self.value_type,
                            ) in _NODETYPE_REGISTRY
                        except NotImplementedError:
                            # Can't determine namespace at compile time, fall back
                            return self._tree_map_fallback(
                                tx,
                                tree_map_fn,
                                map_fn,
                                rest,
                                tree_map_kwargs,
                            )
            except ImportError:
                # Can't import optree registry, fall back to tracing
                import logging

                log = logging.getLogger(__name__)
                log.warning(
                    "Failed to import optree.registry._NODETYPE_REGISTRY, "
                    "falling back to tracing for tree_map"
                )
                return self._tree_map_fallback(
                    tx,
                    tree_map_fn,
                    map_fn,
                    rest,
                    tree_map_kwargs,
                )
        else:
            # Check pytorch's pytree registry
            import torch.utils._pytree as pytree

            # Namedtuples and structseqs are implicitly pytree nodes
            is_registered = (
                self.value_type in pytree.SUPPORTED_NODES
                or pytree.is_namedtuple_class(self.value_type)
                or pytree.is_structseq_class(self.value_type)
            )

        # If not registered, it's a leaf and we should apply the map_fn directly
        if not is_registered:
            return map_fn.call_function(tx, [self, *rest], {})

        # The type is registered in pytree - we need to fall back to tracing
        # the actual tree_map implementation since we don't have the flattening
        # logic implemented here
        return self._tree_map_fallback(
            tx,
            tree_map_fn,
            map_fn,
            rest,
            tree_map_kwargs,
        )

    def call_tree_map_with_path_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "variables.functions.UserFunctionVariable",
        map_fn: "VariableTracker",
        rest: "list[VariableTracker]",
        tree_map_kwargs: "dict[str, VariableTracker]",
        keypath: "tuple[Any, ...]",
    ) -> "VariableTracker":
        """Emulate tree_map_with_path behavior for user-defined objects.

        Same logic as call_tree_map_branch but passes keypath to the map function.
        """
        tree_map_module = tree_map_fn.get_module()
        is_optree = tree_map_module.startswith("optree")

        if is_optree:
            try:
                import optree
                from optree.registry import _NODETYPE_REGISTRY

                is_registered = (
                    self.value_type in _NODETYPE_REGISTRY
                    or optree.is_namedtuple_class(self.value_type)
                    or optree.is_structseq_class(self.value_type)
                )

                if not is_registered:
                    namespace_var = tree_map_kwargs.get("namespace")
                    if namespace_var is not None:
                        try:
                            namespace = namespace_var.as_python_constant()
                            is_registered = (
                                namespace,
                                self.value_type,
                            ) in _NODETYPE_REGISTRY
                        except NotImplementedError:
                            return self._tree_map_with_path_fallback(
                                tx,
                                tree_map_fn,
                                map_fn,
                                rest,
                                tree_map_kwargs,
                                keypath,
                            )
            except ImportError:
                return self._tree_map_with_path_fallback(
                    tx,
                    tree_map_fn,
                    map_fn,
                    rest,
                    tree_map_kwargs,
                    keypath,
                )
        else:
            import torch.utils._pytree as pytree

            is_registered = (
                self.value_type in pytree.SUPPORTED_NODES
                or pytree.is_namedtuple_class(self.value_type)
                or pytree.is_structseq_class(self.value_type)
            )

        if not is_registered:
            keypath_var = variables.TupleVariable(
                [VariableTracker.build(tx, k) for k in keypath]
            )
            return map_fn.call_function(tx, [keypath_var, self, *rest], {})

        return self._tree_map_with_path_fallback(
            tx,
            tree_map_fn,
            map_fn,
            rest,
            tree_map_kwargs,
            keypath,
        )


class FrozenDataClassVariable(UserDefinedObjectVariable):
    """Frozen dataclass variable for as_proxy/as_python_constant/hashability.

    Construction is handled by the generic polyfill path (tracing through
    the auto-generated __init__). Field values are retrieved dynamically
    via tp_getattro_impl using InstructionTranslator.current_tx().
    """

    hash_fields: list[VariableTracker] | None = None
    _nonvar_fields = {"hash_fields", *UserDefinedObjectVariable._nonvar_fields}

    def _get_field_vt(self, field_name: str) -> VariableTracker:
        from torch._dynamo.symbolic_convert import InstructionTranslator

        tx = InstructionTranslator.current_tx()
        return self.tp_getattro_impl(tx, field_name)

    def as_python_constant(self) -> object:
        from dataclasses import fields

        import torch.utils._pytree as pytree

        if not istype(
            self.value, (pytree.TreeSpec, pytree.LeafSpec, pytree.ConstantNode)
        ):
            raise NotImplementedError(
                "currently can't reconstruct arbitrary frozen dataclass instances"
            )

        if istype(self.value, pytree.LeafSpec):
            return pytree.treespec_leaf()

        args: list[object] = []
        kwargs: dict[str, object] = {}
        for field in fields(self.value):  # type: ignore[arg-type]
            if field.init:
                data = self._get_field_vt(field.name).as_python_constant()
                if getattr(field, "kw_only", False):
                    kwargs[field.name] = data
                else:
                    args.append(data)

        return self.python_type()(*args, **kwargs)

    def as_proxy(self) -> object:
        from dataclasses import fields

        args: list[object] = []
        kwargs: dict[str, object] = {}
        for field in fields(self.value):  # type: ignore[arg-type]
            proxy = self._get_field_vt(field.name).as_proxy()
            if hasattr(field, "kw_only") and field.kw_only:
                kwargs[field.name] = proxy
            else:
                args.append(proxy)

        return self.python_type()(*args, **kwargs)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.source is not None:
            codegen(self.source)
            return
        codegen.append_output(
            codegen.create_load_const_unchecked(self.as_python_constant())
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.value_type.__name__})"

    def record_hash_fields(
        self, tx: "InstructionTranslatorBase", fields: TupleVariable
    ) -> None:
        cls = self.python_type()
        method = mro_lookup(cls, "__hash__")
        if (
            not isinstance(method, types.FunctionType)
            or method.__code__ is not tx.f_code
            or tx.current_instruction is not tx.instructions[-2]
            or tx.instructions[-1].opname != "RETURN_VALUE"
            or mro_lookup(cls, "__getattribute__") is not object.__getattribute__
            or mro_lookup(cls, "__getattr__") is not NO_SUCH_SUBOBJ
        ):
            return
        # Only `return hash((self.field, ...))` has known hash inputs. Large field
        # tuples build a list first. Other operations can introduce process-local data.
        receiver = tx.f_code.co_varnames[0]
        for i, inst in enumerate(tx.instructions[:-2]):
            if inst.opname == "LOAD_ATTR":
                # A property or lookup hook can return an already folded, salted integer.
                prev = tx.instructions[i - 1]
                if (
                    prev.opname not in ("LOAD_FAST", "LOAD_FAST_BORROW")
                    or prev.argval != receiver
                ):
                    return
                attr = mro_lookup(cls, inst.argval)
                if (
                    attr is not NO_SUCH_SUBOBJ
                    and type(attr) is not types.MemberDescriptorType
                    and (
                        mro_lookup(type(attr), "__get__") is not NO_SUCH_SUBOBJ
                        or not self._dict_is_c_descriptor()
                        or self.lookup_instance_dict(tx, inst.argval) is None
                    )
                ):
                    return
            elif inst.opname not in {
                "RESUME",
                "PUSH_NULL",
                "BUILD_TUPLE",
                "BUILD_LIST",
                "LIST_APPEND",
                "LIST_TO_TUPLE",
                "PRECALL",
            } and (inst.opname, inst.argval) not in (
                ("LOAD_FAST", receiver),
                ("LOAD_FAST_BORROW", receiver),
                ("LOAD_GLOBAL", "hash"),
                ("LOAD_CONST", ()),
                ("CALL_INTRINSIC_1", 6),
            ):
                return
        self.hash_fields = fields.items

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        pending = self.hash_pending_slot(tx)
        self.hash_fields = None
        if pending is not None:
            return pending
        if mro_lookup(self.python_type(), "__hash__") is object.__hash__:
            if (
                self.source
                and not is_constant_source(self.source)
                and _can_guard_mro(tx, self.source)
            ):
                slot = mro_attr_source(
                    tx,
                    self.python_type(),
                    TypeSource(self.source),
                    "__hash__",
                    raw_metadata=True,
                )
                if slot is not None:
                    install_guard(
                        slot.make_guard(GuardBuilder.FUNCTION_MATCH),
                        self.source.make_guard(GuardBuilder.ID_MATCH),
                    )
                    return object.__hash__(self.value), False
            return VariableTracker.tp_hash_impl(self, tx)

        return super().tp_hash_impl(tx)


class SourcelessGraphModuleVariable(UserDefinedObjectVariable):
    def __init__(
        self,
        value: object,
        **kwargs: Any,
    ) -> None:
        super().__init__(value, **kwargs)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        fn_variable = VariableTracker.build(tx, self.value.forward.__func__)  # type: ignore[attr-defined]
        args = [self] + args
        return tx.inline_user_function_return(
            fn_variable,
            args,
            kwargs,
        )


class UserDefinedExceptionObjectVariable(UserDefinedObjectVariable, ExceptionVariable):
    def __init__(self, value: object, **kwargs: Any) -> None:
        init_args = kwargs.get("init_args", [])
        super().__init__(value, exc_type=type(value), args=init_args, **kwargs)
        self._base_methods = (
            base_exception_methods
            if isinstance(value, BaseException)
            else base_exception_methods
        )

    @property
    def fn(self) -> Callable[..., object]:
        return self.value_type

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Inherited C exception __init__ (BaseException.__init__, a method
        # descriptor) is a no-op here; args are captured via __new__.  Mirrors
        # call_method's __init__ handling.
        method = self._maybe_get_baseclass_method("__init__")
        if method and inspect.ismethoddescriptor(method) and len(kwargs) == 0:
            return variables.ConstantVariable.create(None)
        return super().tp_init_impl(tx, args, kwargs)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # ExceptionVariable.reconstruct hardcodes `from builtins import
        # <name>`, which is only correct for the true builtin exceptions it
        # was designed to model. self.exc_type here is an arbitrary
        # user-defined class, so import it from its actual defining module
        # instead.

        codegen.add_push_null(
            lambda: codegen.load_import_from(
                self.exc_type.__module__, self.exc_type.__name__
            )
        )
        codegen.foreach(self.args)
        codegen.call_function(len(self.args), False)

        def codegen_attr(name: str) -> None:
            attr = getattr(self, name)
            if not attr.is_constant_match(True, False, None):
                codegen.dup_top()
                codegen(attr)
                codegen.extend_output(codegen.rot_n(2))
                codegen.store_attr(name)

        codegen_attr("__context__")
        codegen_attr("__cause__")
        codegen_attr("__suppress_context__")


class InspectVariable(UserDefinedObjectVariable):
    """Handles inspect.Signature and inspect.Parameter objects.

    Short-circuits property accesses to avoid tracing property getters,
    redirecting them to the underlying private attributes directly.
    """

    _PROPERTY_REDIRECTS: dict[type, dict[str, str]] = {
        inspect.Signature: {"parameters": "_parameters"},
        inspect.Parameter: {"kind": "_kind", "name": "_name"},
    }

    @staticmethod
    def is_matching_object(obj: object) -> bool:
        return type(obj) in InspectVariable._PROPERTY_REDIRECTS

    @staticmethod
    def is_matching_class(obj: object) -> bool:
        return obj in InspectVariable._PROPERTY_REDIRECTS

    def _redirect(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker | None:
        redirects = self._PROPERTY_REDIRECTS.get(type(self.value), {})
        if name in redirects:
            return super().tp_getattro_impl(tx, redirects[name])
        return None

    def _parameters(self, tx: "InstructionTranslatorBase") -> VariableTracker | None:
        return self._redirect(tx, "parameters")

    def _kind(self, tx: "InstructionTranslatorBase") -> VariableTracker | None:
        return self._redirect(tx, "kind")

    def _name(self, tx: "InstructionTranslatorBase") -> VariableTracker | None:
        return self._redirect(tx, "name")

    # inspect.Signature.parameters and inspect.Parameter.name/.kind are Python
    # `property` objects (getset-like). Redirect to the private backing slots to
    # avoid tracing the property getters. The redirect is per-type, so a getter
    # declines (returns None) when the attribute doesn't apply to self.value.
    tp_getset = {
        "parameters": GetSet(_parameters, readonly_setter),
        "kind": GetSet(_kind, readonly_setter),
        "name": GetSet(_name, readonly_setter),
    }


class KeyedJaggedTensorVariable(UserDefinedObjectVariable):
    @staticmethod
    def is_matching_object(obj: object) -> bool:
        mod = sys.modules.get("torchrec.sparse.jagged_tensor")
        return mod is not None and type(obj) is mod.KeyedJaggedTensor

    def __init__(self, value: object, **kwargs: Any) -> None:
        from torchrec.sparse.jagged_tensor import (  # type: ignore[import-not-found]
            KeyedJaggedTensor,
        )

        if type(value) is not KeyedJaggedTensor:
            raise AssertionError(f"Expected KeyedJaggedTensor, got {type(value)}")
        super().__init__(value, **kwargs)

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if (
            torch._dynamo.config.force_unspec_int_unbacked_size_like_on_torchrec_kjt
            and self.source is not None
            and name in ("_length_per_key", "_offset_per_key")
        ):
            with TracingContext.patch(force_unspec_int_unbacked_size_like=True):
                return super().tp_getattro_impl(tx, name)
        return super().tp_getattro_impl(tx, name)


_CONSTANT_BASE_TYPES = (int, float, str, complex)


class UserDefinedConstantVariable(UserDefinedObjectVariable):
    """
    Base for user-defined objects that subclass immutable constant types
    (int, float, str, complex). Each builtin base has a subclass below that also
    inherits the builtin's constant VT, so its slots and methods come through
    the MRO, as for UserDefinedListVariable and ListVariable.
    """

    _constant_base: type

    def as_python_constant(self) -> Any:
        return self.value

    def as_proxy(self) -> Any:
        # Put the plain builtin in the graph, not the user subclass instance.
        return self._constant_base(self.value)

    @staticmethod
    def cls_for(value_type: type) -> "type[UserDefinedConstantVariable]":
        base = next(b for b in value_type.__mro__ if b in _CONSTANT_BASE_TYPES)
        return {
            int: UserDefinedIntVariable,
            float: UserDefinedFloatVariable,
            str: UserDefinedStrVariable,
            complex: UserDefinedComplexVariable,
        }[base]


class UserDefinedIntVariable(UserDefinedConstantVariable, IntConstantVariable):
    _constant_base = int
    _base_methods = int_methods


class UserDefinedFloatVariable(UserDefinedConstantVariable, FloatConstantVariable):
    _constant_base = float
    _base_methods = float_methods


class UserDefinedStrVariable(UserDefinedConstantVariable, StrConstantVariable):
    _constant_base = str
    _base_methods = str_methods


class UserDefinedComplexVariable(UserDefinedConstantVariable, ComplexConstantVariable):
    _constant_base = complex
    _base_methods = complex_methods


class IntWrapperVariable(UserDefinedObjectVariable):
    # Dummy class to check if the object is an IntWrapper, and turn it into a
    # symint
    @staticmethod
    def is_matching_object(obj: object) -> bool:
        mod = sys.modules.get("torch.export.dynamic_shapes")
        return mod is not None and type(obj) is mod._IntWrapper


class RemovableHandleVariable(VariableTracker):
    REMOVED = -1

    @staticmethod
    def create() -> "RemovableHandleVariable":
        return RemovableHandleVariable(mutation_type=ValueMutationNew())

    def __init__(
        self,
        mutation_type: MutationType | None = None,
        # index of the registration in the side_effects owned register_hook/handle list, used during removal.
        idx: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.mutation_type = mutation_type
        self.idx = idx

    def remove(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.idx != self.REMOVED:
            if self.idx is None:
                raise AssertionError("idx must not be None for hook removal")
            tx.output.side_effects.remove_hook(self.idx)
            self.idx = self.REMOVED
        return variables.ConstantVariable.create(None)

    tp_methods = {"remove": Method(remove)}

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.idx == self.REMOVED:
            # Hook has already been removed, return a dummy handle
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    "torch._dynamo.utils", "invalid_removeable_handle"
                )
            )
            codegen.extend_output(create_call_function(0, False))
            return
        # unreachable due to codegen.add_cache() when the hook is installed
        super().reconstruct(codegen)

    def python_type(self) -> type[object]:
        return RemovableHandleClass


_DictKeyT = TypeVar("_DictKeyT", bound=VariableTracker | HashableTracker)


class UserDefinedDictVariable(UserDefinedObjectVariable, ConstDictVariable):
    """
    Represents user defined objects that are subclasses of dict.

    A UserDefinedDict is a dict with some extra fields: the object *is* the dict
    storage (self.items) plus its instance __dict__.  Content mutations land on
    self.items directly
    """

    _nonvar_fields = {
        *UserDefinedObjectVariable._nonvar_fields,
        *ConstDictVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: object,
        items: dict[_DictKeyT, VariableTracker] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value, items=items if items is not None else {}, **kwargs)
        self._base_methods = dict_methods

    def _new_dict(
        self, items: dict[HashableTracker, VariableTracker]
    ) -> "ConstDictVariable":
        # A copy of a dict subclass is a plain dict in CPython, not the
        # subclass. Also avoids ConstDictVariable._new_dict's type(self)(items),
        # which would misfire on this class's (value, items) constructor.
        return ConstDictVariable(self.items.copy(), mutation_type=ValueMutationNew())

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # Dict implements __len__ via mp_length (mapping protocol), not
        # sq_length (sequence protocol). Redirect so generic_size works.
        return self.mp_length_impl(tx)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        init = self._maybe_get_baseclass_method("__init__")
        if init is collections.OrderedDict.__init__:
            return OrderedDictVariable.tp_init_impl(self, tx, args, kwargs)
        if init is dict.__init__:
            # dict_init calls the real C-level update directly, bypassing any
            # subclass override of update() -- self.call_method would
            # dispatch to an override if the subclass defines one, which is
            # wrong here (verified by CPython's test_override_update).
            return ConstDictVariable.tp_init_impl(self, tx, args, kwargs)
        return super().tp_init_impl(tx, args, kwargs)

    def debug_repr(self) -> str:
        if type(self.value).__repr__ is collections.Counter.__repr__:
            items = list(self.items.items())
            try:
                items = sorted(
                    items,
                    key=lambda item: item[1].as_python_constant(),
                    reverse=True,
                )
            except (NotImplementedError, TypeError):
                pass
            if not items:
                return f"{type(self.value).__name__}()"
            contents = ", ".join(
                f"{key.vt.debug_repr()}: {value.debug_repr()}" for key, value in items
            )
            return f"{type(self.value).__name__}({{{contents}}})"
        return super().debug_repr()


class UserDefinedOrderedDictVariable(UserDefinedDictVariable, OrderedDictVariable):
    """
    Represents user defined objects that are subclasses of collections.OrderedDict.

    OrderedDict-backed storage (self.items is an OrderedDict, from
    OrderedDictVariable._cpython_type) plus the OrderedDict-only methods
    (move_to_end, popitem(last=)) come from OrderedDictVariable in the MRO; the
    dict-subclass behaviour comes from UserDefinedDictVariable.
    """

    _nonvar_fields = {
        *UserDefinedDictVariable._nonvar_fields,
        *OrderedDictVariable._nonvar_fields,
    }

    def track_instance_namespace(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> dict[Any, Any] | None:
        namespace = self.lookup_class_mro_attr("__dict__")
        # A mixin can supply the instance-dict getset before OrderedDict.
        if not (
            isinstance(namespace, types.GetSetDescriptorType)
            and namespace.__name__ == "__dict__"
            and type.__subclasscheck__(namespace.__objclass__, self.value_type)
        ):
            self.unsupported_instance_state(name, "custom __dict__")
        if self.source is None:
            return None
        value = object.__getattribute__(self.value, "__dict__")
        source = GenericAttrSource(self.source, "__dict__")
        tx.output.ordered_dict_namespaces[source] = value, self
        return value


# TODO: move to dicts.py alongside ConstDictVariable.
# Currently blocked by circular imports (dicts.py ↔ user_defined.py).
class DefaultDictVariable(ConstDictVariable):
    """
    Represents collections.defaultdict instances.

    CPython's defaultdict is implemented in C:
    https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L2177-L2180

    default_factory is a field on the C struct (defdictobject.default_factory),
    not a Python instance attribute, so we model it as a field on the VT.
    """

    _cpython_type = collections.defaultdict

    def __init__(
        self,
        items: dict[VariableTracker, VariableTracker] | None = None,
        default_factory: VariableTracker | None = None,
        default_factory_modified: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(items or {}, **kwargs)
        if default_factory is None:
            from .constant import ConstantVariable

            default_factory = ConstantVariable.create(None)
        self.default_factory = default_factory
        self.default_factory_modified = default_factory_modified

    def python_type(self) -> type:
        return collections.defaultdict

    @staticmethod
    def is_supported_factory(
        tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> bool:
        val = arg.get_real_python_backed_value()
        if val is not NO_SUCH_SUBOBJ:
            cls = type(val)
            if not type_is_immutable(cls):
                src = arg.source
                source = TypeSource(src) if src else getattr(arg, "cls_source", None)
                effects = tx.output.side_effects
                if source is None or (
                    effects.store_attr_mutations
                    and any(
                        base in effects
                        and effects.has_pending_mutation_of_attr(
                            effects[base], "__call__"
                        )
                        for base, _ in iter_mro_static_dicts(cls)
                    )
                ):
                    unimplemented(
                        gb_type="Default factory with unguardable call slot",
                        context=f"factory type: {cls}",
                        explanation="Dynamo cannot guard this factory's mutable call slot.",
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
                slot = mro_attr_source(tx, cls, source, "__call__", raw_metadata=True)
                if slot is not None:
                    contains = functools.partial(
                        GuardBuilder.DICT_CONTAINS, key="__call__"
                    )
                    install_guard(slot.base.make_guard(contains))
            return val is None or callable(val)
        return pycallable_check(maybe_get_python_type(arg))

    def is_python_constant(self) -> bool:
        if not self.default_factory.is_python_constant():
            return False
        return super().is_python_constant()

    def as_python_constant(self) -> Any:
        if not self.default_factory.is_python_constant():
            raise AsPythonConstantNotImplementedError(
                self,
                "defaultdict default_factory is not a Python constant",
            )
        factory = self.default_factory.as_python_constant()
        result = collections.defaultdict(None, super().as_python_constant())
        result.default_factory = factory
        return result

    def debug_repr(self) -> str:
        if self.default_factory is None:
            raise AssertionError("default_factory must not be None in debug_repr")
        return (
            f"defaultdict({self.default_factory.debug_repr()}, {super().debug_repr()})"
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/3.13/Modules/_collectionsmodule.c#L2373-L2405
        # defdict_repr calls PyDict_Type.tp_repr directly and guards only the
        # default_factory repr.
        base = super().tp_repr_impl(tx).as_python_constant()
        with repr_guard(self.default_factory) as recursive:
            factory = "..." if recursive else tracked_repr(tx, self.default_factory)
        return VariableTracker.build(
            tx, f"{self.python_type_name()}({factory}, {base})"
        )

    def _set_default_factory(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> VariableTracker:
        # PyMember_SetOne on a T_OBJECT member: deleting stores NULL, which
        # reads back as None. CPython type-checks the factory at __missing__
        # time, not on assignment, so anything is accepted here.
        if value is None:
            value = variables.ConstantVariable.create(None)
        if type(self) is DefaultDictVariable and (
            value.unwrap() is self.default_factory.unwrap()
            or (value.is_constant_none() and self.default_factory.is_constant_none())
        ):
            return variables.ConstantVariable.create(None)
        for snapshot in tx.output.tree_map_factories:
            snapshot.setdefault(self, self.default_factory)
        self.default_factory = value
        se = tx.output.side_effects
        if not se.is_attribute_mutation(self):
            se.track_attribute_mutation_new(self)
        se.mutation(self, dict_contents=False)
        self.default_factory_modified = True
        return variables.ConstantVariable.create(None)

    # ref: defdict_members[] in CPython Modules/_collectionsmodule.c
    # {"default_factory", T_OBJECT, offsetof(defdictobject, default_factory)}
    tp_members = {
        "default_factory": Member(lambda s, _: s.default_factory, _set_default_factory),
    }

    def _missing_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: "VariableTracker",
    ) -> "VariableTracker":
        """defaultdict.__missing__: auto-vivification via default_factory.

        https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L2233-L2254
        """

        if self.default_factory.is_constant_none():
            raise_observed_exception(KeyError, tx, args=[key])
        default_var = self.default_factory.call_function(tx, [], {})
        self.call_method(tx, "__setitem__", [key, default_var], {})
        return default_var

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L2356-L2395
        if not pyanydict_check(other):
            return variables.ConstantVariable.create(NotImplemented)

        # The leftmost defaultdict supplies the constructor and factory.
        left, right = (other, self) if reverse else (self, other)
        owner = left if isinstance(left, DefaultDictVariable) else self
        cls = VariableTracker.build(tx, type).call_function(tx, [owner], {})
        new = cls.call_function(tx, [owner.default_factory, left], {})
        if not isinstance(new, ConstDictVariable):
            # PyDict_Update rejects a non-dict returned by the subclass constructor.
            raise_observed_exception(
                SystemError, tx, args=["bad argument to internal function"]
            )
        tx.output.side_effects.mutation(new)
        new.dict_merge(tx, right)
        return new

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # defaultdict.__init__(self, default_factory=None, *args, **kwargs)
        # https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L2072
        # Extract default_factory, delegate rest to dict.__init__
        if len(args) >= 1:
            if self.is_supported_factory(tx, args[0]):
                self._set_default_factory(tx, args[0])
                args = list(args[1:])
            else:
                # CPython raises TypeError for non-callable first arg
                raise_observed_exception(
                    TypeError,
                    tx,
                    args=["first argument must be callable or None"],
                )
        else:
            self._set_default_factory(tx, None)
        # Remaining args go to dict.__init__ (== dict.update) on this object.
        return ConstDictVariable.tp_init_impl(self, tx, args, kwargs)

    def _missing(
        self, tx: "InstructionTranslatorBase", args: list[VariableTracker], kwargs
    ) -> "VariableTracker":
        if len(args) != 1:
            raise_args_mismatch(tx, "__missing__", "1 args", f"{len(args)} args")
        return self._missing_impl(tx, args[0])

    def _copy(
        self, tx: "InstructionTranslatorBase", args: list[VariableTracker], kwargs
    ) -> "VariableTracker":
        # defaultdict.copy() / copy.copy(dd) both create a new defaultdict
        # https://github.com/python/cpython/blob/6280bb547840b609feedb78887c6491af75548e8/Modules/_collectionsmodule.c#L2290-L2293
        from .builder import SourcelessBuilder

        new_dd = tx.output.side_effects.track_new_user_defined_object(
            SourcelessBuilder.create(tx, dict),
            SourcelessBuilder.create(tx, collections.defaultdict),
            [],
            tx=tx,
        )
        if not isinstance(new_dd, DefaultDictVariable):
            raise AssertionError(f"Expected DefaultDictVariable, got {type(new_dd)}")
        new_dd._set_default_factory(tx, self.default_factory)
        new_dd.items.update(self.items)
        return new_dd

    tp_methods = {
        "__missing__": Method(_missing),
        "copy": Method(_copy),
        "__copy__": Method(_copy),
    }


class UserDefinedDefaultDictVariable(UserDefinedDictVariable, DefaultDictVariable):
    """
    defaultdict subclasses, and defaultdicts constructed inside the graph.

    The exact builtin is DefaultDictVariable (a ConstDictVariable); this tier
    adds the instance __dict__ compartment that a heap type has.
    """

    _cpython_type = collections.defaultdict

    def __init__(
        self,
        value: object,
        default_factory: VariableTracker | None = None,
        items: dict[_DictKeyT, VariableTracker] | None = None,
        **kwargs: Any,
    ) -> None:
        UserDefinedDictVariable.__init__(self, value, items=items, **kwargs)
        self._base_methods = defaultdict_methods
        if default_factory is None:
            default_factory = variables.ConstantVariable.create(None)
        self.default_factory = default_factory


class UserDefinedSetVariable(UserDefinedObjectVariable, SetVariable):
    """
    Represents user defined objects that are subclasses of set.
    """

    _nonvar_fields = {
        *UserDefinedObjectVariable._nonvar_fields,
        *SetVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: object,
        items: Iterable[VariableTracker] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value, items=items if items is not None else [], **kwargs)
        self._base_methods = set_methods

    def _new_set(self, items: "Iterable[HashableTracker]") -> "SetVariable":
        # A new set built from a set subclass (union, difference, ...) is a plain
        # set in CPython, not the subclass.  Also avoids SetVariable._new_set's
        # type(self)(items), which would misfire on this class's (value, items)
        # constructor.
        result = SetVariable(list(items), mutation_type=ValueMutationNew())
        result.insertion_history = None
        return result


class UserDefinedFrozenDictVariable(UserDefinedObjectVariable, FrozenDictVariable):
    _nonvar_fields = {
        *UserDefinedObjectVariable._nonvar_fields,
        *FrozenDictVariable._nonvar_fields,
    }

    if torch._has_frozendict:
        _base_methods = {
            method for method in torch._frozendict.__dict__.values() if callable(method)
        } | {object.__init__}

    def __init__(
        self, value: object, items=None, init_args=None, **kwargs: Any
    ) -> None:
        if items is None and init_args:
            initial = init_args[0]
            if not isinstance(initial, FrozenDictVariable):
                raise AssertionError(
                    f"Expected FrozenDictVariable, got {type(initial)}"
                )
            kwargs["raw_storage"] = initial.storage
        super().__init__(value, items=items, init_args=init_args, **kwargs)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.mp_length_impl(tx)


class UserDefinedFrozensetVariable(UserDefinedObjectVariable, FrozensetVariable):
    """
    Represents user defined objects that are subclasses of frozenset.
    """

    _nonvar_fields = {
        *UserDefinedObjectVariable._nonvar_fields,
        *FrozensetVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: object,
        items: Iterable[VariableTracker | HashableTracker] | None = None,
        init_args: list[VariableTracker] | None = None,
        *,
        input_members: list[VariableTracker] | None = None,
        uses_stored_member_hashes: bool = False,
        **kwargs: Any,
    ) -> None:
        tx = kwargs.pop("tx", None)
        if items is None:
            # frozenset is immutable: frozenset.__new__(cls, iterable) populates
            # the content at construction (__init__ is a no-op), so materialize
            # from the __new__ args.  Mirror call_frozenset's do-not-rehash fast
            # path: reuse a set/dict operand's stored HashableTracker keys rather
            # than re-hashing every element.
            if init_args:
                arg = init_args[0]
                if isinstance(
                    arg, (SetVariable, ConstDictVariable)
                ) or pyfrozendict_checkexact(arg):
                    items = list(arg.materialize_keys())
                    if pyanydict_checkexact(arg):
                        if isinstance(arg, ConstDictVariable):
                            arg.install_dict_order_guard(tx)
                        kwargs["dict_seed_size"] = len(items)
                else:
                    items = unpack_iterable(tx, arg)
            else:
                items = []
        super().__init__(value, items=items, init_args=init_args, **kwargs)
        self._base_methods = frozenset_methods
        # Sourced members are already in the set. Iteration and length need no key lookup.
        self.input_members = input_members
        self.uses_stored_member_hashes = uses_stored_member_hashes
        if input_members is not None:
            del self.items
            del self.original_items

    @functools.cached_property
    def items(  # pyrefly: ignore[bad-override]
        self,
    ) -> dict[HashableTracker, VariableTracker]:
        if self.input_members is None:
            raise AssertionError("expected saved frozenset members")
        from .builder import _safe_ordered_dict_key

        value = cast(frozenset[object], self.value)
        safe = [
            _safe_ordered_dict_key(member, allow_mutable_identity=False)
            for member in frozenset.__iter__(value)
        ]
        if all(safe):
            return FrozensetVariable(self.input_members, source=self.source).items
        # The immutable table owns the original hashes, even if a member changes.
        install_guard(self.make_guard(GuardBuilder.ID_MATCH))
        self.uses_stored_member_hashes = True
        hashes = torch._C._dynamo.guards.frozenset_member_hashes(value)
        keys = [
            HashableTracker(member.realize())
            if safe_hash
            else HashableTracker.from_stored_hash(member, stored)
            for member, safe_hash, stored in zip(
                self.input_members, safe, hashes, strict=True
            )
        ]
        with ordered_key_iteration("identity"):
            return FrozensetVariable(keys, source=self.source).items

    def _can_use_dict_lookup(self, key: HashableTracker) -> bool:
        if self.input_members is None:
            return True
        if self.uses_stored_member_hashes:
            return False
        vt = key.vt
        if key._literal_value is not None or isinstance(
            vt, variables.BoundBuiltinMethodVariable
        ):
            return True
        if isinstance(vt, variables.TensorVariable):
            return vt.python_type() is torch.Tensor
        from .builder import _safe_ordered_dict_key

        if isinstance(vt, (UserDefinedVariable, ConstantVariable)):
            return _safe_ordered_dict_key(vt.value, allow_mutable_identity=False)
        if isinstance(vt, variables.LazyVariableTracker) and not vt.is_realized():
            return _safe_ordered_dict_key(vt.peek_value(), allow_mutable_identity=False)
        return False

    def _contains_key(self, key: HashableTracker) -> bool:
        if self._can_use_dict_lookup(key):
            return super()._contains_key(key)
        # A dict-backed lookup can call colliding members in a different order.
        # The immutable input fixes both the stored hashes and their slots.
        install_guard(self.make_guard(GuardBuilder.ID_MATCH))
        return self._table_contains(cast(frozenset[object], self.value), key)

    def _copy_set(self) -> FrozensetVariable:
        if self.input_members is None:
            return self._new_set(self.items)
        # CPython can compact a bulk copy even when the input table has no holes.
        keys = tuple(self.items)
        if len(keys) <= 1:
            return self._new_set(keys)
        order = _set_copy_order(self.value, ())
        if order is None:
            raise AssertionError("expected the immutable frozenset copy order")
        if not self.uses_stored_member_hashes:
            install_guard(
                self.make_guard(
                    functools.partial(
                        GuardBuilder.SET_COPY_ORDER,
                        insertions=(),
                        order=order,
                        pop_offsets=(),
                        pop_order=False,
                        freeze=False,
                    )
                )
            )
        result = self._new_set(keys[i] for i in order)
        # Copy provenance indexes the source slots when replaying later set operations.
        result.original_items = self.original_items
        return result

    def install_set_contains_guard(
        self, tx: "InstructionTranslatorBase", key: HashableTracker, contains: bool
    ) -> None:
        # Identity already guards the table. Repeating a lookup could call a member's __eq__.
        if self._can_use_dict_lookup(key):
            super().install_set_contains_guard(tx, key, contains)

    @functools.cached_property
    def original_items(  # pyrefly: ignore[bad-override]
        self,
    ) -> dict[HashableTracker, VariableTracker]:
        # An existing frozenset stays immutable. Order guards can read its snapshot first.
        return self.items.copy()

    def clone(self, **kwargs: Any) -> VariableTracker:
        if self.input_members is None:
            kwargs.setdefault("items", self.items)
        return super().clone(**kwargs)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, self.python_type_name(), len(args), 0, 1)
        return FrozensetVariable.tp_init_impl(self, tx, args, kwargs)

    def _new_set(self, items: "Iterable[HashableTracker]") -> "FrozensetVariable":
        # A new frozenset built from a frozenset subclass is a plain frozenset in
        # CPython, not the subclass.  Also avoids SetVariable._new_set's
        # type(self)(items), which would misfire on this class's constructor.
        # The operand already deduplicated these keys. Rebuilding the tracker must
        # not compare colliding members again.
        with ordered_key_iteration("identity"):
            result = FrozensetVariable(list(items), mutation_type=ValueMutationNew())
        result.insertion_history = None
        return result


class UserDefinedListVariable(UserDefinedObjectVariable, ListVariable):
    """
    Represents user defined objects that are subclasses of lists.
    """

    _nonvar_fields = {
        *UserDefinedObjectVariable._nonvar_fields,
        *ListVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: object,
        items: list[VariableTracker] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value, items=items if items is not None else [], **kwargs)
        self._base_methods = list_methods

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: "list[VariableTracker]",
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        # list.__init__ ignores excess keyword args when the instance's type
        # overrides __new__ (tp_new != list's tp_new); otherwise it rejects
        # them. See the generated list___init__ wrapper's tp_new comparison:
        # https://github.com/python/cpython/blob/v3.13.0/Objects/clinic/listobject.c.h
        if type(self.value).__new__ is list.__new__:
            no_keywords(tx, "list", kwargs)
        # UDOV.tp_init_impl would vectorcall the C list.__init__. Route to
        # ListVariable's, which populates this object's storage in place.
        return ListVariable.tp_init_impl(self, tx, args, {})

    def _new_list(
        self,
        items: list[VariableTracker],
        mutation_type: MutationType | None = None,
    ) -> "ListVariable":
        # A slice of a list subclass is a plain list in CPython, not the
        # subclass. Also avoids BaseListVariable._new_list's type(self)(items),
        # which would misfire on this class's (value, items) constructor.
        return ListVariable(list(items), mutation_type=ValueMutationNew())


class UserDefinedDequeVariable(UserDefinedObjectVariable, DequeVariable):
    """
    Represents user defined objects that are subclasses of collections.deque.
    """

    _nonvar_fields = {
        *UserDefinedObjectVariable._nonvar_fields,
        *DequeVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: object,
        items: list[VariableTracker] | None = None,
        maxlen: VariableTracker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            value,
            items=items if items is not None else [],
            maxlen=maxlen,
            **kwargs,
        )
        self._base_methods = deque_methods

    # maxlen is a read-only getset; inherited from DequeVariable.tp_getset
    # (reads self.maxlen directly).

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # UDOV.tp_init_impl would vectorcall the C deque.__init__. Route to
        # DequeVariable's, which populates this object (contents + maxlen +
        # state) in place with the correct semantics.
        return DequeVariable.tp_init_impl(self, tx, args, kwargs)


class UserDefinedTupleVariable(UserDefinedObjectVariable, TupleVariable):
    """
    Represents user defined objects that are subclasses of tuple.

    NamedTupleVariable and StructSequenceVariable are subclasses that handle
    namedtuples and structseqs (torch.return_types.*) respectively.
    """

    _nonvar_fields = {
        "tuple_cls",
        *UserDefinedObjectVariable._nonvar_fields,
        *TupleVariable._nonvar_fields,
    }

    @staticmethod
    def get_vt_cls(cls: type) -> type["UserDefinedTupleVariable"]:
        if is_structseq_class(cls):
            return StructSequenceVariable
        return NamedTupleVariable

    def __init__(self, value, items=None, init_args=None, **kwargs):  # type: ignore[all]
        tx = kwargs.pop("tx", None)
        if items is None:
            # Emulate `tuple.__new__`: `tuple.__new__(cls)` with no iterable
            # arg builds an empty tuple, `tuple.__new__(cls, iterable)` builds
            # a tuple from the iterable.
            # https://github.com/python/cpython/blob/3.11/Objects/tupleobject.c#L697-L710
            #
            # TODO this duplicates the logic in `BuiltinVariable(tuple)`
            items: list[VariableTracker] = (
                unpack_iterable(tx, init_args[0]) if init_args else []
            )
        super().__init__(value, items=items, init_args=init_args, **kwargs)
        self.tuple_cls = type(value)
        self._base_methods = tuple_methods

    def _new_list(
        self,
        items: list[VariableTracker],
        mutation_type: MutationType | None = None,
    ) -> "TupleVariable":
        # A slice of a tuple subclass (including namedtuple, structseq) is a
        # plain tuple in CPython, not the subclass. Also avoids
        # BaseListVariable._new_list's type(self)(items), which would misfire
        # on this class's (value, items) constructor.
        return TupleVariable(list(items), mutation_type=ValueMutationNew())

    def resolve_data_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        type_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        if isinstance(type_attr, _collections._tuplegetter):
            # namedtuple fields are _tuplegetter descriptors implemented in C.
            # Emulate _tuplegetter.__get__ via tracked tuple items because
            # self.value may be a freshly-created empty tuple from
            # SideEffects.get_example_value (tuple.__new__(cls) with no args)
            # or otherwise underpopulated. Subclasses (NamedTupleVariable,
            # StructSequenceVariable) may further override for their specific
            # descriptor types.
            _, (idx, _) = type_attr.__reduce__()
            return self.items[idx]
        return super().resolve_data_descriptor(tx, name, type_attr, source)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Sourceless namedtuples/structseqs (e.g. tensor subclass metadata from
        # SourcelessBuilder) aren't in id_to_variable so codegen_save_tempvars
        # never processes them. When they appear in return values, codegen falls
        # through to call_reconstruct. This is the same pattern as other
        # sourceless containers (ConstDictVariable, TupleVariable, etc.).
        # UserDefinedDictVariable doesn't need this because it's never created
        # sourceless — it only comes from VariableBuilder which always has a
        # source.
        if self.source is not None:
            raise AssertionError(
                "reconstruct should only be called on sourceless tuples"
            )
        create_fn = self.get_construct_fn()
        codegen.add_push_null(
            lambda: codegen.append_output(
                codegen.create_load_const_unchecked(create_fn)
            )
        )
        # Build the iterable arg for Type._make(iterable) / Type(iterable).
        codegen.foreach(self.items)
        codegen.append_output(create_build_tuple(len(self.items)))
        codegen.extend_output(create_call_function(1, False))

    def get_construct_fn(self) -> Callable[..., Any]:
        raise NotImplementedError

    def _validate_rest_for_tree_map(
        self, rest: "list[VariableTracker]"
    ) -> list["UserDefinedTupleVariable"] | None:
        """Validate that rest args are compatible for tree_map fast-path."""
        others: list[UserDefinedTupleVariable] = []
        n = len(self.items)
        for candidate in rest:
            if (
                not isinstance(candidate, UserDefinedTupleVariable)
                or len(candidate.items) != n
                or candidate.tuple_cls is not self.tuple_cls
            ):
                return None
            others.append(candidate)
        return others

    def _make_tree_map_result(
        self, new_items: list[VariableTracker]
    ) -> "UserDefinedTupleVariable":
        return type(self)(
            self.value,
            items=new_items,
            mutation_type=ValueMutationNew(),
        )

    def _is_pytree_node(self) -> bool:
        from torch.utils._pytree import is_namedtuple_class

        return is_namedtuple_class(self.tuple_cls) or is_structseq_class(self.tuple_cls)

    def call_tree_map_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "variables.functions.UserFunctionVariable",
        map_fn: "VariableTracker",
        rest: "list[VariableTracker]",
        tree_map_kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        if not self._is_pytree_node():
            return super().call_tree_map_branch(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs
            )
        others = self._validate_rest_for_tree_map(rest)
        if others is None:
            return self._tree_map_fallback(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs
            )

        new_items: list[VariableTracker] = []
        for idx, item in enumerate(self.items):
            sibling_leaves = [o.items[idx] for o in others]
            new_items.append(
                item.call_tree_map(
                    tx, tree_map_fn, map_fn, sibling_leaves, tree_map_kwargs
                )
            )

        return self._make_tree_map_result(new_items)

    def call_tree_map_with_path_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "variables.functions.UserFunctionVariable",
        map_fn: "VariableTracker",
        rest: "list[VariableTracker]",
        tree_map_kwargs: "dict[str, VariableTracker]",
        keypath: "tuple[Any, ...]",
    ) -> "VariableTracker":
        if not self._is_pytree_node():
            return super().call_tree_map_with_path_branch(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
            )
        others = self._validate_rest_for_tree_map(rest)
        if others is None:
            return self._tree_map_with_path_fallback(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
            )

        fields = namedtuple_fields(self.tuple_cls)
        new_items: list[VariableTracker] = []
        for idx, item in enumerate(self.items):
            sibling_leaves = [o.items[idx] for o in others]
            child_keypath = keypath + (GetAttrKey(fields[idx]),)
            new_items.append(
                item.call_tree_map_with_path(
                    tx,
                    tree_map_fn,
                    map_fn,
                    sibling_leaves,
                    tree_map_kwargs,
                    child_keypath,
                )
            )

        return self._make_tree_map_result(new_items)


class NamedTupleVariable(UserDefinedTupleVariable):
    """Represents Python namedtuples (created via collections.namedtuple).

    Namedtuples use _tuplegetter descriptors for field access and
    Type(*args) / Type._make(iterable) for construction.
    """

    def resolve_data_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        type_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        if isinstance(type_attr, _collections._tuplegetter):
            # namedtuple fields are _tuplegetter descriptors implemented in C.
            # We emulate _tuplegetter.__get__ by indexing into the tracked
            # tuple items, because self.value may not hold actual runtime values.
            _, (idx, _) = type_attr.__reduce__()
            return self.items[idx]  # type: ignore[union-attr]
        return super().resolve_data_descriptor(tx, name, type_attr, source)

    def get_construct_fn(self) -> Callable[..., Any]:
        return self.tuple_cls._make  # type: ignore[attr-defined]

    def as_python_constant(self) -> Any:
        items = [x.as_python_constant() for x in self.items]
        return self.tuple_cls(*items)  # type: ignore[arg-type]

    def as_proxy(self) -> Any:
        items = [x.as_proxy() for x in self.items]
        return self.tuple_cls(*items)  # type: ignore[arg-type]

    def debug_repr(self) -> str:
        fields = namedtuple_fields(self.tuple_cls)
        items = ", ".join(
            f"{name}={item.debug_repr()}" for name, item in zip(fields, self.items)
        )
        return f"{self.tuple_cls.__name__}({items})"

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        fields = namedtuple_fields(self.tuple_cls)
        items = ", ".join(
            f"{name}={tracked_repr(tx, item)}" for name, item in zip(fields, self.items)
        )
        return VariableTracker.build(tx, f"{self.tuple_cls.__name__}({items})")


class StructSequenceVariable(UserDefinedTupleVariable):
    """Represents C-implemented PyStructSequence types (torch.return_types.*).

    Structseqs use Type(iterable) calling convention and reject tuple.__new__.
    """

    def resolve_data_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        type_attr: object,
        source: Source | None,
    ) -> VariableTracker:
        if isinstance(type_attr, types.MemberDescriptorType):
            # Structseq fields are member_descriptor objects. We emulate
            # field access by looking up the field name in _fields and
            # indexing into the tracked tuple items.
            fields = namedtuple_fields(self.tuple_cls)
            if name in fields:
                return self.items[fields.index(name)]
        return super().resolve_data_descriptor(tx, name, type_attr, source)

    def get_construct_fn(self) -> Callable[..., Any]:
        return self.tuple_cls

    def as_python_constant(self) -> Any:
        items = [x.as_python_constant() for x in self.items]
        return self.tuple_cls(items)

    def as_proxy(self) -> Any:
        items = [x.as_proxy() for x in self.items]
        return self.tuple_cls(items)

    def debug_repr(self) -> str:
        fields = namedtuple_fields(self.tuple_cls)
        items = ", ".join(
            f"{name}={item.debug_repr()}" for name, item in zip(fields, self.items)
        )
        return f"{self.tuple_cls.__module__}.{self.tuple_cls.__qualname__}({items})"

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        fields = namedtuple_fields(self.tuple_cls)
        items = ", ".join(
            f"{name}={tracked_repr(tx, item)}" for name, item in zip(fields, self.items)
        )
        return VariableTracker.build(
            tx,
            f"{self.tuple_cls.__module__}.{self.tuple_cls.__qualname__}({items})",
        )


class SimpleNamespaceVariable(UserDefinedObjectVariable):
    """types.SimpleNamespace and its subclasses.

    Attribute get/set/del, __dict__ and vars() are inherited: the type keeps a
    plain instance dict and its tp_getattro/tp_setattro are the generic ones.
    Only its C slots need a model, since they have no Python source to inline.

    ref: https://github.com/python/cpython/blob/3.13/Objects/namespaceobject.c
    """

    @staticmethod
    def is_matching_cls(cls: type) -> bool:
        return issubclass(cls, types.SimpleNamespace)

    def _repr_name(self) -> str:
        # namespace_repr prints "namespace" for the exact type, tp_name otherwise.
        cls = type(self.value)
        return "namespace" if cls is types.SimpleNamespace else cls.__name__

    def _merge_args(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> dict[str, VariableTracker]:
        """PyDict_Merge over the optional positional arg, then the str-key check.

        namespace_init updates the instance dict from the positional argument
        first, so dict.update's own TypeError/ValueError come out unchanged, and
        only then rejects non-string keys.
        """
        scratch = ConstDictVariable({}, mutation_type=ValueMutationNew())
        if args:
            scratch.call_method(tx, "update", [args[0]], {})
        merged = {}
        for key, value in scratch.items.items():
            if not issubclass(key.vt.python_type(), str):
                raise_type_error(tx, "keywords must be strings")
            try:
                attr = key.vt.as_python_constant()
            except NotImplementedError as exc:
                unimplemented(
                    gb_type="non-constant key in SimpleNamespace()",
                    context=f"key={key.vt}",
                    explanation="Dynamo needs the attribute names a namespace is "
                    "built from to be constants.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                    from_exc=exc,
                )
            # PyUnicode_Check accepts a str subclass, but the instance dict is
            # modelled with exact-str names, so ConstantVariable would reject it.
            if type(attr) is not str:
                unimplemented(
                    gb_type="str subclass key in SimpleNamespace()",
                    context=f"key={attr!r}, type={type(attr)}",
                    explanation="Dynamo models namespace attribute names as exact "
                    "strings, so a str subclass key cannot be tracked.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            merged[attr] = value
        for name, value in kwargs.items():
            # ** unpacking a non-str key reaches here unvalidated; CPython
            # rejects it in the call machinery with this same message.
            if not isinstance(name, str):
                raise_type_error(tx, "keywords must be strings")
            merged[name] = value
        return merged

    def _attr_items(
        self, tx: "InstructionTranslatorBase"
    ) -> list[tuple[str, VariableTracker]]:
        """The instance dict in insertion order, keyed by plain attribute name."""
        return [
            (cast(HashableTracker, key).vt.as_python_constant(), value)
            for key, value in self.get_dict_vt(tx).items.items()
        ]

    def _replace(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # __replace__ landed in 3.13 (gh-108751).
        if sys.version_info < (3, 13):
            return None
        replace = types.SimpleNamespace.__replace__  # type: ignore[missing-attribute]
        if self._maybe_get_baseclass_method("__replace__") is not replace:
            return None
        no_positional(tx, "__replace__", args)
        # namespace_replace builds the copy with PyObject_CallNoArgs on the type,
        # so a subclass __init__ runs and whatever it seeds survives the updates
        # below. Allocating with __new__ instead would drop those attributes and
        # swallow the TypeError from a constructor that needs arguments.
        cls_vt = VariableTracker.build(tx, type(self.value), self.cls_source)
        new_vt = cls_vt.call_function(tx, [], {})
        if not isinstance(new_vt, SimpleNamespaceVariable):
            # _PyNamespace_Check on the constructor's return value.
            unimplemented(
                gb_type="__replace__ on a namespace whose type returned a non-namespace",
                context=f"type={type(self.value)}, returned={new_vt}",
                explanation="types.SimpleNamespace.__replace__ calls type(self)() and "
                "requires the result to be a namespace.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        attrs = dict(self._attr_items(tx))
        attrs.update(kwargs)
        for attr, value in attrs.items():
            tx.output.side_effects.store_instance_dict_attr(new_vt, attr, value)
        return new_vt

    tp_methods = {"__replace__": Method(_replace)}

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[Any],
        kwargs: dict[str, Any],
    ) -> VariableTracker:
        # namespace_init grew its optional positional argument in 3.13 (gh-108191).
        if sys.version_info >= (3, 13):
            # PyArg_UnpackTuple, whose message matches _PyArg_CheckPositional's.
            check_positional(tx, type(self.value).__name__, len(args), 0, 1)
        elif args:
            raise_type_error(tx, "no positional arguments expected")
        for attr, value in self._merge_args(tx, args, kwargs).items():
            tx.output.side_effects.store_instance_dict_attr(self, attr, value)
        return variables.ConstantVariable.create(None)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if (
            self._maybe_get_baseclass_method("__repr__")
            is not types.SimpleNamespace.__repr__
        ):
            return super().tp_repr_impl(tx)
        # https://github.com/python/cpython/blob/3.13/Objects/namespaceobject.c#L72-L143
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, f"{self._repr_name()}(...)")
            contents = ", ".join(
                f"{attr}={tracked_repr(tx, value)}"
                for attr, value in self._attr_items(tx)
            )
        return VariableTracker.build(tx, f"{self._repr_name()}({contents})")

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        op_slot = getattr(types.SimpleNamespace, op)
        if self._maybe_get_baseclass_method(op) is not op_slot:
            return super().tp_richcompare_impl(tx, other, op)
        # namespace_richcompare requires a real namespace on both sides
        # (PyObject_TypeCheck, so a spoofed __class__ does not count) and hands
        # every op to the two instance dicts, which is where the TypeError for
        # ordering comes from.
        if not isinstance(other, SimpleNamespaceVariable):
            return variables.ConstantVariable.create(NotImplemented)
        return self.get_dict_vt(tx).tp_richcompare_impl(tx, other.get_dict_vt(tx), op)
