"""
Variable trackers for CPython descriptor objects.

This module contains classes that model descriptor types during graph
compilation, including:
- C-level descriptors (wrapper, method, classmethod, member and getset descriptors)
- Bound builtin methods and method-wrappers
- staticmethod, classmethod and property
- collections._tuplegetter
"""

import _collections  # type: ignore[import-not-found]
import collections
import functools
import inspect
import sys
import types
from typing import Any, cast, TYPE_CHECKING, TypeAlias

from torch._C._dynamo import get_type_tp_name
from torch._guards import Source, TracingContext

from .. import graph_break_hints, guards, variables
from ..bytecode_transformation import create_call_function
from ..exc import (
    handle_observed_exception,
    ObservedAttributeError,
    raise_attribute_error,
    raise_observed_exception,
    raise_type_error,
    unimplemented,
    unimplemented_identity,
)
from ..guards import GuardBuilder, install_guard, install_slot_binding_guard
from ..source import (
    AttrSource,
    BuiltinMemberSource,
    GenericAttrSource,
    is_from_skip_guard_source,
    TypeMROSource,
    TypeSource,
)
from ..utils import is_tensor_base_attr_getter, is_torch_class
from .base import (
    _compute_slotdefs,
    _flags_from_ml_flags,
    _method_arity_error,
    AsPythonConstantNotImplementedError,
    GetSet,
    getset_build,
    getset_load_or_build,
    getset_read,
    getset_set,
    maybe_get_python_type,
    Member,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    store_attr_mutation,
    type_qualified_name,
    unmodeled_setter,
    VariableTracker,
)
from .constant import ConstantVariable
from .functions import BaseUserFunctionVariable, UserMethodVariable
from .object_protocol import (
    guard_slot_bindings,
    guarded_type_name,
    mro_lookup,
    python_constant_repr_impl,
    wrapper_check,
)
from .user_defined import setattr_hackcheck, UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


# ---------------------------------------------------------------------------
# CPython descriptor VTs
#
# Each class mirrors a CPython descriptor type (PyWrapperDescr_Type,
# PyMethodDescr_Type, etc.) and implements tp_descr_get_impl to model
# the descriptor binding step faithfully.
# ---------------------------------------------------------------------------

DescriptorTypes: TypeAlias = (
    types.MethodDescriptorType
    | types.WrapperDescriptorType
    | types.MemberDescriptorType
    | types.GetSetDescriptorType
)


def _descriptor_result_source(
    descriptor: types.MemberDescriptorType | types.GetSetDescriptorType,
    source: Source | None,
    obj_value: object,
) -> Source | None:
    if source is None:
        return None
    name = descriptor.__name__
    if descriptor.__objclass__ is type:
        # type.__mro__ is a member descriptor before CPython 3.12 and a getset
        # afterwards. An explicit descriptor call reads the slot in both cases.
        if name == "__mro__":
            return TypeMROSource(source)
        if name in ("__annotations__", "__dict__") and (
            inspect.getattr_static(type(obj_value), name, None) is not descriptor
        ):
            return None
    return AttrSource(source, name)


def _is_c_struct_member(descriptor: types.MemberDescriptorType) -> bool:
    """A member of a C type: may be T_OBJECT (del, then reads give None) or a
    numeric field (del raises). __slots__ members live on heap types and are
    always T_OBJECT_EX."""
    Py_TPFLAGS_HEAPTYPE = 1 << 9
    return not descriptor.__objclass__.__flags__ & Py_TPFLAGS_HEAPTYPE


def _check_descriptor_obj_type(
    tx: "InstructionTranslatorBase",
    descriptor: DescriptorTypes,
    obj: "VariableTracker",
) -> None:
    """Check that obj's type is compatible with descriptor.__objclass__.

    Mirrors CPython's descr_check which raises TypeError when a C descriptor
    is bound to an object whose type is not a subtype of the descriptor's
    __objclass__.

    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L79-L96
    """
    obj_type = obj.python_type()
    if not issubclass(obj_type, descriptor.__objclass__):
        raise_type_error(
            tx,
            f"descriptor '{descriptor.__name__}' for "
            f"'{descriptor.__objclass__.__name__}' objects "
            f"doesn't apply to a '{obj_type.__name__}' object",
        )


def descr_repr(
    tx: "InstructionTranslatorBase", descr: Any, kind: str
) -> VariableTracker:
    # https://github.com/python/cpython/blob/v3.13.3/Objects/descrobject.c#L40-L48
    name, objclass = descr.__name__, descr.__objclass__
    if sys.version_info >= (3, 15) and objclass is object:
        return VariableTracker.build(tx, f"<{kind} '{name}'>")
    return VariableTracker.build(
        tx, f"<{kind} '{name}' of '{get_type_tp_name(objclass)}' objects>"
    )


def _vt_cls_modeling(vt: VariableTracker, py_type: type) -> type | None:
    if py_type is object:
        return variables.VariableTracker
    if py_type is type:
        return variables.TypeVariable

    from .base import VariableTrackerMeta

    for subclass in VariableTrackerMeta.all_subclasses:
        cpython_type = getattr(subclass, "_cpython_type", None)
        if cpython_type is None:
            continue
        types = cpython_type if isinstance(cpython_type, tuple) else (cpython_type,)
        if py_type not in types:
            continue
        # Constant-folding implementations cannot handle symbolic numbers.
        # Properties, weakrefs, and frozendicts require their specialized state.
        if not isinstance(vt, subclass) and (
            isinstance(vt, variables.SymNodeVariable)
            or subclass in (variables.PropertyVariable, variables.WeakRefVariable)
            or issubclass(subclass, variables.FrozenDictVariable)
        ):
            continue
        return subclass
    # An exact py_type instance has no Python overrides, so its own VT's slots
    # are py_type's C slots, e.g. SymNodeVariable for int.__neg__ on a SymInt.
    if vt.python_type() is py_type:
        return type(vt)
    return None


def _call_method_descriptor(
    tx: "InstructionTranslatorBase",
    descriptor: types.MethodDescriptorType,
    obj: VariableTracker,
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
    *,
    bound: bool,
) -> VariableTracker | None:
    name, owner = descriptor.__name__, descriptor.__objclass__
    vt_cls = _vt_cls_modeling(obj, owner)
    if (
        vt_cls is None
        or (method := vt_cls._lookup_tp_table(name, "tp_methods")) is None
    ):
        return None
    flags = _flags_from_ml_flags(owner, name)
    if error := _method_arity_error(flags, args, kwargs):
        if bound:
            bound_method = BoundBuiltinMethodVariable(descriptor, obj)
            try:
                method_name = f"{bound_method._qualname(tx).as_python_constant()}()"
            except ObservedAttributeError:
                # _PyObject_FunctionStr falls back to the bound method's repr.
                handle_observed_exception(tx)
                if obj.source is None or guards._method_identity_guards_filtered(tx):
                    unimplemented_identity(
                        "bound method repr requires receiver identity"
                    )
                receiver = _bound_method_receiver(tx, obj)
                cls_name = guarded_type_name(
                    tx, obj.python_type(), TypeSource(obj.source)
                )
                method_name = f"<built-in method {name} of {cls_name} object at {id(receiver):#x}>"
        else:
            method_name = f"{descriptor.__qualname__}()"
        raise_type_error(tx, f"{method_name} {error}")
    return method.handler(obj, tx, args, kwargs)


class DescriptorVariable(VariableTracker):
    """Base class for CPython descriptor VTs.

    Mirrors the behavior of PyDescr_Type, which is the base type for all
    CPython descriptors.  The tp_descr_get slot on this type implements
    the descriptor binding step, which is mirrored by tp_descr_get_impl
    on this class.
    """

    tp_members = {
        "__objclass__": Member(
            getset_build(lambda s: s.descriptor.__objclass__), readonly_setter
        ),
        "__name__": Member(
            getset_build(lambda s: s.descriptor.__name__), readonly_setter
        ),
    }

    def call_getattr_fallback(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        if self.source is not None:
            install_guard(self.source.make_guard(GuardBuilder.TYPE_MATCH))
        msg = f"'{self.python_type_name()}' object has no attribute '{name}'"
        raise_observed_exception(
            AttributeError,
            tx,
            args=[msg],
            kwargs={"name": ConstantVariable.create(name), "obj": self},
        )


# descr_members: __objclass__ and __name__ are PyMemberDef on all descriptor
# types. https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L641-L645
class WrapperDescriptorVariable(DescriptorVariable):
    """Unbound C slot wrapper (wrapper_descriptor on a type).

    CPython types define behavior through C-level slots on PyTypeObject
    (tp_richcompare, sq_length, nb_add, etc.).  When these slots are
    accessed from Python (e.g. list.__add__), CPython exposes them as
    wrapper_descriptor objects (PyWrapperDescr_Type).  A wrapper_descriptor
    is an unbound descriptor living on the type -- it is not tied to any
    instance.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L867

    When a wrapper_descriptor is accessed on an instance (e.g. [1,2].__add__),
    its tp_descr_get slot (wrapperdescr_get) is invoked, which calls
    PyWrapper_New to produce a bound method-wrapper (_PyMethodWrapper_Type).
    The tp_descr_get_impl method on this class mirrors that binding step.
    """

    _nonvar_fields = {
        "descriptor",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        descriptor: types.WrapperDescriptorType,
        owner: VariableTracker,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor
        self.owner = owner

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # wrapperdescr_repr: https://github.com/python/cpython/blob/v3.13.3/Objects/descrobject.c#L71-L76
        return descr_repr(tx, self.descriptor, "slot wrapper")

    def __repr__(self) -> str:
        cls_name = self.descriptor.__objclass__.__name__
        return f"WrapperDescriptorVariable({cls_name}.{self.descriptor.__name__})"

    def python_type(self) -> type:
        return types.WrapperDescriptorType

    def as_python_constant(self) -> types.WrapperDescriptorType:
        return self.descriptor

    def get_real_python_backed_value(self) -> types.WrapperDescriptorType:
        return self.descriptor

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Unbound call: list.__add__([1,2], [3,4]) -- first arg is self.
        # Mirrors wrapperdescr_call which invokes the C slot directly.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L535
        if not args:
            raise_type_error(
                tx,
                f"descriptor '{self.descriptor.__name__}' of "
                f"'{self.descriptor.__objclass__.__name__}' object needs an argument",
            )
        obj, *rest = args
        name, objclass = self.descriptor.__name__, self.descriptor.__objclass__
        if not issubclass(obj.python_type(), objclass):
            raise_type_error(
                tx,
                f"descriptor '{name}' requires a '{objclass.__name__}' object "
                f"but received a '{obj.python_type_name()}'",
            )
        # Dispatch through the owner (UDCV for the defining class) rather
        # than obj.call_method, which would do MRO resolution from type(obj)
        # and find Python overrides on subclasses. Routing through the class
        # mirrors CPython's wrapperdescr_call which invokes the C slot directly.
        obj = obj.realize()
        if self.descriptor is object.__getattribute__ and isinstance(
            obj, UserDefinedObjectVariable
        ):
            return obj.call_base_method(tx, name, rest, kwargs)
        if name in ("__setattr__", "__delattr__"):
            setattr_hackcheck(tx, obj, self.descriptor)
        if self.descriptor is object.__eq__ and len(rest) == 1 and not kwargs:
            if isinstance(obj, BoundBuiltinMethodVariable):
                return self.owner.call_method(tx, name, args, kwargs)
        if objclass is dict and isinstance(obj, variables.ConstDictVariable):
            obj.check_base_dict_mutation(tx, name, rest, kwargs)
        # The VT class modeling objclass, e.g. ConstDictVariable for
        # dict.__eq__ on an OrderedDict: its impl, not the subclass VT's.
        vt_cls = _vt_cls_modeling(obj, objclass)
        sd = _compute_slotdefs(objclass).get(name)
        # A constant hash implementation may read the receiver's value only
        # after a constant tracker has guarded it.
        if name == "__hash__" and (
            vt_cls is None
            or (
                issubclass(vt_cls, ConstantVariable)
                and not isinstance(obj, ConstantVariable)
            )
        ):
            unimplemented(
                gb_type="Unsupported unbound builtin __hash__ call",
                context=f"{objclass.__name__}.__hash__({obj})",
                explanation="Dynamo cannot safely trace this explicit builtin type's __hash__ method.",
                hints=[
                    "Use hash(x) if calling x's own hash implementation is intended.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        if vt_cls is not None and sd is not None:
            impl = getattr(vt_cls, sd.impl)
            return sd.wrapper(obj, tx, impl, rest, kwargs)
        return self.owner.call_method(
            tx, self.descriptor.__name__, [obj, *rest], kwargs
        )

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> "WrapperDescriptorVariable | MethodWrapperVariable":
        # Mirrors wrapperdescr_get which calls PyWrapper_New to produce
        # a bound method-wrapper.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L203-L213
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L1489-L1505
        if obj is None:
            return self
        _check_descriptor_obj_type(tx, self.descriptor, obj)
        # Explicit __get__ starts from a descriptor source, which cannot reload
        # the bound wrapper. An ordinary instance lookup has the wrapper source.
        source = self.source
        if not obj.source or source != AttrSource(obj.source, self.descriptor.__name__):
            source = None
        return MethodWrapperVariable(self.descriptor, obj, source=source)


def _bound_method_receiver(
    tx: "InstructionTranslatorBase", obj: VariableTracker
) -> object:
    if obj.source:
        install_guard(obj.source.make_guard(GuardBuilder.ID_MATCH))
        return tx.output.resolve_source_value(obj.source)
    receiver = obj.get_real_python_backed_value()
    if receiver is NO_SUCH_SUBOBJ or receiver is not obj.get_real_python_backed_value():
        unimplemented_identity(f"unstable receiver: {obj}", cache_eager=True)
    return receiver


class MethodWrapperVariable(VariableTracker):  # noqa: RVT001
    """Bound method-wrapper (wrapper_descriptor bound to an instance).

    Produced by WrapperDescriptorVariable.tp_descr_get_impl, mirroring
    PyWrapper_New which stores a reference to the descriptor and the instance.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L1450
    """

    _cpython_type = types.MethodWrapperType

    _nonvar_fields = {
        "descriptor",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        descriptor: types.WrapperDescriptorType,
        obj: VariableTracker,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor
        self.obj = obj

    def __repr__(self) -> str:
        cls_name = self.descriptor.__objclass__.__name__
        return (
            f"MethodWrapperVariable({cls_name}.{self.descriptor.__name__}, {self.obj})"
        )

    def python_type(self) -> type:
        return types.MethodWrapperType

    # A method-wrapper's own dunders come from the descriptor / bound obj and do
    # not depend on obj's contents. Resolving them via these tables (consulted
    # before the generic getset-descriptor path) avoids forcing self.obj to a
    # python constant, which would break e.g. a list holding non-constant items.
    # Every entry in CPython's wrapper_getsets has a NULL setter.
    tp_getset = {
        "__name__": GetSet(
            lambda s, tx: ConstantVariable.create(s.descriptor.__name__),
            readonly_setter,
        ),
        "__qualname__": GetSet(
            lambda s, tx: ConstantVariable.create(s.descriptor.__qualname__),
            readonly_setter,
        ),
    }
    tp_members = {
        "__self__": Member(lambda s, tx: s.obj, readonly_setter),
    }

    def get_real_python_backed_value(self) -> object:
        # The owner may be backed by a real object without being a constant
        # (e.g. an lru_cache wrapper).
        obj_value = self.obj.get_real_python_backed_value()
        if obj_value is NO_SUCH_SUBOBJ:
            return NO_SUCH_SUBOBJ
        return self.descriptor.__get__(obj_value, type(obj_value))

    def is_python_constant(self) -> bool:
        # Container materialization copies the receiver, changing the wrapper's identity.
        return ConstantVariable.is_constant_vt(self.obj.realize())

    def as_python_constant(self) -> types.MethodWrapperType:
        obj_value = self.obj.as_python_constant()
        try:
            return self.descriptor.__get__(obj_value, type(obj_value))
        except TypeError:
            raise AsPythonConstantNotImplementedError(self) from None

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Only materialize the wrapper (which forces self.obj's python constant)
        # for the tensor-getter special case; the generic path below dispatches
        # via call_method and must not require a constant self.obj (e.g. a set /
        # frozenset whose as_python_constant() re-hashes its keys).
        if args and isinstance(args[0], variables.TensorVariable):
            try:
                method_wrapper = self.as_python_constant()
            except NotImplementedError:
                method_wrapper = None
            if method_wrapper is not None and is_tensor_base_attr_getter(
                method_wrapper
            ):
                if not (len(args) == 1 and len(kwargs) == 0):
                    raise_type_error(
                        tx, "tensor attribute getter takes exactly one argument"
                    )
                # Avoid the generic descriptor path's implicit owner lookup, which
                # would read __class__ on tensor subclasses during __torch_function__.
                descriptor = cast(Any, method_wrapper.__self__)
                return args[0].tp_getattro_impl(tx, descriptor.__name__)

        desc = self.descriptor
        obj, name = self.obj.realize(), desc.__name__
        if desc is collections.defaultdict.__init__ and isinstance(
            obj, variables.DefaultDictVariable
        ):
            return variables.DefaultDictVariable.tp_init_impl(obj, tx, args, kwargs)
        if desc.__objclass__ is dict and isinstance(obj, variables.ConstDictVariable):
            obj.check_base_dict_mutation(tx, name, args, kwargs, bound=True)
            if desc is dict.__init__:
                return variables.ConstDictVariable.tp_init_impl(obj, tx, args, kwargs)
            if self.descriptor is dict.__setitem__ and isinstance(
                obj, variables.OrderedDictVariable
            ):
                return variables.ConstDictVariable.mp_ass_subscript_impl(
                    obj, tx, args[0], args[1]
                )
        if inspect.getattr_static(obj.python_type(), name) is not desc:
            return super().call_function(tx, args, kwargs)
        sd = self.obj.lookup_slotdefs(self.descriptor.__name__)
        if sd is None:
            return self.obj.call_method(tx, self.descriptor.__name__, args, kwargs)
        return sd(self.obj, tx, args, kwargs)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(__name__, "_bind_builtin_method")
        )
        codegen.append_output(codegen.create_load_const_unchecked(self.descriptor))
        codegen(self.obj)
        codegen.extend_output(create_call_function(2, False))

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L1320-L1345
        from .object_protocol import vt_identity_compare

        other_type = maybe_get_python_type(other)
        if op not in ("__eq__", "__ne__") or not wrapper_check(other_type):
            return ConstantVariable.create(NotImplemented)
        same_self = None
        if isinstance(other, MethodWrapperVariable):
            if self.descriptor is not other.descriptor:
                return ConstantVariable.create(op == "__ne__")
            self._check_identity_guards(tx, op)
            left, right = self.obj.realize(), other.obj.realize()
            if left.source is not None and right.source is not None:
                return ConstantVariable.create(
                    (
                        _bound_method_receiver(tx, left)
                        is _bound_method_receiver(tx, right)
                    )
                    == (op == "__eq__")
                )
            same_self = vt_identity_compare(left, right)
        if same_self is None:
            unimplemented(
                gb_type="method-wrapper comparison with undecidable identity",
                context=f"{self} {op} {other}",
                explanation="Dynamo cannot tell at trace time whether the "
                "two method-wrappers share the descriptor and the bound object.",
                hints=[*graph_break_hints.DIFFICULT],
            )
        equal = same_self.as_python_constant()
        return ConstantVariable.create(equal if op == "__eq__" else not equal)

    def _check_identity_guards(self, tx: "InstructionTranslatorBase", op: str) -> None:
        if guards._method_identity_guards_filtered(tx):
            unimplemented_identity(f"{op} on {self} requires receiver identity guards")

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        self._check_identity_guards(tx, "hash")
        return _bound_method_hash(tx, self.descriptor, self.obj)


class MethodDescriptorVariable(DescriptorVariable):
    """Unbound C method descriptor (method_descriptor on a type).

    CPython types expose their PyMethodDef-based C methods as
    method_descriptor objects (PyMethodDescr_Type) in the type's tp_dict.
    For example, list.append and dict.get are method_descriptors.  Like
    wrapper_descriptors, these are unbound descriptors living on the type.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L716

    When a method_descriptor is accessed on an instance (e.g. [].append),
    its tp_descr_get slot (method_get) is invoked, which calls
    PyCFunction_NewEx to produce a bound builtin_function_or_method
    (PyCFunction_Type).  The tp_descr_get_impl method mirrors that step.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L137-L159
    """

    _nonvar_fields = {
        "descriptor",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        descriptor: types.MethodDescriptorType,
        owner: VariableTracker,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor
        self.owner = owner

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # method_repr: https://github.com/python/cpython/blob/v3.13.3/Objects/descrobject.c#L50-L55
        return descr_repr(tx, self.descriptor, "method")

    def __repr__(self) -> str:
        cls_name = self.descriptor.__objclass__.__name__
        return f"MethodDescriptorVariable({cls_name}.{self.descriptor.__name__})"

    def python_type(self) -> type:
        return types.MethodDescriptorType

    def as_python_constant(self) -> types.MethodDescriptorType:
        return self.descriptor

    def get_real_python_backed_value(self) -> types.MethodDescriptorType:
        return self.descriptor

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Mirrors methoddescr_call which invokes the C method directly.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L427
        if not args:
            raise_type_error(
                tx, f"unbound method {self.descriptor.__qualname__}() needs an argument"
            )
        obj, *rest = args
        name, objclass = self.descriptor.__name__, self.descriptor.__objclass__
        _check_descriptor_obj_type(tx, self.descriptor, obj)
        obj = obj.realize()
        if isinstance(obj, variables.ConstDictVariable):
            result = obj.call_method_descriptor(tx, self.descriptor, rest, kwargs)
            if result is not None:
                return result

        result = _call_method_descriptor(
            tx, self.descriptor, obj, rest, kwargs, bound=False
        )
        if result is not None:
            return result
        if mro_lookup(obj.python_type(), name) is self.descriptor:
            # Nothing overrides it, so name lookup reaches the same C method.
            return obj.call_method(tx, name, rest, kwargs)
        if isinstance(obj, UserDefinedObjectVariable) and objclass is dict:
            return obj.call_base_method(tx, name, rest, kwargs)
        unimplemented(
            gb_type="Unbound method descriptor call with unmodeled owner",
            context=f"{self.descriptor.__qualname__}({obj}, ...)",
            explanation=f"Dynamo has no model of {objclass.__qualname__}.{name} for a "
            f"{obj.python_type().__qualname__} receiver.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # Mirrors method_get which calls PyCFunction_NewEx to produce a
        # bound builtin_function_or_method.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L137-L159
        # https://github.com/python/cpython/blob/3.13/Objects/methodobject.c#L40
        if obj is None:
            return self
        _check_descriptor_obj_type(tx, self.descriptor, obj)
        # PyCFunction_NewEx creates a fresh object; see ClassMethodDescriptorVariable.
        return BoundBuiltinMethodVariable(self.descriptor, obj)


@functools.cache
def _same_c_function(left: Any, right: Any) -> bool | None:
    """meth_richcompare's ml_meth check for two descriptors already known to
    share a receiver. ml_meth is only observable through that comparison, so
    bind both to one receiver and compare. Distinct descriptors can alias one C
    function, e.g. int.conjugate and int.__trunc__. None means undecidable.
    """
    if left is right:
        return True
    if type(left) is not type(right):
        return None
    if isinstance(left, types.BuiltinFunctionType):
        # Stored unbound in a type dict; m_self is the type itself.
        return left == right
    owner = left.__objclass__
    if issubclass(right.__objclass__, owner):
        owner = right.__objclass__
    if isinstance(left, types.ClassMethodDescriptorType):
        return left.__get__(None, owner) == right.__get__(None, owner)
    try:
        receiver = owner.__new__(owner)
    except TypeError:
        return None
    return left.__get__(receiver, owner) == right.__get__(receiver, owner)


def _bind_builtin_method(descriptor: Any, obj: Any) -> Any:
    if not hasattr(descriptor, "__get__"):
        return descriptor
    if isinstance(descriptor, types.ClassMethodDescriptorType):
        return descriptor.__get__(None, obj)
    # METH_METHOD descriptors need an explicit owner on Python 3.12.
    return descriptor.__get__(obj, type(obj))


def _bound_method_hash(tx, descriptor, obj, *, filtered=False) -> tuple[int, bool]:
    # Only ordinary compilation can pin a constant receiver for CPython's identity-based hash.
    obj = obj.realize()
    receiver = _bound_method_receiver(tx, obj)
    method = _bind_builtin_method(descriptor, receiver)
    return hash(method), filtered or not ConstantVariable.is_constant_vt(obj)


class BoundBuiltinMethodVariable(VariableTracker):  # noqa: RVT001
    """Bound builtin_function_or_method (PyCFunction_Type).

    Produced by MethodDescriptorVariable.tp_descr_get_impl (binding a
    method_descriptor to an instance, e.g. [].append) or created by the
    builder for bound C methods (e.g. frozenset().__contains__,
    tuple.__new__).  The backing descriptor can be a MethodDescriptorType
    or a BuiltinFunctionType (for methods stored directly in type dicts).
    https://github.com/python/cpython/blob/3.13/Objects/methodobject.c#L331
    """

    _nonvar_fields = {
        "descriptor",
        "value",
        *VariableTracker._nonvar_fields,
    }

    def _qualname(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/3.13/Objects/methodobject.c#L239
        # If __self__ is a module or NULL, return m.__name__
        #    (e.g. len.__qualname__ == 'len')
        #
        #    If __self__ is a type, return m.__self__.__qualname__ + '.' + m.__name__
        #    (e.g. dict.fromkeys.__qualname__ == 'dict.fromkeys')
        #
        #    Otherwise return type(m.__self__).__qualname__ + '.' + m.__name__
        #    (e.g. [].append.__qualname__ == 'list.append')
        from .object_protocol import generic_getattr, generic_str, mro_attr_source

        name = self.descriptor.__name__
        obj = self.obj
        obj_type = obj.python_type()
        if issubclass(obj_type, types.ModuleType):
            return ConstantVariable.create(name)
        if issubclass(obj_type, type):
            owner = obj
        else:
            # Read type(obj).__qualname__ through a source so the result follows
            # a later reassignment of the class's __qualname__.
            if isinstance(obj, UserDefinedObjectVariable):
                owner_source = obj.cls_source
            else:
                owner_source = obj.source and TypeSource(obj.source)
            owner = VariableTracker.build(tx, obj_type, owner_source)
        # PyObject_GetAttr, so a __qualname__ assigned earlier in the frame is seen.
        owner = owner.realize()
        metacls = owner.python_type()
        getter = mro_lookup(metacls, "__getattribute__")
        if metacls is not type and (
            isinstance(getter, types.FunctionType) or getter is type.__getattribute__
        ):
            meta_source = owner.source and TypeSource(owner.source)
            source = meta_source and mro_attr_source(
                tx, metacls, meta_source, "__getattribute__", raw_metadata=True
            )
            attr_name = ConstantVariable.create("__qualname__")
            try:
                if getter is type.__getattribute__:
                    if source is not None:
                        install_guard(source.make_guard(GuardBuilder.ID_MATCH))
                    owner_qualname = variables.TypeVariable.tp_getattro_impl(
                        owner, tx, "__qualname__"
                    )
                else:
                    fn = VariableTracker.build(tx, getter, source)
                    owner_qualname = fn.call_function(tx, [owner, attr_name], {})
            except ObservedAttributeError:
                fallback = mro_lookup(metacls, "__getattr__")
                fallback_source = meta_source and mro_attr_source(
                    tx, metacls, meta_source, "__getattr__", raw_metadata=True
                )
                if fallback is NO_SUCH_SUBOBJ:
                    raise
                handle_observed_exception(tx)
                fn = VariableTracker.build(tx, fallback, fallback_source)
                if mro_lookup(type(fallback), "__get__") is not NO_SUCH_SUBOBJ:
                    fn = fn.tp_descr_get_impl(
                        tx, owner, VariableTracker.build(tx, metacls, meta_source)
                    )
                owner_qualname = fn.call_function(tx, [attr_name], {})
        else:
            owner_qualname = generic_getattr(tx, owner, "__qualname__")
        name_type = owner_qualname.python_type()
        if not issubclass(name_type, str):
            raise_type_error(
                tx, "<method>.__class__.__qualname__ is not a unicode object"
            )
        if (
            owner_qualname.source
            and mro_lookup(name_type, "__str__") is not str.__str__
        ):
            # A sourced str subclass is value-guarded via str(value). That guard
            # would run the callback again during compilation and on cache hits.
            unimplemented(
                gb_type="Bound method qualified name with custom string conversion",
                context="formatting a bound builtin method",
                explanation="Guarding this string would invoke its __str__ callback again.",
                hints=["Format the bound method outside the compiled region."],
                skip_frame=True,
            )
        text = generic_str(tx, owner_qualname).guard_as_python_constant()
        return ConstantVariable.create(f"{str.__str__(text)}.{name}")

    tp_getset = {
        "__doc__": GetSet(
            getset_build(lambda vt: vt.descriptor.__doc__),
            readonly_setter,
        ),
        "__name__": GetSet(
            getset_build(lambda vt: vt.descriptor.__name__),
            readonly_setter,
        ),
        "__qualname__": GetSet(_qualname, readonly_setter),
        "__self__": GetSet(
            getset_read(lambda vt: vt.obj),
            readonly_setter,
        ),
        "__text_signature__": GetSet(
            getset_build(lambda vt: vt.descriptor.__text_signature__),
            readonly_setter,
        ),
    }

    def __init__(
        self,
        descriptor: types.MethodDescriptorType
        | types.BuiltinFunctionType
        | types.ClassMethodDescriptorType,
        obj: VariableTracker,
        value: types.BuiltinMethodType | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor
        self.obj = obj
        self.value = value

    def __repr__(self) -> str:
        cls_name = getattr(
            getattr(self.descriptor, "__objclass__", None), "__name__", "?"
        )
        return f"BoundBuiltinMethodVariable({cls_name}.{self.descriptor.__name__}, {self.obj})"

    def python_type(self) -> type:
        return type(self.value) if self.value is not None else types.BuiltinMethodType

    def get_id(self, tx: "InstructionTranslatorBase") -> int | None:
        if self.value is not None and guards._method_identity_guards_filtered(tx):
            unimplemented_identity(
                f"id of prebound {self.descriptor.__name__} requires wrapper identity guards"
            )
        return super().get_id(tx)

    def _has_fresh_receiver(self) -> bool:
        obj = self.obj
        if self.value is not None or obj.source is not None:
            return False
        if type(obj) is variables.TupleVariable and not obj.items:
            return False  # the empty tuple is a singleton
        return isinstance(obj, variables.RangeVariable) or (
            obj.mutation_type is not None and obj.mutation_type.scope > 0
        )

    def key_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        filtered = guards._method_identity_guards_filtered(tx)
        tracker = tx.output.builtin_method_keys
        tracker.track(tx, unguarded=self.value is None or filtered)
        if self.value is not None:
            return hash(self.value), filtered
        obj = self.obj.realize()
        if obj.source is not None:
            receiver = tracker.add_receiver(tx, obj.source)
            return hash(_bind_builtin_method(self.descriptor, receiver)), True
        if self._has_fresh_receiver():
            return id(obj), True  # equality also checks the C function
        # Constant receivers may alias inputs but cannot join a source guard.
        return self.tp_hash_impl(tx)

    def call_getattr_fallback(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "VariableTracker | None":
        # builtin_function_or_method has no __getattr__ and no instance __dict__.
        msg = f"'builtin_function_or_method' object has no attribute '{name}'"
        raise_observed_exception(
            AttributeError,
            tx,
            args=[msg],
            kwargs={"name": ConstantVariable.create(name), "obj": self},
        )

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # meth_hash: https://github.com/python/cpython/blob/e76aa128fe/Objects/methodobject.c#L319
        # It hashes m_self by identity, so only a guarded runtime method has a
        # real hash; a method bound during tracing gets a compile-time-only one.
        filtered = guards._method_identity_guards_filtered(tx)
        if self.value is not None:
            return hash(self.value), filtered
        if filtered and self.obj.source is not None:
            unimplemented_identity(
                f"hash of {self.descriptor.__name__} requires receiver identity guards"
            )
        return _bound_method_hash(tx, self.descriptor, self.obj, filtered=filtered)

    def tp_richcompare_impl(self, tx, other, op):
        # meth_richcompare: equal iff both are builtin methods with the same
        # m_self and the same C function (ml_meth).
        # https://github.com/python/cpython/blob/3.13/Objects/methodobject.c#L289-L317
        if op not in ("__eq__", "__ne__") or not isinstance(
            other, BoundBuiltinMethodVariable
        ):
            return ConstantVariable.create(NotImplemented)

        if self.value is not None and other.value is not None:
            eq = self.value == other.value
            return ConstantVariable.create(eq if op == "__eq__" else not eq)

        left, right = self.obj.realize(), other.obj.realize()
        left_fn, right_fn = self.descriptor, other.descriptor
        same_function = None
        if left is right:
            same_self = True
        elif self._has_fresh_receiver() or other._has_fresh_receiver():
            same_self = False
        elif left.source is not None and right.source is not None:
            sources = (left.source, right.source)
            # Immutable trackers can reconstruct copies; compare the actual inputs.
            values = tuple(tx.output.resolve_source_value(s) for s in sources)
            same_self = values[0] is values[1]
            if left_fn is not right_fn:
                try:
                    method = _bind_builtin_method(left_fn, values[0])
                    same_function = method == _bind_builtin_method(right_fn, values[0])
                except TypeError:
                    same_function = False
                if not same_function:
                    return ConstantVariable.create(op == "__ne__")
            if left.source != right.source:
                source = next(
                    (s for s in sources if not is_from_skip_guard_source(s)), None
                )
                if source is None or TracingContext.get().guards_context.skip_install:
                    same_self = None
                else:
                    check = GuardBuilder.BUILTIN_METHOD_RECEIVER_ALIAS
                    aliases = guards._receiver_alias_pattern(values)
                    create = functools.partial(check, sources=sources, aliases=aliases)
                    install_guard(source.make_guard(create))
                    for tracer in tx.output.tracers:
                        tracer.has_builtin_method_identity = True
        elif (
            left.source is not None or right.source is not None
        ) and guards._method_identity_guards_filtered(tx):
            same_self = None
        else:
            receiver = _bound_method_receiver(tx, left)
            same_self = receiver is _bound_method_receiver(tx, right)
        if same_self is None:
            unimplemented_identity(
                f"{self} {op} {other} requires receiver identity guards"
            )
        eq = same_self and (same_function or _same_c_function(left_fn, right_fn))
        if eq is None:
            unimplemented(
                gb_type="builtin method comparison with undecidable identity",
                context=f"{self} {op} {other}",
                explanation="Dynamo cannot determine the C-function and receiver identities of these builtin methods.",
                hints=[*graph_break_hints.DIFFICULT],
            )
        return ConstantVariable.create(eq if op == "__eq__" else not eq)

    def as_python_constant(self) -> Any:
        if self.value is not None:
            return self.value
        obj = self.obj.as_python_constant()
        if hasattr(self.descriptor, "__get__"):
            return _bind_builtin_method(self.descriptor, obj)
        return getattr(obj, self.descriptor.__name__)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .object_protocol import mro_lookup

        # Handles calls like `list.append(L_subclass, item)`
        # https://github.com/python/cpython/blob/3.13/Objects/methodobject.c#L60-L90
        # CPython calls the C function the method was created with. Dynamo has
        # no function pointer, so it picks the implementation to trace from the
        # descriptor and the receiver.
        name = self.descriptor.__name__
        obj = self.obj.realize()
        descriptor = self.descriptor
        args = list(args)
        if isinstance(descriptor, types.ClassMethodDescriptorType):
            # PyCMethod_New bound the C function to the class in obj; the class
            # VT models the classmethod with itself as receiver.
            return obj.call_method(tx, name, args, kwargs)
        if not isinstance(descriptor, types.MethodDescriptorType):
            # METH_STATIC C functions stored directly in a type dict, e.g.
            # tuple.__new__; the receiver is the class itself.
            return obj.call_method(tx, name, args, kwargs)
        if is_torch_class(descriptor.__objclass__):
            # TorchInGraphFunctionVariable records the descriptor itself in the
            # graph, so a tensor subclass override never runs.
            fn = VariableTracker.build(tx, descriptor)
            return fn.call_function(tx, [obj, *args], kwargs)
        if isinstance(obj, variables.ConstDictVariable):
            result = obj.call_method_descriptor(
                tx, descriptor, args, kwargs, bound=True
            )
            if result is not None:
                return result
        if mro_lookup(obj.python_type(), name) is descriptor:
            # Nothing overrides it, so name lookup reaches the same C method.
            return obj.call_method(tx, name, args, kwargs)
        if isinstance(obj, UserDefinedObjectVariable):
            base_methods = obj._base_methods
            if base_methods is not None and descriptor in base_methods:
                result = _call_method_descriptor(
                    tx, descriptor, obj, args, kwargs, bound=True
                )
                if result is not None:
                    return result
                return obj.call_base_method(tx, name, args, kwargs)
        unimplemented(
            gb_type="Bound builtin method shadowed by an override",
            context=f"{self}",
            explanation=f"type({obj}) overrides {name}, and Dynamo has no base implementation of the bound C method to call instead.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Rebuild through the descriptor: loading obj.<name> would resolve the
        # name on type(obj) and find a subclass override.
        descriptor = self.descriptor
        load_descriptor = codegen.create_load_const_unchecked(descriptor)
        if not hasattr(descriptor, "__get__"):
            # METH_STATIC functions are already bound, e.g. tuple.__new__.
            codegen.append_output(load_descriptor)
            return
        codegen.add_push_null(
            lambda: codegen.load_import_from(__name__, "_bind_builtin_method")
        )
        codegen.append_output(load_descriptor)
        codegen(self.obj)
        codegen.extend_output(create_call_function(2, False))


class ClassMethodDescriptorVariable(DescriptorVariable):
    """C-level classmethod descriptor (classmethod_descriptor on a type).

    CPython exposes C classmethods defined via PyMethodDef with METH_CLASS
    as classmethod_descriptor objects (PyClassMethodDescr_Type).  For
    example, dict.fromkeys is a classmethod_descriptor.  Like
    method_descriptor, these live on the type and are unbound.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L756

    classmethod_get binds the C method to the class (ignoring obj) via
    PyCMethod_New, producing a bound builtin_function_or_method.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L94-L134
    """

    _nonvar_fields = {
        "descriptor",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        descriptor: types.ClassMethodDescriptorType,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor

    @staticmethod
    def create(
        descriptor: types.ClassMethodDescriptorType,
        source: Source | None = None,
    ) -> "ClassMethodDescriptorVariable":
        return ClassMethodDescriptorVariable(descriptor, source=source)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # method_repr: https://github.com/python/cpython/blob/v3.13.3/Objects/descrobject.c#L50-L55
        return descr_repr(tx, self.descriptor, "method")

    def __repr__(self) -> str:
        cls_name = self.descriptor.__objclass__.__name__
        return f"ClassMethodDescriptorVariable({cls_name}.{self.descriptor.__name__})"

    def python_type(self) -> type:
        return types.ClassMethodDescriptorType

    def as_python_constant(self) -> types.ClassMethodDescriptorType:
        return self.descriptor

    def get_real_python_backed_value(self) -> types.ClassMethodDescriptorType:
        return self.descriptor

    tp_members = {
        "__objclass__": Member(
            getset_build(lambda s: s.descriptor.__objclass__), readonly_setter
        ),
        "__name__": Member(
            getset_build(lambda s: s.descriptor.__name__), readonly_setter
        ),
    }

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> BoundBuiltinMethodVariable:
        # classmethod_get binds the C method to the class (ignoring obj),
        # producing a builtin_function_or_method via PyCMethod_New.
        # It first requires owner to be a type and a subtype of __objclass__.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L94-L134
        if obj is not None and owner.is_constant_none():
            owner = obj.tp_getattro_impl(tx, "__class__")
        owner_type = owner.python_type()
        if not issubclass(owner_type, type):
            raise_type_error(
                tx,
                f"descriptor '{self.descriptor.__name__}' for type "
                f"'{self.descriptor.__objclass__.__name__}' needs a type, not a "
                f"'{owner_type.__name__}' as arg 2",
            )
        owner_value = owner.get_real_python_backed_value()
        if not isinstance(owner_value, type):
            unimplemented(
                gb_type="Unresolved classmethod descriptor owner",
                context=f"{self} owner={owner}",
                explanation="Dynamo cannot resolve the class this classmethod descriptor is bound to.",
                hints=[*graph_break_hints.DYNAMO_BUG],
            )
        if not issubclass(owner_value, self.descriptor.__objclass__):
            raise_type_error(
                tx,
                f"descriptor '{self.descriptor.__name__}' requires a subtype of "
                f"'{self.descriptor.__objclass__.__name__}' but received "
                f"'{owner_value.__name__}'",
            )
        return BoundBuiltinMethodVariable(self.descriptor, owner)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # classmethoddescr_call: bind args[0] through classmethod_get, then call
        # the bound builtin_function_or_method with the remaining arguments.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L302-L326
        if not args:
            raise_type_error(
                tx,
                f"descriptor '{self.descriptor.__name__}' of "
                f"'{self.descriptor.__objclass__.__name__}' object needs an argument",
            )
        bound = self.tp_descr_get_impl(tx, None, args[0])
        return bound.call_function(tx, args[1:], kwargs)


# sm_init/cm_init run functools_wraps(), which copies these off the wrapped
# callable into the descriptor's instance dict, skipping the ones it does not
# have. The instance dict is read before the type's own attribute of the same
# name, so e.g. staticmethod(f).__doc__ is f.__doc__, not staticmethod.__doc__.
# Dynamo resolves them through the traced callable: materializing the descriptor
# to read that dict would rebuild the callable, which is inexact for synthesized
# functions (NestedUserFunctionVariable) and unavailable for wrapper VTs.
# https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1090-L1117
_WRAPS_COPIED_ATTRS = frozenset(
    ("__module__", "__name__", "__qualname__", "__doc__", "__annotations__")
)


def _lookup_wraps_copied_attr(
    tx: "InstructionTranslatorBase",
    descriptor: VariableTracker,
    name: str,
) -> VariableTracker | None:
    if name not in _WRAPS_COPIED_ATTRS:
        return None
    from .object_protocol import generic_getattr

    return generic_getattr(tx, descriptor, name)


class StaticMethodVariable(VariableTracker):
    """staticmethod descriptor wrapping a callable.

    CPython's staticmethod (PyStaticMethod_Type) is a non-data descriptor
    whose tp_descr_get (sm_descr_get) simply returns the wrapped callable,
    ignoring both obj and type.
    https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1520
    https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1418-L1428
    """

    # sm_memberlist: both members are readonly aliases of the wrapped callable.
    # https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1469-L1473
    tp_members = {
        "__func__": Member(lambda s, _: s.descriptor, readonly_setter),
        "__wrapped__": Member(lambda s, _: s.descriptor, readonly_setter),
    }

    def __init__(self, descriptor: VariableTracker, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor

    @staticmethod
    def create(fn: VariableTracker) -> "StaticMethodVariable":
        return StaticMethodVariable(fn)

    @classmethod
    def from_descriptor(
        cls,
        tx: "InstructionTranslatorBase",
        descriptor: staticmethod,  # type: ignore[type-arg]
        source: "Source | None" = None,
    ) -> "StaticMethodVariable":
        func_source = AttrSource(source, "__func__") if source else None
        return cls(
            VariableTracker.build(tx, descriptor.__func__, func_source),
            source=source,
        )

    def __repr__(self) -> str:
        # A staticmethod built by user code can wrap any callable, so only a
        # traced function has a name to report.
        if isinstance(self.descriptor, BaseUserFunctionVariable):
            return f"StaticMethodVariable({self.descriptor.get_name()})"
        return f"StaticMethodVariable({self.descriptor})"

    def python_type(self) -> type:
        return staticmethod

    def as_python_constant(self) -> staticmethod:  # type: ignore[type-arg]
        return staticmethod(self.descriptor.as_python_constant())

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker | None:
        return _lookup_wraps_copied_attr(tx, self.descriptor, name)

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # sm_descr_get returns sm->sm_callable unconditionally.
        # https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1418-L1428
        return self.descriptor

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Rebuild the descriptor around the traced callable rather than
        # restoring an original object, which may wrap an unrealized closure.
        # Descriptor-path instances are consumed by tp_descr_get_impl and do not
        # escape, so this effectively only serves values built by user code.
        codegen.add_push_null(
            lambda: codegen.load_import_from("builtins", "staticmethod")
        )
        codegen(self.descriptor)
        codegen.extend_output(create_call_function(1, False))

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class ClassMethodVariable(VariableTracker):
    """classmethod descriptor wrapping a callable.

    CPython's classmethod (PyClassMethod_Type) is a non-data descriptor
    whose tp_descr_get (cm_descr_get) creates a bound method of the
    wrapped callable bound to the class (via PyMethod_New).
    https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1314
    https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1215-L1227
    """

    # cm_memberlist: both members are readonly aliases of the wrapped callable.
    # https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1261-L1265
    tp_members = {
        "__func__": Member(lambda s, _: s.descriptor, readonly_setter),
        "__wrapped__": Member(lambda s, _: s.descriptor, readonly_setter),
    }

    def __init__(self, descriptor: VariableTracker, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor

    @staticmethod
    def create(fn: VariableTracker) -> "ClassMethodVariable":
        return ClassMethodVariable(fn)

    @classmethod
    def from_descriptor(
        cls,
        tx: "InstructionTranslatorBase",
        descriptor: classmethod,  # type: ignore[type-arg]
        name: str,
        source: "Source | None" = None,
    ) -> "ClassMethodVariable":
        func_source = AttrSource(source, "__func__") if source else None
        # Being in a class __dict__ is what makes the bound method addressable
        # as `owner.<name>`, so build the VT that can source it.
        # A classmethod may wrap any callable, so let the builder pick the VT;
        # tp_descr_get_impl rejects the ones it cannot bind.
        return ClassAttrClassMethodVariable(  # noqa: RVT001
            name,
            VariableTracker.build(tx, descriptor.__func__, func_source, realize=True),
            source=source,
        )

    def __repr__(self) -> str:
        # A classmethod built by user code can wrap any callable, so only a
        # traced function has a name to report.
        if isinstance(self.descriptor, BaseUserFunctionVariable):
            return f"ClassMethodVariable({self.descriptor.get_name()})"
        return f"ClassMethodVariable({self.descriptor})"

    def python_type(self) -> type:
        return classmethod

    def as_python_constant(self) -> classmethod:  # type: ignore[type-arg]
        return classmethod(self.descriptor.as_python_constant())

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker | None:
        return _lookup_wraps_copied_attr(tx, self.descriptor, name)

    def _bound_source(
        self, owner: VariableTracker, func: BaseUserFunctionVariable
    ) -> "Source | None":
        """Source naming the bound method, or None when it has none.

        A `classmethod(...)` built by user code is not an entry in a class
        __dict__, so `owner.<func name>` does not name its bound method.
        """
        return None

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # cm_descr_get binds the wrapped function to the class.
        # https://github.com/python/cpython/blob/3.13/Objects/funcobject.c#L1215-L1227
        func = self.descriptor
        # NestedUserFunctionVariable is not a UserFunctionVariable, but it is a
        # Python function all the same and binds like one.
        if not isinstance(func, BaseUserFunctionVariable):
            unimplemented(
                gb_type="classmethod of non-Python function",
                context=f"tp_descr_get {self} on {owner}",
                explanation="Dynamo can only bind a classmethod wrapping a "
                "Python function to its class.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        bound_source = self._bound_source(owner, func)
        if func.source is None and bound_source is not None:
            # The descriptor had no source of its own (C().f, where the class
            # came from obj.__class__), so take the function source from the
            # bound attribute. Without this the function would go unguarded.
            # Swap the source on the existing VT; get_function() would realize a
            # synthesized function and can graph break.
            # cast() is only for pyrefly.
            func = cast(
                BaseUserFunctionVariable,
                func.clone(source=AttrSource(bound_source, "__func__")),
            )
        return UserMethodVariable(func, owner, source=bound_source)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # See StaticMethodVariable.reconstruct.
        codegen.add_push_null(
            lambda: codegen.load_import_from("builtins", "classmethod")
        )
        codegen(self.descriptor)
        codegen.extend_output(create_call_function(1, False))

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class ClassAttrClassMethodVariable(ClassMethodVariable):
    """classmethod found in a class __dict__, built by from_descriptor.

    Unlike `classmethod(f)` built by user code, the class attribute names its
    bound method, so `owner.<name>` is a valid source for guards and
    reconstruction. `name` is the attribute the descriptor is stored under,
    which is not the wrapped callable's name: a functools.wraps wrapper keeps
    its own code name, so `D.create` can wrap a function named `wrapper`.
    """

    def __init__(self, name: str, descriptor: VariableTracker, **kwargs: Any) -> None:
        super().__init__(descriptor, **kwargs)
        self.name = name

    def _bound_source(
        self, owner: VariableTracker, func: BaseUserFunctionVariable
    ) -> "Source | None":
        return AttrSource(owner.source, self.name) if owner.source else None


class MemberDescriptorVariable(DescriptorVariable):
    """C struct field descriptor (member_descriptor on a type).

    CPython exposes C struct fields defined via PyMemberDef as
    member_descriptor objects (PyMemberDescr_Type).  These are data
    descriptors used by __slots__ and C extension types to provide
    direct access to struct members.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L793

    member_get reads the field via PyMember_GetOne.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L162-L180
    """

    _nonvar_fields = {
        "descriptor",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        descriptor: types.MemberDescriptorType,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor

    @staticmethod
    def create(
        descriptor: types.MemberDescriptorType,
        source: Source | None = None,
    ) -> "MemberDescriptorVariable":
        return MemberDescriptorVariable(descriptor, source=source)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # member_repr: https://github.com/python/cpython/blob/v3.13.3/Objects/descrobject.c#L57-L62
        return descr_repr(tx, self.descriptor, "member")

    def __repr__(self) -> str:
        cls_name = self.descriptor.__objclass__.__name__
        return f"MemberDescriptorVariable({cls_name}.{self.descriptor.__name__})"

    def python_type(self) -> type:
        return types.MemberDescriptorType

    def as_python_constant(self) -> types.MemberDescriptorType:
        return self.descriptor

    def _guard_explicit_slot(
        self,
        tx: "InstructionTranslatorBase",
        obj: UserDefinedObjectVariable,
        *hooks: str,
    ) -> None:
        name = self.descriptor.__name__
        # A direct descriptor call selects a field by identity. Attribute replay looks it up by name.
        if mro_lookup(obj.value_type, name) is not self.descriptor:
            unimplemented_identity("shadowed member descriptor during slot replay")
        if self.source is None or is_from_skip_guard_source(self.source):
            unimplemented_identity(f"member descriptor binding for slot {name}")
        guard_slot_bindings(tx, obj.value_type, obj.cls_source, name, *hooks)
        if tx.output.side_effects.store_attr_mutations:
            tx.output.side_effects.check_slot_mutations(obj.value_type, {name, *hooks})
        install_slot_binding_guard(tx, self.source, name)

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
        *,
        from_attribute: bool = False,
    ) -> VariableTracker:
        # Mirrors member_get which calls PyMember_GetOne to read the
        # C struct field.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L162-L180
        if obj is None:
            return self
        _check_descriptor_obj_type(tx, self.descriptor, obj)
        from .object_protocol import _UnhandledDescriptorError

        attr_name = self.descriptor.__name__
        # Prefer the VT's declarative table when it models this attribute, so a
        # VT with no concrete Python object behind it still resolves.
        entry = obj.lookup_tp_getset_member(attr_name)
        if entry is not None and entry.getter is not None:
            result = entry.getter(obj, tx)
            if result is not None:
                return result
        explicit_slot = not from_attribute and isinstance(
            obj, UserDefinedObjectVariable
        )
        if explicit_slot:
            self._guard_explicit_slot(tx, obj)
            present, pending = obj.slot_state(tx, attr_name, attr_name)
            if present is False:
                raise_attribute_error(
                    tx,
                    f"'{obj.python_type_name()}' object has no attribute '{attr_name}'",
                )
            if pending is not None:
                return pending
        obj_value = obj.get_real_python_backed_value()
        if obj_value is NO_SUCH_SUBOBJ:
            raise _UnhandledDescriptorError(
                f"Cannot resolve member_descriptor '{attr_name}' "
                f"on {type(obj).__name__}"
            )
        try:
            resolved = self.descriptor.__get__(obj_value, type(obj_value))
        except (AttributeError, TypeError):
            raise_observed_exception(
                AttributeError,
                tx,
                args=[
                    f"'{type(obj_value).__name__}' object has no attribute '{attr_name}'"
                ],
            )
        if explicit_slot and obj.source:
            result_source = GenericAttrSource(obj.source, attr_name)
        else:
            result_source = _descriptor_result_source(
                self.descriptor, obj.source, obj_value
            )
        return VariableTracker.build(tx, resolved, result_source)

    def tp_descr_set_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker,
        value: VariableTracker | None,
        *,
        from_attribute: bool = False,
    ) -> VariableTracker:
        # Mirrors member_set: descr_setcheck, then PyMember_SetOne writes the
        # C struct field. value is None for __delete__.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L180-L196
        _check_descriptor_obj_type(tx, self.descriptor, obj)
        name = self.descriptor.__name__
        entry = obj.lookup_tp_getset_member(name)
        if entry is not None:
            # A READONLY PyMemberDef is modeled by readonly_setter, which raises
            # what PyMember_SetOne raises.
            entry.setter(obj, tx, value)
            return ConstantVariable.create(None)
        if value is None and _is_c_struct_member(self.descriptor):
            unimplemented(
                gb_type="Delete of an unmodeled C member",
                context=f"del {obj}.{name}",
                explanation=f"Dynamo does not model deleting the C struct member '{name}'.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        if not from_attribute and isinstance(obj, UserDefinedObjectVariable):
            if value is None:
                self._guard_explicit_slot(tx, obj, "__getattribute__", "__delattr__")
                if (
                    mro_lookup(obj.value_type, "__delattr__") is not object.__delattr__
                    or mro_lookup(obj.value_type, "__getattribute__")
                    is not object.__getattribute__
                ):
                    unmodeled_setter(obj, tx, value)
                present, _ = obj.slot_state(tx, name, name)
                if present is False:
                    raise_attribute_error(tx, name)
            else:
                self._guard_explicit_slot(tx, obj, "__setattr__")
        # No model for this member. STORE_ATTR itself applies the descriptor, so
        # replay via store_attr on the target (mirrors the __slots__ path in
        # UserDefinedObjectVariable).
        stored = variables.DeletedVariable() if value is None else value
        store_attr_mutation(tx, obj, name, stored)
        return ConstantVariable.create(None)


class GetSetDescriptorVariable(DescriptorVariable):
    """C getter/setter descriptor (getset_descriptor on a type).

    CPython exposes C getter/setter pairs defined via PyGetSetDef as
    getset_descriptor objects (PyGetSetDescr_Type).  These are data
    descriptors used for computed attributes backed by C functions
    (e.g. object.__class__, type.__dict__).
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L830

    getset_get calls the C getter function.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L183-L197
    """

    _nonvar_fields = {
        "descriptor",
        *VariableTracker._nonvar_fields,
    }

    def __init__(self, descriptor: types.GetSetDescriptorType, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor

    @staticmethod
    def create(
        descriptor: types.GetSetDescriptorType,
        source: Source | None = None,
    ) -> "GetSetDescriptorVariable":
        return GetSetDescriptorVariable(descriptor, source=source)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # getset_repr: https://github.com/python/cpython/blob/v3.13.3/Objects/descrobject.c#L64-L69
        if self.source:
            install_guard(self.source.make_guard(GuardBuilder.ID_MATCH))
            # descr_repr reads __objclass__.__name__, which a heap type can rename.
            objclass_source = AttrSource(self.source, "__objclass__")
            name_source = AttrSource(objclass_source, "__name__")
            install_guard(name_source.make_guard(GuardBuilder.EQUALS_MATCH))
        return descr_repr(tx, self.descriptor, "attribute")

    def __repr__(self) -> str:
        cls_name = self.descriptor.__objclass__.__name__
        return f"GetSetDescriptorVariable({cls_name}.{self.descriptor.__name__})"

    def get_real_python_backed_value(self) -> types.GetSetDescriptorType:
        return self.descriptor

    def _getset_descriptor_get(
        self, tx: "InstructionTranslatorBase"
    ) -> "VariableTracker | None":
        if self.source is None:
            return None
        source = AttrSource(self.source, "__get__")
        return VariableTracker.build(tx, self.descriptor.__get__, source)

    tp_getset = {
        "__get__": GetSet(_getset_descriptor_get, readonly_setter),
    }

    def is_python_constant(self) -> bool:
        return True

    def as_python_constant(self) -> types.GetSetDescriptorType:
        return self.descriptor

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        from .object_protocol import python_constant_richcompare_impl

        return python_constant_richcompare_impl(self, tx, other, op)

    def tp_descr_set_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        _check_descriptor_obj_type(tx, self.descriptor, obj)
        name = self.descriptor.__name__
        entry = obj.lookup_tp_getset_member(name)
        if entry is None:
            # No model for this getset. Dynamo cannot see whether the C setter
            # accepts the write, rejects it as read-only, or type-checks the
            # value, so it cannot decide between raising AttributeError and
            # applying an ordinary attribute write. Graph break rather than
            # guessing "writable" -- forwarding to the setattr/delattr
            # builtins here would run type(obj).__setattr__, which getset_set
            # bypasses, and would silently swallow a read-only rejection.
            unmodeled_setter(obj, tx, value)
        if entry.setter is readonly_setter:
            # getset_set's message is more specific than readonly_setter's, and
            # only this site knows the attribute name and its defining class.
            raise_attribute_error(
                tx,
                f"attribute '{name}' of "
                f"'{type_qualified_name(self.descriptor.__objclass__)}' objects "
                "is not writable",
            )
        entry.setter(obj, tx, value)
        return ConstantVariable.create(None)

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # Mirrors getset_get which calls the C getter function.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L183-L197
        attr_name = self.descriptor.__name__
        # Try to eagerly call the C getter when we can obtain the
        # concrete Python object (UDOV.value, or as_python_constant
        # for classes/constants). Fall back to tp_getattro_impl for
        # proxy-based VTs like TensorVariable.
        if obj is None:
            return self
        _check_descriptor_obj_type(tx, self.descriptor, obj)
        # Prefer the VT's declarative table when it models this attribute
        entry = obj.lookup_tp_getset_member(attr_name)
        if entry is not None and entry.getter is not None:
            result = entry.getter(obj, tx)
            if result is not None:
                return result
        # Otherwise call the C getter on the concrete Python object
        obj_value = obj.get_real_python_backed_value()
        if obj_value is NO_SUCH_SUBOBJ:
            from .object_protocol import _UnhandledDescriptorError

            raise _UnhandledDescriptorError(
                f"Cannot resolve getset_descriptor '{attr_name}' "
                f"on {type(obj).__name__}"
            )
        try:
            resolved = self.descriptor.__get__(obj_value, type(obj_value))
        except (AttributeError, TypeError):
            raise_observed_exception(
                AttributeError,
                tx,
                args=[
                    f"'{type(obj_value).__name__}' object has no attribute '{attr_name}'"
                ],
            )
        result_source = _descriptor_result_source(
            self.descriptor, obj.source, obj_value
        )
        return VariableTracker.build(tx, resolved, result_source)


class PropertyVariable(VariableTracker):
    """Python property descriptor.

    The property type is a data descriptor with tp_descr_get =
    property_descr_get which calls fget(obj) to compute the value.
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L2073
    https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L1660-L1693
    """

    _cpython_type = property

    _nonvar_fields = {
        "descriptor",
        *VariableTracker._nonvar_fields,
    }

    tp_members = {
        "fget": Member(
            getset_load_or_build(
                lambda s: s.descriptor.fget,
                "fget",
                lambda s: s.source and AttrSource(s.source, "fget"),
            ),
            readonly_setter,
        ),
        "fset": Member(
            getset_load_or_build(
                lambda s: s.descriptor.fset,
                "fset",
                lambda s: s.source and AttrSource(s.source, "fset"),
            ),
            readonly_setter,
        ),
        "fdel": Member(
            getset_load_or_build(
                lambda s: s.descriptor.fdel,
                "fdel",
                lambda s: s.source and AttrSource(s.source, "fdel"),
            ),
            readonly_setter,
        ),
        "__doc__": Member(
            getset_load_or_build(
                lambda s: s.descriptor.__doc__,
                "__doc__",
                lambda s: s.source and AttrSource(s.source, "__doc__"),
            ),
            getset_set("__doc__"),
        ),
    }

    def _name_getter(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # property.__name__ only exists from 3.13
        if sys.version_info >= (3, 13):
            name = getattr(self.descriptor, "__name__", None)
            if name is not None:
                source = self.source and AttrSource(self.source, "__name__")
                return VariableTracker.build(tx, name, source)
        raise_attribute_error(
            tx, f"'{self.python_type_name()}' object has no attribute '__name__'"
        )

    def _isabstractmethod_getter(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker:
        from ..polyfills import property_isabstractmethod
        from .builder import SourcelessBuilder

        # Trace truth testing so user-defined __bool__ methods and their
        # exceptions are handled within the traced program.
        fn = SourcelessBuilder.create_internal_user_function(property_isabstractmethod)
        return fn.call_function(tx, [self], {})

    tp_getset = {
        "__name__": GetSet(_name_getter, getset_set("__name__")),
        "__isabstractmethod__": GetSet(
            _isabstractmethod_getter,
            readonly_setter,
        ),
    }

    def __init__(
        self,
        descriptor: property,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor

    @staticmethod
    def create(
        descriptor: property, source: Source | None = None
    ) -> "PropertyVariable":
        return PropertyVariable(descriptor, source=source)

    def __repr__(self) -> str:
        fget_name = getattr(
            property.__dict__["fget"].__get__(self.descriptor), "__name__", "?"
        )
        return f"PropertyVariable({fget_name})"

    def python_type(self) -> type:
        return property

    def as_python_constant(self) -> property:
        return self.descriptor

    def tp_descr_set_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        attr = "fset" if value is not None else "fdel"
        fn = getattr(self.descriptor, attr)

        if fn is None:
            if sys.version_info >= (3, 13):
                display_name = getattr(self.descriptor, "__name__", None)
            else:
                display_name = getattr(self.descriptor.fget, "__name__", None)
            kind = "setter" if value is not None else "deleter"
            # property_descr_set formats %R of the owner's *type*, whose
            # repr is its bare __qualname__ (no module prefix) -- unlike
            # python_qualified_name(), which mirrors the module-qualified
            # _PyType_GetFullyQualifiedName used elsewhere (e.g. __repr__).
            try:
                cls_name = obj.python_type().__qualname__
            except NotImplementedError:
                cls_name = obj.python_type_name()
            if display_name is not None:
                msg = f"property '{display_name}' of '{cls_name}' object has no {kind}"
            else:
                msg = f"property of '{cls_name}' object has no {kind}"
            raise_attribute_error(tx, msg)

        args = [obj] if value is None else [obj, value]
        VariableTracker.build(
            tx, fn, source=self.source and AttrSource(self.source, attr)
        ).call_function(tx, args, {})
        return ConstantVariable.create(None)

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # Mirrors property_descr_get: if obj is NULL or None, return self.
        # https://github.com/python/cpython/blob/3.13/Objects/descrobject.c#L1660-L1693
        if obj is None:
            return self
        fget_source = None
        if self.source:
            fget_source = (
                AttrSource(self.source, "fget")
                if type(self.descriptor) is property
                else BuiltinMemberSource(self.source, property, "fget")
            )
        fget_vt = VariableTracker.build(
            tx,
            property.__dict__["fget"].__get__(self.descriptor),
            source=fget_source,
            realize=True,
        )
        if fget_vt.is_constant_none():
            # property_descr_get formats the two stored names with %R. A write
            # already traced in this frame takes precedence over the original field.
            names = []
            effects = tx.output.side_effects
            for holder, field_owner, field, base in (
                (self.descriptor, property, "__name__", self.source),
                (
                    obj.python_type(),
                    type,
                    "__qualname__",
                    obj.source and TypeSource(obj.source),
                ),
            ):
                name = None
                if holder in effects and effects.has_pending_mutation_of_attr(
                    tracked := effects[holder], field
                ):
                    value = effects.load_attr(tracked, field)
                    if value.is_python_constant():
                        name = value.guard_as_python_constant()
                elif base and (member := field_owner.__dict__.get(field)) is not None:
                    try:
                        name = member.__get__(holder)
                    except AttributeError:
                        pass
                    if type(name) is str:
                        install_guard(
                            BuiltinMemberSource(base, field_owner, field).make_guard(
                                GuardBuilder.EQUALS_MATCH
                            )
                        )
                if type(name) is not str:
                    unimplemented(
                        gb_type="Missing property getter with unguardable metadata",
                        context="property.__get__",
                        explanation="Cannot guard the raw names used to format the AttributeError.",
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
                names.append(name)
            raise_attribute_error(
                tx, f"property {names[0]!r} of {names[1]!r} object has no getter"
            )
        return fget_vt.call_function(tx, [obj], {})


class TupleGetterVariable(VariableTracker):
    """_tuplegetter descriptor used by namedtuple for field access.

    _tuplegetter is a C data descriptor that stores an index and returns
    self[index] on instance access. When accessed on the class (obj=None),
    it returns the descriptor itself.
    https://github.com/python/cpython/blob/3.13/Modules/_collectionsmodule.c#L2735
    https://github.com/python/cpython/blob/3.13/Modules/_collectionsmodule.c#L2636-L2663
    """

    _cpython_type = _collections._tuplegetter

    _nonvar_fields = {
        "descriptor",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        descriptor: "_collections._tuplegetter",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor = descriptor

    @staticmethod
    def create(
        descriptor: "_collections._tuplegetter",
        source: Source | None = None,
    ) -> "TupleGetterVariable":
        return TupleGetterVariable(descriptor, source=source)

    def __repr__(self) -> str:
        _, (idx, doc) = self.descriptor.__reduce__()
        return f"TupleGetterVariable(index={idx}, doc={doc!r})"

    def python_type(self) -> type:
        return _collections._tuplegetter

    def as_python_constant(self) -> "_collections._tuplegetter":
        return self.descriptor

    # _tuplegetter exposes __doc__ as a writable T_OBJECT member.
    # https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L2717-L2721
    tp_members = {
        "__doc__": Member(
            getset_load_or_build(lambda s: s.descriptor.__doc__, "__doc__"),
            getset_set("__doc__"),
        )
    }

    def tp_descr_get_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker | None,
        owner: VariableTracker,
    ) -> VariableTracker:
        # https://github.com/python/cpython/blob/3.13/Modules/_collectionsmodule.c#L2636-L2663
        if obj is None:
            return self
        _, (idx, _) = self.descriptor.__reduce__()
        return obj.call_method(
            tx, "__getitem__", [variables.ConstantVariable.create(idx)], {}
        )

    def tp_descr_set_impl(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # _tuplegetter fields are read-only; tuplegetter_descr_set always
        # raises AttributeError for both set and delete.
        # https://github.com/python/cpython/blob/3.13/Modules/_collectionsmodule.c#L2665-L2673
        msg = "can't delete attribute" if value is None else "can't set attribute"
        raise_observed_exception(AttributeError, tx, args=[msg])

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)
