"""
Built-in function and type variable tracking for TorchDynamo's symbolic execution.

This module contains variable tracker classes for Python built-in functions, types,
and operations during graph compilation. It handles symbolic execution of:

- Built-in functions (len, getattr, isinstance, etc.)
- Type constructors (int, float, str, list, dict, etc.)
- Built-in operators and methods
- Special Python constructs (super, hasattr, etc.)

Key classes:
- BuiltinVariable: Tracks built-in functions and handles their execution
- TypeVariable: Manages type constructor calls and type checking
- SuperVariable: Handles super() calls in class hierarchies

These variable trackers ensure that built-in Python operations are correctly
handled during symbolic execution, either by executing them directly when safe
or by creating appropriate graph nodes when needed.
"""

import _string  # pyrefly: ignore [missing-import]
import abc
import ast
import builtins
import contextlib
import datetime
import decimal
import enum
import functools
import gc
import inspect
import itertools
import logging
import math
import operator
import sys
import time
import types
import typing
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NoReturn, TYPE_CHECKING

import torch
from torch._C._dynamo.guards import dict_version
from torch.overrides import BaseTorchFunctionMode
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from .. import graph_break_hints, polyfills, variables
from ..exc import (
    handle_observed_exception,
    ObservedAttributeError,
    ObservedException,
    ObservedUserStopIteration,
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    unimplemented,
    Unsupported,
    UserError,
    UserErrorType,
)
from ..guards import (
    _method_identity_guards_filtered,
    GuardBuilder,
    install_guard,
    strip_local_scope,
)
from ..source import (
    AttrSource,
    DictGetItemSource,
    GenericAttrSource,
    get_item_source_base,
    GetItemSource,
    GlobalSource,
    is_constant_source,
    LocalSource,
    Source,
    TypeDictSource,
    TypeMROSource,
    TypeSource,
)
from ..utils import (
    check_constant_args,
    check_numpy_ndarray_args,
    check_positional,
    check_unspec_or_constant_args,
    check_unspec_python_args,
    dict_methods,
    extract_fake_example_value,
    get_type_mro_no_user_code,
    has_torch_function,
    is_safe_constant,
    is_torch_class,
    istype,
    lazily_unpack,
    no_keywords,
    numpy_operator_wrapper,
    proxy_args_kwargs,
    raise_args_mismatch,
    specialize_symnode,
    tensortype_to_dtype,
    unpack_iterable,
)
from .base import (
    AsPythonConstantNotImplementedError,
    GetSet,
    Member,
    Method,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    unmodeled_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable, FakeIdVariable
from .dicts import ConstDictVariable, DictItemsVariable, DictKeysVariable
from .hashable import guard_key_collisions
from .lists import BaseListVariable, ListVariable, TupleIteratorVariable, TupleVariable
from .misc import CellVariable, NullVariable, StringFormatVariable
from .object_protocol import (
    _is_skipped_constant_property,
    _mro_entry_source,
    _NO_DEFAULT,
    _resolve_descriptor_get,
    binary_iop,
    binary_op,
    call_python_type_check,
    generic_delitem,
    generic_getattr,
    generic_getitem,
    generic_getiter,
    generic_hash,
    generic_is_true,
    generic_issubclass,
    generic_repr,
    generic_richcompare,
    generic_setitem,
    generic_size,
    generic_str,
    guard_mro_identity,
    guarded_type_name,
    maybe_get_python_type,
    mro_attr_source,
    mro_lookup,
    object_generic_setattr,
    Py_TPFLAGS_HEAPTYPE,
    pyanydict_checkexact,
    pyanyset_check,
    pyanyset_checkexact,
    pycallable_check,
    pyfrozendict_checkexact,
    pyiter_check,
    pylong_as_ssize_t,
    pylong_from_base,
    pynumber_absolute,
    pynumber_add,
    pynumber_float,
    pynumber_index,
    pynumber_inplace_add,
    pynumber_inplace_matrix_multiply,
    pynumber_inplace_multiply,
    pynumber_int,
    pynumber_invert,
    pynumber_matrix_multiply,
    pynumber_multiply,
    pynumber_negative,
    pynumber_positive,
    pynumber_tobase,
    pyobject_format,
    pysequence_check,
    pysequence_contains,
    python_constant_richcompare_impl,
    repr_guard,
    ternary_iop,
    ternary_op,
    type_implements_mp_length,
    type_implements_sq_length,
    type_init,
    type_is_immutable,
    vt_identity_compare,
)
from .sets import FrozensetVariable, SetVariable
from .tensor import (
    FakeItemVariable,
    supported_comparison_ops,
    SymNodeVariable,
    TensorVariable,
    UnspecializedPythonVariable,
)
from .user_defined import (
    is_data_descriptor,
    setattr_hackcheck,
    UserDefinedClassVariable,
    UserDefinedObjectVariable,
    UserDefinedVariable,
)


if TYPE_CHECKING:
    # Cyclic dependency...
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

log = logging.getLogger(__name__)


IN_PLACE_DESUGARING_MAP = {
    operator.iadd: operator.add,
    operator.isub: operator.sub,
    operator.imul: operator.mul,
    operator.ifloordiv: operator.floordiv,
    operator.itruediv: operator.truediv,
    operator.imod: operator.mod,
    operator.imatmul: operator.imatmul,
    operator.ilshift: operator.lshift,
    operator.irshift: operator.rshift,
    operator.ipow: operator.pow,
    operator.iand: operator.and_,
    operator.ior: operator.or_,
    operator.ixor: operator.xor,
}

_HandlerCallback = Callable[
    ["InstructionTranslatorBase", typing.Any, typing.Any], VariableTracker | None
]
_TrackersType = type[VariableTracker] | tuple[type[VariableTracker], ...]
_OPERATOR_TO_DUNDER: dict[Callable[..., Any], str] = {
    operator.eq: "__eq__",
    operator.ne: "__ne__",
    operator.lt: "__lt__",
    operator.le: "__le__",
    operator.gt: "__gt__",
    operator.ge: "__ge__",
}


bin_ops = (
    operator.pow,
    operator.mul,
    operator.matmul,
    operator.floordiv,
    operator.truediv,
    operator.mod,
    operator.add,
    operator.lt,
    operator.gt,
    operator.ge,
    operator.le,
    operator.ne,
    operator.eq,
    operator.sub,
    operator.ipow,
    operator.imul,
    operator.imatmul,
    operator.ifloordiv,
    operator.itruediv,
    operator.imod,
    operator.iadd,
    operator.isub,
)

bin_int_ops = (
    operator.and_,
    operator.or_,
    operator.xor,
    operator.iand,
    operator.ixor,
    operator.ior,
)

_RICH_CMP_DUNDERS = ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")

un_int_ops = (operator.invert,)

tensor_and_int_ops = (
    operator.lshift,
    operator.rshift,
    operator.ilshift,
    operator.irshift,
    operator.getitem,
)

un_ops = (
    operator.abs,
    operator.pos,
    operator.neg,
    operator.not_,  # Note: this has a local scalar dense call
    operator.length_hint,
)

_SET_LIKE_OP_SUPPORT: tuple[type[VariableTracker], ...] = (
    DictItemsVariable,
    DictKeysVariable,
    SetVariable,
    UserDefinedObjectVariable,
)

BUILTIN_TO_TENSOR_FN_MAP: dict[Callable[..., Any], Callable[..., Any]] = {}

# These functions represent the r* versions of the above ops
# Basically, if __add__(1, Tensor) is called, it is translated
# to __radd__(Tensor, 1).
# In the builtin var, we check if there is a tensor in the first args position,
# if not, we swap the args and use the r* version of the op.
BUILTIN_TO_TENSOR_RFN_MAP: dict[Callable[..., Any], Callable[..., Any]] = {}

# Sentinel for `inspect.getattr_static` lookups that must distinguish
# "attribute absent" from "attribute is None" (e.g. `__reversed__ = None`
# opt-out).
_MISSING_SENTINEL = object()

# Raising ops need a reject check in ComputedLazyConstantVariable.create, like division
_COMPUTED_LAZY_CONSTANT_OPS_BY_ARITY: dict[int, frozenset[Callable[..., Any]]] = {
    1: frozenset(
        [
            operator.neg,
            operator.pos,
            operator.abs,
            operator.not_,
            operator.invert,
            len,
            str,
            bool,
        ]
    ),
    2: frozenset(
        [
            operator.add,
            operator.sub,
            operator.mul,
            operator.truediv,
            operator.floordiv,
            operator.mod,
            operator.and_,
            operator.or_,
            operator.xor,
            operator.eq,
            operator.ne,
            operator.lt,
            operator.le,
            operator.gt,
            operator.ge,
            min,
            max,
        ]
    ),
}

_BUILTIN_TO_OPERATOR: dict[Callable[..., Any], Callable[..., Any]] = {abs: operator.abs}


def _try_computed_lazy_constant(
    fn: Callable[..., Any], args: list[VariableTracker]
) -> VariableTracker | None:
    """Build a ComputedLazyConstantVariable for fn(*args), or None to fall back."""
    from .lazy import ComputedLazyConstantVariable, LazyConstantVariable

    fn = IN_PLACE_DESUGARING_MAP.get(fn, fn)
    fn = _BUILTIN_TO_OPERATOR.get(fn, fn)
    if fn not in _COMPUTED_LAZY_CONSTANT_OPS_BY_ARITY.get(len(args), frozenset()):
        return None
    any_unrealized = False
    for arg in args:
        if (
            isinstance(arg, (LazyConstantVariable, ComputedLazyConstantVariable))
            and not arg.is_realized()
        ):
            any_unrealized = True
        elif not isinstance(arg, ConstantVariable):
            return None
        elif arg.source is None and not is_safe_constant(arg.as_python_constant()):
            # Output bytecode recomputes the op from its operands, so each one
            # must be loadable from a source or as a LOAD_CONST
            return None
    if not any_unrealized:
        return None
    return ComputedLazyConstantVariable.create(fn, args)


def populate_builtin_to_tensor_fn_map() -> None:
    global BUILTIN_TO_TENSOR_FN_MAP
    if len(BUILTIN_TO_TENSOR_FN_MAP) > 0:
        # Only populate once; after there are elements present no need to
        # repopulate
        return
    most_recent_func: Callable[..., Any] | None = None

    class GetMethodMode(BaseTorchFunctionMode):
        """
        Mode to extract the correct methods from torch function invocations
        (Used to get the correct torch.Tensor methods from builtins)
        """

        def __torch_function__(
            self,
            func: Callable[..., Any],
            types: Any,
            args: Sequence[Any] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            kwargs = kwargs or {}
            nonlocal most_recent_func
            most_recent_func = func
            return func(*args, **kwargs)

    inp0 = torch.ones(1)
    inp1 = torch.ones(1)
    inp0_int = torch.ones(1, dtype=torch.int32)
    inp1_int = torch.ones(1, dtype=torch.int32)
    with GetMethodMode():
        setups_and_oplists: list[tuple[Callable[..., Any], Iterable[Any]]] = [
            (lambda o: o(inp0), un_ops),
            (lambda o: o(inp0_int), un_int_ops),
            (lambda o: o(inp0, inp1), bin_ops),
            (lambda o: o(inp0_int, inp1_int), bin_int_ops),
            (lambda o: o(inp0_int, 0), tensor_and_int_ops),
        ]
        for setup_fn, op_list in setups_and_oplists:
            for op in op_list:
                setup_fn(op)
                if most_recent_func is None:
                    raise AssertionError(
                        f"most_recent_func is None after setup for op {op}"
                    )
                BUILTIN_TO_TENSOR_FN_MAP[op] = most_recent_func

        # gather the reverse functions
        rsetups_and_oplists: list[tuple[Callable[..., Any], Iterable[Any]]] = [
            (
                lambda o: o(1, inp1),
                bin_ops,
            ),  # Get r* ops, (ex. __sub__(int, Tensor) -> __rsub__(Tensor, int))
            (lambda o: o(1, inp1_int), bin_int_ops),
            (lambda o: o(0, inp0_int), tensor_and_int_ops),
        ]

        rskips = {operator.matmul, operator.imatmul, operator.getitem}
        for setup_fn, op_list in rsetups_and_oplists:
            for op in op_list:
                if op in rskips:
                    continue
                setup_fn(op)
                if most_recent_func is None:
                    raise AssertionError(
                        f"most_recent_func is None after setup for reverse op {op}"
                    )
                if most_recent_func != BUILTIN_TO_TENSOR_FN_MAP[op]:
                    BUILTIN_TO_TENSOR_RFN_MAP[op] = most_recent_func


class TypeVariable(VariableTracker):
    """A builtin ``type`` object such as ``dict`` or ``list``, mirroring
    PyType_Type: type_getattro, the type_getsets / type_members tables,
    __instancecheck__ / __subclasscheck__, nb_or, type_init and the identity
    hash.

    A subclass modeling one type (e.g. DictBuiltinVariable) sets `_fn` as a
    class attribute. BuiltinVariable wraps the types without a subclass yet
    and the builtin functions, stores the callable as `self.fn`, and overrides
    the slots a function needs.
    """

    _fn: Any = None
    _cpython_type = type

    def __init__(self, value: Any = None, **kwargs: Any) -> None:
        if value is not None and value is not self._fn:
            raise AssertionError(
                f"{type(self).__name__} value must be {self._fn}, got {value}"
            )
        super().__init__(**kwargs)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def as_proxy(self) -> Any:
        DTYPE = {bool: torch.bool, int: torch.int64, float: torch.float64}
        fn = self.as_python_constant()
        if fn in DTYPE:
            return DTYPE[fn]
        return super().as_proxy()

    # type_methods[] type___instancecheck__ / type___subclasscheck__
    def _type_instancecheck(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "__instancecheck__", len(args), 1, 1)
        fn = self.as_python_constant()
        return VariableTracker.build(tx, issubclass(args[0].python_type(), fn))

    def _type_subclasscheck(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "__subclasscheck__", len(args), 1, 1)
        cls = args[0].as_python_constant()
        try:
            result = issubclass(cls, self.as_python_constant())
        except TypeError as exc:
            raise_observed_exception(TypeError, tx, args=list(exc.args))
        return VariableTracker.build(tx, result)

    tp_methods = {
        "__instancecheck__": Method(_type_instancecheck),
        "__subclasscheck__": Method(_type_subclasscheck),
    }

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        fn = self.as_python_constant()
        if not args:
            raise_type_error(tx, f"{fn.__name__}.__new__(): not enough arguments")
        # Immutable builtin types have no tp_init work, so T.__new__(T, ...)
        # equals T(...). A subtype wraps that value. Mutable types override this.
        cls = args[0].as_python_constant()
        if cls is fn:
            return self.call_function(tx, args[1:], kwargs)
        # tp_new_wrapper: cls's nearest builtin base must use this tp_new.
        base = next(t for t in cls.__mro__ if not t.__flags__ & Py_TPFLAGS_HEAPTYPE)
        if base.__new__ is not fn.__new__:
            raise_type_error(
                tx,
                f"{fn.__name__}.__new__({cls.__name__}) is not safe, "
                f"use {base.__name__}.__new__()",
            )
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], args[1:], tx=tx
        )

    # type_as_number.nb_or = _Py_union_type_or, e.g. list | tuple
    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        try:
            other_val = other.as_python_constant()
        except NotImplementedError:
            return VariableTracker.build(tx, NotImplemented)
        return VariableTracker.build(
            tx, type.__or__(self.as_python_constant(), other_val)
        )

    # CPython classification (Objects/typeobject.c):
    #   __bases__ -> type_getsets[] type_get_bases (getset)
    #   __base__  -> type_members[] {T_OBJECT, offsetof(tp_base), Py_READONLY}
    #   __flags__ -> type_members[] {T_ULONG, offsetof(tp_flags), Py_READONLY}
    def _type_get_bases(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        source = self.source and AttrSource(self.source, "__bases__")
        items = [
            VariableTracker.build(tx, b, source and GetItemSource(source, i))
            for i, b in enumerate(self.as_python_constant().__bases__)
        ]
        return variables.TupleVariable(items, source=source)

    def _type_get_base(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        source = self.source and AttrSource(self.source, "__base__")
        return VariableTracker.build(tx, self.as_python_constant().__base__, source)

    def _type_get_flags(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        source = self.source and AttrSource(self.source, "__flags__")
        return VariableTracker.build(tx, self.as_python_constant().__flags__, source)

    # type_getsets[] type_get_mro (getset)
    def _type_get_mro(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        source = self.source and TypeMROSource(self.source)
        items = [
            VariableTracker.build(tx, cls, source and GetItemSource(source, i))
            for i, cls in enumerate(self.as_python_constant().__mro__)
        ]
        return variables.TupleVariable(items, source=source)

    # type_getsets[] type_dict (getset). Each read allocates a fresh mappingproxy
    # over the same tp_dict, so build the dict once and wrap it every time.
    def _type_get_dict(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        tp_dict = gc.get_referents(self.as_python_constant().__dict__)[0]
        tp_dict_source = self.source and TypeDictSource(self.source)
        tp_dict_vt = VariableTracker.build(tx, tp_dict, tp_dict_source)
        return variables.MappingProxyVariable(tp_dict_vt)

    tp_getset = {
        "__bases__": GetSet(_type_get_bases, unmodeled_setter),
        "__mro__": GetSet(_type_get_mro, unmodeled_setter),
        "__dict__": GetSet(_type_get_dict, unmodeled_setter),
    }
    tp_members = {
        "__base__": Member(_type_get_base, readonly_setter),
        "__flags__": Member(_type_get_flags, readonly_setter),
    }

    @classmethod
    def create_with_source(cls, value: Any, source: Source) -> "TypeVariable":
        install_guard(source.make_guard(GuardBuilder.BUILTIN_MATCH))
        return cls(source=source)

    def as_python_constant(self) -> Any:
        return self._fn

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # A builtin type is an instance of type, so its tp_init is type_init.
        return type_init(tx, args, kwargs)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # type_repr, e.g. "<class 'int'>"
        return VariableTracker.build(tx, type.__repr__(self.as_python_constant()))

    def reconstruct(self, codegen: "PyCodegen") -> None:
        fn = self.as_python_constant()
        if fn.__module__ != "builtins":
            raise AssertionError(f"Expected builtins module, got {fn.__module__}")
        if fn.__name__ in codegen.tx.f_globals:
            raise AssertionError("shadowed global")
        codegen.append_output(codegen.create_load_global(fn.__name__, add=True))

    def tp_getattro_impl(
        self: VariableTracker, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        fn = self.as_python_constant()
        source = self.source and AttrSource(self.source, name)
        if isinstance(self, variables.UserDefinedClassVariable):
            # An explicit type.__getattribute__ bypasses the metaclass's override.
            meta_attr = mro_lookup(type(fn), name)
            get = mro_lookup(type(meta_attr), "__get__")
            meta_source = self.source and TypeSource(self.source)
            descriptor_source = meta_source and mro_attr_source(
                tx, type(fn), meta_source, name, raw_metadata=True
            )
            descr_type = type(meta_attr)
            descr_cls_source = descriptor_source and TypeSource(descriptor_source)
            if descriptor_source and descr_cls_source:
                install_guard(descriptor_source.make_guard(GuardBuilder.TYPE_MATCH))
                if not type_is_immutable(descr_type):
                    for slot in ("__get__", "__set__", "__delete__"):
                        slot_source = mro_attr_source(
                            tx, descr_type, descr_cls_source, slot, raw_metadata=True
                        )
                        if slot_source:
                            check = functools.partial(
                                GuardBuilder.DICT_CONTAINS, key=slot
                            )
                            install_guard(slot_source.base.make_guard(check))
            if not is_data_descriptor(meta_attr):
                # A non-data or absent metaclass descriptor yields to the class MRO.
                cls_source = self.source and mro_attr_source(
                    tx, fn, self.source, name, raw_metadata=True
                )
                class_attr = self.resolve_class_mro_attr(tx, name, cls_source)
                if class_attr is not None:
                    return class_attr
            is_property = issubclass(descr_type, property)
            if is_property or type(get) is types.FunctionType:
                metacls = VariableTracker.build(tx, type(fn), meta_source)
                get_source = descr_cls_source and mro_attr_source(
                    tx, descr_type, descr_cls_source, "__get__", raw_metadata=True
                )
                if is_property and get is property.__get__:
                    if get_source and not type_is_immutable(descr_type):
                        install_guard(
                            get_source.make_guard(GuardBuilder.FUNCTION_MATCH)
                        )
                    prop = variables.PropertyVariable.create(
                        typing.cast(property, meta_attr), descriptor_source
                    )
                    return prop.tp_descr_get_impl(tx, self, metacls)
                descriptor = VariableTracker.build(tx, meta_attr, descriptor_source)
                return VariableTracker.build(tx, get, get_source).call_function(
                    tx, [descriptor, self, metacls], {}
                )
            if (
                name in UserDefinedClassVariable.tp_getset
                and meta_attr is type.__dict__[name]
            ):
                # Both the read and its guard must bypass the metaclass's __getattribute__.
                if tx.output.side_effects.has_pending_mutation_of_attr(self, name):
                    return tx.output.side_effects.load_attr(self, name)
                source = self.source and GenericAttrSource(self.source, name)
                return VariableTracker.build(tx, meta_attr.__get__(fn), source)
        try:
            if isinstance(self, variables.UserDefinedClassVariable):
                attr = type.__getattribute__(fn, name)
            else:
                attr = getattr(fn, name)
        except AttributeError as e:
            raise_observed_exception(AttributeError, tx, args=list(e.args))
        if is_torch_class(fn):
            # Torch types keep their trace-rule path through GetAttrVariable.
            return variables.GetAttrVariable(
                self, name, py_type=type(attr), source=source
            )
        # CPython type_getattro: a metatype data descriptor wins, then the type's
        # own MRO with __get__(None, T), then a metatype descriptor with
        # __get__(T, type(T)). tp_getset / tp_members model the metatype data
        # descriptors (type_getsets / type_members); the rest are literals.
        getset = self.lookup_tp_getset_member(name)
        if getset is not None:
            result = getset.getter(self, tx)
            if result is not None:
                return result
        meta_attr = mro_lookup(type(fn), name)
        if is_data_descriptor(meta_attr):
            if ConstantVariable.is_literal(attr):
                return VariableTracker.build(tx, attr, source)
            return variables.GetAttrVariable(
                self, name, py_type=type(attr), source=source
            )
        cls_attr = mro_lookup(fn, name)
        if isinstance(cls_attr, staticmethod):
            # A builtin staticmethod, e.g. str.maketrans, is modeled by tp_methods
            if self.lookup_tp_method(name):
                return variables.GetAttrVariable(
                    self, name, py_type=type(attr), source=source
                )
            # staticmethod.__get__ returns the wrapped C function
            return VariableTracker.build(tx, attr, source)
        if cls_attr is not NO_SUCH_SUBOBJ:
            result = _resolve_descriptor_get(tx, cls_attr, None, self, source, name)
        else:
            metacls_source = self.source and TypeSource(self.source)
            metacls = VariableTracker.build(tx, type(fn), metacls_source)
            result = _resolve_descriptor_get(tx, meta_attr, self, metacls, source, name)
        return result or VariableTracker.build(tx, attr, source)

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        return VariableTracker.build(tx, hasattr(self.as_python_constant(), name))  # type: ignore[return-value]

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # PyType_Type inherits object's identity hash. The base hash_impl needs a
        # source to find it and fakes one (id(self)) otherwise, so a sourceless
        # type(x) would not match the same type used as a dict key.
        return hash(self.as_python_constant()), False

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        return python_constant_richcompare_impl(self, tx, other, op)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        cls = self.as_python_constant()
        if name == "__init__" and args and isinstance(cls, type):
            # `cls.__init__(obj, ...)` is an unbound slot wrapper call: obj is
            # the receiver and cls's own __init__ applies to it.
            obj, rest = args[0], args[1:]
            if cls.__init__ is object.__init__:
                return VariableTracker.tp_init_impl(obj, tx, rest, kwargs)
            if not issubclass(obj.python_type(), cls):
                raise_type_error(
                    tx,
                    f"descriptor '__init__' requires a '{cls.__name__}' object "
                    f"but received a '{obj.python_type_name()}'",
                )
            if cls.__init__ is type.__init__:
                return type_init(tx, rest, kwargs)
            if obj.python_type() is cls:
                return obj.tp_init_impl(tx, rest, kwargs)
            unimplemented(
                gb_type="__init__ called through a builtin class",
                context=f"{cls.__name__}.__init__ on {obj}",
                explanation=f"Dynamo does not support {cls.__name__}.__init__ on an "
                f"instance of the subclass {obj.python_type_name()}.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        if name == "__str__" and len(args) == 1 and not kwargs:
            arg = args[0]
            if self.as_python_constant() is object:
                return generic_repr(tx, arg)
            if self.as_python_constant() is type:
                if isinstance(arg, variables.UserDefinedClassVariable):
                    return VariableTracker.build(tx, type.__str__(arg.value))
                if arg.is_python_constant() and isinstance(
                    arg.as_python_constant(), type
                ):
                    return VariableTracker.build(
                        tx, type.__str__(arg.as_python_constant())
                    )
            return generic_str(tx, arg)
        if name == "__repr__" and len(args) == 1 and not kwargs:
            arg = args[0]
            if self.as_python_constant() is object and isinstance(
                arg, variables.UserDefinedObjectVariable
            ):
                return VariableTracker.build(tx, object.__repr__(arg.value))
            if self.as_python_constant() is type:
                if isinstance(arg, variables.UserDefinedClassVariable):
                    return VariableTracker.build(tx, type.__repr__(arg.value))
                if arg.is_python_constant() and isinstance(
                    arg.as_python_constant(), type
                ):
                    return VariableTracker.build(
                        tx, type.__repr__(arg.as_python_constant())
                    )
            return generic_repr(tx, arg)
        return super().call_method(tx, name, args, kwargs)


# Instances of these types cannot carry per-instance attributes, so whether an
# attribute based __instancecheck__ (a runtime_checkable Protocol with data
# members) matches is fixed by the type alone. Dynamo often has no wrapped object
# for them -- a symbolic scalar, a container built while tracing -- and can then
# answer with a representative value, but only for the hooks below, which do not
# read the value. Exact types only: a subclass may add a __dict__ or a
# __getattr__, and classes themselves always have one.
_VALUE_INDEPENDENT_TYPES = frozenset(
    {
        int,
        float,
        bool,
        complex,
        str,
        bytes,
        bytearray,
        list,
        tuple,
        dict,
        set,
        frozenset,
        type(None),
    }
)

# __instancecheck__ hooks that provably do not read the instance value: the
# Protocol hook looks only at attribute presence, and the typing alias hook
# forwards to __subclasscheck__(type(obj)). Only these may be answered from the
# type alone; an arbitrary hook may read the value itself. Looked up defensively
# because they are private: a future typing change must not turn importing
# dynamo into an AttributeError.
_VALUE_INDEPENDENT_INSTANCECHECKS = frozenset(
    hook
    for hook in (
        getattr(getattr(typing, name, None), "__instancecheck__", None)
        for name in ("_ProtocolMeta", "_BaseGenericAlias")
    )
    if hook is not None
)


def _uses_custom_classinfo_check(
    type_info: Any,
    *,
    use_instancecheck: bool = True,
    use_subclasscheck: bool = True,
) -> bool:
    if isinstance(type_info, tuple):
        return any(_uses_custom_classinfo_check(item) for item in type_info)
    if isinstance(type_info, types.UnionType):
        return any(
            _uses_custom_classinfo_check(item) for item in typing.get_args(type_info)
        )
    if typing.get_origin(type_info) is typing.Union:
        typing_union_uses_instancecheck = sys.version_info >= (3, 12)
        return any(
            _uses_custom_classinfo_check(
                item,
                use_instancecheck=typing_union_uses_instancecheck,
                use_subclasscheck=True,
            )
            for item in typing.get_args(type_info)
        )
    if isinstance(type_info, type):
        if type_info in tensortype_to_dtype:
            return False

        type_info_meta = type(type_info)
        instancecheck = getattr(type_info_meta, "__instancecheck__", None)
        subclasscheck = getattr(type_info_meta, "__subclasscheck__", None)
        if (
            instancecheck is type.__instancecheck__
            and subclasscheck is type.__subclasscheck__
        ):
            return False

        if issubclass(type_info, torch.Tensor) and (
            type_info_meta.__module__,
            type_info_meta.__qualname__,
        ) in {
            ("torch.nn.parameter", "_ParameterMeta"),
            ("torch.nn.parameter", "_BufferMeta"),
            ("torch.distributed.fsdp._flat_param", "_FlatParameterMeta"),
        }:
            return False

        return (
            use_instancecheck
            and instancecheck is not type.__instancecheck__
            and instancecheck is not abc.ABCMeta.__instancecheck__
        ) or (
            use_subclasscheck
            and subclasscheck is not type.__subclasscheck__
            and subclasscheck is not abc.ABCMeta.__subclasscheck__
        )
    return False


_STR_SLOTS = ("__str__", "__repr__")
_STRUCT_TIME_TYPE = type(time.gmtime(0))
_FORMAT_BASES = {id(b.__format__): b for b in (int, float, str, object, datetime.date)}
_FORMAT_SLOTS = ("__format__", *_STR_SLOTS)
_FORMAT_ATOM_IDS = {id(t) for t in (str, int, float, bool, torch.Tensor, torch.Size)}


class BuiltinVariable(TypeVariable):
    """
    A VariableTracker that represents a built-in value (functions and operators).
    A lot of the code here assumes it will be a function object.

    The BuiltinVariable class wraps Python built-in functions (like len, isinstance, etc.)
    and operators (like +, -, *, etc.) to enable symbolic execution during tracing. This allows
    Dynamo to properly handle these operations when converting Python code to FX graphs while
    maintaining correct semantics and enabling optimizations.
    """

    _SENTINEL = object()
    _nonvar_fields = {
        "fn",
        *VariableTracker._nonvar_fields,
    }

    @classmethod
    def create_with_source(cls, value: Any, source: Source) -> "BuiltinVariable":
        install_guard(source.make_guard(GuardBuilder.BUILTIN_MATCH))
        return cls(value, source=source)

    @staticmethod
    @functools.cache
    def _constant_fold_functions() -> set[Callable[..., Any]]:
        fns: set[Callable[..., Any]] = {
            abs,
            all,
            any,
            ascii,
            bin,
            bool,
            callable,
            chr,
            complex,
            divmod,
            float,
            format,
            getattr,
            hex,
            int,
            len,
            max,
            min,
            oct,
            ord,
            pow,
            repr,
            round,
            str,
            sum,
            type,
            operator.abs,
            operator.pos,
            operator.neg,
            operator.not_,
            operator.truth,
            operator.invert,
            operator.pow,
            operator.mul,
            operator.matmul,
            operator.floordiv,
            operator.truediv,
            operator.mod,
            operator.add,
            operator.sub,
            operator.getitem,
            operator.length_hint,
            operator.lshift,
            operator.rshift,
            operator.and_,
            operator.or_,
            operator.xor,
            operator.ipow,
            operator.imul,
            operator.imatmul,
            operator.ifloordiv,
            operator.itruediv,
            operator.imod,
            operator.iadd,
            operator.isub,
            operator.ilshift,
            operator.irshift,
            operator.iand,
            operator.ixor,
            operator.ior,
            operator.index,
        }
        from .tensor import supported_comparison_ops

        fns.update(supported_comparison_ops.values())
        fns.update(x for x in math.__dict__.values() if isinstance(x, type(math.sqrt)))
        return fns

    def can_constant_fold_through(self) -> bool:
        return self.fn in self._constant_fold_functions()

    @staticmethod
    @functools.cache
    def _fx_graph_functions() -> set[Callable[..., Any]]:
        fns = {
            operator.abs,
            operator.pos,
            operator.neg,
            operator.not_,
            operator.invert,
            operator.pow,
            operator.mul,
            operator.matmul,
            operator.floordiv,
            operator.truediv,
            operator.mod,
            operator.add,
            operator.lt,
            operator.gt,
            operator.ge,
            operator.le,
            operator.ne,
            operator.eq,
            operator.sub,
            operator.length_hint,
            operator.lshift,
            operator.rshift,
            operator.and_,
            operator.or_,
            operator.xor,
            operator.ipow,
            operator.imul,
            operator.imatmul,
            operator.ifloordiv,
            operator.itruediv,
            operator.getitem,
            operator.imod,
            operator.iadd,
            operator.isub,
            operator.ilshift,
            operator.irshift,
            operator.iand,
            operator.ixor,
            operator.ior,
        }
        return fns  # type: ignore[return-value]

    @staticmethod
    @functools.cache
    def _binops() -> dict[
        Callable[..., object], tuple[list[str], Callable[..., object]]
    ]:
        # function -> ([forward name, reverse name, in-place name], in-place op)
        fns: dict[Callable[..., object], tuple[list[str], Callable[..., object]]] = {
            # NB: The follow binary operators are not supported for now, since the
            # corresponding magic methods aren't defined on SymInt / SymFloat:
            # operator.matmul
            # divmod
            # operator.and_
            # operator.or_
        }
        return fns

    @staticmethod
    @functools.cache
    def _binop_handlers() -> dict[
        Callable[..., object],
        list[
            tuple[
                tuple[
                    type[VariableTracker],
                    _TrackersType,
                ],
                _HandlerCallback,
            ]
        ],
    ]:
        # Multiple dispatch mechanism defining custom binop behavior for certain type
        # combinations. Handlers are attempted in order, and will be used if the type checks
        # match. They are expected to have the signature:
        # fn(tx, arg0: VariableTracker, arg1: VariableTracker) -> VariableTracker
        from .builder import SourcelessBuilder
        from .functions import BaseUserFunctionVariable
        from .nn_module import NNModuleVariable
        from .tensor import supported_const_comparison_ops
        from .torch import BaseTorchVariable

        # Override table contains: op_fn -> [list of handlers]
        op_handlers: dict[Any, list[Any]] = {}
        for (
            op,
            (magic_method_names, in_place_op),
        ) in BuiltinVariable._binops().items():
            op_handlers[op] = []
            op_handlers[in_place_op] = []

            forward_name, reverse_name, inplace_name = magic_method_names

            # User-defined args (highest precedence)
            def user_defined_handler(
                tx: "InstructionTranslatorBase",
                a: VariableTracker,
                b: VariableTracker,
                *,
                forward_name: str = forward_name,
                reverse_name: str = reverse_name,
            ) -> VariableTracker:
                # Manually handle reversing logic if needed (e.g. call __radd__)

                # TODO: If we expand this to handle tensor args, we need to manually
                # handle cases like this:
                #
                # class A(int):
                #     def __radd__(self, other):
                #         print("woof")
                # torch.randn(3) + A(3)
                #
                # In this example, A.__radd__() is not called -> nothing is printed, because
                # Tensor.__add__ only does a subtype test against int, ignoring the subclass.
                # To be fully correct, we should not call A.__radd__() here, and there may be
                # other cases to reason about and add exceptions for.
                if isinstance(a, UserDefinedVariable):
                    return a.call_method(tx, forward_name, [b], {})
                else:
                    return b.call_method(tx, reverse_name, [a], {})

            op_handlers[op].append(
                ((UserDefinedVariable, VariableTracker), user_defined_handler)
            )
            op_handlers[op].append(
                ((VariableTracker, UserDefinedVariable), user_defined_handler)
            )

            def user_defined_inplace_handler(
                tx: "InstructionTranslatorBase",
                a: VariableTracker,
                b: VariableTracker,
                *,
                forward_name: str = inplace_name,
            ) -> VariableTracker:
                return a.call_method(tx, forward_name, [b], {})

            op_handlers[in_place_op].append(
                ((UserDefinedVariable, VariableTracker), user_defined_inplace_handler)
            )
            op_handlers[in_place_op].append(
                ((VariableTracker, UserDefinedVariable), user_defined_inplace_handler)
            )

            # Dynamic shape args
            def dynamic_handler(
                tx: "InstructionTranslatorBase",
                a: VariableTracker,
                b: VariableTracker,
                *,
                fn: Callable[..., Any] = op,
            ) -> VariableTracker:
                from .builder import wrap_fx_proxy

                return wrap_fx_proxy(
                    tx,
                    tx.output.create_proxy(
                        "call_function", fn, *proxy_args_kwargs([a, b], {})
                    ),
                )

            op_handlers[op].append(
                ((SymNodeVariable, VariableTracker), dynamic_handler)
            )
            op_handlers[op].append(
                ((VariableTracker, SymNodeVariable), dynamic_handler)
            )

            # NB: Prefer out-of-place op when calling in-place op to generate valid graph
            op_handlers[in_place_op].append(
                ((SymNodeVariable, VariableTracker), dynamic_handler)
            )
            op_handlers[in_place_op].append(
                ((VariableTracker, SymNodeVariable), dynamic_handler)
            )

        # Special cases - lower precedence but still prefer these over constant folding

        def create_cmp_op_handlers(
            op: Callable[..., Any],
        ) -> list[tuple[tuple[_TrackersType, _TrackersType], _HandlerCallback]]:
            def compare_by_value(
                tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
            ) -> VariableTracker:
                try:
                    return VariableTracker.build(tx, op(a.value, b.value))  # type: ignore[attr-defined]
                except TypeError as exc:
                    raise_observed_exception(
                        type(exc),
                        tx,
                        args=list(exc.args),
                    )

            result: list[
                tuple[
                    tuple[
                        _TrackersType,
                        _TrackersType,
                    ],
                    _HandlerCallback,
                ]
            ] = [((ConstantVariable, ConstantVariable), compare_by_value)]

            if op in _OPERATOR_TO_DUNDER:
                # For constants, speedup the comparison instead of going
                # through generic_richcompare. Removing this line causes
                # major regression for pr time benchmark - add_loop_eager.
                result = [
                    ((ConstantVariable, ConstantVariable), compare_by_value),
                ]

                op_var = SourcelessBuilder.create_internal_builtin(op)
                # Special handling of SymNode variable
                result.extend(
                    [
                        (
                            (SymNodeVariable, VariableTracker),
                            op_var._comparison_with_symnode,
                        ),
                        (
                            (VariableTracker, SymNodeVariable),
                            op_var._comparison_with_symnode,
                        ),
                    ]
                )

                # COMPARE_OP (a == b) dispatches through generic_richcompare,
                # which implements do_richcompare via tp_richcompare_impl slots.
                # See object_protocol.py for details.
                dunder = _OPERATOR_TO_DUNDER[op]

                def handler(
                    tx: "InstructionTranslatorBase",
                    a: VariableTracker,
                    b: VariableTracker,
                ) -> VariableTracker:
                    return generic_richcompare(tx, a, b, dunder)

                result.append(((VariableTracker, VariableTracker), handler))
                return result

            result = [((ConstantVariable, ConstantVariable), compare_by_value)]

            if op in supported_const_comparison_ops.values() and op.__name__.startswith(
                "is_"
            ):
                # Tensor is None, List is not None, etc
                none_result = op(object(), None)

                def never(
                    tx: "InstructionTranslatorBase",
                    a: VariableTracker,
                    b: VariableTracker,
                ) -> VariableTracker:
                    return VariableTracker.build(tx, none_result)

                obj_op_none = never
                none_op_obj = never

                types_that_are_never_none = (
                    TensorVariable,
                    SymNodeVariable,
                    NNModuleVariable,
                    BaseListVariable,
                    UserDefinedVariable,
                    BaseUserFunctionVariable,
                    ConstDictVariable,
                    BaseTorchVariable,
                )
                result.extend(
                    [
                        (
                            (types_that_are_never_none, ConstantVariable),
                            obj_op_none,
                        ),
                        (
                            (ConstantVariable, types_that_are_never_none),
                            none_op_obj,
                        ),
                    ]
                )

                op_var = SourcelessBuilder.create_internal_builtin(op)
                result.extend(
                    [
                        (
                            (TensorVariable, VariableTracker),
                            op_var._comparison_with_tensor,
                        ),
                        (
                            (VariableTracker, TensorVariable),
                            op_var._comparison_with_tensor,
                        ),
                        (
                            (SymNodeVariable, VariableTracker),
                            op_var._comparison_with_symnode,
                        ),
                        (
                            (VariableTracker, SymNodeVariable),
                            op_var._comparison_with_symnode,
                        ),
                    ]
                )

                def handle_is(
                    tx: "InstructionTranslatorBase",
                    left: VariableTracker,
                    right: VariableTracker,
                ) -> VariableTracker | None:
                    result = vt_identity_compare(left, right)
                    if result is None:
                        return None
                    is_same = result.as_python_constant()
                    return VariableTracker.build(
                        tx, is_same if op.__name__ == "is_" else not is_same
                    )

                result.append(((VariableTracker, VariableTracker), handle_is))  # type: ignore[arg-type]

            return result

        for op in supported_comparison_ops.values():
            if not callable(op):
                raise AssertionError(f"comparison op {op} is not callable")
            if op in op_handlers:
                raise AssertionError(f"duplicate handler for op {op}")
            op_handlers[op] = create_cmp_op_handlers(op)

        return op_handlers

    @staticmethod
    def _find_binop_handler(
        op: Callable[..., Any], a_type: type[VariableTracker], b_type: type
    ) -> list[_HandlerCallback] | None:
        handlers = BuiltinVariable._binop_handlers().get(op)
        if handlers is None:
            return None

        matches = []
        for (type1, type2), handler in handlers:
            if issubclass(a_type, type1) and issubclass(b_type, type2):
                matches.append(handler)
        return matches

    def can_insert_in_graph(self) -> bool:
        return self.fn in self._fx_graph_functions()

    # Builtins that have been promoted to their own VT classes. Creating a
    # BuiltinVariable for these is a bug; use the specialized class instead.
    MUST_USE_SPECIALIZED: frozenset[Any] = frozenset(
        {dict, getattr, hasattr, iter, list, setattr}
    )

    def __init__(self, fn: Any, **kwargs: Any) -> None:
        if type(self) is BuiltinVariable and fn in self.MUST_USE_SPECIALIZED:
            raise AssertionError(
                f"Use the specialized VT class for {fn!r}, not BuiltinVariable. "
                f"E.g. DictBuiltinVariable for dict."
            )
        super().__init__(**kwargs)
        self.fn = fn

    # Builtin functions (builtin_function_or_method) are wrapped here too. The
    # slots below take the function path for one and defer to TypeVariable
    # for a type.
    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if isinstance(self.fn, type):
            return super().tp_getattro_impl(tx, name)
        # PyObject_GenericGetAttr on a builtin function: meth_getsets and
        # meth_members (__name__, __doc__, __module__, ...) are literals.
        source = self.source and AttrSource(self.source, name)
        try:
            attr = getattr(self.fn, name)
        except AttributeError as e:
            raise_observed_exception(AttributeError, tx, args=list(e.args))
        if ConstantVariable.is_literal(attr):
            return VariableTracker.build(tx, attr, source)
        return variables.GetAttrVariable(self, name, py_type=type(attr), source=source)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if isinstance(self.fn, type):
            return super().tp_init_impl(tx, args, kwargs)
        return VariableTracker.tp_init_impl(self, tx, args, kwargs)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # meth_repr for a function, type_repr for a type: both a fixed string.
        return VariableTracker.build(tx, repr(self.fn))

    def __repr__(self) -> str:
        if self.fn is None:
            name = "None"
        else:
            name = self.fn.__name__

        return f"{self.__class__.__name__}({name})"

    def as_python_constant(self) -> Any:
        return self.fn

    def get_real_python_backed_value(self) -> Any:
        return self.fn

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if isinstance(self.fn, type):
            return super().nb_or_impl(tx, other, reverse)
        return VariableTracker.build(tx, NotImplemented)

    def constant_args(self, *args: VariableTracker, **kwargs: VariableTracker) -> bool:
        return check_constant_args(args, kwargs)

    def tensor_args(self, *args: VariableTracker) -> bool:
        any_tensor = False
        for arg in args:
            if isinstance(arg, variables.GetAttrVariable):
                return False
            any_tensor = any_tensor or arg.is_tensor()
        return any_tensor

    def tensor_args_type(self, arg_types: list[type]) -> bool:
        any_tensor = False
        for arg_type in arg_types:
            if issubclass(arg_type, variables.GetAttrVariable):
                return False
            any_tensor = any_tensor or issubclass(arg_type, variables.TensorVariable)
        return any_tensor

    def python_and_tensor_constant_only(
        self, *args: VariableTracker, **kwargs: VariableTracker
    ) -> bool:
        tensor_args = []
        non_tensor_args = []
        for i in itertools.chain(args, kwargs.values()):
            if i.is_tensor():
                tensor_args.append(i)
            else:
                non_tensor_args.append(i)
        return all(
            is_constant_source(t.source) if t.source is not None else False
            for t in tensor_args
        ) and self.constant_args(*non_tensor_args)

    @staticmethod
    def unwrap_unspec_args_kwargs(
        args: list[VariableTracker], kwargs: dict[str, VariableTracker]
    ) -> tuple[list[Any], dict[str, Any]]:
        return [x.as_python_constant() for x in args], {
            k: v.as_python_constant() for k, v in kwargs.items()
        }

    def has_constant_handler(
        self, args: list[VariableTracker], kwargs: dict[str, VariableTracker]
    ) -> bool:
        return self.can_constant_fold_through() and check_unspec_or_constant_args(
            args, kwargs
        )

    @staticmethod
    def _make_handler(
        fn: Callable[..., Any], arg_types: list[type], has_kwargs: bool
    ) -> Callable[
        [
            "InstructionTranslatorBase",
            list[VariableTracker],
            dict[str, VariableTracker],
        ],
        VariableTracker | None,
    ]:
        from .builder import SourcelessBuilder
        from .lazy import (
            ComputedLazyConstantVariable,
            LazyConstantVariable,
            LazyVariableTracker,
        )

        obj = SourcelessBuilder.create_internal_builtin(fn)
        handlers: list[_HandlerCallback] = []

        lazy_constant_types = (LazyConstantVariable, ComputedLazyConstantVariable)
        lazy_types = [t for t in arg_types if issubclass(t, LazyVariableTracker)]
        if lazy_types:
            if not all(issubclass(t, lazy_constant_types) for t in lazy_types):
                # Realize non-constant lazy args and re-dispatch.  Any
                # lazy constant args are kept and handled on the
                # second dispatch through the branch below.
                return lambda tx, args, kwargs: obj.call_function(
                    tx,
                    [
                        a.realize()
                        if isinstance(a, LazyVariableTracker)
                        and not isinstance(a, lazy_constant_types)
                        else a
                        for a in args
                    ],
                    kwargs,
                )

            # Only lazy constant types.  Install type guards
            # and resolve the dispatch type.  If the resolved type is
            # ConstantVariable (the common case), delegate to a handler
            # built for ConstantVariable.  Otherwise (e.g. specialize_int=
            # False turned the int into a SymNodeVariable), realize and
            # re-dispatch so the correct handler is used.
            inner_handler = BuiltinVariable._make_handler(
                fn,
                [
                    ConstantVariable if issubclass(t, lazy_constant_types) else t
                    for t in arg_types
                ],
                has_kwargs,
            )

            def lazy_constant_handler(
                tx: "InstructionTranslatorBase",
                args: list[VariableTracker],
                kwargs: dict[str, VariableTracker],
            ) -> VariableTracker | None:
                if not kwargs:
                    result = _try_computed_lazy_constant(fn, args)
                    if result is not None:
                        return result
                for a in args:
                    if isinstance(a, lazy_constant_types):
                        if a.get_handler_type_for_dispatch() is not ConstantVariable:
                            return obj.call_function(
                                tx,
                                [
                                    v.realize()
                                    if isinstance(v, lazy_constant_types)
                                    else v
                                    for v in args
                                ],
                                kwargs,
                            )
                return inner_handler(tx, args, kwargs)

            return lazy_constant_handler

        if inspect.isclass(fn) and (
            issubclass(fn, BaseException)
            # GeneratorExit doesn't inherit from Exception
            # >>> issubclass(GeneratorExit, Exception)
            # False
            or fn is GeneratorExit
        ):

            def create_exception_class_object(
                tx: "InstructionTranslatorBase",
                args: list[VariableTracker],
                kwargs: dict[str, VariableTracker],
            ) -> VariableTracker:
                from ..trace_rules import is_builtin_callable

                # Preserve keyword-aware initializers and exception-group __new__ validation.
                if is_builtin_callable(fn) and not issubclass(
                    fn, (ImportError, AttributeError, NameError, BaseExceptionGroup)
                ):
                    no_keywords(tx, fn.__name__, kwargs)
                return variables.ExceptionVariable.create(fn, args, kwargs)

            return create_exception_class_object

        if obj.can_insert_in_graph() and not (
            fn is operator.getitem
            and (
                len(arg_types) != 2
                or not issubclass(arg_types[0], variables.TensorVariable)
            )
        ):
            if obj.tensor_args_type(arg_types):
                return obj._handle_insert_op_in_graph
            elif has_kwargs:
                # need runtime check for kwargs
                handlers.append(obj._handle_insert_op_in_graph)

        # Handle binary ops (e.g. __add__ / __radd__, __iadd__, etc.)
        # NB: Tensor args are handled above and not here
        if len(arg_types) == 2 and not has_kwargs:
            # Try to find a handler for the arg types; otherwise, fall through to constant handler
            binop_handlers = BuiltinVariable._find_binop_handler(fn, *arg_types)
            if not binop_handlers:
                pass
            elif len(binop_handlers) == 1:
                (binop_handler,) = binop_handlers
                handlers.append(lambda tx, args, _: binop_handler(tx, *args))
            else:

                def call_binop_handlers(
                    tx: "InstructionTranslatorBase", args: Any, _: Any
                ) -> Any:
                    # pyrefly: ignore [not-iterable]
                    for fn in binop_handlers:
                        rv = fn(tx, *args)
                        if rv:
                            return rv
                    return None

                handlers.append(call_binop_handlers)

        self_handler = getattr(obj, f"call_{fn.__name__}", None)
        if self_handler:

            def call_self_handler(
                tx: "InstructionTranslatorBase",
                args: list[VariableTracker],
                kwargs: dict[str, VariableTracker],
            ) -> VariableTracker | None:
                try:
                    # pyrefly: ignore [not-callable]
                    return self_handler(tx, *args, **kwargs)
                except TypeError:
                    # Check if binding is bad. inspect signature bind is expensive.
                    # So check only when handler call fails.
                    try:
                        # pyrefly: ignore [bad-argument-type]
                        inspect.signature(self_handler).bind(tx, *args, **kwargs)
                    except TypeError as e:
                        has_constant_handler = obj.has_constant_handler(args, kwargs)
                        if not has_constant_handler:
                            log.warning(
                                "incorrect arg count %s %s and no constant handler",
                                self_handler,
                                e,
                            )
                            raise_args_mismatch(
                                tx,
                                fn.__name__,
                                expect=str(inspect.signature(self_handler)),
                                actual=f"{args} {kwargs}",
                            )
                    else:
                        raise
                except Unsupported as exc:
                    if fn in (format, str.format):
                        raise  # Folding could run a formatting callback outside the tracer.
                    has_constant_handler = obj.has_constant_handler(args, kwargs)
                    if not has_constant_handler:
                        raise
                    # Actually, we will handle this just fine
                    exc.remove_from_stats()
                return None

            handlers.append(call_self_handler)

        if obj.can_constant_fold_through():
            if (
                all(issubclass(x, ConstantVariable) for x in arg_types)
                and not has_kwargs
            ):

                def constant_fold_handler(
                    tx: "InstructionTranslatorBase",
                    args: list[VariableTracker],
                    kwargs: dict[str, VariableTracker],
                ) -> VariableTracker | None:
                    # fast path
                    try:
                        res = fn(
                            *[x.as_python_constant() for x in args],
                        )
                    except Exception as exc:
                        raise_observed_exception(
                            type(exc),
                            tx,
                            args=list(exc.args),
                        )
                    except AsPythonConstantNotImplementedError as exc:
                        unimplemented(
                            gb_type="constant fold exception",
                            context=f"attempted to run function {fn} with arguments {args}",
                            explanation="Encountered exception when attempting to constant fold.",
                            hints=[*graph_break_hints.DYNAMO_BUG],
                            from_exc=exc,
                        )
                    return VariableTracker.build(tx, res)

            else:

                def constant_fold_handler(
                    tx: "InstructionTranslatorBase",
                    args: list[VariableTracker],
                    kwargs: dict[str, VariableTracker],
                ) -> VariableTracker | None:
                    # Reconstructed constants cannot establish identity in a reusable region.
                    if fn in (operator.is_, operator.is_not):
                        if tx.output.current_tracer.in_nested_compile_region:
                            return None
                    if check_unspec_or_constant_args(args, kwargs):
                        try:
                            res = fn(
                                *[x.as_python_constant() for x in args],
                                **{
                                    k: v.as_python_constant() for k, v in kwargs.items()
                                },
                            )
                        except AsPythonConstantNotImplementedError as exc:
                            unimplemented(
                                gb_type="constant fold exception",
                                context=f"attempted to run function {fn} with arguments {args}",
                                explanation="Encountered exception when attempting to constant fold.",
                                hints=[*graph_break_hints.DYNAMO_BUG],
                                from_exc=exc,
                            )
                        except Exception as exc:
                            raise_observed_exception(
                                type(exc),
                                tx,
                                args=list(exc.args),
                            )
                        return VariableTracker.build(tx, res)
                    return None

            handlers.append(constant_fold_handler)

        def call_unimplemented(args: list[VariableTracker]) -> None:
            real_arg_types = [arg.python_type_name() for arg in args]
            unimplemented(
                gb_type="Failed to trace builtin operator",
                context=f"builtin {fn.__name__} {arg_types} {has_kwargs}",
                explanation=f"Dynamo does not know how to trace builtin operator `{fn.__name__}` "
                f"with argument types {real_arg_types} (has_kwargs {has_kwargs})",
                hints=[
                    f"Avoid calling builtin `{fn.__name__}` with argument types {real_arg_types}. "
                    f"Consider using an equivalent alternative function/method to `{fn.__name__}`.",
                    "If you are attempting to call a logging function (e.g. `print`), "
                    "you can try adding it to `torch._dynamo.config.reorderable_logging_functions`.",
                    "Please report an issue to PyTorch.",
                ],
            )

        if len(handlers) == 0:
            return lambda tx, args, kwargs: call_unimplemented(args)
        elif len(handlers) == 1:
            (handler,) = handlers

            def builtin_dispatch(
                tx: "InstructionTranslatorBase",
                args: list[VariableTracker],
                kwargs: dict[str, VariableTracker],
            ) -> VariableTracker | None:
                rv = handler(tx, args, kwargs)
                if rv:
                    return rv
                call_unimplemented(args)
                return rv

        else:

            def builtin_dispatch(
                tx: "InstructionTranslatorBase",
                args: list[VariableTracker],
                kwargs: dict[str, VariableTracker],
            ) -> VariableTracker | None:
                rv = None
                for fn in handlers:
                    rv = fn(tx, args, kwargs)
                    if rv:
                        return rv
                call_unimplemented(args)
                return rv

        return builtin_dispatch

    @staticmethod
    def _constant_eval_numeric_expr(node: ast.AST) -> bool:
        allowed_nodes = (
            ast.Expression,
            ast.Constant,
            ast.UnaryOp,
            ast.BinOp,
            ast.UAdd,
            ast.USub,
            ast.Invert,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.FloorDiv,
            ast.Mod,
            ast.BitOr,
            ast.BitXor,
            ast.BitAnd,
        )
        return all(
            isinstance(child, allowed_nodes)
            and (
                not isinstance(child, ast.Constant)
                or isinstance(child.value, (bool, int, float, complex))
            )
            for child in ast.walk(node)
        )

    @staticmethod
    def _constant_eval_result(
        tx: "InstructionTranslatorBase", tree: ast.Expression, filename: str
    ) -> VariableTracker | None:
        if any(isinstance(child, ast.Call) for child in ast.walk(tree)):
            return None
        ast.fix_missing_locations(tree)
        try:
            result = ast.literal_eval(tree)
        except ValueError:
            if not BuiltinVariable._constant_eval_numeric_expr(tree):
                return None
            try:
                result = eval(
                    compile(tree, filename, "eval"),
                    {"__builtins__": {}},
                    {},
                )
            except Exception as exc:
                raise_observed_exception(type(exc), tx, args=list(exc.args))
        return VariableTracker.build(tx, result)

    def call_eval(
        self,
        tx: "InstructionTranslatorBase",
        source: VariableTracker,
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker | None:
        if args or kwargs:
            return None
        if not source.is_python_constant():
            return None
        source_str = source.as_python_constant()
        if not isinstance(source_str, str):
            return None

        try:
            tree = ast.parse(source_str.strip(), mode="eval")
        except SyntaxError as exc:
            raise_observed_exception(SyntaxError, tx, args=[exc.msg])

        return self._constant_eval_result(tx, tree, "<torch._dynamo.eval>")

    def call_vars(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        no_keywords(tx, "vars", kwargs)
        check_positional(tx, "vars", len(args), 0, 1)
        if len(args) == 0:
            return self._call_frame_locals_snapshot(tx)
        # vars(obj) is obj.__dict__ if __dict__ is present else TypeError
        try:
            return args[0].tp_getattro_impl(tx, "__dict__")
        except ObservedAttributeError:
            raise_observed_exception(TypeError, tx)

    def call_locals(
        self, tx: "InstructionTranslatorBase", *args: VariableTracker
    ) -> VariableTracker:
        if len(args) != 0:
            raise_observed_exception(TypeError, tx)
        return self._call_frame_locals_snapshot(tx)

    @staticmethod
    def _call_frame_locals_snapshot(tx: "InstructionTranslatorBase") -> VariableTracker:
        from .builder import VariableBuilder

        frame_local_names = set(tx.f_code.co_varnames) | set(tx.cell_and_freevars())
        cell_and_freevars = set(tx.cell_and_freevars())
        frame_locals = {}
        # symbolic_cellvars registers all of the frame's cells. Cells are listed first so that a colliding fast local of
        # the same name shadows the cell, matching CPython (except for 3.12, which is backwards): the two share a name
        # but not a localsplus slot, and the fast slot wins while it holds a value (an empty one is skipped below,
        # leaving the cell contents visible).
        if sys.version_info[:2] == (3, 12):
            its = (tx.symbolic_locals.items(), tx.symbolic_cellvars.items())
        else:
            its = (tx.symbolic_cellvars.items(), tx.symbolic_locals.items())

        for name, value in itertools.chain(*its):
            if name not in frame_local_names:
                continue
            # Match on CellVariable, not name: a colliding fast local shares a
            # cell's name but is not itself a cell.
            if type.__instancecheck__(CellVariable, value):
                value = tx.output.side_effects.load_cell(value)
            if type.__instancecheck__(NullVariable, value) or isinstance(
                value, variables.DeletedVariable
            ):
                continue
            frame_locals[ConstantVariable.create(name)] = value
        # Include locals pruned from symbolic_locals by the unused-input optimisation.
        # locals()/vars() observes the entire namespace, so build VTs (installing
        # guards) for any pruned entry that still has a runtime value.
        for name in frame_local_names:
            if name in frame_locals or name in cell_and_freevars:
                continue
            if name not in tx.f_locals:
                continue
            vt = VariableBuilder(tx, LocalSource(name))(tx.f_locals[name])
            frame_locals[ConstantVariable.create(name)] = vt
        return ConstDictVariable(
            frame_locals,
            mutation_type=ValueMutationNew(),
        )

    def _handle_insert_op_in_graph(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        from .builder import wrap_fx_proxy, wrap_fx_proxy_cls

        if kwargs and not self.tensor_args(*args, *kwargs.values()):
            return None

        from .torch_function import (
            can_dispatch_torch_function,
            dispatch_torch_function,
            TensorWithTFOverrideVariable,
        )

        fn = self.fn

        def use_numpy_operator() -> bool:
            # NumpyNdarrayVariable inherits from TensorVariable for implementation
            # sharing, but ndarray-only operators should keep NumPy semantics.
            return check_numpy_ndarray_args(args, kwargs) and not any(
                type(arg) in (TensorVariable, TensorWithTFOverrideVariable)
                for arg in itertools.chain(args, kwargs.values())
            )

        # insert handling for torch function here
        from .builder import SourcelessBuilder

        global BUILTIN_TO_TENSOR_RFN_MAP, BUILTIN_TO_TENSOR_FN_MAP
        skip_torch_function_for_numpy = use_numpy_operator() and not any(
            has_torch_function(arg) for arg in itertools.chain(args, kwargs.values())
        )
        if (
            can_dispatch_torch_function(tx, args, kwargs)
            and not skip_torch_function_for_numpy
        ):
            # Only remap the fn to tensor methods if we aren't exporting
            # export serde does not handle method descriptors today
            if not tx.export:
                # Ensure the builtin maps are populated before accessing them
                populate_builtin_to_tensor_fn_map()
                # Use sourceless builder, we built the map ourselves
                # NumpyNdarrayVariable is a TensorVariable subclass, but eager
                # ndarray operands defer to the tensor's reflected method.
                if not args[0].is_tensor() or isinstance(
                    args[0], variables.NumpyNdarrayVariable
                ):
                    if self.fn in BUILTIN_TO_TENSOR_RFN_MAP:
                        func = BUILTIN_TO_TENSOR_RFN_MAP[self.fn]
                    else:
                        func = BUILTIN_TO_TENSOR_FN_MAP[self.fn]

                    tmp = args[0]
                    # swap args and call reverse version of func
                    args[0] = args[1]  # type: ignore[index]
                    args[1] = tmp  # type: ignore[index]
                else:
                    func = BUILTIN_TO_TENSOR_FN_MAP[self.fn]
            else:
                func = self.fn

            fn_var = SourcelessBuilder.create(tx, func)

            return dispatch_torch_function(tx, fn_var, args, kwargs)

        try:
            # Constant fold for constant tensor and python constants
            if self.python_and_tensor_constant_only(*args, **kwargs):
                from ..bytecode_transformation import unique_id
                from .functions import invoke_and_store_as_constant

                return invoke_and_store_as_constant(
                    tx, fn, unique_id(fn.__name__), args, kwargs
                )

            if fn in IN_PLACE_DESUGARING_MAP and isinstance(
                args[0], variables.ConstantVariable
            ):
                # In-place operators like += usually mustate tensor
                # values, but in the edge case of immutable values they
                # re-bind the variable.
                #
                # The easiest way to keep the graph consistent in this
                # scenario is to de-sugar eagerly.
                fn = IN_PLACE_DESUGARING_MAP[fn]
                args = [args[0], args[1]]  # type: ignore[assignment]

            if fn is operator.getitem:
                no_keywords(tx, "_operator.getitem", kwargs)
                check_positional(tx, "getitem", len(args), 2, 2)
                if isinstance(args[1], SymNodeVariable):
                    # Standard indexing will force specialization due to
                    # __index__.  Rewrite as a regular torch op which will
                    # trace fine
                    fn = torch.select
                    args = [
                        args[0],
                        variables.VariableTracker.build(tx, 0),
                        args[1],
                    ]  # type: ignore[assignment]

            # Interaction between ndarray and tensors:
            #   We prefer the tensor op whenever there are tensors involved
            # NB: Use exact type check here - NumpyNdarrayVariable is a TensorVariable
            # subclass but should NOT trigger the tensor path
            if use_numpy_operator():
                proxy = tx.output.create_proxy(
                    "call_function",
                    numpy_operator_wrapper(fn),
                    *proxy_args_kwargs(args, kwargs),
                )

                return wrap_fx_proxy_cls(variables.NumpyNdarrayVariable, tx, proxy)

            if (
                fn in _OPERATOR_TO_DUNDER
                and len(args) == 2
                and any(
                    not isinstance(a, (variables.TensorVariable, SymNodeVariable))
                    for a in args
                )
            ):
                return generic_richcompare(
                    tx, args[0], args[1], _OPERATOR_TO_DUNDER[fn]
                )

            proxy = tx.output.create_proxy(
                "call_function",
                fn,
                *proxy_args_kwargs(args, kwargs),
            )
            if any(isinstance(arg, FakeItemVariable) for arg in args):
                return wrap_fx_proxy_cls(
                    FakeItemVariable,
                    tx,
                    proxy,
                )
            elif check_unspec_python_args(args, kwargs):
                _args, _kwargs = self.unwrap_unspec_args_kwargs(args, kwargs)
                raw_value = fn(*_args, **_kwargs)

                need_unwrap = any(
                    x.need_unwrap
                    for x in itertools.chain(args, kwargs.values())
                    if isinstance(x, variables.UnspecializedPythonVariable)
                )

                return wrap_fx_proxy_cls(
                    UnspecializedPythonVariable,
                    tx,
                    proxy,
                    raw_value=raw_value,
                    need_unwrap=need_unwrap,
                )
            elif all(isinstance(x, SymNodeVariable) for x in args):
                return SymNodeVariable.create(tx, proxy, None)
            else:
                # Work around for vision_maskrcnn due to precision difference
                # specialize the dividend when float divide by tensor
                if fn is operator.truediv and isinstance(
                    args[0], variables.UnspecializedPythonVariable
                ):
                    args = list(args)
                    args[0] = args[0].as_python_constant()
                return wrap_fx_proxy(tx, proxy)

        except NotImplementedError:
            unimplemented(
                gb_type="unimplemented builtin op on tensor arguments",
                context=f"partial tensor op: {self} {args} {kwargs}",
                explanation=f"Dynamo does not know how to trace builtin operator {self.fn} with tensor arguments",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

    call_function_handler_cache: dict[
        tuple[object, ...],
        Callable[
            [
                "InstructionTranslatorBase",
                list[VariableTracker],
                dict[str, VariableTracker],
            ],
            VariableTracker,
        ],
    ] = {}

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.fn is type and len(args) == 3:
            unimplemented(
                gb_type="Dynamic class creation with type",
                context="type(name, bases, namespace)",
                explanation="Dynamo does not support tracing class creation with type().",
                hints=[*graph_break_hints.SUPPORTABLE],
                skip_frame=True,
                preserve_skip_frame_after_inline=True,
            )

        if self.fn is object and not args and not kwargs:
            # object() -> a fresh opaque instance. Falling through to the
            # constant handler cannot build a VT from object().
            return VariableTracker.build(tx, object())

        key: tuple[object, ...]
        if kwargs:
            kwargs = {k: v.realize() for k, v in kwargs.items()}
            key = (self.fn, *map(type, args), True)
        else:
            key = (self.fn, *map(type, args))

        handler = self.call_function_handler_cache.get(key)
        if not handler:
            self.call_function_handler_cache[key] = handler = self._make_handler(  # type: ignore[assignment]
                self.fn, [type(x) for x in args], bool(kwargs)
            )
        if handler is None:
            raise AssertionError(
                f"No handler found for {self.fn} with args {[type(x) for x in args]}"
            )
        return handler(tx, args, kwargs)  # type: ignore[return-value]

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # T.__new__(T, ...) == T(...) holds for the immutable types with their
        # own TypeVariable subclass, not for the callables still wrapped here.
        return VariableTracker.tp_new_impl(self, tx, args, kwargs)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.fn is object and name in ("__setattr__", "__delattr__"):
            if name == "__setattr__":
                no_keywords(tx, "wrapper __setattr__", kwargs)
                check_positional(tx, "object.__setattr__", len(args), 3, 3)
                obj, attr, value = args
            else:
                no_keywords(tx, "wrapper __delattr__", kwargs)
                check_positional(tx, "object.__delattr__", len(args), 2, 2)
                obj, attr = args
                value = None
            # Getset setters key side effects on the VT they receive.
            obj = obj.realize()
            setattr_hackcheck(tx, obj, getattr(object, name))
            return object_generic_setattr(tx, obj, attr, value)

        if self.fn is object and name == "__eq__" and len(args) == 2 and not kwargs:
            same = vt_identity_compare(args[0], args[1])
            if same is not None:
                result = same.as_python_constant() or NotImplemented
                return ConstantVariable.create(result)
        return super().call_method(tx, name, args, kwargs)

    def call_bin(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_tobase(tx, arg, 2)

    def call_oct(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_tobase(tx, arg, 8)

    def call_hex(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_tobase(tx, arg, 16)

    def call_hash(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        return generic_hash(tx, arg)

    def call_repr(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker | None:
        return generic_repr(tx, arg)

    def call___build_class__(self, tx, *args, **kwargs):
        def fail(args, kwargs) -> NoReturn:
            unimplemented(
                gb_type="Invalid call to __build_class__",
                context=f"Non-constant args to __build_class__: {args} {kwargs}",
                explanation="Cannot trace class definition: the class body function is unsupported or the base class argument are not compile-time constants",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

        if not torch._dynamo.config.enable_trace_load_build_class:
            fail(args, kwargs)

        try:
            if isinstance(args[0], variables.NestedUserFunctionVariable):
                fn = args[0].get_function(allow_sourced_cells=True)
            else:
                fn = args[0].get_function()
        except NotImplementedError:
            fail(args, kwargs)

        if check_constant_args(args[1:], kwargs):
            const_args, const_kwargs = self.unwrap_unspec_args_kwargs(
                list(args[1:]), kwargs
            )
            if tx.output.side_effects.store_attr_mutations and any(
                type(b) is enum.EnumMeta for b in const_args[1:]
            ):
                # EnumMeta may copy these slots before pending writes reach the base.
                for base in args[2:]:
                    if isinstance(base, UserDefinedClassVariable):
                        for name in (*_FORMAT_SLOTS, "__float__"):
                            if base.pending_setattr_owner(tx, name):
                                detail = f"building {const_args[0]}, pending class mutation: {name}"
                                self.unsupported_format(base, detail)
            try:
                r = builtins.__build_class__(
                    fn,  # type: ignore[possibly-undefined]
                    *const_args,
                    **const_kwargs,
                )
            except Exception as exc:
                # A class body that fails CPython's own validation (e.g. an
                # invalid enum member name) must surface as a traceable
                # exception so a surrounding except can catch it, instead of
                # escaping the compiled region.
                raise_observed_exception(type(exc), tx, args=list(exc.args))
            if type(r) is enum.EnumMeta:
                tx.output.created_enum_classes[id(r)] = r
            return VariableTracker.build(tx, r)
        else:
            fail(args, kwargs)

    def _call_min_max(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        key: VariableTracker | None = None,
        default: VariableTracker | None = None,
    ) -> VariableTracker | None:
        name = self.fn.__name__
        if len(args) == 0:
            raise_type_error(tx, f"{name} expected at least 1 argument, got 0")

        # `default` is keyword-only and only valid with a single iterable arg.
        positional = len(args) > 1
        if positional and default is not None:
            raise_type_error(
                tx,
                f"Cannot specify a default for {name}() with multiple positional arguments",
            )

        if key is not None and key.is_constant_none():
            key = None

        items = list(args) if positional else unpack_iterable(tx, args[0])

        if len(items) == 0:
            if default is not None:
                return default
            raise_value_error(tx, f"{name}() iterable argument is empty")

        if key is None:
            return self._call_min_max_seq(tx, items)
        return self._call_min_max_seq_with_key(tx, items, key)

    def _call_min_max_seq(
        self, tx: "InstructionTranslatorBase", items: list[VariableTracker]
    ) -> VariableTracker:
        if len(items) <= 0:
            raise AssertionError("_call_min_max_seq requires at least one item")
        if len(items) == 1:
            return items[0]

        return functools.reduce(functools.partial(self._call_min_max_binary, tx), items)  # type: ignore[arg-type,return-value]

    def _call_min_max_seq_with_key(
        self,
        tx: "InstructionTranslatorBase",
        items: list[VariableTracker],
        key: VariableTracker,
    ) -> VariableTracker:
        # Mirror CPython builtin_min_max: compare on key(item) but return the
        # original element, keeping the first extremal element on ties (only
        # replace on a strict comparison). Like list.sort, comparisons are done
        # through Dynamo and must fold to a compile-time constant, so Tensor and
        # SymInt keys graph break.
        keyvals = [key.call_function(tx, [item], {}) for item in items]
        best_item, best_key = items[0], keyvals[0]
        from .builder import SourcelessBuilder

        for item, keyval in zip(items[1:], keyvals[1:]):
            left, right = (best_key, keyval) if self.fn is max else (keyval, best_key)
            cmp = SourcelessBuilder.create_internal_builtin(operator.lt).call_function(
                tx, [left, right], {}
            )
            if not cmp.is_python_constant():
                unimplemented(
                    gb_type="min/max with non-constant key",
                    context=str(keyval),
                    explanation=(
                        f"Cannot compute {self.fn.__name__}() whose key comparison is "
                        f"not a compile-time constant. Key type: {keyval.python_type()}. "
                        f"Most notably, Tensor or SymInt keys are unsupported, but ints work."
                    ),
                    hints=[
                        "Use something else as the key.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )
            if cmp.as_python_constant():
                best_item, best_key = item, keyval
        return best_item

    def _call_min_max_binary(
        self,
        tx: "InstructionTranslatorBase",
        a: VariableTracker | None,
        b: VariableTracker | None,
    ) -> VariableTracker | None:
        from .builder import SourcelessBuilder

        if a is None or b is None:
            # a or b could be none if we reduce and _call_min_max_binary failed
            # to return something
            return None
        if self.tensor_args(a, b):
            if not a.is_tensor():
                a, b = b, a
            if not a.is_tensor():
                raise AssertionError(
                    "Expected at least one tensor argument for min/max"
                )

            # result of an item call is a scalar convert to a tensor
            if isinstance(a, FakeItemVariable):
                a = SourcelessBuilder.create_internal_torch_function(
                    torch.tensor
                ).call_function(tx, [a], {})

            # Dynamic input does not get resolved, rather, gets stored as call_function
            if isinstance(a, SymNodeVariable) or isinstance(b, SymNodeVariable):
                from .builder import wrap_fx_proxy_cls

                return wrap_fx_proxy_cls(
                    type(a),
                    tx=tx,
                    proxy=tx.output.create_proxy(
                        "call_function",
                        self.fn,
                        *proxy_args_kwargs([a, b], {}),
                    ),
                )

            # convert min/max to torch ops
            if b.is_python_constant():
                fn: VariableTracker
                if isinstance(a, variables.NumpyNdarrayVariable):
                    import numpy as np

                    fn = VariableTracker.build(tx, np.clip)
                else:
                    fn = SourcelessBuilder.create_internal_torch_function(torch.clamp)
                kwargs = {"min": b} if (self.fn is max) else {"max": b}
                result = fn.call_function(tx, [a], kwargs)
            else:
                if isinstance(a, variables.NumpyNdarrayVariable):
                    import numpy as np

                    np_fn = {max: np.maximum, min: np.minimum}[self.fn]
                    fn = VariableTracker.build(tx, np_fn)
                else:
                    torch_fn = {max: torch.maximum, min: torch.minimum}[self.fn]
                    fn = SourcelessBuilder.create_internal_torch_function(torch_fn)
                result = fn.call_function(tx, [a, b], {})

            # return unspec if both a, b are unspec or const
            if all(
                isinstance(
                    i,
                    (
                        variables.UnspecializedPythonVariable,
                        variables.ConstantVariable,
                    ),
                )
                for i in [a, b]
            ):
                if any(isinstance(val, FakeItemVariable) for val in [a, b]):
                    # type: ignore[arg-type]
                    return variables.FakeItemVariable.from_tensor_variable(result)

                if b.is_python_constant():
                    raw_b = b.as_python_constant()
                else:
                    raw_b = b.raw_value  # type: ignore[attr-defined]
                if self.fn is max:
                    raw_res = max(a.raw_value, raw_b)  # type: ignore[attr-defined]
                else:
                    raw_res = min(a.raw_value, raw_b)  # type: ignore[attr-defined]

                need_unwrap = any(
                    x.need_unwrap
                    for x in [a, b]
                    if isinstance(x, variables.UnspecializedPythonVariable)
                )
                return variables.UnspecializedPythonVariable.from_tensor_variable(
                    result,  # type: ignore[arg-type]
                    raw_res,
                    need_unwrap,
                )
            # otherwise return tensor
            else:
                return result
        elif isinstance(a, SymNodeVariable) or isinstance(b, SymNodeVariable):
            py_fn = torch.sym_max if self.fn is max else torch.sym_min
            proxy = tx.output.create_proxy(
                "call_function", py_fn, *proxy_args_kwargs([a, b], {})
            )
            return SymNodeVariable.create(tx, proxy, None)
        elif isinstance(a, ConstantVariable) and isinstance(b, ConstantVariable):
            value = self.fn(
                a.as_python_constant(),
                b.as_python_constant(),
            )
            return VariableTracker.build(tx, value)
        return None

    call_min = _call_min_max
    call_max = _call_min_max

    def call_abs(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        return pynumber_absolute(tx, arg)

    def call_pos(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        return pynumber_positive(tx, arg)

    def call_index(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        # Specialize SymNodeVariable to a constant first, matching CPython's
        # PyNumber_Index which forces a concrete int.
        return pynumber_index(tx, arg)

    def call_round(
        self,
        tx: "InstructionTranslatorBase",
        arg: VariableTracker,
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        # builtin_round: call arg.__round__(), passing ndigits positionally
        # and only when it is not None.
        round_method = SourcelessBuilder.create(tx, getattr).call_function(
            tx, [arg, VariableTracker.build(tx, "__round__")], {}
        )
        if len(args) + len(kwargs) > 1 or kwargs.keys() - {"ndigits"}:
            actual = f"{len(args) + 1} args, kwargs {list(kwargs)}"
            raise_args_mismatch(tx, "round", "number, ndigits=None", actual)
        ndigits = args[0] if args else kwargs.get("ndigits")
        round_args = [] if ndigits is None or ndigits.is_constant_none() else [ndigits]
        return round_method.call_function(tx, round_args, {})

    def call_range(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        no_keywords(tx, "range", kwargs)
        check_positional(tx, "range", len(args), 1, 3)
        args = tuple(pynumber_index(tx, arg) for arg in args)
        if (
            len(args) == 3
            and args[2].is_python_constant()
            and args[2].as_python_constant() == 0
        ):
            raise_observed_exception(
                ValueError, tx, args=["range() arg 3 must not be zero"]
            )
        return variables.RangeVariable(list(args))

    def _dynamic_args(self, *args: VariableTracker, **kwargs: VariableTracker) -> bool:
        return any(isinstance(x, SymNodeVariable) for x in args) or any(
            isinstance(x, SymNodeVariable) for x in kwargs.values()
        )

    def call_slice(
        self, tx: "InstructionTranslatorBase", *args: VariableTracker
    ) -> VariableTracker:
        check_positional(tx, "slice", len(args), 1, 3)
        return variables.SliceVariable(list(args), tx)

    def _dyn_proxy(
        self, tx: "InstructionTranslatorBase", *args: Any, **kwargs: Any
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", self.fn, *proxy_args_kwargs(args, kwargs)
            ),
        )

    def call_callable(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        # PyCallable_Check: callable(x) is type(x)->tp_call != NULL. Dispatch on
        # the arg's Python type slot rather than enumerating callable VTs.
        # callable() is the only handler for this builtin, so always return a
        # result (or graph break via maybe_get_python_type) -- never None, which
        # would signal "try another handler" that does not exist.
        return variables.ConstantVariable.create(
            pycallable_check(maybe_get_python_type(arg))
        )

    def call_cast(
        self, _: Any, *args: VariableTracker, **kwargs: VariableTracker
    ) -> VariableTracker | None:
        if len(args) == 2:
            return args[1]

        unimplemented(
            gb_type="bad args to builtin cast()",
            context=f"got args {args} {kwargs}",
            explanation="Dynamo expects exactly 2 args to builtin cast().",
            hints=["Ensure your call to cast() has exactly 2 arguments."],
        )

    def call_dir(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker | None:
        if isinstance(arg, variables.UserDefinedClassVariable):
            return VariableTracker.build(tx, dir(arg.value))
        if isinstance(arg, BuiltinVariable):
            return VariableTracker.build(tx, dir(arg.fn))
        if isinstance(arg, TypeVariable):
            return VariableTracker.build(tx, dir(arg._fn))
        # Enable specialized VTs for constants to work with dir()
        if arg.is_python_constant():
            return VariableTracker.build(tx, dir(arg.as_python_constant()))
        return None

    def call__frozendict_fromkeys(
        self,
        tx: "InstructionTranslatorBase",
        seed: VariableTracker,
        iterable: VariableTracker,
        value: VariableTracker,
        /,
    ) -> VariableTracker:
        storage = ConstDictVariable({}, mutation_type=ValueMutationNew())
        storage.dict_update(tx, [seed], {}, container_name="frozendict")
        if pyanydict_checkexact(iterable) or pyanyset_checkexact(iterable):
            if isinstance(iterable, ConstDictVariable):
                iterable.install_dict_order_guard(tx)
            keys = (
                iterable.fromkeys_keys(tx)
                if pyanyset_checkexact(iterable)
                else iterable.materialize_keys()
            )
            guard_key_collisions(storage.items, keys)
            # CPython pre-sizes the result before comparing colliding keys.
            if storage.items:
                populated = polyfills._frozendict_fromkeys(
                    torch._frozendict(storage.items), keys, value
                )
                storage.items = dict(populated)
            else:
                storage.items = dict.fromkeys(keys, value)
        else:
            # A key hash can advance this same iterator.
            for key in lazily_unpack(tx, iterable, allow_fast_path=False):
                hashed = storage._lookup_key(tx, key, container_name="frozendict")
                storage.items[hashed] = value
        return variables.FrozenDictVariable.create(storage)

    def call_zip(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Python/bltinmodule.c#L2822-L2887
        if kwargs:
            if not (len(kwargs) == 1 and "strict" in kwargs):
                raise_args_mismatch(
                    tx,
                    "zip",
                    "1 kwargs (`strict`)",
                    f"{len(kwargs)} kwargs",
                )
        strict = kwargs.pop("strict", ConstantVariable.create(False))
        return variables.ZipVariable.create(tx, args, strict=strict)

    def call_len(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        if kwargs:
            raise_type_error(tx, "len() takes no keyword arguments")
        if len(args) != 1:
            raise_type_error(
                tx, f"len() takes exactly one argument ({len(args)} given)"
            )
        return generic_size(tx, args[0])

    def call_length_hint(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        # ref: PyObject_LengthHint (Objects/abstract.c): try __len__, then
        # __length_hint__, falling back to the supplied default for a missing
        # slot, a TypeError raised by the slot, or a NotImplemented result.
        # `default` is positional-only, so a keyword call is rejected before
        # any argument count is looked at.
        no_keywords(tx, "_operator.length_hint", kwargs)
        check_positional(tx, "length_hint", len(args), 1, 2)
        obj = args[0]
        if len(args) == 2:
            # The C entry point takes the default as Py_ssize_t: __index__ is
            # applied and the result must fit an ssize_t before the body runs,
            # even when the default is never used.
            default = specialize_symnode(pynumber_index(tx, args[1]))
            if not default.is_python_constant():
                unimplemented(
                    gb_type="length_hint with a non-constant default",
                    context=f"length_hint default {args[1]}",
                    explanation="Dynamo cannot convert a non-constant default "
                    "to an integer index.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            default = ConstantVariable.create(pylong_as_ssize_t(tx, default))
        else:
            default = ConstantVariable.create(0)

        obj_type = maybe_get_python_type(obj)

        if type_implements_sq_length(obj_type) or type_implements_mp_length(obj_type):
            try:
                return generic_size(tx, obj)
            except ObservedException:
                error = tx.exn_vt_stack.get_raised_exception()
                if not issubclass(error.python_type(), TypeError):
                    raise
                handle_observed_exception(tx)

        hint_method = mro_lookup(obj_type, "__length_hint__")
        if hint_method is NO_SUCH_SUBOBJ or hint_method is None:
            return default
        try:
            hint = obj.call_method(tx, "__length_hint__", [], {})
        except ObservedException:
            error = tx.exn_vt_stack.get_raised_exception()
            if not issubclass(error.python_type(), TypeError):
                raise
            handle_observed_exception(tx)
            return default

        # Like the default, a symbolic hint is specialized so that its type and
        # range can be checked here instead of at runtime.
        hint = specialize_symnode(hint)
        if hint.is_python_constant():
            val = hint.as_python_constant()
            if val is NotImplemented:
                return default
            if not isinstance(val, int):
                if sys.version_info >= (3, 15):
                    err_msg = f"{obj.python_qualified_name()}.__length_hint__() must return an int, not {type(val).__name__}"
                else:
                    err_msg = (
                        f"__length_hint__ must be an integer, not {type(val).__name__}"
                    )
                raise_type_error(tx, err_msg)
            val = pylong_as_ssize_t(tx, hint)
            if val < 0:
                if sys.version_info >= (3, 15):
                    err_msg = f"{obj.python_qualified_name()}.__length_hint__() must return a non-negative int"
                else:
                    err_msg = "__length_hint__() should return >= 0"
                raise_value_error(tx, err_msg)
            # The C entry point ends in PyLong_FromSsize_t, so an int subclass
            # such as bool is normalized to int before the caller sees it.
            return ConstantVariable.create(int(val))

        # Any other non-constant hint (e.g. a compile-time-only id()) cannot be
        # type- or range-checked at trace time; refuse it rather than return a
        # value CPython might reject for being negative or out of ssize_t range.
        hint_type = maybe_get_python_type(hint)
        if not issubclass(hint_type, int):
            raise_type_error(
                tx, f"__length_hint__ must be an integer, not {hint_type.__name__}"
            )
        unimplemented(
            gb_type="length_hint with a non-constant result",
            context=f"length_hint {obj} returned {hint}",
            explanation="Dynamo cannot verify the type and range of a "
            "non-constant __length_hint__ result.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def call_getitem(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        no_keywords(tx, "_operator.getitem", kwargs)
        check_positional(tx, "getitem", len(args), 2, 2)
        return generic_getitem(tx, args[0], args[1])

    def call_setitem(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        no_keywords(tx, "_operator.setitem", kwargs)
        check_positional(tx, "setitem", len(args), 3, 3)
        return generic_setitem(tx, args[0], args[1], args[2])

    def call_delitem(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        no_keywords(tx, "_operator.delitem", kwargs)
        check_positional(tx, "delitem", len(args), 2, 2)
        return generic_delitem(tx, args[0], args[1])

    def call_isinstance(
        self,
        tx: "InstructionTranslatorBase",
        arg: VariableTracker,
        isinstance_type_var: VariableTracker,
    ) -> VariableTracker:
        try:
            arg_type = arg.python_type()
        except NotImplementedError:
            unimplemented(
                gb_type="builtin isinstance() cannot determine type of argument",
                context=f"isinstance({arg}, {isinstance_type_var})",
                explanation=f"Dynamo doesn't have a rule to determine the type of argument {arg}",
                hints=[*graph_break_hints.DYNAMO_BUG],
            )
        if isinstance(arg, variables.NNModuleHooksDictVariable):
            # Explicit isinstance observes the registry type, unlike internal slot dispatch.
            arg._guard_type()
        isinstance_type = isinstance_type_var.as_python_constant()
        # An AsyncCollectiveTensor (ACT) input's tensor-class guard is relaxed
        # (see VariableBuilder.wrap_tensor): the cache entry does not discriminate
        # ACT from the resolved plain Tensor. isinstance() observes the class and
        # is constant-folded below, so reinstall the class guard -- but only when
        # the result would actually differ between the ACT and the resolved
        # Tensor. isinstance(w, ACT) discriminates and must recompile;
        # isinstance(w, torch.Tensor) is True for both and must stay reusable.
        if isinstance(arg, variables.TensorVariable) and arg.source is not None:
            from torch._functorch._aot_autograd.utils import (
                is_async_collective_tensor_type,
            )

            if is_async_collective_tensor_type(arg_type):
                check_types = (
                    isinstance_type
                    if isinstance(isinstance_type, tuple)
                    else (isinstance_type,)
                )
                # Guard if any checked type distinguishes ACT from torch.Tensor,
                # or conservatively if a checked entry is not a plain class.
                if any(
                    not isinstance(ty, type)
                    or issubclass(arg_type, ty) != issubclass(torch.Tensor, ty)
                    for ty in check_types
                ):
                    install_guard(arg.source.make_guard(GuardBuilder.TYPE_MATCH))
        if isinstance(arg, variables.TensorVariable) and arg.dtype is not None:
            if _uses_custom_classinfo_check(isinstance_type):
                unimplemented(
                    gb_type="builtin isinstance() with custom type check on tensor",
                    context=f"isinstance({arg}, {isinstance_type})",
                    explanation="Dynamo cannot soundly trace arbitrary custom "
                    "__instancecheck__ or __subclasscheck__ hooks on tensor "
                    "values because the hook may read external mutable state.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

            def _tensor_isinstance(
                tensor_var: VariableTracker, tensor_type: Any
            ) -> bool:
                def check_type(ty: Any) -> bool:
                    if ty not in tensortype_to_dtype:
                        example_val = arg.as_proxy().node.meta["example_value"]
                        if (
                            is_traceable_wrapper_subclass(example_val)
                            and ty is torch.nn.parameter.Parameter
                        ):
                            # N.B: we are calling isinstance directly on the example value.
                            # torch.nn.Parameter has a meta-class that overrides __isinstance__,
                            # the isinstance check here allows us to invoke that logic.
                            return isinstance(example_val, ty)
                        else:
                            return issubclass(arg.python_type(), ty)

                    dtypes = tensortype_to_dtype[ty]
                    # pyrefly: ignore [missing-attribute]
                    return arg.dtype in dtypes

                if type(tensor_type) is tuple:
                    return any(check_type(ty) for ty in tensor_type)
                else:
                    return check_type(tensor_type)

            return VariableTracker.build(tx, _tensor_isinstance(arg, isinstance_type))
        # UserDefinedObject with C extensions can have torch.Tensor attributes,
        # so break graph.
        if isinstance(arg, variables.UserDefinedObjectVariable) and isinstance(
            arg.value, types.MemberDescriptorType
        ):
            unimplemented(
                gb_type="isinstance() called on user defined object with C extensions",
                context=f"isinstance({arg}, {isinstance_type})",
                explanation="User-defined object with C extensions can have torch.Tensor "
                "attributes; intentionally graph breaking.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        if isinstance(arg, variables.UserDefinedExceptionClassVariable):
            # pyrefly: ignore [unbound-name]
            return VariableTracker.build(tx, isinstance(arg_type, isinstance_type))

        class_source = TypeSource(arg.source) if arg.source is not None else None
        if class_source is None and isinstance(arg, UserDefinedObjectVariable):
            class_source = arg.cls_source
        guard_mro_identity(tx, arg_type, class_source)

        # Mirror CPython's object_recursive_isinstance: nested tuples and
        # unions are flattened, and members are validated and checked left to
        # right, stopping at the first match. A member whose metaclass supplies
        # __instancecheck__ (Protocols, ABCs, typing aliases, ...) is evaluated
        # with the real isinstance() whenever Dynamo has the object. Only that
        # branch reads the object, so a lazy constant stays unrealized -- and
        # keeps its weaker type-only guard -- until such a member is reached.
        pending = [isinstance_type_var]
        while pending:
            member_var = pending.pop()
            member = member_var.as_python_constant()
            if isinstance(member, tuple):
                pending.extend(reversed(member_var.unpack_var_sequence(tx)))
                continue
            if isinstance(member, types.UnionType):
                args_source = member_var.source and AttrSource(
                    member_var.source, "__args__"
                )
                members = VariableTracker.build(
                    tx, typing.get_args(member), args_source
                )
                pending.extend(reversed(members.unpack_var_sequence(tx)))
                continue
            if not (
                isinstance(member, type)
                # E.g. isinstance(obj, typing.Sequence)
                or callable(getattr(member, "__instancecheck__", None))
            ):
                raise_observed_exception(
                    TypeError,
                    tx,
                    args=[
                        "isinstance() arg 2 must be a type, a tuple of types, or a union"
                    ],
                )
            # Like CPython's _PyObject_LookupSpecial, resolve the hook through
            # the metaclass MRO: an inherited __instancecheck__ (a typing alias,
            # a metaclass deriving from ABCMeta) hooks the check just as much as
            # one defined directly. For a plain class this yields
            # type.__instancecheck__, whose answer is issubclass() below.
            instancecheck = mro_lookup(type(member), "__instancecheck__")
            if (
                isinstance(instancecheck, types.FunctionType)
                and instancecheck is not abc.ABCMeta.__instancecheck__
                and instancecheck not in _VALUE_INDEPENDENT_INSTANCECHECKS
            ):
                if arg_type is member:
                    return VariableTracker.build(tx, True)
                result = call_python_type_check(
                    tx, member_var, arg, "__instancecheck__", instancecheck
                )
                if not pending or result.as_python_constant():
                    return result
                continue
            # A class based hook reads only type(obj), so issubclass() is exact
            # and a lazy constant keeps its weaker TYPE_MATCH guard. For the
            # exact builtins in _VALUE_INDEPENDENT_TYPES an attribute based hook
            # cannot see per-instance state either, and they cannot spoof
            # __class__ -- the one thing ABCMeta's hook sees that issubclass()
            # does not. Everything else needs the object itself.
            answered_by_type = instancecheck is type.__instancecheck__ or (
                arg_type in _VALUE_INDEPENDENT_TYPES
                and (
                    instancecheck is abc.ABCMeta.__instancecheck__
                    or instancecheck in _VALUE_INDEPENDENT_INSTANCECHECKS
                )
            )
            value = (
                NO_SUCH_SUBOBJ
                if answered_by_type
                else arg.get_real_python_backed_value()
            )
            if value is not NO_SUCH_SUBOBJ:
                try:
                    val = isinstance(value, member)
                except TypeError as e:
                    raise_observed_exception(TypeError, tx, args=list(e.args))
            else:
                try:
                    # NB: `isinstance()` does not call `__subclasscheck__` but use `__instancecheck__`.
                    # But usually `isinstance(obj, type_info)` and `issubclass(type(obj), type_info)` gives
                    # the same result.
                    # WARNING: This might run arbitrary user code `__subclasscheck__` and we did not trace
                    # through it. This is a limitation of the current implementation.
                    # Usually `__subclasscheck__` and `__instancecheck__` can be constant fold through, it
                    # might not be a big issue and we trade off it for performance.
                    val = issubclass(arg_type, member)
                except TypeError as e:
                    # issubclass() rejecting the classinfo (e.g. a runtime_checkable
                    # Protocol with data members) says nothing about isinstance().
                    if not (
                        arg_type in _VALUE_INDEPENDENT_TYPES
                        and instancecheck in _VALUE_INDEPENDENT_INSTANCECHECKS
                    ):
                        unimplemented(
                            gb_type="builtin isinstance() with classinfo that does not support issubclass()",
                            context=f"isinstance({arg}, {isinstance_type})",
                            explanation=f"issubclass({arg_type}, {member}) raised "
                            f"TypeError: {e}. Dynamo emulates isinstance() with "
                            "issubclass() for this argument and cannot determine the result.",
                            hints=[*graph_break_hints.SUPPORTABLE],
                        )
                    try:
                        val = isinstance(arg_type(), member)
                    except TypeError as probe_error:
                        raise_observed_exception(
                            TypeError, tx, args=list(probe_error.args)
                        )
            if val:
                return VariableTracker.build(tx, True)
        return VariableTracker.build(tx, False)

    def call_issubclass(
        self,
        tx: "InstructionTranslatorBase",
        left_ty: VariableTracker,
        right_ty: VariableTracker,
    ) -> VariableTracker:
        """Checks if first arg is subclass of right arg"""
        return generic_issubclass(tx, left_ty, right_ty)

    def call_super(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker:
        return variables.SuperVariable.create(tx, a, b)

    def call_classmethod(
        self, tx: "InstructionTranslatorBase", func: VariableTracker
    ) -> VariableTracker:
        return variables.ClassMethodVariable.create(func)

    def call_staticmethod(
        self, tx: "InstructionTranslatorBase", func: VariableTracker
    ) -> VariableTracker:
        return variables.StaticMethodVariable.create(func)

    def call_next(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        no_keywords(tx, "next", kwargs)
        check_positional(tx, "next", len(args), 1, 2)
        arg = args[0]
        if not pyiter_check(maybe_get_python_type(arg)):
            raise_type_error(
                tx, f"'{arg.python_type_name()}' object is not an iterator"
            )
        try:
            return arg.next_variable(tx)
        except ObservedUserStopIteration:
            if len(args) == 2:
                return args[1]
            raise

    def call_map(
        self,
        tx: "InstructionTranslatorBase",
        fn: VariableTracker,
        *seqs: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        if len(seqs) == 0:
            raise_observed_exception(
                TypeError,
                tx,
                args=["map() must have at least two arguments."],
            )

        strict = ConstantVariable.create(False)
        if kwargs:
            if sys.version_info >= (3, 14):
                if not (len(kwargs) == 1 and "strict" in kwargs):
                    raise_args_mismatch(
                        tx,
                        "map",
                        "1 kwargs (`strict`)",
                        f"{len(kwargs)} kwargs",
                    )
                strict = kwargs.pop("strict", ConstantVariable.create(False))
            else:
                raise_args_mismatch(
                    tx,
                    "map",
                    "0 kwargs",
                    f"{len(kwargs)} kwargs",
                )

        return variables.MapVariable.create(tx, fn, seqs, strict=strict)

    def call_filter(
        self, tx: "InstructionTranslatorBase", fn: VariableTracker, seq: VariableTracker
    ) -> VariableTracker:
        return variables.FilterVariable.create(tx, fn, seq)

    def call_delattr(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker,
        name_var: VariableTracker,
    ) -> VariableTracker:
        from .object_protocol import generic_setattr

        return generic_setattr(tx, obj, name_var, None)

    def call_type(
        self, tx: "InstructionTranslatorBase", obj: VariableTracker
    ) -> VariableTracker:
        try:
            py_type = obj.python_type()
        except NotImplementedError as error:
            raise UserError(
                UserErrorType.INVALID_INPUT,
                str(error),
                case_name="unknown_python_type",
            ) from None

        source = (
            TypeSource(obj.source)
            if obj.source and obj.source.subguards_allowed()
            else None
        )
        if (
            source is None
            and isinstance(obj, variables.UserDefinedObjectVariable)
            and obj.cls_source
        ):
            source = obj.cls_source
        if py_type is torch.Tensor:
            # In some cases torch isn't available in globals
            name = tx.output.install_global_by_id("", torch)
            source = AttrSource(GlobalSource(name), "Tensor")

        return VariableTracker.build(tx, py_type, source)

    def call_reversed(
        self, tx: "InstructionTranslatorBase", obj: VariableTracker
    ) -> VariableTracker:
        # Mirrors CPython's builtin_reversed_impl (Python/enumobject.c)
        # https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/enumobject.c#L353-L395
        # 1. Look up __reversed__ via _PyObject_LookupSpecial. If found, call it.
        # 2. Else require PySequence_Check (sq_item). If absent, TypeError.
        # 3. Else build a reverse sequence iterator over __len__ + __getitem__.

        obj_type = maybe_get_python_type(obj)

        # Type-level __reversed__ lookup, mirrors _PyObject_LookupSpecial.
        # getattr_static skips descriptors / metaclass. CPython treats
        # `__reversed__ = None` on the type as an explicit opt-out, raising
        # TypeError even if the sequence protocol would otherwise work.
        reversed_attr = inspect.getattr_static(
            obj_type, "__reversed__", _MISSING_SENTINEL
        )
        if reversed_attr is None:
            raise_type_error(tx, f"'{obj_type.__name__}' object is not reversible")
        if reversed_attr is not _MISSING_SENTINEL:
            return obj.call_method(tx, "__reversed__", [], {})

        if not pysequence_check(obj_type):
            raise_type_error(tx, "argument to reversed() must be a sequence")

        from .builder import SourcelessBuilder

        return SourcelessBuilder.create_internal_user_function(
            polyfills.builtins.reversed_sequence_iterator
        ).call_function(tx, [obj], {})

    def call_sorted(
        self,
        tx: "InstructionTranslatorBase",
        obj: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker | None:
        if not isinstance(obj, variables.TensorVariable):
            list_var = variables.ListVariable(
                unpack_iterable(tx, obj),
                mutation_type=ValueMutationNew(),
            )
            list_var.call_method(tx, "sort", [], kwargs)
            return list_var
        return None

    def call_neg(
        self, tx: "InstructionTranslatorBase", a: VariableTracker
    ) -> VariableTracker:
        return pynumber_negative(tx, a)

    def call_invert(
        self, tx: "InstructionTranslatorBase", a: VariableTracker
    ) -> VariableTracker:
        return pynumber_invert(tx, a)

    @classmethod
    def check_format_slots(cls, tx, field, names):
        if cls.has_pending_format_slots(tx, names):
            if isinstance(owner := field._class_vt(tx), UserDefinedClassVariable):
                for name in names:
                    if owner.pending_setattr_owner(tx, name):
                        cls.unsupported_format(field, f"pending class mutation: {name}")
        typ = field.python_type()
        if id(typ) in tx.output.created_enum_classes:
            if _method_identity_guards_filtered(tx):
                cls.unsupported_format(field, "Enum identity guards are filtered")
            src = GlobalSource(tx.output.install_global_by_id("__compiled_enum", typ))
            # EnumMeta copies slots onto new classes, including slots inherited from a base.
            mro = get_type_mro_no_user_code(typ)
            owners = [(b, _mro_entry_source(typ, src, i)) for i, b in enumerate(mro)]
        else:
            owners = ((typ, field.cls_source),) if field.cls_source else ()
        for owner, source in owners:
            for name in names:
                if attr := mro_attr_source(tx, owner, source, name):
                    install_guard(attr.make_guard(GuardBuilder.FUNCTION_MATCH))
        return bool(owners)

    @staticmethod
    def has_pending_format_slots(tx, names=(*_FORMAT_SLOTS, "__float__")):
        return any(
            isinstance(owner, UserDefinedClassVariable)
            and not attrs.keys().isdisjoint(names)
            for owner, attrs in tx.output.side_effects.store_attr_mutations.items()
        )

    @staticmethod
    def unsupported_format(value: VariableTracker, detail: str) -> NoReturn:
        unimplemented(
            gb_type="Unsupported user-defined formatting",
            context=f"{value.python_type_name()}, {detail}",
            explanation="Dynamo cannot safely specialize this object's formatting behavior.",
            hints=[
                "Format this value outside the compiled region.",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def _check_time_strftime(self, tx, value):
        # datetime imports time at the point of use. An import_source alias
        # would keep pointing to the old module if sys.modules["time"] changes.
        module_source = DictGetItemSource(
            AttrSource(tx.import_source("sys"), "modules"), "time"
        )
        effects = tx.output.side_effects
        if sys.modules.get("time") is not time or (
            sys.modules in effects and effects.is_modified(effects[sys.modules])
        ):
            self.unsupported_format(value, "custom time module")
        install_guard(module_source.make_guard(GuardBuilder.MODULE_MATCH))
        module = VariableTracker.build(tx, time, module_source)
        if issubclass(value.python_type(), datetime.date):
            # date and datetime build their timetuple through the time module.
            struct_time = generic_getattr(tx, module, "struct_time")
            if struct_time.get_real_python_backed_value() is not _STRUCT_TIME_TYPE:
                self.unsupported_format(value, "custom time.struct_time")
        target = generic_getattr(tx, module, "strftime")
        fn = target.get_real_python_backed_value()
        if (
            fn is not time.strftime
            or type(fn) is not types.BuiltinFunctionType
            or fn.__self__ is not time
            or fn.__name__ != "strftime"
        ):
            self.unsupported_format(value, "custom time.strftime")

    def _format_object(self, tx, value, spec, guarded, nonempty):
        lookup = value.lookup_class_mro_attr
        reject = functools.partial(self.unsupported_format, value)
        formatter = lookup("__format__")
        if isinstance(formatter, types.FunctionType):
            result = value.SLOT1(tx, "__format__", spec)
            if not issubclass(result.python_type(), str):
                method, actual = "__format__", result.python_type_name()
                if sys.version_info >= (3, 15):
                    method = f"{value.python_qualified_name()}.__format__()"
                    actual = result.python_qualified_name()
                raise_type_error(tx, f"{method} must return a str, not {actual}")
            return result
        base = _FORMAT_BASES.get(id(formatter))
        text = spec.guard_as_python_constant() if spec.is_python_constant() else None
        impl = lookup("__str__")
        constant = value.is_python_constant()
        custom_str = base and impl is not base.__repr__ and impl is not str.__str__
        if base and text == "":
            if base is object and torch._C._dynamo.utils.is_instancemethod(impl):
                return StringFormatVariable.create(tx, "{}", [value], {})
            if not constant or custom_str:
                return generic_str(tx, value)
        if constant:
            if not guarded or base is None or (base is datetime.date and text != ""):
                reject("missing or unsupported __format__ slot")
            if text is None and not nonempty and custom_str:
                reject("dynamic format spec may invoke __str__")
            if base is int and (text is None or text.endswith(tuple("eEfFgG%"))):
                self.check_format_slots(tx, value, ("__float__",))
                if lookup("__float__") is not int.__float__:
                    reject("custom __float__ in integer format")
        elif base is datetime.date and (nonempty or text):
            # date.__format__ calls strftime, which in turn calls timetuple.
            names = ("__getattribute__", "strftime", "timetuple")
            self.check_format_slots(tx, value, names)
            defaults = all(lookup(n) is getattr(base, n) for n in names)
            if not (guarded and value._dict_is_c_descriptor() and defaults):
                reject("cannot defer a formatting callback")
            for name in names[1:]:
                if value.lookup_instance_dict(tx, name) is not None:
                    reject(f"instance overrides {name}")
                value.get_source_by_walking_mro(tx, name)
            self._check_time_strftime(tx, value)
            if text is None:
                reject("cannot validate a dynamic date format spec")
            self._format_call(tx, format, value.value, text)
        else:
            reject("cannot defer a formatting callback")
        return StringFormatVariable.create(tx, "{0:{1}}", [value, spec], {})

    @staticmethod
    def _format_call(tx, fn, *args):
        try:
            return fn(*args)
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            raise_observed_exception(type(exc), tx, args=list(exc.args))

    @staticmethod
    def _format_piece(text):
        # Unicode writers append a rendered string without calling its subclass hooks.
        if isinstance(text, UserDefinedObjectVariable):
            return ConstantVariable.create(
                str.__str__(typing.cast(str, text.as_python_constant()))
            )
        return text

    def _format_dict_items(self, value):
        storage = value.items
        size = len(storage)
        version = dict_version(storage)
        for key, item in storage.items():
            # CPython retains both objects before either repr callback runs.
            yield key.vt
            yield item
            if not storage:
                break
            # PyDict_Next resumes at a physical slot. After keys change, that
            # slot can differ between a sourced dictionary and its tracker.
            if len(storage) != size or (
                value.should_reconstruct_all and dict_version(storage) != version
            ):
                self.unsupported_format(value, "dictionary mutated during repr")

    def _format_field(self, tx, value, spec=None, *, conv=None, nonempty=False):
        value = value.realize()
        const, render = ConstantVariable.create, StringFormatVariable.create
        if isinstance(value, FakeIdVariable):
            value.guard_as_python_constant()
        if isinstance(value, UserDefinedObjectVariable):
            typ, clock = value.python_type(), value.value
            slots = {None: _FORMAT_SLOTS, "s": _STR_SLOTS}.get(conv, ("__repr__",))
            guarded = self.check_format_slots(tx, value, slots)
            lookup = value.lookup_class_mro_attr
            defaults = all(lookup(n) is vars(object)[n] for n in slots)
            native = guarded and defaults and type(typ) is type
            if type(clock) is datetime.time or type(clock) is datetime.datetime:
                tz = generic_getattr(tx, value, "tzinfo")
                if not tz.is_constant_match(None):
                    # Even a builtin timezone can hold user-defined names and offsets.
                    zone = clock.tzinfo
                    if (
                        type(zone) is not datetime.timezone
                        or type(zone.utcoffset(None)) is not datetime.timedelta
                        or type(zone.tzname(None)) is not str
                        or not tz.source
                        or _method_identity_guards_filtered(tx)
                    ):
                        self.unsupported_format(value, "cannot defer a tzinfo callback")
                    install_guard(tz.source.make_guard(GuardBuilder.ID_MATCH))
                native = True
            elif typ is decimal.Decimal or typ is datetime.date:
                native = True
            if spec is not None and not native:
                return self._format_object(tx, value, spec, guarded, nonempty)
            if spec is not None and (spec_text := spec.guard_as_python_constant()):
                if typ in (datetime.date, datetime.time, datetime.datetime):
                    self._check_time_strftime(tx, value)
                if typ is decimal.Decimal and spec_text.endswith("N"):
                    self.unsupported_format(value, "deprecated Decimal format spec")
                # Validate before later fields or mutations, even if the result is discarded.
                self._format_call(tx, format, clock, spec_text)
        elif type(value) in (ListVariable, TupleVariable, ConstDictVariable):
            if spec is not None and not spec.is_constant_match(""):
                self.unsupported_format(value, "nonempty container format spec")
            with repr_guard(value) as recursive:
                opening, closing, entry = "[", "]", "{}"
                seq = value.items
                if type(value) is TupleVariable:
                    opening, closing = "(", ",)" if len(seq) == 1 else ")"
                elif type(value) is ConstDictVariable:
                    value.install_dict_order_guard(tx)
                    opening, closing, entry = "{{", "}}", "{}: {}"
                    seq = self._format_dict_items(value)
                if recursive:
                    return const(opening[0] + "..." + closing[-1])
                convert = "a" if conv == "a" else "r"
                items = [self._format_field(tx, v, conv=convert) for v in seq]
            count = len(items) // 2 if type(value) is ConstDictVariable else len(items)
            template = opening + ", ".join([entry] * count) + closing
            return render(
                tx, template, [self._format_piece(item) for item in items], {}
            )
        elif isinstance(value, variables.GetAttrVariable):
            obj = value.obj
            descriptors = (types.FunctionType, types.MethodDescriptorType)
            native = isinstance(obj, TensorVariable) and isinstance(
                mro_lookup(obj.python_type(), value.name), descriptors
            )
        else:
            typ = maybe_get_python_type(value)
            native = isinstance(value, ConstantVariable) or id(typ) in _FORMAT_ATOM_IDS
        if native:
            if spec is not None:
                return render(tx, "{0:{1}}", [value, spec], {})
            return render(tx, f"{{!{conv}}}", [value], {})
        if spec is not None:
            slot = mro_lookup(maybe_get_python_type(value), "__format__")
            if not spec.is_constant_match("") or slot is not object.__format__:
                self.unsupported_format(value, "cannot defer a formatting callback")
        text = (generic_str if conv in (None, "s") else generic_repr)(tx, value)
        if conv == "a":
            if isinstance(text, UserDefinedObjectVariable):
                raw = self._format_piece(text)
                # PyObject_ASCII returns the original repr when it is already ASCII.
                if raw.as_python_constant().isascii():
                    return text
                text = raw
            codec = [const("ascii"), const("backslashreplace")]
            encoded = text.call_method(tx, "encode", codec, {})
            return encoded.call_method(tx, "decode", [], {})
        return text

    def _expand_format(self, tx, template, args, kwargs):
        # CPython shares positional numbering across nested format specifications.
        position = 0
        auto, manual = "automatic field numbering", "manual field specification"
        render, const = StringFormatVariable.create, ConstantVariable.create
        call = functools.partial(self._format_call, tx)

        def parsed(items):
            return iter(lambda: call(next, items, None), None)

        def expand(template, depth):
            nonlocal position
            if depth == 0:
                raise_value_error(tx, "Max string recursion exceeded")
            parts: list[VariableTracker] = []
            for literal, name, spec, conv in parsed(_string.formatter_parser(template)):
                if literal:
                    parts.append(const(literal))
                if name is None:
                    continue
                key, path = call(_string.formatter_field_name_split, name)
                if key == "":
                    if position is None:
                        raise_value_error(tx, f"cannot switch from {manual} to {auto}")
                    key, position = position, position + 1
                elif isinstance(key, int):
                    if position:
                        raise_value_error(tx, f"cannot switch from {auto} to {manual}")
                    position = None
                if isinstance(key, int) and key >= len(args):
                    call(f"{{{key}}}".format, *args)  # CPython's positional index error
                values = args if isinstance(key, int) else kwargs
                field = call(operator.getitem, values, key)
                for is_attr, index in parsed(path):
                    if is_attr:
                        field = generic_getattr(tx, field, index)
                    else:
                        field = generic_getitem(tx, field, const(index))
                if conv in ("s", "r", "a"):
                    field = self._format_field(tx, field, conv=conv)
                elif conv and conv != "\0":
                    call(("{!" + conv + "}").format, None)
                fmt = expand(spec, depth - 1) if "{" in spec else const(spec)
                nonempty = bool(spec) and not spec.startswith("{")
                parts.append(self._format_field(tx, field, fmt, nonempty=nonempty))
            if not parts:
                return const("")
            last = parts[-1]
            if len(parts) == 1 and not isinstance(last, UserDefinedObjectVariable):
                return last
            pieces = [self._format_piece(part) for part in parts]
            if (
                isinstance(last, UserDefinedObjectVariable)
                and pieces[-1].as_python_constant()
            ):
                # CPython's writer returns a nonempty final field unchanged if its buffer is empty.
                prefix = pieces[:-1]
                if not any(
                    p.is_python_constant() and p.as_python_constant() for p in prefix
                ):
                    if not all(p.is_python_constant() for p in prefix):
                        self.unsupported_format(
                            last, "str subclass result depends on a dynamic prefix"
                        )
                    return last
            return render(tx, "{}" * len(pieces), pieces, {})

        return expand(template, 2)

    def call_format(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        if self.fn is str.format:
            if not args:
                raise_type_error(tx, "unbound method str.format() needs an argument")
            template, *fields = args
            if template.python_type() is str and (
                any(
                    isinstance(v, UserDefinedObjectVariable) and v.is_python_constant()
                    for v in itertools.chain(fields, kwargs.values())
                )
                or self.has_pending_format_slots(tx)
            ):
                return self._expand_format(
                    tx, template.guard_as_python_constant(), fields, kwargs
                )
            return StringFormatVariable.create(
                tx, template.as_python_constant(), fields, kwargs
            )
        no_keywords(tx, "format", kwargs)
        check_positional(tx, "format", len(args), 1, 2)
        spec = args[1] if len(args) == 2 else VariableTracker.build(tx, "")
        if not issubclass(spec.python_type(), str):
            msg = f"format() argument 2 must be str, not {spec.python_type_name()}"
            raise_type_error(tx, msg)
        if (
            isinstance(args[0], (UserDefinedObjectVariable, FakeIdVariable))
            and spec.python_type() is str
        ):
            return self._format_field(tx, args[0], spec)
        return pyobject_format(tx, args[0], spec)

    def call_id(
        self, tx: "InstructionTranslatorBase", *args: VariableTracker
    ) -> VariableTracker:
        if len(args) != 1:
            raise_observed_exception(
                TypeError,
                tx,
                args=[f"id() takes exactly one argument ({len(args)} given)"],
            )
        arg = args[0]

        real_id = arg.get_id(tx)
        if real_id is not None:
            if arg.source:
                guard_type = arg.get_id_guard_type()
                if guard_type is not None:
                    install_guard(arg.source.make_guard(guard_type))
            result = VariableTracker.build(tx, real_id)
        else:
            from .builder import SourcelessBuilder

            token = arg.identity_token() if type(arg) is TupleVariable else arg
            result = SourcelessBuilder.create_internal_fake_id(id(token), obj=arg)
        if (legacy := polyfills.copy.legacy_deepcopy) is not None:
            if tx.f_globals is legacy.__globals__ or isinstance(
                arg, (ConstDictVariable, ListVariable)
            ):
                scope = None
            elif real_id is not None and arg.source is not None:
                scope = get_item_source_base(arg.source)
            else:
                return result
            with contextlib.suppress(NotImplementedError):
                tx.output.deepcopy_id_types[result] = (arg.python_type(), scope)
        return result

    def call_deepcopy(
        self, tx: "InstructionTranslatorBase", x: VariableTracker
    ) -> VariableTracker:
        unimplemented(
            gb_type="copy.deepcopy()",
            context=f"copy.deepcopy({x})",
            explanation="Dynamo does not support copy.deepcopy()",
            hints=[
                "Avoid calling copy.deepcopy()",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def _comparison_with_tensor(
        self,
        tx: "InstructionTranslatorBase",
        left: VariableTracker,
        right: VariableTracker,
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy_cls
        from .tensor import supported_tensor_comparison_op_values

        op = self.fn

        if op in [operator.is_, operator.is_not]:
            is_result = (
                left.is_tensor()
                and right.is_tensor()
                and id(extract_fake_example_value(left.as_proxy().node))
                == id(extract_fake_example_value(right.as_proxy().node))
            )
            if op is operator.is_:
                return VariableTracker.build(tx, is_result)
            else:
                return VariableTracker.build(tx, not is_result)

        if op not in supported_tensor_comparison_op_values:
            unimplemented(
                gb_type="unsupported Tensor comparison op",
                context=f"{op.__name__}({left}, {right})",
                explanation=f"Dynamo does not support the comparison op {op.__name__} "
                f"with Tensor arguments {left}, {right}",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        if (
            isinstance(left, TensorVariable)
            and isinstance(right, TensorVariable)
            and (left.size and right.size) is not None
            and left.size != right.size
        ):
            try:
                torch.broadcast_shapes(left.size, right.size)
            except RuntimeError:
                # not broadcastable, can't be compared
                unimplemented(
                    gb_type="failed to broadcast when attempting Tensor comparison op",
                    context=f"{op.__name__}({left}, {right})",
                    explanation=f"Dynamo was unable to broad cast the arguments {left}, {right} "
                    f"when attempting to trace the comparison op {op.__name__}.",
                    hints=[*graph_break_hints.USER_ERROR],
                )
        tensor_cls = left if left.is_tensor() else right
        proxy = tx.output.create_proxy(
            "call_function", op, (left.as_proxy(), right.as_proxy()), {}
        )
        return wrap_fx_proxy_cls(
            type(tensor_cls),  # handle Ndarrays and Tensors
            tx,
            proxy,
        )

    def _comparison_with_symnode(
        self,
        tx: "InstructionTranslatorBase",
        left: VariableTracker,
        right: VariableTracker,
    ) -> VariableTracker:
        from .tensor import _richcompare_operand, supported_tensor_comparison_op_values

        op = self.fn

        if op not in supported_tensor_comparison_op_values:
            unimplemented(
                gb_type="unsupported SymNode comparison op",
                context=f"{op.__name__}({left}, {right})",
                explanation=f"Dynamo does not support the comparison op {op.__name__} "
                f"with SymNode arguments {left}, {right}",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

        # SymNodes are numeric (int/float/bool). The non-SymNode operand
        # must be a type that can participate in a traced numeric comparison.
        # Anything else (classes, DataPtrVariable, etc.) is a different type
        # entirely — the comparison result is known at compile time.
        if isinstance(left, SymNodeVariable):
            args = (left.as_proxy(), _richcompare_operand(right))
        else:
            args = (_richcompare_operand(left), right.as_proxy())
        if any(arg is NotImplemented for arg in args):
            # pyrefly: ignore [bad-argument-type]
            return VariableTracker.build(tx, op(object(), None))

        proxy = tx.output.create_proxy("call_function", op, args, {})
        return SymNodeVariable.create(
            tx,
            proxy,
            sym_num=None,
        )

    def call_xor(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_xor", "^")

    def call_ixor(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_xor", "nb_xor", "^=")

    def call_mul(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_multiply(tx, a, b)

    def call_imul(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_inplace_multiply(tx, a, b)

    def call_matmul(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_matrix_multiply(tx, a, b)

    def call_imatmul(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_inplace_matrix_multiply(tx, a, b)

    def call_sub(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_subtract", "-")

    def call_isub(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_subtract", "nb_subtract", "-=")

    def call_add(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_add(tx, a, b)

    def call_iadd(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return pynumber_inplace_add(tx, a, b)

    def call_and_(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_and", "&")

    def call_iand(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_and", "nb_and", "&=")

    def call_or_(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_or", "|")

    def call_ior(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_or", "nb_or", "|=")

    def call_lshift(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_lshift", "<<")

    def call_ilshift(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_lshift", "nb_lshift", "<<=")

    def call_rshift(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_rshift", ">>")

    def call_irshift(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_rshift", "nb_rshift", ">>=")

    def call_floordiv(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_floor_divide", "//")

    def call_ifloordiv(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_floor_divide", "nb_floor_divide", "//=")

    def call_truediv(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_true_divide", "/")

    def call_itruediv(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_true_divide", "nb_true_divide", "/=")

    def call_mod(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_op(tx, a, b, "nb_remainder", "%")

    def call_imod(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        return binary_iop(tx, a, b, "nb_inplace_remainder", "nb_remainder", "%=")

    def call_divmod(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker | None:
        # PyNumber_Divmod dispatches through the nb_divmod slot with no
        # in-place form. https://github.com/python/cpython/blob/3.13/Objects/abstract.c#L1056
        return binary_op(tx, a, b, "nb_divmod", "divmod()")

    def call_pow(
        self,
        tx: "InstructionTranslatorBase",
        a: VariableTracker,
        b: VariableTracker,
        c: VariableTracker | None = None,
    ) -> VariableTracker | None:
        return ternary_op(tx, a, b, c, "nb_power", "** or pow()")

    def call_ipow(
        self,
        tx: "InstructionTranslatorBase",
        a: VariableTracker,
        b: VariableTracker,
        c: VariableTracker | None = None,
    ) -> VariableTracker | None:
        return ternary_iop(tx, a, b, c, "nb_inplace_power", "nb_power", "**=")

    def call_not_(
        self, tx: "InstructionTranslatorBase", a: VariableTracker
    ) -> VariableTracker | None:
        if isinstance(a, SymNodeVariable):
            if a.python_type() is bool:
                return SymNodeVariable.create(
                    tx,
                    tx.output.create_proxy(
                        "call_function", torch.sym_not, *proxy_args_kwargs([a], {})
                    ),
                    sym_num=None,
                )
            return SymNodeVariable.create(
                tx,
                tx.output.create_proxy(
                    "call_function", operator.not_, *proxy_args_kwargs([a], {})
                ),
                sym_num=None,
            )

        # Mirrors PyObject_Not.
        # https://github.com/python/cpython/blob/v3.13.3/Objects/object.c#L1921-L1929
        result = generic_is_true(tx, a)
        if isinstance(result, SymNodeVariable):
            return self.call_not_(tx, result)
        return VariableTracker.build(tx, not result.as_python_constant())

    def call_contains(
        self, tx: "InstructionTranslatorBase", a: VariableTracker, b: VariableTracker
    ) -> VariableTracker:
        return pysequence_contains(tx, a, b)


class DictBuiltinVariable(TypeVariable):
    """Variable tracker for the `dict` builtin constructor."""

    _fn = dict

    def __init__(self, value: type = dict, **kwargs: Any) -> None:
        if value is not dict:
            raise AssertionError(f"DictBuiltinVariable value must be dict, got {value}")
        super().__init__(**kwargs)

    def __repr__(self) -> str:
        return "DictBuiltinVariable()"

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictBuiltinVariable.construct_dict(tx, *args, **kwargs)

    def fromkeys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "dict.fromkeys", kwargs)
        check_positional(tx, "fromkeys", len(args), 1, 2)
        # Mirrors the stored-hash fast path in CPython's _PyDict_FromKeys.
        if pyanydict_checkexact(args[0]) or pyanyset_checkexact(args[0]):
            if isinstance(args[0], ConstDictVariable):
                args[0].install_dict_order_guard(tx)
            keys = (
                args[0].fromkeys_keys(tx)
                if pyanyset_checkexact(args[0])
                else args[0].materialize_keys()
            )
            value = args[1] if len(args) == 2 else ConstantVariable.create(None)
            result = ConstDictVariable({}, mutation_type=ValueMutationNew())
            result.items = dict.fromkeys(keys, value)
            return result
        return DictBuiltinVariable.call_custom_dict_fromkeys(tx, self, *args)

    tp_methods = {
        "fromkeys": Method(fromkeys),
    }

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if args:
            # dict.__new__ (tp_new) ignores extra args — only the first
            # arg (the type) matters.  Pass init_args=[] so reconstruction
            # emits base_cls.__new__(cls) without extras.
            # https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L4735-L4768
            dict_vt = ConstDictVariable({}, mutation_type=ValueMutationNew())
            if isinstance(args[0], DictBuiltinVariable):
                return dict_vt
            return tx.output.side_effects.track_new_user_defined_object(
                self, args[0], [], tx=tx
            )
        return super().tp_new_impl(tx, args, kwargs)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if name == "__new__":
            return self.tp_new_impl(tx, args, kwargs)

        resolved_fn = getattr(dict, name, None)
        if isinstance(resolved_fn, types.WrapperDescriptorType):
            if not args:
                from .builder import VariableBuilder

                wrapper = VariableBuilder.create_internal_wrapper_descriptor(
                    resolved_fn, self
                )
                return wrapper.call_function(tx, args, kwargs)

            if not issubclass(args[0].python_type(), resolved_fn.__objclass__):
                raise_type_error(
                    tx,
                    f"descriptor '{name}' requires a 'dict' object "
                    f"but received a '{args[0].python_type_name()}'",
                )
        if resolved_fn is not None and resolved_fn in dict_methods:
            obj = args[0].realize()
            if isinstance(obj, ConstDictVariable):
                obj.check_base_dict_mutation(tx, name, args[1:], kwargs)
            if name in (
                *_RICH_CMP_DUNDERS,
                "__repr__",
                "__iter__",
                "__len__",
                "__or__",
                "__ror__",
            ):
                if not isinstance(obj, ConstDictVariable):
                    unimplemented(
                        gb_type="Unsupported builtin dictionary storage operation",
                        context=f"dict.{name} on {obj.python_type_name()}",
                        explanation="Dynamo cannot yet preserve builtin dictionary storage for this operation.",
                        hints=[],
                    )
                # Explicit dict slots bypass OrderedDict's linked-order behavior.
                slotdef = obj.lookup_slotdefs(name)
                if slotdef is None:
                    raise AssertionError(f"Missing dict slot for {name}")
                return slotdef.wrapper(
                    obj, tx, getattr(ConstDictVariable, slotdef.impl), args[1:], kwargs
                )
            if isinstance(obj, UserDefinedObjectVariable):
                return obj.call_base_method(tx, name, args[1:], kwargs)
            return obj.call_method(tx, name, args[1:], kwargs)

        return super().call_method(tx, name, args, kwargs)

    @staticmethod
    def construct_dict(
        tx: "InstructionTranslatorBase",
        /,
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> ConstDictVariable:
        result = ConstDictVariable({}, mutation_type=ValueMutationNew())
        result.tp_init_impl(tx, list(args), kwargs)
        return result

    @staticmethod
    def call_custom_dict_fromkeys(
        tx: "InstructionTranslatorBase",
        user_cls: VariableTracker,
        /,
        *args: VariableTracker,
    ) -> VariableTracker:
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.dict_fromkeys),
            [user_cls, *args],
            {},
        )


class FrozenDictBuiltinVariable(TypeVariable):
    if torch._has_frozendict:
        _fn = torch._frozendict

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "variables.FrozenDictVariable":
        check_positional(tx, "frozendict", len(args), 0, 1)
        if len(args) == 1 and pyfrozendict_checkexact(args[0]) and not kwargs:
            return args[0]
        storage = ConstDictVariable({}, mutation_type=ValueMutationNew())
        storage.dict_update(tx, args, kwargs, container_name="frozendict")
        return variables.FrozenDictVariable.create(storage)

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not args:
            raise_type_error(tx, "frozendict.__new__(): not enough arguments")
        receiver_type = args[0].python_type()
        if not issubclass(receiver_type, type):
            source = TypeSource(args[0].source) if args[0].source else None
            name = guarded_type_name(tx, receiver_type, source)
            raise_type_error(
                tx,
                f"frozendict.__new__(X): X is not a type object ({name})",
            )
        cls = args[0].as_python_constant()
        if not issubclass(cls, self._fn):
            name = guarded_type_name(tx, cls, args[0].source)
            raise_type_error(
                tx,
                f"frozendict.__new__({name}): {name} is not a subtype of frozendict",
            )
        result = self.call_function(tx, args[1:], kwargs)
        if not isinstance(result, variables.FrozenDictVariable):
            raise AssertionError(f"Expected FrozenDictVariable, got {type(result)}")
        if cls is self._fn:
            return variables.FrozenDictVariable.create(result.storage)
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], [result], tx=tx
        )

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if name == "__class_getitem__":
            no_keywords(tx, "frozendict.__class_getitem__", kwargs)
            check_positional(tx, name, len(args), 1, 1)
            # Bypass builtin classification for typing semantics.  # noqa: RVT001
            return variables.TypingVariable(self._fn).mp_subscript_impl(tx, args[0])
        if name == "__new__":
            return self.tp_new_impl(tx, args, kwargs)

        if name == "fromkeys":
            return self.fromkeys(tx, args, kwargs)
        return super().call_method(tx, name, args, kwargs)

    def fromkeys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        cls: VariableTracker | None = None,
    ) -> VariableTracker:
        no_keywords(tx, "frozendict.fromkeys", kwargs)
        check_positional(tx, "fromkeys", len(args), 1, 2)
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.frozendict_fromkeys),
            [self if cls is None else cls, *args],
            kwargs,
        )


class IterBuiltinVariable(BuiltinVariable):
    """Variable tracker for the `iter` builtin."""

    def __init__(self, value: Any = iter, **kwargs: Any) -> None:
        if value is not iter:
            raise AssertionError(f"IterBuiltinVariable value must be iter, got {value}")
        super().__init__(value, **kwargs)

    def __repr__(self) -> str:
        return "IterBuiltinVariable()"

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Python/bltinmodule.c#L1666-L1682

        if not args:
            raise_observed_exception(
                TypeError,
                tx,
                args=["iter expected at least 1 argument, got 0"],
            )

        if len(args) == 1:
            return generic_getiter(tx, args[0])
        else:
            from .builder import SourcelessBuilder

            return SourcelessBuilder.create_internal_user_function(
                polyfills.builtins.callable_iterator
            ).call_function(tx, args, kwargs)


class GetAttrBuiltinVariable(BuiltinVariable):
    """Variable tracker for the `getattr` builtin."""

    def __init__(self, value: Any = getattr, **kwargs: Any) -> None:
        if value is not getattr:
            raise AssertionError(
                f"GetAttrBuiltinVariable value must be getattr, got {value}"
            )
        super().__init__(value, **kwargs)

    def __repr__(self) -> str:
        return "GetAttrBuiltinVariable()"

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .lazy import LazyVariableTracker

        if any(isinstance(a, LazyVariableTracker) for a in args):
            args = [
                a.realize() if isinstance(a, LazyVariableTracker) else a for a in args
            ]
        no_keywords(tx, "getattr", kwargs)
        check_positional(tx, "getattr", len(args), 2, 3)
        try:
            fold_constant = False
            if args[1].is_python_constant():
                name = args[1].as_python_constant()
                fold_constant = (
                    isinstance(name, str)
                    and _is_skipped_constant_property(tx, args[0], name)
                    and check_unspec_or_constant_args(args, kwargs)
                )
            if not fold_constant:
                return self._call_getattr(tx, args, kwargs)
        except Unsupported:
            # Do not retry a dict read on a fresh constant partial.
            if isinstance(args[0], variables.FunctoolsPartialVariable) and args[
                1
            ].is_constant_match("__dict__"):
                raise
            # Replicate the constant-fold fallback from BuiltinVariable._make_handler:
            # if all args are python constants, evaluate getattr() directly rather
            # than propagating a graph break from tp_getattro_impl.
            if not check_unspec_or_constant_args(args, kwargs):
                raise
            obj = args[0]
            if isinstance(
                obj, variables.UserDefinedClassVariable
            ) and obj.getattr_needs_tracing(tx, args[1].as_python_constant()):
                raise
        return self._call_constant_getattr(tx, args)

    def _call_constant_getattr(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
    ) -> VariableTracker:
        try:
            result = getattr(*[a.as_python_constant() for a in args])
        except AttributeError:
            raise_observed_exception(AttributeError, tx)
            raise
        except AsPythonConstantNotImplementedError:
            raise
        except Exception as exc:
            raise_observed_exception(type(exc), tx, args=list(exc.args))
            raise
        return VariableTracker.build(tx, result)

    def _call_getattr(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        obj = args[0]
        name_var = args[1]
        default = args[2] if len(args) > 2 else _NO_DEFAULT

        if not name_var.is_python_constant():
            unimplemented(
                gb_type="getattr() with non-constant name argument",
                context=f"getattr({obj}, {name_var}, {default})",
                explanation="getattr() with non-constant name argument is not supported",
                hints=["Ensure the name argument of getattr() is a string"],
            )

        name = name_var.as_python_constant()
        if not isinstance(name, str):
            type_name = name_var.python_type_name()
            raise_type_error(tx, f"attribute name must be string, not '{type_name}'")
        return generic_getattr(tx, obj, name, default)


class HasAttrBuiltinVariable(BuiltinVariable):
    """Variable tracker for the `hasattr` builtin."""

    def __init__(self, value: Any = hasattr, **kwargs: Any) -> None:
        if value is not hasattr:
            raise AssertionError(
                f"HasAttrBuiltinVariable value must be hasattr, got {value}"
            )
        super().__init__(value, **kwargs)

    def __repr__(self) -> str:
        return "HasAttrBuiltinVariable()"

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: Sequence[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .lazy import LazyVariableTracker

        if any(isinstance(a, LazyVariableTracker) for a in args):
            args = [
                a.realize() if isinstance(a, LazyVariableTracker) else a for a in args
            ]
        if len(args) != 2 or kwargs:
            raise_observed_exception(TypeError, tx)
        from .object_protocol import generic_hasattr

        obj, attr = args
        return generic_hasattr(tx, obj, attr)


class SetAttrBuiltinVariable(BuiltinVariable):
    """Variable tracker for the `setattr` builtin."""

    def __init__(self, value: Any = setattr, **kwargs: Any) -> None:
        if value is not setattr:
            raise AssertionError(
                f"SetAttrBuiltinVariable value must be setattr, got {value}"
            )
        super().__init__(value, **kwargs)

    def __repr__(self) -> str:
        return "SetAttrBuiltinVariable()"

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: Sequence[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .object_protocol import generic_setattr

        no_keywords(tx, "setattr", kwargs)
        check_positional(tx, "setattr", len(args), 3, 3)
        obj, name_var, val = args
        return generic_setattr(tx, obj, name_var, val)


class ListBuiltinVariable(TypeVariable):
    """Variable tracker for the `list` builtin constructor."""

    _fn = list

    def __init__(self, value: type = list, **kwargs: Any) -> None:
        if value is not list:
            raise AssertionError(f"ListBuiltinVariable value must be list, got {value}")
        super().__init__(**kwargs)

    def __repr__(self) -> str:
        return "ListBuiltinVariable()"

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/listobject.c#L1265-L1287
        no_keywords(tx, "list", kwargs)
        check_positional(tx, "list", len(args), 0, 1)
        if len(args) == 0:
            return ListVariable([], mutation_type=ValueMutationNew())

        obj = args[0]
        if obj.source and not is_constant_source(obj.source):
            if isinstance(obj, TupleIteratorVariable):
                install_guard(obj.source.make_guard(GuardBuilder.TUPLE_ITERATOR_LEN))
            elif not isinstance(
                obj,
                (variables.IteratorVariable, variables.LocalGeneratorObjectVariable),
            ):
                # An OrderedSet's key order is already guarded through the
                # ``_dict`` source VariableBuilder registers; the object itself
                # is not a dict and the guard manager would reject it.
                if isinstance(obj, (ConstDictVariable, variables.DictKeySetVariable)):
                    tx.output.guard_on_key_order.add(obj.source)
                if isinstance(obj, variables.MappingProxyVariable):
                    install_guard(
                        obj.source.make_guard(GuardBuilder.MAPPING_KEYS_CHECK)
                    )
                # Frozendict keys and length are guarded through its items snapshot.
                elif (
                    not isinstance(
                        obj,
                        (
                            variables.UnspecializedNNModuleVariable,
                            variables.FrozenDictVariable,
                        ),
                    )
                    # len() raises on 0-d tensors.
                    and not (isinstance(obj, TensorVariable) and obj.ndim == 0)
                    and (
                        obj.tp_as_sequence.sq_length is not None
                        or obj.tp_as_mapping.mp_length is not None
                    )
                ):
                    # Iterables need not be Sized. Unsized user-defined objects
                    # are guarded through the state read while tracing iteration.
                    install_guard(obj.source.make_guard(GuardBuilder.SEQUENCE_LENGTH))

        lst = ListVariable([], mutation_type=ValueMutationNew())
        lst.call_method(tx, "extend", [args[0]], {})
        return lst

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ListBuiltinVariable is always the `__new__`-found-on receiver for
        # list; construction itself lives on ListVariable.
        # pyrefly: ignore[bad-argument-type]
        return ListVariable.tp_new_impl(self, tx, args, kwargs)


def constant_fold(
    fn: Callable[..., object],
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if not check_unspec_or_constant_args(args, kwargs):
        unimplemented(
            gb_type="constant_fold on non-constant arguments",
            context=f"{fn.__name__}(*{args}, **{kwargs})",
            explanation=f"Dynamo only evaluates {fn.__name__}() at trace time when all arguments are constants.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )
    try:
        res = fn(
            *(a.as_python_constant() for a in args),
            **{k: v.as_python_constant() for k, v in kwargs.items()},
        )
    except Exception as e:
        raise_observed_exception(type(e), tx, args=list(e.args))
    return VariableTracker.build(tx, res)


def _constant_fold_classmethod(name: str) -> Method:
    """tp_methods entry for a classmethod of a builtin type (e.g. int.from_bytes)
    that is evaluated at trace time on constant arguments."""

    def handler(
        self: "TypeVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return constant_fold(getattr(self._fn, name), tx, args, kwargs)

    return Method(handler)


def _constant_fold_on_unsupported(
    call_function: Callable[..., VariableTracker],
) -> Callable[..., VariableTracker]:
    """If the modeled path graph breaks on constant arguments, evaluate the call
    at trace time instead (e.g. int() of a pybind11 enum, whose C __int__ has no
    model)."""

    @functools.wraps(call_function)
    def wrapper(
        self: "TypeVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        try:
            return call_function(self, tx, args, kwargs)
        except Unsupported as exc:
            if not check_unspec_or_constant_args(args, kwargs):
                raise
            exc.remove_from_stats()
        return constant_fold(self._fn, tx, args, kwargs)

    return wrapper


class ByteArrayBuiltinVariable(TypeVariable):
    """Variable tracker for the `bytearray` builtin constructor."""

    _fn = bytearray

    def __init__(self, value: type = bytearray, **kwargs: Any) -> None:
        if value is not bytearray:
            raise AssertionError(
                f"ByteArrayBuiltinVariable value must be bytearray, got {value}"
            )
        super().__init__(**kwargs)

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # bytearray is mutable: __new__ is not the constructor.
        return VariableTracker.tp_new_impl(self, tx, args, kwargs)

    def __repr__(self) -> str:
        return "ByteArrayBuiltinVariable()"

    def maketrans(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not check_constant_args(args, kwargs):
            return None
        try:
            table = bytearray.maketrans(
                *(arg.as_python_constant() for arg in args),
                **{key: val.as_python_constant() for key, val in kwargs.items()},
            )
        except (TypeError, ValueError) as exc:
            raise_observed_exception(type(exc), tx, args=list(exc.args))
        return VariableTracker.build(tx, table)

    tp_methods = {
        "maketrans": Method(maketrans),
        "fromhex": _constant_fold_classmethod("fromhex"),
    }

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if len(args) == 0 and not kwargs:
            return VariableTracker.build(tx, bytearray())

        if kwargs or len(args) >= 2:
            if not all(a.is_python_constant() for a in args) or not all(
                v.is_python_constant() for v in kwargs.values()
            ):
                raise_type_error(tx, "bytearray() takes only constant arguments")
            return constant_fold(self._fn, tx, args, kwargs)

        arg = args[0]

        if arg.is_python_constant():
            return constant_fold(self._fn, tx, args, kwargs)

        try:
            unpacked = arg.unpack_var_sequence(tx)
            values = [v.as_python_constant() for v in unpacked]
            return VariableTracker.build(tx, bytearray(values))
        except NotImplementedError:
            pass

        unimplemented(
            gb_type="bytearray constructor",
            context=f"arg type: {type(arg).__name__}",
            explanation="Dynamo cannot trace bytearray() with this argument type.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )


class IntBuiltinVariable(TypeVariable):
    _fn = int

    tp_methods = {
        "from_bytes": _constant_fold_classmethod("from_bytes"),
    }

    @_constant_fold_on_unsupported
    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # int(x=0, /, base=10)
        base = kwargs.get("base")
        for name in kwargs:
            if name != "base":
                raise_type_error(
                    tx, f"int() got an unexpected keyword argument '{name}'"
                )
        if len(args) > 2:
            raise_type_error(tx, f"int expected at most 2 arguments, got {len(args)}")
        if len(args) + (base is not None) > 2:
            raise_type_error(
                tx, f"int() takes at most 2 arguments ({len(args) + 1} given)"
            )
        if not args:
            if base is not None:
                raise_type_error(tx, "int() missing string argument")
            return ConstantVariable.create(0)
        if len(args) == 2:
            base = args[1]
        if base is None:
            return pynumber_int(tx, args[0])
        res = pylong_from_base(tx, args[0], base)
        if res is None:
            unimplemented(
                gb_type="int() with a base on non-constant arguments",
                context=f"int({args[0]}, {base})",
                explanation="Dynamo only traces int(x, base) when x and base are constants.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return res


class FloatBuiltinVariable(TypeVariable):
    _fn = float

    tp_methods = {"fromhex": _constant_fold_classmethod("fromhex")}
    if sys.version_info >= (3, 14):
        tp_methods["from_number"] = _constant_fold_classmethod("from_number")

    @_constant_fold_on_unsupported
    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "float", kwargs)
        check_positional(tx, "float", len(args), 0, 1)
        if not args:
            return ConstantVariable.create(0.0)
        return pynumber_float(tx, args[0])


class ComplexBuiltinVariable(TypeVariable):
    _fn = complex

    if sys.version_info >= (3, 14):
        tp_methods = {"from_number": _constant_fold_classmethod("from_number")}

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return constant_fold(self._fn, tx, args, kwargs)


class BoolBuiltinVariable(TypeVariable):
    _fn = bool

    tp_methods = {
        "from_bytes": _constant_fold_classmethod("from_bytes"),
    }

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "bool", kwargs)
        check_positional(tx, "bool", len(args), 0, 1)
        if not args:
            return ConstantVariable.create(False)
        # bool(a) on a lazy constant stays lazy; generic_is_true would realize
        # it and guard on its value.
        result = _try_computed_lazy_constant(bool, args)
        if result is not None:
            return result
        # Emulate PyBool_Type.tp_vectorcall which boils down to PyObject_IsTrue.
        return generic_is_true(tx, args[0])


class StrBuiltinVariable(TypeVariable):
    _fn = str

    tp_methods = {
        "maketrans": _constant_fold_classmethod("maketrans"),
    }

    @_constant_fold_on_unsupported
    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not args and not kwargs:
            return ConstantVariable.create("")
        if len(args) == 1 and not kwargs:
            # str(a) on a lazy constant stays lazy; generic_str would realize
            # it and guard on its value.
            result = _try_computed_lazy_constant(str, args)
            if result is not None:
                return result
            return generic_str(tx, args[0])
        return constant_fold(self._fn, tx, args, kwargs)


class BytesBuiltinVariable(TypeVariable):
    _fn = bytes

    tp_methods = {
        "fromhex": _constant_fold_classmethod("fromhex"),
    }

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not args and not kwargs:
            return ConstantVariable.create(b"")
        return constant_fold(self._fn, tx, args, kwargs)


class TupleBuiltinVariable(TypeVariable):
    _fn = tuple

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # pyrefly: ignore[bad-argument-type]
        return TupleVariable.tp_new_impl(self, tx, args, kwargs)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/main/Objects/abstract.c#L2004-L2078
        no_keywords(tx, "tuple", kwargs)
        check_positional(tx, "tuple", len(args), 0, 1)
        if len(args) == 0:
            return TupleVariable([], mutation_type=ValueMutationNew())

        obj = args[0]
        if isinstance(obj, TupleVariable) and obj.python_type() is tuple:
            # CPython: tuple(exact_tuple) returns the same object, no copy.
            return obj

        items = unpack_iterable(tx, args[0])
        return TupleVariable(items, mutation_type=ValueMutationNew())

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if name == "__new__":
            return self.tp_new_impl(tx, args, kwargs)
        return super().call_method(tx, name, args, kwargs)


class SetBuiltinVariable(TypeVariable):
    _fn = set

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # pyrefly: ignore[bad-argument-type]
        return SetVariable.tp_new_impl(self, tx, args, kwargs)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/main/Objects/setobject.c#L2708-L2735
        # CPython set_init rejects keywords before unpacking positional args, so
        # set(a=1) and set().__init__(a=1) both raise regardless of arg count.
        no_keywords(tx, "set", kwargs)
        check_positional(tx, "set", len(args), 0, 1)
        if len(args) == 0:
            return variables.SetVariable(set(), mutation_type=ValueMutationNew())

        if pyanyset_check(args[0]):
            s = SetVariable(args[0].items, mutation_type=ValueMutationNew())
            s.record_set_copy(tx, args[0])
            return s
        s = SetVariable([], mutation_type=ValueMutationNew())
        s.call_method(tx, "update", [args[0]], kwargs)
        if type(args[0]) in (ListVariable, TupleVariable) or (
            isinstance(args[0], ConstantVariable) and type(args[0].value) is str
        ):
            s.sequential_version = dict_version(s.items)
        return s


class FrozenSetBuiltinVariable(TypeVariable):
    _fn = frozenset

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # pyrefly: ignore[bad-argument-type]
        return FrozensetVariable.tp_new_impl(self, tx, args, kwargs)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "frozenset", kwargs)
        check_positional(tx, "frozenset", len(args), 0, 1)
        if len(args) == 0:
            return variables.FrozensetVariable(set(), mutation_type=ValueMutationNew())

        if istype(args[0], variables.FrozensetVariable):
            # CPython: frozenset(existing_frozenset) returns the same object.
            return args[0]

        # Reuse existing HashableTracker keys from a set/frozenset/dict operand
        # instead of re-hashing, mirroring CPython's set_update_internal fast
        # path (do-not-rehash-dict-keys).
        if isinstance(args[0], variables.ConstDictVariable):
            name = strip_local_scope(args[0].source.name) if args[0].source else "dict"
            args[0].install_dict_order_guard(
                tx,
                recompile_hint=(
                    f"`frozenset({name})` reused `{name}`'s cached key hashes while tracing, "
                    "matching CPython's dict-to-set fast path. The traced snapshot cannot "
                    "discover a newly added key, and it guards insertion order because the "
                    "resulting frozenset's concrete iteration order can depend on it. Keep the "
                    "key set and order stable to avoid this recompile."
                ),
            )
            items = list(args[0].materialize_keys())
        elif pyfrozendict_checkexact(args[0]):
            items = list(args[0].materialize_keys())
        elif isinstance(
            args[0],
            (
                variables.SetVariable,
                variables.FrozensetVariable,
                variables.DictKeySetVariable,
                variables.OrderedSetVariable,
            ),
        ):
            items = list(args[0].items.keys())
        else:
            items = unpack_iterable(tx, args[0])
        result = FrozensetVariable(items, mutation_type=ValueMutationNew())
        if type(args[0]) in (ListVariable, TupleVariable) or (
            isinstance(args[0], ConstantVariable) and type(args[0].value) is str
        ):
            result.sequential_version = dict_version(result.items)
        elif pyanydict_checkexact(args[0]) and len(result.items) == len(items):
            result.dict_seed_size = len(items)
            if pyfrozendict_checkexact(
                args[0]
            ) or not tx.output.side_effects.is_modified(args[0]):
                result.seed_mapping = args[0]
        elif pyanyset_check(args[0]):
            result.record_set_copy(tx, args[0])
        elif isinstance(args[0], variables.ConstDictVariable):
            result.insertion_history = None
        return result


# pyrefly: ignore [deprecated]
@contextlib.contextmanager
def dynamo_disable_grad(tx: "InstructionTranslatorBase") -> typing.Iterator[None]:
    from . import GradModeVariable

    gmv = GradModeVariable.create(tx, False)
    try:
        gmv.enter(tx)
        yield
    finally:
        gmv.exit(tx)
