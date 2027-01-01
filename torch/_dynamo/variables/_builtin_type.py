"""TypeVariable, Dynamo's variable for builtin types such as ``dict`` or ``int``, and the base class of BuiltinVariable."""

import gc
from typing import Any, TYPE_CHECKING

import torch

from .. import graph_break_hints, variables
from ..exc import raise_observed_exception, raise_type_error, unimplemented
from ..guards import GuardBuilder, install_guard
from ..source import (
    AttrSource,
    GetItemSource,
    Source,
    TypeDictSource,
    TypeMROSource,
    TypeSource,
)
from ..utils import check_positional, is_torch_class
from .base import (
    GetSet,
    Member,
    Method,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    unmodeled_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable
from .dicts import ConstDictVariable
from .object_protocol import (
    _resolve_descriptor_get,
    generic_repr,
    generic_str,
    mro_lookup,
    object_generic_setattr,
    Py_TPFLAGS_HEAPTYPE,
    python_constant_richcompare_impl,
    raise_if_immutable_type,
    type_init,
    type_is_immutable,
)
from .tuples import TupleVariable
from .user_defined import _CONSTANT_BASE_TYPES, is_data_descriptor


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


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

    def tp_setattro_impl(
        self,
        tx: "InstructionTranslatorBase",
        name: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # type_setattro. type.__setattr__(cls, ...) calls this unbound with a
        # non-TypeVariable self (e.g. a UDCV), so avoid super(). BuiltinVariable
        # also wraps builtin functions, which are not types.
        if self.is_python_constant() and isinstance(self.as_python_constant(), type):
            raise_if_immutable_type(tx, self.as_python_constant(), name)
        return object_generic_setattr(tx, self, name, value)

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

    # type_methods[] type___prepare__: a classmethod that ignores its arguments
    def _type_prepare(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return ConstDictVariable({}, mutation_type=ValueMutationNew())

    def _type_mro(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        cls = self.as_python_constant()
        if type(cls) is not type or not type_is_immutable(cls):
            return None
        # type_set_bases rejects immutable types, so __mro__ equals type.mro(cls).
        items = self._type_get_mro(tx).items
        return variables.ListVariable(list(items), mutation_type=ValueMutationNew())

    tp_methods = {
        "__instancecheck__": Method(_type_instancecheck),
        "__subclasscheck__": Method(_type_subclasscheck),
        "__prepare__": Method(_type_prepare),
        "mro": Method(_type_mro),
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
        init_args = args[1:]
        if fn in _CONSTANT_BASE_TYPES:
            # The subtype stores the value T(*args, **kwargs) converts to (via
            # __str__, __index__, base=, encoding=, ...).
            init_args = [self.call_function(tx, args[1:], kwargs)]
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], init_args, tx=tx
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
    def _type_get_mro(self, tx: "InstructionTranslatorBase") -> TupleVariable:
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
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        fn = self.as_python_constant()
        source = self.source and AttrSource(self.source, name)
        try:
            attr = getattr(fn, name)
        except AttributeError as e:
            raise_observed_exception(
                AttributeError,
                tx,
                args=list(e.args),
                kwargs={"name": ConstantVariable.create(name), "obj": self},
            )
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
