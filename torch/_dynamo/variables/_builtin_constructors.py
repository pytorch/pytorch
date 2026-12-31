"""Dynamo's variables for the builtin types and functions that have a class of their own, such as ``dict``, ``int``, ``iter`` and ``getattr``."""

import functools
import sys
from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING

from .. import config, graph_break_hints, polyfills, variables
from ..exc import (
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    unimplemented,
    Unsupported,
)
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import is_constant_source
from ..utils import (
    check_constant_args,
    check_positional,
    check_unspec_or_constant_args,
    dict_methods,
    istype,
    no_keywords,
    unpack_iterable,
)
from ._builtin_type import TypeVariable
from .base import (
    AsPythonConstantNotImplementedError,
    Method,
    ValueMutationNew,
    VariableTracker,
)
from .builtin import _try_computed_lazy_constant, BuiltinVariable, constant_fold
from .constant import ConstantVariable
from .dicts import ConstDictVariable
from .lists import ByteArrayVariable, ListVariable
from .object_protocol import (
    _is_skipped_constant_property,
    _NO_DEFAULT,
    generic_getattr,
    generic_getiter,
    generic_is_true,
    generic_str,
    maybe_get_python_type,
    pyanyset_checkexact,
    pydict_checkexact,
    pyiter_next_or_none,
    pylong_from_base,
    pynumber_float,
    pynumber_index,
    pynumber_int,
    vt_is_iterable,
)
from .sets import FrozensetVariable, SetVariable
from .tensor import TensorVariable
from .tuples import TupleIteratorVariable, TupleVariable
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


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
        return DictBuiltinVariable.call_custom_dict(tx, dict, *args, **kwargs)

    def fromkeys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "dict.fromkeys", kwargs)
        check_positional(tx, "fromkeys", len(args), 1, 2)
        # Mirrors the stored-hash fast path in CPython's _PyDict_FromKeys.
        if pydict_checkexact(args[0]) or pyanyset_checkexact(args[0]):
            value = args[1] if len(args) == 2 else ConstantVariable.create(None)
            return ConstDictVariable(
                dict.fromkeys(args[0].items.keys(), value),  # type: ignore[arg-type]
                mutation_type=ValueMutationNew(),
            )
        return DictBuiltinVariable.call_custom_dict_fromkeys(tx, self, *args, **kwargs)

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
        if resolved_fn is not None and resolved_fn in dict_methods:
            obj = args[0].realize()
            if name == "__repr__":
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
    def call_custom_dict(
        tx: "InstructionTranslatorBase",
        user_cls: type,
        /,
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        args_list = list(args)
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.construct_dict),
            [VariableTracker.build(tx, user_cls), *args_list],
            kwargs,
        )

    @staticmethod
    def call_custom_dict_fromkeys(
        tx: "InstructionTranslatorBase",
        user_cls: VariableTracker,
        /,
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.dict_fromkeys),
            [user_cls, *args],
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
        obj = args[0]
        if (
            tx.output.side_effects.deleted_globals_by_dict
            and isinstance(obj, variables.PythonModuleVariable)
            and args[1].is_python_constant()
        ):
            # Mirrors _load_attr: the constant fold below reads the real module.
            name = args[1].as_python_constant()
            if isinstance(name, str) and (
                name == "__dict__"
                or not tx.output.side_effects.has_pending_mutation_of_attr(obj, name)
            ):
                tx.output.check_deleted_global_access(
                    obj.value.__dict__, None if name == "__dict__" else name
                )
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
        no_keywords(tx, "hasattr", kwargs)
        check_positional(tx, "hasattr", len(args), 2, 2)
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
                elif (
                    not isinstance(obj, variables.UnspecializedNNModuleVariable)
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
        # bytearray([source[, encoding[, errors]]])
        # https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        if not args and not kwargs:
            return VariableTracker.build(tx, bytearray())

        if not args and len(kwargs) == 1 and "source" in kwargs:
            arg = kwargs["source"]
        elif kwargs or len(args) >= 2:
            return constant_fold(self._fn, tx, args, kwargs)
        else:
            arg = args[0]

        if isinstance(arg, ByteArrayVariable):
            return VariableTracker.build(tx, bytearray(arg.data))

        if arg.tp_iternext is None and arg.is_python_constant():
            return constant_fold(self._fn, tx, [arg], {})

        # CPython checks PyIndex_Check before buffer protocol and iteration.
        if arg.tp_as_number.nb_index is not None:
            idx = pynumber_index(tx, arg)
            if not idx.is_python_constant():
                unimplemented(
                    gb_type="bytearray constructor",
                    context=f"arg type: {type(arg).__name__}",
                    explanation="Dynamo cannot trace bytearray() with this argument type.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            return constant_fold(self._fn, tx, [idx], {})

        # Leave non-constant buffer-protocol objects (e.g. memoryview, array,
        # PEP 688 __buffer__) to eager rather than falling through to iteration.
        arg_type = maybe_get_python_type(arg)
        if arg_type is not None and hasattr(arg_type, "__buffer__"):
            unimplemented(
                gb_type="bytearray constructor",
                context=f"arg type: {type(arg).__name__}",
                explanation="Dynamo cannot trace bytearray() with this argument type.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

        if not vt_is_iterable(arg):
            raise_type_error(
                tx, f"cannot convert '{arg.python_type_name()}' object to bytearray"
            )

        out = bytearray()
        iterator = generic_getiter(tx, arg)
        while True:
            # Host-side loop with no resumable frame.
            with config.patch(nested_graph_breaks=False):
                item = pyiter_next_or_none(tx, iterator)
                if item is None:
                    break
                item = pynumber_index(tx, item)
            if not item.is_python_constant():
                unimplemented(
                    gb_type="bytearray constructor",
                    context=f"arg type: {type(arg).__name__}",
                    explanation="Dynamo cannot trace bytearray() with this argument type.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            value = item.as_python_constant()
            if not 0 <= value < 256:
                raise_value_error(tx, "byte must be in range(0, 256)")
            out.append(value)
        return VariableTracker.build(tx, out)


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
        if name == "__new__" and len(args) == 2 and not kwargs:
            if isinstance(args[0], TupleBuiltinVariable):
                init_args = unpack_iterable(tx, args[1])
                return variables.TupleVariable(
                    init_args, mutation_type=ValueMutationNew()
                )
            return tx.output.side_effects.track_new_user_defined_object(
                self, args[0], args[1:], tx=tx
            )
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

        s = SetVariable([], mutation_type=ValueMutationNew())
        s.call_method(tx, "update", [args[0]], kwargs)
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
        if isinstance(
            args[0],
            (
                variables.SetVariable,
                variables.FrozensetVariable,
                variables.DictKeySetVariable,
                variables.OrderedSetVariable,
                variables.ConstDictVariable,
            ),
        ):
            items = list(args[0].items.keys())
        else:
            items = unpack_iterable(tx, args[0])
        return FrozensetVariable(items, mutation_type=ValueMutationNew())
