"""Dynamo's variables for the builtin types and functions that have a class of their own, such as ``int``, ``tuple`` and ``frozenset``."""

import functools
import sys
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from .. import graph_break_hints, variables
from ..exc import raise_observed_exception, raise_type_error, unimplemented, Unsupported
from ..guards import strip_local_scope
from ..utils import (
    check_constant_args,
    check_positional,
    check_unspec_or_constant_args,
    istype,
    no_keywords,
    unpack_iterable,
)
from ._builtin_type import TypeVariable
from .base import Method, ValueMutationNew, VariableTracker
from .builtin import _try_computed_lazy_constant, constant_fold
from .constant import ConstantVariable
from .object_protocol import (
    generic_is_true,
    generic_str,
    pylong_from_base,
    pynumber_float,
    pynumber_int,
)
from .sets import FrozensetVariable, SetVariable
from .tuples import TupleVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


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
