"""The wrappers of Dynamo's slotdefs table: each adapts a generic call of a
dunder method, `(self, tx, func, args, kwargs)`, to the arity and operand order
of the VariableTracker slot method `func`, like the wrap_* functions that
CPython's slotdefs[] table names in Objects/typeobject.c."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import graph_break_hints
from ..exc import raise_type_error, unimplemented
from ..utils import check_num_args, check_positional


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..symbolic_convert import InstructionTranslatorBase
    from .base import VariableTracker


def _wrap_unaryfunc(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 0)
    return func(self, tx)


def _wrap_hashfunc(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., tuple[int, bool]],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 0)
    from .builder import SourcelessBuilder
    from .constant import ConstantVariable, FakeValueKind

    h, is_fake = func(self, tx)
    if is_fake and self.source is not None:
        # A folded identity hash has no guard, so comparing it could go stale.
        unimplemented(
            gb_type="Identity-based __hash__ escapes to user code",
            context=f"{self}.__hash__()",
            explanation="Dynamo cannot guard an identity-based hash, so its value could go stale.",
            hints=[
                "Use hash(x) if calling x's own hash implementation is intended.",
                *graph_break_hints.SUPPORTABLE,
            ],
        )
    if is_fake:
        return SourcelessBuilder.create_internal_fake_id(h, kind=FakeValueKind.HASH)
    return ConstantVariable.create(h)


def _wrap_binaryfunc(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 1)
    other = args[0]
    return func(self, tx, other)


def _wrap_binaryfunc_r(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # Reflected binary op (``__radd__``): same impl, operands from the right.
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 1)
    other = args[0]
    return func(self, tx, other, reverse=True)


def _wrap_ternaryfunc(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # __pow__ is binary or ternary: ``x.__pow__(y)`` or ``x.__pow__(y, z)`` (mod).
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_positional(tx, "", len(args), 1, 2)
    z = args[1] if len(args) == 2 else None
    return func(self, tx, args[0], z)


def _wrap_ternaryfunc_r(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # Reflected __rpow__: operands from the right.
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_positional(tx, "", len(args), 1, 2)
    z = args[1] if len(args) == 2 else None
    return func(self, tx, args[0], z, reverse=True)


def _wrap_sq_setitem(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    from .object_protocol import getindex

    check_positional(tx, "", len(args), 2, 2)
    [arg, value] = args
    i = getindex(tx, self, arg)
    return func(self, tx, i, value)


def _wrap_sq_item(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    from .object_protocol import getindex

    check_num_args(tx, args, 1)

    [arg] = args
    i = getindex(tx, self, arg)
    return func(self, tx, i)


def _wrap_indexargfunc(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    from .object_protocol import pynumber_as_ssize_t

    check_positional(tx, "", len(args), 1, 1)

    [o] = args
    i = pynumber_as_ssize_t(tx, o, err=OverflowError)
    return func(self, tx, i)


def _wrap_objobjargproc(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_positional(tx, "", len(args), 2, 2)
    [key, value] = args
    return func(self, tx, key, value)


def _wrap_delitem(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 1)
    [key] = args
    return func(self, tx, key, None)


def _wrap_sq_delitem(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    from .object_protocol import getindex

    check_num_args(tx, args, 1)
    [arg] = args
    i = getindex(tx, self, arg)
    return func(self, tx, i, None)


def _wrap_objobjproc(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # sq_contains via __contains__: one arg, impl returns a bool.
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 1)
    [other] = args
    return func(self, tx, other)


def _make_richcmp(
    op: str,
) -> Callable[
    [
        VariableTracker,
        InstructionTranslatorBase,
        Callable[..., VariableTracker],
        list[VariableTracker],
        dict[str, VariableTracker],
    ],
    VariableTracker,
]:
    # tp_richcompare via __lt__/.../__ge__: one impl, op baked per dunder.
    def wrapper(
        self: VariableTracker,
        tx: InstructionTranslatorBase,
        func: Callable[..., VariableTracker],
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if kwargs:
            raise_type_error(tx, "this method takes no keyword arguments")
        check_num_args(tx, args, 1)
        return func(self, tx, args[0], op)

    return wrapper


richcmp_lt = _make_richcmp("__lt__")
richcmp_le = _make_richcmp("__le__")
richcmp_eq = _make_richcmp("__eq__")
richcmp_ne = _make_richcmp("__ne__")
richcmp_gt = _make_richcmp("__gt__")
richcmp_ge = _make_richcmp("__ge__")


def wrap_call(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_call via __call__: variadic (kwargs handled by the call_method branch).
    return func(self, tx, args, kwargs)


def _wrap_init(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_init via __init__: variadic, forwards kwargs (e.g. dict(a=1),
    # defaultdict(list, d, c=3)).
    return func(self, tx, args, kwargs)


def _wrap_new(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_new via __new__: variadic, forwards kwargs. Unlike every other
    # tp_*_impl, `self` stays the type __new__ was found on (e.g.
    # BuiltinVariable(set)), not an instance -- `args[0]` is the actual
    # `cls` (possibly a subclass, e.g. via super().__new__(cls, ...)).
    # See tp_new_impl's docstring for the full calling convention.
    return func(self, tx, args, kwargs)


def _wrap_setattr(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_setattro via __setattr__: (name, value).
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_positional(tx, "", len(args), 2, 2)
    if not issubclass(args[0].python_type(), str):
        raise_type_error(
            tx, f"attribute name must be string, not '{args[0].python_type_name()}'"
        )
    return func(self, tx, args[0], args[1])


def _wrap_delattr(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_setattro via __delattr__: (name,).
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 1)
    if not issubclass(args[0].python_type(), str):
        raise_type_error(
            tx, f"attribute name must be string, not '{args[0].python_type_name()}'"
        )
    return func(self, tx, args[0], None)


def _wrap_getattro(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_getattro via __getattribute__: impl takes the attribute name as a str.
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 1)
    name = args[0].as_python_constant()
    if not isinstance(name, str):
        raise_type_error(
            tx, f"attribute name must be string, not '{type(name).__name__}'"
        )
    return func(self, tx, name)


def _wrap_descr_get(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_descr_get via __get__(obj, owner=None): owner defaults to type(obj).
    from .constant import ConstantVariable

    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_positional(tx, "", len(args), 1, 2)
    # wrap_descr_get maps a None obj to NULL and rejects the call when both
    # arguments are None.
    obj = None if args[0].is_constant_none() else args[0]
    owner = args[1] if len(args) > 1 else ConstantVariable.create(None)
    if obj is None and owner.is_constant_none():
        raise_type_error(tx, "__get__(None, None) is invalid")
    return func(self, tx, obj, owner)


def _wrap_descr_set(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_descr_set via __set__(obj, value): 2 args.
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_positional(tx, "", len(args), 2, 2)
    return func(self, tx, args[0], args[1])


def _wrap_descr_delete(
    self: VariableTracker,
    tx: InstructionTranslatorBase,
    func: Callable[..., VariableTracker],
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # tp_descr_set via __delete__(obj): value=None signals delete (CPython
    # passes value==NULL to the shared tp_descr_set slot).
    if kwargs:
        raise_type_error(tx, "this method takes no keyword arguments")
    check_num_args(tx, args, 1)
    return func(self, tx, args[0], None)
