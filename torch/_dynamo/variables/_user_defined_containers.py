"""Dynamo's variables for subclasses of dict, set, frozenset, list and deque, and for collections.defaultdict."""

import collections
from collections.abc import Iterable
from typing import Any, TYPE_CHECKING

import torch

from .. import variables
from ..exc import raise_observed_exception
from ..utils import (
    check_positional,
    defaultdict_methods,
    deque_methods,
    dict_methods,
    frozenset_methods,
    list_methods,
    no_keywords,
    raise_args_mismatch,
    set_methods,
    tracked_repr,
    unpack_iterable,
)
from .base import (
    AsPythonConstantNotImplementedError,
    Member,
    Method,
    MutationType,
    NO_SUCH_SUBOBJ,
    ValueMutationNew,
    VariableTracker,
)
from .deques import DequeVariable
from .dicts import ConstDictVariable, OrderedDictVariable
from .hashable import HashableTracker
from .lists import ListVariable
from .object_protocol import pydict_check, repr_guard
from .sets import FrozensetVariable, SetVariable
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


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
        items: dict[VariableTracker, VariableTracker] | None = None,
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
        # Inherited dict/OrderedDict __init__ populates the underlying storage
        # (CPython dict_init == dict.update); defaultdict.__init__'s first arg
        # is the default_factory and has its own path.  Mirrors call_method's
        # __init__ handling.
        if self._maybe_get_baseclass_method("__init__") in (
            dict.__init__,
            collections.OrderedDict.__init__,
        ):
            # dict_init calls the real C-level update directly, bypassing any
            # subclass override of update() -- self.call_method would
            # dispatch to an override if the subclass defines one, which is
            # wrong here (verified by CPython's test_override_update).
            ConstDictVariable.call_method(self, tx, "update", args, kwargs)
            return variables.ConstantVariable.create(None)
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
        **kwargs: Any,
    ) -> None:
        super().__init__(items or {}, **kwargs)
        if default_factory is None:
            from .constant import ConstantVariable

            default_factory = ConstantVariable.create(None)
        self.default_factory = default_factory

    def python_type(self) -> type:
        return collections.defaultdict

    @staticmethod
    def is_supported_factory(arg: VariableTracker) -> bool:
        """Check if arg is a valid default_factory (callable or None).

        CPython's defaultdict.__init__ checks ``callable(factory)`` and
        raises TypeError if not.  We mirror this by checking the
        underlying Python value when possible.
        """
        val = arg.get_real_python_backed_value()
        if val is not NO_SUCH_SUBOBJ:
            return val is None or callable(val)
        # Callables (functions, builtins, classes) are supported
        return isinstance(
            arg,
            (
                variables.TypeVariable,
                variables.functions.BaseUserFunctionVariable,
                variables.functions.PolyfilledFunctionVariable,
                variables.functions._WrappedSkipFunctionMethodDescriptorCommonVariable,
                variables.UserDefinedClassVariable,
            ),
        )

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
        # pyrefly: ignore[no-matching-overload]
        return collections.defaultdict(factory, super().as_python_constant())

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
        self.default_factory = value
        se = tx.output.side_effects
        if not se.is_attribute_mutation(self):
            se.track_attribute_mutation_new(self)
        se.store_attr(self, "default_factory", value)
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
        # The C impl uses a naming convention of left/right for the two operands
        # and swaps self/other depending on some conditions. For simplicity, we
        # will suffix the var names with "_"

        # new_defdict(self, left) calls type(self)(self.default_factory, left),
        # then PyDict_Update(new, right). left/right are the original operands.
        left, right = (other, self) if reverse else (self, other)
        ret = issubclass(left.python_type(), collections.defaultdict)
        self_, other_ = (left, right) if ret else (right, left)
        if not isinstance(self_, DefaultDictVariable):
            raise AssertionError(f"Expected DefaultDictVariable, got {type(self_)}")

        if torch._has_frozendict and isinstance(other_, variables.FrozenDictVariable):
            other_.unsupported("defaultdict union with frozendict")
        if not pydict_check(other_):
            return variables.ConstantVariable.create(NotImplemented)

        # A UserDefinedDictVariable is now itself a ConstDictVariable (MI), so
        # `left.items` is the storage in both cases.
        if not isinstance(left, ConstDictVariable):
            raise AssertionError(
                f"Expected ConstDictVariable, got {type(left)}: {left}"
            )
        items = left.items

        new = tx.output.side_effects.track_new_user_defined_object(
            VariableTracker.build(tx, dict),
            VariableTracker.build(tx, collections.defaultdict),
            [],
            tx=tx,
        )
        new.default_factory = self.default_factory  # type: ignore[missing-attribute]
        new.items.update(items)  # type: ignore[missing-attribute]
        default_factory = new.default_factory  # type: ignore[missing-attribute]
        tx.output.side_effects.store_attr(new, "default_factory", default_factory)
        new.call_method(tx, "update", [right], {})
        return new

    def nb_inplace_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        self.call_method(tx, "update", [other], {})
        return self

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
            if self.is_supported_factory(args[0]):
                self.default_factory = args[0]
                tx.output.side_effects.store_attr(
                    self,
                    "default_factory",
                    self.default_factory,
                )
                args = list(args[1:])
            else:
                # CPython raises TypeError for non-callable first arg
                raise_observed_exception(
                    TypeError,
                    tx,
                    args=["first argument must be callable or None"],
                )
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
        new_dd.default_factory = self.default_factory
        new_dd.items.update(self.items)
        tx.output.side_effects.store_attr(
            new_dd, "default_factory", new_dd.default_factory
        )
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
        items: dict[VariableTracker, VariableTracker] | None = None,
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
        return SetVariable(list(items), mutation_type=ValueMutationNew())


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
                if isinstance(arg, (SetVariable, ConstDictVariable)):
                    items = list(arg.items.keys())
                else:
                    items = unpack_iterable(tx, arg)
            else:
                items = []
        super().__init__(value, items=items, init_args=init_args, **kwargs)
        self._base_methods = frozenset_methods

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
        return FrozensetVariable(list(items), mutation_type=ValueMutationNew())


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
        # subclass. Also avoids ListVariable._new_list's type(self)(items),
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
