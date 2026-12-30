"""Dynamo's variable for types.SimpleNamespace and its subclasses."""

import sys
import types
from typing import Any, cast, TYPE_CHECKING

from .. import graph_break_hints, variables
from ..exc import raise_type_error, unimplemented
from ..utils import check_positional, no_positional, tracked_repr
from .base import Method, ValueMutationNew, VariableTracker
from .dicts import ConstDictVariable
from .hashable import HashableTracker
from .object_protocol import repr_guard
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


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
