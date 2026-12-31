"""TypingVariable: constructs of the typing module, such as typing.List[int] or a TypeVar."""

import types
import typing
from typing import Any, cast, TYPE_CHECKING

from .. import graph_break_hints
from ..exc import raise_observed_exception, unimplemented
from ..source import AttrSource
from ..utils import istype
from .base import VariableTracker
from .constant import ConstantVariable
from .object_protocol import python_constant_repr_impl


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class TypingVariable(VariableTracker):
    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # e.g., List[int] → typing.List[int]
        if not key.is_python_constant():
            unimplemented(
                gb_type="non-constant typing subscript",
                context=f"TypingVariable[{key}]",
                explanation=f"Cannot subscript typing construct {self.value} with a non-constant key.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        try:
            new_typing = cast(Any, self.value)[key.as_python_constant()]
        except Exception as e:
            # e.g. a TypeError for the wrong number of type arguments.
            raise_observed_exception(type(e), tx, args=list(e.args))
        return VariableTracker.build(tx, new_typing)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: "VariableTracker", op: str
    ) -> "VariableTracker":
        if op in ("__eq__", "__ne__"):
            if istype(other, TypingVariable):
                result = self.value == other.value
                if op == "__ne__":
                    result = not result
                return ConstantVariable.create(result)
            return ConstantVariable.create(NotImplemented)
        return ConstantVariable.create(NotImplemented)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        unimplemented(
            gb_type="unsupported method call on `typing` variable",
            context=f"typing variable: {self.value}, method name: {name}, args: {args}, kwargs: {kwargs}",
            explanation=f"`torch.compile` does not support method call `{name}` on `typing` variable f{self.value}.",
            hints=[
                f"Avoid calling the {name} method on {self.value}.",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # GenericAlias types (e.g. Callable[[int], bool]) support __or__ for
        # type unions (e.g. Callable[[int], bool] | None).
        if not other.is_python_constant():
            return VariableTracker.build(tx, NotImplemented)
        other_val = other.as_python_constant()
        # A reflected `other | self` runs self's __ror__, which keeps `other` first.
        method = getattr(type(self.value), "__ror__" if reverse else "__or__", None)
        if method is None:
            return VariableTracker.build(tx, NotImplemented)
        result = method(self.value, other_val)
        if result is NotImplemented:
            return VariableTracker.build(tx, NotImplemented)
        return VariableTracker.build(tx, result)

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        from .builder import SourcelessBuilder, VariableBuilder

        if tx.output.side_effects.has_pending_mutation_of_attr(self, name):
            return tx.output.side_effects.load_attr(self, name)

        try:
            value = getattr(self.value, name)
        except AttributeError:
            raise_observed_exception(AttributeError, tx)
        if self.source:
            attr_source = AttrSource(self.source, name)
            return VariableBuilder(tx, attr_source)(value)
        else:
            return SourcelessBuilder.create(tx, value)

    def as_python_constant(self) -> Any:
        return self.value

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        return hash(self.value), False

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if isinstance(self.value, typing.TypeVar):
            # A TypeVar built during tracing. Load the trace-time object so it
            # stays identical to the one inside any typing constants built
            # from it (e.g. list[T].__parameters__).
            codegen.append_output(codegen.create_load_const_unchecked(self.value))
            return
        if not isinstance(self.value, types.GenericAlias):
            return super().reconstruct(codegen)
        # We're just trying to load the type here. Reconstructing the type from
        # scratch is tricky - for a type like `typing.List[int]` we'd need to
        # deconstruct the origin and args.  The origin for `List[int]` is `list`
        # and the args is `(int,)`. When we recombine those we get the parts
        # back and need to emit code for:
        #
        #     `typing.List[int]`
        #
        # But it's # worse than that - what if `typing` isn't in the globals (or
        # was loaded like `import typing as _typing ; _typing.List[int]`?) so we
        # really need to do something like:
        #
        #   `sys.modules["typing"].List[int]`
        #
        # Argh - but what if they rewrote the global `int`?  So we have to do:
        #
        #   `sys.modules["typing"].List[sys.modules["builtins"].int]`
        #
        # But where do we get `sys`? What if they never imported it or have
        # something ELSE called `sys`?
        #
        # Let's skip all that noise and just emit it as a simple const.
        #
        codegen.append_output(codegen.create_load_const(self.value))

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)
