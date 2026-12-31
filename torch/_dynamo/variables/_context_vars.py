"""ContextVarVariable: a contextvars.ContextVar, whose get() Dynamo resolves at trace time."""

import contextvars
from typing import Any, NoReturn, TYPE_CHECKING

from .. import graph_break_hints
from ..exc import raise_observed_exception, unimplemented
from .base import getset_build, Member, Method, readonly_setter, VariableTracker


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class ContextVarVariable(VariableTracker):
    """Wraps a contextvars.ContextVar for Dynamo tracing.

    .get() is resolved at trace time with a guard that re-checks at cache time.
    .set() and .reset() graph-break in Phase 1.
    """

    _nonvar_fields = {
        "cv_obj",
        *VariableTracker._nonvar_fields,
    }

    def __init__(self, cv_obj: contextvars.ContextVar[Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cv_obj = cv_obj

    def python_type(self) -> type:
        return contextvars.ContextVar

    def get(
        self,
        tx: "InstructionTranslatorBase",
        args: "list[VariableTracker]",
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        from ..source import ContextVarGetSource
        from ..utils import is_safe_constant
        from .base import NO_SUCH_SUBOBJ

        # METH_FASTCALL only rejects kwargs; CPython still caps get() at 1 arg.
        if len(args) > 1:
            raise_observed_exception(
                TypeError,
                tx,
                args=[f"get expected at most 1 argument, got {len(args)}"],
            )

        default_var = args[0] if args else None
        has_default = default_var is not None
        default_value = None

        if has_default:
            default_value = default_var.get_real_python_backed_value()
            if default_value is NO_SUCH_SUBOBJ or not is_safe_constant(default_value):
                unimplemented(
                    gb_type="ContextVar.get() with non-constant default",
                    context=f"ContextVar('{self.cv_obj.name}').get(...)",
                    explanation=(
                        "ContextVar.get() default argument must be a "
                        "compile-time constant inside torch.compile."
                    ),
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

        value = self._get_value(tx, has_default, default_value)

        if not self.source:
            raise AssertionError("ContextVarVariable requires a source for .get()")
        value_source = ContextVarGetSource(
            base=self.source,
            has_default=has_default,
            default_value=default_value,
        )
        return VariableTracker.build(tx, value, source=value_source)

    def set(
        self,
        tx: "InstructionTranslatorBase",
        args: "list[VariableTracker]",
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        return self._mutation_unsupported(tx, "set")

    def reset(
        self,
        tx: "InstructionTranslatorBase",
        args: "list[VariableTracker]",
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        return self._mutation_unsupported(tx, "reset")

    def _mutation_unsupported(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> NoReturn:
        unimplemented(
            gb_type="ContextVar mutation not supported",
            context=f"ContextVar('{self.cv_obj.name}').{name}()",
            explanation=(
                f"ContextVar.{name}() is not yet supported inside "
                f"torch.compile. Move the .{name}() call outside the "
                f"compiled region."
            ),
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def _get_value(
        self,
        tx: "InstructionTranslatorBase",
        has_default: bool,
        default_value: Any,
    ) -> Any:
        if has_default:
            return self.cv_obj.get(default_value)
        try:
            return self.cv_obj.get()
        except LookupError:
            raise_observed_exception(LookupError, tx, args=[f"{self.cv_obj!r}"])

    tp_methods = {
        "get": Method(get),
        "set": Method(set),
        "reset": Method(reset),
    }
    # contextvars.ContextVar.name is a read-only member.
    tp_members = {
        "name": Member(getset_build(lambda s: s.cv_obj.name), readonly_setter)
    }
