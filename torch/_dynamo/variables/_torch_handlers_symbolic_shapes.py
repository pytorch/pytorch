"""
Handlers for the functions of ``torch.fx.experimental.symbolic_shapes`` and for
symbolic sizes and strides.
"""

from typing import Any, TYPE_CHECKING

import torch

from .. import variables
from ..exc import unimplemented, UserError, UserErrorType
from . import SymNodeVariable
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


@register(torch.ops.aten.sym_size, torch.ops.aten.sym_size.int)
def handle_sym_size(
    self_: Any, tx: "InstructionTranslatorBase", self, dim: Any | None = None
) -> VariableTracker | None:
    # we see this when retracing already traced code
    if dim is not None:
        return self.call_method(tx, "size", [dim], {})
    return None


@register(torch.ops.aten.sym_stride, torch.ops.aten.sym_stride.int)
def handle_sym_stride(
    self_: Any, tx: "InstructionTranslatorBase", self, dim: Any | None = None
) -> VariableTracker | None:
    if dim is not None:
        return self.call_method(tx, "stride", [dim], {})
    return None


@register(torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw)
def handle_guarding_hint_or_throw(
    self,
    tx: "InstructionTranslatorBase",
    expr: VariableTracker,
) -> VariableTracker | None:
    if isinstance(expr, SymNodeVariable):
        return VariableTracker.build(
            tx,
            torch.fx.experimental.symbolic_shapes.guarding_hint_or_throw(expr.sym_num),
        )
    elif expr.is_python_constant():
        return expr
    else:
        return None


@register(torch.fx.experimental.symbolic_shapes.optimization_hint)
def handle_optimization_hint(
    self,
    tx: "InstructionTranslatorBase",
    expr: VariableTracker,
    fallback: VariableTracker | None = None,
) -> VariableTracker | None:
    fallback_int = fallback.as_python_constant() if fallback else None
    if isinstance(expr, SymNodeVariable):
        return VariableTracker.build(
            tx,
            torch.fx.experimental.symbolic_shapes.optimization_hint(
                expr.sym_num, fallback_int
            ),
        )
    elif expr.is_python_constant():
        return expr
    else:
        return None


@register(torch.fx.experimental.symbolic_shapes.guard_size_oblivious)  # type: ignore[deprecated]
def handle_guard_size_oblivious(
    self, tx: "InstructionTranslatorBase", expr: VariableTracker
) -> VariableTracker | None:
    if isinstance(expr, SymNodeVariable):
        # TODO: this probably should be folded somewhere else but I'm not sure where
        # TODO: some of the other symbolic_shapes special tools can also get this treatment too
        return VariableTracker.build(
            tx,
            torch.fx.experimental.symbolic_shapes.guard_size_oblivious(  # type: ignore[deprecated]
                expr.sym_num
            ),
        )
    elif expr.is_python_constant():
        return expr
    else:
        return None


@register(torch.fx.experimental.symbolic_shapes.guard_or_true)
def handle_guard_or_true(
    self, tx: "InstructionTranslatorBase", expr: VariableTracker
) -> VariableTracker | None:
    if isinstance(expr, SymNodeVariable):
        # TODO: this probably should be folded somewhere else but I'm not sure where
        # TODO: some of the other symbolic_shapes special tools can also get this treatment too
        return VariableTracker.build(
            tx,
            torch.fx.experimental.symbolic_shapes.guard_or_true(expr.sym_num),
        )
    elif expr.is_python_constant():
        return expr
    else:
        return None


@register(torch.fx.experimental.symbolic_shapes.guard_or_false)
def handle_guard_or_false(
    self, tx: "InstructionTranslatorBase", expr: VariableTracker
) -> VariableTracker | None:
    if isinstance(expr, SymNodeVariable):
        # TODO: this probably should be folded somewhere else but I'm not sure where
        # TODO: some of the other symbolic_shapes special tools can also get this treatment too
        return VariableTracker.build(
            tx,
            torch.fx.experimental.symbolic_shapes.guard_or_false(expr.sym_num),
        )
    elif expr.is_python_constant():
        return expr
    else:
        return None


@register(torch.fx.experimental.symbolic_shapes.statically_known_false)
def handle_statically_known_false(
    self, tx: "InstructionTranslatorBase", expr: VariableTracker
) -> VariableTracker | None:
    if isinstance(expr, SymNodeVariable):
        return VariableTracker.build(
            tx,
            torch.fx.experimental.symbolic_shapes.statically_known_false(expr.sym_num),
        )
    elif expr.is_python_constant():
        return expr
    else:
        return None


@register(torch.fx.experimental.symbolic_shapes.has_free_unbacked_symbols)
def handle_has_free_unbacked_symbols(
    self, tx: "InstructionTranslatorBase", x: VariableTracker
) -> VariableTracker | None:
    from .tensor import TensorVariable

    if isinstance(x, TensorVariable):
        example_value = x.as_proxy().node.meta.get("example_value")
        if example_value is not None:
            return variables.ConstantVariable.create(
                torch.fx.experimental.symbolic_shapes.has_free_unbacked_symbols(
                    example_value
                )
            )
    return None


@register(torch.fx.experimental.symbolic_shapes.guard_scalar)
def guard_scalar(
    self, tx: "InstructionTranslatorBase", expr: VariableTracker
) -> VariableTracker:
    if isinstance(expr, SymNodeVariable):
        val = expr.sym_num
    elif expr.is_python_constant():
        val = expr.as_python_constant()
    else:
        unimplemented(
            gb_type="torch.fx.experimental.symbolic_shapes.guard_scalar branch not supported",
            context=f"expr: {expr}",
            explanation="Expected `expr` to be a symbolic variable or constant.",
            hints=[],
        )
    return VariableTracker.build(
        tx,
        # pyrefly: ignore [bad-argument-type, unbound-name]
        torch.fx.experimental.symbolic_shapes.guard_scalar(val),
    )


@register(torch.fx.experimental.symbolic_shapes.statically_known_true)
def handle_statically_known_true(
    self, tx: "InstructionTranslatorBase", expr: VariableTracker
) -> VariableTracker | None:
    if isinstance(expr, SymNodeVariable):
        return VariableTracker.build(
            tx,
            torch.fx.experimental.symbolic_shapes.statically_known_true(expr.sym_num),
        )
    elif expr.is_python_constant():
        return expr
    else:
        return None


@register(torch.fx.experimental.symbolic_shapes.sym_and)
def handle_sym_and(
    self, tx: "InstructionTranslatorBase", *terms: VariableTracker
) -> VariableTracker | None:
    if all(isinstance(x, SymNodeVariable) for x in terms):
        return SymNodeVariable.create(
            tx,
            torch.fx.experimental.symbolic_shapes.sym_and(
                *(x.as_proxy() for x in terms)
            ),
            sym_num=None,
        )
    return None


@register(torch.fx.experimental.symbolic_shapes.sym_or)
def handle_sym_or(
    self, tx: "InstructionTranslatorBase", *terms: VariableTracker
) -> VariableTracker | None:
    if all(isinstance(x, SymNodeVariable) for x in terms):
        return SymNodeVariable.create(
            tx,
            torch.fx.experimental.symbolic_shapes.sym_or(
                *(x.as_proxy() for x in terms)
            ),
            sym_num=None,
        )
    return None


@register(torch.fx.experimental.symbolic_shapes.has_static_value)
def handle_has_static_value(
    self, tx: "InstructionTranslatorBase", expr: VariableTracker
) -> VariableTracker | None:
    if isinstance(expr, SymNodeVariable):
        val = expr.sym_num
    elif expr.is_python_constant():
        val = expr.as_python_constant()
    else:
        return None

    return VariableTracker.build(
        tx, torch.fx.experimental.symbolic_shapes.has_static_value(val)
    )


@register(torch._dynamo.decorators.override_optimization_hint)
def handle_override_optimization_hint(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    from .constant import ConstantVariable
    from .tensor import SymNodeVariable

    x_vt = args[0]
    val_vt = args[1]
    val = val_vt.as_python_constant()

    if x_vt.is_python_constant():
        torch._dynamo.decorators.override_optimization_hint(
            x_vt.as_python_constant(), val
        )
        return ConstantVariable.create(None)

    if isinstance(x_vt, SymNodeVariable):
        torch._dynamo.decorators.override_optimization_hint(x_vt.sym_num, val)
        return ConstantVariable.create(None)

    raise UserError(
        UserErrorType.INVALID_INPUT,
        "override_optimization_hint expects a SymInt or int argument, "
        f"got {type(x_vt).__name__}",
    )
