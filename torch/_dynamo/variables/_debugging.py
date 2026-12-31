"""
Variables for print(), logging.Logger methods and other functions whose calls
Dynamo reorders after the graph or ignores, and for the str.format() results
that such calls may take as arguments.
"""

import itertools
import logging
import types
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, TypeGuard

import torch
import torch.utils._pytree as pytree
from torch._guards import Source

from .. import variables
from ..bytecode_transformation import create_call_function_ex
from ..exc import raise_observed_exception, unimplemented
from ..source import AttrSource
from .base import VariableTracker
from .constant import ConstantVariable
from .object_protocol import python_constant_repr_impl


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class StringFormatVariable(VariableTracker):
    """
    Represents a call to str.format(), we delay calling format until after the graph.
    """

    _nonvar_fields = {"format_string", *VariableTracker._nonvar_fields}

    def python_type(self) -> type:
        return str

    @classmethod
    def create(
        cls,
        tx: "InstructionTranslatorBase",
        format_string: str,
        sym_args: list[VariableTracker],
        sym_kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if all(
            x.is_python_constant()
            for x in itertools.chain(sym_args, sym_kwargs.values())
        ):
            try:
                result = format_string.format(
                    *[v.as_python_constant() for v in sym_args],
                    **{k: v.as_python_constant() for k, v in sym_kwargs.items()},
                )
            except (ValueError, TypeError, IndexError, KeyError, AttributeError) as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
            return variables.ConstantVariable.create(result)
        return cls(format_string, list(sym_args), dict(sym_kwargs))

    def __init__(
        self,
        format_string: str,
        sym_args: list[VariableTracker],
        sym_kwargs: dict[str, VariableTracker],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(format_string, str):
            raise AssertionError(
                f"format_string must be a str, got {type(format_string)}"
            )
        self.format_string = format_string
        self.sym_args = sym_args
        self.sym_kwargs = sym_kwargs

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.format_string!r}, {self.sym_args!r}, {self.sym_kwargs!r})"

    @staticmethod
    def _debug_format_arg(arg: VariableTracker) -> object:
        try:
            return arg.as_python_constant()
        except Exception:
            return arg.debug_repr()

    def debug_repr(self) -> str:
        try:
            rendered = self.format_string.format(
                *[self._debug_format_arg(arg) for arg in self.sym_args],
                **{
                    key: self._debug_format_arg(value)
                    for key, value in self.sym_kwargs.items()
                },
            )
        except Exception:
            return repr(self)
        return repr(rendered)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_const(self.format_string),
                    codegen.create_load_attr("format"),
                ]
            ),
            call_function_ex=True,
        )
        codegen(variables.TupleVariable(list(self.sym_args)))
        kwargs = {
            variables.ConstantVariable.create(k): v for k, v in self.sym_kwargs.items()
        }
        codegen(variables.ConstDictVariable(kwargs))
        codegen.extend_output(create_call_function_ex(True, False))


class DebuggingVariable(VariableTracker):
    """
    Represents a call to a debugging function like print(), or something
    registered to config.reorderable_logging_functions.
    """

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    @classmethod
    def create_reorderable(cls, value: object, source: Source) -> "DebuggingVariable":
        return cls(value, source=source)

    def python_type(self) -> type:
        return type(self.value)

    @staticmethod
    def is_reorderable_logging_function(
        obj: object,
    ) -> TypeGuard[types.FunctionType | types.BuiltinFunctionType]:
        return (
            callable(obj)
            and isinstance(obj, (types.FunctionType, types.BuiltinFunctionType))
            and obj in torch._dynamo.config.reorderable_logging_functions
        )

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if tx.export:
            # For export cases, we can just make debugging functions no-ops
            return ConstantVariable.create(None)

        if not self.can_reorder_logs(args, kwargs):
            unimplemented(
                gb_type="attempted to reorder a debugging function that can't actually be reordered",
                context=f"fn: {self.value}, args: {args}, kwargs: {kwargs}",
                explanation="`torch.compile` can only reorder functions that are called "
                "without keyword arguments and whose arguments are Tensors, constants, "
                "or string formatters.",
                hints=[
                    f"Avoid calling the logging function {self.value} with args that are not supported.",
                ],
            )

        tx.debug_locals.append((self, list(args)))
        return ConstantVariable.create(None)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.source is None:
            raise AssertionError(
                "DebugLocalVariable requires a source for reconstruction"
            )
        return self.source.reconstruct(codegen)

    @staticmethod
    def can_reorder_logs(args: Sequence[Any], kwargs: dict[str, Any]) -> bool:
        """
        Run some additional checks for what sort of function calls can we
        actually reorder.
        """

        # kwargs are dropped by the replay codegen, so refuse rather than lose them
        if kwargs:
            return False

        allowed_input_types = (
            variables.TensorVariable,
            variables.ConstantVariable,
            StringFormatVariable,
        )

        flat_args = pytree.tree_leaves(args)
        for arg in flat_args:
            if not isinstance(arg, allowed_input_types):
                return False

        return True


class IgnoredFunctionVariable(VariableTracker):
    """
    Represents a call to an arbitrary function that should be ignored.
    """

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def python_type(self) -> type:
        return type(self.value)

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return variables.ConstantVariable.create(None)


class LoggingLoggerVariable(VariableTracker):
    """
    Represents a call to any logging.Logger methods.
    """

    def __init__(self, value: logging.Logger, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def python_type(self) -> type:
        return type(self.value)

    def get_real_python_backed_value(self) -> logging.Logger:
        return self.value

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if tx.export:
            # For export cases, we can just make logging functions no-ops.
            return variables.ConstantVariable.create(None)

        method = getattr(self.value, name, None)
        function = getattr(method, "__func__", None)

        # Unified ignore set
        ignore_set = torch._dynamo.config.ignore_logging_functions

        if method in ignore_set or function in ignore_set:
            return variables.ConstantVariable.create(None)

        reorderable = torch._dynamo.config.reorderable_logging_functions
        if self.source and (method in reorderable or function in reorderable):
            fn_var = DebuggingVariable.create_reorderable(
                method, AttrSource(self.source, name)
            )
            return fn_var.call_function(tx, args, kwargs)

        logger_cls = type(self.value)
        logger_cls_name = f"{logger_cls.__module__}.{logger_cls.__qualname__}"
        unimplemented(
            gb_type="logging.Logger method not supported for non-export cases",
            context=f"method: {self.value}.{name}, args: {args}, kwargs: {kwargs}",
            explanation="For non-export cases, logging.Logger methods are only supported if the logger "
            "has a source and the method is registered as reorderable.",
            hints=[
                "If you do not need this logging side effect, add the exact method being called to `torch._dynamo.config.ignore_logging_functions`. Dynamo will skip the call and return `None`.",
                f"For example, for `logger.{name}(...)`, use `torch._dynamo.config.ignore_logging_functions.add(logger.{name})`. If `{name}` is defined on the logger class, add the class method `{logger_cls_name}.{name}` to ignore this method for all instances of that class.",
                f"Dynamo does not trace into logging.Logger method bodies, so only the method you call directly (`{name}`) is checked against the ignore set. Ignoring a method that `{name}` calls internally has no effect.",
                f"If you need the log side effect to run, then you can try one of (1) create the logger outside the compiled region and add the method to `torch._dynamo.config.reorderable_logging_functions` (e.g. `torch._dynamo.config.reorderable_logging_functions.add(logger.{name})`) so that it runs after the compiled region, as long as it is called without kwargs and its arguments are tensors, constants, or string formatters, (2) `torch._higher_order_ops.print(...)`, (3) wrap the logging call in a custom op (marked as mutable), or (4) preserve the logging contents and move the logging call outside the compiled region.",
            ],
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)
