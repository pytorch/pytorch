"""
AutogradFunctionContextVariable: the ctx object of a user's torch.autograd.Function.
The higher-order op that traces such a Function is in _hop_autograd_function.py.
"""

import dataclasses
import functools
from typing import Any, TYPE_CHECKING

import torch

from .. import graph_break_hints, variables
from ..exc import raise_type_error, unimplemented
from ..utils import no_keywords, proxy_args_kwargs
from .base import GetSet, load_pending_mutation, Method, VariableTracker
from .constant import ConstantVariable
from .misc import LambdaVariable
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


@dataclasses.dataclass
class SavedTensorBox:
    tensors: list[VariableTracker] = dataclasses.field(default_factory=list)


class AutogradFunctionContextVariable(UserDefinedObjectVariable):
    """
    Tracks an autograd.Function() context using mutation tracking in side_effects.py
    """

    _nonvar_fields = {
        "proxy",
        "inference",
        "saved_tensors",
        "output_grad_dtypes",
        *UserDefinedObjectVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: Any,
        value_type: type | None = None,
        inference: bool = False,
        saved_tensors: Any | None = None,
        non_differentiable: Any | None = None,
        dirty_tensors: list[VariableTracker] | None = None,
        output_grad_dtypes: tuple[torch.dtype | None, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value=value, value_type=value_type, **kwargs)
        self.inference = inference
        self.saved_tensors = saved_tensors
        self.non_differentiable = non_differentiable
        self.dirty_tensors = dirty_tensors
        self.output_grad_dtypes = output_grad_dtypes

    # _FunctionBase.needs_input_grad is a writable getset. apply() seeds it as an
    # instance-dict entry, so user writes go there too and reads see them;
    # without a pending entry the read falls through to tp_getattro_impl.
    def _get_needs_input_grad(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        return load_pending_mutation(tx, self, "needs_input_grad")

    def _set_needs_input_grad(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> VariableTracker:
        # setNeedsInputGrad stores NULL for del, which the getter reads as None.
        if value is None:
            value = ConstantVariable.create(None)
        se = tx.output.side_effects
        se.store_instance_dict_attr(self, "needs_input_grad", value)
        return ConstantVariable.create(None)

    tp_getset = {
        "needs_input_grad": GetSet(_get_needs_input_grad, _set_needs_input_grad)
    }

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker] | None = None,
        kwargs: dict[str, VariableTracker] | None = None,
    ) -> VariableTracker:
        out = tx.output.side_effects.track_object_new(
            None,
            torch.autograd.function.FunctionCtx,
            functools.partial(
                AutogradFunctionContextVariable,
                inference=True,
                saved_tensors=SavedTensorBox(),
            ),
            {},
        )
        if args and not kwargs:
            # The real apply() populates ctx.needs_input_grad; mirror it as a
            # regular attribute store so reads and user writes both flow
            # through the generic side_effects machinery.
            # pyrefly: ignore [missing-attribute]
            needs_input_grad = tuple(x.is_tensor() and x.requires_grad for x in args)
            tx.output.side_effects.store_instance_dict_attr(
                out, "needs_input_grad", ConstantVariable.create(needs_input_grad)
            )
        return out

    def as_proxy(self) -> Any:
        # type: ignore[attr-defined]
        if self.proxy is None:
            unimplemented(
                gb_type="proxy not set",
                context=f"as_proxy {self}",
                explanation="Dynamo requires the autograd.Function context "
                "to be initialized with a proxy.",
                hints=[*graph_break_hints.DYNAMO_BUG],
            )
        # type: ignore[attr-defined]
        return self.proxy

    def mark_non_differentiable(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "mark_non_differentiable", kwargs)
        self.non_differentiable = proxy_args_kwargs(args, {})[0]
        return variables.ConstantVariable.create(None)

    def mark_dirty(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "mark_dirty", kwargs)
        if not self.inference:
            unimplemented(
                gb_type="Unsupported autograd.Function context `mark_dirty`",
                context=f"call_method {self} mark_dirty",
                explanation="Dynamo only supports tracing ctx.mark_dirty "
                "inside autograd.Function.apply.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        self.dirty_tensors = args
        return variables.ConstantVariable.create(None)

    def set_output_grad_dtype(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "set_output_grad_dtype", kwargs)
        dtypes = (
            tuple(arg.as_python_constant() for arg in args)
            if all(arg.is_python_constant() for arg in args)
            else None
        )
        if (
            getattr(self, "proxy", None) is None
            or self.output_grad_dtypes is not None
            or dtypes is None
            or not all(d is None or isinstance(d, torch.dtype) for d in dtypes)
        ):
            unimplemented(
                gb_type="Unsupported autograd.Function context `set_output_grad_dtype`",
                context=f"call_method {self} set_output_grad_dtype {args}",
                explanation="Dynamo only supports tracing a single "
                "ctx.set_output_grad_dtype call with constant torch.dtype or "
                "None arguments inside autograd.Function.apply.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        self.output_grad_dtypes = dtypes
        return variables.ConstantVariable.create(None)

    def save_for_backward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.saved_tensors is None:
            unimplemented(
                gb_type="Unsupported autograd.Function context `save_for_backward`",
                context=f"call_method {self} save_for_backward",
                explanation="Dynamo requires the `saved_tensors` attribute "
                "to be initialized on the `autograd.Function` context object.",
                hints=[
                    "Ensure that the `saved_tensors` attribute is properly "
                    "initialized before calling `save_for_backward`. "
                    "`save_for_backward` only supported on a newly constructed `torch.autograd.function.FunctionCtx`.",
                ],
            )
        if self.saved_tensors is None:
            raise AssertionError(
                "saved_tensors must be initialized before save_for_backward"
            )
        if not self.inference:
            if kwargs or not self.source:
                raise_type_error(
                    tx, "save_for_backward() requires a source and no keyword arguments"
                )
            tx.output.side_effects.track_save_for_backward(self, args)

        # In eager mode, multiple calls to .save_for_backward() will overwrite previous calls.
        if len(self.saved_tensors.tensors) > 0:
            # pyrefly: ignore [implicit-any]
            self.saved_tensors.tensors = []
        for arg in args:
            self.saved_tensors.tensors.append(arg)
        return variables.ConstantVariable.create(None)

    tp_methods = {
        "mark_non_differentiable": Method(mark_non_differentiable),
        "mark_dirty": Method(mark_dirty),
        "save_for_backward": Method(save_for_backward),
        "set_output_grad_dtype": Method(set_output_grad_dtype),
    }

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if name in [
            "save_for_backward",
            "mark_dirty",
            "mark_non_differentiable",
            "set_output_grad_dtype",
        ]:
            return LambdaVariable(
                lambda *args, **kwargs: self.call_method(tx, name, list(args), kwargs)
            )
        if name == "dirty_tensors":
            if self.dirty_tensors is None:
                return variables.ConstantVariable.create(None)
            return variables.TupleVariable(list(self.dirty_tensors))
        if name == "saved_tensors" and self.saved_tensors is not None:
            return variables.TupleVariable(list(self.saved_tensors.tensors))

        return super().tp_getattro_impl(tx, name)
