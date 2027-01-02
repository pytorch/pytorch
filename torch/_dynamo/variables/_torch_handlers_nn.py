"""
Handlers for ``torch.nn``.
"""

from typing import TYPE_CHECKING

import torch
from torch.backends.cuda import SDPAParams

from ..exc import unimplemented
from ..utils import proxy_args_kwargs
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker
from .builder import wrap_fx_proxy


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


@register(
    torch.nn.modules.utils._single,
    torch.nn.modules.utils._pair,
    torch.nn.modules.utils._triple,
    torch.nn.modules.utils._quadruple,
    torch.nn.modules.utils._ntuple,
)
def handle_ntuple(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return self._call_ntuple(tx, args, kwargs)


@register(torch.nn.Parameter)
def handle_parameter(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return self.call_nn_parameter(tx, *args, **kwargs)


@register(SDPAParams)
def handle_sdpa_params(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return wrap_fx_proxy(
        tx,
        proxy=tx.output.create_proxy(
            "call_function",
            torch._C._SDPAParams,
            *proxy_args_kwargs(args, kwargs),
        ),
        param_vars=args,
    )


@register(torch.nn.functional.one_hot)
def handle_one_hot(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> None:
    num_classes = args[1] if len(args) > 1 else kwargs.get("num_classes")
    if num_classes is None or num_classes.is_constant_match(-1):
        unimplemented(
            gb_type="Attempted to use `torch.nn.functional.one_hot` with data-dependent output shape",
            context=f"args={args}, kwargs={kwargs}",
            explanation="Dynamo does not support this.",
            hints=[
                "Explicitly set the `num_classes` param of the function call "
                "`torch.nn.functional.one_hot` to something other than -1.",
            ],
        )
    return None
