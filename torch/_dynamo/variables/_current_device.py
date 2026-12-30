"""CurrentDeviceVariable: a CooR device whose index is read at runtime."""

import operator
from typing import Any, TYPE_CHECKING

import torch

from .base import VariableTracker
from .constant import ConstantVariable


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


def _current_device_index_variable(
    tx: "InstructionTranslatorBase",
) -> VariableTracker:
    """The current device index for this graph, observed once and reused.

    Cached the way _current_device_edge caches the device itself: the value cannot
    change within a graph, so a fresh node per read would allocate a fresh unbacked
    symbol each time -- leaving two reads incomparable to each other, and costing a
    fallback kernel and a cudagraph partition boundary apiece.

    Cached on the tracer, not the graph. A higher-order op traces each subgraph with
    its own tracer, and a proxy created under a sibling cannot be reused here.
    """
    from .builder import wrap_fx_proxy

    tracer = tx.output.current_tracer
    cached = tracer.coor_current_device_index_var
    if cached is not None:
        return cached
    var = wrap_fx_proxy(
        tx,
        tx.output.create_proxy(
            "call_function",
            torch.ops.coor.current_device_index.default,
            (),
            {},
        ),
    )
    tracer.coor_current_device_index_var = var
    return var


class CurrentDeviceVariable(VariableTracker):
    """A CooR device with a static accelerator type and runtime-relative index."""

    @classmethod
    def create(cls, value: torch.device) -> "CurrentDeviceVariable":
        return cls(value)

    def __init__(self, value: torch.device, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def as_proxy(self) -> torch.device:
        return self.value

    def python_type(self) -> type:
        return torch.device

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(
                "torch.fx.experimental.proxy_tensor", "_coor_current_device"
            )
        )
        codegen.call_function(0, False)

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        return "torch.fx.experimental.proxy_tensor._coor_current_device()"

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # tp_richcompare_impl reports this device equal to an explicit cuda:N
        # whenever N is the running rank's index, so a hash has to agree with every
        # cuda:N. Under CooR ConstantVariable.tp_hash_impl drops the index from device
        # hashes too, so all devices of one type share a bucket and equality decides:
        # two rank-relative devices are equal, and against an explicit cuda:N the
        # comparison is on the runtime index rather than silently unequal.
        return hash(self.value), False

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if name == "type":
            return ConstantVariable.create(self.value.type)
        if name == "index":
            return _current_device_index_variable(tx)
        return super().tp_getattro_impl(tx, name)

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        if op not in ("__eq__", "__ne__"):
            return ConstantVariable.create(NotImplemented)
        if isinstance(other, CurrentDeviceVariable):
            equal = self.value.type == other.value.type
            return ConstantVariable.create(equal if op == "__eq__" else not equal)
        try:
            other_device = other.as_python_constant()
        except NotImplementedError:
            return ConstantVariable.create(NotImplemented)
        if not isinstance(other_device, torch.device):
            return ConstantVariable.create(NotImplemented)
        if other_device.type != self.value.type or other_device.index is None:
            return ConstantVariable.create(op == "__ne__")
        from .builder import SourcelessBuilder

        compare = operator.eq if op == "__eq__" else operator.ne
        return SourcelessBuilder.create_internal_builtin(compare).call_function(
            tx,
            [
                _current_device_index_variable(tx),
                ConstantVariable.create(other_device.index),
            ],
            {},
        )
