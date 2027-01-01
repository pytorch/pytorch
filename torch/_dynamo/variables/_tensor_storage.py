"""Variable trackers for the untyped storage and the data pointer of a tensor."""

from typing import Any, TYPE_CHECKING

import torch
from torch.fx.experimental.symbolic_shapes import has_free_symbols

from ..exc import unimplemented
from .base import Method, VariableTracker
from .constant import ConstantVariable
from .tensor import TensorVariable


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class UntypedStorageVariable(VariableTracker):
    _nonvar_fields = {
        "example_value",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        from_tensor: TensorVariable,
        example_value: torch.UntypedStorage,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.from_tensor = from_tensor
        # Example_value will always have device="meta"
        self.example_value = example_value

    def python_type(self) -> type:
        return torch.UntypedStorage

    def method_size(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        result = self.example_value.size()
        if not has_free_symbols(result):
            # avoid creating a node in the graph
            return VariableTracker.build(tx, int(result))
        from ..external_utils import untyped_storage_size
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function",
                untyped_storage_size,
                (self.from_tensor.as_proxy(),),
                {},
            ),
        )

    def method_resize_(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.create_proxy(
            "call_function",
            torch.ops.inductor.resize_storage_bytes_,
            (self.from_tensor.as_proxy(), args[0].as_proxy()),
            {},
        )
        return self

    tp_methods = {
        "size": Method(method_size),
        "resize_": Method(method_resize_),
    }

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.from_tensor)
        codegen.load_method("untyped_storage")
        codegen.call_method(0)


class DataPtrVariable(VariableTracker):
    _DATA_PTR_PRESERVING_TARGETS = {
        ("call_method", "detach"),
        ("call_function", torch.ops.aten.detach.default),
    }

    @staticmethod
    def create(
        from_tensor: TensorVariable,
        method_name: str = "data_ptr",
        **kwargs: Any,
    ) -> "DataPtrVariable":
        return DataPtrVariable(from_tensor, method_name=method_name, **kwargs)

    def __init__(
        self,
        from_tensor: TensorVariable,
        method_name: str = "data_ptr",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.from_tensor = from_tensor
        self.method_name = method_name
        self.tensor_version = from_tensor._get_fake_version()

    def python_type(self) -> type:
        return int

    @classmethod
    def _strip_data_ptr_preserving_aliases(cls, node: torch.fx.Node) -> torch.fx.Node:
        while (
            isinstance(node, torch.fx.Node)
            and (node.op, node.target) in cls._DATA_PTR_PRESERVING_TARGETS
            and len(node.args) == 1
            and isinstance(node.args[0], torch.fx.Node)
        ):
            node = node.args[0]
        return node

    def _is_same_data_ptr(self, other: "VariableTracker") -> bool:
        if not isinstance(other, DataPtrVariable):
            return False

        if self.tensor_version is None or self.tensor_version != other.tensor_version:
            return False

        self_root = self._strip_data_ptr_preserving_aliases(
            self.from_tensor.as_proxy().node
        )
        other_root = self._strip_data_ptr_preserving_aliases(
            other.from_tensor.as_proxy().node
        )
        return self_root is other_root

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        """DataPtr tp_richcompare: identity-based eq/ne."""
        if op not in ("__eq__", "__ne__"):
            return ConstantVariable.create(NotImplemented)
        same_data_ptr = self._is_same_data_ptr(other)
        if same_data_ptr:
            return ConstantVariable.create(op == "__eq__")
        unimplemented(
            gb_type="Data pointer comparison",
            context=f"tp_richcompare_impl {self} {op} {other}",
            explanation="Dynamo can only trace data pointer comparisons "
            "when it can prove both operands have the same data pointer.",
            hints=[],
        )

    def nb_bool_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """DataPtr nb_bool: mirrors long_bool, but the address is runtime-only."""
        unimplemented(
            gb_type="Data pointer truth value",
            context=f"nb_bool_impl {self}",
            explanation="Dynamo cannot decide the truth value of a data pointer "
            "because the address is only known at runtime.",
            hints=[],
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen(self.from_tensor)
        codegen.load_method(self.method_name)
        codegen.call_method(0)
