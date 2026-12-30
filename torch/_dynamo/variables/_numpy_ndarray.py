"""NumpyNdarrayVariable: a numpy.ndarray, traced as a torch._numpy.ndarray backed by a tensor."""

from types import NoneType
from typing import Any, TYPE_CHECKING

import torch._numpy as tnp
import torch.fx
from torch.fx.experimental.symbolic_shapes import has_free_symbols

from .. import graph_break_hints
from ..exc import raise_value_error, unimplemented
from ..utils import cmp_name_to_op_mapping, np, proxy_args_kwargs
from .base import GetSet, readonly_setter, unmodeled_setter, VariableTracker
from .constant import ConstantVariable
from .tensor import SymNodeVariable, TensorVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class NumpyNdarrayVariable(TensorVariable):
    """
    Represents a np.ndarray, but backed by torch Tensor via torch._numpy.ndarray.
    Use this for Tensor.numpy() call.
    """

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase", proxy: torch.fx.Proxy, **options: Any
    ) -> "NumpyNdarrayVariable":
        from .builder import wrap_fx_proxy_cls

        return wrap_fx_proxy_cls(
            target_cls=NumpyNdarrayVariable,
            tx=tx,
            proxy=proxy,
            **options,
        )

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        from ..exc import raise_type_error

        raise_type_error(tx, "unhashable type: 'numpy.ndarray'")

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        """ndarray tp_richcompare: element-wise comparison via numpy_operator_wrapper."""
        from ..utils import numpy_operator_wrapper

        if not isinstance(other, (SymNodeVariable, ConstantVariable, TensorVariable)):
            return ConstantVariable.create(NotImplemented)
        op_fn = cmp_name_to_op_mapping[op]
        proxy = tx.output.create_proxy(
            "call_function",
            numpy_operator_wrapper(op_fn),
            (self.as_proxy(), other.as_proxy()),
            {},
        )
        return NumpyNdarrayVariable.create(tx, proxy)

    # NB: ndim/itemsize are ALWAYS specialized constants (numpy exposes them via
    # PyGetSetDef on ndarray), unlike size/shape which may carry free symbols.
    def _get_ndim(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        example_value = self.as_proxy().node.meta["example_value"]
        return VariableTracker.build(tx, tnp.ndarray(example_value).ndim)

    def _get_itemsize(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        example_value = self.as_proxy().node.meta["example_value"]
        return VariableTracker.build(tx, tnp.ndarray(example_value).itemsize)

    def _get_numpy_attr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        from ..utils import numpy_attr_wrapper

        proxy = tx.output.create_proxy(
            "call_function", numpy_attr_wrapper, (self.as_proxy(), name), {}
        )
        return NumpyNdarrayVariable.create(tx, proxy)

    def _insert_attr_into_graph(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        from ..utils import numpy_attr_wrapper
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", numpy_attr_wrapper, (self.as_proxy(), name), {}
            ),
        )

    def _get_shape_or_strides(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        # Specialize when fully static; otherwise insert the attr into the graph.
        # size/shape/strides may carry free symbols, so they are not always constant.
        example_ndarray = tnp.ndarray(self.as_proxy().node.meta["example_value"])
        if not has_free_symbols(r := getattr(example_ndarray, name)):
            return VariableTracker.build(tx, tuple(int(x) for x in r))
        return self._insert_attr_into_graph(tx, name)

    def _get_size(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        example_ndarray = tnp.ndarray(self.as_proxy().node.meta["example_value"])
        if not has_free_symbols(r := example_ndarray.size):
            return VariableTracker.build(tx, int(r))
        return self._insert_attr_into_graph(tx, "size")

    # numpy's array_getsetlist leaves T read-only; real/imag/flat do have setters,
    # but they write the array in place and the VT is a functional graph proxy.
    tp_getset = {
        "ndim": GetSet(_get_ndim, readonly_setter),
        "itemsize": GetSet(_get_itemsize, readonly_setter),
        "T": GetSet(lambda s, tx: s._get_numpy_attr(tx, "T"), readonly_setter),
        "real": GetSet(lambda s, tx: s._get_numpy_attr(tx, "real"), unmodeled_setter),
        "imag": GetSet(lambda s, tx: s._get_numpy_attr(tx, "imag"), unmodeled_setter),
        "flat": GetSet(lambda s, tx: s._get_numpy_attr(tx, "flat"), unmodeled_setter),
        "shape": GetSet(
            lambda s, tx: s._get_shape_or_strides(tx, "shape"), unmodeled_setter
        ),
        "strides": GetSet(
            lambda s, tx: s._get_shape_or_strides(tx, "strides"), unmodeled_setter
        ),
        "size": GetSet(_get_size, readonly_setter),
    }

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        # NB: This INTENTIONALLY does not call super(), because there is
        # no intrinsic reason ndarray properties are related to Tensor
        # properties.  The inheritance here is for implementation sharing.
        # tp_getset is resolved by generic_getattr before this method is
        # reached, so it is not consulted here.
        if name in ["base", "flags", "dtype"]:
            unimplemented(
                gb_type="Unsupported ndarray attribute access",
                context=f"tp_getattro_impl {self} {name}",
                explanation=f"Dynamo currently does not support tracing `ndarray.{name}`.",
                hints=[],
            )
        elif name == "__version__":
            unimplemented(
                gb_type="Unsupported ndarray.__version__ access",
                context=f"tp_getattro_impl {self} {name}",
                explanation=f"Dynamo currently does not support tracing `ndarray.{name}`.",
                hints=[],
            )
        raise NotImplementedError

    @staticmethod
    def patch_args(
        name: str, args: list[VariableTracker], kwargs: dict[str, VariableTracker]
    ) -> tuple[list[VariableTracker], dict[str, VariableTracker]]:
        if name == "clip":
            kwargs_rename = {"a_min": "min", "a_max": "max"}
            kwargs = {kwargs_rename.get(k, k): v for k, v in kwargs.items()}
        return args, kwargs

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from ..exc import unimplemented
        from ..utils import numpy_method_wrapper

        args, kwargs = self.patch_args(name, args, kwargs)

        if name == "astype":
            from .builtin import BuiltinVariable

            dtype_arg = None
            if "dtype" in kwargs:
                dtype_arg = kwargs["dtype"]
            elif len(args) > 0:
                dtype_arg = args[0]
            is_object_str = dtype_arg is not None and dtype_arg.is_constant_match("O")
            is_object_type = (
                isinstance(dtype_arg, BuiltinVariable) and dtype_arg.fn is object
            )
            if is_object_str or is_object_type:
                unimplemented(
                    gb_type="ndarray.astype(object)",
                    context=f"call_method {self} {name} {args} {kwargs}",
                    explanation=(
                        "`ndarray.astype('O')` or `ndarray.astype(object)` is not supported "
                        "by torch.compile, as there is no equivalent to object type in torch.Tensor. "
                        "This will be executed eagerly."
                    ),
                    hints=[*graph_break_hints.FUNDAMENTAL],
                )
        if name in ["__len__", "size", "tolist", "__iter__"]:
            # delegate back to TensorVariable
            return super().call_method(tx, name, args, kwargs)
        if name in ("tostring", "tobytes", "__delattr__"):
            unimplemented(
                gb_type="Unsupported ndarray method call",
                context=f"call_method {self} {name} {args} {kwargs}",
                explanation=f"`ndarray.{name}()` is not modelled in `torch._numpy`.",
                hints=[],
            )
        proxy = tx.output.create_proxy(
            "call_function",
            numpy_method_wrapper(name),
            *proxy_args_kwargs([self] + list(args), kwargs),
        )
        return NumpyNdarrayVariable.create(tx, proxy)

    def python_type(self) -> type:
        if np is not None:
            return np.ndarray
        else:
            return NoneType

    def mp_ass_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        if value is None:
            raise_value_error(tx, "cannot delete array elements")
        return self.call_method(tx, "__setitem__", [key, value], {})
