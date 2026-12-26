"""
This module contains variable tracker classes for handling tensors and tensor-related operations in Dynamo.

The main class is TensorVariable which represents torch.Tensor inputs and intermediate values in the FX graph.
It handles tensor operations, method calls, and maintains metadata about tensor properties like dtype, device, etc.

Other key classes include:
- SymNodeVariable: Represents symbolic scalars (int/float/bool) used for size computation and unspecialized values
- NumpyNdarrayVariable: Handles numpy array interop through torch._numpy
- UnspecializedPythonVariable: Represents unspecialized Python numeric values as 1-element tensors
- TensorSubclassVariable: Handles tensor subclasses with __torch_function__ overrides
- UntypedStorageVariable: Represents tensor storage objects
- DataPtrVariable: Handles tensor data pointer operations

These classes work together to track tensor operations and properties during Dynamo's tracing process.
"""

import enum
import functools
import logging
import operator
import textwrap
import types
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from itertools import chain
from types import NoneType
from typing import Any, NoReturn, NotRequired, Optional, TYPE_CHECKING
from typing_extensions import TypedDict

import sympy

import torch._numpy as tnp
import torch.fx
import torch.random
from torch import sym_float, sym_int
from torch._custom_class_base import CustomClassBase
from torch._dynamo import compiled_autograd
from torch._guards import ReconstructionStatus
from torch._library.opaque_object import (
    is_opaque_constant_type,
    is_opaque_symbolic_type,
)
from torch._subclasses.fake_tensor import is_fake_tensor, maybe_get_fake_mode
from torch._subclasses.meta_utils import is_sparse_any
from torch.fx.experimental.symbolic_shapes import (
    guard_scalar,
    GuardOnDataDependentSymNode,
    has_free_symbols,
    has_free_unbacked_symbols,
    is_symbolic,
    statically_known_true,
    sym_eq,
    SymTypes,
)
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from .. import config, graph_break_hints, variables
from .._trace_wrapped_higher_order_op import trace_wrapped
from ..exc import (
    format_user_stack,
    ObservedAttributeError,
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    TorchRuntimeError,
    unimplemented,
    UnknownPropertiesDuringBackwardTrace,
    UserError,
    UserErrorType,
)
from ..external_utils import call_hook_from_backward_state
from ..guards import GuardBuilder, install_guard
from ..source import AttrSource, TensorProperty, TensorPropertySource
from ..utils import (
    cmp_name_to_op_mapping,
    fqn,
    get_custom_getattr,
    get_fake_value,
    get_real_value,
    guard_if_dyn,
    has_torch_function,
    object_has_getattribute,
    product,
    proxy_args_kwargs,
    set_example_value,
    tensortype_to_dtype,
    unpack_iterable,
)
from .base import (
    _check_method_arity,
    _derive_method_flags,
    AttributeMutationNew,
    GetSet,
    Method,
    readonly_setter,
    unmodeled_get,
    unmodeled_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable
from .lists import ListIteratorVariable, SizeVariable
from .object_protocol import python_constant_repr_impl
from .script_object import CustomClassObjectVariable
from .torch_schema import torch_op_mutates_first_arg
from .user_defined import UserDefinedClassVariable, UserDefinedObjectVariable


try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # type: ignore[assignment]


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.output_graph import OutputGraph
    from torch._dynamo.side_effects import SideEffects
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._guards import Source

    from .functions import UserFunctionVariable
    from .torch_function import TensorWithTFOverrideVariable


log = logging.getLogger(__name__)


def _create_internal_torch_function(value: Any) -> VariableTracker:
    from .builder import SourcelessBuilder

    return SourcelessBuilder.create_internal_torch_function(value)


# Ops that allow tensor <op> tensor
supported_tensor_comparison_ops = {
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    "is": operator.is_,
    "is not": operator.is_not,
}
# Ops that allow tensor <op> None
supported_const_comparison_ops = {
    "is": operator.is_,
    "is not": operator.is_not,
    "==": operator.eq,
    "!=": operator.ne,
}
supported_comparison_ops = {
    **supported_tensor_comparison_ops,
    **supported_const_comparison_ops,
}


supported_tensor_comparison_op_values = dict.fromkeys(
    supported_tensor_comparison_ops.values()
)
supported_const_comparison_op_values = dict.fromkeys(
    supported_const_comparison_ops.values()
)


def is_bound_tensor_method(value: object) -> bool:
    return bool(
        callable(value)
        and not torch._dynamo.utils.object_has_getattribute(value)
        and hasattr(value, "__self__")
        and isinstance(value.__self__, torch.Tensor)
        and getattr(value.__self__, value.__name__, None)
    )


# instead of using inspect.getattr_static, we directly lookup the appropriate
# dicts. It is necessary to keep the torch._C.TensorBase first in the or
# operation, because the second arg takes priority in or operation when there
# are common keys.
all_tensor_attrs = torch._C.TensorBase.__dict__ | torch.Tensor.__dict__

# Tensor attributes that are plain views of the tensor. Each maps to the aten op
# that the C++ getter dispatches to, see native_functions.yaml.
_VIEW_ATTR_TO_ATEN_OP = {
    "T": torch.ops.aten.numpy_T,
    "mT": torch.ops.aten.mT,
    "H": torch.ops.aten.matrix_H,
    "mH": torch.ops.aten.mH,
}


def _contains_graph_intermediate(
    value: Any, side_effects: "SideEffects | None" = None
) -> bool:
    """Return whether value contains a differentiable current-graph tensor."""
    found = False

    def visit(vt: VariableTracker) -> None:
        nonlocal found
        if (
            isinstance(vt, TensorVariable)
            # Sources can describe in-graph views (for example, x.real). A
            # sourced placeholder is only an input boundary for this trace;
            # relationships severed by an earlier graph break are already
            # outside the scope of this check.
            and (vt.source is None or vt.proxy.node.op != "placeholder")
            and (vt.requires_grad or vt.has_grad_fn)
        ):
            found = True

    VariableTracker.visit(visit, value, side_effects=side_effects)
    return found


def _is_sym_arith_operand(vt: VariableTracker) -> bool:
    """True if vt can be the other operand of a SymNode arithmetic op
    (add/sub). Accepts SymNode-like values plus float ConstantVariable —
    arithmetic with float promotes to SymFloat, unlike bitwise ops."""
    if vt.is_symnode_like():
        return True

    # mirror sym_node.py::binary_magic_impl
    return isinstance(vt, ConstantVariable) and isinstance(vt.value, (float, int, bool))


def _richcompare_operand(vt: VariableTracker) -> Any:
    """FX argument for the other operand of a Tensor/SymNode comparison, or
    NotImplemented if it is not one Dynamo can compare against."""
    if isinstance(vt, (SymNodeVariable, ConstantVariable, TensorVariable)):
        return vt.as_proxy()
    # Numeric enum members (IntEnum, IntFlag, float mixins) compare as plain
    # numbers in eager. The member itself is ID_MATCH guarded by the builder.
    if isinstance(vt, UserDefinedObjectVariable) and issubclass(
        vt.value_type, enum.Enum
    ):
        if isinstance(vt.as_python_constant(), (int, float)):
            return vt.as_proxy()
    return NotImplemented


def _tensor_debug_repr(value: torch.Tensor, type_name: str = "Tensor") -> str:
    if torch._C._functorch.is_batchedtensor(value):
        level = torch._C._functorch.maybe_get_level(value)
        bdim = torch._C._functorch.maybe_get_bdim(value)
        unwrapped = torch._C._functorch.get_unwrapped(value)
        return (
            "BatchedTensor("
            f"lvl={level}, bdim={bdim}, value={_tensor_debug_repr(unwrapped)}"
            ")"
        )
    if torch._C._functorch.is_gradtrackingtensor(value):
        level = torch._C._functorch.maybe_get_level(value)
        unwrapped = torch._C._functorch.get_unwrapped(value)
        return f"GradTrackingTensor(lvl={level}, value={_tensor_debug_repr(unwrapped)})"
    if torch._C._functorch.is_functionaltensor(value):
        level = torch._C._functorch.maybe_get_level(value)
        unwrapped = torch._C._functorch.get_unwrapped(value)
        return f"FunctionalTensor(lvl={level}, value={_tensor_debug_repr(unwrapped)})"
    return f"{type_name}(shape={tuple(value.shape)}, dtype={value.dtype})"


class TensorSpecializedProps(TypedDict):
    """Static tensor metadata produced by TensorVariable.specialize; the keys
    map 1:1 to the corresponding TensorVariable.__init__ kwargs. The size,
    stride and contiguity keys are only populated for fully static shapes."""

    dtype: torch.dtype
    device: torch.device
    layout: torch.layout
    ndim: int
    requires_grad: bool
    is_nested: bool
    is_quantized: bool
    is_sparse: bool
    class_type: type
    has_grad_fn: bool
    _size: NotRequired[tuple[Any, ...]]
    stride: NotRequired[tuple[Any, ...]]
    is_contiguous: NotRequired[tuple[torch.memory_format, ...] | None]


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


class TensorVariable(VariableTracker):
    """A torch.Tensor input or an intermediate value in the FX graph"""

    _nonvar_fields = {
        "proxy",
        "dtype",
        "device",
        "layout",
        "ndim",
        "size",
        "stride",
        "requires_grad",
        "is_quantized",
        "is_contiguous",
        "is_nested",
        "is_sparse",
        "class_type",
        "specialized_value",
        "_is_name_set",
        *VariableTracker._nonvar_fields,
    }

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is TensorVariable and isinstance(self.proxy, torch.fx.Proxy):
            return ReconstructionStatus.PROVEN
        return ReconstructionStatus.UNKNOWN

    def reconstruct_pycode(self, codegen) -> str:
        if id(self.proxy) in codegen.graph_outputs:
            return f"__graph_out[{codegen.graph_outputs[id(self.proxy)].index}]"
        elif self.source:
            return self.source.reconstruct_pycode(codegen)
        else:
            raise RuntimeError(f"Python codegen for {self} failed with unknown source.")

    def get_real_value(self) -> torch.Tensor:
        """
        Get the actual value represented by this variable if computation is run
        using the user-provided inputs.
        NOTE: this runs actual tensor computation and may be
        slow and memory-intensive.
        """
        return get_real_value(self.proxy.node, self.proxy.tracer)

    def __init__(
        self,
        proxy: torch.fx.Proxy,
        *,
        dtype: torch.dtype,
        device: torch.device,
        layout: torch.layout,
        ndim: int,
        requires_grad: bool,
        is_nested: bool,
        is_quantized: bool,
        is_sparse: bool,
        class_type: type,
        has_grad_fn: bool,
        _size: tuple[Any, ...] | None = None,
        stride: tuple[Any, ...] | None = None,
        is_contiguous: tuple[torch.memory_format, ...] | None = None,
        _is_name_set: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.proxy = proxy
        self.dtype = dtype
        self.device = device
        self.layout = layout
        self.ndim = ndim
        self._size = _size  # this is accessed as a property for validation
        self.stride = stride
        self.requires_grad = requires_grad
        self.is_quantized = is_quantized
        self.is_contiguous = is_contiguous
        self.is_nested = is_nested
        self.is_sparse = is_sparse
        self.class_type = class_type
        self.has_grad_fn = has_grad_fn
        if _is_name_set is None:
            # no need to rename inputs
            _is_name_set = self.proxy.node.op == "placeholder"
        self._is_name_set: bool = _is_name_set

    def synchronize_attributes(
        self, tx: "InstructionTranslatorBase", target_cls: type | None = None
    ) -> None:
        from .builder import get_specialized_props, infer_subclass_type

        if target_cls is None:
            target_cls = type(self)

        example_value = self.proxy.node.meta.get("example_value")
        specialized_props = get_specialized_props(
            target_cls, tx, example_value, infer_subclass_type(example_value)
        )
        # These fields match the conditionally specialized metadata in
        # get_specialized_props(). If fake execution changes them to symbolic
        # values, they are omitted and the old cache must be invalidated.
        for k in ("_size", "stride", "is_contiguous"):
            if k not in specialized_props:
                setattr(self, k, None)
        # class_type is not resynced: a non-traceable tensor subclass lives only on
        # the VariableTracker, so the fake tensor would resolve it to torch.Tensor.
        for k, v in specialized_props.items():
            if k != "class_type":
                setattr(self, k, v)

    def _get_fake_version(self) -> int | None:
        """Get the current version of self's fake tensor, or None if unavailable."""
        self_fake = self.proxy.node.meta.get("example_value")
        return self_fake._version if self_fake is not None else None

    def graph_input_source(self, tx: "InstructionTranslatorBase") -> "Source | None":
        """Source of the graph input this tensor is (possibly a source-less alias like x.contiguous()), else None."""
        if self.source is not None:
            return self.source
        self_fake = self.proxy.node.meta.get("example_value")
        if self_fake is None:
            return None
        # Use the root tracer: inside a higher-order op, tx.output.graph is the subgraph,
        # whose placeholders have no grapharg.
        for node in tx.output.root_tracer.graph.find_nodes(op="placeholder"):
            arg = node.meta.get("grapharg")
            if arg is not None and arg.fake_tensor is self_fake:
                return arg.source
        return None

    def _sync_if_inplace_mutation(
        self,
        tx: "InstructionTranslatorBase",
        version_before: int | None,
    ) -> None:
        """
        Sync attributes if self was mutated by an inplace operation.

        See Note [Inplace ops and VariableTracker metadata]
        """
        version_after = self._get_fake_version()
        if (
            version_before is not None
            and version_after is not None
            and version_after > version_before
        ):
            if tx.output.side_effects.is_reconstructing_generator():
                tx.output.side_effects.check_allowed_side_effect(self)
            self.synchronize_attributes(tx)
            tx.output.check_input_mutation_on_current_stream(tx)

    def debug_repr(self) -> str:
        return _tensor_debug_repr(
            self.proxy.node.meta["example_value"], self.python_type_name()
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        unimplemented(
            gb_type="repr() on tensor",
            context=f"repr() on {self.python_type_name()}",
            explanation="Tensor repr requires actual runtime values which are "
            "not available during tracing.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def as_proxy(self) -> torch.fx.Proxy:
        return self.proxy

    def python_type(self) -> type:
        return self.class_type

    def is_tensor(self) -> bool:
        return True

    def nb_bool_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # THPVariable_bool calls at::Tensor::is_nonzero(), i.e. .item() != 0.
        from .constant import ConstantVariable

        item = self.call_method(tx, "item", [], {})
        if isinstance(item, SymNodeVariable) and isinstance(
            item.sym_num, torch.SymBool
        ):
            return item
        if isinstance(item, ConstantVariable):
            return VariableTracker.build(tx, bool(item.value))
        return SymNodeVariable.create(tx, item.as_proxy() != 0)

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        """Tensor tp_richcompare: element-wise comparison producing an FX proxy."""
        from .builder import wrap_fx_proxy_cls

        other_arg = _richcompare_operand(other)
        if other_arg is NotImplemented:
            return ConstantVariable.create(NotImplemented)
        op_fn = cmp_name_to_op_mapping[op]
        proxy = tx.output.create_proxy(
            "call_function", op_fn, (self.as_proxy(), other_arg), {}
        )
        # Getting here means no __torch_function__ intercepted the comparison, so the
        # result is a plain tensor even when self models a subclass.
        return wrap_fx_proxy_cls(TensorVariable, tx, proxy)

    @staticmethod
    def specialize(value: torch.Tensor) -> TensorSpecializedProps:
        try:
            has_grad_fn = value.grad_fn is not None
        except Exception:
            # Workaround for issues with create_parameter_op in Dynamo. Reading
            # grad_fn should never cause an issue.
            has_grad_fn = False

        props: TensorSpecializedProps = {
            "dtype": value.dtype,
            "device": value.device,
            "layout": value.layout,
            "ndim": int(value.ndim),
            "requires_grad": value.requires_grad,
            "is_nested": value.is_nested,
            "is_quantized": value.is_quantized,
            "is_sparse": value.is_sparse,
            "class_type": type(value),
            "has_grad_fn": has_grad_fn,
        }

        if is_sparse_any(value) and not has_free_symbols(value):
            props["_size"] = tuple(
                int(s) if is_symbolic(s) else s for s in value.size()
            )
        elif not has_free_symbols(value):
            # this is a fully static shape, and the keys on props here inform specialization.
            # We have to cast to int here, because these might get accessed as ConstantVariable, which has
            # a strict no-symint policy. If we got here due to not having free symbols, this is a known constant
            # already. We could remove the discrepancy here, by having ConstantVariable be more permissive for
            # constant backed SymInts, but that assert being strict has led to some good signal in hunting bugs, and
            # I'd like to keep it around for now.
            props["_size"] = tuple(
                # the non is_symbolic case applies to the jagged layout
                # NestedTensor case as singleton ints are not symbolic
                int(s) if is_symbolic(s) else s
                for s in value.size()
            )
            props["stride"] = tuple(value.stride())
            if torch._C._functorch.is_batchedtensor(value):
                # Batched tensors does not support contiguity patterns, so
                # we refrain from computing the `is_contiguous` property
                props["is_contiguous"] = None
            else:
                props["is_contiguous"] = tuple(
                    x
                    for x in torch._prims_common._memory_formats
                    if value.is_contiguous(memory_format=x)
                )
        return props

    def dynamic_getattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        fake_val = self.proxy.node.meta["example_value"]
        # For getattrs on tensors without sources,
        # we can do better than the default (creating a GetAttrVariable)
        # if:
        # (1) the tensor is a traceable tensor subclass
        # (2) We are getattr'ing an inner tensor from that subclass
        if not self.source and is_traceable_wrapper_subclass(fake_val):
            attrs, _ctx = fake_val.__tensor_flatten__()
            proxy = getattr(self.as_proxy(), name)
            example_value = getattr(fake_val, name)
            if name in attrs:
                # attrs returned from tensor_flatten are always tensors or opaques
                if not isinstance(example_value, (torch.Tensor, CustomClassBase)):
                    raise AssertionError(
                        f"Expected Tensor or CustomClassBase, got {type(example_value)}"
                    )
                from .builder import wrap_fx_proxy

                return wrap_fx_proxy(tx=tx, proxy=proxy, example_value=example_value)
            elif is_opaque_symbolic_type(type(example_value)):
                fake_script_obj = torch._library.fake_class_registry.maybe_to_fake_obj(
                    tx.output.fake_mode, example_value
                )
                return CustomClassObjectVariable.create(proxy, fake_script_obj, tx=tx)
            elif isinstance(
                example_value,
                torch._library.fake_class_registry.FakeScriptObject,
            ):
                return CustomClassObjectVariable.create(proxy, example_value, tx=tx)
            # any other attributes on the subclass (that are not methods)
            # are assumed to be constant metadata. Opaque constant types are also
            # constant metadata even if they are callable.
            elif not callable(example_value) or is_opaque_constant_type(
                type(example_value)
            ):
                return VariableTracker.build(tx, example_value)

        if not (self.source and self.source.subguards_allowed()):
            raise NotImplementedError

        # For local source, we associate the real value. We use this real value
        # for implementing getattr fallthrough on the variable tracker base class.

        # Note - this scope construction is mirrored in guards
        # A subsequent PR will introduce a util.
        scope = {"L": tx.output.local_scope, "G": tx.output.global_scope}
        try:
            # We raise in case we get a typerror bug w/ SuperSource.
            # SuperSource has bugs in it atm, and can produce code like
            # eval("super(L['mod'].model.model.encoder.embed_positions.forward__class__,
            # L['mod'].model.model.encoder.embed_positions)", scope)
            # Which is incorrect, and violates the invariant that all sources should be eval()-able against the scope.
            _input_associated_real_value = eval(self.source.name, scope)
        except Exception as exc:
            raise NotImplementedError from exc

        if _input_associated_real_value is None:
            raise NotImplementedError

        if object_has_getattribute(_input_associated_real_value):
            raise NotImplementedError

        if get_custom_getattr(_input_associated_real_value):
            raise NotImplementedError

        try:
            real_value = getattr(_input_associated_real_value, name)
        except AttributeError:
            raise_observed_exception(
                AttributeError,
                tx,
                args=[
                    f"'{type(_input_associated_real_value).__name__}' object has no attribute '{name}'"
                ],
            )

        attr_source = AttrSource(self.source, name)

        # Typically we'd want to use variable builder here
        # but unfortunately id(real_value.__self__) is not id(<original value>)
        if is_bound_tensor_method(real_value):
            # No need to install the guard because its a bound tensor method
            from .misc import GetAttrVariable

            return GetAttrVariable(
                self, name, source=attr_source, py_type=type(real_value)
            )

        install_guard(
            self.source.make_guard(functools.partial(GuardBuilder.HASATTR, attr=name))
        )
        return VariableTracker.build(tx, real_value, attr_source)

    def _view_attr(self, tx: "InstructionTranslatorBase", name: str) -> VariableTracker:
        """Trace a view attribute as a call to the aten op behind the C++ getter.

        Going through the op keeps the node on the current tracer. Reading the
        attribute off the base proxy instead puts the node in whichever graph
        owns the base, so inside a higher order op it lands in the parent graph
        and then has to be lifted back in as a subgraph input.
        """
        return _create_internal_torch_function(
            _VIEW_ATTR_TO_ATEN_OP[name]
        ).call_function(tx, [self], {})

    def method_attr_T(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self._view_attr(tx, "T")

    def method_attr_mT(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self._view_attr(tx, "mT")

    def method_attr_H(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self._view_attr(tx, "H")

    def method_attr_mH(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self._view_attr(tx, "mH")

    def method_attr_ndim(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.ndim is not None:
            return VariableTracker.build(tx, self.ndim)
        else:
            return self.call_method(tx, "dim", [], {})

    def method_attr_dtype(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        if self.dtype is not None:
            return VariableTracker.build(tx, self.dtype)
        return None

    def method_attr_device(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        if self.device is None:
            return None
        from torch.fx.experimental.proxy_tensor import _coor_device_index_is_current

        device = self.device
        if _coor_device_index_is_current(device):
            # compile-on-one-rank: hand back a bare "cuda" rather than "cuda:N".
            # x.device is constant-folded here, so an indexed device gets frozen into
            # the Dynamo graph and every rank produces different text -- and Dynamo
            # runs before make_fx, which is where the current_device() substitution
            # happens, so nothing downstream can undo it. An index-less accelerator
            # device is the form make_fx already rewrites into that node.
            #
            # Keep the device type static so type predicates and device-consuming
            # operations remain traceable, while index-dependent observations are
            # represented by CurrentDeviceVariable at runtime.
            return CurrentDeviceVariable.create(torch.device(device.type))
        return VariableTracker.build(tx, device)

    def method_attr_layout(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        if self.layout is not None:
            return VariableTracker.build(tx, self.layout)
        return None

    def method_attr_is_cuda(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if self.device is not None:
            return VariableTracker.build(tx, self.device.type == "cuda")
        return None

    def method_attr_shape(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.valid_size():
            sizes: list[VariableTracker] = [
                VariableTracker.build(tx, x) for x in self.size
            ]
            return SizeVariable(sizes)
        else:
            return self.call_method(tx, "size", [], {})

    def method_attr_requires_grad(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if self.requires_grad is not None:
            return VariableTracker.build(tx, self.requires_grad)
        return None

    def method_attr_is_quantized(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if self.is_quantized is not None:
            return VariableTracker.build(tx, self.is_quantized)
        return None

    def method_attr_is_sparse(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if self.is_sparse is not None:
            return VariableTracker.build(tx, self.is_sparse)
        return None

    def method_attr_is_nested(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if self.is_nested is not None:
            return VariableTracker.build(tx, self.is_nested)
        return None

    def method_attr_imag(self, tx: "InstructionTranslatorBase") -> None:
        # Tracing getattr(x, "imag") would raise this TypeError inside the fake
        # tensor call, where user code cannot catch it.
        if self.dtype is not None and not self.dtype.is_complex:
            raise_type_error(
                tx, "imag is not implemented for tensors with non-complex dtypes."
            )
        return None

    def method_attr_retain_grad(self, tx: "InstructionTranslatorBase") -> NoReturn:
        unimplemented(
            gb_type="Tensor.retain_grad() with AOTDispatcher",
            context=f"tp_getattro_impl {self} retain_grad",
            explanation="`Tensor.retain_grad()` does not work with AOTDispatcher.",
            hints=[],
        )

    def _sourced_alias(
        self, tx: "InstructionTranslatorBase"
    ) -> "TensorVariable | None":
        """The sourced TensorVariable this unsourced intermediate is the very
        same tensor object as, if any. Ops like broadcast_tensors or .to() with
        nothing to do return their input, so a write to .grad on the result
        lands on the input; the fake-mode op returns the same FakeTensor, which
        is what identifies the alias."""
        if self.source is not None:
            return None
        fake = get_fake_value(self.as_proxy().node, tx)
        for tf in tx.output.tracked_fakes:
            if tf.fake is fake:
                alias = tx.output.input_source_to_var.get(tf.source)
                if isinstance(alias, TensorVariable):
                    return alias
        return None

    def method_attr_grad(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        if tx.output.side_effects.has_pending_mutation_of_attr(self, "grad"):
            return tx.output.side_effects.load_attr(self, "grad")
        alias = self._sourced_alias(tx)
        if alias is not None:
            result = alias.method_attr_grad(tx)
            return result if result is not None else alias.tp_getattro_impl(tx, "grad")
        if (
            isinstance(self.mutation_type, AttributeMutationNew)
            and not self.has_grad_fn
        ):
            return ConstantVariable.create(None)
        # None tells tp_getattro_impl to use default .grad handling
        return None

    def method_attr_data(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return _create_internal_torch_function(
            torch._C._autograd._get_data_attr  # type: ignore[attr-defined]
        ).call_function(tx, [self], {})

    def method_attr_grad_fn(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if self.has_grad_fn:
            unimplemented(
                gb_type="Tensor with grad_fn()",
                context=f"tp_getattro_impl {self} grad_fn",
                explanation="Dynamo does not support tracing tensors with a grad_fn directly.",
                hints=[],
            )
        else:
            return variables.ConstantVariable.create(None)

    def method_attr__version(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from ..tensor_version_op import _tensor_version

        return _create_internal_torch_function(_tensor_version).call_function(
            tx, [self], {}
        )

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        from . import GetAttrVariable

        # TODO - This is not a good solution but solves an accuracy issue.
        # Today, tp_getattro_impl returns GetAttrVariable for both non-existent
        # attributes and existing attributes. This is a bug and requires more
        # deep dive.
        if name in all_tensor_attrs:
            return ConstantVariable.create(True)

        try:
            var = VariableTracker.build(tx, getattr).call_function(
                tx, [self, VariableTracker.build(tx, name)], {}
            )
            # A lookup that raised NotImplementedError comes back as an untyped
            # GetAttrVariable. A typed one (e.g. a bound method found by
            # dynamic_getattr) was resolved on the real value, so it exists.
            ret_val = not isinstance(var, GetAttrVariable) or var.py_type is not None
        except (AttributeError, ObservedAttributeError):
            ret_val = False

        if self.source and self.source.subguards_allowed():
            install_guard(
                self.source.make_guard(
                    functools.partial(GuardBuilder.HASATTR, attr=name)
                )
            )

        return VariableTracker.build(tx, ret_val)

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        fake_val = self.as_proxy().node.meta["example_value"]
        if (
            isinstance(fake_val, torch.Tensor)
            and is_sparse_any(fake_val)
            and (not tx.export or not config.capture_sparse_compute)
        ):
            unimplemented(
                gb_type="Attempted to wrap sparse Tensor",
                context="",
                explanation="torch.compile does not support sparse Tensors",
                hints=[*graph_break_hints.SPARSE_TENSOR],
            )

        if self.is_strict_mode(tx):
            if name in self._strict_mode_banned_ops():
                unimplemented(
                    gb_type="Strict mode banned op",
                    context=f"tp_getattro_impl {self} {name}",
                    explanation=f"Getattr invocation '{name}' in strict mode is not supported.",
                    hints=[
                        f"Remove `{name}` from the list of banned ops by "
                        "setting `torch._dynamo.config._autograd_backward_strict_mode_banned_ops`.",
                    ],
                )
            elif name in self._strict_mode_conditional_banned_ops():
                raise UnknownPropertiesDuringBackwardTrace(
                    f"Unknown property {name} during speculating backward, dynamo will insert contiguous call ahead and speculate it again"
                )

        handler = getattr(self, f"method_attr_{name}", None)
        result = handler(tx) if handler is not None else None

        # Add a guard for type matching, these guards are checked before tensor guards
        # In some cases, a <tensor>.<attr> guard can be evaluated first, and break if
        # <tensor> is later changed to another type
        if (
            result is not None
            and self.source
            and self.source.subguards_allowed()
            # A view attribute is the output of an op we just traced, like any
            # other view. An AttrSource would instead make Dynamo drop it from
            # the graph outputs and rebuild it in bytecode from the base.
            and name not in _VIEW_ATTR_TO_ATEN_OP
            and not (
                name not in ("grad", "requires_grad") and result.is_python_constant()
            )
        ):
            install_guard(self.make_guard(GuardBuilder.TYPE_MATCH))
            if result.is_python_constant():
                # ConstantVariable.create(None) is a process-wide singleton, and
                # method_attr_grad hands it back for a pending `p.grad = None`; a
                # source written onto it leaks into every later compile. Non-constants
                # keep the in-place write: .data's tracker is AttributeMutationNew,
                # which __init__ rejects a source for.
                result = result.clone(
                    source=AttrSource(self.source, name), source_location=None
                )
            else:
                result.source = AttrSource(self.source, name)

        # It's hard to get inplace view (metadata mutation) on graph input work properly across
        # dynamo/aot/inductor, just fall back.
        if name.endswith("_") and hasattr(torch.ops.aten, name):
            fn = getattr(torch.ops.aten, name)
            if (
                hasattr(fn, "overloads")
                and hasattr(fn, fn.overloads()[0])
                and torch.Tag.inplace_view in getattr(fn, fn.overloads()[0]).tags
                and self.graph_input_source(tx) is not None
            ):
                # Delay the graph break to the actual call of unsqueeze_/resize_/resize_as_ etc.
                # A source-less alias may share the input's fake tensor yet be another
                # tensor in eager (e.g. after as_subclass): rebuild the call on it.
                src = None if self.source is None else AttrSource(self.source, name)
                method = variables.GetAttrVariable(self, name) if src is None else None
                return variables.misc.DelayGraphBreakVariable(
                    source=src,
                    callable_var=method,
                    msg="Getting an inplace view on a graph input is not supported",
                    hints=[
                        "Avoid mutating a graph input's tensor metadata with in-place view ops. "
                        "If the mutation is only needed inside the compiled region, replace the in-place call "
                        "with an out-of-place view, for example `x = x.transpose(1, 2)` instead of "
                        "`x.transpose_(1, 2)`.",
                        "If you need to mutate the input tensor's metadata, move the in-place view call outside "
                        "`torch.compile`.",
                    ],
                )

        # For attributes (not methods) that were not caught in the special handling above,
        # (e.g. tensor.real), we handle these generically, assuming that the output type is
        # a tensor.
        if result is None and name != "grad":

            def try_generic_attr_handling() -> VariableTracker | None:
                from .builder import wrap_fx_proxy

                static_attr = all_tensor_attrs.get(name, None)
                if static_attr is None:
                    return None

                # Make sure this is an attribute, not a method.
                # type(torch.Tensor.H) should be "getset_descriptor"
                # This is a because of CPython implementation, see THPVariableType:
                # these attributes are implemented under tp_getset, which appear
                # as `getset_descriptor`s, (compared to, say, methods which appear
                # as `method_descriptor`s)
                if type(static_attr) is not types.GetSetDescriptorType:
                    return None

                # Create the node on the current tracer, not on the tracer that
                # owns the base proxy. Otherwise, inside a higher order op, the
                # node lands in the parent graph and has to be lifted back in as
                # a subgraph input.
                proxy = tx.output.current_tracer.create_proxy(
                    "call_function", getattr, (self.as_proxy(), name), {}
                )
                if self.source is not None:
                    return wrap_fx_proxy(
                        tx=tx, proxy=proxy, source=AttrSource(self.source, name)
                    )
                else:
                    return wrap_fx_proxy(tx=tx, proxy=proxy)

            result = try_generic_attr_handling()

        if result is None:
            result = self.dynamic_getattr(tx, name)

        if result is None:
            raise NotImplementedError
        return result

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase", idxes: Sequence[int] | None = None
    ) -> list[VariableTracker]:
        from .builder import wrap_fx_proxy_cls
        from .torch_function import TensorWithTFOverrideVariable

        if self.valid_size():
            size_len = len(self.size)
        else:
            size_var = self.call_method(tx, "size", [], {})
            if not isinstance(size_var, SizeVariable):
                raise AssertionError(f"Expected SizeVariable, got {type(size_var)}")
            size_len = len(size_var.items)
        # Ensure we don't unpack a scalar tensor.
        if size_len == 0:
            raise_type_error(tx, "iteration over a 0-d tensor")

        if self.valid_size():
            length = self.size[0]
        else:
            dyn_length = self.call_method(
                tx, "size", [VariableTracker.build(tx, 0)], {}
            )
            # SymNodeVariable for symbolic sizes, ConstantVariable for constants OR values produced through
            # symbolic_shapes, but that end up as int/sympy.Integer
            if not (
                isinstance(dyn_length, SymNodeVariable)
                or dyn_length.is_python_constant()
            ):
                raise AssertionError(
                    f"Expected SymNodeVariable or python constant, got {type(dyn_length)}"
                )
            if isinstance(dyn_length, SymNodeVariable):
                length = dyn_length.evaluate_expr(tx.output)
            else:
                length = dyn_length.as_python_constant()

        if idxes is None:
            idxes = range(length)  # type: ignore[arg-type]
        else:
            if len(idxes) != length:
                raise AssertionError(
                    f"Can't unpack a tensor of {length} rows into a tuple of {len(idxes)} elements."
                )

        # preserve tensor subclass type when unpacking
        if isinstance(self, TensorWithTFOverrideVariable):
            base_vars = [
                wrap_fx_proxy_cls(
                    target_cls=TensorVariable, tx=tx, proxy=self.as_proxy()[i]
                )
                for i in idxes
            ]
            return [
                TensorWithTFOverrideVariable.from_tensor_var(
                    tx, v, self.class_type, self.source
                )
                for v in base_vars
            ]

        return [
            wrap_fx_proxy_cls(target_cls=type(self), tx=tx, proxy=self.as_proxy()[i])
            for i in idxes
        ]

    def call_tree_map(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "UserFunctionVariable",
        map_fn: VariableTracker,
        rest: list[VariableTracker],
        tree_map_kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return map_fn.call_function(tx, [self, *rest], {})

    def valid_size(self) -> bool:
        return self._size is not None

    @property
    def size(self) -> tuple[Any, ...]:
        if self._size is None:
            raise AssertionError("accessing None size in TensorVariable")
        return self._size

    def _strict_mode_banned_ops(self) -> list[str]:
        return torch._dynamo.config._autograd_backward_strict_mode_banned_ops

    def _strict_mode_conditional_banned_ops(self) -> list[str]:
        return (
            torch._dynamo.config._autograd_backward_strict_mode_conditional_banned_ops
        )

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # Tensor.__getitem__ is a custom C slot, not CPython's mp_subscript.
        from .builder import SourcelessBuilder, VariableBuilder
        from .torch_function import can_dispatch_torch_function, dispatch_torch_function

        if self.is_strict_mode(tx) and "__getitem__" in self._strict_mode_banned_ops():
            unimplemented(
                gb_type="Illegal __getitem__ invocation in strict mode",
                context=f"mp_subscript_impl {self} {key}",
                explanation="Dynamo currently does not support __getitem__ "
                "invocation in strict mode.",
                hints=[],
            )

        empty_kwargs: dict[str, VariableTracker] = {}
        static_attr = all_tensor_attrs.get("__getitem__", None)
        if static_attr is not None and can_dispatch_torch_function(
            tx, (self, key), empty_kwargs
        ):
            if self.source:
                func_var = VariableBuilder(
                    tx,
                    AttrSource(AttrSource(self.source, "__class__"), "__getitem__"),
                )(static_attr)
            else:
                func_var = SourcelessBuilder.create(tx, torch.Tensor.__getitem__)
            return dispatch_torch_function(tx, func_var, (self, key), empty_kwargs)

        return self.method___getitem__(tx, key)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: "dict[str, VariableTracker]",
    ) -> VariableTracker:
        from .builder import SourcelessBuilder, VariableBuilder
        from .torch_function import can_dispatch_torch_function, dispatch_torch_function

        if self.is_strict_mode(tx) and name in self._strict_mode_banned_ops():
            unimplemented(
                gb_type="Illegal method invocation in strict mode",
                context=f"call_method {self} {name} {args} {kwargs}",
                explanation="Dynamo currently does not support this method "
                f"({name}) invocation in strict mode.",
                hints=[],
            )

        if name == "__deepcopy__":
            unimplemented(
                gb_type="Attempted to copy.deepcopy a tensor",
                context=f"copy.deepcopy({self})",
                explanation="Dynamo does not support copy.deepcopy() on tensors.",
                hints=[
                    "Avoid calling copy.deepcopy() on tensors inside compiled regions.",
                ],
            )

        # Only override builtin tensor methods
        # The user can manually add override handling
        # with a decorator for other methods (e.g. a dispatch subclass with other methods)
        static_attr = all_tensor_attrs.get(name, None)
        is_base_tensor_method = static_attr is not None

        if (
            can_dispatch_torch_function(tx, tuple([self] + list(args)), kwargs)
            and is_base_tensor_method
        ):
            if self.source and self.source.subguards_allowed():
                func_var = VariableBuilder(
                    tx, AttrSource(AttrSource(self.source, "__class__"), name)
                )(static_attr)
            else:
                func_var = SourcelessBuilder.create(tx, getattr(torch.Tensor, name))

            return dispatch_torch_function(
                tx, func_var, tuple([self] + list(args)), kwargs
            )

        if (
            tx.output.side_effects.is_reconstructing_generator()
            and torch_op_mutates_first_arg(name)
        ):
            tx.output.side_effects.check_allowed_side_effect(self)

        # Declarative named-method dispatch (tp_methods). Mirrors CPython's
        # tp_methods table: arity (derived from CPython's ml_flags) is checked
        # centrally via _check_method_arity, then the handler runs with its
        # native Python signature. A handler returning None declines and falls
        # through to the generic proxy path below, matching the old per-handler
        # fall-through.
        method = self.tp_methods.get(name)
        if method is not None:
            flags = _derive_method_flags(self, name)
            _check_method_arity(self, tx, name, flags, args, kwargs)
            # Realize any LazyVariableTracker in kwargs before calling handler.
            realized_kwargs = {k: v.realize() for k, v in kwargs.items()}
            try:
                result = method.handler(self, tx, *args, **realized_kwargs)
            except TypeError as e:
                unimplemented(
                    gb_type="Unhandled args for method",
                    context=f"call_method {self} {name} {args} {kwargs}",
                    explanation="Dynamo encountered an error while calling "
                    f"the method `{name}`.",
                    hints=[],
                    from_exc=e,
                )
            if result is not None:
                return result

        # Guard against unknown methods reaching the generic proxy path.
        # For traceable wrapper subclasses (DTensor, NestedTensor), class_type
        # is torch.Tensor, so check the example_value's actual type instead.
        example_value = self.proxy.node.meta.get("example_value")
        check_type = (
            type(example_value) if example_value is not None else self.class_type
        )
        if not hasattr(check_type, name):
            unimplemented(
                gb_type="Unhandled tensor method",
                context=f"call_method {self} {name} {args} {kwargs}",
                explanation=f"Tensor method `{name}` is not defined on "
                f"{check_type.__name__} and does not have an explicit "
                "handler in TensorVariable.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

        from .builder import wrap_fx_proxy

        try:
            proxy = tx.output.create_proxy(
                "call_method",
                name,
                *proxy_args_kwargs([self, *args], kwargs),
            )
        except NotImplementedError as e:
            unimplemented(
                gb_type="Unsupported argument type in tensor method call",
                context=f"call_method {self} {name} {args} {kwargs}",
                explanation=f"Dynamo could not create a proxy for an argument in the call "
                f"to Tensor.{name}(). This usually means an unsupported type was passed "
                f"as an argument to a tensor method.",
                hints=[*graph_break_hints.SUPPORTABLE],
                from_exc=e,
            )

        # [Note: Inplace ops and VariableTracker metadata]
        # For inplace operations, we need to propagate tensor metadata from the
        # arguments to self. For example:
        #   x.add_(y) where y.requires_grad=True => x.requires_grad becomes True
        # We detect inplace ops by checking if self's fake tensor version changes
        # after wrap_fx_proxy (which runs get_fake_value internally).
        # Some inplace ops mutate metadata even without tensor arguments, e.g.
        # as_strided_ mutates size/stride from integer/list arguments.

        # See ops_consuming_unbacked_scalars in torch.py for the full allowlist
        # and reasoning.
        from .torch import methods_consuming_unbacked_scalars

        ctx = (
            tx.fake_mode.shape_env.ignore_fresh_unbacked_symbols
            if tx.fake_mode
            and tx.fake_mode.shape_env
            and name in methods_consuming_unbacked_scalars
            and any(
                isinstance(v, TensorVariable) and v.ndim == 0
                for v in chain(args, kwargs.values())
            )
            else nullcontext
        )

        version_before = self._get_fake_version()
        with ctx():
            result = wrap_fx_proxy(tx, proxy)
        self._sync_if_inplace_mutation(tx, version_before)

        return result

    def method_size(
        self, tx: "InstructionTranslatorBase", *args: Any, **kwargs: Any
    ) -> VariableTracker | None:
        return self._method_size_stride("size", *args, **kwargs)

    def method_stride(
        self, tx: "InstructionTranslatorBase", *args: Any, **kwargs: Any
    ) -> VariableTracker | None:
        return self._method_size_stride("stride", *args, **kwargs)

    def method_storage_offset(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        if self.source is None or not self.source.subguards_allowed():
            return None

        fake = self.proxy.node.meta.get("example_value")
        if fake is None:
            return None

        storage_offset = fake.storage_offset()
        if not isinstance(storage_offset, int):
            return None

        source = TensorPropertySource(self.source, TensorProperty.STORAGE_OFFSET)
        install_guard(
            source.make_guard(GuardBuilder.EQUALS_MATCH),
            recompile_hint=(
                "Dynamo guards this tensor's storage offset because it "
                "traced a storage_offset() call whose result may affect "
                "calculations or control flow. Even empty views can have "
                "different offsets if their slices start at different "
                "positions, so a later empty view can fail this guard."
            ),
        )
        return ConstantVariable.create(storage_offset, source=source)

    def _method_size_stride(
        self, name: str, dim: Any | None = None
    ) -> VariableTracker | None:
        dim = guard_if_dyn(dim)

        def make_const_size_variable(x: Sequence[Any], **options: Any) -> SizeVariable:
            return SizeVariable(
                [ConstantVariable.create(y, **options) for y in x], **options
            )

        RetVariable = (
            make_const_size_variable if name == "size" else ConstantVariable.create
        )

        # Technically, this should not be necessary, but I'm including it
        # for enhanced BC, in case example_value is sometimes not set
        # (it really should always be set though!)
        if name != "size":
            r = getattr(self, name)
        elif name == "size" and self.valid_size():
            r = self.size
        else:
            r = None

        if r is not None:
            if dim is None:
                return RetVariable(r)
            else:
                return ConstantVariable.create(r[dim])

        # It might still be constant!  Consult the fake tensor and see
        if (fake := self.proxy.node.meta.get("example_value")) is not None:
            if dim is None:
                fake_r = getattr(fake, name)()
                if not has_free_symbols(fake_r):
                    # int conversion for safety, in case a SymInt refined
                    # to constant
                    return RetVariable(tuple(int(r) for r in fake_r))
            else:
                fake_r = getattr(fake, name)(dim)
                if not has_free_symbols(fake_r):
                    return ConstantVariable.create(int(fake_r))
        return None

    def method_numel(self, tx: "InstructionTranslatorBase") -> VariableTracker | None:
        if self.valid_size():
            return VariableTracker.build(tx, product(self.size))

        # It might still be constant!  Consult the fake tensor and see
        if (fake := self.proxy.node.meta.get("example_value")) is not None:
            fake_r = fake.numel()
            if not has_free_symbols(fake_r):
                return VariableTracker.build(tx, int(fake_r))
        return None

    method_nelement = method_numel

    def method_dim(self, tx: "InstructionTranslatorBase") -> VariableTracker | None:
        if self.ndim is not None:
            return VariableTracker.build(tx, self.ndim)
        return None

    method_ndimension = method_dim

    def method_is_floating_point(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if self.dtype is not None:
            return VariableTracker.build(tx, self.dtype.is_floating_point)
        return None

    def method_is_inference(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if config.fake_tensor_disable_inference_mode:
            unimplemented(
                gb_type="Encountered tensor.is_inference() during tracing",
                context="",
                explanation="tensor.is_inference() is not supported",
                hints=[
                    *graph_break_hints.FUNDAMENTAL,
                    *graph_break_hints.INFERENCE_MODE,
                ],
            )
        if (fake := self.proxy.node.meta.get("example_value")) is not None:
            return VariableTracker.build(tx, fake.is_inference())
        return None

    def method_is_complex(
        self, tx: "InstructionTranslatorBase"
    ) -> ConstantVariable | None:
        if self.dtype is not None:
            return VariableTracker.build(tx, self.dtype.is_complex)
        return None

    def method_is_contiguous(
        self,
        tx: "InstructionTranslatorBase",
        memory_format: VariableTracker | None = None,
    ) -> ConstantVariable | None:
        memory_format_const = (
            memory_format.as_python_constant()
            if memory_format is not None
            else torch.contiguous_format
        )
        if self.is_contiguous is not None:
            # pyrefly: ignore[not-iterable]
            return VariableTracker.build(tx, memory_format_const in self.is_contiguous)
        elif (fake := self.proxy.node.meta.get("example_value")) is not None:
            return VariableTracker.build(
                tx, fake.is_contiguous(memory_format=memory_format_const)
            )
        return None

    def method_is_pinned(
        self,
        tx: "InstructionTranslatorBase",
        device: VariableTracker | None = None,
    ) -> ConstantVariable | None:
        # ATen is_pinned() is always false for non-CPU tensors. CPU pinning can
        # vary without changing Dynamo's tensor metadata guards, so leave it to
        # the generic path. Tensor subclasses can override is_pinned through
        # __torch_dispatch__, so preserve dispatch for them too.
        no_device = device is None or (
            isinstance(device, ConstantVariable) and device.value is None
        )
        example_value = self.proxy.node.meta.get("example_value")
        if (
            no_device
            and self.device is not None
            and self.device.type != "cpu"
            and not is_traceable_wrapper_subclass(example_value)
        ):
            return VariableTracker.build(tx, False)
        return None

    def method_type(
        self,
        tx: "InstructionTranslatorBase",
        dtype: Any | None = None,
        non_blocking: bool = False,
        **kwargs: Any,
    ) -> VariableTracker | None:
        if (
            dtype is None
            and self.dtype is not None
            and isinstance(self.device, torch.device)
        ):
            tensortype = next(
                k for k, v in tensortype_to_dtype.items() if self.dtype in v
            )
            if self.device.type == "cpu":
                return VariableTracker.build(tx, f"torch.{tensortype.__name__}")
            else:
                return VariableTracker.build(
                    tx, f"torch.{self.device.type}.{tensortype.__name__}"
                )
        elif (
            dtype is not None
            and fqn(type(dtype.as_python_constant())) == "torch.tensortype"
        ):
            # torch.FloatTensor, etc. are all of type "torch.tensortype".
            # torch.fx's tracer fails on these types, because it doesn't support arguments of torch.tensortype type.
            # So, we pass it in as a string (which is also supported, see above implementation for .type() with 0 args)
            tensor_type = dtype.as_python_constant()
            tensor_type_const = VariableTracker.build(tx, fqn(tensor_type))

            from .builder import wrap_fx_proxy

            if non_blocking:
                kwargs = {"non_blocking": non_blocking, **kwargs}

            return wrap_fx_proxy(
                tx,
                tx.output.create_proxy(
                    "call_method",
                    "type",
                    *proxy_args_kwargs([self, tensor_type_const], kwargs),
                ),
            )
        return None

    def method_as_subclass(
        self, tx: "InstructionTranslatorBase", cls: VariableTracker
    ) -> "TensorWithTFOverrideVariable":
        if isinstance(cls, TensorSubclassVariable) and cls.source:
            from .torch_function import TensorWithTFOverrideVariable

            py_cls = cls.as_python_constant()
            var = TensorWithTFOverrideVariable.from_tensor_var(
                tx, self, py_cls, cls.source
            )
            # See NOTE [Side effect tracking for newly constructed tensor]
            tx.output.side_effects._track_obj(
                object(), var, mutation_type_cls=AttributeMutationNew
            )
            return var
        unimplemented(
            gb_type="Argument of `as_subclass` must be a non-dispatcher-style tensor subclass",
            context=f"{self}.as_subclass({cls})",
            explanation="Currently not supported",
            hints=[
                "Avoid this call or move it outside `torch.compile` region",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def method_get_device(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        if isinstance(self.device, torch.device):
            from torch.fx.experimental.proxy_tensor import _coor_device_index_is_current

            if _coor_device_index_is_current(self.device):
                # An int has no index-less form meaning "this rank's device". Read
                # the index at runtime, as x.device.index does under CooR.
                return _current_device_index_variable(tx)
            index = self.device.index if self.device.type != "cpu" else -1
            return VariableTracker.build(tx, index)
        return None

    def method_element_size(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return VariableTracker.build(tx, self.dtype.itemsize)

    def method_numpy(
        self, tx: "InstructionTranslatorBase", *, force: VariableTracker | bool = False
    ) -> "NumpyNdarrayVariable":
        if not config.trace_numpy:
            unimplemented(
                gb_type="Tensor.numpy() with trace_numpy=False",
                context=f"call_method {self} numpy",
                explanation="`Tensor.numpy()` was called, but the `trace_numpy` "
                "configuration was manually disabled.",
                hints=[
                    "Set `torch._dynamo.config.trace_numpy = True` to allow "
                    "Dynamo to trace through NumPy.",
                ],
            )
        if not np:
            unimplemented(
                gb_type="Tensor.numpy() without NumPy installed",
                context=f"call_method {self} numpy",
                explanation="`Tensor.numpy()` was called, but the NumPy library "
                "is not available in the current environment.",
                hints=[
                    "Ensure NumPy is installed in your Python environment.",
                ],
            )
        if self.layout != torch.strided:
            raise TypeError(
                f"can't convert {self.layout} layout tensor to numpy. Use Tensor.to_dense() first"
            )

        # We don't check that the tensor is on CPU when force is False, as this
        # allows us to execute NumPy code on CUDA. Same for requires_grad=True
        if force and force.as_python_constant():  # type: ignore[attr-defined]
            # If the user set force=True we try to preserve the semantics (no gradients, move to CPU...)
            t = self.call_method(tx, "detach", [], {})
            proxy = tx.output.create_proxy("call_method", "cpu", (t.as_proxy(),), {})
        else:
            # Hacky way to create a view of self that will be marked as NumpyNdarrayVariable
            proxy = tx.output.create_proxy(
                "call_method", "view_as", *proxy_args_kwargs([self, self], {})
            )
        return NumpyNdarrayVariable.create(tx, proxy)

    def method_tolist(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .builder import wrap_fx_proxy

        def tolist(tensor: torch.Tensor, sub_proxy: torch.fx.Proxy) -> Any | list[Any]:
            def wrap(i: Any, sub_proxy: torch.fx.Proxy) -> VariableTracker:
                return wrap_fx_proxy(
                    tx,
                    sub_proxy.item(),
                )

            if tensor.dtype not in [
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ]:
                unimplemented(
                    gb_type="Tensor.tolist() with non-integer tensor",
                    context=f"call_method {self} to_list",
                    explanation="Dynamo currently does not support tracing "
                    "`tolist()` on non-integer tensors.",
                    hints=[
                        "Ensure the input tensor to `tolist()` is an integer "
                        "type (e.g., int8, int16, int32, int64)."
                    ],
                )

            if tensor.dim() == 0:
                return wrap(tensor, sub_proxy)

            if tensor.dim() == 1:
                return [wrap(val, sub_proxy[i]) for i, val in enumerate(tensor)]

            return [
                tolist(sub_tensor, sub_proxy=sub_proxy[i])
                for i, sub_tensor in enumerate(tensor)
            ]

        tensor = self.as_proxy().node.meta["example_value"]
        out = tolist(tensor, self.as_proxy())
        return VariableTracker.build(tx, out)

    def _collect_backward_inputs(
        self, vars_iter: Iterable[VariableTracker], error_on_non_leaf: bool = False
    ) -> list[VariableTracker] | None:
        """
        Collect unique leaf tensors from vars_iter for backward.

        Only collects leaf tensors (no grad_fn). Non-leaf tensors are skipped
        (or error if error_on_non_leaf=True) because when auto-detecting inputs,
        we must not stop gradients at non-leafs - they are intermediates, and the
        real leaf tensors (parameters) are further up the autograd graph.

        Deduplicates by proxy.node.
        Returns list of unique leaf tensor variables.
        """
        from ..source import SyntheticLocalSource

        result = []
        seen_nodes: set[torch.fx.Node] = set()
        for var in vars_iter:
            if isinstance(var, TensorVariable) and var.requires_grad:
                # Non-leaf tensors (has_grad_fn=True) must be skipped because:
                # 1. Semantically: they're intermediates, not the leaves we want gradients for
                # 2. Implementation: the backward rewrite can't handle .grad on non-leafs
                #    (Dynamo creates GetAttrVariable instead of TensorVariable)
                #
                # In-graph created tensors without proper source also can't be handled
                # when user explicitly passes them as inputs, because
                # subguards_allowed() returns False for SyntheticLocalSource.
                # However, in auto-detect mode (error_on_non_leaf=False), source-less
                # leaves are valid backward targets — they gained requires_grad via
                # requires_grad_() and accumulate_grad_ writes to .grad directly.
                if var.has_grad_fn:
                    if error_on_non_leaf:
                        unimplemented(
                            gb_type="backward() with non-leaf tensor",
                            context=f"backward(inputs=[...]) with non-leaf tensor: {var}",
                            explanation="backward(inputs=[...]) with non-leaf tensors is not yet supported.",
                            hints=[
                                "Only pass leaf tensors (parameters, graph inputs) to backward(inputs=...)",
                            ],
                        )
                elif error_on_non_leaf and (
                    not var.source or isinstance(var.source, SyntheticLocalSource)
                ):
                    unimplemented(
                        gb_type="backward() with in-graph created tensor",
                        context=f"backward(inputs=[...]) with in-graph created tensor: {var}",
                        explanation="backward(inputs=[...]) with tensors created inside the "
                        "compiled function is not yet supported.",
                        hints=[
                            "Only pass tensors that are inputs to the compiled function or captured from outside",
                        ],
                    )
                else:
                    node = var.proxy.node
                    if node not in seen_nodes:
                        seen_nodes.add(node)
                        result.append(var)
        # pyrefly: ignore [bad-return]
        return result

    def method_backward(
        self,
        tx: "InstructionTranslatorBase",
        gradient: VariableTracker | None = None,
        retain_graph: VariableTracker | None = None,
        create_graph: VariableTracker | None = None,
        inputs: VariableTracker | None = None,
    ) -> VariableTracker | None:
        """
        Trace tensor.backward() by rewriting as autograd.grad() + accumulate_grad.

        Implementation:
        1. Collect leaf tensors to compute gradients for
        2. Call autograd.grad(loss, inputs) to compute gradients
        3. For each leaf tensor, call accumulate_grad to update .grad

        Non-leaf tensor handling:
        - Auto-detect (inputs=None): Non-leaf tensors are silently skipped.
          This matches eager where only leaves get .grad.
        - User-provided (inputs=[...]): Errors if any non-leaf tensor is found.
          While eager backward(inputs=[non_leaf]) works, Dynamo cannot trace it
          because the backward rewrite accesses .grad, and Dynamo creates
          a generic GetAttrVariable for .grad on non-leaf tensors (instead of a
          TensorVariable), which cannot be used in tensor operations.

        TODO: Support non-leaf tensors by fixing .grad access on non-leaf in Dynamo.
        """
        if not config.trace_autograd_ops:
            if (
                tx.parent is not None
                and tx.should_compile_partial_graph()
                and not tx.maybe_has_backedge()
            ):
                tx.output._check_requires_grad_intermediate_outputs([self], tx)
            unimplemented(
                gb_type="Unsupported Tensor.backward() call",
                context=f"call_method {self} backward {gradient} {retain_graph} {create_graph} {inputs}",
                explanation="Dynamo currently does not support tracing `Tensor.backward()` when trace_autograd_ops is off.",
                hints=["Set torch._dynamo.trace_autograd_ops=True"],
            )

        if not self.requires_grad and not self.has_grad_fn:
            raise TorchRuntimeError(
                "tensor does not require grad and does not have a grad_fn"
            )

        # Step 1: Collect leaf tensors to compute gradients for
        #
        # Note: We rely on the autograd.grad handler to validate that the generated
        # autograd.grad call is legal (i.e., doesn't traverse external grad_fns).
        # If the loss depends on leaves we don't know about, the autograd.grad
        # handler will catch it via the external_grad_fns check.
        auto_detect = inputs is None
        if auto_detect:
            # Sources can be either user inputs (params are included here)
            # or parameters that are created in forward.
            all_vars = chain(
                tx.output.leaf_var_creation_order,
                tx.output.input_source_to_var.values(),
            )
            input_vars = self._collect_backward_inputs(all_vars)
            if not input_vars:
                # No leaf tensors found - nothing to accumulate gradients into.
                # This matches eager behavior where backward() is a no-op if there
                # are no leaves requiring grad.
                return ConstantVariable.create(None)
        else:
            if isinstance(inputs, variables.MappingProxyVariable) and inputs.source:
                unimplemented(
                    gb_type="autograd inputs from an external mapping proxy",
                    context="",
                    explanation="Dynamo cannot identify the underlying mapping or its items/values overrides.",
                    hints=["Construct the mapping proxy inside the compiled region."],
                    skip_frame=True,
                    preserve_skip_frame_after_inline=True,
                )
            if issubclass(inputs.python_type(), Mapping):
                values = inputs.call_method(tx, "values", [], {})
                iterator = VariableTracker.build(tx, iter).call_function(
                    tx, [values], {}
                )
                provided_vars = unpack_iterable(tx, iterator)
            elif isinstance(inputs, variables.BaseListVariable):
                provided_vars = inputs.items
            else:
                provided_vars = [inputs]
            input_vars = self._collect_backward_inputs(
                provided_vars, error_on_non_leaf=True
            )
            if not input_vars:
                # User explicitly provided inputs but none were valid leaf tensors.
                # This would cause "grad requires non-empty inputs" error at runtime.
                unimplemented(
                    gb_type="backward() with empty inputs",
                    context="backward(inputs=[...]) resulted in no valid leaf tensors",
                    explanation="backward(inputs=[...]) requires at least one valid leaf tensor.",
                    hints=[
                        "Ensure at least one tensor in inputs is a leaf (requires_grad=True, no grad_fn)",
                    ],
                )

        # Build autograd.grad call
        grad_kwargs = {"allow_unused": VariableTracker.build(tx, auto_detect)}
        if retain_graph is not None:
            grad_kwargs["retain_graph"] = retain_graph
        if create_graph is not None:
            grad_kwargs["create_graph"] = create_graph

        inputs_var = VariableTracker.build(tx, input_vars)
        grad_args = [self, inputs_var]
        if gradient is not None:
            grad_args.append(gradient)

        autograd_grad_fn = VariableTracker.build(tx, torch.autograd.grad)
        grads_var = autograd_grad_fn.call_function(tx, grad_args, grad_kwargs)

        # Accumulate gradients for unique leaf tensors under no_grad context
        # to replicate eager autograd engine.
        from .ctx_manager import GradModeVariable

        grad_mode_var = GradModeVariable.create(tx, False, initialized=True)
        grad_mode_var.enter(tx)

        accumulate_grad_fn = VariableTracker.build(
            tx, torch.ops.inductor.accumulate_grad_.default
        )
        if input_vars is None:
            raise AssertionError("input_vars must not be None")
        for idx, input_var in enumerate(input_vars):
            grad_i = grads_var.call_method(
                tx, "__getitem__", [VariableTracker.build(tx, idx)], {}
            )
            accumulate_grad_fn.call_function(tx, [input_var, grad_i], {})

        grad_mode_var.exit(tx)

        return ConstantVariable.create(None)

    def method_data_ptr(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> "DataPtrVariable":
        return DataPtrVariable.create(self)

    def method_const_data_ptr(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> "DataPtrVariable":
        return DataPtrVariable.create(self, method_name="const_data_ptr")

    def method_record_stream(
        self,
        tx: "InstructionTranslatorBase",
        stream: VariableTracker,
    ) -> VariableTracker:
        from .streams import StreamVariable

        if not isinstance(stream, StreamVariable):
            raise RuntimeError(
                f"record_stream() expects a Stream argument, got {stream.python_type().__name__}"
            )
        tx.output.create_proxy(
            "call_function",
            torch.ops.streams.record_stream,
            (self.as_proxy(), stream.user_object_index),
            {},
        )
        return ConstantVariable.create(None)

    def method_item(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> None:
        # We enable capture_scalar_outputs when full_graph=True by default.
        if not tx.one_graph and not config.capture_scalar_outputs:
            self._warn_capture_scalar_outputs()
            unimplemented(
                gb_type="Unsupported Tensor.item() call with capture_scalar_outputs=False",
                context=f"call_method {self} item {args} {kwargs}",
                explanation="Dynamo does not support tracing `Tensor.item()` "
                "with config.capture_scalar_outputs=False.",
                hints=[
                    "Set `torch._dynamo.config.capture_scalar_outputs = True` "
                    "or `export TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1` "
                    "to include these operations in the captured graph.",
                ],
            )
        return None

    def nb_index_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: only integer tensors of a single element can be converted
        # to an index. Mirrors THPVariable_index_scalar in
        # https://github.com/pytorch/pytorch/blob/7cfd054075b/tools/autograd/templates/python_variable_methods.cpp#L372-L385
        if self.dtype is not None and (
            not self.dtype.is_floating_point and not self.dtype.is_complex
        ):
            item = self.call_method(tx, "item", [], {})
            from .builder import wrap_fx_proxy

            return wrap_fx_proxy(
                tx=tx,
                proxy=tx.output.create_proxy(
                    "call_function",
                    sym_int,
                    (item.as_proxy(),),
                    {},
                ),
            )
        raise_type_error(
            tx, "only integer tensors of a single element can be converted to an index"
        )

    def nb_int_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: THPVariable_integral_scalar handles both integer and float
        # tensors (floats are truncated to int). Complex tensors raise
        # RuntimeError at runtime.
        if self.dtype is not None and self.dtype.is_complex:
            raise_observed_exception(
                RuntimeError,
                tx,
                args=["value cannot be converted to type int64_t without overflow"],
            )
        # For known non-complex dtypes and unknown dtype (None), emit the
        # proxy and let it fail at runtime if the dtype is unsupported.
        item = self.call_method(tx, "item", [], {})
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_function",
                sym_int,
                (item.as_proxy(),),
                {},
            ),
        )

    def method___int__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.nb_int_impl(tx)

    def nb_float_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # CPython: THPVariable_float_scalar dispatches to double.
        # Complex tensors raise RuntimeError at runtime.
        if self.dtype is not None and self.dtype.is_complex:
            raise_observed_exception(
                RuntimeError,
                tx,
                args=["value cannot be converted to type double without overflow"],
            )
        item = self.call_method(tx, "item", [], {})
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_function",
                sym_float,
                (item.as_proxy(),),
                {},
            ),
        )

    def method___float__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.nb_float_impl(tx)

    def nb_negative_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function",
                operator.neg,
                (self.as_proxy(),),
                {},
            ),
        )

    def method___neg__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.nb_negative_impl(tx)

    def nb_positive_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function",
                operator.pos,
                (self.as_proxy(),),
                {},
            ),
        )

    def method___pos__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.nb_positive_impl(tx)

    def nb_absolute_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function",
                operator.abs,
                (self.as_proxy(),),
                {},
            ),
        )

    def method___abs__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.nb_absolute_impl(tx)

    def nb_invert_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function",
                operator.invert,
                (self.as_proxy(),),
                {},
            ),
        )

    def method___invert__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.nb_invert_impl(tx)

    def method___index__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.nb_index_impl(tx)

    @staticmethod
    def _valid_index_int(
        vt: VariableTracker,
        allow_none: bool = False,
        allow_unbacked: bool = True,
        bounds: tuple[int, int] | None = (-(1 << 63), 1 << 63),
    ) -> VariableTracker | None:
        """Validate a realized int/SymInt index without installing guards."""
        e = vt.realize()
        if isinstance(e, ConstantVariable):
            v = e.value
            if type(v) in (int, bool):
                return e if bounds is None or bounds[0] <= v < bounds[1] else None
            return e if v is None and allow_none else None
        if isinstance(e, SymNodeVariable) and e.python_type() is int:
            s = e.sym_num
            if not allow_unbacked and has_free_unbacked_symbols(s):
                return None
            if isinstance(s, torch.SymInt) and s.node.is_nested_int():
                return None
            hint = getattr(s.node, "hint", None) if isinstance(s, torch.SymInt) else s
            if bounds and type(hint) is int and not (bounds[0] <= hint < bounds[1]):
                return None
            return e
        return None

    def _decompose_unbacked_tuple_getitem(
        self, tx: "InstructionTranslatorBase", index: VariableTracker
    ) -> VariableTracker | None:
        """Peel unbacked slices/selects via getitem to bind offset and check bounds."""
        if self.ndim is None or self.is_nested:
            return None
        if isinstance(self, NumpyNdarrayVariable):
            return None
        index = index.realize()
        if not isinstance(index, variables.TupleVariable) or len(index.items) <= 1:
            return None
        if type(index) not in (variables.TupleVariable, SizeVariable):
            return None
        bso = torch.fx.experimental._config.backed_size_oblivious
        has_sym = has_free_symbols if bso else has_free_unbacked_symbols
        items: list[VariableTracker] = []
        dims: list[int] = []
        peel_idx: int | None = None
        ellipsis_idx: int | None = None
        last_non_noop = -1
        has_advanced = False
        # Single left-to-right pass matching proxy_args_kwargs realization order.
        for idx, raw in enumerate(index.items):
            item = raw.realize()
            if has_torch_function(item):
                return None
            items.append(item)
            if item.is_constant_none():
                dims.append(0)
            elif isinstance(item, ConstantVariable) and item.value is Ellipsis:
                if ellipsis_idx is not None:
                    return None
                ellipsis_idx = idx
                dims.append(0)
            elif isinstance(item, ConstantVariable) and type(item.value) is bool:
                has_advanced = True
                dims.append(0)
            elif self._valid_index_int(item) is not None:
                if peel_idx is None and isinstance(item, SymNodeVariable):
                    if has_sym(item.sym_num):
                        peel_idx = idx
                last_non_noop = idx
                dims.append(1)
            elif isinstance(item, variables.SliceVariable):
                bounds: list[VariableTracker] = []
                for raw_b, lim in zip(item.items, (None, None, (1, 1 << 63))):
                    b = self._valid_index_int(raw_b, allow_none=True, bounds=lim)
                    if b is None:
                        return None
                    bounds.append(b)
                start, stop, step = bounds
                if peel_idx is None and isinstance(start, SymNodeVariable):
                    if has_sym(start.sym_num):
                        peel_idx = idx
                if not (
                    start.is_constant_none()
                    and stop.is_constant_none()
                    and (step.is_constant_none() or step.is_constant_match(1))
                ):
                    last_non_noop = idx
                dims.append(1)
            elif isinstance(item, TensorVariable):
                has_advanced = True
                if item.dtype in (torch.bool, torch.uint8) and item.ndim is not None:
                    dims.append(item.ndim)
                elif item.dtype in (torch.int64, torch.int32):
                    dims.append(1)
                else:
                    return None
            elif (
                isinstance(item, variables.BaseListVariable)
                and type(item)
                in (variables.ListVariable, variables.TupleVariable, SizeVariable)
                and all(
                    self._valid_index_int(v, allow_unbacked=False) is not None
                    for v in item.items
                )
            ):  # List indices with unbacked SymInts fail tensor creation.
                has_advanced = True
                dims.append(1)
            else:
                return None
        if peel_idx is None:
            return None
        specified = sum(dims)
        if specified > self.ndim or not (has_advanced or last_non_noop > peel_idx):
            return None
        if ellipsis_idx is not None:
            dims[ellipsis_idx] = self.ndim - specified
        from .builder import wrap_fx_proxy

        full = variables.SliceVariable([ConstantVariable.create(None)] * 3)
        item = items[peel_idx]
        step_idx = variables.TupleVariable([full] * sum(dims[:peel_idx]) + [item])
        step_proxy = tx.output.create_proxy(
            "call_function", operator.getitem, *proxy_args_kwargs([self, step_idx], {})
        )
        out = wrap_fx_proxy(tx, step_proxy)
        if not isinstance(out, TensorVariable):
            raise AssertionError(type(out))
        mid = [] if isinstance(item, SymNodeVariable) else [full]
        rem = variables.TupleVariable(items[:peel_idx] + mid + items[peel_idx + 1 :])
        return out.method___getitem__(tx, rem)

    def method___getitem__(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if not kwargs and len(args) == 1:
            decomposed = self._decompose_unbacked_tuple_getitem(tx, args[0])
            if decomposed is not None:
                return decomposed

        if isinstance(args[0], SymNodeVariable):
            # Standard indexing will force specialization due to
            # __index__.  Rewrite as a regular torch op which will
            # trace fine
            fn, args = (  # type: ignore[assignment]
                torch.select,
                [
                    VariableTracker.build(tx, 0),
                    args[0],
                ],
            )
        else:
            fn = operator.getitem

        proxy = tx.output.create_proxy(
            "call_function",
            fn,
            *proxy_args_kwargs([self] + list(args), kwargs),
        )

        return wrap_fx_proxy(tx, proxy)

    @staticmethod
    @functools.cache
    def _warn_capture_scalar_outputs() -> None:
        user_stack = torch._guards.TracingContext.extract_stack()
        user_stack_formatted = format_user_stack(user_stack)
        log.warning(
            textwrap.dedent(
                """\
                    Graph break from `Tensor.item()`, consider setting:
                        torch._dynamo.config.capture_scalar_outputs = True
                    or:
                        env TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1
                    to include these operations in the captured graph.

                    Graph break: from user code at:
                    %s
                """
            ),
            user_stack_formatted,
        )

    def method___len__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.sq_length_impl(tx)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Sequence length for tensors (size along first dimension)."""
        # Mirror eager Tensor.__len__: a 0-d tensor has no first dimension.
        if self.ndim == 0:
            raise_observed_exception(TypeError, tx, args=["len() of a 0-d tensor"])
        return self.call_method(tx, "size", [VariableTracker.build(tx, 0)], {})

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return ListIteratorVariable(
            self.unpack_var_sequence(tx), mutation_type=ValueMutationNew()
        )

    def method___iter__(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.tp_iter_impl(tx)

    def method_addcmul_(
        self,
        tx: "InstructionTranslatorBase",
        tensor1: Any,
        tensor2: Any,
        *,
        value: Any | None = None,
    ) -> Any | None:
        if value is not None and config.enable_dynamo_decompositions:
            from torch._inductor import inductor_prims

            fma_var = _create_internal_torch_function(inductor_prims.fma)
            constant = (
                value.as_python_constant() if value.is_python_constant() else None
            )
            device = self.device if isinstance(self.device, torch.device) else None
            if all(
                t.is_tensor() and t.dtype is not None and t.dtype.is_floating_point
                for t in (self, tensor1, tensor2)
            ) and inductor_prims.addcmul_uses_single_fma(device, self.dtype, constant):
                # Integer or bool inputs keep the mul path below: negating
                # them before promotion would wrap, or raise for bool.
                # Match ATen's single FMA directly, rather than hoping the
                # backend contracts mul(tensor1, tensor2) into the FMA.
                if constant == -1:
                    tensor1 = _create_internal_torch_function(torch.neg).call_function(
                        tx, [tensor1], {}
                    )
                result = fma_var.call_function(tx, [tensor1, tensor2, self], {})
            else:
                mul_var = _create_internal_torch_function(torch.mul)
                product = mul_var.call_function(tx, [tensor1, tensor2], {})
                result = fma_var.call_function(tx, [product, value, self], {})
            return self.call_method(tx, "copy_", [result], {})
        return None

    def mp_ass_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        if value is None:
            raise_type_error(tx, "Tensor does not support deleting items")
        return self.method___setitem__(tx, key, value)

    def method___setitem__(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker,
    ) -> VariableTracker:
        proxy = tx.output.create_proxy(
            "call_function",
            operator.setitem,
            *proxy_args_kwargs([self, key, value], {}),
        )

        # See Note [Inplace ops and VariableTracker metadata]
        # __setitem__ is always an inplace operation. We need to run fake execution
        # and propagate metadata if self was mutated.
        # The context managers handle saved tensor hooks and unbacked symbols.
        version_before = self._get_fake_version()

        with (
            torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing(),
            tx.fake_mode.shape_env.ignore_fresh_unbacked_symbols()
            if tx.fake_mode and tx.fake_mode.shape_env
            else nullcontext(),
        ):
            get_fake_value(proxy.node, tx, allow_non_graph_fake=False)

        self._sync_if_inplace_mutation(tx, version_before)

        if tx.output.track_nodes_for_deduplication:
            tx.output.region_tracker.add_node_mutation(proxy.node, 0)

        return ConstantVariable.create(None)

    def method_resize_(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> NoReturn:
        unimplemented(
            gb_type="Unsupported Tensor.resize_() call",
            context=f"call_method {self} resize_ {args} {kwargs}",
            explanation="Dynamo currently does not support tracing `Tensor.resize_()`.",
            hints=[],
        )

    def method_resize_as_(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> NoReturn:
        unimplemented(
            gb_type="Unsupported Tensor.resize_as_() call",
            context=f"call_method {self} resize_as_ {args} {kwargs}",
            explanation="Dynamo currently does not support tracing `Tensor.resize_as_()`.",
            hints=[],
        )

    def method_sparse_resize_(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> NoReturn:
        unimplemented(
            gb_type="Unsupported Tensor.sparse_resize_() call",
            context=f"call_method {self} sparse_resize_ {args} {kwargs}",
            explanation="Dynamo currently does not support tracing `Tensor.sparse_resize_()`.",
            hints=[],
        )

    def method_sparse_resize_and_clear_(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> NoReturn:
        unimplemented(
            gb_type="Unsupported Tensor.sparse_resize_and_clear_() call",
            context=f"call_method {self} sparse_resize_and_clear_ {args} {kwargs}",
            explanation="Dynamo currently does not support tracing `Tensor.sparse_resize_and_clear_()`.",
            hints=[],
        )

    def method_set_(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> None:
        if len(args) > 1:
            # torch.Tensor.set_() has several overloads.
            # aten::set_.source_Tensor(Tensor) gets special handling
            # in AOTAutograd and functionalization, because it is the most common
            # overload and is used by FSDP.
            # graph-breaking on aten::set_source_Tensor_storage_offset for now,
            # unless we find that we need to make it work.
            unimplemented(
                gb_type="Unsupported Tensor.set_() call",
                context=f"call_method {self} set_ {args} {kwargs}",
                explanation="Dynamo currently does not support tracing `Tensor.set_()` "
                "overloads that include more than one argument.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return None

    def method_add_(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        *,
        alpha: VariableTracker | None = None,
    ) -> VariableTracker | None:
        # Tensor alpha: ATen would call .item() and fma internally.
        # Use fma directly to avoid the item() graph break.
        if (
            alpha is not None
            and isinstance(alpha, TensorVariable)
            and config.enable_dynamo_decompositions
        ):
            from torch._inductor import inductor_prims

            fma_var = _create_internal_torch_function(inductor_prims.fma)
            result = fma_var.call_function(tx, [other, alpha, self], {})
            return self.call_method(tx, "copy_", [result], {})
        return None

    def method_addcdiv_(
        self,
        tx: "InstructionTranslatorBase",
        tensor1: "TensorVariable",
        tensor2: "TensorVariable",
        *,
        value: VariableTracker | None = None,
    ) -> VariableTracker | None:
        if value is not None and config.enable_dynamo_decompositions:
            result = _create_internal_torch_function(torch.div).call_function(
                tx, [tensor1, tensor2], {}
            )
            from torch._inductor import inductor_prims

            fma_var = _create_internal_torch_function(inductor_prims.fma)
            fma_result = fma_var.call_function(tx, [result, value, self], {})
            return self.call_method(tx, "copy_", [fma_result], {})
        return None

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # Rewrite __contains__ here so that downstream passes can trace through
        # without dealing with unbacked symbool. Roughly the code we translate is:
        # def __contains__(self, x):
        #     return (x == self).any().item()
        result = _create_internal_torch_function(torch.eq).call_function(
            tx, [self, item], {}
        )
        result = _create_internal_torch_function(torch.any).call_function(
            tx, [result], {}
        )
        return result.call_method(tx, "item", [], {})

    def method___contains__(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        return self.sq_contains_impl(tx, arg)

    def method_register_hook(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        return self._method_register_hook(tx, "register_hook", *args, **kwargs)

    def method_register_post_accumulate_grad_hook(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        return self._method_register_hook(
            tx, "register_post_accumulate_grad_hook", *args, **kwargs
        )

    def _method_register_hook(
        self, tx: "InstructionTranslatorBase", name: str, hook: VariableTracker
    ) -> VariableTracker:
        # Note - do not arbitrarily add hooks here - make sure they match the same contract
        # see [On tensor.register_hook]

        if not self.source:
            # For intermediate tensors (those without a source), we have two approaches:
            # 1. When compiled autograd is enabled: use BackwardState to defer hook execution
            # 2. When compiled autograd is NOT enabled: use a custom autograd function
            if compiled_autograd.compiled_autograd_enabled:
                # Use the BackwardState approach for compiled autograd
                hook_name, bw_state_proxy = tx.output.add_backward_state_hook(hook)

                def _register_hook_trampoline(
                    tensor: torch.Tensor, bw_state: compiled_autograd.BackwardState
                ) -> None:
                    register_hook = getattr(tensor, name)
                    register_hook(
                        functools.partial(
                            trace_wrapped,
                            fn=call_hook_from_backward_state,
                            bw_state=bw_state,
                            hook_name=hook_name,
                        )
                    )
                    # TODO(jansel): returning None here is wrong, it should be
                    # RemovableHandle, but we need some extra work to support
                    # this properly.
                    return None

                from .builder import wrap_fx_proxy

                self_proxy = self.as_proxy()
                self_proxy.node.meta["has_backward_hook"] = True

                return wrap_fx_proxy(
                    tx,
                    tx.output.create_proxy(
                        "call_function",
                        _register_hook_trampoline,
                        (self_proxy, bw_state_proxy),
                        {},
                    ),
                )

            if name == "register_post_accumulate_grad_hook":
                unimplemented(
                    gb_type="register_post_accumulate_grad_hook on an intermediate tensor",
                    context=str(self),
                    explanation="Dynamo cannot preserve post-accumulate hook semantics "
                    "for an intermediate tensor without compiled autograd.",
                    hints=[
                        "Move the hook registration outside the compiled region.",
                        "Use compiled autograd if the hook must be registered inside it.",
                    ],
                )

            # Register the hook via a trampoline in the graph where the
            # tensor's proxy lives. During AOTAutograd's make_fx, the
            # trampoline calls tensor.register_hook(hook_fn). The hook
            # fires on the accumulated gradient during backward
            # tracing, matching eager semantics. When inside a subgraph
            # (e.g. checkpoint), the node is created in the parent
            # graph so the hook is not confined to the HOP scope.
            from torch._higher_order_ops.register_hook import register_hook_op

            from .higher_order_ops import speculate_subgraph

            tensor_proxy = self.as_proxy()
            target_tracer = tensor_proxy.tracer

            # Trace the hook body with strict mode so stride-dependent
            # operations (e.g. is_contiguous()) graph break instead of
            # silently specializing on the FakeTensor's strides.
            try:
                with tx.strict_translation_mode(lambda v: v.is_tensor()):
                    (body_r, _), hook_graph, hook_freevars = speculate_subgraph(
                        tx,
                        hook,
                        [self],
                        {},
                        "register_hook",
                        source_target=register_hook_op,
                        enable_grad=None,
                        set_subgraph_inputs="automatic_with_forced_inputs",
                        restore_side_effects=True,
                        # register_hook may return the incoming gradient unchanged,
                        # but its contract forbids modifying that gradient in place.
                        supports_input_mutation=False,
                        supports_aliasing=True,
                    )
            except torch._dynamo.exc.UnknownPropertiesDuringBackwardTrace:
                unimplemented(
                    gb_type="register_hook with stride-dependent code",
                    context="Hook accesses grad metadata (e.g. is_contiguous)",
                    explanation="register_hook callbacks that branch on "
                    "gradient metadata are not supported because grad "
                    "properties are unknown at trace time.",
                    hints=[],
                )

            hook_nn_modules = tx.output.tracing_context.module_context.copy_graphstate()
            hook_name = tx.output.install_subgraph(
                "hook_body",
                torch.fx.GraphModule(hook_nn_modules.nn_modules, hook_graph),
            )
            hook_node = target_tracer.create_proxy("get_attr", hook_name, (), {})

            p_args = (tensor_proxy, hook_node, *list(hook_freevars.keys()))
            hooked_proxy = target_tracer.create_proxy(
                "call_function",
                register_hook_op,
                tuple(p_args),
                {},
            )
            hooked_proxy.node.meta["example_value"] = tensor_proxy.node.meta[
                "example_value"
            ]
            self.proxy = hooked_proxy
            self.synchronize_attributes(tx)
            return variables.RemovableHandleVariable.create()

        handle_variable = variables.RemovableHandleVariable.create()
        tx.output.side_effects.register_hook(self, hook, handle_variable, name)
        return handle_variable

    def method_requires_grad_(
        self,
        tx: "InstructionTranslatorBase",
        requires_grad: bool | VariableTracker = True,
    ) -> VariableTracker:
        if requires_grad is not True:
            requires_grad = requires_grad.as_python_constant()  # type: ignore[attr-defined]

        node = self.as_proxy().node
        example_value = node.meta["example_value"]
        if example_value.requires_grad != requires_grad:
            # For graph inputs (tensors with source), requires_grad_() is a
            # metadata mutation that we can't trace — graph break as before.
            if self.source:
                unimplemented(
                    gb_type="Unsupported Tensor.requires_grad_() call",
                    context=f"call_method {self} requires_grad_",
                    explanation="Dynamo does not support changes to a Tensor's "
                    "`requires_grad` through calling `requires_grad_()`.",
                    hints=[],
                )
            # On a previous attempt, we traced through requires_grad_() but
            # discovered at compile time that the tainted intermediate leaked
            # as a graph output. Graph break here to preserve partial
            # acceleration for code before requires_grad_().
            if tx.speculation_log.graph_break_on_requires_grad_:
                unimplemented(
                    gb_type="requires_grad_() intermediate leaked as output",
                    context=f"call_method {self} requires_grad_",
                    explanation="An intermediate tensor with requires_grad_() called "
                    "on it (or a tensor derived from it) is returned from the "
                    "compiled region. Graph breaking here to preserve partial "
                    "acceleration.",
                    hints=[
                        "Call .detach() before returning if you only need values.",
                        "Consume the gradient inside the compiled function "
                        "(call backward() and use .grad), "
                        "or move requires_grad_() outside torch.compile.",
                    ],
                )
            # AOTAutograd re-traces the FX graph under functorch transforms
            # (functionalization). Functorch's checkSupportsInplaceRequiresGrad()
            # rejects requires_grad_() when the dynamic layer stack is non-empty.
            # We wrap the call with set_inplace_requires_grad_allowed(True) to
            # bypass this check, matching GradInplaceRequiresGradCtxManagerVariable
            # in ctx_manager.py (which handles the explicit context manager case).
            #
            # Lines below do two things in parallel:
            # 1. Mutate trace-time state so example_value.requires_grad_() works
            # 2. Emit FX nodes so the same toggle happens during AOTAutograd re-trace
            prev_state = torch._C._functorch.get_inplace_requires_grad_allowed()
            torch._C._functorch.set_inplace_requires_grad_allowed(True)
            try:
                tx.output.create_node(
                    "call_function",
                    torch._C._functorch.set_inplace_requires_grad_allowed,
                    (True,),
                    {},
                )
                tx.output.create_proxy(
                    "call_method",
                    "requires_grad_",
                    (self.as_proxy(),),
                    {},
                )
                tx.output.create_node(
                    "call_function",
                    torch._C._functorch.set_inplace_requires_grad_allowed,
                    (prev_state,),
                    {},
                )
            finally:
                torch._C._functorch.set_inplace_requires_grad_allowed(prev_state)
            example_value.requires_grad_(requires_grad)
            self.requires_grad = requires_grad
            if requires_grad:
                tx.output.leaf_var_creation_order.append(self)
                # For source-less intermediates, initialize .grad = None in
                # side effects so the backward rewrite can read/write
                # .grad naturally. Graph inputs don't need this — they handle
                # .grad through their source.
                if not self.source and tx.output.side_effects.is_attribute_mutation(
                    self
                ):
                    tx.output.side_effects.store_attr(
                        self, "grad", variables.ConstantVariable.create(None)
                    )
        return self

    def method_detach_(self, tx: "InstructionTranslatorBase") -> "TensorVariable":
        from .builder import wrap_fx_proxy

        proxy = tx.output.create_proxy(
            "call_method",
            "detach_",
            (self.as_proxy(),),
            {},
        )
        # Run the fake op so the proxy metadata reflects the detached tensor state.
        wrap_fx_proxy(tx, proxy)
        self.synchronize_attributes(tx)
        return self

    def method_share_memory_(self, tx: "InstructionTranslatorBase") -> NoReturn:
        unimplemented(
            gb_type="Unsupported Tensor.share_memory_() call",
            context=f"call_method {self} share_memory_",
            explanation="Dynamo does not support Tensor.share_memory_() which modifies tensor storage for IPC",
            hints=[
                "Move share_memory_() call outside the compiled region. ",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def method_new(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker | None:
        # Convert x.new(torch.Size) into x.new_empty(torch.Size),
        # as Tensor.new acts differently with a Size input versus a tuple input.
        if (len(args) == 1 and isinstance(args[0], SizeVariable)) or (
            len(args) >= 1
            and all(
                a.is_python_constant() and isinstance(a.as_python_constant(), int)
                for a in args
            )
        ):
            return self.call_method(tx, "new_empty", list(args), kwargs)
        return None

    def method_new_tensor(
        self: "TensorVariable",
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker | None:
        if len(args) != 1:
            return None
        data_arg = args[0]
        layout = kwargs.get("layout")
        if layout is not None:
            if not layout.is_python_constant():
                return None
            if layout.as_python_constant() != torch.strided:
                return None
        fwd_kwargs = dict(kwargs)
        fwd_kwargs.pop("layout", None)
        fwd_kwargs.setdefault("dtype", self.tp_getattro_impl(tx, "dtype"))
        fwd_kwargs.setdefault("device", self.tp_getattro_impl(tx, "device"))
        return _create_internal_torch_function(torch.tensor).call_function(
            tx,
            [data_arg],
            fwd_kwargs,
        )

    def method_untyped_storage(
        self, tx: "InstructionTranslatorBase"
    ) -> "UntypedStorageVariable":
        return UntypedStorageVariable(  # noqa: RVT001
            self, self.as_proxy().node.meta["example_value"].untyped_storage()
        )

    def method_wait(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker:
        if args or kwargs:
            raise torch._dynamo.exc.InternalTorchDynamoError(
                "`wait` and `wait_tensor` do not take any arguments"
            )
        from torch.distributed._functional_collectives import wait_tensor

        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", wait_tensor, (self.as_proxy(),), {}
            ),
        )

    def method_random_(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> NoReturn:
        # For historical reasons, these ops decompose down to syntactically
        # invalid aten ops because they contain the python keyword `from`, see
        # discussions in #151432 for more details.
        # We graph break for now since this use case is uncommon.
        unimplemented(
            gb_type="Tensor.random_ op",
            context=f"Tensor.random_({args=}, {kwargs=})",
            explanation="This is currently not supported.",
            hints=[
                "Use the out-of-place version of this op",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def method_uniform_(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker | None:
        if "from" in kwargs:
            unimplemented(
                gb_type="Tensor.uniform_ op called with `from` keyword",
                context=f"Tensor.uniform_({args=}, {kwargs=})",
                explanation="This is currently not supported.",
                hints=[
                    "Avoid using the `from` keyword.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        return None

    # tp_getset write half, mirroring THPVariable_properties. The getters
    # decline (return None) so reads keep taking their existing
    # tp_getattro_impl path; only the setters are modeled here.
    def _set_requires_grad(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> VariableTracker:
        if (
            self.source is None
            and value is not None
            and value.is_python_constant()
            and value.as_python_constant() is True
            and not self.requires_grad
            and self.dtype is not None
            and (self.dtype.is_floating_point or self.dtype.is_complex)
        ):
            return self.method_requires_grad_(tx, value)
        unimplemented(
            gb_type="setattr() on Tensor.requires_grad",
            context=f"setattr({self}, requires_grad, {value})",
            explanation="setattr() on Tensor.requires_grad not supported. "
            "Mutating requires_grad can introduce a new leaf from non-leaf or vice versa in "
            "the middle of the graph, which AOTAutograd does not currently know how to handle.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def _set_data(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy
        from .builtin import dynamo_disable_grad

        # THPVariable_set_data
        if value is None:
            raise_observed_exception(
                RuntimeError,
                tx,
                args=["Deleting tensor data is not allowed. Delete tensor instead!"],
            )

        # [Note: set_data_on_scoped_tensor]
        if isinstance(value, TensorVariable) and self.requires_grad:
            obj_fake = get_fake_value(self.as_proxy().node, tx)
            val_fake = get_fake_value(value.as_proxy().node, tx)
            if not statically_known_true(sym_eq(obj_fake.shape, val_fake.shape)):
                unimplemented(
                    gb_type="setattr() on Tensor.data with different shape",
                    context=f"setattr({self}, data, {value})",
                    explanation="Dynamo does not trace shape-changing "
                    "`.data` mutations on differentiable tensors. "
                    "AOTAutograd assumes graph input metadata is stable "
                    "while building the backward graph.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
        if self.source is None:
            unimplemented(
                gb_type="Failed to mutate tensor data attribute",
                context=f"setattr({self}, data, {value})",
                explanation="Dynamo only supports mutating `.data`"
                " of tensor created outside `torch.compile` region",
                hints=[
                    "Don't mutate `.data` on this tensor, or move "
                    "the mutation out of `torch.compile` region",
                ],
            )
        elif self.dtype != value.dtype:  # type: ignore[union-attr]
            unimplemented(
                gb_type="Failed to mutate tensor data attribute to different dtype",
                context=f"setattr({self}, data, {value})",
                explanation="Dynamo only supports mutating `.data`"
                " of tensor to a new one with the same dtype",
                hints=[
                    "Don't mutate `.data` on this tensor, or move "
                    "the mutation out of `torch.compile` region",
                ],
            )
        elif self.device != value.device:  # type: ignore[union-attr]
            obj_fake = get_fake_value(self.as_proxy().node, tx)
            val_fake = get_fake_value(value.as_proxy().node, tx)  # type: ignore[union-attr]
            if (
                obj_fake.dtype != val_fake.dtype
                or obj_fake.shape != val_fake.shape
                or obj_fake.stride() != val_fake.stride()
            ):
                unimplemented(
                    gb_type="Failed to mutate tensor data attribute across devices with different shape/strides",
                    context=f"setattr({self}, data, {value})",
                    explanation="Dynamo only supports cross-device `.data`"
                    " mutation when shape and strides match",
                    hints=[
                        "Don't mutate `.data` on this tensor, or move "
                        "the mutation out of `torch.compile` region",
                    ],
                )

        if tx.output.side_effects.is_reconstructing_generator():
            tx.output.side_effects.check_allowed_side_effect(self)

        # Remove the old reference in tracked fakes - if we don't do this,
        # .data value size/shape differences cause tracked fakes to produce
        # incorrect guards. Sound because the TensorVariable from
        # shallow_copy_data_ below is new and gets installed in tracked fakes.
        to_remove = [tf for tf in tx.output.tracked_fakes if tf.source == self.source]
        for tf in to_remove:
            tx.output.tracked_fakes.remove(tf)

        # Snapshot the placeholder before shallow_copy_data_ mutates it. Record
        # the node and snapshot so compile_and_call_fx_graph can restore the
        # correct metadata before passing the graph to the backend.
        input_node = self.as_proxy().node
        if input_node.op == "placeholder":
            ev = input_node.meta.get("example_value")
            if is_fake_tensor(ev):
                from torch._subclasses.fake_impls import fast_detach

                snapshot = fast_detach(maybe_get_fake_mode(ev), ev)
                tx.output._shallow_copy_placeholder_snapshots.setdefault(
                    input_node, snapshot
                )

        with dynamo_disable_grad(tx), torch.no_grad():
            return wrap_fx_proxy(
                tx,
                tx.output.create_proxy(
                    "call_function",
                    torch.ops.aten.shallow_copy_data_,
                    *proxy_args_kwargs([self, value], {}),
                ),
            )

    def _set_grad(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> VariableTracker:
        # NOTE: [Tensor "grad" and "_grad" attr]
        # _grad and grad share the same setter/getter, see THPVariable_properties,
        # and here we make sure setting one enables reading `val` from the other,
        # by routing all read/write to `grad`.
        alias = self._sourced_alias(tx)
        if alias is not None:
            return alias._set_grad(tx, value)
        se = tx.output.side_effects
        if not se.is_attribute_mutation(self):
            se.track_attribute_mutation_new(self)
        se.store_attr(
            self, "grad", value if value is not None else variables.DeletedVariable()
        )
        return ConstantVariable.create(None)

    tp_getset = {
        "requires_grad": GetSet(unmodeled_get, _set_requires_grad),
        "data": GetSet(unmodeled_get, _set_data),
        "grad": GetSet(unmodeled_get, _set_grad),
        "_grad": GetSet(unmodeled_get, _set_grad),
    }

    # Named-method dispatch table (see call_method). Each entry mirrors a
    # CPython PyMethodDef: the handler keeps its native Python signature and
    # `flags` (ml_flags) drive centralized arity checking. Tensor methods
    # without an entry fall through to the generic FX-proxy path in call_method.
    tp_methods = {
        "size": Method(method_size),
        "stride": Method(method_stride),
        "storage_offset": Method(method_storage_offset),
        "numel": Method(method_numel),
        "nelement": Method(method_nelement),
        "dim": Method(method_dim),
        "ndimension": Method(method_ndimension),
        "is_floating_point": Method(method_is_floating_point),
        "is_inference": Method(method_is_inference),
        "is_complex": Method(method_is_complex),
        "is_pinned": Method(method_is_pinned),
        "is_contiguous": Method(method_is_contiguous),
        "type": Method(method_type),
        "as_subclass": Method(method_as_subclass),
        "get_device": Method(method_get_device),
        "element_size": Method(method_element_size),
        "numpy": Method(method_numpy),
        "tolist": Method(method_tolist),
        "backward": Method(method_backward),
        "data_ptr": Method(method_data_ptr),
        "const_data_ptr": Method(method_const_data_ptr),
        "record_stream": Method(method_record_stream),
        "item": Method(method_item),
        "__int__": Method(method___int__),
        "__float__": Method(method___float__),
        "__neg__": Method(method___neg__),
        "__pos__": Method(method___pos__),
        "__abs__": Method(method___abs__),
        "__invert__": Method(method___invert__),
        "__index__": Method(method___index__),
        "__getitem__": Method(method___getitem__),
        "__len__": Method(method___len__),
        "__iter__": Method(method___iter__),
        "__setitem__": Method(method___setitem__),
        "__contains__": Method(method___contains__),
        "addcmul_": Method(method_addcmul_),
        "addcdiv_": Method(method_addcdiv_),
        "add_": Method(method_add_),
        "resize_": Method(method_resize_),
        "resize_as_": Method(method_resize_as_),
        "sparse_resize_": Method(method_sparse_resize_),
        "sparse_resize_and_clear_": Method(method_sparse_resize_and_clear_),
        "set_": Method(method_set_),
        "register_hook": Method(method_register_hook),
        "register_post_accumulate_grad_hook": Method(
            method_register_post_accumulate_grad_hook
        ),
        "requires_grad_": Method(method_requires_grad_),
        "detach_": Method(method_detach_),
        "share_memory_": Method(method_share_memory_),
        "new": Method(method_new),
        "new_tensor": Method(method_new_tensor),
        "untyped_storage": Method(method_untyped_storage),
        "wait": Method(method_wait),
        "random_": Method(method_random_),
        "uniform_": Method(method_uniform_),
    }

    def set_name_hint(self, name: str) -> None:
        if not self._is_name_set:
            self.proxy.node._rename(name)
            self._is_name_set = True
        return None

    def nb_add_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1139 (PyNumber_Add)
        from .builder import wrap_fx_proxy

        if not (isinstance(other, TensorVariable) or _is_sym_arith_operand(other)):
            return VariableTracker.build(tx, NotImplemented)
        args = [other, self] if reverse else [self, other]
        proxy = tx.output.create_proxy(
            "call_function", operator.add, *proxy_args_kwargs(args, {})
        )
        # Tensor dominates: any of Tensor+Tensor, Tensor+SymNode, Tensor+scalar
        # produces a Tensor.
        return wrap_fx_proxy(tx=tx, proxy=proxy)

    def nb_lshift_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.lshift, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_rshift_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.rshift, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.or_, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_and_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.and_, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_xor_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.xor, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_multiply_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # Reaches here only via direct ``tensor.__mul__(x)`` calls — the
        # ``operator.mul`` path goes through ``_handle_insert_op_in_graph``
        # in ``BuiltinVariable``.  Build the same FX proxy.
        from .builder import wrap_fx_proxy

        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.mul, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_matrix_multiply_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # Reaches here only via direct ``tensor.__matmul__(x)`` calls.
        from .builder import wrap_fx_proxy

        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.matmul, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_floor_divide_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # Reaches here only via direct ``tensor.__floordiv__(x)`` calls — the
        # ``operator.floordiv`` path goes through ``_handle_insert_op_in_graph``
        # in ``BuiltinVariable``.  Build the same FX proxy.
        if not (isinstance(other, TensorVariable) or _is_sym_arith_operand(other)):
            return VariableTracker.build(tx, NotImplemented)
        from .builder import wrap_fx_proxy

        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.floordiv, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_true_divide_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # Reaches here only via direct ``tensor.__truediv__(x)`` calls — the
        # ``operator.truediv`` path goes through ``_handle_insert_op_in_graph``
        # in ``BuiltinVariable``.  Build the same FX proxy.
        if not (isinstance(other, TensorVariable) or _is_sym_arith_operand(other)):
            return VariableTracker.build(tx, NotImplemented)
        from .builder import wrap_fx_proxy

        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.truediv, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def nb_remainder_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # Reaches here only via direct ``tensor.__mod__(x)`` calls — the
        # ``operator.mod`` path goes through ``_handle_insert_op_in_graph``
        # in ``BuiltinVariable``.  Build the same FX proxy.
        if not (isinstance(other, TensorVariable) or _is_sym_arith_operand(other)):
            return VariableTracker.build(tx, NotImplemented)
        from .builder import wrap_fx_proxy

        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.mod, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # Tensor.__hash__ is `return id(self)`, so hash == id.
        # Always use the FakeTensor identity so aliased tensors
        # (e.g. y = x.add_(1)) hash consistently.
        fake = self.as_proxy().node.meta["example_value"]
        return id(fake), True

    def nb_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1135 (PyNumber_Subtract)
        if not _is_sym_arith_operand(other):
            return VariableTracker.build(tx, NotImplemented)
        args = [other, self] if reverse else [self, other]
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.sub, *proxy_args_kwargs(args, {})
            ),
            sym_num=None,
        )

    def nb_power_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        z: VariableTracker | None,
        reverse: bool = False,
    ) -> VariableTracker:
        # Reaches here only via direct ``tensor.__pow__(x)`` calls — the
        # ``operator.pow`` path goes through ``_handle_insert_op_in_graph``
        # in ``BuiltinVariable``.  Build the same FX proxy.
        if not (isinstance(other, TensorVariable) or _is_sym_arith_operand(other)) or z:
            return VariableTracker.build(tx, NotImplemented)
        from .builder import wrap_fx_proxy

        lhs, rhs = (other, self) if reverse else (self, other)
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function", operator.pow, *proxy_args_kwargs([lhs, rhs], {})
            ),
        )


def _symnode_proxy(name: str) -> Method:
    def handler(
        self: "SymNodeVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._proxy_method(tx, name, args, kwargs)

    return Method(handler)


class SymNodeVariable(VariableTracker):
    """
    Represents a symbolic scalar, either int, float or bool.  This is most commonly used to
    handle symbolic size computation, e.g., tensor.size(0), but it is also used to
    handle logic like float_tensor.item() or unspecialized float inputs.
    """

    _nonvar_fields = {
        "proxy",
        "sym_num",
        *VariableTracker._nonvar_fields,
    }

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not SymNodeVariable or not isinstance(
            self.proxy, torch.fx.Proxy
        ):
            return ReconstructionStatus.UNKNOWN
        if (
            codegen.graph_output_var is None
            and not codegen.reconstruction_graph_outputs
        ):
            return ReconstructionStatus.UNKNOWN
        return (
            ReconstructionStatus.PROVEN
            if type(self.sym_num) in (torch.SymInt, torch.SymBool)
            else ReconstructionStatus.UNKNOWN
        )

    def debug_repr(self) -> str:
        return repr(self.sym_num)

    @classmethod
    def create(
        cls,
        tx: "InstructionTranslatorBase",
        proxy: Any,
        sym_num: Any | None = None,
        **options: Any,
    ) -> "VariableTracker":
        if sym_num is None:
            sym_num = get_fake_value(proxy.node, tx)
        if "example_value" in proxy.node.meta:
            if proxy.node.meta["example_value"] != sym_num:
                raise AssertionError(
                    f"proxy example_value {proxy.node.meta['example_value']} != {sym_num}"
                )
        set_example_value(proxy.node, sym_num)

        if isinstance(sym_num, (sympy.Integer, int, bool)):
            sym_num = int(sym_num) if isinstance(sym_num, sympy.Integer) else sym_num
            return VariableTracker.build(tx, sym_num)

        out = SymNodeVariable(proxy, sym_num, **options)
        if proxy.node.op != "placeholder":
            tx.output.current_tracer.record_proxyable_vt(out)
        return out

    def __init__(self, proxy: Any, sym_num: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.proxy = proxy
        # TODO: Should we allow non SymTypes here?  Today it is allowed
        self.sym_num = sym_num
        self._tensor_var: TensorVariable | None = None

    def python_type(self) -> type:
        if isinstance(self.sym_num, SymTypes):
            return self.sym_num.node.pytype
        else:
            return type(self.sym_num)

    def is_symnode_like(self) -> bool:
        return True

    def as_proxy(self) -> Any:
        return self.proxy

    def nb_bool_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # long_bool / float_bool: non-zero check. SymBool is already boolean.
        # https://github.com/python/cpython/blob/c09ccd9c429/Objects/longobject.c#L5200
        # https://github.com/python/cpython/blob/c09ccd9c429/Objects/floatobject.c#L853
        if isinstance(self.sym_num, torch.SymBool):
            return self
        if not isinstance(self.sym_num, (torch.SymInt, torch.SymFloat)):
            raise AssertionError(
                f"Expected SymInt or SymFloat, got {type(self.sym_num)}"
            )
        return SymNodeVariable.create(tx, self.as_proxy() != 0)

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        """SymNode tp_richcompare: symbolic numeric comparison."""
        other_arg = _richcompare_operand(other)
        if other_arg is NotImplemented:
            if op in ("__eq__", "__ne__"):
                op_fn = cmp_name_to_op_mapping[op]
                return VariableTracker.build(tx, op_fn(object(), None))
            return ConstantVariable.create(NotImplemented)
        op_fn = cmp_name_to_op_mapping[op]
        proxy = tx.output.create_proxy(
            "call_function", op_fn, (self.as_proxy(), other_arg), {}
        )
        return SymNodeVariable.create(tx, proxy, sym_num=None)

    def as_tensor(self, tx: "InstructionTranslatorBase", dtype: Any) -> TensorVariable:
        if self._tensor_var is None:
            self._tensor_var = VariableTracker.build(
                tx, torch.scalar_tensor
            ).call_function(tx, [self], {"dtype": VariableTracker.build(tx, dtype)})
        return self._tensor_var

    def evaluate_expr(
        self, output_graph: Optional["OutputGraph"] = None
    ) -> bool | int | float:
        try:
            return guard_scalar(self.sym_num)
        except GuardOnDataDependentSymNode as e:
            if torch.fx.experimental._config.no_data_dependent_graph_break:
                raise

            raise UserError(  # noqa: B904
                UserErrorType.ANTI_PATTERN,
                f"Consider annotating your code using torch._check*(). {str(e)}",
                case_name="constrain_as_size_example",
            )

    def _proxy_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_method",
                name,
                *proxy_args_kwargs([self, *args], kwargs),
            ),
        )

    def int_(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.nb_int_impl(tx)

    # Named instance methods on SymInt / SymFloat. Arithmetic dunders are
    # number slots. Named int_ so this does not shadow Python's __int__.
    tp_methods = {
        "as_integer_ratio": _symnode_proxy("as_integer_ratio"),
        "bit_length": _symnode_proxy("bit_length"),
        "conjugate": _symnode_proxy("conjugate"),
        "has_hint": _symnode_proxy("has_hint"),
        "hex": _symnode_proxy("hex"),
        "is_integer": _symnode_proxy("is_integer"),
        "__int__": Method(int_),
    }

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Unlisted names keep the generic FX-proxy path so getattr still
        # dispatches through call_method (_has_custom_call_method).
        method = self.lookup_tp_method(name)
        if method is not None:
            result = method(self, tx, name, args, kwargs)
            if result is not None:
                return result
        return self._proxy_method(tx, name, args, kwargs)

    def nb_index_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # SymInt / SymBool define __index__ as `self.node.int_()`, which
        # specializes the symbolic value to a concrete int (with guard).
        # SymFloat has no __index__.
        # ref: torch/__init__.py SymInt.__index__ / SymBool.__index__

        pytype = self.python_type()
        if pytype in (int, bool):
            return variables.ConstantVariable.create(self.evaluate_expr())
        return super().nb_index_impl(tx)

    def nb_int_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # SymInt.__int__: https://github.com/pytorch/pytorch/blob/ee336ca5440939b8ad65e916d47421f849e56178/torch/__init__.py#L462
        # SymFloat.__int__: https://github.com/pytorch/pytorch/blob/ee336ca5440939b8ad65e916d47421f849e56178/torch/__init__.py#L682
        # SymBool.__int__: https://github.com/pytorch/pytorch/blob/ee336ca5440939b8ad65e916d47421f849e56178/torch/__init__.py#L784
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_function",
                sym_int,
                (self.as_proxy(),),
                {},
            ),
        )

    def nb_add_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1139 (PyNumber_Add)
        if not _is_sym_arith_operand(other):
            return VariableTracker.build(tx, NotImplemented)
        args = [other, self] if reverse else [self, other]
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.add, *proxy_args_kwargs(args, {})
            ),
            sym_num=None,
        )

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.or_, *proxy_args_kwargs([self, other], {})
            ),
            sym_num=None,
        )

    def nb_and_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.and_, *proxy_args_kwargs([self, other], {})
            ),
            sym_num=None,
        )

    def nb_xor_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.xor, *proxy_args_kwargs([self, other], {})
            ),
            sym_num=None,
        )

    def nb_lshift_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        args = [other, self] if reverse else [self, other]
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.lshift, *proxy_args_kwargs(args, {})
            ),
            sym_num=None,
        )

    def nb_rshift_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if not other.is_symnode_like():
            return VariableTracker.build(tx, NotImplemented)
        args = [other, self] if reverse else [self, other]
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.rshift, *proxy_args_kwargs(args, {})
            ),
            sym_num=None,
        )

    def nb_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1135 (PyNumber_Subtract)
        if not _is_sym_arith_operand(other):
            return VariableTracker.build(tx, NotImplemented)
        args = [other, self] if reverse else [self, other]
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.sub, *proxy_args_kwargs(args, {})
            ),
            sym_num=None,
        )

    def nb_multiply_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # sequence * sym_node must go through sq_repeat and not nb_multiply
        if not _is_sym_arith_operand(other):
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.mul, *proxy_args_kwargs([lhs, rhs], {})
            ),
            sym_num=None,
        )

    def nb_floor_divide_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if not _is_sym_arith_operand(other):
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.floordiv, *proxy_args_kwargs([lhs, rhs], {})
            ),
            sym_num=None,
        )

    def nb_true_divide_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if not _is_sym_arith_operand(other):
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.truediv, *proxy_args_kwargs([lhs, rhs], {})
            ),
            sym_num=None,
        )

    def nb_remainder_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if not _is_sym_arith_operand(other):
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.mod, *proxy_args_kwargs([lhs, rhs], {})
            ),
            sym_num=None,
        )

    def nb_float_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        # SymFloat.__float__: https://github.com/pytorch/pytorch/blob/ee336ca5440939b8ad65e916d47421f849e56178/torch/__init__.py#L679
        from .builder import wrap_fx_proxy

        return wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_function",
                sym_float,
                (self.as_proxy(),),
                {},
            ),
        )

    def method___float__(
        self, tx: "InstructionTranslatorBase", *args: Any, **kwargs: Any
    ) -> VariableTracker:
        return self.nb_float_impl(tx)

    def nb_negative_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        return SymNodeVariable.create(
            tx,
            operator.neg(self.as_proxy()),
            sym_num=None,
        )

    def method___neg__(
        self, tx: "InstructionTranslatorBase", *args: Any, **kwargs: Any
    ) -> VariableTracker:
        return self.nb_negative_impl(tx)

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        return hash(self.evaluate_expr()), False

    def nb_positive_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        return SymNodeVariable.create(
            tx,
            operator.pos(self.as_proxy()),
            sym_num=None,
        )

    def method___pos__(
        self, tx: "InstructionTranslatorBase", *args: Any, **kwargs: Any
    ) -> VariableTracker:
        return self.nb_positive_impl(tx)

    def nb_absolute_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        return SymNodeVariable.create(
            tx,
            operator.abs(self.as_proxy()),
            sym_num=None,
        )

    def nb_invert_impl(
        self,
        tx: "InstructionTranslatorBase",
    ) -> VariableTracker:
        if self.python_type() is not int:
            return super().nb_invert_impl(tx)
        return SymNodeVariable.create(
            tx,
            operator.neg(self.as_proxy()) - 1,
            sym_num=None,
        )

    def nb_power_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        z: VariableTracker | None,
        reverse: bool = False,
    ) -> VariableTracker:
        if z is not None:
            return VariableTracker.build(tx, NotImplemented)
        if not _is_sym_arith_operand(other):
            return VariableTracker.build(tx, NotImplemented)
        lhs, rhs = (other, self) if reverse else (self, other)
        return SymNodeVariable.create(
            tx,
            tx.output.create_proxy(
                "call_function", operator.pow, *proxy_args_kwargs([lhs, rhs], {})
            ),
            sym_num=None,
        )

    def method___abs__(
        self, tx: "InstructionTranslatorBase", *args: Any, **kwargs: Any
    ) -> VariableTracker:
        return self.nb_absolute_impl(tx)

    def is_python_hashable(self) -> bool:
        return True

    def get_python_hash(self) -> int:
        # Essentially convert the SymNode to a constant variable whenever its
        # searched for a dict key.
        return hash(self.evaluate_expr())

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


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


class UnspecializedPythonVariable(TensorVariable):
    """
    This is a 1-element tensor represents unspecialized python float/int.
    """

    _nonvar_fields = {
        "raw_value",
        "need_unwrap",
        *TensorVariable._nonvar_fields,
    }

    def __init__(
        self,
        proxy: torch.fx.Proxy,
        *,
        raw_value: float | int | None = None,
        need_unwrap: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(proxy, **kwargs)
        self.raw_value = raw_value
        self.need_unwrap = need_unwrap

    @classmethod
    def from_tensor_variable(
        cls,
        tensor_variable: TensorVariable,
        raw_value: float | int | None,
        need_unwrap: bool = True,
    ) -> "UnspecializedPythonVariable":
        # Convert a `TensorVariable` instance into an `UnspecializedPythonVariable` instance.
        return cls(
            **dict(tensor_variable.__dict__),
            raw_value=raw_value,
            need_unwrap=need_unwrap,
        )


class FakeItemVariable(TensorVariable):
    """An unspecialized python variable which prevents access to the underlying raw value.
    This is needed if item is called on a FakeTensor."""

    _nonvar_fields = {
        "need_unwrap",
        *TensorVariable._nonvar_fields,
    }

    def __init__(self, proxy: torch.fx.Proxy, **kwargs: Any) -> None:
        need_unwrap = kwargs.pop("need_unwrap", False)
        super().__init__(proxy, **kwargs)
        self.need_unwrap = need_unwrap

    @classmethod
    def from_tensor_variable(
        cls, tensor_variable: TensorVariable
    ) -> "FakeItemVariable":
        return cls(**dict(tensor_variable.__dict__))


class TensorSubclassVariable(UserDefinedClassVariable):
    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Handle `Subclass(existing_tensor, ...)` calls.
        from .torch_function import TensorWithTFOverrideVariable

        new_func = self.value.__new__
        if new_func is torch.Tensor.__new__:
            var = None
            if len(args) == 1 and args[0].is_tensor() and len(kwargs) == 0:
                data = args[0]
                # Simulate `torch.Tensor.__new__` as shallow-copying the input
                # tensor data with a new type. TODO polyfill?
                var = TensorWithTFOverrideVariable.from_tensor_var(
                    tx, data, self.value, self.source
                )
            else:
                unimplemented(
                    gb_type="Calling subclass default constructor with more than tensor argument",
                    context=f"{self.value}(args={args}, kwargs={kwargs})",
                    explanation="Currently not supported",
                    hints=[
                        "Avoid this constructor call or move it outside "
                        "`torch.compile` region",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )
        else:
            # Let Dynamo trace through custom `__new__`
            var = VariableTracker.build(tx, new_func).call_function(
                tx, [self] + list(args), kwargs
            )
        if var is None:
            raise AssertionError("__new__ must return a non-None variable")
        # Let Dynamo trace through custom `__init__`
        init_func = self.value.__init__
        # TODO builder should be able to handle `torch.Tensor.__init__`,
        # which is `object.__init__`, so that we can remove this check.
        if init_func is not torch.Tensor.__init__:
            VariableTracker.build(tx, init_func).call_function(tx, [var], kwargs)

        # See NOTE [Side effect tracking for newly constructed tensor]
        tx.output.side_effects._track_obj(
            object(), var, mutation_type_cls=AttributeMutationNew
        )
        return var

    def as_python_constant(self) -> type:
        return self.value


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
