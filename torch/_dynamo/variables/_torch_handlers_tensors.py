"""
Handlers for functions that create, inspect or compute tensors.
"""

import functools
from typing import Any, cast, TYPE_CHECKING

import torch
import torch._refs
from torch._prims_common import elementwise_dtypes
from torch._subclasses.fake_tensor import is_fake_tensor, maybe_get_item_memo

from .. import config, graph_break_hints, polyfills, variables
from ..exc import raise_observed_exception, unimplemented
from ..guards import (
    _COW_TENSOR_UNSUPPORTED,
    _try_is_cow_tensor,
    GuardBuilder,
    install_guard,
)
from ..source import TensorProperty, TensorPropertySource
from ..utils import product, proxy_args_kwargs
from . import (
    ConstantVariable,
    SymNodeVariable,
    TensorVariable,
    UserDefinedObjectVariable,
)
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import AsPythonConstantNotImplementedError, VariableTracker
from .builder import wrap_fx_proxy_cls
from .lists import ListVariable, SizeVariable, TupleVariable
from .torch import _create_internal_torch_function


try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


REWRITE_OPS_TO_TENSOR_SIZE_METHOD = dict.fromkeys(
    [
        torch._shape_as_tensor,
    ]
)


@register(torch.is_tensor, torch.overrides.is_tensor_like)
def handle_is_tensor(
    self, tx: "InstructionTranslatorBase", arg: VariableTracker
) -> VariableTracker:
    if arg.is_tensor() or (
        self.value is torch.overrides.is_tensor_like
        and isinstance(arg, UserDefinedObjectVariable)
        and hasattr(arg.value, "__torch_function__")
    ):
        return ConstantVariable.create(True)
    else:
        return ConstantVariable.create(False)


@register(
    torch.is_floating_point,
    torch.is_complex,
)
def handle_is_floating_point(
    self, tx: "InstructionTranslatorBase", input: Any
) -> VariableTracker | None:
    input_arg = input
    if input_arg.is_tensor() and input_arg.dtype is not None:
        if self.value is torch.is_floating_point:
            return VariableTracker.build(tx, input_arg.dtype.is_floating_point)
        elif self.value is torch.is_complex:
            return VariableTracker.build(tx, input_arg.dtype.is_complex)
        else:
            raise AssertionError(f"calling {self.value}")
    return None


@register(torch.numel)
def handle_numel(
    self, tx: "InstructionTranslatorBase", input: Any
) -> VariableTracker | None:
    if input.is_tensor() and input.valid_size():
        return VariableTracker.build(tx, product(input.size))
    elif input.is_tensor():
        # Workaround dynamic shapes issue
        return input.call_method(tx, "numel", [], {})
    return None


@register(*REWRITE_OPS_TO_TENSOR_SIZE_METHOD)
def handle_tensor_size_rewrites(
    self, tx: "InstructionTranslatorBase", input: VariableTracker
) -> VariableTracker:
    if not input.is_tensor():
        raise AssertionError("Expected input to tensor size rewrite to be a tensor")
    return input.call_method(tx, "size", [], {})


@register(torch._C._is_cow_tensor)  # pyrefly: ignore[missing-attribute]
def handle_is_cow_tensor(
    self, tx: "InstructionTranslatorBase", arg: VariableTracker
) -> ConstantVariable:
    if not arg.is_tensor():
        raise AssertionError(
            f"_is_cow_tensor expects a tensor, got {arg.python_type_name()}"
        )

    def has_prior_cow_state_changing_op() -> bool:
        if not isinstance(arg, TensorVariable):
            return False
        graph = arg.as_proxy().node.graph
        return any(
            (node.op == "call_method" and node.target == "_lazy_clone")
            or (node.op == "call_function" and node.target is torch._lazy_clone)
            for node in graph.nodes
        )

    if arg.source is None:
        unimplemented(
            gb_type="source-less COW tensor check",
            context="torch._C._is_cow_tensor on source-less tensor",
            explanation=(
                "Dynamo cannot safely guard COW state for an intermediate "
                "tensor without a source."
            ),
            hints=[
                "Avoid checking COW state on intermediate tensors inside "
                "torch.compile regions.",
            ],
        )
    if tx.output.current_tracer.is_export or torch.compiler.is_exporting():
        unimplemented(
            gb_type="COW tensor check during export",
            context="torch._C._is_cow_tensor during export",
            explanation=(
                "Dynamo cannot safely export COW-state-dependent "
                "control flow because COW state is not represented in "
                "the exported graph."
            ),
            hints=[
                "Avoid checking COW state inside torch.export regions.",
            ],
        )
    fake_version = arg._get_fake_version()  # pyrefly: ignore[missing-attribute]
    if fake_version is not None and fake_version > 0:
        unimplemented(
            gb_type="COW tensor check after mutation",
            context="torch._C._is_cow_tensor after tensor mutation",
            explanation=(
                "Dynamo cannot safely fold a COW state check after "
                "the tensor's state may have changed inside the "
                "compiled frame."
            ),
            hints=[
                "Move the COW state check before tensor mutations or "
                "outside the torch.compile region.",
            ],
        )
    if has_prior_cow_state_changing_op():
        unimplemented(
            gb_type="COW tensor check after COW-state-changing op",
            context="torch._C._is_cow_tensor after _lazy_clone",
            explanation=(
                "Dynamo cannot safely fold a COW state check after "
                "an op in the current graph may have changed that "
                "tensor's COW state."
            ),
            hints=[
                "Move the COW state check before _lazy_clone or outside "
                "the torch.compile region.",
            ],
        )
    real_value = arg.get_real_value()  # pyrefly: ignore[missing-attribute]
    if is_fake_tensor(real_value):
        unimplemented(
            gb_type="COW tensor check on FakeTensor",
            context="torch._C._is_cow_tensor on FakeTensor",
            explanation=(
                "Dynamo cannot safely evaluate COW state from a "
                "FakeTensor because COW state is not represented in "
                "FakeTensor metadata."
            ),
            hints=[
                "Avoid checking COW state on FakeTensors inside "
                # In two parts, like in graph_break_registry.json
                "torch.compile regions.",
            ],
        )
    cow_state = _try_is_cow_tensor(real_value)
    if cow_state is _COW_TENSOR_UNSUPPORTED:
        unimplemented(
            gb_type="COW tensor check on Python tensor subclass",
            context="torch._C._is_cow_tensor on Python tensor subclass",
            explanation=(
                "Dynamo cannot safely evaluate COW state for Python "
                "tensor subclasses because their storage semantics are "
                "controlled by __torch_dispatch__."
            ),
            hints=[
                "Avoid checking COW state on tensor subclasses inside "
                "torch.compile regions.",
            ],
        )
    install_guard(arg.source.make_guard(GuardBuilder.COW_TENSOR_MATCH))
    return VariableTracker.build(tx, cast(bool, cow_state))


@register(torch._C._is_fake_tensor)
def handle_is_fake_tensor(
    self, tx: "InstructionTranslatorBase", arg: VariableTracker
) -> ConstantVariable | None:
    # Like an isinstance check against FakeTensor, which folds to the
    # input's type that TENSOR_MATCH guards on, and is False for a
    # tensor made in the graph. The traced example value is always
    # fake, so use the real input.
    if not isinstance(arg, TensorVariable):
        return None
    if arg.source is None:
        return VariableTracker.build(tx, False)
    is_fake = torch._C._is_fake_tensor(arg.get_real_value())
    guard_fn = functools.partial(GuardBuilder.FAKE_TENSOR_MATCH, expected=is_fake)
    install_guard(arg.source.make_guard(guard_fn))
    return VariableTracker.build(tx, is_fake)


@register(torch.from_numpy)
def handle_from_numpy(
    self, tx: "InstructionTranslatorBase", *args: VariableTracker
) -> TensorVariable:
    if not config.trace_numpy:
        unimplemented(
            gb_type="call `torch.from_numpy` with `torch._dynamo.config.trace_numpy=False`",
            context=f"trace_numpy={config.trace_numpy}",
            explanation=(
                "Attempted to call `torch.from_numpy` with config "
                "`torch._dynamo.config.trace_numpy` set to `False`."
            ),
            hints=[
                "Change `torch._dynamo.config.trace_numpy` to `True`.",
            ],
        )
    if not np:
        unimplemented(
            gb_type="`torch.from_numpy` with NumPy unavailable",
            context="",
            explanation="Attempted to call `torch.numpy` but NumPy could not be imported.",
            hints=[
                "Check NumPy version and installation in your environment.",
                *graph_break_hints.USER_ERROR,
            ],
        )
    return wrap_fx_proxy_cls(
        target_cls=TensorVariable,
        tx=tx,
        proxy=tx.output.create_proxy(
            "call_function",
            torch.as_tensor,
            *proxy_args_kwargs(args, {}),
        ),
        example_value=None,
    )


@register(torch.addcdiv)
def handle_addcdiv(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    if len(args) == 3 and "value" in kwargs and len(kwargs) == 1:
        # decompose addcdiv into constituent ops, prevents a graph break due to converting
        # value to a scalar
        result = _create_internal_torch_function(torch.div).call_function(
            tx, [*args[1:]], {}
        )
        result = _create_internal_torch_function(torch.mul).call_function(
            tx, [result, kwargs["value"]], {}
        )
        return _create_internal_torch_function(torch.add).call_function(
            tx, [args[0], result], {}
        )
    return None


@register(torch.full)
def handle_full(
    self,
    tx: "InstructionTranslatorBase",
    size: VariableTracker,
    fill_value: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    # Eager only accepts a 0-d tensor fill_value that does not require
    # grad, and fill_ would make the result differentiable w.r.t. it.
    if (
        isinstance(fill_value, variables.TensorVariable)
        and fill_value.ndim == 0
        and not fill_value.requires_grad
    ):
        # Eager converts fill_value with item(), which fails for meta tensors.
        if fill_value.device.type == "meta":
            raise_observed_exception(
                RuntimeError,
                tx,
                args=["Tensor.item() cannot be called on meta tensors"],
            )
        dtype = kwargs.get("dtype")
        out = kwargs.get("out")
        if (
            dtype is None
            or (isinstance(dtype, ConstantVariable) and dtype.value is None)
        ) and (
            out is None or (isinstance(out, ConstantVariable) and out.value is None)
        ):
            kwargs["dtype"] = ConstantVariable.create(
                torch._prims_common.type_to_dtype(
                    torch._prims_common.dtype_to_type(fill_value.dtype)
                )
            )

        # Decompose: create empty tensor and fill it
        # This avoids the scalar extraction at compile time
        empty_result = _create_internal_torch_function(torch.empty).call_function(
            tx, [size], kwargs
        )
        # Call fill_ method on the empty tensor
        return empty_result.call_method(tx, "fill_", [fill_value], {})
    return None


@register(torch.tensor_split)
def handle_tensor_split(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    indices_or_sections = (
        args[1] if len(args) >= 2 else kwargs.get("indices_or_sections")
    )
    if not isinstance(indices_or_sections, TensorVariable):
        return None

    example_value = indices_or_sections.as_proxy().node.meta.get("example_value")
    if (
        example_value is None
        or example_value.dim() != 0
        or example_value.device.type != "cpu"
        or example_value.dtype != torch.int64
        or (item_memo := maybe_get_item_memo(example_value)) is None
    ):
        return None

    sections = torch.fx.experimental.symbolic_shapes.guard_scalar(item_memo)
    if not isinstance(sections, int):
        return None

    # tensor_split's scalar-tensor overload needs a concrete output
    # arity. Guard the memoized value here so downstream AOT tracing
    # does not re-read the 0-D tensor as a fresh unbacked scalar.
    sections_vt = ConstantVariable.create(sections)
    if len(args) >= 2:
        args = (args[0], sections_vt, *args[2:])
    else:
        kwargs["indices_or_sections"] = sections_vt
    return _create_internal_torch_function(torch.tensor_split).call_function(
        tx, list(args), kwargs
    )


@register(torch._foreach_lerp_)
def handle_inplace_foreach_lerp_scalar(
    _: Any,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    # Decompose via addcmul_ only when the weight is a tensor, so
    # tensor weights (e.g. 0-dim tensor from tensor betas in Adam) stay
    # in tensor arguments instead of hitting float() in the native
    # lerp_scalar lowering.  Python scalar weights can use the native
    # foreach op directly, avoiding extra full-size weight tensors.
    if (
        config.enable_dynamo_decompositions
        and len(args) == 3
        and args[2].is_tensor()
        and not kwargs
    ):
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.foreach_lerp_inplace),
            list(args),
            kwargs,
        )
    return None


@register(torch._foreach_pow)
def handle_foreach_pow_scalar(
    _: Any,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    if not config.enable_dynamo_decompositions:
        return None

    # In eager it's more performant to call item() from within the C op implementation
    # in compile, it's more performant to not graph break.
    if len(args) == 2 and args[0].is_tensor() and not kwargs:
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.foreach_pow_scalar),
            list(args),
            kwargs,
        )
    return None


@register(torch._C._group_tensors_by_device_and_dtype)
def handle_group_tensors_by_device_and_dtype(
    _: Any,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return tx.inline_user_function_return(
        VariableTracker.build(tx, polyfills.group_tensors_by_device_and_dtype),
        list(args),
        kwargs,
    )


@register(torch._C._infer_size)
def handle_infer_size(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if kwargs:
        raise_observed_exception(
            TypeError,
            tx,
            args=["_infer_size() takes no keyword arguments"],
        )
    if len(args) != 2:
        raise_observed_exception(
            RuntimeError,
            tx,
            args=["expected exactly 2 arguments"],
        )

    arg1, arg2 = args
    if not isinstance(arg1, SizeVariable):
        raise_observed_exception(
            RuntimeError,
            tx,
            args=["expected a torch.Size as argument 1"],
        )
    if not isinstance(arg2, SizeVariable):
        raise_observed_exception(
            RuntimeError,
            tx,
            args=["expected a torch.Size as argument 2"],
        )

    def normalize_size(size: SizeVariable) -> SizeVariable:
        items: list[VariableTracker] = []

        def normalize_concrete_item(value: Any) -> VariableTracker:
            try:
                normalized = torch._C._infer_size(torch.Size([value]), torch.Size([1]))[
                    0
                ]
            except (TypeError, ValueError) as exc:
                raise_observed_exception(
                    type(exc),
                    tx,
                    args=list(exc.args),
                )
            return ConstantVariable.create(normalized)

        for item in size.items:
            if item.is_python_constant():
                # Mixed symbolic/concrete sizes cannot be materialized
                # below, so validate each concrete item through the C
                # binding before taking the symbolic fallback.
                items.append(normalize_concrete_item(item.as_python_constant()))
            elif isinstance(item, TensorVariable):
                if (
                    item.dtype is None
                    or item.dtype.is_floating_point
                    or item.dtype.is_complex
                    or not item.valid_size()
                    or not torch.fx.experimental.symbolic_shapes.guard_or_false(
                        product(item.size) == 1
                    )
                ):
                    raise_observed_exception(
                        TypeError,
                        tx,
                        args=[
                            "torch.Size() takes an iterable of 'int' "
                            f"(item {len(items)} is 'Tensor')"
                        ],
                    )
                if item.dtype is torch.uint64:
                    unimplemented(
                        gb_type="Data-dependent uint64 torch.Size element in torch._C._infer_size",
                        context="torch.uint64 tensor-backed size",
                        explanation="Dynamo cannot safely validate that a data-dependent "
                        "torch.uint64 value fits in torch.Size's signed int64 range.",
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
                if item.dtype is torch.bool:
                    item = item.call_method(
                        tx,
                        "to",
                        [ConstantVariable.create(torch.int64)],
                        {},
                    )
                items.append(item.nb_index_impl(tx))
            elif isinstance(item, SymNodeVariable):
                node = item.sym_num.node
                expr = node.expr
                # Bare tensor dimensions already fit in signed int64;
                # preserve them symbolically instead of specializing.
                is_tensor_size = expr.is_Symbol and any(
                    isinstance(source, TensorPropertySource)
                    and source.prop is TensorProperty.SIZE
                    for source in node.shape_env.var_to_sources.get(expr, ())
                )
                if is_tensor_size:
                    items.append(item)
                elif torch.fx.experimental.symbolic_shapes.has_guarding_hint(
                    item.sym_num
                ):
                    items.append(
                        normalize_concrete_item(
                            item.nb_index_impl(tx).as_python_constant()
                        )
                    )
                else:
                    unimplemented(
                        gb_type="Unhinted data-dependent torch.Size element in torch._C._infer_size",
                        context=f"symbolic size: {item.sym_num}",
                        explanation="Dynamo cannot safely validate that a data-dependent "
                        "torch.Size element fits in the signed int64 range.",
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
            else:
                items.append(item)
        return SizeVariable(items)

    arg1 = normalize_size(arg1)
    arg2 = normalize_size(arg2)

    try:
        size1 = torch.Size(i.as_python_constant() for i in arg1.items)
        size2 = torch.Size(i.as_python_constant() for i in arg2.items)
    except AsPythonConstantNotImplementedError:
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.infer_size),
            [arg1, arg2],
            {},
        )

    try:
        return VariableTracker.build(tx, torch._C._infer_size(size1, size2))
    except RuntimeError as exc:
        raise_observed_exception(
            RuntimeError,
            tx,
            args=list(exc.args),
        )


@register(torch.nested.nested_tensor)
def handle_nested_tensor(
    self,
    tx: "InstructionTranslatorBase",
    tensor_list: VariableTracker | None = None,
    *args: VariableTracker,
    layout: Any | None = None,
    **kwargs: VariableTracker,
) -> None:
    from .lists import BaseListVariable

    if layout and layout.is_constant_match(torch.strided):
        unimplemented(
            gb_type="Attempted to use strided NestedTensor",
            context=f"layout={layout}",
            explanation="Dynamo does not support this.",
            hints=[
                "Change layout=torch.jagged.",
                *graph_break_hints.SUPPORTABLE,
            ],
        )
    if not isinstance(tensor_list, (BaseListVariable, TupleVariable)):
        unimplemented(
            gb_type="Attempted to use `nested_tensor` with non-list input",
            context=f"tensor_list={tensor_list}",
            explanation="Dynamo does not support this.",
            hints=[
                "Change `nested_tensor` with list input.",
                *graph_break_hints.USER_ERROR,
            ],
        )
    return None


@register(torch.tensor)
def handle_torch_tensor(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    def check_any_unspec(x: VariableTracker) -> bool:
        # NB: This includes UnspecializedPythonVariable
        if x.is_tensor() or isinstance(x, SymNodeVariable):
            return True
        elif isinstance(x, (ListVariable, TupleVariable)):
            return any(check_any_unspec(y) for y in x.items)
        # TODO: there maybe other recursive structures you need to
        # check
        else:
            return False

    data_arg = None
    if args:
        data_arg = args[0]
    elif "data" in kwargs:
        data_arg = kwargs["data"]

    # NB: OK to pass torch.tensor(tensor), this will trace fine
    if data_arg is not None and not data_arg.is_tensor() and check_any_unspec(data_arg):
        # This is slower and less canonical, so only use it if we
        # have to
        return _create_internal_torch_function(torch._refs.tensor).call_function(
            tx, [*args], kwargs
        )
    else:
        return None


@register(elementwise_dtypes)
def handle_elementwise_dtypes(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    from .builder import SourcelessBuilder

    type_promotion_kind = kwargs["type_promotion_kind"].as_python_constant()
    real_args = []
    for arg in args:
        if isinstance(arg, TensorVariable):
            real_args.append(arg.as_proxy().node.meta["example_value"])
        elif arg.is_python_constant():
            real_args.append(arg.as_python_constant())
        else:
            unimplemented(
                gb_type="elementwise_dtypes unsupported arg type",
                context=str(arg),
                explanation=(
                    "elementwise_dtypes requires tensor or constant arguments, "
                    f"got {type(arg).__name__}"
                ),
                hints=[*graph_break_hints.SUPPORTABLE],
            )
    result = elementwise_dtypes(*real_args, type_promotion_kind=type_promotion_kind)
    return SourcelessBuilder.create(tx, result)
