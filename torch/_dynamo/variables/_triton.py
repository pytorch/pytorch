"""
Variable trackers for user-defined Triton kernels and the Triton host APIs
that Dynamo traces: TMA descriptor creation and ``triton.set_allocator``.
"""

import types
from collections.abc import Callable, Sequence
from typing import Any, cast, Never, Optional, TYPE_CHECKING

import torch
from torch._guards import Source
from torch._higher_order_ops.triton_kernel_wrap import (
    bind_tma_descriptor_factory_call,
    create_tma_experimental_metadata,
    create_tma_stable_metadata,
    get_importable_tma_descriptor_path,
    TMADescriptorMetadata,
    TritonHOPifier,
)

from .. import graph_break_hints, variables
from ..exc import raise_type_error, unimplemented
from ..guards import GuardBuilder, install_guard
from ..source import AttrSource, DefaultsSource
from ..utils import unpack_iterable
from .base import Method, VariableTracker
from .constant import ConstantVariable
from .functions import (
    NestedUserFunctionVariable,
    UserFunctionVariable,
    UserMethodVariable,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._higher_order_ops.triton_kernel_wrap import (
        TritonGridType,
        TritonKernelType,
    )

    from .lists import ListVariable
    from .tensor import TensorVariable
    from .tuples import TupleVariable


class DynamoTritonHOPifier(TritonHOPifier):
    def raise_unsupported(self, msg: str) -> Never:
        unimplemented(
            gb_type="triton kernel unsupported feature",
            context="",
            explanation=f"Encountered triton kernel unsupported feature: {msg}",
            hints=[],
        )

    def is_callable(self, maybe_callable: object) -> bool:
        # functions and methods are both valid triton grid callables
        return isinstance(
            maybe_callable,
            (NestedUserFunctionVariable, UserFunctionVariable, UserMethodVariable),
        )

    def get_value(self, val: VariableTracker) -> Any:
        return val.value  # type: ignore[attr-defined]

    def check_grid(
        self, grid: "ListVariable | TupleVariable"
    ) -> tuple[torch.fx.proxy.Proxy, ...]:
        from .lists import ListVariable
        from .tuples import TupleVariable

        if isinstance(grid, (ListVariable, TupleVariable)):
            return grid.as_proxy()
        else:
            unimplemented(
                gb_type="unsupported grid type for triton hop check_grid",
                context=f"grid type = {type(grid)}",
                explanation="`torch.compile` only supports list-like grid for check_grid",
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

    def call_grid(
        self, grid: Any, meta: dict[str, Any], tx: "InstructionTranslatorBase"
    ) -> Any:
        meta_var = {VariableTracker.build(tx, k): v for k, v in meta.items()}
        grid = grid.call_function(tx, [meta_var], {})
        return grid

    # We use this function to wrap call_prune_configs
    def call_user_defined_fn(
        self,
        user_fn: Callable[..., Any],
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        tx: Optional["InstructionTranslatorBase"],
        variable: Any,
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        wrapped_user_function = SourcelessBuilder.create(tx, user_fn)  # type: ignore[arg-type]
        result = wrapped_user_function.call_function(tx, args, kwargs)
        return result

    def wrap_user_defined_obj(
        self,
        user_obj: Any,
        tx: Optional["InstructionTranslatorBase"],
        variable: Any,
        name: str,
    ) -> VariableTracker:
        from .builder import VariableBuilder

        if tx is None:
            raise AssertionError("tx must not be None")
        # Route through VariableBuilder.__call__ so already-tracked mutable
        # objects (for example autotuner config lists) are reused instead of
        # being registered for mutation twice in the same trace.
        wrapped_user_obj = VariableBuilder(
            tx, AttrSource(variable.kernel_source, f"{name}")
        )(user_obj)
        return wrapped_user_obj

    def maybe_unpack_configs(
        self, configs: Any, tx: Optional["InstructionTranslatorBase"]
    ) -> list[Any]:
        # unpack the list of configs
        if tx is None:
            raise AssertionError("tx must not be None")
        configs = unpack_iterable(tx, configs)

        # guard_as_python_constant inserts guards for Dynamo to check if the configs object changed.
        configs = [config.guard_as_python_constant() for config in configs]

        return configs

    def maybe_unpack_heuristic_result(self, result: VariableTracker) -> Any:
        if not result.is_python_constant():
            self.raise_unsupported(
                "@triton.heuristics must return constant values because configs can only contain constant values."
            )

        return result.guard_as_python_constant()

    # We need to override call_getitem here so that we can add the source in the case
    # where we call the triton kernel with a grid
    def call_getitem(  # type: ignore[override]
        self,
        variable: "TritonKernelVariable",
        args: Sequence[Any],
    ) -> "TritonKernelVariable":
        # __getitem__ should only be called if we don't already have a grid
        # Only grid needs to be passed
        if variable.grid is not None or len(args) != 1:
            self.raise_unsupported(
                "Triton kernels should be called with only a single grid"
            )
        return type(variable)(
            kernel=variable.kernel,
            kernel_idx=variable.kernel_idx,
            grid=args[0],
            kernel_source=variable.kernel_source,
        )

    def call_HOP(
        self,
        variable: "TritonKernelVariable",
        grids: Any,
        combined_args: dict[str, Any],
        launch_kwargs: tuple[str, ...],
        kernel_arg_names: set[str],
        tx: "InstructionTranslatorBase",
    ) -> ConstantVariable | None:
        from .dicts import ConstDictVariable

        # as we can only pass tensors as non-const args in fx graph,
        # here we replace TMA descriptors
        # (TMADescriptorExperimentalVariable and TMADescriptorStableVariable
        # instances) with the underlying tensors, while moving the
        # TMA descriptor-related metadata to a separate argument,
        # so that we can reconstruct the TMA descriptors downstream
        tma_descriptor_metadata: TMADescriptorMetadata = {}
        for k in list(combined_args.keys()):
            v = combined_args[k]
            if isinstance(
                v, (TMADescriptorExperimentalVariable, TMADescriptorStableVariable)
            ):
                tma_descriptor_metadata[k] = v.to_metadata()
                combined_args[k] = v.get_tensor()

        combined_args_vt = {
            VariableTracker.build(tx, k): v for k, v in combined_args.items()
        }

        from torch._higher_order_ops.triton_kernel_wrap import (
            kernel_side_table,
            triton_kernel_wrapper_mutation,
        )

        # Combine args and kwargs and pass as a dict so that if user defined triton
        # kernel uses variables as 'grid' or 'kernel', it does not conflict with
        # parameters of the wrapper function
        constant_args = {
            k: v.as_python_constant()
            for k, v in combined_args.items()
            if isinstance(v, VariableTracker) and v.is_python_constant()
        }
        non_constant_args = {
            k: v
            for k, v in combined_args_vt.items()
            if not (isinstance(v, VariableTracker) and v.is_python_constant())
        }
        # launch_kwargs records the names passed as kwargs at the Triton launch
        # site. A non-kernel launch kwarg can only be a compiler option, so it
        # must be a Python constant before entering the graph. Kernel launch
        # kwargs may also be compiler options, but that target-specific check
        # happens in Inductor after the triton backend is determined and
        # backend.parse_options() is called.
        non_const_options: list[str] = []
        for k in launch_kwargs:
            if k in kernel_arg_names:
                continue
            v = combined_args[k]
            if not (isinstance(v, VariableTracker) and v.is_python_constant()):
                non_const_options.append(k)
        if non_const_options:
            self.raise_unsupported(
                "Triton backend options must be Python constants: "
                f"{sorted(non_const_options)!r}."
            )

        for v in non_constant_args.values():
            v = v.realize()
            if not (v.is_tensor() or v.is_symnode_like()):
                self.raise_unsupported(
                    f"Unexpected argument type for a Triton kernel: {repr(v)}."
                )

        constant_args_idx = kernel_side_table.add_constant_args(constant_args)
        meta = ConstDictVariable(non_constant_args)
        tx.output.create_proxy(
            "call_function",
            triton_kernel_wrapper_mutation,
            (),
            {
                "kernel_idx": variable.kernel_idx,
                "constant_args_idx": constant_args_idx,
                "grid": grids,
                "tma_descriptor_metadata": tma_descriptor_metadata,
                "kwargs": meta.as_proxy(),
                "launch_kwargs": launch_kwargs,
            },
        )

        return VariableTracker.build(
            tx,
            None,
        )


dynamo_triton_hopifier_singleton = DynamoTritonHOPifier()


class TritonKernelVariable(VariableTracker):
    grid: "TritonGridType"
    kernel: "TritonKernelType"
    kernel_idx: int | None
    kernel_source: Source | None

    def __init__(
        self, kernel: Any, kernel_idx: int | None, grid: Any, **kwargs: Any
    ) -> None:
        self.kernel_source = kwargs.pop("kernel_source", kwargs.get("source"))
        super().__init__(**kwargs)
        dynamo_triton_hopifier_singleton.init_variable(self, kernel, kernel_idx, grid)

    def python_type(self) -> type:
        return type(self.kernel)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return dynamo_triton_hopifier_singleton.call_triton_kernel(  # type: ignore[return-value]
            self, args, kwargs, tx
        )

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # Triton kernel[grid] — triton-specific, not a CPython slot.
        return dynamo_triton_hopifier_singleton.call_getitem(self, [key])

    def run(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return dynamo_triton_hopifier_singleton.call_run(self, args, kwargs, tx)  # type: ignore[return-value]

    def specialize_symbolic(self, arg: Any) -> Any:
        from .constant import ConstantVariable
        from .tensor import SymNodeVariable

        # See [Note: Specialize tl.constexpr args in user-defined triton kernels]
        if isinstance(arg, SymNodeVariable):
            return ConstantVariable.create(arg.evaluate_expr())
        return arg

    tp_methods = {"run": Method(run)}


class TMADescriptorExperimentalVariable(VariableTracker):
    def __init__(
        self,
        data_ptr: "variables.DataPtrVariable",
        dims: list[VariableTracker],
        block_dims: list[VariableTracker],
        element_size: VariableTracker,
        **kwargs: Any,
    ) -> None:
        if not isinstance(data_ptr, variables.DataPtrVariable):
            raise AssertionError(
                f"data_ptr must be a DataPtrVariable, got {type(data_ptr)}"
            )
        super().__init__(**kwargs)
        self.data_ptr = data_ptr
        self.dims = dims
        self.block_dims = block_dims
        self.element_size = element_size

    def to_metadata(self) -> Any:
        return create_tma_experimental_metadata(
            [dim.as_proxy() for dim in self.dims],
            [dim.as_proxy() for dim in self.block_dims],
            self.element_size.as_proxy(),
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(
                "triton.tools.experimental_descriptor",
                f"create_{len(self.dims)}d_tma_descriptor",
            )
        )
        self.data_ptr.reconstruct(codegen)
        args = [*self.dims, *self.block_dims, self.element_size]
        codegen.foreach(args)
        codegen.call_function(len(args) + 1, False)

    def get_tensor(self) -> VariableTracker:
        return self.data_ptr.from_tensor


class TMADescriptorStableVariable(VariableTracker):
    def __init__(
        self,
        tensor: "TensorVariable",
        block_shape: "ListVariable",
        descriptor_module: str,
        descriptor_class: str,
        **kwargs: Any,
    ) -> None:
        if not tensor.is_tensor():
            raise AssertionError("tensor argument must be a tensor")
        super().__init__(**kwargs)
        self.tensor = tensor
        self.block_shape = block_shape
        self.descriptor_module = descriptor_module
        self.descriptor_class = descriptor_class

    def to_metadata(self) -> Any:
        return create_tma_stable_metadata(
            self.block_shape.as_proxy(),
            self.descriptor_module,
            self.descriptor_class,
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.load_import_from(
            self.descriptor_module,
            self.descriptor_class,
        )
        codegen.load_method("from_tensor")
        codegen(self.tensor)
        codegen(self.block_shape)
        codegen.call_method(2)

    def get_tensor(self) -> Any:
        return self.tensor


class CreateTMADescriptorExperimentalVariable(VariableTracker):
    def __init__(
        self,
        rank: int,
        **kwargs: Any,
    ) -> None:
        if rank not in (1, 2):
            raise AssertionError(f"rank must be 1 or 2, got {rank}")
        super().__init__(**kwargs)
        self.rank = rank

    def python_type(self) -> type:
        return types.FunctionType

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        ptr = kwargs["ptr"] if "ptr" in kwargs else args[0]

        if not isinstance(ptr, variables.DataPtrVariable):
            unimplemented(
                gb_type="invalid ptr argument for create_tma_descriptor",
                context=f"args = {args}, kwargs = {kwargs}",
                explanation=f"Expected `ptr` argument of `create_{self.rank}d_tma_descriptor`"
                "to be from a `.data_ptr()` call, represented internally by `DataPtrVariable`",
                hints=[
                    "`torch.compile` may fail to internally represent result of `.data_ptr()` "
                    "with `DataPtrVariable` due to a graph break between the `.data_ptr()` call and "
                    f"`create_{self.rank}d_tma_descriptor`. Please ensure there were no graph breaks "
                    "between these two calls.",
                ],
            )

        if self.rank == 1:
            if len(args) + len(kwargs) != 4:
                raise_type_error(
                    tx,
                    f"TMA metadata rank=1 requires exactly 4 arguments, got {len(args) + len(kwargs)}",
                )
            dims = [
                kwargs["dim"] if "dim" in kwargs else args[1],
            ]
            block_dims = [
                kwargs["block_dim"] if "block_dim" in kwargs else args[2],
            ]
        else:
            if len(args) + len(kwargs) != 6:
                raise_type_error(
                    tx,
                    f"TMA metadata rank=2 requires exactly 6 arguments, got {len(args) + len(kwargs)}",
                )
            dims = [
                kwargs["dim1"] if "dim1" in kwargs else args[1],
                kwargs["dim0"] if "dim0" in kwargs else args[2],
            ]
            block_dims = [
                kwargs["block_dim1"] if "block_dim1" in kwargs else args[3],
                kwargs["block_dim0"] if "block_dim0" in kwargs else args[4],
            ]
        element_size = kwargs["element_size"] if "element_size" in kwargs else args[-1]

        # to make pyrefy happy
        if not isinstance(ptr, variables.DataPtrVariable):
            raise AssertionError(f"ptr must be a DataPtrVariable, got {type(ptr)}")

        return TMADescriptorExperimentalVariable(  # noqa: RVT001
            data_ptr=ptr,
            dims=dims,
            block_dims=block_dims,
            element_size=element_size,
        )


def _guard_tma_descriptor_factory(
    tx: "InstructionTranslatorBase",
    descriptor_type: type[Any],
    factory: Callable[..., Any],
) -> tuple[str, str, AttrSource]:
    """Guard that ``factory`` is the ``from_tensor`` of an importable
    ``descriptor_type``. Returns the module and name of the class, and the
    source of the factory's function."""
    descriptor_module = descriptor_type.__module__
    descriptor_class = descriptor_type.__name__
    descriptor_path = f"{descriptor_module}.{descriptor_class}"

    if get_importable_tma_descriptor_path(descriptor_type) is None:
        unimplemented(
            gb_type="TMA descriptor class is not importable",
            context=f"descriptor_type={descriptor_type!r}, path={descriptor_path}",
            explanation=(
                f"Triton tensor descriptor class {descriptor_type.__qualname__} must "
                f"be importable as {descriptor_path} so compiled code can reconstruct it."
            ),
            hints=[
                "Define the descriptor class at module scope and export it under its class name."
            ],
        )

    descriptor_source = AttrSource(
        tx.import_source(descriptor_module), descriptor_class
    )
    # The class may already be tracked under another source, so build can reuse it.
    install_guard(descriptor_source.make_guard(GuardBuilder.ID_MATCH))
    VariableTracker.build(tx, descriptor_type, descriptor_source).realize()

    reconstruction_factory = descriptor_type.from_tensor
    reconstruction_function = getattr(
        reconstruction_factory, "__func__", reconstruction_factory
    )
    captured_function = getattr(factory, "__func__", factory)
    reconstruction_owner = getattr(reconstruction_factory, "__self__", None)
    captured_owner = getattr(factory, "__self__", None)
    if (
        reconstruction_function is not captured_function
        or reconstruction_owner is not captured_owner
    ):
        unimplemented(
            gb_type="TMA descriptor reconstruction factory mismatch",
            context=f"descriptor_type={descriptor_type!r}, factory={factory!r}",
            explanation=(
                "The captured TMA descriptor factory no longer matches the class's "
                "from_tensor attribute used to reconstruct compiled descriptors."
            ),
            hints=["Use the descriptor class's current from_tensor factory."],
        )

    factory_source = AttrSource(descriptor_source, "from_tensor")
    if isinstance(factory, types.MethodType):
        install_guard(
            AttrSource(factory_source, "__self__").make_guard(GuardBuilder.ID_MATCH)
        )
        factory_source = AttrSource(factory_source, "__func__")
    install_guard(factory_source.make_guard(GuardBuilder.FUNCTION_MATCH))
    install_guard(factory_source.make_guard(GuardBuilder.CLOSURE_MATCH))
    return descriptor_module, descriptor_class, factory_source


class CreateTMADescriptorStableVariable(VariableTracker):
    def __init__(
        self,
        descriptor_type: type[Any],
        factory: Callable[..., Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.descriptor_type = descriptor_type
        self.factory = factory

    def python_type(self) -> type:
        return type(self.factory)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        bound_call = bind_tma_descriptor_factory_call(self.factory, args, kwargs)
        if bound_call is None:
            unimplemented(
                gb_type="Unsupported TMA descriptor factory call",
                context="from_tensor() arguments must match its signature and defaults",
                explanation=(
                    "Dynamo supports stable TMA descriptor factories with tensor and "
                    "block_shape, plus optional scalar arguments equal to their defaults."
                ),
                hints=[
                    "Call from_tensor(tensor, block_shape) or pass only default values "
                    "for optional arguments."
                ],
            )

        tensor, block_shape, supplied_options = bound_call
        descriptor_module, descriptor_class, factory_source = (
            _guard_tma_descriptor_factory(tx, self.descriptor_type, self.factory)
        )
        if any(default_index is not None for _, default_index in supplied_options):
            install_guard(
                AttrSource(factory_source, "__defaults__").make_guard(
                    GuardBuilder.SEQUENCE_LENGTH
                )
            )
        for name, default_index in supplied_options:
            if default_index is None:
                default_source = DefaultsSource(factory_source, name, is_kw=True)
            else:
                default_source = DefaultsSource(factory_source, default_index)
            install_guard(
                default_source.make_guard(GuardBuilder.CONSTANT_MATCH),
                recompile_hint=(
                    f"Dynamo traced {descriptor_module}.{descriptor_class}.from_tensor "
                    f"with {name!r} equal to its default. The compiled descriptor is "
                    "reconstructed by calling from_tensor with only the tensor and "
                    "block shape, so that default must stay the same. Changing it  "
                    f"recompiles even when this call explicitly supplies {name!r}."
                ),
            )
        return TMADescriptorStableVariable(  # noqa: RVT001
            tensor=cast("TensorVariable", tensor),
            block_shape=cast("ListVariable", block_shape),
            descriptor_module=descriptor_module,
            descriptor_class=descriptor_class,
        )


def emit_noargs_leaf_function_to_graph(
    tx: "InstructionTranslatorBase",
    real_impl: Callable[[], None],
    name: str,
) -> None:
    """Emit an invoke_leaf_function node for a side-effectful function with no
    tensor inputs or outputs.

    The function is captured as a closure inside _LeafCallable objects and
    registered as a static attribute on the graph module.  Because
    invoke_leaf_function is registered as EffectType.ORDERED, effect tokens
    prevent DCE and maintain execution ordering relative to other ops.

    Use this when Dynamo needs to preserve a pure-side-effect call (like
    setting global runtime state) in the compiled graph so that it replays
    at the correct position at runtime.
    """
    import torch.utils._pytree as pytree
    from torch._higher_order_ops.invoke_leaf_function import (
        _LeafCallable,
        invoke_leaf_function,
        make_leaf_function_wrappers,
    )

    def fake_impl():
        return None

    captured_out_spec: list[pytree.TreeSpec | None] = [None]
    wrapped_real, wrapped_fake = make_leaf_function_wrappers(
        real_impl, fake_impl, captured_out_spec
    )

    real_callable = _LeafCallable(wrapped_real)
    fake_callable = _LeafCallable(wrapped_fake)
    input_spec = pytree.tree_flatten(((), {}))[1]

    def make_proxy(attr_name: str, val: Any) -> Any:
        proxy = tx.output.register_static_attr_and_return_proxy(attr_name, val)
        proxy.node.type = type(val)
        return proxy

    invoke_args = (
        make_proxy(f"{name}_real_fn", real_callable),
        make_proxy(f"{name}_fake_fn", fake_callable),
        make_proxy(f"{name}_input_spec", input_spec),
        "",  # mutated_flat_indices
    )
    tx.output.create_proxy("call_function", invoke_leaf_function, invoke_args, {})


class TritonSetAllocatorVariable(VariableTracker):
    """Trace triton.set_allocator as an invoke_leaf_function node in the
    graph so that it executes at the right point at runtime, ordered by
    effect tokens."""

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def python_type(self) -> type:
        return type(self.value)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if len(args) != 1:
            raise AssertionError(f"expected exactly 1 arg, got {len(args)}")
        if kwargs:
            raise AssertionError("unexpected kwargs")
        alloc_fn = args[0].as_python_constant()

        # Emit an invoke_leaf_function node so it runs at runtime.
        # The builder only produces this VT for triton.set_allocator itself.
        set_allocator = cast(Callable[..., Any], self.value)

        def real_impl():
            set_allocator(alloc_fn)
            return None

        emit_noargs_leaf_function_to_graph(tx, real_impl, "set_alloc")

        return ConstantVariable.create(None)
