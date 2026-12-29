"""
How VariableBuilder wraps sourced torch objects that are not tensors, for
example autograd functions and their contexts, higher-order operators, streams,
events, memory pools, optimizers, context managers such as autocast, objects of
custom or opaque classes, and torchrec's KeyedJaggedTensor.
`VariableBuilder._wrap` decides which function to call.
"""

import inspect
import re
import types
from typing import Any

import torch
from torch._dynamo.graph_bytecode_inputs import (
    CURRENT_STREAM_INDEX,
    get_external_object_by_index,
    register_user_object,
)
from torch._dynamo.utils import get_display_name_no_user_code
from torch._library.opaque_object import (
    is_opaque_constant_type,
    is_opaque_symbolic_type,
    should_hoist,
)
from torch._ops import HigherOrderOperator

from .. import config
from ..exc import unimplemented
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import (
    AttrSource,
    GetItemSource,
    is_constant_source,
    is_from_global_source,
    is_from_nonlocal_source,
    is_from_unspecialized_nn_module_source,
    OptimizerSource,
)
from ..utils import set_example_value
from .base import AttributeMutationExisting, VariableTracker
from .builder import GraphArg, VariableBuilder
from .ctx_manager import (
    AutocastModeVariable,
    NullContextVariable,
    RecordFunctionVariable,
)
from .functions import CollectiveFunctionRewriteVariable, UserFunctionVariable
from .higher_order_ops import TorchHigherOrderOperatorVariable
from .lazy import LazyVariableTracker
from .memory import CUDAMemPoolVariable
from .misc import (
    AutogradEngineVariable,
    AutogradFunctionContextVariable,
    AutogradFunctionVariable,
    GetAttrVariable,
    LambdaVariable,
    SavedTensorBox,
)
from .optimizer import OptimizerVariable
from .script_object import CustomClassObjectVariable
from .sdpa import SDPAParamsVariable
from .streams import EventVariable, StreamContextVariable, StreamVariable
from .torch import (
    DispatchKeySetVariable,
    FuncTorchInterpreterVariable,
    TorchCtxManagerClassVariable,
)
from .user_defined import KeyedJaggedTensorVariable


def wrap_record_function(
    builder: VariableBuilder, value: torch.profiler.record_function
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the profiler record "
            f"object `{get_display_name_no_user_code(value)}`. Replacing it with a different record "
            "object changes profiling scope and metadata. Keep the same "
            "record object across calls."
        ),
    )
    return RecordFunctionVariable(value)


def wrap_collective_function(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.CLOSURE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the collective "
            f"function `{get_display_name_no_user_code(value)}`. Replacing it changes the rewritten "
            "collective operation."
        ),
    )
    return CollectiveFunctionRewriteVariable.create(
        builder.tx,
        value,
        source=builder.source,
    )


def wrap_autograd_function_class(
    builder: VariableBuilder, value: torch.autograd.function.FunctionMeta
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.CLASS_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the exact "
            f"autograd.Function class `{get_display_name_no_user_code(value)}`. A different "
            "class changes forward/backward behavior."
        ),
    )
    return AutogradFunctionVariable(
        value,
        source=builder.source,
    )


def wrap_autograd_function_ctx(
    builder: VariableBuilder, value: torch.autograd.function.FunctionCtx
) -> VariableTracker:
    actual_saved_tensors = None
    try:
        # type: ignore[attr-defined]
        actual_saved_tensors = value.saved_tensors
    except RuntimeError:
        pass

    saved_tensors = []
    guards = [builder.source.make_guard(GuardBuilder.TYPE_MATCH)]
    if isinstance(actual_saved_tensors, tuple):
        saved_tensors_source = AttrSource(builder.source, "saved_tensors")
        guards.append(saved_tensors_source.make_guard(GuardBuilder.SEQUENCE_LENGTH))
        for i, v in enumerate(actual_saved_tensors):
            saved_tensors.append(
                VariableBuilder(builder.tx, GetItemSource(saved_tensors_source, i))(v)
            )
    install_guard(*guards)

    return builder.tx.output.side_effects.track_object_existing(
        value,
        AutogradFunctionContextVariable(
            value,
            source=builder.source,
            saved_tensors=SavedTensorBox(saved_tensors),
        ),
    )


def wrap_autograd_function_apply(
    builder: VariableBuilder, value: types.MethodType
) -> VariableTracker:
    # handle aliased autograd function `apply` calls
    install_guard(
        AttrSource(builder.get_source(), "__func__").make_guard(
            GuardBuilder.CLOSURE_MATCH
        ),
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the autograd "
            f"`apply` method `{get_display_name_no_user_code(value)}`. Rebinding it to another "
            "autograd function changes forward/backward behavior."
        ),
    )
    return GetAttrVariable(
        AutogradFunctionVariable(
            value.__self__,
            source=AttrSource(builder.source, member="__self__"),
        ),
        "apply",
        py_type=type(value),
    )


def wrap_autograd_engine(
    builder: VariableBuilder, value: torch._C._ImperativeEngine
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the autograd engine "
            f"object `{get_display_name_no_user_code(value)}`. A different engine object changes "
            "gradient execution."
        ),
    )
    return AutogradEngineVariable(value, source=builder.source)


def wrap_compiled_autograd_final_callbacks(
    builder: VariableBuilder, value: Any
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.CLOSURE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the "
            "compiled-autograd callback "
            f"`{get_display_name_no_user_code(value)}`. Replacing it changes when compiled-autograd "
            "callbacks run."
        ),
    )
    return LambdaVariable(
        lambda: UserFunctionVariable(
            torch._dynamo.external_utils.FakeCompiledAutogradEngine.exec_final_callbacks,
        ).call_function(
            builder.tx,
            [builder.tx.output.side_effects.get_ca_final_callbacks_var()],
            {},
        )
    )


def wrap_higher_order_operator(
    builder: VariableBuilder, value: HigherOrderOperator
) -> VariableTracker:
    if value is torch._higher_order_ops.invoke_subgraph:
        unimplemented(
            gb_type="Attempted to wrap torch._higher_order_ops.invoke_subgraph",
            context="",
            explanation="Directly using invoke_subgraph is not supported. Use nested_compile_region",
            hints=[],
        )
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the higher-order "
            f"operator type `{get_display_name_no_user_code(value)}`. Passing a different "
            "operator type changes which captured computation the "
            "compiled graph runs. Keep the same operator type across "
            "calls."
        ),
    )
    return TorchHigherOrderOperatorVariable.make(value, source=builder.source)


def wrap_stream_context(
    builder: VariableBuilder, value: torch.cuda.StreamContext
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the stream context "
            f"`{get_display_name_no_user_code(value)}`. Replacing it with another stream context "
            "changes which stream kernels execute on. Keep the same "
            "stream context across calls."
        ),
    )
    stream_source = AttrSource(builder.source, "stream")
    stream_var = VariableBuilder(builder.tx, stream_source)(value.stream)
    # type: ignore[arg-type]
    return StreamContextVariable.create(builder.tx, stream_var)


def wrap_stream(builder: VariableBuilder, value: torch.Stream) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different stream type "
            "changes synchronization and execution ordering. Keep the "
            "same stream type across calls."
        ),
    )
    if builder.source == builder.tx.symbolic_stream_state.current_stream_source:
        # Reuse the index pre-allocated in SymbolicStreamState.__init__
        index = CURRENT_STREAM_INDEX
    else:
        index = register_user_object(value, builder.source)
    stream_proxy = builder.tx.output.create_proxy(
        "call_function", get_external_object_by_index, (index,), {}
    )
    set_example_value(stream_proxy.node, value)
    var = StreamVariable(
        stream_proxy, value, source=builder.source, user_object_index=index
    )
    return builder.tx.output.side_effects.track_object_existing(value, var)


def wrap_mempool(
    builder: VariableBuilder, value: torch.cuda.MemPool
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different memory-pool "
            "type changes allocator behavior. Keep the same pool type "
            "across calls."
        ),
    )
    index = register_user_object(value, builder.source)
    mempool_proxy = builder.tx.output.create_proxy(
        "call_function", get_external_object_by_index, (index,), {}
    )
    set_example_value(mempool_proxy.node, value)
    var = CUDAMemPoolVariable(
        mempool_proxy, value, source=builder.source, user_object_index=index
    )
    return builder.tx.output.side_effects.track_object_existing(value, var)


def wrap_sdpa_params(
    builder: VariableBuilder, value: torch._C._SDPAParams
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different scaled-dot-"
            "product-attention parameter type changes which attention "
            "path the compiled graph uses. Keep the same parameter type "
            "across calls."
        ),
    )
    return SDPAParamsVariable.create(builder.tx, value, builder.source)


def wrap_functorch_interpreter(
    builder: VariableBuilder, value: torch._functorch.pyfunctorch.FuncTorchInterpreter
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the functorch "
            f"interpreter `{get_display_name_no_user_code(value)}`. Replacing it with another "
            "interpreter changes transform semantics. Keep the same "
            "interpreter object across calls."
        ),
    )
    return FuncTorchInterpreterVariable(value)


def wrap_event(builder: VariableBuilder, value: torch.Event) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different event type "
            "changes synchronization behavior. Keep the same event type "
            "across calls."
        ),
    )
    index = register_user_object(value, builder.source)
    event_proxy = builder.tx.output.create_proxy(
        "call_function",
        get_external_object_by_index,
        (index,),
        {},
    )
    set_example_value(event_proxy.node, value)
    return EventVariable(
        event_proxy,
        value,
        index,
        source=builder.source,
    )


def wrap_nullcontext(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different context-"
            "manager type changes enter and exit behavior. Keep the "
            "same context-manager type across calls."
        ),
    )
    return NullContextVariable(source=builder.source)


def wrap_keyed_jagged_tensor(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing a different keyed-jagged-"
            "tensor type changes layout and operations. Keep the same "
            "tensor type across calls."
        ),
    )
    result = KeyedJaggedTensorVariable(value, source=builder.source)
    # TODO: this doing it manually is bad
    return builder.tx.output.side_effects.track_object_existing(value, result)


def wrap_optimizer(
    builder: VariableBuilder, value: torch.optim.Optimizer
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the optimizer "
            f"`{get_display_name_no_user_code(value)}`. Replacing it with another optimizer changes "
            "parameter groups, state, and update behavior. Keep the "
            "same optimizer object across calls."
        ),
    )
    builder.source = OptimizerSource(builder.source)
    return OptimizerVariable(
        value,
        source=builder.source,
        mutation_type=AttributeMutationExisting(),
    )


def wrap_dispatch_key_set(
    builder: VariableBuilder, value: torch.DispatchKeySet
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.DISPATCH_KEY_SET_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the dispatch key "
            f"set `{get_display_name_no_user_code(value)}`. A different key set selects different "
            "kernels. Keep the same key set across calls."
        ),
    )
    return DispatchKeySetVariable(value)


def wrap_autocast(
    builder: VariableBuilder, value: torch.amp.autocast_mode.autocast
) -> VariableTracker:
    if isinstance(value, torch.amp.autocast_mode._UnmanagedAutocast):
        return builder.wrap_user_defined(value)
    else:
        # Guard the four fields the trace specializes on rather than the
        # object's address. An ID_MATCH here cannot be serialized, so a
        # precompile drops it and a sibling instance holding a DIFFERENT
        # autocast object silently selects this variant; these guards
        # also catch the object being mutated in place, which id() misses.
        builder.install_guards(GuardBuilder.TYPE_MATCH)
        fields = ("device", "fast_dtype", "_enabled", "_cache_enabled")
        if not is_constant_source(builder.source):
            for field in fields:
                install_guard(
                    AttrSource(builder.source, field).make_guard(
                        GuardBuilder.EQUALS_MATCH
                    )
                )
        return AutocastModeVariable(
            target_values=[getattr(value, field) for field in fields],
            source=builder.source,
        )


def wrap_torch_ctx_manager_class(
    builder: VariableBuilder, value: Any
) -> VariableTracker:
    if inspect.isclass(value):
        builder.install_guards(
            GuardBuilder.CLASS_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the "
                f"context-manager class `{get_display_name_no_user_code(value)}`. A different "
                "class changes enter/exit behavior."
            ),
        )
    elif inspect.isfunction(value):
        builder.install_guards(
            GuardBuilder.CLOSURE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the "
                f"context-manager function `{get_display_name_no_user_code(value)}`. "
                "Replacing it changes enter/exit behavior."
            ),
        )
    return TorchCtxManagerClassVariable(value, source=builder.source)


def wrap_custom_class_object(builder: VariableBuilder, value: Any) -> VariableTracker:
    from ..source import FlattenScriptObjectSource, ScriptObjectQualifiedNameSource

    # Unwrap FakeScriptObject to the underlying real object so the
    # rest of this branch (guards, graph inputs, etc.) operates on
    # the real opaque object type.
    if isinstance(value, torch._library.fake_class_registry.FakeScriptObject):
        value = value.real_obj

    # type: ignore[arg-type]
    if torch._library.fake_class_registry.tracing_with_real(value):
        proxy = builder.tx.output.root_tracer.create_graph_input(
            re.sub(r"[^a-zA-Z0-9]+", "_", builder.name),
            type(value),
            value,
            source=builder.source,
        )

        # setting is_unspecialized=False to not insert a as_tensor call in reconstruct by default
        # setting example to be real value because these example values will be used
        # as example_inputs for user compiler.
        proxy.node.meta["grapharg"] = GraphArg(
            builder.source,
            value,
            False,
            None,
            False,
            value,  # type: ignore[arg-type]
        )
        return CustomClassObjectVariable.create(
            proxy,
            value,
            source=builder.source,
            tx=builder.tx,
        )

    if is_opaque_constant_type(type(value)):
        # Value-type: guard on equality (will use __eq__)
        builder.install_guards(
            GuardBuilder.CONSTANT_MATCH,
            recompile_hint=(
                f"Dynamo baked the exact {get_display_name_no_user_code(value)} "
                f"`{strip_local_scope(builder.source.name)}` into the graph. Changing its value "
                "or identity would change opaque object behavior."
            ),
        )
    elif is_opaque_symbolic_type(type(value)):
        # Symbolic-type: guard only on type, and registered guard_fn.
        # Use FAKE_SCRIPT_TYPE_MATCH because at runtime the source may
        # resolve to either a FakeScriptObject (during outer
        # AOTAutograd tracing) or the underlying real opaque object.
        builder.install_guards(
            GuardBuilder.FAKE_SCRIPT_TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as an opaque custom "
                f"object of type `{get_display_name_no_user_code(value)}`. Passing a "
                "different registered type changes how the object is "
                "represented in the compiled graph. Keep the same "
                "registered type across calls."
            ),
        )
        builder.install_guards(
            GuardBuilder.OPAQUE_OBJ_GUARD_FN_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` through its custom "
                "opaque-object validity check. A different object whose "
                "check returns false changes the semantics the compiled "
                "graph relies on. Keep the same object semantics across "
                "calls."
            ),
        )
        if (
            not builder.tx.output.compile_on_one_rank
            and not is_constant_source(builder.source)
            and torch.distributed.is_available()
            and isinstance(value, torch.distributed.DeviceMesh)
            and hasattr(value, "_coordinate_on_dim")
        ):
            # Without compile_on_one_rank, tracing bakes this rank's
            # coordinate into the graph (DeviceMesh._sym_get_coordinate),
            # but the mesh's guard_fn is the same on every rank, so a
            # graph serialized on one rank (e.g. by caching_precompile)
            # would be served on another.
            install_guard(
                AttrSource(builder.source, "_coordinate_on_dim").make_guard(
                    GuardBuilder.EQUALS_MATCH
                ),
                recompile_hint=(
                    "Graph was traced without "
                    "torch.compiler.config.compile_on_one_rank, so it "
                    "is specific to this rank's DeviceMesh coordinate. "
                    "Enable compile_on_one_rank to share it across ranks."
                ),
            )
    elif not hasattr(value, "__obj_flatten__"):
        # This exists to allow a smoother transition.
        # The implications are:
        # The script objects won't be tracked as proxies.
        # Methods on these objects won't show up in the graph.
        # The original script object might be mutated.
        return builder.wrap_user_defined(value)
    else:
        # Install the guards on the fully qualified name of the script object
        LazyVariableTracker.realize_all(
            VariableBuilder(
                builder.tx, ScriptObjectQualifiedNameSource(builder.source)
            )(
                value._type().qualified_name()  # type: ignore[attr-defined]
            )
        )
        # Install the guards on the content of the script object by setting the source
        # to be FlattenScriptObjectSource, which calls __obj_flatten__() to get the contents.
        LazyVariableTracker.realize_all(
            VariableBuilder(builder.tx, FlattenScriptObjectSource(builder.source))(
                value.__obj_flatten__()
            )
        )

    fake_script_obj = torch._library.fake_class_registry.maybe_to_fake_obj(
        builder.tx.output.fake_mode, value
    )
    if is_opaque_constant_type(type(value)) and not should_hoist(type(value)):
        fake_script_obj = value
        proxy = value

    elif config.install_free_tensors and (
        is_from_global_source(builder.source)
        or is_from_nonlocal_source(builder.source)
        or is_from_unspecialized_nn_module_source(builder.source)
    ):
        return builder.tx.output.register_attr_or_module(
            value, builder.name, source=builder.source
        )

    else:
        proxy = builder.tx.output.root_tracer.create_graph_input(
            re.sub(r"[^a-zA-Z0-9]+", "_", builder.name),
            type(value),
            fake_script_obj,
            source=builder.source,
        )
        # setting is_unspecialized=False to not insert a as_tensor call in reconstruct by default
        # setting example to be real value because these example values will be used
        # as example_inputs for user compiler.
        proxy.node.meta["grapharg"] = GraphArg(
            builder.source,
            value,  # type: ignore[arg-type]
            False,
            None,
            False,
            fake_script_obj,  # type: ignore[arg-type]
        )

    return CustomClassObjectVariable.create(
        proxy,  # pyrefly: ignore[bad-argument-type]
        fake_script_obj,
        source=builder.source,
        tx=builder.tx,
    )
