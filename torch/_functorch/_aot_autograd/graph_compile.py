"""
Functions in this module do most of the "work" of AOTAutograd.
An aot_dispatch_* function:
- Takes in the input flat_fn, flat_args, and some metadata
- Runs a set of pre compile wrappers (e.g. argument deduping)
- Runs the actual compiler
- Wraps the returned callable in a set of post compile wrappers
- Returns the wrapped callable and metadata.
"""

import copy
import dataclasses
import functools
import itertools
import logging
import operator
import sys
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
import torch.utils._pytree as pytree
import torch.utils.dlpack
from torch import Tensor
from torch._dynamo.utils import (
    CompileEventLogger,
    counters,
    detect_fake_mode,
    dynamo_timed,
    lazy_format_graph_code,
)
from torch._guards import (
    CompileContext,
    GuardEnvExpr,
    StorageOverlapPartition,
    TracingContext,
)
from torch._library.opaque_object import is_custom_class_obj
from torch._logging import getArtifactLogger, trace_structured
from torch._logging._internal import trace_log
from torch._subclasses.fake_tensor import is_fake_tensor
from torch._subclasses.meta_utils import is_sparse_any
from torch.fx.experimental._backward_state import BackwardState
from torch.fx.experimental.proxy_tensor import is_sym_node
from torch.fx.experimental.symbolic_shapes import (
    fx_placeholder_vals,
    GuardOnDataDependentSymNode,
    statically_known_true,
)
from torch.fx.graph_module import GraphModule
from torch.fx.immutable_collections import immutable_dict, immutable_list
from torch.fx.passes._tensorify_python_scalars import tensorify_python_scalars
from torch.multiprocessing.reductions import StorageWeakRef
from torch.types import IntLikeType, py_sym_types
from torch.utils._python_dispatch import is_traceable_wrapper_subclass
from torchgen.utils import dataclass_repr

from .. import config
from .aot_autograd_result import GenericAOTAutogradResult, serialize_graph_module
from .autograd_cache import (
    AOTAutogradCache,
    check_bundled_output_code,
    should_bundle_autograd_cache,
    should_use_remote_autograd_cache,
)
from .codegen import aggregate_runtime_wrapper_sources
from .descriptors import (
    AOTInput,
    AOTOutput,
    DummyAOTOutput,
    ForwardTokenAOTInput,
    ForwardTokenAOTOutput,
    InputMutationAOTOutput,
    IntermediateBaseAOTOutput,
    MetadataMutationAOTOutput,
    PhiloxUpdatedForwardOffsetAOTOutput,
    PlainAOTOutput,
    SavedForBackwardsAOTOutput,
    SavedForBackwardsNoVcCheckAOTOutput,
    SubclassGetAttrAOTOutput,
    SubclassSizeAOTOutput,
    SubclassStrideAOTOutput,
)
from .graph_capture import aot_dispatch_autograd_graph, aot_dispatch_base_graph
from .input_output_analysis import (
    _storage_overlap_partition,
    _use_storage_overlap_partition_guard,
    storage_overlap_partition_guard,
)
from .layouts import (
    BwOut,
    compiled_bw_in_layout,
    compiled_bw_out_layout,
    compiled_fw_in_layout,
    compiled_fw_out_layout,
    ForwardOutputLayout,
    FwOut,
    PARTITIONER_SAVED_COUNTS_META_KEY,
)
from .logging_utils import get_aot_graph_name, track_graph_compiling
from .runtime_wrappers import (
    _should_disable_saved_tensors_hooks,
    AOTDedupeWrapper,
    AOTDispatchAutogradCompileSpec,
    AOTSyntheticBaseWrapper,
    apply_fw_post_compile_wrappers,
    apply_outer_post_compile_wrappers,
    AutogradLazyBackwardCompileInfo,
    CompilerWrapper,
    DebugAssertWrapper,
    FakifiedOutWrapper,
    FunctionalizedRngRuntimeWrapper,
    make_runtime_safe,
    post_compile,
    pre_compile,
)
from .schemas import (
    AOTConfig,
    AOTGraphCapture,
    AOTState,
    FlatFn,
    FxValue,
    MutationType,
    PlainTensorMeta,
    SubclassMeta,
    TraceFn,
    ViewAndMutationMeta,
)
from .streams import _SYNC_OPS, get_stream
from .subclass_utils import compute_inner_input_info_from_subclass_meta
from .utils import (
    _get_inner_meta,
    _is_primal,
    contain_metadata_mutation_ops,
    get_default_generator,
    make_boxed_func,
    maybe_wrap_compiled_graph,
    simple_wraps,
    strict_zip,
    unlift_tokens,
)


def is_opaque_node(node: Any) -> bool:
    """Check if a node contains an opaque or non-tensor value (e.g., ProcessGroup)."""
    from torch._library.fake_class_registry import FakeScriptObject

    if not isinstance(node, torch.fx.Node):
        return False
    if "val" not in getattr(node, "meta", {}):
        return False
    val = node.meta["val"]
    if is_custom_class_obj(val):
        return True
    if isinstance(val, (torch.ScriptObject, FakeScriptObject)):
        return True
    return False


_thread_local = threading.local()


def _should_save_cache(*compiled_fns: Callable[..., Any]) -> bool:
    if should_bundle_autograd_cache():
        return True
    return all(
        getattr(fn, "_fx_graph_cache_key", None) is not None for fn in compiled_fns
    )


@contextmanager
def maybe_skip_decompose(aot_config: AOTConfig) -> Generator[AOTConfig, None, None]:
    if config.selective_decompose:
        yield dataclasses.replace(aot_config, decompositions={})
    else:
        yield aot_config


# Saved tensor hooks context
# Compiled saved tensor hooks are convenient way to inline some logic in the graphs
# for saved nodes from forward to backward. (E.g. activations quantization)
# In base implementation user does not have any additional information about saved value
# in the hook, except FakeTensor shape, dtype, device etc.
# _get_saved_tensor_hook_context gives additional graph information about that saved value,
# that can be used to make a decisions which pack/unpack to apply for particular saved value.
# This allows user to reuse saved tensors hooks api to apply selective pack/unpack in
# graph aware way.
# Alternative to this will be making user to write a custom pass that mucks with forward outputs,
# backward input metadata, which requires significantly more effort.
#
# As for now in context we expose forward graph, backward graph and current saved node,
# which contains node.meta with additional information about that fx.Node.
# Warning: This API may change without backward compatibility.
@contextmanager
def _saved_tensor_hook_context(state: dict[str, Any]) -> Generator[None, None, None]:
    previous_state = getattr(_thread_local, "state", None)
    try:
        _thread_local.state = state
        yield
    finally:
        # Clean up: restore previous state or remove attribute
        if previous_state is not None:
            _thread_local.state = previous_state
        else:
            if hasattr(_thread_local, "state"):
                delattr(_thread_local, "state")


def _get_saved_tensor_hook_context() -> dict[str, Any] | None:
    return getattr(_thread_local, "state", None)


zip = strict_zip

log = logging.getLogger(__name__)
aot_joint_log = getArtifactLogger(__name__, "aot_joint_graph")
aot_graphs_log = getArtifactLogger(__name__, "aot_graphs")

aten = torch.ops.aten

# Returns a Callable and a ViewAndMutationMeta.
# Currently, only export needs the ViewAndMutationMeta after this function.
# TODO: Refactor this
DispatchReturn = tuple[Callable[..., Any], ViewAndMutationMeta]


def _bw_mutated_inputs_overlapping_other_inputs(
    aot_state: AOTState, synthetic_base_wrapper: AOTSyntheticBaseWrapper
) -> list[int]:
    """
    Indices into synthetic_base_wrapper's inputs of the inputs mutated in the
    backward that overlap another input. aot_state's flat_args and fw_metadata
    are the wrapper's outputs.
    """
    fw_metadata = aot_state.fw_metadata
    bw_mutated = fw_metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw
    if not bw_mutated:
        return []
    tensors = {i: a for i, a in enumerate(aot_state.flat_args) if isinstance(a, Tensor)}
    indices = list(tensors)
    try:
        groups = _storage_overlap_partition(
            aot_state.aot_config, list(tensors.values())
        )
    except GuardOnDataDependentSymNode:
        # Unbacked sizes make the overlap undecidable; don't retrace.
        return []
    overlapping = {indices[j] for group in groups for j in group}
    result = [i for i in bw_mutated if i in overlapping]
    if not synthetic_base_wrapper.needs_post_compile:
        return result
    # The wrapper's outputs are its synthetic bases followed by its other inputs.
    num_bases = len(synthetic_base_wrapper.base_groups)
    if any(i < num_bases for i in result):
        raise AssertionError(f"synthetic bases mutated only in the backward: {result}")
    return [synthetic_base_wrapper.other_arg_indices[i - num_bases] for i in result]


def _bw_mutation_guard(
    aot_config: AOTConfig, flat_args: list[FxValue]
) -> tuple[StorageOverlapPartition | None, bool]:
    """
    The storage-overlap guard for a graph whose inputs are only mutated in the
    backward, and whether their overlap is decidable, which it isn't with
    unbacked sizes.
    """
    try:
        return storage_overlap_partition_guard(aot_config, flat_args), True
    except GuardOnDataDependentSymNode:
        return None, False


def _log_backward_mutation_aliasing(message: str) -> None:
    log.debug("Inputs mutated only in the backward: %s", message)
    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "aot_autograd_backward_mutation_aliasing",
            "encoding": "string",
        },
        payload_fn=lambda: message,
    )


def aot_stage1_graph_capture(
    aot_state: AOTState,
    orig_flat_fn: FlatFn,
) -> AOTGraphCapture:
    with dynamo_timed("aot_stage1_graph_capture", log_pt2_compile_event=True):
        # NB: flat_fn at this point coincides with the initial info from forward
        # metadata collection returning a list[Tensor].  We are now going to
        # augment the output to return a tuple[list[Tensor], list[AOTOutput]] and
        # then preserve this convention through the rest of the passes.

        # TODO: We could test for consistency with fw_metadata, but this is not a
        # big deal
        @simple_wraps(orig_flat_fn)
        def orig_flat_fn2(*args: FxValue) -> tuple[list[FxValue], list[AOTOutput]]:
            out = orig_flat_fn(*args)
            out_descs: list[AOTOutput] = type(out)(  # type: ignore[assignment]
                PlainAOTOutput(i)  # type: ignore[misc]
                for i in range(len(out))  # type: ignore[misc]
            )
            return out, out_descs

        aot_config = aot_state.aot_config
        orig_flat_args = aot_state.flat_args
        orig_flat_args_descs = aot_state.flat_args_descs
        orig_fw_metadata = aot_state.fw_metadata
        # The joint trace updates the metadata in place (static_input_indices for
        # effect tokens, the backward mutations it finds), so a retrace starts from
        # a copy taken before it.
        retrace_fw_metadata = copy.copy(orig_fw_metadata)
        retrace_fw_metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw = list(
            orig_fw_metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw
        )
        tracing_context = TracingContext.try_get()
        aot_guards: list[GuardEnvExpr] = (
            tracing_context.guards_context.aotautograd_guards
            if tracing_context is not None
            else []
        )
        num_aot_guards = len(aot_guards)

        def run_pre_compile(
            inputs_mutated_in_bw: list[int],
        ) -> tuple[list[CompilerWrapper], AOTSyntheticBaseWrapper, TraceFn]:
            synthetic_base_wrapper = AOTSyntheticBaseWrapper(
                trace_joint=aot_state.needs_autograd,
                inputs_mutated_in_bw=inputs_mutated_in_bw,
            )
            wrappers: list[CompilerWrapper] = [
                AOTDedupeWrapper(),
                synthetic_base_wrapper,
            ]
            (
                flat_fn,
                aot_state.flat_args,
                aot_state.flat_args_descs,
                aot_state.fw_metadata,
            ) = pre_compile(
                wrappers,
                orig_flat_fn2,
                aot_state.flat_args,
                aot_state.flat_args_descs,
                aot_config,
                fw_metadata=aot_state.fw_metadata,
            )
            if aot_config.disable_functionalization:
                # Effect tokens are introduced by FunctionalTensorMode.  The
                # disable_functionalization path intentionally traces without the
                # effect-token wrapper, so metadata-discovered tokens must not affect
                # graph signatures or forward/backward output partitioning.
                aot_state.fw_metadata.tokens = {}
                aot_state.fw_metadata.num_backward_tokens = 0

            # NB: This is currently only used for backwards, where fwd/bwd
            # deterministic TLS can be different
            aot_state.fw_metadata.deterministic = (
                torch.are_deterministic_algorithms_enabled()
            )
            return wrappers, synthetic_base_wrapper, flat_fn

        def trace(
            flat_fn: TraceFn, *, retrace: bool
        ) -> tuple[
            torch.fx.GraphModule,
            list[Any] | tuple[list[Any], list[Any]],
            list[AOTInput] | tuple[list[AOTInput], list[AOTInput]],
            SubclassMeta | None,
        ]:
            with maybe_skip_decompose(aot_config) as graph_capture_aot_config:
                # if config.selective_decompose, skip decomposition and apply selective_decompose
                # after we get the joint graph. See [Note: Selective Decomposition] for details.
                if aot_state.needs_autograd and not aot_config.pre_dispatch:
                    # FYI: this being moved to trigger in export is new, seems fine!
                    name = (
                        "aot_trace_joint_graph_retrace"
                        if retrace
                        else "aot_trace_joint_graph"
                    )
                    with dynamo_timed(name, log_pt2_compile_event=True):
                        return aot_dispatch_autograd_graph(
                            flat_fn,
                            aot_state.flat_args,
                            aot_state.flat_args_descs,
                            graph_capture_aot_config,
                            fw_metadata=aot_state.fw_metadata,
                        )
                with dynamo_timed("aot_trace_base_graph", log_pt2_compile_event=True):
                    return aot_dispatch_base_graph(
                        flat_fn,
                        aot_state.flat_args,
                        aot_state.flat_args_descs,
                        graph_capture_aot_config,
                        fw_metadata=aot_state.fw_metadata,
                    )

        use_partition_guard = _use_storage_overlap_partition_guard()
        # In-graph set_() and resize_() of inputs change the fake inputs' aliasing
        # when the joint trace applies them.
        storage_mutated = any(
            i.mutates_storage_metadata or i.mutation_inductor_storage_resize
            for i in orig_fw_metadata.input_info
        )
        # The storage-overlap guard for inputs mutated only in the backward;
        # merge_view_inputs guards forward mutations. It describes the fake inputs
        # before tracing, so with in-graph set_() or resize_() it is computed up
        # front, and otherwise only once the joint trace finds such a mutation.
        may_need_bw_guard = (
            use_partition_guard
            and aot_state.needs_autograd
            and not any(i.mutates_data for i in orig_fw_metadata.input_info)
        )
        bw_mutation_guard: StorageOverlapPartition | None = None
        overlap_decidable = True
        if may_need_bw_guard and storage_mutated:
            bw_mutation_guard, overlap_decidable = _bw_mutation_guard(
                aot_config, orig_flat_args
            )

        wrappers, synthetic_base_wrapper, flat_fn = run_pre_compile([])
        graph, updated_flat_args, updated_flat_args_descs, maybe_subclass_meta = trace(
            flat_fn, retrace=False
        )

        # Synthetic bases are decided before the joint trace, from forward-only
        # mutation info. If the joint trace finds an input mutated in the backward
        # that overlaps another input, retrace once treating it as mutated so its
        # aliases are regenerated from a synthetic base.
        # aot_export_joint_with_descriptors doesn't set is_export, so it can return
        # synthetic-base placeholders for these inputs, as it already can for
        # forward mutations.
        bw_mutated = aot_state.fw_metadata.indices_of_inputs_that_requires_grad_with_mutations_in_bw
        if bw_mutated:
            if may_need_bw_guard and not storage_mutated:
                bw_mutation_guard, overlap_decidable = _bw_mutation_guard(
                    aot_config, orig_flat_args
                )
            # Each of these turns the retrace off for the whole graph, as does an
            # undecidable overlap anywhere among its inputs.
            skip_reason = None
            if not use_partition_guard:
                skip_reason = "the storage overlap partition guard killswitch is off"
            elif aot_config.is_export:
                skip_reason = "export rejects synthetic bases"
            elif storage_mutated:
                skip_reason = "an input has an in-graph set_() or resize_()"
            elif maybe_subclass_meta is not None:
                skip_reason = "the graph has tensor-subclass inputs"
            elif not overlap_decidable:
                skip_reason = "unbacked sizes make the input overlap undecidable"
            if skip_reason is not None:
                _log_backward_mutation_aliasing(
                    f"not checking inputs {bw_mutated} for aliasing: {skip_reason}"
                )
            elif inputs_mutated_in_bw := _bw_mutated_inputs_overlapping_other_inputs(
                aot_state, synthetic_base_wrapper
            ):
                first_pass = (
                    wrappers,
                    synthetic_base_wrapper,
                    flat_fn,
                    aot_state.flat_args,
                    aot_state.flat_args_descs,
                    aot_state.fw_metadata,
                )
                num_bases = len(synthetic_base_wrapper.base_groups)
                num_first_pass_guards = len(aot_guards)
                aot_state.flat_args = orig_flat_args
                aot_state.flat_args_descs = orig_flat_args_descs
                aot_state.fw_metadata = retrace_fw_metadata
                wrappers, synthetic_base_wrapper, flat_fn = run_pre_compile(
                    inputs_mutated_in_bw
                )
                if len(synthetic_base_wrapper.base_groups) == num_bases:
                    # merge_view_inputs kept these inputs separate, so a retrace
                    # would trace the same graph.
                    del aot_guards[num_first_pass_guards:]
                    (
                        wrappers,
                        synthetic_base_wrapper,
                        flat_fn,
                        aot_state.flat_args,
                        aot_state.flat_args_descs,
                        aot_state.fw_metadata,
                    ) = first_pass
                    _log_backward_mutation_aliasing(
                        f"inputs {inputs_mutated_in_bw} overlap other inputs but can't "
                        "get a synthetic base, so they stay separate"
                    )
                else:
                    del aot_guards[num_aot_guards:num_first_pass_guards]
                    _log_backward_mutation_aliasing(
                        f"retracing with synthetic bases for inputs {inputs_mutated_in_bw}"
                    )
                    counters["aot_autograd"]["backward_mutation_retrace"] += 1
                    (
                        graph,
                        updated_flat_args,
                        updated_flat_args_descs,
                        maybe_subclass_meta,
                    ) = trace(flat_fn, retrace=True)
            if bw_mutation_guard is not None:
                aot_guards.append(bw_mutation_guard)

        if config.selective_decompose:
            from torch.fx.experimental.proxy_tensor import selective_decompose
            from torch.fx.passes.regional_inductor import _needs_inductor_compile

            graph = selective_decompose(
                graph,
                *updated_flat_args,
                decomposition=aot_config.decompositions,
                should_decompose=_needs_inductor_compile,
                trace_joint_graph=aot_state.needs_autograd
                and not aot_config.pre_dispatch,
            )

        return AOTGraphCapture(
            wrappers=wrappers,
            graph_module=graph,
            updated_flat_args=updated_flat_args,
            updated_flat_args_descs=updated_flat_args_descs,
            maybe_subclass_meta=maybe_subclass_meta,
        )


def aot_stage2_export(
    aot_state: AOTState, aot_graph_capture: AOTGraphCapture
) -> DispatchReturn:
    graph = aot_graph_capture.graph_module
    aot_config = aot_state.aot_config
    wrappers = aot_graph_capture.wrappers

    CompileEventLogger.try_add_pt2_compile("backend_compile", dispatch_mode="export")

    # NB: the wrappers that run in pre_compile for export are
    # either a no-op, because they're not needed, or will raise a runtime error,
    # since they don't support export.
    # We still run these wrappers to make sure that they're not needed pre compile,
    # but we technically don't need to run them post compile at all here.
    compiled_fn, aot_state.fw_metadata = post_compile(
        wrappers,
        graph,  # pyrefly: ignore [bad-argument-type]
        aot_config,
        runtime_metadata=aot_state.fw_metadata,
    )

    # Therefore, since no wrapperes run, we don't get back a callable - we get back the raw fx graph
    # (either a joint or an inference-only graph)
    if not isinstance(compiled_fn, torch.fx.GraphModule):
        raise AssertionError(
            f"expected compiled_fn to be GraphModule, got {type(compiled_fn)}"
        )
    return compiled_fn, aot_state.fw_metadata


def _apply_tensorify_python_scalars(module: torch.fx.GraphModule) -> None:
    """
    Util to apply tensorify_python_scalars.
    """
    # TODO(anijain2305) - Add tensorify_python_scalars to the HOP graph passes.
    fake_mode = detect_fake_mode()
    if fake_mode is not None and fake_mode.shape_env is not None:
        tensorify_python_scalars(module, fake_mode.shape_env, fake_mode)


def aot_stage2_compile(
    aot_state: AOTState,
    aot_graph_capture: AOTGraphCapture,
    # pyrefly: ignore [implicit-any]
    partition_fn: Callable,
    # pyrefly: ignore [implicit-any]
    fw_compiler: Callable,
    # pyrefly: ignore [implicit-any]
    bw_compiler: Callable | None = None,
    # pyrefly: ignore [implicit-any]
    inference_compiler: Callable | None = None,
) -> DispatchReturn:
    if bw_compiler is None:
        bw_compiler = fw_compiler
    if inference_compiler is None:
        inference_compiler = fw_compiler

    with (
        aggregate_runtime_wrapper_sources(),
        dynamo_timed("aot_stage2_compile", log_pt2_compile_event=True),
    ):
        if aot_state.needs_autograd and not aot_state.aot_config.pre_dispatch:
            return aot_stage2_autograd(
                aot_state,
                aot_graph_capture,
                partition_fn,
                fw_compiler,
                bw_compiler,
            )
        else:
            return aot_stage2_inference(
                aot_state,
                aot_graph_capture,
                partition_fn,
                inference_compiler,
            )


def _log_inference_graph(
    fw_module: torch.fx.GraphModule,
    aot_config: AOTConfig,
) -> str | None:
    """
    Log the inference graph to the structured logger.
    Return a str representation of the graph.
    """
    if aot_config.enable_log:
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "torch._functorch.config",
                "encoding": "string",
            },
            payload_fn=lambda: torch._functorch.config.get_serializable_config_copy(),
        )

    # Save the forward_graph_str right after aot_dispatch_base_graph,
    # to save in the cache
    aot_forward_graph_str = None
    if aot_config.cache_info is not None:
        aot_forward_graph_str = fw_module.print_readable(
            print_output=False,
            include_stride=True,
            include_device=True,
            fast_sympy_print=True,
            expanded_def=True,
        )

    return aot_forward_graph_str


def _aot_stage2b_inference_compile(
    fw_module: torch.fx.GraphModule,
    updated_flat_args: list[Any],
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    # pyrefly: ignore [implicit-any]
    inference_compiler: Callable,
    # pyrefly: ignore [implicit-any]
) -> tuple[Callable, ForwardOutputLayout]:
    _, compiled_fw, fw_out_layout = _aot_stage2b_compile_forward_or_inference(
        fw_module,
        updated_flat_args,  # type: ignore[arg-type]
        maybe_subclass_meta,
        fw_metadata,
        aot_config,
        inference_compiler,
        is_inference=True,
    )
    return compiled_fw, fw_out_layout


def aot_stage2_inference(
    aot_state: AOTState,
    aot_graph_capture: AOTGraphCapture,
    # pyrefly: ignore [implicit-any]
    partition_fn: Callable,
    # pyrefly: ignore [implicit-any]
    inference_compiler: Callable,
) -> DispatchReturn:
    """
    Handles functions that don't need autograd. Runs wrappers and compiles with
    the stage-2 inference compiler.
    """

    aot_config = aot_state.aot_config
    fw_metadata = aot_state.fw_metadata
    fw_module = aot_graph_capture.graph_module
    wrappers = aot_graph_capture.wrappers
    updated_flat_args = aot_graph_capture.updated_flat_args
    maybe_subclass_meta = aot_graph_capture.maybe_subclass_meta

    CompileEventLogger.try_add_pt2_compile("backend_compile", dispatch_mode="inference")
    aot_forward_graph_str = _log_inference_graph(fw_module, aot_config)

    if not isinstance(fw_module, GraphModule):
        raise AssertionError(
            f"expected fw_module to be GraphModule, got {type(fw_module)}"
        )
    _apply_tensorify_python_scalars(fw_module)

    # When trace_autograd_ops=True, the inference graph may contain fw/bw
    # invoke_subgraph pairs from traced torch.autograd.grad/backward calls.
    # Partition them before the remat pass so that remat duplicates the
    # already-partitioned fw subgraphs (which produce saved tensors for bw).
    fw_module = run_joint_graph_passes_on_hops(
        fw_module, None, aot_config, default_partition_fn=partition_fn
    )

    # Apply AC rematerialization after HOP partitioning. This must happen
    # after partitioning so remat duplicates the partitioned fw subgraphs
    # (not the original unpartitioned ones).
    if torch._functorch.config.remat_using_tags_for_fwd_loss_bwd_graph:
        from torch._functorch._activation_checkpointing.remat_using_tags_for_fwd_loss_bwd_graph_pass import (
            remat_using_tags_for_fwd_loss_bwd_graph,
        )

        fw_module = remat_using_tags_for_fwd_loss_bwd_graph(fw_module)

    if _has_invoke_subgraph_node(fw_module):
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "aot_inference_graph_after_hop_passes",
                "encoding": "string",
            },
            payload_fn=lambda: fw_module.print_readable(
                print_output=False,
                include_stride=True,
                include_device=True,
                expanded_def=True,
            ),
        )

    compiled_fw, fw_out_layout = _aot_stage2b_inference_compile(
        fw_module,
        updated_flat_args,  # type: ignore[arg-type]
        maybe_subclass_meta,
        fw_metadata,
        aot_config,
        inference_compiler,
    )

    entry = _cache_inference_info(
        aot_config,
        fw_metadata,
        maybe_subclass_meta,
        compiled_fw,
        aot_forward_graph_str,
        wrappers,
    )

    return _aot_stage2c_make_inference_function(
        aot_config,
        fw_metadata,
        compiled_fw,
        wrappers,
        entry,
        fw_out_layout=fw_out_layout,
    )


def _cache_inference_info(
    aot_config: AOTConfig,
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
    compiled_fw: Callable[..., Any],
    aot_forward_graph_str: str | None,
    wrappers: list[CompilerWrapper],
) -> GenericAOTAutogradResult[Any, Any] | None:
    make_runtime_safe(fw_metadata, maybe_subclass_meta)

    cache_info = aot_config.cache_info

    entry: GenericAOTAutogradResult[Any, Any] | None = None
    if cache_info is not None and _should_save_cache(compiled_fw):
        time_taken_ns = time.time_ns() - cache_info.start_time_ns
        guards_expr = AOTAutogradCache.generate_guards_expression(cache_info)
        entry = AOTAutogradCache.make_entry(
            compiled_fw_func=compiled_fw,  # type: ignore[arg-type]
            compiled_bw_func=None,
            aot_joint_graph_str=None,
            aot_forward_graph_str=aot_forward_graph_str,
            aot_backward_graph_str=None,
            runtime_metadata=fw_metadata,
            dispatch_wrappers=wrappers,
            maybe_subclass_meta=maybe_subclass_meta,
            num_fw_outs_saved_for_bw=None,
            indices_of_inps_to_detach=[],
            forward_time_taken_ns=time_taken_ns,
            backward_time_taken_ns=0,
            sanitized_aot_config=aot_config.to_cacheable(),
            guards_expr=guards_expr,
            backward_state_indices=None,
            num_symints_saved_for_bw=None,
            serialized_bw_module=None,
            min_cut_info_str=None,
        )
        AOTAutogradCache.save(
            cache_info.cache_key,
            entry,
            remote=should_use_remote_autograd_cache(),
        )

    return entry


def _aot_stage2c_make_inference_function(
    aot_config: AOTConfig,
    fw_metadata: ViewAndMutationMeta,
    compiled_fw: Callable[..., Any],
    wrappers: list[CompilerWrapper],
    entry: GenericAOTAutogradResult[Any, Any] | None,
    *,
    fw_out_layout: ForwardOutputLayout | None = None,
) -> DispatchReturn:
    return apply_outer_post_compile_wrappers(
        compiled_fw,
        wrappers,
        aot_config,
        fw_metadata=fw_metadata,
        serializable_entry=entry,
        fw_out_layout=fw_out_layout,
    )


def collect_fw_donated_buffer_idxs(
    fw_ins: list[Tensor | None],
    user_fw_outs: list[Tensor | None],
    bw_outs: list[Tensor | None],
    saved_tensors: list[Tensor | None],
) -> list[int]:
    """
    Checks if the saved tensors are donated buffers, which means a saved tensor is not
    an alias of any tensors in fw_ins, user_fw_outs, and bw_outs.
    """

    storage_refs = set()

    for t in itertools.chain(fw_ins, user_fw_outs, bw_outs):
        # Only access storage if a tensor has storage (not sparse)
        if t is not None and is_fake_tensor(t) and not is_sparse_any(t):
            storage_refs.add(StorageWeakRef(t.untyped_storage()))

    num_saved_tensor = len(saved_tensors)
    donated_buffer_idxs = []
    for i in range(num_saved_tensor):
        t = saved_tensors[i]
        if (
            t is not None
            and is_fake_tensor(t)
            and not is_sparse_any(t)
            and StorageWeakRef(t.untyped_storage()) not in storage_refs
        ):
            donated_buffer_idxs.append(i)

    return donated_buffer_idxs


def collect_bw_donated_buffer_idxs(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None = None,
    saved_counts: tuple[int, int, int, int] | None = None,
) -> list[int]:
    """
    Collects backward donated buffer indexes from fw_module and bw_module.
    """

    # [Note: Metadata mutation in proxy tracing]
    # node.meta["val"] is a snapshot of the tensor value when tracing a graph,
    # instead of the final state after the graph has run. node.meta["val"] is
    # not updated even if later there is a metadata mutation op.
    # See: https://github.com/pytorch/pytorch/pull/141308#issuecomment-2495798947
    #
    # Currently, metadata mutation op happens only for sacrificial parameter
    # specifically the `set_` op. This motivates banning metadata mutation from
    # proxy tracing.
    #
    # Since node.meta["val"] is used to detect donated buffer, we return an empty
    # list if there exists metadata mutation op.
    if contain_metadata_mutation_ops(fw_module) or contain_metadata_mutation_ops(
        bw_module
    ):
        return []

    fw_ins = fw_module.graph.find_nodes(op="placeholder")
    bw_outs = next(reversed(bw_module.graph.find_nodes(op="output"))).args[0]
    fw_outs = next(reversed(fw_module.graph.find_nodes(op="output"))).args[0]

    fw_ins = [
        n.meta["val"] if (hasattr(n, "meta") and "val" in n.meta) else None
        for n in fw_ins
    ]
    fw_outs = [
        n.meta["val"] if (hasattr(n, "meta") and "val" in n.meta) else None
        for n in fw_outs
    ]
    bw_outs = [
        n.meta["val"] if (hasattr(n, "meta") and "val" in n.meta) else None
        for n in bw_outs
    ]

    fw_layout = compiled_fw_out_layout(
        fw_metadata,
        maybe_subclass_meta,
        include_saved=True,
        saved_counts=saved_counts,
    )
    bw_layout = compiled_bw_in_layout(
        fw_metadata,
        maybe_subclass_meta,
        saved_counts=saved_counts,
    )
    fw_saved_tensors = fw_layout.saved_tensors()
    saved_tensors = list(fw_layout.extract(fw_saved_tensors, fw_outs))
    user_fw_outs = fw_outs[: fw_saved_tensors.start]

    fw_donated_buffer = collect_fw_donated_buffer_idxs(
        fw_ins,
        user_fw_outs,
        bw_outs,
        saved_tensors,
    )

    bw_saved_tensors = bw_layout.saved_tensors()
    return [bw_saved_tensors.index(i) for i in fw_donated_buffer]


@dataclasses.dataclass
class InvokeSubgraphHopGraphs:
    """
    A data structure to hold all the information needed to partition the
    `joint_hop_gm` and joint graph and the restitch the `new_fw_hop_gm` and
    `new_bw_hop_gm` into the bigger `joint_gm`.
    """

    # To avoid re-partitioning subgraphs
    partitioning_done: bool = False
    old_num_fw_outputs: int | None = None
    old_num_fw_inputs: int | None = None

    new_fw_hop_gm: torch.fx.GraphModule | None = None
    new_bw_hop_gm: torch.fx.GraphModule | None = None
    new_num_sym_nodes: int | None = None
    new_num_saved_nodes: int | None = None


def prepare_for_partitioner(
    mod: torch.fx.GraphModule, num_primals: int, num_fw_outputs: int
) -> torch.fx.GraphModule:
    # min-cut partitioner requires the placeholders to have primals and
    # tangents string in the node.name. The signature of the joint graph is
    # (*primals, *tangents)

    # We also have to update the output signature which is right now
    # (*grads, *fw_outs) and we have to change to (*fw_outs, *grads) for the
    # partitioner to work.
    new_graph = torch.fx.Graph()
    env = {}

    primals_counter = itertools.count(0)
    tangents_counter = itertools.count(0)

    for idx, node in enumerate(mod.graph.nodes):
        if node.op == "placeholder":
            if idx < num_primals:
                env[node] = new_graph.placeholder(f"primals_{next(primals_counter)}")
            else:
                env[node] = new_graph.placeholder(f"tangents_{next(tangents_counter)}")
            env[node].meta = copy.copy(node.meta)
        elif node.op == "output":
            # Reverse the (*grads, *fw_outs) to (*fw_outs, *grads)
            # The reason for having the reversed signature in the first
            # place is to simplify step 3.
            old_outputs = node.args[0]
            new_outputs = (
                *old_outputs[-num_fw_outputs:],
                *old_outputs[:-num_fw_outputs],
            )
            new_outputs = [env[n] if n else None for n in new_outputs]
            new_graph.output(tuple(new_outputs))
        else:
            env[node] = new_graph.node_copy(node, lambda n: env[n])
            env[node].meta = copy.copy(node.meta)

    new_graph.lint()

    out = torch.fx.GraphModule(mod, new_graph)
    return out


def _get_partition_fn(
    fw_hop_node: torch.fx.Node,
    aot_config: AOTConfig,
    default_partition_fn: Callable[
        ..., tuple[torch.fx.GraphModule, torch.fx.GraphModule]
    ]
    | None,
) -> tuple[bool, Callable[..., tuple[torch.fx.GraphModule, torch.fx.GraphModule]]]:
    """
    Return either `default_partition_fn` or a HOP specific partition function.

    If a HOP specific partition function is returned, used_hop_custom_partition is True.

    See Note [InvokeSubgraphHOP Partitioner]
    """
    used_hop_custom_partition = False

    # Check for HOP-specific partition function first. This is needed because
    # run_joint_graph_passes_on_hops can be called without an outer stage-2
    # partition function (e.g., in aot_stage1_graph_capture before the remat
    # pass).
    if (
        fw_hop_node.target == torch._higher_order_ops.invoke_subgraph
        and "custom" in fw_hop_node.meta
        and "nested_region_config" in fw_hop_node.meta["custom"]
    ):
        hop_partition_fn = fw_hop_node.meta["custom"][
            "nested_region_config"
        ].partitioner
        if hop_partition_fn is not None:
            if callable(hop_partition_fn):
                raw_partitioner = hop_partition_fn
            elif not isinstance(hop_partition_fn, str):
                raise AssertionError(
                    f"expected hop_partition_fn to be str, got {type(hop_partition_fn)}"
                )
            else:
                match hop_partition_fn:
                    case "default_partition":
                        raw_partitioner = (
                            torch._functorch.partitioners.default_partition
                        )
                    case "min_cut_rematerialization_partition":
                        raw_partitioner = torch._functorch.partitioners.min_cut_rematerialization_partition
                    case _:
                        raise ValueError(
                            f"Unknown HOP partitioner config: {hop_partition_fn}"
                        )

            # Route through Inductor's `partition_fn` so joint-graph passes
            # (e.g. scatter_upon_const_tensor) run on the HOP subgraph before
            # the user-selected raw partitioner.
            from torch._inductor.compile_fx import (
                partition_fn as _inductor_partition_fn,
            )

            return True, functools.partial(
                _inductor_partition_fn, partitioner_fn_override=raw_partitioner
            )

    # Fall back to the parent partitioner from aot_config. When the outer
    # compile is Inductor this is already `compile_fx.partition_fn` so
    # joint-graph passes run there too.
    if default_partition_fn is None:
        raise AssertionError("default_partition_fn must not be None")
    return used_hop_custom_partition, default_partition_fn


def _has_invoke_subgraph_node(gm: torch.fx.GraphModule):
    from torch._higher_order_ops import invoke_subgraph

    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target is invoke_subgraph:
            return True
    return False


def run_joint_graph_passes_on_hops(
    joint_gm: torch.fx.GraphModule,
    joint_inputs: Any,
    aot_config: AOTConfig,
    *,
    default_partition_fn: Callable[
        ..., tuple[torch.fx.GraphModule, torch.fx.GraphModule]
    ]
    | None = None,
) -> torch.fx.GraphModule:
    """
    This pass runs the joint graph passes on the HOP graph. In torch.compile, we
    typically have many passes which work on the joint graph and then end with a
    partitioner.


    The partitioner part is quite mechanical to handle. HOP have their own
    forward and backward graph. The process can be broken into following steps

    1) Get a `joint_hop_gm` from the `fw_hop_gm` and `bw_hop_gm`
    2) Run joint graph passes on the `joint_hop_gm` to get `new_fw_hop_gm` and `new_bw_hop_gm`
    3) Stitch the `new_fw_hop_gm` and `new_bw_hop_gm` back into the `joint_gm`.

    The terminology used in the code is
    `joint_graph/joint_gm` : Refers to the main graph. This may contain many HOPs which have their own `hop_graph`
    `fw_hop_graph/fw_hop_gm` : Refers to the forward graph associated with a HOP.
    `bw_hop_graph/bw_hop_gm` : Refers to the backward graph associated with a HOP.
    `joint_hop_graph/joint_hop_gm` : Refers to the subgraph associated with the HOP like invoke_subgraph.
    `new_fw_hop_graph/new_fw_hop_gm` : Refers to the forward graph after partitioning is applied to `joint_hop_gm`.
    `new_bw_hop_graph/new_bw_hop_gm` : Refers to the backward graph after partitioning is applied to `joint_hop_gm`.

    NB: This pass works for invoke_subgraph today because we took extra care in
    the Autograd.Dispatch key of invoke_subgraph to vastly simplify Step 1.

    NB: This pass only matches **top-level** invoke_subgraph HOP nodes in
    `joint_gm`. It does not recurse into subgraph modules, so when one
    `nested_compile_region` is invoked from inside another, the inner
    invoke_subgraph HOPs live inside the outer's subgraph module and are not
    paired here. Top-level HOPs are still paired correctly via `call_id`;
    recursive partitioning of nested regions is left to downstream passes.
    """
    from torch._higher_order_ops import invoke_subgraph
    from torch._higher_order_ops.invoke_subgraph import (
        get_backward_nested_region_config,
    )

    def num_outputs(mod: torch.fx.GraphModule) -> int:
        return len(mod.graph.find_nodes(op="output")[0].args[0])

    def num_inputs(mod: torch.fx.GraphModule) -> int:
        return len(mod.graph.find_nodes(op="placeholder"))

    new_hop_graphs: dict[str, InvokeSubgraphHopGraphs] = defaultdict(
        lambda: InvokeSubgraphHopGraphs()
    )

    # Step 1 - Get a `joint_hop_gm` from the `fw_hop_gm` and `bw_hop_gm` This is
    # easy to do for `invoke_subgraph` HOP. During the Autograd dispatch key
    # tracing, we have put the joint_hop_graph in the backward hop graph itself.
    # So to recover the joint_hop_gm, we just have to look at the backward
    # HOP graphs.
    # So we will merge step 1 and step 2 in this next section

    # Save the fw and bwd hop nodes. We will later in-place modify the graph
    # using these nodes.
    # pyrefly: ignore [implicit-any]
    fw_hop_nodes = []
    # pyrefly: ignore [implicit-any]
    bw_hop_nodes = []
    for node in joint_gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target is invoke_subgraph
            and isinstance(node.args[1], str)
        ):
            if node.args[1].startswith("fw"):
                fw_hop_nodes.append(node)
            elif node.args[1].startswith("bw"):
                bw_hop_nodes.append(node)

    if not bw_hop_nodes:
        return joint_gm

    # The fw and bw HOP counts are not necessarily equal. A fw HOP can have no
    # corresponding bw HOP when autograd never runs backward through that call
    # — e.g. the user does `x_d = x.detach().requires_grad_()` between two
    # regions, or some outputs are not used in the loss. Likewise, multiple fw
    # calls in the same compile region can share a single bw if autograd dedups
    # or DCEs intermediate bws.
    #
    # Pair fw and bw HOPs by `call_id` — a per-call counter stamped by
    # InvokeSubgraphAutogradOp's fw/bw on each FX node. This is unambiguous
    # regardless of how autograd dispatched the backward (single outer
    # `.backward()`, per-iter `.backward()` in a loop, interleaved regions).
    fws_by_call_id: dict[int, torch.fx.Node] = {}
    for fw in fw_hop_nodes:
        cid = fw.meta.get("custom", {}).get("call_id")
        if cid is None:
            continue
        if cid in fws_by_call_id:
            raise AssertionError(
                f"duplicate call_id={cid} on fw HOPs "
                f"{fws_by_call_id[cid].name!r} and {fw.name!r}"
            )
        fws_by_call_id[cid] = fw

    bw_to_fw_hop_node: dict[torch.fx.Node, torch.fx.Node] = {}
    paired_fws: set[torch.fx.Node] = set()
    for bw in bw_hop_nodes:
        cid = bw.meta.get("custom", {}).get("call_id")
        if cid is None:
            raise AssertionError(
                f"bw HOP {bw.args[1]!r} has no call_id in meta['custom']"
            )
        fw = fws_by_call_id.get(cid)
        if fw is None:
            raise AssertionError(
                f"could not find matching fw HOP for bw {bw.args[1]!r} "
                f"with call_id={cid} (fw call_ids: {sorted(fws_by_call_id)})"
            )
        bw_to_fw_hop_node[bw] = fw
        paired_fws.add(fw)

    # Extra fws share a compile region with a paired bw but have no bw of
    # their own (autograd may dedup or DCE the bw). They still must be
    # rewritten to call the new partitioned fw subgraph, otherwise the output
    # signatures diverge from the rewritten paired fws. Key by the bw
    # identifier so the key matches `new_hop_graphs`.
    fw_args_to_bw_identifier: dict[str, str] = {}
    for bw, fw in bw_to_fw_hop_node.items():
        fw_arg = fw.args[1]
        bw_arg = bw.args[1]
        if not (isinstance(fw_arg, str) and isinstance(bw_arg, str)):
            raise AssertionError(
                f"expected fw/bw invoke_subgraph HOP args[1] to be str identifiers, "
                f"got fw={type(fw_arg)}, bw={type(bw_arg)}"
            )
        fw_args_to_bw_identifier.setdefault(fw_arg, bw_arg.removeprefix("bw"))
    extra_fws_by_id: dict[str, list[torch.fx.Node]] = defaultdict(list)
    for fw in fw_hop_nodes:
        if fw in paired_fws:
            continue
        bw_ident_key = fw_args_to_bw_identifier.get(fw.args[1])
        if bw_ident_key is None:
            continue
        extra_fws_by_id[bw_ident_key].append(fw)

    for node in bw_hop_nodes:
        identifier = node.args[1].removeprefix("bw")

        # If partitioning already done for this identifier, skip. This saves
        # redundant joint graph passes for same subgraphs.
        if new_hop_graphs[identifier].partitioning_done:
            continue

        # Collect some information from the forward hop graph
        fw_hop_node = bw_to_fw_hop_node[node]
        fw_subgraph_attr = fw_hop_node.args[0]
        if not isinstance(fw_subgraph_attr, torch.fx.Node):
            raise AssertionError(
                f"expected fw invoke_subgraph HOP args[0] to be torch.fx.Node, "
                f"got {type(fw_subgraph_attr)}"
            )
        fw_subgraph_attr_target = fw_subgraph_attr.target
        if not isinstance(fw_subgraph_attr_target, str):
            raise AssertionError(
                f"expected fw invoke_subgraph HOP args[0].target to be str, "
                f"got {type(fw_subgraph_attr_target)}"
            )
        fw_hop_gm = getattr(joint_gm, fw_subgraph_attr_target)
        if not isinstance(fw_hop_gm, torch.fx.GraphModule):
            raise AssertionError(
                f"expected fw_hop_gm to be GraphModule, got {type(fw_hop_gm)}"
            )
        num_fw_inputs = num_inputs(fw_hop_gm)
        num_fw_outputs = num_outputs(fw_hop_gm)
        new_hop_graphs[identifier].old_num_fw_inputs = num_fw_inputs
        new_hop_graphs[identifier].old_num_fw_outputs = num_fw_outputs

        # Step 1) - Get the `joint_hop_gm`. As mentioned earlier, the
        # backward graph is the joint graph.
        joint_hop_gm = getattr(joint_gm, node.args[0].target)
        if not isinstance(joint_hop_gm, torch.fx.GraphModule):
            raise AssertionError(
                f"expected joint_hop_gm to be GraphModule, got {type(joint_hop_gm)}"
            )

        # Prepare the graph for the partitioner
        joint_hop_gm = prepare_for_partitioner(
            joint_hop_gm, num_fw_inputs, num_fw_outputs
        )

        # TODO: invoke_subgraph should track which of its inputs static indices
        # so it can propagate them to the partitioner (and use in cudagraphs)
        static_lifetime_input_indices: list[int] = []

        used_hop_custom_partition, partition_fn = _get_partition_fn(
            fw_hop_node, aot_config, default_partition_fn
        )

        # Step 2) and 3) - Run joint graph passes and partitioner
        try:
            new_fw_hop_gm, new_bw_hop_gm = partition_fn(
                joint_hop_gm,
                [],
                num_fwd_outputs=num_fw_outputs,
                static_lifetime_input_indices=static_lifetime_input_indices,
            )
        except Exception as e:
            if used_hop_custom_partition:
                raise RuntimeError(
                    f"Error in custom partition function for invoke_subgraph node {fw_hop_node.name}: {e}"
                ) from e
            else:
                raise

        # Save the new forward and backward graph modules
        new_hop_graphs[identifier].new_fw_hop_gm = new_fw_hop_gm
        new_hop_graphs[identifier].new_bw_hop_gm = new_bw_hop_gm

        # Save the number of symints and saved tensors
        new_fw_out_nodes = new_fw_hop_gm.graph.find_nodes(op="output")[0].args[0]
        extra_outputs = new_fw_out_nodes[num_fw_outputs:]
        symint_outputs = [n for n in extra_outputs if is_sym_node(n)]

        new_hop_graphs[identifier].new_num_sym_nodes = len(symint_outputs)
        new_hop_graphs[identifier].new_num_saved_nodes = len(extra_outputs) - len(
            symint_outputs
        )

        new_hop_graphs[identifier].partitioning_done = True

    # Step 3) Restitch the new fw and bw graphs back into the main graph.
    #
    # This is a very mechanical process. There are a quite a few pieces that we
    # need to connect together to make it work. Lets try to understand the
    # problem statement first.
    #
    # For the forward graph, the signature of the old_fw_hop_gm is
    #   inputs - (*primals)
    #   outputs - (*fw_outs)
    # Now the signature of the new_fw_hop_gm is
    #   inputs - (*primals)     -- This is same
    #   outputs - (*fw_outs, *saved_tensors)    - This is different
    # At a high level, this is an easy transformation, in the new graph we just
    # have to replace the old_fw_hop_gm with the new_fw_hop_gm. Everything else
    # falls into place, because the input signature (i.e. args) is same. And
    # even though output signature is different, fw_outs are still at the same
    # indexes as before. So the forward of the `joint_gm` works nicely.
    #
    # Now, lets look at the backward hop graph. Old signature
    #   inputs - (*primals, *tangents)
    #   outputs - (*grad_outs, *fw_outs)
    # New signature
    #   inputs - (*saved_tensors, *tangents) -- Different
    #   outputs - (*grad_outs)  -- Different
    # Here both input and output signature change. The output signature handling
    # is quite easy because the grads_out are sitting at the right place, so we
    # don't have to do anything.
    #
    # For the input signature, we have to collect the saved tensors from the
    # corresponding forward graph output. We collect all saved_tensors when we
    # see the forward graph, and save it into a map and then later use it during
    # the backward.

    # The stack of fw_nodes for invoke_subgraph HOP. There is an implicit
    # assumption about the graph structure, i.e., if we have hop1, hop2, hop3,
    # ... in the forward part of the joint graph, we will have .., hop3, hop2,
    # hop1 order for the backward. This structure allows us to just use a stack
    # to collect all the information that we need to pass from the forward hop
    # node to the corresponding backward node.

    already_added_new_hop_mods = set()

    def add_new_hop_gm(new_subgraph_mod: torch.fx.GraphModule, name: str) -> str:
        new_subgraph_attr_name = f"partitioned_{name}"
        if new_subgraph_attr_name in already_added_new_hop_mods:
            return new_subgraph_attr_name

        joint_gm.register_module(new_subgraph_attr_name, new_subgraph_mod)
        already_added_new_hop_mods.add(new_subgraph_attr_name)
        return new_subgraph_attr_name

    def propagate_meta_info(
        new_hop_gm: torch.fx.GraphModule,
        new_call_function_node: torch.fx.Node,
        old_call_function_node: torch.fx.Node,
    ) -> None:
        # Copy all the fields from the old call_function node. And then override
        # the `val` meta field with the outputs of new_hop_gm.
        new_call_function_node.meta = copy.copy(old_call_function_node.meta)

        output = new_hop_gm.graph.find_nodes(op="output")[0]
        out_example_vals = [n.meta["val"] if n else None for n in output.args[0]]
        new_call_function_node.meta["val"] = tuple(out_example_vals)

    for bw_node in reversed(bw_hop_nodes):
        identifier = bw_node.args[1].removeprefix("bw")

        # Make changes to the corresponding fw and bw node pair simultaneously.
        # The removes the need of any bookkeeping.

        # Fw node changes
        # Insert the new_fw_hop_gm. This is straightforward. Get the
        # new_fw_hop_gm, insert the hop_gm as a get_attr fw_node, and then
        # add a call_function fw_node. Additionally, also use getitem
        # call_functions to collect the saved_tensor nodes

        fw_node = bw_to_fw_hop_node[bw_node]
        new_fw_hop_gm = new_hop_graphs[identifier].new_fw_hop_gm
        if new_fw_hop_gm is None:
            raise AssertionError(
                f"new_fw_hop_gm for identifier {identifier} must not be None"
            )

        old_num_fw_outputs = new_hop_graphs[identifier].old_num_fw_outputs
        new_num_sym_nodes = new_hop_graphs[identifier].new_num_sym_nodes
        new_num_saved_nodes = new_hop_graphs[identifier].new_num_saved_nodes
        if old_num_fw_outputs is None:
            raise AssertionError(
                f"old_num_fw_outputs for identifier {identifier} must not be None"
            )
        if new_num_sym_nodes is None:
            raise AssertionError(
                f"new_num_sym_nodes for identifier {identifier} must not be None"
            )
        if new_num_saved_nodes is None:
            raise AssertionError(
                f"new_num_saved_nodes for identifier {identifier} must not be None"
            )
        total_outputs = old_num_fw_outputs + new_num_saved_nodes + new_num_sym_nodes

        extra_fw_outputs = []

        # Insert the new_fw_hop_gm into the joint_gm
        fw_subgraph_attr = fw_node.args[0]
        if not isinstance(fw_subgraph_attr, torch.fx.Node):
            raise AssertionError(
                f"expected fw invoke_subgraph HOP args[0] to be torch.fx.Node, "
                f"got {type(fw_subgraph_attr)}"
            )
        with joint_gm.graph.inserting_after(fw_node):
            new_fw_mod_attr_name = add_new_hop_gm(new_fw_hop_gm, f"fw{identifier}")
            new_fw_mod_attr = joint_gm.graph.get_attr(new_fw_mod_attr_name)
            new_fw_mod_attr.meta = copy.copy(fw_subgraph_attr.meta)

        # new_hop_fw_gm output signature is (*fw_outs, *saved_tensors)
        with joint_gm.graph.inserting_after(new_fw_mod_attr):
            new_fw_node = joint_gm.graph.call_function(
                the_function=invoke_subgraph,
                args=(
                    new_fw_mod_attr,
                    new_fw_mod_attr_name,
                    *fw_node.args[2:],
                ),
            )
            propagate_meta_info(new_fw_hop_gm, new_fw_node, fw_node)

        # old_num_fw_outputs = (*fw_outs)
        # new_num_fw_outputs = (*fw_outs, *saved_tensors, *sym_nodes)
        with joint_gm.graph.inserting_after(new_fw_node):
            for fw_out_idx in range(old_num_fw_outputs, total_outputs):
                saved_tensor_node = joint_gm.graph.call_function(
                    the_function=operator.getitem, args=(new_fw_node, fw_out_idx)
                )
                saved_tensor_node.meta = copy.copy(new_fw_node.meta)
                saved_tensor_node.meta["val"] = new_fw_node.meta["val"][fw_out_idx]
                extra_fw_outputs.append(saved_tensor_node)

        fw_node.replace_all_uses_with(new_fw_node)
        joint_gm.graph.erase_node(fw_node)

        # Bw node changes
        # Prepare the operands for the bwd graph
        # Old bw graph signature : (*primals, *tangents)
        # New signature will be : (*sym_nodes, *saved_tensors, *tangents)
        # We have already collected the saved_tensors in the forward hop processing.

        # extra_fw_outputs are in the order (*saved_nodes, *sym_nodes).
        # Partitioner has this quirk where the backward wants sym_nodes
        # first. So extract the sym and saved nodes.

        new_bw_hop_gm = new_hop_graphs[identifier].new_bw_hop_gm
        if new_bw_hop_gm is None:
            raise AssertionError(
                f"new_bw_hop_gm for identifier {identifier} must not be None"
            )

        saved_tensor_nodes = extra_fw_outputs[:new_num_saved_nodes]
        sym_nodes = extra_fw_outputs[new_num_saved_nodes:]

        num_primals = new_hop_graphs[identifier].old_num_fw_inputs
        if num_primals is None:
            raise AssertionError(
                f"num_primals for identifier {identifier} must not be None"
            )
        tangents = list(bw_node.args[2 + num_primals :])
        operands = sym_nodes + saved_tensor_nodes + tangents

        # Insert the new_bw_hop_gm into the joint_gm
        with joint_gm.graph.inserting_after(bw_node):
            new_bw_mod_attr_name = add_new_hop_gm(new_bw_hop_gm, bw_node.args[1])
            new_bw_mod_attr = joint_gm.graph.get_attr(new_bw_mod_attr_name)
            new_bw_mod_attr.meta = copy.copy(bw_node.args[0].meta)

        with joint_gm.graph.inserting_after(new_bw_mod_attr):
            new_bw_node = joint_gm.graph.call_function(
                the_function=invoke_subgraph,
                args=(
                    new_bw_mod_attr,
                    new_bw_mod_attr_name,
                    *operands,
                ),
            )
            propagate_meta_info(new_bw_hop_gm, new_bw_node, bw_node)
            # Since the partitioner is run after the graph passes, we have lost
            # the eager information and cannot faithfully extract the eager
            # inputs for the new partitioned backward graph. For the forward
            # graph, it was fine because the input signature remains same.
            new_bw_node.meta.pop("eager_input_vals", None)

            # When the region sets backward-specific inductor config, compile the
            # partitioned backward under it; the forward keeps its own config.
            fw_region_config = fw_node.meta.get("custom", {}).get(
                "nested_region_config"
            )
            # get_backward_nested_region_config returns fw_config unchanged when
            # the region has no distinct backward config, so identity tells us
            # whether to stamp.
            bw_region_config = get_backward_nested_region_config(fw_region_config)
            if bw_region_config is not fw_region_config:
                # Re-stamp on the fresh backward node's meta["custom"] (the source
                # of truth: unlike a GraphModule's meta it survives FX transforms).
                # Lowering picks it up via the subgraph-module mirror (_propagate_*)
                # or the ir.py node fallback.
                new_bw_node.meta["custom"] = {
                    **new_bw_node.meta.get("custom", {}),
                    "nested_region_config": bw_region_config,
                }

        bw_node.replace_all_uses_with(new_bw_node)
        joint_gm.graph.erase_node(bw_node)

    # Rewrite extra (unpaired) fws to call the new partitioned fw subgraph.
    # Their additional saved-tensor outputs become dead and are pruned by
    # eliminate_dead_code.
    for identifier, extras in extra_fws_by_id.items():
        if not new_hop_graphs[identifier].partitioning_done:
            continue
        new_fw_hop_gm = new_hop_graphs[identifier].new_fw_hop_gm
        if new_fw_hop_gm is None:
            continue
        for fw_node in extras:
            fw_subgraph_attr = fw_node.args[0]
            if not isinstance(fw_subgraph_attr, torch.fx.Node):
                raise AssertionError(
                    f"expected fw invoke_subgraph HOP args[0] to be torch.fx.Node, "
                    f"got {type(fw_subgraph_attr)}"
                )
            with joint_gm.graph.inserting_after(fw_node):
                new_attr_name = add_new_hop_gm(new_fw_hop_gm, f"fw{identifier}")
                new_attr = joint_gm.graph.get_attr(new_attr_name)
                new_attr.meta = copy.copy(fw_subgraph_attr.meta)
            with joint_gm.graph.inserting_after(new_attr):
                new_fw_node = joint_gm.graph.call_function(
                    the_function=invoke_subgraph,
                    args=(new_attr, new_attr_name, *fw_node.args[2:]),
                )
                propagate_meta_info(new_fw_hop_gm, new_fw_node, fw_node)
            fw_node.replace_all_uses_with(new_fw_node)
            joint_gm.graph.erase_node(fw_node)

    joint_gm.graph.eliminate_dead_code()
    joint_gm.graph.lint()
    joint_gm.recompile()
    return joint_gm


def maybe_log_graph(
    gm: torch.fx.GraphModule,
    graph_name: str,
    aot_config: AOTConfig,
    structured_log_prefix_fn: Callable[[], str],
    out_structured_logs: list[str] | None = None,
) -> None:
    if not aot_config.enable_log:
        return
    aot_graphs_log.debug(
        "%s",
        lazy_format_graph_code(
            f"{graph_name}",
            gm,
            aot_config.aot_id,
            include_stride=True,
            include_device=True,
            colored=True,
        ),
    )

    def gm_str_fn() -> str:
        return gm.print_readable(
            print_output=False,
            include_stride=True,
            include_device=True,
            expanded_def=True,
        )

    if out_structured_logs is not None:
        out_structured_logs.append(f"{structured_log_prefix_fn()}:{gm_str_fn()}")
    else:
        trace_structured(
            f"{structured_log_prefix_fn()}",
            payload_fn=lambda: gm_str_fn(),
        )


def create_wrap_fn(
    fn: Callable[..., Any], args: tuple[Any, ...]
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    from torch.fx.experimental.proxy_tensor import maybe_enable_thunkify

    from .functional_utils import from_fun, has_data_mutation, to_fun

    def assert_no_mutation(t: Any) -> None:
        if has_data_mutation(t):
            raise AssertionError(
                "Saved tensors hooks with inputs mutations are not allowed"
            )

    @simple_wraps(fn)
    def _wrapper(*args: Any) -> Any:
        with maybe_enable_thunkify():
            disable_above = torch._C._ExcludeDispatchKeyGuard(
                torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
            )

            with disable_above:
                f_args = pytree.tree_map(to_fun, args)
                f_outs = fn(*f_args)
                pytree.tree_map(assert_no_mutation, f_args)
                return pytree.tree_map(from_fun, f_outs)

    return _wrapper, args


def prepare_hook_gm(
    aot_config: AOTConfig, fn: Callable[..., Any], args: tuple[Any, ...]
) -> torch.fx.GraphModule:
    from torch._functorch._aot_autograd.graph_capture import _create_graph

    fn, args = create_wrap_fn(fn, args)
    gm = _create_graph(fn, args, aot_config=aot_config)  # type: ignore[arg-type]
    return gm


def _materialize_fx_output_containers(x: Any) -> Any:
    # FX stores an output node's container args as immutable_list /
    # immutable_dict. The pack hook's return value is handed to the unpack hook
    # trace (`prepare_hook_gm(unpack_hook_gm, (pack_out_val,))`), and
    # `create_wrap_fn` tree_maps it, which preserves those immutable types.
    # Unpack hooks that check `type(c) is list` / `type(c) is dict` rather than
    # isinstance would therefore see a different container than in eager, so
    # normalize back to the plain runtime types.
    #
    # Note this only recovers `list` / `dict`, not other subclasses: FX's
    # create_arg already collapses e.g. an OrderedDict pack output to
    # immutable_dict, so that distinction is gone before we get here.
    if type(x) in (immutable_list, list):
        return [_materialize_fx_output_containers(v) for v in x]
    if type(x) in (immutable_dict, dict):
        return {k: _materialize_fx_output_containers(v) for k, v in x.items()}
    if type(x) is tuple:
        return tuple(_materialize_fx_output_containers(v) for v in x)
    return x


def _storage_refs(n: torch.fx.node.Argument) -> set[StorageWeakRef]:
    if not isinstance(n, torch.fx.Node):
        return set()
    return {
        StorageWeakRef(t.untyped_storage())
        for t in pytree.tree_leaves(n.meta.get("val"))
        if is_fake_tensor(t) and not is_sparse_any(t)
    }


def _pack_insert_points(
    fw_g: torch.fx.Graph,
    hooked: set[torch.fx.Node],
    num_user_outs: int,
) -> dict[torch.fx.Node, torch.fx.Node | None]:
    """Maps each hooked saved tensor to the node its pack hook goes right after:
    the last forward use of its storage, or None (right before the output node)
    when the caller owns that storage."""
    # The caller owns the storage of forward inputs, user outputs and saved
    # tensors without a hook, so packing a tensor that shares it frees nothing.
    pinned: set[StorageWeakRef] = set()
    for i, out in enumerate(fw_g.output_node().args[0]):  # type: ignore[arg-type]
        if i < num_user_outs or out not in hooked:
            pinned |= _storage_refs(out)
    order: dict[torch.fx.Node, int] = {}
    # The last node that produces or reads each storage. Uses through any alias
    # (views, split chunks, their bases) keep the storage alive.
    last_use: dict[StorageWeakRef, torch.fx.Node] = {}
    for n in fw_g.nodes:
        order[n] = len(order)
        if n.op == "output":
            continue
        refs = _storage_refs(n)
        if n.op == "placeholder":
            pinned |= refs
        for inp in n.all_input_nodes:
            refs |= _storage_refs(inp)
        for ref in refs:
            last_use[ref] = n
    points: dict[torch.fx.Node, torch.fx.Node | None] = {}
    for saved in hooked:
        refs = _storage_refs(saved)
        points[saved] = (
            None
            if not refs or refs & pinned
            else max((last_use[r] for r in refs), key=order.__getitem__)
        )
    return points


def _uses_streams(g: torch.fx.Graph) -> bool:
    from torch._inductor.fx_passes.control_dependencies import control_deps

    return any(
        get_stream(n) is not None or n.target in _SYNC_OPS or n.target is control_deps
        for n in g.nodes
    )


def _first_use(
    users: list[torch.fx.Node], order: dict[torch.fx.Node, int]
) -> torch.fx.Node | None:
    uses = [u for u in users if u.op != "output"]
    return min(uses, key=order.__getitem__) if uses else None


def _is_builtin_partitioner(partition_fn: Callable[..., Any]) -> bool:
    is_partial = type(partition_fn) is functools.partial
    base_fn = partition_fn.func if is_partial else partition_fn
    if (
        base_fn is torch._functorch.partitioners.default_partition
        or base_fn is torch._functorch.partitioners.min_cut_rematerialization_partition
    ):
        return True
    # Recognize Inductor's default partition_fn wrapper by object identity
    # (rejecting @functools.wraps wrappers and monkeypatches) unless a custom
    # partitioner override or custom_partitioner_fn is configured.
    compile_fx_mod = sys.modules.get("torch._inductor.compile_fx")
    if (
        compile_fx_mod is not None
        and base_fn is getattr(compile_fx_mod, "partition_fn", None)
        and getattr(base_fn, "__module__", None) == "torch._inductor.compile_fx"
        and getattr(base_fn, "__qualname__", None) == "partition_fn"
        and not hasattr(base_fn, "__wrapped__")
    ):
        if is_partial:
            override = partition_fn.keywords.get("partitioner_fn_override")
            if override is not None:
                return _is_builtin_partitioner(override)
        from torch._inductor import config as inductor_config

        min_cut = getattr(compile_fx_mod, "min_cut_rematerialization_partition", None)
        return (
            inductor_config.custom_partitioner_fn is None
            and min_cut is not None
            and _is_builtin_partitioner(min_cut)
        )
    return False


def _scan_saved_for_bw_counts(
    fw_outs_saved_for_bw: Sequence[Any],
) -> tuple[int, int, int, int]:
    """Classify saved-for-backward forward outputs into (vc, no_vc, opaque, symints)."""
    num_vc = 0
    num_no_vc = 0
    num_opaque = 0
    num_symints = 0
    for n in fw_outs_saved_for_bw:
        if isinstance(n, torch.fx.Node):
            if is_sym_node(n):
                num_symints += 1
                continue
            if is_opaque_node(n):
                num_opaque += 1
                continue
            if n.meta.get("saved_tensor_with_no_vc_check", False):
                num_no_vc += 1
                continue
        num_vc += 1
    return (num_vc, num_no_vc, num_opaque, num_symints)


# Inline Autograd saved_tensors_hooks into the forward and backward graphs:
# each pack right after the last forward use of its saved tensor's storage,
# each unpack right before the first backward use of its result.
# This changes forward graph outputs and inputs.
# Pack hook can return tensors, sym scalars, constants.
# All tensors to save for backward will be grouped together at front.
# Sym scalars grouped on another end. Constants are inlined in the graph.
def maybe_inline_graph_saved_tensors_hooks(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    num_inner_fwd_outputs: int,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    static_input_indices: list[int],
    maybe_subclass_meta: SubclassMeta | None = None,
) -> None:
    if torch._dynamo.compiled_autograd.in_compiled_autograd_region:
        return

    get_hooks = torch._functorch._aot_autograd.utils.top_saved_tensors_hooks
    are_inline_hooks = (
        torch._functorch._aot_autograd.utils.saved_tensors_hooks_are_inlineable
    )

    hooks = get_hooks()
    if not are_inline_hooks(hooks):
        return

    pack_hook_gm, unpack_hook_gm = hooks

    structured_logs: list[str] = []
    maybe_log_graph(
        fw_module,
        "Forward graph pre saved_tensors_hooks inlining",
        aot_config,
        lambda: "aot_forward_graph_pre_saved_tensors_hooks",
        structured_logs,
    )
    maybe_log_graph(
        bw_module,
        "Backward graph pre saved_tensors_hooks inlining",
        aot_config,
        lambda: "aot_backward_graph_pre_saved_tensors_hooks",
        structured_logs,
    )
    fw_g = fw_module.graph
    bw_g = bw_module.graph

    fw_g_names = {node.name for node in fw_g.nodes}
    bw_g_names = {node.name for node in bw_g.nodes}

    def _gen_unused_name(candidate: str) -> str:
        c = candidate
        i = 0
        while c in fw_g_names or c in bw_g_names:
            c = f"{candidate}_{i}"
            i = i + 1
        return c

    bw_g_inputs = bw_g.find_nodes(op="placeholder")

    fw_out_n = fw_g.output_node()
    fw_outs = fw_out_n.args[0]  # type: ignore[var-annotated]
    fw_outs_inner_set = set(fw_outs[:num_inner_fwd_outputs])  # type: ignore[index]
    fw_outs_saved_for_bw = fw_outs[num_inner_fwd_outputs:]  # type: ignore[index]
    fw_outs_packed_tensors = []  # type: ignore[var-annotated]
    fw_outs_packed_syms = []  # type: ignore[var-annotated]

    # The main use case for saved_tensors_hooks is activation quantization,
    # for memory usage optimization.
    # Desired behavior is to quantize saved activations to free the original saved tensor.
    # Saved nodes may include forward inputs, outputs, parameters.
    # They may be held by something else and will not be deallocated after quantization.
    # Donated buffers are intermediates in the graph invisible for the user,
    # this guarantees that they can be deallocated.
    # Using this as a default behavior to select saved nodes to apply hooks.
    # There is also a config to apply hooks for all saved nodes without any filtering.
    # The plan is to propagate meta about the source of the saved node to the user hook function.
    mode = torch._functorch.config.saved_tensors_hooks_filtering_mode
    allow_set = None
    exclude_set = None

    if mode == "donated":
        saved_counts = _scan_saved_for_bw_counts(fw_outs_saved_for_bw)  # type: ignore[arg-type]
        bw_donated_idxs = collect_bw_donated_buffer_idxs(
            fw_module,
            bw_module,
            fw_metadata,
            maybe_subclass_meta=maybe_subclass_meta,
            saved_counts=saved_counts,
        )
        bw_layout = compiled_bw_in_layout(
            fw_metadata,
            maybe_subclass_meta,
            saved_counts=saved_counts,
        )
        bw_saved_start = bw_layout.saved_tensors().start
        fw_donated_idxs = [i - bw_saved_start for i in bw_donated_idxs]
        allow_set = {fw_outs_saved_for_bw[i].name for i in fw_donated_idxs}  # type: ignore[union-attr]
    elif mode == "no_static":
        fw_g_inputs = fw_g.find_nodes(op="placeholder")
        exclude_set = {fw_g_inputs[i].name for i in static_input_indices}

    if (allow_set is not None) and (not allow_set):
        # This means we have empty whitelist,
        # No donated (intermediate) saved.
        # Do not do anything in this case
        return

    if aot_config.enable_log:
        structured_logs.append(f"fw_outs_saved_for_bw:{fw_outs_saved_for_bw}")
        structured_logs.append(f"mode:{mode}")
        structured_logs.append(f"allow_set:{allow_set}")
        structured_logs.append(f"exclude_set:{exclude_set}")

    def _filtered_out(saved: torch.fx.Node) -> bool:
        return ((allow_set is not None) and (saved.name not in allow_set)) or (
            (exclude_set is not None) and (saved.name in exclude_set)
        )

    hooked: set[torch.fx.Node] = {
        saved
        # pyrefly: ignore [not-iterable]
        for saved in fw_outs_saved_for_bw
        if isinstance(saved, torch.fx.Node)
        and not _filtered_out(saved)
        and isinstance(saved.meta["val"], torch.Tensor)
    }
    # The stream passes insert cross-stream syncs before the hooks are inlined
    # and do not revisit them, and inlined hook nodes carry no stream. Moving a
    # hook across a sync could race with another stream, so a graph that uses
    # streams keeps its hooks at the graph boundary.
    pack_points: dict[torch.fx.Node, torch.fx.Node | None] = (
        {}
        if _uses_streams(fw_g)
        else _pack_insert_points(fw_g, hooked, num_inner_fwd_outputs)
    )
    bw_uses_streams = _uses_streams(bw_g)
    # A noop pack hook replaces its saved tensor with a renamed copy, which may
    # be another pack's insertion point.
    replaced: dict[torch.fx.Node, torch.fx.Node] = {}
    bw_order = {n: i for i, n in enumerate(bw_g.nodes)}

    # pyrefly: ignore [not-iterable]
    for saved in fw_outs_saved_for_bw:
        if _filtered_out(saved):  # type: ignore[arg-type]
            if isinstance(saved.meta["val"], torch.Tensor):  # type: ignore[union-attr]
                fw_outs_packed_tensors.append(saved)
            continue

        val = saved.meta["val"]  # type: ignore[union-attr]
        if not isinstance(val, torch.Tensor):
            continue

        def _get_extra_info() -> dict[str, Any]:
            return {"_fw_graph": fw_g, "_bw_graph": bw_g, "_node": saved}

        with _saved_tensor_hook_context(_get_extra_info()):
            pack_gm = prepare_hook_gm(aot_config, pack_hook_gm, (val,))
            pack_g = pack_gm.graph
            maybe_log_graph(
                pack_gm,
                f"saved_tensors_pack_hook {saved.name}",  # type: ignore[union-attr]
                aot_config,
                lambda: f"aot_saved_tensors_hooks_pack {saved.name}",  # type: ignore[union-attr]
                structured_logs,
            )

            # Extract pack_out_val from the traced graph's output-node meta.
            # `pack_g` is what gets inlined into the joint graph below via
            # `node_copy`, so its output meta uses the same symbols the
            # inlined nodes carry -- no identity mismatch, no need to re-run
            # the hook to get an "example value".
            pack_out_args = _materialize_fx_output_containers(
                pack_g.output_node().args[0]
            )
            pack_out_val = pytree.tree_map_only(
                torch.fx.Node,
                lambda n: n.meta["val"],
                pack_out_args,
            )

        requires_sc_handling = any(
            is_traceable_wrapper_subclass(x) for x in pytree.tree_leaves(pack_out_val)
        )
        if requires_sc_handling:
            raise NotImplementedError(
                "Tensor subclasses in GraphModule saved tensors hooks are not supported"
                "You can workaround it by manually returning subclass's inner tensors"
                " in the pack hook, and reconstructing the subclass in the unpack hook"
            )

        # Install pack hook graph as eiplogue of fw_module.
        # Saved tensor output becomes input of pack hook graph.
        # Replace saved tensor output with pack hook graph output.
        # Outputs symbolic scalars, tensors  are accumulated separately.
        # Then in forward outputs and backward inputs installed in order
        # sym_scalars, packed_saved_tensors.
        # Keeping all tensors together allows to preserve
        # the same identification at runtime,
        # updating only number of saved sym_scalars and tensors.
        pack_g_inputs = pack_g.find_nodes(op="placeholder")
        if len(pack_g_inputs) != 1:
            raise AssertionError(
                f"expected exactly 1 pack_g_input, got {len(pack_g_inputs)}"
            )
        env = {pack_g_inputs[0]: saved}
        fw_pack_out_args = None
        saved_n = saved
        if not isinstance(saved_n, torch.fx.Node):
            raise AssertionError(f"saved tensor must be a Node, got {type(saved_n)}")
        # Pack right after the last forward use of the saved tensor's storage.
        pack_after = pack_points.get(saved_n)
        if pack_after is not None:
            pack_after = replaced.get(pack_after, pack_after)
        with fw_g.inserting_before(fw_out_n if pack_after is None else pack_after.next):
            for node in pack_g.nodes:
                if node.op == "placeholder":
                    continue
                new_n = fw_g.node_copy(node, lambda n: env[n])
                fw_g_names.add(new_n.name)
                env[node] = new_n
                # Output node is temporarily copied to have remapped arguments.
                # Removed in the end.
                if node.op == "output":
                    fw_pack_out_args = new_n.args[0]
                    fw_g.erase_node(new_n)

        env.clear()
        if not fw_pack_out_args:
            raise AssertionError("fw_pack_out_args must not be empty")
        fw_outs_bw_ins_node_names = []
        for out_idx, _n in enumerate(pytree.tree_leaves(fw_pack_out_args)):
            if not isinstance(_n, torch.fx.Node):
                fw_outs_bw_ins_node_names.append("")
                continue

            # This happens when hook is noop and it is either user input or user output.
            # Do not do anything with this node.
            if _n.op == "placeholder" or _n in fw_outs_inner_set:
                # This means the hook returned input primals unchanged
                # Do not rename in this case.
                n = _n
                new_node_name = _n.name
                fw_outs_bw_ins_node_names.append(new_node_name)
            else:
                # We can not specify desired name in node_copy.
                # Copying node manually to set specific name,
                # to have matching fw_outs, bw_inputs names.
                new_node_name = _gen_unused_name(f"{saved.name}_hook_{out_idx}")  # type: ignore[union-attr]
                with fw_g.inserting_before(_n):
                    n = fw_g.create_node(
                        _n.op,
                        _n.target,
                        _n.args,
                        _n.kwargs,
                        name=new_node_name,
                    )
                if n.name != new_node_name:
                    raise AssertionError(
                        f"expected n.name == {new_node_name}, got {n.name}"
                    )
                fw_outs_bw_ins_node_names.append(new_node_name)
                n.meta = copy.copy(_n.meta)
                if isinstance(n.meta.get("val"), torch.Tensor) and saved_n.meta.get(
                    "saved_tensor_with_no_vc_check", False
                ):
                    n.meta["saved_tensor_with_no_vc_check"] = True
                _n.replace_all_uses_with(n)
                fw_g.erase_node(_n)
                if _n is saved:
                    replaced[saved_n] = n
            if isinstance(n.meta["val"], torch.Tensor):
                fw_outs_packed_tensors.append(n)
            elif is_sym_node(n):
                fw_outs_packed_syms.append(n)

        # Install unpack hook graph as a prologue of backward graph
        # Saved tensors inputs are replaced with packed tensors and packed sym scalars.
        # The saved tensors inputs usages in the graph are replaced with unpack hook graph outputs.
        with _saved_tensor_hook_context(_get_extra_info()):
            unpack_gm = prepare_hook_gm(aot_config, unpack_hook_gm, (pack_out_val,))
            unpack_g = unpack_gm.graph
            maybe_log_graph(
                unpack_gm,
                f"saved_tensors_unpack_hook {saved.name}",  # type: ignore[union-attr]
                aot_config,
                lambda: f"aot_saved_tensors_hooks_unpack {saved.name}",  # type: ignore[union-attr]
                structured_logs,
            )

        def find_saved_in_bw_inputs(
            bw_inputs: list[torch.fx.Node],
        ) -> torch.fx.Node | None:
            for n in bw_inputs:
                if n.name == saved.name:  # type: ignore[union-attr]
                    return n

        bw_g_input = find_saved_in_bw_inputs(bw_g_inputs)
        if not bw_g_input:
            raise AssertionError(
                f"could not find saved tensor {saved.name} in bw_g_inputs"  # type: ignore[union-attr]
            )
        original_bw_g_input_users = list(bw_g_input.users.keys())
        bw_g_input_used_directly = False

        # Replace backward graph saved tensor input with copy of pack graph outputs
        # All non-Tensor, non-symscalars outputs are constanted.

        unpack_g_inputs = unpack_g.find_nodes(op="placeholder")
        env = {}
        for out_idx, (unp_in_n, out_n, val) in enumerate(
            zip(
                unpack_g_inputs,
                pytree.tree_leaves(fw_pack_out_args),
                pytree.tree_leaves(pack_out_val),
            )
        ):
            is_sym = isinstance(val, py_sym_types)
            if isinstance(val, torch.Tensor) or is_sym:
                # We want forward_outputs names to match backward_inputs,
                # Potentially backward may already have "{saved.name}_hook_{idx}",
                # In this case fx.Graph will add suffix.
                new_node_name = fw_outs_bw_ins_node_names[out_idx]
                if bw_g_input.name == new_node_name:
                    env[unp_in_n] = bw_g_input
                    bw_g_input_used_directly = True
                else:
                    # Backward calling convention: ctx_symints,ctx_saved_tensors
                    # Inserting packed sym scalars before first saved tensor input.
                    # Inserting packed tensors before last saved tensor input.
                    # Saved tensor inputs between them will be removed.
                    with (
                        bw_g.inserting_before(bw_g_inputs[0])
                        if is_sym
                        else bw_g.inserting_before(bw_g_input)
                    ):
                        new_n = bw_g.placeholder(new_node_name)
                        if new_n.name != new_node_name:
                            raise AssertionError(
                                f"expected new_n.name == {new_node_name}, got {new_n.name}"
                            )
                    new_n.meta = copy.copy(out_n.meta)
                    env[unp_in_n] = new_n
            else:
                # Inline values of non-Tensor, non-SymScalars
                env[unp_in_n] = val

        # Unpack right before the first backward use of the saved tensor.
        bw_unpack_out_n = None
        unpack_before = (
            None if bw_uses_streams else _first_use(original_bw_g_input_users, bw_order)
        )
        with bw_g.inserting_before(unpack_before or bw_g_inputs[-1].next):
            for node in unpack_g.nodes:
                if node.op == "placeholder":
                    continue
                new_n = bw_g.node_copy(node, lambda n: env[n])
                bw_g_names.add(new_n.name)
                env[node] = new_n
                # Temporary insert output, to have remapped by node_copy args.
                # Removed in the end.
                if node.op == "output":
                    bw_unpack_out_n = new_n

        if not bw_unpack_out_n:
            raise AssertionError("bw_unpack_out_n must not be None")
        _leaves = pytree.tree_leaves(bw_unpack_out_n.args)
        if len(_leaves) != 1:
            raise AssertionError(f"expected exactly 1 leaf, got {len(_leaves)}")
        unpack_saved_tensor_n = _leaves[0]

        if not bw_g_input_used_directly:
            bw_g_input.replace_all_uses_with(unpack_saved_tensor_n)
            bw_g.erase_node(bw_g_input)
        else:
            # Keep usages of bw_g_input in inserted unpacked hook graph.
            # Replace other usages of bw_g_input with unpack_saved_tensor_n.
            for use_node in original_bw_g_input_users:
                use_node._replace_input_with(bw_g_input, unpack_saved_tensor_n)
        bw_g.erase_node(bw_unpack_out_n)

    # Changing forward graph outputs,
    # Inserting packed_tensors and packed_syms on the place of saved tensors.
    # Packed sym_scalars are together with saved symints
    symint_outs_saved_for_bw = [n for n in fw_outs_saved_for_bw if is_sym_node(n)]  # type: ignore[arg-type]
    fw_new_outs = pytree.tree_leaves(
        (
            fw_outs[:num_inner_fwd_outputs],  # type: ignore[index]
            fw_outs_packed_tensors,
            fw_outs_packed_syms,
            symint_outs_saved_for_bw,
        )
    )
    fw_out_n.args = (tuple(fw_new_outs),)
    old_desc = fw_out_n.meta.get("desc")
    if isinstance(old_desc, list) and len(old_desc) == len(fw_outs):  # type: ignore[arg-type]
        fw_out_n.meta["desc"] = old_desc[:num_inner_fwd_outputs] + [
            SavedForBackwardsNoVcCheckAOTOutput(i)
            if isinstance(n, torch.fx.Node)
            and n.meta.get("saved_tensor_with_no_vc_check", False)
            else SavedForBackwardsAOTOutput(i)
            for i, n in enumerate(fw_new_outs[num_inner_fwd_outputs:])
        ]
    else:
        fw_out_n.meta.pop("desc", None)

    old_traces = fw_out_n.meta.get("output_stack_traces")
    if isinstance(old_traces, list) and len(old_traces) == len(fw_outs):  # type: ignore[arg-type]
        fw_out_n.meta["output_stack_traces"] = old_traces[:num_inner_fwd_outputs] + [
            n.meta.get("stack_trace") if isinstance(n, torch.fx.Node) else None
            for n in fw_new_outs[num_inner_fwd_outputs:]
        ]
    else:
        fw_out_n.meta.pop("output_stack_traces", None)
    fw_module.meta.pop(PARTITIONER_SAVED_COUNTS_META_KEY, None)

    # Assert that saved tensors and symints in forward outputs are aligned with backward inputs
    _fw_n = num_inner_fwd_outputs
    _fw_num_t = len(fw_outs_packed_tensors)
    _fw_num_s = len(fw_outs_packed_syms) + len(symint_outs_saved_for_bw)
    fw_outs_saved_tensors = fw_new_outs[_fw_n : _fw_n + _fw_num_t]
    fw_outs_saved_syms = fw_new_outs[_fw_n + _fw_num_t :]
    bw_new_ins = list(bw_g.find_nodes(op="placeholder"))
    bw_ins_saved_syms = bw_new_ins[:_fw_num_s]
    bw_ins_saved_tensors = bw_new_ins[_fw_num_s : _fw_num_s + _fw_num_t]

    fw_t_names = [n.name for n in fw_outs_saved_tensors]
    bw_t_names = [n.name for n in bw_ins_saved_tensors]
    fw_s_names = [n.name for n in fw_outs_saved_syms]
    bw_s_names = [n.name for n in bw_ins_saved_syms]

    def _log_structured_logs() -> None:
        if not aot_config.enable_log:
            return

        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "aot_saved_tensors_hooks_graphs",
                "encoding": "string",
            },
            payload_fn=lambda: "\n".join(structured_logs),
        )

    if aot_config.enable_log:
        structured_logs.append(
            f"fw_outs[:num_inner_fwd_outputs]:{fw_outs[:num_inner_fwd_outputs]}"  # type: ignore[index]
        )
        structured_logs.append(f"fw_outs_packed_tensors:{fw_outs_packed_tensors}")
        structured_logs.append(f"fw_t_names:{fw_t_names}")
        structured_logs.append(f"bw_t_names:{bw_t_names}")
        structured_logs.append(f"fw_s_names:{fw_s_names}")
        structured_logs.append(f"bw_s_names:{bw_s_names}")
        structured_logs.append(f"\nfw_g_pre_assert:{fw_g}")
        structured_logs.append(f"\nbw_g_pre_assert:{bw_g}")
        maybe_log_graph(
            fw_module,
            "Forward graph after transform pre-assert",
            aot_config,
            lambda: "aot_forward_graph_pre_assert_saved_tensors_hooks",
            structured_logs,
        )
        maybe_log_graph(
            bw_module,
            "Backward graph after transform pre-assert",
            aot_config,
            lambda: "aot_backward_graph_pre_assert_saved_tensors_hooks",
            structured_logs,
        )
        _log_structured_logs()

    if fw_t_names != bw_t_names:
        raise AssertionError(
            f"expected fw_t_names == bw_t_names, got {fw_t_names} != {bw_t_names}"
        )
    if fw_s_names != bw_s_names:
        raise AssertionError(
            f"expected fw_s_names == bw_s_names, got {fw_s_names} != {bw_s_names}"
        )

    fw_g.lint()
    bw_g.lint()
    fw_module.recompile()
    bw_module.recompile()


def _needs_graph_str(aot_config: AOTConfig) -> bool:
    """Whether a graph's code is logged now, or cached to be logged on a cache hit."""
    return bool(trace_log.handlers) or aot_config.cache_info is not None


def _log_joint_graph(
    fx_g: torch.fx.GraphModule,
    aot_config: AOTConfig,
) -> str | None:
    """
    Log the joint graph to the structured logger.
    Return a str representation of the graph.
    """
    joint_graph_str = None
    if aot_config.enable_log:
        aot_joint_log.info(
            "%s",
            lazy_format_graph_code(
                "Joint graph",
                fx_g,
                aot_config.aot_id,
                include_stride=True,
                include_device=True,
                colored=True,
            ),
        )
        if _needs_graph_str(aot_config):
            joint_graph_str = fx_g.print_readable(
                print_output=False,
                include_stride=True,
                include_device=True,
                expanded_def=True,
            )
        trace_structured(
            "aot_joint_graph",
            payload_fn=lambda: joint_graph_str,
        )
    return joint_graph_str


def _log_fw_bw_graphs(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
) -> tuple[str | None, str | None]:
    """
    Log the fw and bw graphs to the structured logger.
    Return str representations of the graphs.
    """
    fw_module_str = None
    bw_module_str = None
    if aot_config.enable_log:
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "torch._functorch.config",
                "encoding": "string",
            },
            payload_fn=lambda: torch._functorch.config.get_serializable_config_copy(),
        )
        aot_graphs_log.info(
            "aot_config id: %s, fw_metadata=%s, inner_meta=%s",
            aot_config.aot_id,
            fw_metadata,
            _get_inner_meta(maybe_subclass_meta, fw_metadata),
        )

        aot_graphs_log.info(
            "%s",
            lazy_format_graph_code(
                "Forward graph",
                fw_module,
                aot_config.aot_id,
                include_stride=True,
                include_device=True,
                colored=True,
            ),
        )
        aot_graphs_log.info(
            "%s",
            lazy_format_graph_code(
                "Backward graph",
                bw_module,
                aot_config.aot_id,
                include_stride=True,
                include_device=True,
                colored=True,
            ),
        )
        if _needs_graph_str(aot_config):
            fw_module_str = fw_module.print_readable(
                print_output=False,
                include_stride=True,
                include_device=True,
                expanded_def=True,
            )
            bw_module_str = bw_module.print_readable(
                print_output=False,
                include_stride=True,
                include_device=True,
                expanded_def=True,
            )

        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "aot_forward_graph_fw_metadata",
                "encoding": "string",
            },
            payload_fn=lambda: dataclass_repr(fw_metadata),
        )
        if maybe_subclass_meta is not None:
            trace_structured(
                "artifact",
                metadata_fn=lambda: {
                    "name": "aot_forward_graph_fw_subclass_metadata",
                    "encoding": "string",
                },
                payload_fn=lambda: dataclass_repr(maybe_subclass_meta),
            )

        trace_structured(
            "aot_forward_graph",
            payload_fn=lambda: fw_module_str,
        )
        trace_structured(
            "aot_backward_graph",
            payload_fn=lambda: bw_module_str,
        )
    return fw_module_str, bw_module_str


def _partition_joint_graph_into_fw_bw(
    fx_g: torch.fx.GraphModule,
    joint_inputs: list[Any] | tuple[list[Any], list[Any]],
    inner_meta: ViewAndMutationMeta,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    # pyrefly: ignore [implicit-any]
    partition_fn: Callable,
    maybe_subclass_meta: SubclassMeta | None = None,
) -> tuple[torch.fx.GraphModule, torch.fx.GraphModule, int]:
    if _get_inner_meta(maybe_subclass_meta, fw_metadata) is not inner_meta:
        raise AssertionError(
            "inner_meta does not match _get_inner_meta(maybe_subclass_meta, fw_metadata)"
        )
    # See Note: [Partitioner handling for Subclasses, Part 1]
    # See Note: [Recomputing subclass mutation handling]
    num_inner_fwd_outputs = compiled_fw_out_layout(
        fw_metadata, maybe_subclass_meta, include_saved=False
    ).total

    fx_g = run_joint_graph_passes_on_hops(
        fx_g, joint_inputs, aot_config, default_partition_fn=partition_fn
    )

    # apply joint_gm callback here
    if callable(torch._functorch.config.joint_custom_pass):
        # pyrefly: ignore [bad-assignment]
        fx_g = torch._functorch.config.joint_custom_pass(fx_g, joint_inputs)

    # The joint trace clones data-mutated grad inputs so backward sees their
    # pre-mutation values. When the mutation is replayed by the runtime epilogue,
    # the input placeholder is not a valid saved activation because it will be
    # mutated after the AOT forward returns.
    primals = [
        node
        for node in fx_g.graph.nodes
        if _is_primal(node)
        and not isinstance(node.meta.get("desc"), ForwardTokenAOTInput)
    ]
    # Subclass components do not carry the outer tensor's requires_grad, so
    # take the info from the outer metadata expanded onto the inner inputs.
    inner_input_info = compute_inner_input_info_from_subclass_meta(
        fw_metadata, inner_meta
    )
    for node, info in zip(primals, inner_input_info):
        if (
            info.requires_grad
            and info.mutates_data
            and info.mutation_type == MutationType.MUTATED_OUT_GRAPH
        ):
            node.meta["aot_runtime_epilogue_input_mutation"] = True

    # fx_g's primals are the unwrapped inputs, whose static positions are in
    # inner_meta.
    fw_module, bw_module = partition_fn(
        fx_g,
        joint_inputs,
        num_fwd_outputs=num_inner_fwd_outputs,
        static_lifetime_input_indices=inner_meta.static_input_indices,
    )

    rng_states = [
        n
        for n in fw_module.graph.find_nodes(op="placeholder")
        if "fwd_rng_state" in n.name
    ]
    fw_metadata.num_graphsafe_rng_states = len(rng_states)
    if rng_states:
        rng_device = rng_states[0].meta["val"].device
        fw_metadata.graphsafe_rng_state_index = rng_device.index
        fw_metadata.graphsafe_rng_device = rng_device

    return fw_module, bw_module, num_inner_fwd_outputs


def _joint_inputs_for_forward(
    joint_inputs: list[Any] | tuple[list[Any], list[Any]],
) -> list[Any]:
    return joint_inputs[0] if isinstance(joint_inputs, tuple) else joint_inputs


def _maybe_unlift_partitioned_effect_tokens(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    joint_inputs: list[Any] | tuple[list[Any], list[Any]],
    inner_meta: ViewAndMutationMeta,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    num_inner_fwd_outputs: int,
) -> tuple[int, list[Any] | tuple[list[Any], list[Any]]]:
    num_tokens = len(fw_metadata.tokens)

    # See Note [Side-Effectful Tokens in AOTAutograd]
    if config.unlift_effect_tokens and (
        num_tokens > 0 or fw_metadata.num_backward_tokens > 0
    ):
        unlift_tokens(
            fw_module, fw_metadata, aot_config, bw_module, inner_meta=inner_meta
        )
        num_inner_fwd_outputs -= num_tokens
        if isinstance(joint_inputs, tuple):
            joint_inputs = (
                _joint_inputs_for_forward(joint_inputs)[num_tokens:],
                joint_inputs[1],
            )
        else:
            joint_inputs = joint_inputs[num_tokens:]

    return num_inner_fwd_outputs, joint_inputs


_SUBCLASS_OUTPUT_WRAPPERS = (
    SubclassGetAttrAOTOutput,
    SubclassSizeAOTOutput,
    SubclassStrideAOTOutput,
)

_FW_OUT_EXPECTED_DESCS: dict[FwOut, tuple[type[AOTOutput], ...]] = {
    FwOut.FW_TOKENS: (ForwardTokenAOTOutput, DummyAOTOutput),
    FwOut.MUTATED_INPUTS: (InputMutationAOTOutput, DummyAOTOutput),
    FwOut.USER_OUTPUTS: (PlainAOTOutput, MetadataMutationAOTOutput, DummyAOTOutput),
    FwOut.INTERMEDIATE_BASES: (IntermediateBaseAOTOutput, DummyAOTOutput),
    FwOut.RNG_OFFSET: (PhiloxUpdatedForwardOffsetAOTOutput, DummyAOTOutput),
    FwOut.SAVED_TENSORS_VC: (SavedForBackwardsAOTOutput, DummyAOTOutput),
    FwOut.SAVED_TENSORS_NO_VC: (SavedForBackwardsNoVcCheckAOTOutput, DummyAOTOutput),
    FwOut.SAVED_OPAQUE: (SavedForBackwardsAOTOutput, DummyAOTOutput),
    FwOut.SAVED_SYMINTS: (SavedForBackwardsAOTOutput, DummyAOTOutput),
}


def _debug_validate_fw_output_descriptors(
    fw_module: torch.fx.GraphModule,
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
) -> None:
    fw_layout = compiled_fw_out_layout(
        fw_metadata, maybe_subclass_meta, include_saved=True
    )
    output_node = next(reversed(fw_module.graph.find_nodes(op="output")))
    outputs = output_node.args[0]
    fw_layout.check_len(outputs)
    descs = output_node.meta.get("desc")
    if not isinstance(descs, (list, tuple)) or len(descs) != len(outputs):
        return
    for seg in fw_layout.segments:
        expected = _FW_OUT_EXPECTED_DESCS[seg]
        for desc in fw_layout.extract(seg, descs):
            if desc is None:
                continue
            unwrapped = desc
            while isinstance(unwrapped, _SUBCLASS_OUTPUT_WRAPPERS):
                unwrapped = unwrapped.base
            if not isinstance(unwrapped, expected):
                raise AssertionError(
                    f"Descriptor {desc!r} (unwrapped: {unwrapped!r}) in "
                    f"FwOut.{seg.name} does not match expected {expected}"
                )


def _categorize_saved_tensors_for_backward(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    inner_meta: ViewAndMutationMeta,
    fw_metadata: ViewAndMutationMeta,
    num_inner_fwd_outputs: int,
    maybe_subclass_meta: SubclassMeta | None = None,
    *,
    is_builtin_partitioner: bool = False,
) -> tuple[int, int]:
    if _get_inner_meta(maybe_subclass_meta, fw_metadata) is not inner_meta:
        raise AssertionError(
            "inner_meta does not match _get_inner_meta(maybe_subclass_meta, fw_metadata)"
        )
    fw_outs = next(iter(fw_module.graph.find_nodes(op="output"))).args[0]
    # we only need to bookkeep the symints that are saved for bw, not any symints
    # the user forward might have returned in its own output
    fw_outs_saved_for_bw = fw_outs[num_inner_fwd_outputs:]
    num_fw_outs_saved_for_bw = len(fw_outs_saved_for_bw)

    # Forward graph inputs mapped to their index in CompiledFunction.forward's
    # args. The graph's inputs start with the effect tokens, which aren't in
    # the args. With tensor-subclass inputs the graph's inputs are unwrapped,
    # and only the plain tensor inputs have an arg of their own.
    placeholders = fw_module.graph.find_nodes(op="placeholder")
    fw_in_layout = compiled_fw_in_layout(
        fw_metadata, maybe_subclass_meta, include_graphsafe_rng=True
    )
    primals_slice = fw_in_layout.primals()
    placeholders = placeholders[primals_slice.start : primals_slice.stop]
    if fw_metadata.act_input_paths:
        # AsyncCollectiveTensor inputs are only waited on inside the compiled
        # forward, so the caller's tensor may be an unwaited wrapper.
        input_idx: dict[str, int] = {}
    elif inner_meta is fw_metadata:
        input_idx = {n.name: i for i, n in enumerate(placeholders)}
    else:
        arg_idx = {
            m.unwrapped_idx: i
            for i, m in enumerate(fw_metadata.subclass_inp_meta)
            if isinstance(m, PlainTensorMeta)
        }
        input_idx = {
            n.name: arg_idx[i] for i, n in enumerate(placeholders) if i in arg_idx
        }
    # Inputs the backward writes back to with copy_.
    bw_copy_dsts = {
        n.args[0].name
        for n in bw_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.copy_.default
        )
        if n.args[0].op == "placeholder"
    }
    num_symints_saved_for_bw = 0
    num_opaque_objects_saved_for_bw = 0
    num_tensors_saved_with_no_vc_check = 0
    saved_tensor_is_graph_input: list[bool] = []
    saved_tensor_inputs_mutated_in_bw: dict[int, int] = {}
    for node in fw_outs_saved_for_bw:
        if isinstance(node, torch.fx.Node) and is_sym_node(node):
            num_symints_saved_for_bw += 1
        elif is_opaque_node(node):
            num_opaque_objects_saved_for_bw += 1
        else:
            # See Note [Activations with no version counter checks in eager]
            # Count tensors saved with no version counter check (stashed on ctx
            # rather than via save_for_backward); mutually exclusive with symints
            # and opaque objects.
            if isinstance(node, torch.fx.Node) and node.meta.get(
                "saved_tensor_with_no_vc_check", False
            ):
                num_tensors_saved_with_no_vc_check += 1
            if (
                isinstance(node, torch.fx.Node)
                and "val" in getattr(node, "meta", {})
                and isinstance(node.meta["val"], torch.Tensor)
            ):
                if node.name in bw_copy_dsts and node.name in input_idx:
                    saved_tensor_inputs_mutated_in_bw[
                        len(saved_tensor_is_graph_input)
                    ] = input_idx[node.name]
                # If the saved_tensor is a view, a graph intermediate,
                # and returned from the autograd.Function output, we need to
                # detach() it to prevent a reference cycle. Record
                # if the saved_tensor is a graph input here to help.
                saved_tensor_is_graph_input.append(node.op == "placeholder")
                # record dynamic tensor activations
                dynamic_dims: set[int] = {
                    dim
                    for dim, size in enumerate(node.meta["val"].shape)
                    if not isinstance(size, int)
                }
                if dynamic_dims:
                    fw_metadata.dynamic_saved_tensors_idxs[
                        len(saved_tensor_is_graph_input) - 1
                    ] = dynamic_dims
            else:
                # Synthetic or custom-partitioned saved outputs without Tensor val
                # metadata still occupy a saved-tensor slot; mark as non-input so
                # saved_tensor_is_graph_input stays aligned with num_tensors_saved_for_bw.
                saved_tensor_is_graph_input.append(False)

    fw_metadata.num_symints_saved_for_bw = num_symints_saved_for_bw
    fw_metadata.num_opaque_objects_saved_for_bw = num_opaque_objects_saved_for_bw
    num_tensors_saved_for_bw = (
        num_fw_outs_saved_for_bw
        - num_symints_saved_for_bw
        - num_opaque_objects_saved_for_bw
    )
    if len(saved_tensor_is_graph_input) != num_tensors_saved_for_bw:
        raise AssertionError(
            "expected one saved_tensor_is_graph_input entry per saved tensor, "
            f"got {len(saved_tensor_is_graph_input)} != {num_tensors_saved_for_bw}"
        )
    fw_metadata.saved_tensor_is_graph_input = saved_tensor_is_graph_input
    fw_metadata.saved_tensor_inputs_mutated_in_bw = saved_tensor_inputs_mutated_in_bw
    inner_meta.num_symints_saved_for_bw = num_symints_saved_for_bw
    inner_meta.num_opaque_objects_saved_for_bw = num_opaque_objects_saved_for_bw
    inner_meta.saved_tensor_is_graph_input = saved_tensor_is_graph_input
    inner_meta.saved_tensor_inputs_mutated_in_bw = saved_tensor_inputs_mutated_in_bw

    fw_metadata.num_tensors_saved_with_no_vc_check = num_tensors_saved_with_no_vc_check
    inner_meta.num_tensors_saved_with_no_vc_check = num_tensors_saved_with_no_vc_check

    if config.debug_assert:
        if (
            is_builtin_partitioner
            and (
                partitioner_counts := fw_module.meta.get(
                    PARTITIONER_SAVED_COUNTS_META_KEY
                )
            )
            is not None
        ):
            scanned_counts = (
                num_tensors_saved_for_bw - num_tensors_saved_with_no_vc_check,
                num_tensors_saved_with_no_vc_check,
                num_opaque_objects_saved_for_bw,
                num_symints_saved_for_bw,
            )
            if partitioner_counts != scanned_counts:
                raise AssertionError(
                    f"partitioner saved counts {partitioner_counts} != "
                    f"categorized saved counts {scanned_counts}"
                )
        _debug_validate_fw_output_descriptors(
            fw_module, fw_metadata, maybe_subclass_meta
        )

    if torch._functorch.config.donated_buffer:
        fw_metadata.bw_donated_idxs = collect_bw_donated_buffer_idxs(
            fw_module,
            bw_module,
            fw_metadata,
            maybe_subclass_meta=maybe_subclass_meta,
        )
        inner_meta.bw_donated_idxs = fw_metadata.bw_donated_idxs

    return num_fw_outs_saved_for_bw, num_symints_saved_for_bw


# Note [Detaching inputs that never need gradients]
# See https://github.com/pytorch/pytorch/issues/97745
# Suppose we have a function like this that we want to compile:
#
# def f(x, y):
#     return torch.mul(x, y.detach())
#
# What gradients should we compute for x and y?
# By default, AOTAutograd will compute a gradient for **every** input that requires gradients,
# and so we'll compute:
#    x_grad_input = y
#    y_grad_input = None
# Does this preserve the semantics of eager mode?
# Unfortunately, no.
# Doing the above will cause autograd to **continue** to backprop the autograd tape
# that was generated from constructing y.
#
# This is **different** from what would have happened in eager mode.
# In eager mode, if we backprop through the output of this function, autograd will only traverse
# the bit of the autograd tape corresponding to "x".
# In particular, if a user had previously backpropped through y's autograd tape,
# And then they try to backprop through the output of the above function,
# then we'll hit the dreaded "Trying to backward through the graph a second time" error.
#
# You might think: If autograd sees that a gradient is None, shouldn't it stop early,
# instead of continuing the backprop through the ancestors of that node in the graph?
#
# Autograd has two passes:
# (1) a first pass that traverses the autograd graph and figures out which nodes need to be executed
# (2) a second pass that actually goes ahead and executes each node when it becomes ready,
#     propagating gradients
# By the time we're executing a node and we see that it produces a None, the set of nodes to execute
# is already locked-in.
#
# The fix: instead, we can recognize statically that the graph we're compiling will never contribute
# gradients to y, and prevent autograd from trying to traverse y's autograd tape at all.
# We can do this by manually detach'ing y before sending it through the `CompiledFunction`.
#
# Note that this solution is not bulletproof.
# It's possible to construct a case where eager may or may not have tried to autograd through y,
# depending on the actual grad_outputs that were passed in during the backward.
# There is no easy fix for this: the simplest fix would be to run with `retain_graph=True`,
# allowing autograd to reuse the graph.
#
# An example of this case is:
# def f(x):
#     return x.detach() * 2, x * 3
# If we were to only backprop through outs[0], in eager, we would stop
# If we backward only on the first output, we shouldn't send a grad through x.
# But the custom autograd function doesn't know that: it will materialize zero grads for x * 3
# and we will end up with a zero grad at x.
# If we later backprop through the second output, this will also require backprop'ing through x.
# Meaning we'll need to use `retain_graph=True` to be able to backprop through x the second time.
def _compute_indices_of_inps_to_detach(
    bw_module: torch.fx.GraphModule,
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
) -> list[int]:
    # TODO: we should apply the below "detach inputs if their gradients are statically known to be None"
    # optimization even if we have subclass inputs/outputs (we do not handle this today).
    # Computing which our our inputs get None gradients is a bit more complicated,
    # if any of our inputs are subclasses. Why?
    # (a) we need to make sure that we call .detach() on the input subclasses, since autograd sees subclasses.
    # (b) The grad_outputs that we AOT computed in our backward graph are the desugared tensor tensors,
    #     so we need to figure out which subclass fw inputs they map to.
    bw_out_layout = compiled_bw_out_layout(fw_metadata, maybe_subclass_meta)
    if bw_out_layout is None:
        return []

    indices_of_inps_to_detach: list[int] = []

    # reversed() since we expect output at end of graph
    bw_output = next(reversed(bw_module.graph.find_nodes(op="output")))
    bw_outs = bw_output.args[0]
    bw_outs_no_rng_no_tokens = bw_out_layout.extract(BwOut.GRAD_INPUTS, bw_outs)

    for i, bw_out in enumerate(bw_outs_no_rng_no_tokens):
        # If our input experiences a metadata mutation inside the graph (e.g. set_()),
        # we *must* not detach, otherwise it will be the detach'd input that gets the metadata mutation
        metadata_mutation_in_graph = (
            fw_metadata.input_info[i].mutation_type == MutationType.MUTATED_IN_GRAPH
            and fw_metadata.input_info[i].mutates_storage_metadata
        )
        is_non_leaf = (
            fw_metadata.input_info[i].requires_grad
            and not fw_metadata.input_info[i].is_leaf
        )
        if bw_out is None and not metadata_mutation_in_graph and is_non_leaf:
            indices_of_inps_to_detach.append(i)

    return indices_of_inps_to_detach


def _aot_stage2a_partition(
    fx_g: torch.fx.GraphModule,
    joint_inputs: list[Any] | tuple[list[Any], list[Any]],
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    # pyrefly: ignore [implicit-any]
    partition_fn: Callable,
) -> tuple[torch.fx.GraphModule, torch.fx.GraphModule, int, int, list[int], list[Any]]:
    """
    Partition the joint graph into a forward graph and a backward graph. Returns:
    - the forward and backward graphs
    - the number of forward outputs and the number of symints saved for backward
    - indices of inputs to detach
    - adjusted inputs to forward
    """
    disable_amp = torch._C._is_any_autocast_enabled()
    inner_meta = _get_inner_meta(maybe_subclass_meta, fw_metadata)

    with torch.no_grad():
        context = torch._C._DisableAutocast if disable_amp else nullcontext
        with context(), track_graph_compiling(aot_config, "joint"):
            fw_module, bw_module, num_inner_fwd_outputs = (
                _partition_joint_graph_into_fw_bw(
                    fx_g,
                    joint_inputs,
                    inner_meta,
                    fw_metadata,
                    aot_config,
                    partition_fn,
                    maybe_subclass_meta=maybe_subclass_meta,
                )
            )
            num_inner_fwd_outputs, joint_inputs = (
                _maybe_unlift_partitioned_effect_tokens(
                    fw_module,
                    bw_module,
                    joint_inputs,
                    inner_meta,
                    fw_metadata,
                    aot_config,
                    num_inner_fwd_outputs,
                )
            )

            fw_metadata.disable_saved_tensors_hooks = (
                _should_disable_saved_tensors_hooks()
            )
            maybe_inline_graph_saved_tensors_hooks(
                fw_module,
                bw_module,
                num_inner_fwd_outputs,
                fw_metadata,
                aot_config,
                inner_meta.static_input_indices,
                maybe_subclass_meta=maybe_subclass_meta,
            )
            num_fw_outs_saved_for_bw, num_symints_saved_for_bw = (
                _categorize_saved_tensors_for_backward(
                    fw_module,
                    bw_module,
                    inner_meta,
                    fw_metadata,
                    num_inner_fwd_outputs,
                    maybe_subclass_meta=maybe_subclass_meta,
                    is_builtin_partitioner=_is_builtin_partitioner(partition_fn),
                )
            )

        _indices_of_inps_to_detach = _compute_indices_of_inps_to_detach(
            bw_module,
            maybe_subclass_meta,
            fw_metadata,
        )

    return (
        fw_module,
        bw_module,
        num_fw_outs_saved_for_bw,
        num_symints_saved_for_bw,
        _indices_of_inps_to_detach,
        _joint_inputs_for_forward(joint_inputs),
    )


def _aot_stage2b_fw_compile(
    fw_module: torch.fx.GraphModule,
    adjusted_flat_args: list[Any],
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    num_fw_outs_saved_for_bw: int,
    aot_config: AOTConfig,
    # pyrefly: ignore [implicit-any]
    fw_compiler: Callable,
    # pyrefly: ignore [implicit-any]
) -> tuple[list[tuple[IntLikeType, ...] | None] | None, Callable, ForwardOutputLayout]:
    return _aot_stage2b_compile_forward_or_inference(
        fw_module,
        adjusted_flat_args,
        maybe_subclass_meta,
        fw_metadata,
        aot_config,
        fw_compiler,
        is_inference=False,
        num_fw_outs_saved_for_bw=num_fw_outs_saved_for_bw,
    )


def _aot_stage2b_bw_compile(
    bw_module: torch.fx.GraphModule,
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    fwd_output_strides: list[tuple[IntLikeType, ...] | None] | None,
    num_symints_saved_for_bw: int,
    aot_config: AOTConfig,
    # pyrefly: ignore [implicit-any]
    bw_compiler: Callable,
    # pyrefly: ignore [implicit-any]
) -> tuple[AutogradLazyBackwardCompileInfo, Callable | None]:
    """
    Compile the backward graph. Returns:
    - the placeholder list for the backward graph
    - the compiled backward function
    """
    with torch.no_grad():
        # NB: It's important to compile backwards ahead of time, as this may
        # add extra guards which we need to apply to the Dynamo cache at
        # forwards
        with track_graph_compiling(aot_config, "backward"), torch._C._DisableAutocast():
            placeholder_list = fx_placeholder_vals(bw_module)

            # saved activations can have different stride to eager if
            # the compiler does layout optimization. We should restride the
            # tensor passed in for compiling the backward graph using the
            # saved tensor's stride.
            # Guard on truthiness (not `is not None`): TracingContext.report_output_strides()
            # yields [] on non-Inductor backends.
            if fwd_output_strides:
                inner_fw_layout = compiled_fw_out_layout(
                    fw_metadata, maybe_subclass_meta, include_saved=True
                )
                inner_bw_layout = compiled_bw_in_layout(
                    fw_metadata, maybe_subclass_meta
                )
                saved_strides = inner_fw_layout.extract(
                    inner_fw_layout.saved_tensors(), fwd_output_strides
                )
                for i, inductor_stride in zip(
                    inner_bw_layout.saved_tensors().indices(), saved_strides
                ):
                    ph_arg = placeholder_list[i]
                    if not isinstance(ph_arg, torch.Tensor) or inductor_stride is None:
                        continue

                    # Inductor can choose a different layout for a saved activation
                    # than the backward graph's placeholder has. This comparison must
                    # not specialize ph_arg's dynamic dims, which is why it is
                    # proof-only: statically_known_true consults the shape env's
                    # replacements and value ranges, and uses hints only to
                    # disprove, so it installs no guard and an incidental match at
                    # the current sizes is not mistaken for equality. A stride
                    # inductor genuinely specialized still compares equal, while
                    # s1 vs align(s1) correctly does not. inductor_stride may be
                    # symbolic, see set_tracing_context_output_strides.
                    stride_different = any(
                        not statically_known_true(ph_stride == inductor_stride[k])
                        for k, ph_stride in enumerate(ph_arg.stride())
                    )

                    if stride_different:
                        # Note that here we use the stride inductor chose to restride
                        # a FakeTensor. Under dynamic shapes that stride can be
                        # symbolic, since config.pad_dynamic_shapes lets inductor pad
                        # a symbolically-shaped buffer. It has to stay symbolic here:
                        # resolving it against the current hint bakes that constant
                        # into the backward graph and breaks every later call whose
                        # dynamic size differs.
                        #
                        # A solution that decide stride order based on inductor's
                        # stride and then apply that stride order to
                        # the FakeTensor does not work smoothly since some
                        # tensor's layout is not 'dense'. E.g. mixnet_l has a
                        # tensor with size [8, 64, 112, 112] and strides
                        # (2408448, 1, 21504, 192). The solution mentioned will
                        # decide a stride of (802816, 1, 7168, 64) for this
                        # tensor which is wrong.

                        ph_size = ph_arg.size()

                        placeholder_list[i] = ph_arg.as_strided(
                            ph_size, inductor_stride
                        )
            compiled_bw_func = None
            graph_name = get_aot_graph_name()
            if (
                num_symints_saved_for_bw > 0
                or aot_config.force_non_lazy_backward_lowering
            ):
                try:
                    # See Note: [Backward graph lazy lowering]
                    with torch._subclasses.fake_tensor.unset_fake_temporarily():
                        # If bw_module contains lifted constants, they will be real tensors stored as
                        # GraphModule. Deepcopying tensors under fake mode is not supported and will
                        # raise when attempting to set storage.
                        bw_module_copy = copy.deepcopy(bw_module)
                    with dynamo_timed(
                        "aot_call_bw_compiler", log_pt2_compile_event=True
                    ):
                        compiled_bw_func = bw_compiler(bw_module_copy, placeholder_list)
                    del bw_module_copy
                except Exception as e:
                    if aot_config.force_non_lazy_backward_lowering:
                        raise
                    exc = e
                    trace_structured(
                        "artifact",
                        metadata_fn=lambda: {
                            "name": "eager_compile_backwards_failure",
                            "encoding": "string",
                        },
                        payload_fn=lambda: "\n".join(
                            traceback.format_exception(
                                type(exc), exc, exc.__traceback__
                            )
                        ),
                    )
                    log.warning(
                        "failed to eagerly compile backwards for dynamic, suppressing in case backwards not needed",
                        exc_info=True,
                    )
            # Outside the try: a wrapper raising is a consumer bug, not a
            # backward-lowering failure, and must not be reported as one.
            if compiled_bw_func is not None:
                check_bundled_output_code(compiled_bw_func, aot_config)
                compiled_bw_func = maybe_wrap_compiled_graph(
                    compiled_bw_func, "backward", graph_name=graph_name
                )
            # Compiled autograd will run the bw_module in the backward pass,
            # so recompilation need happen anyway if the backward pass is ever
            # called.
            #
            # The reason we do the GraphModule recompilation here is because
            # the lazy recompilation will cause issue in the backward pass
            # with compiled autograd.
            #
            # Do the _LazyGraphModule.force_recompile here rather than when
            # bw_module is first generated by the partitioner because the bw_module.recompile
            # may be called in some code path later and cause the _LazyGraphModule.forward
            # becomes the lazy version again. One example is when dynamic shape is enabled
            # upfront, the bw_compiler will be called above which can cause extra
            # graph module recompilation on bw_module.
            if torch._dynamo.compiled_autograd.in_compiled_autograd_region:
                from torch.fx._lazy_graph_module import _LazyGraphModule

                _LazyGraphModule.force_recompile(bw_module)

            saved_context = TracingContext.try_get()
            saved_compile_context = CompileContext.try_get()

            lazy_backward_info = AutogradLazyBackwardCompileInfo(
                # pyrefly: ignore [bad-argument-type]
                bw_module,
                placeholder_list,
                saved_context,
                saved_compile_context,
            )

            return lazy_backward_info, compiled_bw_func


def aot_stage2_autograd(
    aot_state: AOTState,
    aot_graph_capture: AOTGraphCapture,
    # pyrefly: ignore [implicit-any]
    partition_fn: Callable,
    # pyrefly: ignore [implicit-any]
    fw_compiler: Callable,
    # pyrefly: ignore [implicit-any]
    bw_compiler: Callable,
) -> DispatchReturn:
    """
    Autograd logic. Generates a joint graph, partitions it, manipulates the input with various wrappers,
    and returns a wrapped torch.autograd.Function with a forward and backward.
    """

    fx_g = aot_graph_capture.graph_module
    maybe_subclass_meta = aot_graph_capture.maybe_subclass_meta
    fw_metadata = aot_state.fw_metadata
    aot_config = aot_state.aot_config

    CompileEventLogger.try_add_pt2_compile("backend_compile", dispatch_mode="autograd")
    joint_graph_str = _log_joint_graph(fx_g, aot_config)

    _apply_tensorify_python_scalars(fx_g)

    with dynamo_timed("aot_partition", log_pt2_compile_event=True):
        (
            fw_module,
            bw_module,
            num_fw_outs_saved_for_bw,
            num_symints_saved_for_bw,
            _indices_of_inps_to_detach,
            adjusted_flat_args,
        ) = _aot_stage2a_partition(
            fx_g,
            aot_graph_capture.updated_flat_args,
            maybe_subclass_meta,
            fw_metadata,
            aot_config,
            partition_fn,
        )

    min_cut_info_str = getattr(fx_g.graph, "_min_cut_info_str", None)

    fw_module_str, bw_module_str = _log_fw_bw_graphs(
        fw_module, bw_module, maybe_subclass_meta, fw_metadata, aot_config
    )

    fwd_output_strides, compiled_fw_func, fw_out_layout = _aot_stage2b_fw_compile(
        fw_module,
        adjusted_flat_args,
        maybe_subclass_meta,
        fw_metadata,
        num_fw_outs_saved_for_bw,
        aot_config,
        fw_compiler,
    )

    lazy_backward_info, compiled_bw_func = _aot_stage2b_bw_compile(
        bw_module,
        maybe_subclass_meta,
        fw_metadata,
        fwd_output_strides,
        num_symints_saved_for_bw,
        aot_config,
        bw_compiler,
    )

    try_save_cache_entry, entry = _cache_autograd_info(
        aot_config,
        aot_state.flat_args,
        compiled_fw_func,
        compiled_bw_func,
        fw_module_str,
        bw_module_str,
        joint_graph_str,
        aot_graph_capture.wrappers,
        maybe_subclass_meta,
        fw_metadata,
        num_fw_outs_saved_for_bw,
        _indices_of_inps_to_detach,
        num_symints_saved_for_bw,
        bw_module,
        min_cut_info_str,
    )

    return _aot_stage2c_make_autograd_function(
        aot_config,
        aot_state.flat_args,
        fw_metadata,
        maybe_subclass_meta,
        aot_graph_capture.wrappers,
        compiled_fw_func,
        compiled_bw_func,
        bw_compiler,
        lazy_backward_info,
        try_save_cache_entry,  # type: ignore[arg-type]
        entry,  # type: ignore[arg-type]
        _indices_of_inps_to_detach,
        num_symints_saved_for_bw,
        fw_out_layout=fw_out_layout,
    )


def _aot_stage2c_make_autograd_function(
    aot_config: AOTConfig,
    flat_args: list[Any],
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
    wrappers: list[CompilerWrapper],
    compiled_fw_func: Callable[..., Any],
    compiled_bw_func: Callable[..., Any] | None,
    # pyrefly: ignore [implicit-any]
    bw_compiler: Callable,
    lazy_backward_info: AutogradLazyBackwardCompileInfo | None,
    try_save_cache_entry: Callable[..., Any],
    entry: GenericAOTAutogradResult[Any, Any] | None,
    _indices_of_inps_to_detach: list[int],
    num_symints_saved_for_bw: int,
    *,
    fw_out_layout: ForwardOutputLayout | None = None,
) -> DispatchReturn:
    backward_state_indices = [
        idx for idx, x in enumerate(flat_args) if isinstance(x, BackwardState)
    ]
    if len(backward_state_indices) > 1:
        raise AssertionError(
            f"expected at most 1 backward_state_index, got {len(backward_state_indices)}"
        )

    disable_amp = torch._C._is_any_autocast_enabled()
    compile_spec = AOTDispatchAutogradCompileSpec(
        compiled_fw_func=compiled_fw_func,
        compiled_bw_func=compiled_bw_func,
        maybe_subclass_meta=maybe_subclass_meta,
        num_symints_saved_for_bw=num_symints_saved_for_bw,
        backward_state_indices=backward_state_indices,
        disable_amp=disable_amp,
        indices_of_inps_to_detach=_indices_of_inps_to_detach,
        lazy_backward_info=lazy_backward_info,
        bw_compiler=bw_compiler,
        aot_config=aot_config,
        fw_metadata=fw_metadata,
        try_save_cache_entry=try_save_cache_entry,
    )

    debug_assert_wrapper: DebugAssertWrapper | None = None
    if config.debug_assert:
        flat_requires_grad: list[bool | None] = [
            a.requires_grad if isinstance(a, Tensor) else None for a in flat_args
        ]
        debug_assert_wrapper = DebugAssertWrapper(flat_requires_grad=flat_requires_grad)

    return apply_outer_post_compile_wrappers(
        compiled_fw_func,
        wrappers,
        aot_config,
        fw_metadata=fw_metadata,
        autograd_compile_spec=compile_spec,
        serializable_entry=entry,
        debug_assert_wrapper=debug_assert_wrapper,
        fw_out_layout=fw_out_layout,
    )


def _cache_autograd_info(
    aot_config: AOTConfig,
    flat_args: list[Any],
    compiled_fw_func: Callable[..., Any],
    compiled_bw_func: Callable[..., Any] | None,
    fw_module_str: str | None,
    bw_module_str: str | None,
    joint_graph_str: str | None,
    wrappers: list[CompilerWrapper],
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    num_fw_outs_saved_for_bw: int,
    _indices_of_inps_to_detach: list[int],
    num_symints_saved_for_bw: int,
    bw_module: torch.fx.GraphModule | None,
    min_cut_info_str: str | None,
) -> tuple[
    GenericAOTAutogradResult[Any, Any] | None,
    Callable[..., Any],
]:
    backward_state_indices = [
        idx for idx, x in enumerate(flat_args) if isinstance(x, BackwardState)
    ]
    if len(backward_state_indices) > 1:
        raise AssertionError(
            f"expected at most 1 backward_state_index, got {len(backward_state_indices)}"
        )

    make_runtime_safe(fw_metadata, maybe_subclass_meta)

    try_save_cache_entry: Callable[..., Any] | None = None
    entry: GenericAOTAutogradResult[Any, Any] | None = None

    if aot_config.cache_info is not None:
        forward_time_taken_ns = time.time_ns() - aot_config.cache_info.start_time_ns

        # NB: aot_config here is technically not needed as an argument: we could just
        # close over aot_config.cache_info, since aot_config never changes.
        # But closing over random variables is confusing IMO, so I'm leaving it.
        def try_save_cache_entry(
            compiled_bw_func: Callable[..., Any],
            bw_module: torch.fx.GraphModule,
            _fw_metadata: ViewAndMutationMeta,
            aot_config: AOTConfig,
        ) -> GenericAOTAutogradResult[Any, Any] | None:
            cache_info = aot_config.cache_info

            if cache_info is not None and _should_save_cache(
                compiled_fw_func, compiled_bw_func
            ):
                if forward_time_taken_ns is None:
                    raise AssertionError("forward_time_taken_ns must not be None")
                # TODO: technically, AOTAutograd does a *little* bit of post processing work
                # in the backward that isn't measured here. But it's small enough that it's not worth
                # the complexity of threading a bunch of times through the code, so we
                # use the compiled_bw_func's inductor compile time instead.
                # It's possible this changes in the future, in which case we should
                # update backward_time_taken_ns to be more inclusive
                backward_time_taken_ns = getattr(compiled_bw_func, "_time_taken_ns", 0)

                aot_forward_graph_str: str | None = fw_module_str
                aot_backward_graph_str: str | None = bw_module_str
                aot_joint_graph_str: str | None = joint_graph_str
                guards_expr = AOTAutogradCache.generate_guards_expression(cache_info)

                entry = AOTAutogradCache.make_entry(
                    compiled_fw_func,  # type: ignore[arg-type]
                    compiled_bw_func,  # type: ignore[arg-type]
                    aot_joint_graph_str,
                    aot_forward_graph_str,
                    aot_backward_graph_str,
                    _fw_metadata,
                    wrappers,
                    maybe_subclass_meta,
                    num_fw_outs_saved_for_bw,
                    _indices_of_inps_to_detach,
                    forward_time_taken_ns,
                    backward_time_taken_ns,
                    sanitized_aot_config=aot_config.to_cacheable(),
                    guards_expr=guards_expr,
                    backward_state_indices=backward_state_indices,
                    num_symints_saved_for_bw=num_symints_saved_for_bw,
                    serialized_bw_module=serialize_graph_module(bw_module),
                    min_cut_info_str=min_cut_info_str,
                )
                AOTAutogradCache.save(
                    cache_info.cache_key,
                    entry,
                    remote=should_use_remote_autograd_cache(),
                )
                return entry
            return None

        if compiled_bw_func is not None:
            # If we already compiled the backward, we save its cache entry now
            if bw_module is None:
                raise AssertionError(
                    "bw_module must not be None when compiled_bw_func is not None"
                )
            entry = try_save_cache_entry(
                compiled_bw_func,
                bw_module,
                fw_metadata,
                aot_config,  # type: ignore[arg-type]
            )
            try_save_cache_entry = None

    return try_save_cache_entry, entry  # type: ignore[return-value]


def _aot_stage2b_compile_forward_or_inference(
    fw_module: torch.fx.GraphModule,
    adjusted_flat_args: list[Any],
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    # pyrefly: ignore [implicit-any]
    compiler: Callable,
    *,
    is_inference: bool,
    num_fw_outs_saved_for_bw: int | None = None,
    # pyrefly: ignore [implicit-any]
) -> tuple[list[tuple[IntLikeType, ...] | None] | None, Callable, ForwardOutputLayout]:
    """
    Compile the forward or inference graph. Returns:
    - the output strides of the forward graph
    - the compiled forward/inference function
    - the post-wrapper ForwardOutputLayout

    Args:
        fw_module: The forward graph module to compile
        adjusted_flat_args: Flattened arguments after adjustments
        maybe_subclass_meta: Metadata for tensor subclasses
        fw_metadata: View and mutation metadata
        aot_config: AOT configuration
        is_inference: If True, compile for inference; if False, compile for forward (autograd)
        num_fw_outs_saved_for_bw: Number of forward outputs saved for backward (required if not is_inference)

    Before compiling, we run pre_compile for the following wrappers:
    - FakifiedOutWrapper
    - FunctionalizedRngRuntimeWrapper
    After compiling, we run post_compile for the following wrappers:
    - EffectTokensWrapper
    - AOTDispatchSubclassWrapper
    - FunctionalizedRngRuntimeWrapper
    - FakifiedOutWrapper
    """

    # Validation
    if not is_inference and num_fw_outs_saved_for_bw is None:
        raise ValueError(
            "num_fw_outs_saved_for_bw must be provided when is_inference=False"
        )

    # Determine grad context, autocast context, and tracking mode.
    if is_inference:
        grad_ctx: Any = nullcontext
        autocast_ctx: Any = (
            torch._C._DisableAutocast
            if torch._C._is_any_autocast_enabled()
            else nullcontext
        )
        tracking_mode: str = "inference"
    else:
        grad_ctx = torch.no_grad
        autocast_ctx = torch._C._DisableAutocast
        tracking_mode = "forward"

    with grad_ctx(), autocast_ctx(), track_graph_compiling(aot_config, tracking_mode):
        # Setup wrappers
        fakified_out_wrapper = FakifiedOutWrapper()
        fakified_out_wrapper.pre_compile(
            fw_module, adjusted_flat_args, aot_config, fw_metadata=fw_metadata
        )

        # Initialize RNG wrapper based on mode
        functionalized_rng_wrapper = FunctionalizedRngRuntimeWrapper(
            return_new_outs=is_inference
        )

        # Add RNG states for forward mode only
        if not is_inference and fw_metadata.num_graphsafe_rng_states > 0:
            index = fw_metadata.graphsafe_rng_state_index
            if index is None:
                raise AssertionError(
                    "fw_metadata.graphsafe_rng_state_index must not be None when num_graphsafe_rng_states > 0"
                )
            device = fw_metadata.graphsafe_rng_device
            if device is None:
                raise AssertionError(
                    "fw_metadata.graphsafe_rng_device must not be None when num_graphsafe_rng_states > 0"
                )
            rng_states = [
                get_default_generator(device).clone_state()
                for _ in range(fw_metadata.num_graphsafe_rng_states)
            ]
            adjusted_flat_args.extend(rng_states)  # type: ignore[arg-type]

        # On inference paths, create_functionalized_rng_ops_wrapper already
        # appended (fwd_seed, fwd_base_offset) to updated_flat_args during
        # Stage 1 tracing; calling pre_compile again would double-append them.
        if not is_inference:
            functionalized_rng_wrapper.pre_compile(
                fw_module, adjusted_flat_args, aot_config, fw_metadata=fw_metadata
            )

        if config.debug_assert:
            fw_in_layout = compiled_fw_in_layout(
                fw_metadata, maybe_subclass_meta, include_graphsafe_rng=not is_inference
            )
            fw_in_layout.check_len(adjusted_flat_args)
            fw_in_layout.check_len(fw_module.graph.find_nodes(op="placeholder"))

        # Set tracing context
        tracing_context = torch._guards.TracingContext.try_get()
        prev_fw_out_layout = None
        if tracing_context is not None:
            tracing_context.fw_metadata = _get_inner_meta(
                maybe_subclass_meta, fw_metadata
            )
            prev_fw_out_layout = tracing_context.fw_out_layout
            tracing_context.fw_out_layout = compiled_fw_out_layout(
                fw_metadata, maybe_subclass_meta, include_saved=not is_inference
            )

        try:
            if config.enable_complex_wrapper:
                from .complex_decomposition import decompose_complex_in_graph

                fw_module = decompose_complex_in_graph(
                    fw_module, adjusted_flat_args, aot_config.decompositions
                )

            graph_name = get_aot_graph_name()
            with (
                TracingContext.report_output_strides() as fwd_output_strides,
                dynamo_timed("aot_call_fw_compiler", log_pt2_compile_event=True),
            ):
                # pyrefly: ignore[not-callable]
                compiled_fw_func = compiler(fw_module, adjusted_flat_args)
        finally:
            if tracing_context is not None:
                tracing_context.fw_out_layout = prev_fw_out_layout
        check_bundled_output_code(compiled_fw_func, aot_config)
        compiled_fw_func = maybe_wrap_compiled_graph(
            compiled_fw_func,
            "inference" if is_inference else "forward",
            graph_name=graph_name,
        )

        # Make boxed if needed
        if not getattr(compiled_fw_func, "_boxed_call", False):
            compiled_fw_func = make_boxed_func(compiled_fw_func)

        # Set forward output strides if needed
        if fakified_out_wrapper.needs_post_compile:
            fakified_out_wrapper.set_fwd_output_strides(fwd_output_strides)  # type: ignore[arg-type]

        # Apply post-compile wrappers
        compiled_fw_func, fw_out_layout = apply_fw_post_compile_wrappers(
            compiled_fw_func,
            aot_config,
            fw_metadata=fw_metadata,
            maybe_subclass_meta=maybe_subclass_meta,
            is_inference=is_inference,
            num_fw_outs_saved_for_bw=num_fw_outs_saved_for_bw,
            functionalized_rng_wrapper=functionalized_rng_wrapper,
            fakified_out_wrapper=fakified_out_wrapper,
        )

        return fwd_output_strides, compiled_fw_func, fw_out_layout
