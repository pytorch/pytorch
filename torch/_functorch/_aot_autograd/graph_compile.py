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
import itertools
import logging
import time
import traceback
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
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
from torch.fx.passes._tensorify_python_scalars import tensorify_python_scalars
from torch.multiprocessing.reductions import StorageWeakRef
from torch.types import IntLikeType
from torchgen.utils import dataclass_repr

from .. import config
from ._partitioner_invoke_subgraph import (
    _has_invoke_subgraph_node,
    run_joint_graph_passes_on_hops,
)
from ._saved_tensors_hooks import (
    _get_saved_tensor_hook_context,
    maybe_inline_graph_saved_tensors_hooks,
)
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
    DummyAOTInput,
    DummyAOTOutput,
    ForwardTokenAOTInput,
    ForwardTokenAOTOutput,
    InputMutationAOTOutput,
    IntermediateBaseAOTOutput,
    MetadataMutationAOTOutput,
    PhiloxForwardBaseOffsetAOTInput,
    PhiloxForwardSeedAOTInput,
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
    FwIn,
    FwOut,
)
from .logging_utils import get_aot_graph_name, track_graph_compiling
from .runtime_wrappers import (
    _should_disable_saved_tensors_hooks,
    AOTDedupeWrapper,
    AOTDispatchAutograd,
    AOTDispatchAutogradCompileSpec,
    AOTSyntheticBaseWrapper,
    apply_fw_post_compile_wrappers,
    AutogradLazyBackwardCompileInfo,
    CompilerWrapper,
    DebugAssertWrapper,
    FakifiedOutWrapper,
    FunctionalizedRngRuntimeWrapper,
    make_runtime_safe,
    post_compile,
    pre_compile,
    RuntimeWrapper,
    SerializableCompiledFunction,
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
from .subclass_utils import compute_inner_input_info_from_subclass_meta
from .utils import (
    _get_inner_meta,
    _is_fwd_rng_state,
    _is_fwd_seed_offset,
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


zip = strict_zip

log = logging.getLogger(__name__)
aot_joint_log = getArtifactLogger(__name__, "aot_joint_graph")
aot_graphs_log = getArtifactLogger(__name__, "aot_graphs")

aten = torch.ops.aten

# Returns a Callable and a ViewAndMutationMeta.
# Currently, only export needs the ViewAndMutationMeta after this function.
# TODO: Refactor this
DispatchReturn = tuple[Callable[..., Any], ViewAndMutationMeta]

# Not used in this file, but imported from it elsewhere. An `__all__` would change what `import *` gives.
_REEXPORTS = (_get_saved_tensor_hook_context,)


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
) -> Callable:
    return _aot_stage2b_compile_forward_or_inference(
        fw_module,
        updated_flat_args,  # type: ignore[arg-type]
        maybe_subclass_meta,
        fw_metadata,
        aot_config,
        inference_compiler,
        is_inference=True,
    )[1]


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

    compiled_fw = _aot_stage2b_inference_compile(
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
) -> DispatchReturn:
    if entry is not None:
        compiled_fw = SerializableCompiledFunction(compiled_fw, lambda: entry)

    disable_amp = torch._C._is_any_autocast_enabled()
    compiled_fn = RuntimeWrapper(
        indices_of_inps_to_detach=[],
        trace_joint=False,
        disable_amp=disable_amp,
    ).post_compile(
        compiled_fw,
        aot_config,
        runtime_metadata=fw_metadata,
    )

    compiled_fn = post_compile(
        wrappers, compiled_fn, aot_config, runtime_metadata=fw_metadata
    )
    return compiled_fn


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
    *,
    maybe_subclass_meta: SubclassMeta | None,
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


def _classify_saved_for_bw_node(node: Any) -> FwOut:
    """Return the canonical saved FwOut segment for a forward output node."""
    if isinstance(node, torch.fx.Node):
        if is_sym_node(node):
            return FwOut.SAVED_SYMINTS
        if is_opaque_node(node):
            return FwOut.SAVED_OPAQUE
        if node.meta.get("saved_tensor_with_no_vc_check", False):
            return FwOut.SAVED_TENSORS_NO_VC
    return FwOut.SAVED_TENSORS_VC


def _scan_saved_for_bw_counts(
    fw_outs_saved_for_bw: Sequence[Any],
) -> tuple[int, int, int, int]:
    """Classify saved-for-backward forward outputs into (vc, no_vc, opaque, symints)."""
    counts = {
        FwOut.SAVED_TENSORS_VC: 0,
        FwOut.SAVED_TENSORS_NO_VC: 0,
        FwOut.SAVED_OPAQUE: 0,
        FwOut.SAVED_SYMINTS: 0,
    }
    for n in fw_outs_saved_for_bw:
        counts[_classify_saved_for_bw_node(n)] += 1
    return (
        counts[FwOut.SAVED_TENSORS_VC],
        counts[FwOut.SAVED_TENSORS_NO_VC],
        counts[FwOut.SAVED_OPAQUE],
        counts[FwOut.SAVED_SYMINTS],
    )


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
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    # pyrefly: ignore [implicit-any]
    partition_fn: Callable,
) -> tuple[torch.fx.GraphModule, torch.fx.GraphModule, int]:
    inner_meta = _get_inner_meta(maybe_subclass_meta, fw_metadata)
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
        n for n in fw_module.graph.find_nodes(op="placeholder") if _is_fwd_rng_state(n)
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


_SAVED_FW_OUT_SEGMENTS = (
    FwOut.SAVED_TENSORS_VC,
    FwOut.SAVED_TENSORS_NO_VC,
    FwOut.SAVED_OPAQUE,
    FwOut.SAVED_SYMINTS,
)

_SAVED_FW_OUT_DESC_CLS: dict[
    FwOut, type[SavedForBackwardsAOTOutput | SavedForBackwardsNoVcCheckAOTOutput]
] = {
    FwOut.SAVED_TENSORS_VC: SavedForBackwardsAOTOutput,
    FwOut.SAVED_TENSORS_NO_VC: SavedForBackwardsNoVcCheckAOTOutput,
    FwOut.SAVED_OPAQUE: SavedForBackwardsAOTOutput,
    FwOut.SAVED_SYMINTS: SavedForBackwardsAOTOutput,
}


def _unwrap_output_desc(desc: object) -> object:
    unwrapped = desc
    while isinstance(unwrapped, _SUBCLASS_OUTPUT_WRAPPERS):
        unwrapped = unwrapped.base
    return unwrapped


def _validate_saved_fw_segment_order(
    fw_layout: ForwardOutputLayout,
    outputs: Sequence[Any],
    *,
    context: str,
) -> None:
    for seg in _SAVED_FW_OUT_SEGMENTS:
        for i, out in zip(fw_layout[seg].indices(), fw_layout.extract(seg, outputs)):
            actual = _classify_saved_for_bw_node(out)
            if actual is not seg:
                raise AssertionError(
                    f"{context} {i} ({out!r}) classified as "
                    f"FwOut.{actual.name}, expected FwOut.{seg.name} ({fw_layout!r})"
                )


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
    _validate_saved_fw_segment_order(fw_layout, outputs, context="Forward output")
    descs = output_node.meta.get("desc")
    if descs is None:
        return
    if not isinstance(descs, (list, tuple)):
        raise AssertionError(
            f"Expected forward output desc to be a list or tuple, got {type(descs)}"
        )
    fw_layout.check_len(descs)
    for seg in fw_layout.segments:
        expected = _FW_OUT_EXPECTED_DESCS[seg]
        for desc in fw_layout.extract(seg, descs):
            if desc is None:
                continue
            unwrapped = _unwrap_output_desc(desc)
            if not isinstance(unwrapped, expected):
                raise AssertionError(
                    f"Descriptor {desc!r} (unwrapped: {unwrapped!r}) in "
                    f"FwOut.{seg.name} does not match expected {expected}"
                )


def _categorize_saved_tensors_for_backward(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    maybe_subclass_meta: SubclassMeta | None,
    fw_metadata: ViewAndMutationMeta,
    num_inner_fwd_outputs: int,
) -> tuple[int, int]:
    inner_meta = _get_inner_meta(maybe_subclass_meta, fw_metadata)
    fw_outs = next(iter(fw_module.graph.find_nodes(op="output"))).args[0]
    # we only need to bookkeep the symints that are saved for bw, not any symints
    # the user forward might have returned in its own output
    fw_outs_saved_for_bw = fw_outs[num_inner_fwd_outputs:]
    num_fw_outs_saved_for_bw = len(fw_outs_saved_for_bw)

    # Forward graph primal inputs mapped to their index in
    # CompiledFunction.forward's args (excluding leading FW_TOKENS and trailing
    # GRAPHSAFE_RNG / RNG_SEED_OFFSET). With tensor-subclass inputs the graph's
    # inputs are unwrapped, and only the plain tensor inputs have an arg of
    # their own.
    placeholders = fw_module.graph.find_nodes(op="placeholder")
    fw_in_layout = compiled_fw_in_layout(
        fw_metadata, maybe_subclass_meta, include_graphsafe_rng=True
    )
    if len(placeholders) != fw_in_layout.total:
        raise AssertionError(
            f"forward graph placeholder count ({len(placeholders)}) != "
            f"{fw_in_layout!r} total ({fw_in_layout.total})"
        )
    placeholders = fw_in_layout.extract(FwIn.PRIMALS, placeholders)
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
        seg = _classify_saved_for_bw_node(node)
        if seg is FwOut.SAVED_SYMINTS:
            num_symints_saved_for_bw += 1
        elif seg is FwOut.SAVED_OPAQUE:
            num_opaque_objects_saved_for_bw += 1
        else:
            # See Note [Activations with no version counter checks in eager]
            # Count tensors saved with no version counter check (stashed on ctx
            # rather than via save_for_backward); mutually exclusive with symints
            # and opaque objects.
            if seg is FwOut.SAVED_TENSORS_NO_VC:
                num_tensors_saved_with_no_vc_check += 1
            if "val" in node.meta:
                val = node.meta["val"]
                if not isinstance(val, torch.Tensor):
                    raise AssertionError(
                        f"expected saved tensor node {node.name!r} to have Tensor val, "
                        f"got {type(val)}"
                    )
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
                    for dim, size in enumerate(val.shape)
                    if not isinstance(size, int)
                }
                if dynamic_dims:
                    fw_metadata.dynamic_saved_tensors_idxs[
                        len(saved_tensor_is_graph_input) - 1
                    ] = dynamic_dims
            else:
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
                    maybe_subclass_meta,
                    fw_metadata,
                    aot_config,
                    partition_fn,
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
                    maybe_subclass_meta,
                    fw_metadata,
                    num_inner_fwd_outputs,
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
) -> tuple[list[tuple[IntLikeType, ...] | None] | None, Callable]:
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


def _restride_saved_tensors_for_backward(
    placeholder_list: list[Any],
    saved_strides: Sequence[tuple[IntLikeType, ...] | None],
    bw_saved_tensor_indices: range,
) -> None:
    """
    Saved activations can have different stride to eager if the compiler does
    layout optimization. Restride, in place, the placeholder values that are
    used to compile the backward graph to the strides of the saved tensors.
    """
    for i, inductor_stride in zip(bw_saved_tensor_indices, saved_strides):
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

            placeholder_list[i] = ph_arg.as_strided(ph_size, inductor_stride)


def _compile_backward_eagerly(
    bw_module: torch.fx.GraphModule,
    placeholder_list: list[Any],
    aot_config: AOTConfig,
    bw_compiler: Callable[..., Any],
) -> Callable[..., Any] | None:
    """
    Compile the backward graph now instead of on its first call, see Note:
    [Backward graph lazy lowering]. Returns None if that fails and
    aot_config.force_non_lazy_backward_lowering is off.
    """
    compiled_bw_func = None
    graph_name = get_aot_graph_name()
    try:
        # See Note: [Backward graph lazy lowering]
        with torch._subclasses.fake_tensor.unset_fake_temporarily():
            # If bw_module contains lifted constants, they will be real tensors stored as
            # GraphModule. Deepcopying tensors under fake mode is not supported and will
            # raise when attempting to set storage.
            bw_module_copy = copy.deepcopy(bw_module)
        with dynamo_timed("aot_call_bw_compiler", log_pt2_compile_event=True):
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
                traceback.format_exception(type(exc), exc, exc.__traceback__)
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
    return compiled_bw_func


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
                _restride_saved_tensors_for_backward(
                    placeholder_list,
                    saved_strides,
                    inner_bw_layout.saved_tensors().indices(),
                )
            compiled_bw_func = None
            if (
                num_symints_saved_for_bw > 0
                or aot_config.force_non_lazy_backward_lowering
            ):
                compiled_bw_func = _compile_backward_eagerly(
                    bw_module, placeholder_list, aot_config, bw_compiler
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

    fwd_output_strides, compiled_fw_func = _aot_stage2b_fw_compile(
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
    compiled_fn = AOTDispatchAutograd.post_compile(compile_spec)

    if entry is not None:
        compiled_fn = SerializableCompiledFunction(compiled_fn, lambda: entry)

    if config.debug_assert:
        flat_requires_grad: list[bool | None] = [
            a.requires_grad if isinstance(a, Tensor) else None for a in flat_args
        ]
        compiled_fn = DebugAssertWrapper(
            flat_requires_grad=flat_requires_grad
        ).post_compile(compiled_fn, aot_config, runtime_metadata=fw_metadata)

    compiled_fn = post_compile(
        wrappers,
        compiled_fn,
        aot_config,
        runtime_metadata=fw_metadata,
    )
    return compiled_fn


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


_NON_PRIMAL_FW_IN_DESCS = (
    ForwardTokenAOTInput,
    PhiloxForwardSeedAOTInput,
    PhiloxForwardBaseOffsetAOTInput,
)

_RNG_SEED_OFFSET_SLOTS = (
    (PhiloxForwardSeedAOTInput, "fwd_seed"),
    (PhiloxForwardBaseOffsetAOTInput, "fwd_base_offset"),
)


def _debug_validate_fw_input_layout(
    fw_module: torch.fx.GraphModule,
    adjusted_flat_args: Sequence[Any],
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
    *,
    is_inference: bool,
) -> None:
    """Validate compiled forward/inference input arity and segment alignment under debug_assert.

    Checks:
    1. Both ``adjusted_flat_args`` and ``fw_module`` placeholders match
       ``compiled_fw_in_layout(...).total``.
    2. Segment placement of ``FW_TOKENS`` (when ``desc`` is present),
       ``PRIMALS`` (rejecting forward-token / Philox seed-offset descriptors
       and ``fwd_rng_state`` / ``fwd_seed`` / ``fwd_base_offset`` names, and
       comparing tensor ``(dtype, ndim, shape)`` against ``adjusted_flat_args``
       without installing symbolic guards), ``GRAPHSAFE_RNG`` (training), and
       positional ``(seed, offset)`` in ``RNG_SEED_OFFSET``.

    Does not catch:
    - swaps between two primals with identical dtype and shape,
    - non-Tensor primals (e.g. ``SymInt`` / opaque), placeholders missing
      ``meta["val"]``, or a Tensor swapped with a non-Tensor,
    - moved tokens when placeholder ``desc`` metadata is absent,
    - swapped or foreign desc-less nodes in ``RNG_SEED_OFFSET`` during inference
      (``is_inference=True`` skips the name fallback),
    - ``FW_TOKENS`` or ``RNG_SEED_OFFSET`` slots tagged with ``DummyAOTInput``,
    - values in the non-primal segments of ``adjusted_flat_args`` (length-checked only).
    """
    mode = "inference" if is_inference else "forward"
    fw_in_layout = compiled_fw_in_layout(
        fw_metadata, maybe_subclass_meta, include_graphsafe_rng=not is_inference
    )
    if len(adjusted_flat_args) != fw_in_layout.total:
        raise AssertionError(
            f"{mode} adjusted_flat_args length ({len(adjusted_flat_args)}) != "
            f"{fw_in_layout!r} total ({fw_in_layout.total})"
        )
    placeholders = fw_module.graph.find_nodes(op="placeholder")
    if len(placeholders) != fw_in_layout.total:
        raise AssertionError(
            f"{mode} graph placeholder count ({len(placeholders)}) != "
            f"{fw_in_layout!r} total ({fw_in_layout.total})"
        )
    for p in fw_in_layout.extract(FwIn.FW_TOKENS, placeholders):
        desc = p.meta.get("desc")
        if desc is not None and not isinstance(
            desc, (ForwardTokenAOTInput, DummyAOTInput)
        ):
            raise AssertionError(
                f"{mode} placeholder {p.name!r} in FwIn.FW_TOKENS has unexpected "
                f"desc {desc!r} ({fw_in_layout!r})"
            )
    primal_phs = fw_in_layout.extract(FwIn.PRIMALS, placeholders)
    primal_args = fw_in_layout.extract(FwIn.PRIMALS, adjusted_flat_args)
    for slot_idx, (p, arg) in enumerate(zip(primal_phs, primal_args)):
        desc = p.meta.get("desc")
        if (
            _is_fwd_rng_state(p)
            or _is_fwd_seed_offset(p)
            or isinstance(desc, _NON_PRIMAL_FW_IN_DESCS)
        ):
            raise AssertionError(
                f"{mode} placeholder {p.name!r} (desc={desc!r}) in FwIn.PRIMALS "
                f"belongs to a non-primal segment ({fw_in_layout!r})"
            )
        p_val = p.meta.get("val")
        if (
            isinstance(p_val, torch.Tensor)
            and isinstance(arg, torch.Tensor)
            and p_val is not arg
        ):
            if (
                p_val.dtype != arg.dtype
                or p_val.ndim != arg.ndim
                or not all(
                    statically_known_true(a == b)
                    for a, b in zip(p_val.shape, arg.shape)
                )
            ):
                raise AssertionError(
                    f"{mode} primal slot {slot_idx} mismatch: placeholder {p.name!r} "
                    f"({p_val.dtype}, shape={tuple(p_val.shape)}) != example arg "
                    f"({arg.dtype}, shape={tuple(arg.shape)}) ({fw_in_layout!r})"
                )
    if FwIn.GRAPHSAFE_RNG in fw_in_layout:
        for p in fw_in_layout.extract(FwIn.GRAPHSAFE_RNG, placeholders):
            if not _is_fwd_rng_state(p):
                raise AssertionError(
                    f"{mode} placeholder {p.name!r} in FwIn.GRAPHSAFE_RNG is not a "
                    f"fwd_rng_state placeholder ({fw_in_layout!r})"
                )
    rng_phs = fw_in_layout.extract(FwIn.RNG_SEED_OFFSET, placeholders)
    for slot_idx, p in enumerate(rng_phs):
        expected_desc_cls, expected_substr = _RNG_SEED_OFFSET_SLOTS[slot_idx]
        desc = p.meta.get("desc")
        if desc is not None:
            if not isinstance(desc, (expected_desc_cls, DummyAOTInput)):
                raise AssertionError(
                    f"{mode} placeholder {p.name!r} at FwIn.RNG_SEED_OFFSET[{slot_idx}] "
                    f"has desc {desc!r}, expected {expected_desc_cls.__name__} "
                    f"({fw_in_layout!r})"
                )
        elif not is_inference and expected_substr not in str(p.target):
            # Standard inference graphs attach PhiloxForward*AOTInput descs (and
            # use make_fx fake_signature argN_M names rather than fwd_seed/fwd_base_offset).
            raise AssertionError(
                f"{mode} placeholder {p.name!r} at FwIn.RNG_SEED_OFFSET[{slot_idx}] "
                f"is not a {expected_substr} placeholder ({fw_in_layout!r})"
            )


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
) -> tuple[list[tuple[IntLikeType, ...] | None] | None, Callable]:
    """
    Compile the forward or inference graph. Returns:
    - the output strides of the forward graph
    - the compiled forward/inference function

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
    - FunctionalizedRngRuntimeWrapper (forward/autograd only; on inference with
      functionalization enabled, Stage 1 tracing already appended seed/offset)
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

        # On inference paths, Stage 1 create_functionalized_rng_ops_wrapper
        # already appended (fwd_seed, fwd_base_offset) to updated_flat_args;
        # calling pre_compile again would double-append them. pre_compile is
        # stateless (post_compile runs on a fresh instance inside
        # apply_fw_post_compile_wrappers).
        if not is_inference:
            FunctionalizedRngRuntimeWrapper().pre_compile(
                fw_module, adjusted_flat_args, aot_config, fw_metadata=fw_metadata
            )

        if config.debug_assert:
            _debug_validate_fw_input_layout(
                fw_module,
                adjusted_flat_args,
                fw_metadata,
                maybe_subclass_meta,
                is_inference=is_inference,
            )

        # Set tracing context
        tracing_context = torch._guards.TracingContext.try_get()
        if tracing_context is not None:
            tracing_context.fw_metadata = _get_inner_meta(
                maybe_subclass_meta, fw_metadata
            )

        if config.enable_complex_wrapper:
            from .complex_decomposition import decompose_complex_in_graph

            fw_module = decompose_complex_in_graph(
                fw_module, adjusted_flat_args, aot_config.decompositions
            )

        graph_name = get_aot_graph_name()
        layout_ctx = (
            TracingContext.patch(
                fw_out_layout=compiled_fw_out_layout(
                    fw_metadata, maybe_subclass_meta, include_saved=not is_inference
                )
            )
            if tracing_context is not None
            else nullcontext()
        )
        with (
            layout_ctx,
            TracingContext.report_output_strides() as fwd_output_strides,
            dynamo_timed("aot_call_fw_compiler", log_pt2_compile_event=True),
        ):
            # pyrefly: ignore[not-callable]
            compiled_fw_func = compiler(fw_module, adjusted_flat_args)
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
        compiled_fw_func = apply_fw_post_compile_wrappers(
            compiled_fw_func,
            aot_config,
            fw_metadata=fw_metadata,
            maybe_subclass_meta=maybe_subclass_meta,
            is_inference=is_inference,
            num_fw_outs_saved_for_bw=num_fw_outs_saved_for_bw,
        )
        compiled_fw_func = fakified_out_wrapper.post_compile(
            compiled_fw_func,
            aot_config,
            runtime_metadata=fw_metadata,
        )

        return fwd_output_strides, compiled_fw_func
