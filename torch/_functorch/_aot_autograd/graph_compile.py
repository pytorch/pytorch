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
import operator
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
import torch.utils._pytree as pytree
import torch.utils.dlpack
from torch import Tensor
from torch._custom_class_base import CustomClassBase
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
from torch._library.fake_class_registry import FakeScriptObject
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
from torch.fx.passes.reinplace import _get_view_type, _ViewType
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
    _storage_refs,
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
    ForwardTokenAOTInput,
    PlainAOTOutput,
    TangentAOTInput,
)
from .graph_capture import aot_dispatch_autograd_graph, aot_dispatch_base_graph
from .input_output_analysis import (
    _storage_overlap_partition,
    _use_storage_overlap_partition_guard,
    storage_overlap_partition_guard,
)
from .logging_utils import get_aot_graph_name, track_graph_compiling
from .runtime_wrappers import (
    _should_disable_saved_tensors_hooks,
    AOTDedupeWrapper,
    AOTDispatchAutograd,
    AOTDispatchAutogradCompileSpec,
    AOTDispatchSubclassWrapper,
    AOTSyntheticBaseWrapper,
    AutogradLazyBackwardCompileInfo,
    CompilerWrapper,
    DebugAssertWrapper,
    EffectTokensWrapper,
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
    SavedTensorInputAlias,
    SubclassMeta,
    TraceFn,
    ViewAndMutationMeta,
)
from .subclass_utils import (
    compute_inner_input_info_from_subclass_meta,
    compute_inner_mutated_inp_indices_from_subclass_meta,
)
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

    user_fw_outs = fw_outs[: fw_metadata.num_forward]
    saved_tensors = fw_outs[fw_metadata.tensors_saved_for_backwards_slice]

    fw_donated_buffer = collect_fw_donated_buffer_idxs(
        fw_ins,
        user_fw_outs,
        bw_outs,
        saved_tensors,
    )

    if fw_metadata.num_symints_saved_for_bw is None:
        raise AssertionError("fw_metadata.num_symints_saved_for_bw must not be None")
    return [fw_metadata.num_symints_saved_for_bw + i for i in fw_donated_buffer]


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


def _get_input_alias_base(node: torch.fx.Node) -> torch.fx.Node | None:
    view_node = node
    if node.target is operator.getitem and isinstance(node.args[0], torch.fx.Node):
        view_node = node.args[0]
        if _get_view_type(view_node.target) is not _ViewType.MultiOutputView:
            return None
    elif _get_view_type(node.target) is not _ViewType.SingleOutputView:
        return None
    base = view_node.args[0]
    return base if isinstance(base, torch.fx.Node) else None


def _mark_saved_tensor_grad_masks(
    gm: GraphModule, num_fwd_outputs: int, meta: ViewAndMutationMeta
) -> None:
    from ..partitioners import (
        _extract_fwd_bwd_outputs,
        _get_backward_dependencies,
        _has_tag_is_backward,
        _has_tag_is_forward,
        _METADATA_ONLY_OPS,
    )

    # Record eager checks before CSE can merge reads from different backward
    # nodes and before a checked sibling can promote an unchecked stash.
    num_tangents = len(meta.traced_tangents_descs)
    if num_tangents < 2 and sum(info.requires_grad for info in meta.input_info) < 2:
        return
    primals = [n for n in gm.graph.find_nodes(op="placeholder") if _is_primal(n)]
    primals = primals[len(meta.tokens) :]
    if len(primals) != len(meta.input_info):
        return
    owners = {n: n for n in primals if isinstance(n.meta.get("val"), Tensor)}
    if not any(
        isinstance(u.target, torch._ops.OpOverload) and u.target.is_view
        for inp in owners
        for u in inp.users
    ):
        return

    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        if node.is_impure():
            return
        if _has_tag_is_forward(node):
            base = _get_input_alias_base(node)
            if (
                base is not None
                and base in owners
                and not node.meta.get("saved_tensor_from_data_alias")
            ):
                owners[node] = owners[base]

    _, bwd, _, _ = _extract_fwd_bwd_outputs(gm, num_fwd_outputs=num_fwd_outputs)
    all_grads = sum(
        1 << i for i, info in enumerate(meta.input_info) if info.requires_grad
    )
    all_masks = all_grads, (1 << meta.num_forward_returns) - 1
    masks: dict[torch.fx.Node, tuple[int, int]] = {}
    for owner in primals:
        if owner.meta.get("custom_saved_tensor_uses"):
            masks[owner] = owner.meta.get("saved_tensor_grad_deps", all_masks)

    for grad in bwd:
        if grad in owners:
            masks[owners[grad]] = all_masks
    stashed_views: dict[torch.fx.Node, list[torch.fx.Node]] = defaultdict(list)
    for node in _get_backward_dependencies(bwd):
        if node.op != "call_function" or node in owners:
            continue
        if node.target in _METADATA_ONLY_OPS and is_sym_node(node):
            continue
        for inp in node.all_input_nodes:
            owner = owners.get(inp)
            if owner is None:
                continue
            if _has_tag_is_forward(node):
                # A forward read may produce an independent saved tensor.
                # Only charge it to the input if backward recomputes it.
                masks.setdefault(owner, (0, 0))
            elif node.meta.get("saved_tensor_with_no_vc_check"):
                continue
            elif "partitioner_tag" not in node.meta and inp.meta.get(
                "saved_tensor_with_no_vc_check"
            ):
                if inp is not owner:
                    stashed_views[inp].append(node)
            elif "partitioner_tag" not in node.meta and owner.meta.get(
                "custom_saved_tensor_uses"
            ):
                continue
            elif _has_tag_is_backward(node):
                args, outs = masks.get(owner, (0, 0))
                in_mask, out_mask = node.meta.get("saved_tensor_grad_deps", all_masks)
                masks[owner] = args | in_mask, outs | out_mask
            else:
                masks[owner] = all_masks
    for owner, (in_mask, out_mask) in masks.items():
        # Only returns that receive a tangent can trigger a check.
        if out_mask.bit_count() >= num_tangents:
            out_mask = 0
        if in_mask != all_grads or out_mask:
            owner.meta["saved_tensor_grad_mask"] = in_mask, out_mask

    # Give a view created and stashed inside a custom forward the same
    # separate backward alias as a stashed argument before no-op removal.
    for view, users in stashed_views.items():
        if "saved_tensor_grad_mask" not in owners[view].meta:
            continue
        with gm.graph.inserting_before(min(users)):
            alias = gm.graph.call_function(aten.alias.default, (view,))
        alias.meta.update(view.meta, partitioner_tag="is_backward")
        for user in users:
            user.replace_input_with(view, alias)


def _is_data_alias(node: torch.fx.Node) -> bool:
    return node.meta.get("saved_tensor_from_data_alias", False) or any(
        target is torch._C._autograd._get_data_attr  # type: ignore[attr-defined]
        for _, target in node.meta.get("source_fn_stack", ())
    )


def _mark_saved_tensor_aliases(
    gm: GraphModule,
    num_fwd_outputs: int,
    fw_metadata: ViewAndMutationMeta | None = None,
) -> None:
    from ..partitioners import _extract_fwd_bwd_outputs, _has_tag_is_forward

    # Record .data and direct ctx saves before partitioning removes no-op views.
    has_data_alias = False
    stashed: set[torch.fx.Node] = set()
    for node in gm.graph.nodes:
        base = _get_input_alias_base(node) if has_data_alias or stashed else None
        if _is_data_alias(node) or (
            base is not None and base.meta.get("saved_tensor_from_data_alias")
        ):
            # Accessing .data after unpacking a checked save still checks it.
            if _has_tag_is_forward(node):
                node.meta["saved_tensor_from_data_alias"] = True
                has_data_alias = True
            else:
                node.meta.pop("saved_tensor_from_data_alias", None)
        if node.meta.get("saved_tensor_with_no_vc_check") or base in stashed:
            stashed.add(node)

    if fw_metadata is not None:
        _mark_saved_tensor_grad_masks(gm, num_fwd_outputs, fw_metadata)
    if not has_data_alias and not stashed:
        return

    fwd, bwd, _, _ = _extract_fwd_bwd_outputs(gm, num_fwd_outputs=num_fwd_outputs)
    _resolve_saved_tensor_checks(bwd, stashed)
    _preserve_stashed_reads(gm.graph, fwd, bwd, stashed)


def _resolve_saved_tensor_checks(
    bwd_outputs: list[torch.fx.Node], stashed: set[torch.fx.Node]
) -> None:
    # A checked use wins when a view is also saved directly on ctx.
    from ..partitioners import _get_backward_dependencies, _has_tag_is_forward

    data_inputs: set[torch.fx.Node] = set()

    def checked_inputs(node: torch.fx.Node) -> Generator[torch.fx.Node, None, None]:
        if is_sym_node(node) or node.meta.get("saved_tensor_with_no_vc_check"):
            return
        if node.meta.get("saved_tensor_from_data_alias"):
            while (base := _get_input_alias_base(node)) is not None:
                node = base
            if node.op == "placeholder":
                data_inputs.add(node)
            return

        forward = _has_tag_is_forward(node)
        base = _get_input_alias_base(node) if forward else None
        inputs = [base] if base is not None else node.all_input_nodes
        for inp in inputs:
            if forward and base is None and inp in stashed:
                continue
            if inp.meta.get("saved_tensor_with_no_vc_check"):
                # The custom backward interpreter has no partitioner tag.
                # Its directly returned gradients are backward aliases.
                if "partitioner_tag" not in node.meta or not _has_tag_is_forward(inp):
                    continue
                inp.meta["saved_tensor_with_no_vc_check"] = False
            yield inp

    checked = _get_backward_dependencies(bwd_outputs, checked_inputs)
    for node in data_inputs:
        if node not in checked:
            node.meta["saved_tensor_from_data_alias"] = True


def _preserve_stashed_reads(
    graph: torch.fx.Graph,
    fwd_outputs: list[torch.fx.Node],
    bwd_outputs: list[torch.fx.Node],
    stashed: set[torch.fx.Node],
) -> None:
    from ..partitioners import (
        _get_backward_dependencies,
        _has_tag_is_forward,
        _has_tag_must_be_in_forward,
        _METADATA_ONLY_OPS,
        _pin_mutable_input_read,
    )

    # A caller write also changes .data, without bumping its independent counter.
    caller_owned: set[StorageWeakRef] = set()
    for node in itertools.chain(graph.find_nodes(op="placeholder"), fwd_outputs):
        caller_owned.update(_storage_refs(node))

    live: set[torch.fx.Node] = set()
    for node in reversed(graph.nodes):
        data_alias = node.meta.get("saved_tensor_from_data_alias")
        if not data_alias and "saved_tensor_with_no_vc_check" not in node.meta:
            continue
        if caller_owned.isdisjoint(_storage_refs(node)):
            continue
        live.add(node)
        if data_alias:
            stashed.add(node)
        if not node.meta.get("saved_tensor_with_no_vc_check"):
            continue
        # Min-cut may save a view's base. Never exempt a different user.
        base = _get_input_alias_base(node)
        if node.target is aten.alias.default and not _has_tag_is_forward(node):
            # A no-op view can disappear before partitioning. Only the
            # original input stash sees a subsequent set_ on the caller.
            node.meta["stashed_graph_input"] = base is not None and _is_primal(base)
        if base is not None and base.users.keys() == {node}:
            base.meta.setdefault("saved_tensor_with_no_vc_check", True)

    # Keep forward snapshots and defer live reads until after the caller's write.
    for node in _get_backward_dependencies(bwd_outputs):
        if (
            node.op != "call_function"
            or node.target in _METADATA_ONLY_OPS
            or is_sym_node(node)
        ):
            continue
        if _has_tag_is_forward(node):
            if _get_view_type(node.target) is _ViewType.NonView and any(
                inp in stashed for inp in node.all_input_nodes
            ):
                _pin_mutable_input_read(node)
        elif not _has_tag_must_be_in_forward(node) and any(
            inp in live for inp in node.all_input_nodes
        ):
            node.meta["partitioner_tag"] = "must_be_in_backward"


def _partition_joint_graph_into_fw_bw(
    fx_g: torch.fx.GraphModule,
    joint_inputs: list[Any] | tuple[list[Any], list[Any]],
    inner_meta: ViewAndMutationMeta,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    # pyrefly: ignore [implicit-any]
    partition_fn: Callable,
) -> tuple[torch.fx.GraphModule, torch.fx.GraphModule, int]:
    # See Note: [Partitioner handling for Subclasses, Part 1]
    # See Note: [Recomputing subclass mutation handling]
    mutated_inp_runtime_indices = compute_inner_mutated_inp_indices_from_subclass_meta(
        fw_metadata, inner_meta
    )
    num_tokens = len(fw_metadata.tokens)
    num_inner_fwd_outputs = (
        len(mutated_inp_runtime_indices)
        + inner_meta.num_outputs
        + inner_meta.num_intermediate_bases
        + inner_meta.num_outputs_rng_offset
        + num_tokens  # See Note [Side-Effectful Tokens in AOTAutograd]
    )

    _mark_saved_tensor_aliases(
        fx_g, num_inner_fwd_outputs, fw_metadata if inner_meta is fw_metadata else None
    )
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


def _saved_tensor_grad_readers(graph: torch.fx.Graph, num_symints: int) -> list[int]:
    from ..partitioners import _METADATA_ONLY_OPS

    # Use the partitioned backward so saved snapshots stop the dependency
    # walk, while recomputation still reads the original input.
    deps: dict[torch.fx.Node, int] = defaultdict(int)
    for i, grad in enumerate(pytree.tree_leaves(graph.output_node().args[0])):
        if grad is not None:
            deps[grad] |= 1 << i
    for node in reversed(graph.nodes):
        if node.op != "call_function" or node not in deps:
            continue
        # The compiled backward still computes discarded gradients. Don't
        # feed changed values to indexing, custom operators or side effects.
        readers = deps[node]
        target = node.target
        value = node.meta.get("val")
        if target in _METADATA_ONLY_OPS and is_sym_node(node):
            continue
        if not (
            isinstance(target, torch._ops.OpOverload)
            and target.namespace in ("aten", "prims")
            and isinstance(value, Tensor)
            and value.dtype.is_floating_point
            and (
                torch.Tag.pointwise in target.tags
                or torch.Tag.reduction in target.tags
                or _get_input_alias_base(node) is not None
                or target in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default)
            )
        ):
            readers = -1  # Propagate an unsafe use through every union below.
        for inp in node.all_input_nodes:
            deps[inp] |= readers
    return [deps[n] for n in graph.find_nodes(op="placeholder")[num_symints:]]


def _zeroable_saved_tensors(graph: torch.fx.Graph, num_symints: int) -> set[int]:
    # A discarded output still contributes to the compiled backward. A zero
    # cotangent alone is insufficient (0 * NaN is NaN). Permit zeroing a save
    # only for a product or mask with that cotangent and additive accumulation.
    aten = torch.ops.aten

    def preserves_zero(node: torch.fx.Node) -> bool:
        # Reductions and scaling can occur on either side of the product.
        if node.target in (
            aten.sum.default,
            aten.sum.dim_IntList,
            aten.neg.default,
            aten._to_copy.default,
            torch.ops.prims.convert_element_type.default,
        ):
            return True
        divide = node.target in (aten.div.Scalar, aten.div.Tensor)
        if not divide and node.target not in (aten.mul.Scalar, aten.mul.Tensor):
            return False
        if len(node.args) != 2:
            return False
        scale = node.args[1]
        if isinstance(scale, torch.fx.Node):
            scale = scale.meta.get("val")
        value = node.meta.get("val")
        if not isinstance(value, Tensor) or not value.dtype.is_floating_point:
            return False
        if divide and (type(scale) is int or isinstance(scale, torch.SymInt)):
            return statically_known_true(scale != 0)
        if type(scale) is not int and type(scale) is not float:
            return False
        info = torch.finfo(value.dtype)
        if divide:
            # A large divisor preserves zero even if it rounds to infinity.
            return info.tiny <= abs(scale) < torch.inf
        return abs(scale) <= info.max

    cotangents: set[torch.fx.Node] = set()
    for node in graph.nodes:
        if isinstance(node.meta.get("desc"), TangentAOTInput) or (
            node.op == "call_function"
            and (
                _get_input_alias_base(node) in cotangents
                or (preserves_zero(node) and node.args[0] in cotangents)
                # Multiple returned losses can feed the same backward node.
                or (
                    node.target is aten.add.Tensor
                    and not node.kwargs
                    and all(
                        isinstance(arg, torch.fx.Node) and arg in cotangents
                        for arg in node.args
                    )
                )
            )
        ):
            cotangents.add(node)
        elif node.target in (aten.scalar_tensor.default, aten.full.default):
            # Inductor lowers the zero branch of where to full([], 0).
            fill = node.args[-1] if node.args else None
            if type(fill) in (int, float) and fill == 0:
                cotangents.add(node)

    additive = {graph.output_node()}
    products: set[torch.fx.Node] = set()
    for node in reversed(graph.nodes):
        if node.op != "call_function" or node.target is aten.as_strided.default:
            continue
        # A zero replacement preserves the saved sizes and strides. Its
        # storage offset may change.
        if node.target in (
            aten.sym_size.int,
            aten.sym_numel.default,
            aten.sym_stride.int,
        ):
            products.add(node)
            continue
        view = _get_input_alias_base(node) is not None
        if (
            view
            and not node.meta.get("saved_tensor_with_no_vc_check")
            and node.users.keys() <= products
        ):
            products.add(node)
        if not node.users.keys() <= additive:
            continue
        if (
            view
            or preserves_zero(node)
            or (node.target is aten.add.Tensor and "alpha" not in node.kwargs)
        ):
            additive.add(node)
        elif node.target in (aten.mul.Tensor, aten.mm.default, aten.bmm.default):
            if any(inp in cotangents for inp in node.all_input_nodes):
                products.add(node)
        elif (
            node.target is aten.where.self
            and len(node.args) == 3
            and all(inp in cotangents for inp in node.args[1:])
        ):
            products.add(node)
    saved = graph.find_nodes(op="placeholder")[num_symints:]
    return {i for i, n in enumerate(saved) if n.users.keys() <= products}


def _categorize_saved_tensors_for_backward(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    inner_meta: ViewAndMutationMeta,
    fw_metadata: ViewAndMutationMeta,
    num_inner_fwd_outputs: int,
) -> tuple[int, int]:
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
    placeholders = placeholders[len(fw_metadata.tokens) :]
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
    saved_tensor_is_graph_input: list[bool] = []
    saved_tensor_inputs_mutated_in_bw: dict[int, int] = {}
    saved_tensor_input_alias_indices: list[SavedTensorInputAlias] = []
    unwrapped_input_idx = {
        node: i for i, node in enumerate(placeholders) if _is_primal(node)
    }

    def input_alias_index(node: torch.fx.Node | None) -> SavedTensorInputAlias:
        if node is not None and "stashed_graph_input" in node.meta:
            while (base := _get_input_alias_base(node)) is not None:
                node = base
            if "saved_tensor_grad_mask" in node.meta:
                return unwrapped_input_idx.get(node)
            return None
        while node is not None:
            if node.meta.get("saved_tensor_with_no_vc_check"):
                return None
            if node.meta.get("saved_tensor_from_data_alias"):
                return "data"
            if node.op == "placeholder":
                return unwrapped_input_idx.get(node)
            node = _get_input_alias_base(node)
        return None

    for idx, node in enumerate(fw_outs_saved_for_bw):
        if is_sym_node(node):
            num_symints_saved_for_bw += 1
        elif is_opaque_node(node):
            num_opaque_objects_saved_for_bw += 1
        elif isinstance(node, torch.fx.Node) and "val" in getattr(node, "meta", {}):
            if is_fake_tensor(node.meta["val"]):
                if node.name in bw_copy_dsts and node.name in input_idx:
                    saved_tensor_inputs_mutated_in_bw[
                        len(saved_tensor_is_graph_input)
                    ] = input_idx[node.name]
                # If the saved_tensor is a view, a graph intermediate,
                # and returned from the autograd.Function output, we need to
                # detach() it to prevent a reference cycle. Record
                # if the saved_tensor is a graph input here to help.
                saved_tensor_is_graph_input.append(
                    node.op == "placeholder"
                    or node.meta.get("stashed_graph_input", False)
                )
                saved_tensor_input_alias_indices.append(input_alias_index(node))
                # record dynamic tensor activations
                dynamic_dims: set[int] = {
                    dim
                    for dim, size in enumerate(node.meta["val"].shape)
                    if not isinstance(size, int)
                }
                if dynamic_dims:
                    fw_metadata.dynamic_saved_tensors_idxs[idx] = dynamic_dims
            elif isinstance(node.meta["val"], (FakeScriptObject, CustomClassBase)):
                num_opaque_objects_saved_for_bw += 1
        else:
            saved_tensor_is_graph_input.append(False)
            saved_tensor_input_alias_indices.append(None)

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

    # See Note [Activations with no version counter checks in eager]
    # Count tensors saved with no version counter check.
    # These are tensors that were stashed on ctx (e.g., ctx.x = x) rather than
    # via save_for_backward in an autograd.Function.
    # The partitioner sorts these to be at the end of saved_values.
    num_tensors_saved_with_no_vc_check = sum(
        1
        for node in fw_outs_saved_for_bw
        if isinstance(node, torch.fx.Node)
        and node.meta.get("saved_tensor_with_no_vc_check", False)
    )
    for meta in (fw_metadata, inner_meta):
        meta.num_symints_saved_for_bw = num_symints_saved_for_bw
        meta.num_opaque_objects_saved_for_bw = num_opaque_objects_saved_for_bw
        meta.saved_tensor_is_graph_input = saved_tensor_is_graph_input
        meta.saved_tensor_inputs_mutated_in_bw = saved_tensor_inputs_mutated_in_bw
        meta.saved_tensor_input_alias_indices = saved_tensor_input_alias_indices
        meta.num_tensors_saved_with_no_vc_check = num_tensors_saved_with_no_vc_check

    fw_metadata.saved_tensor_grad_masks = {}
    safe_to_zero = None
    readers = None
    all_grads = 0
    num_checked = num_tensors_saved_for_bw - num_tensors_saved_with_no_vc_check
    live_inputs = set(saved_tensor_input_alias_indices[num_checked:])
    for i, owner in enumerate(saved_tensor_input_alias_indices[:num_checked]):
        if not isinstance(owner, int):
            continue
        # Keep a direct input checked unless a separate saved alias carries
        # the live ctx read and the checked consumer can be pruned.
        if saved_tensor_is_graph_input[i] and owner not in live_inputs:
            continue
        mask = placeholders[owner].meta.get("saved_tensor_grad_mask")
        if mask is None:
            continue
        if readers is None:
            readers = _saved_tensor_grad_readers(
                bw_module.graph, num_symints_saved_for_bw
            )
            all_grads = sum(
                1 << j
                for j, info in enumerate(fw_metadata.input_info)
                if info.requires_grad
            )
        if readers[i] < 0:
            continue
        args, outs = mask
        args |= readers[i]
        if args == all_grads:
            args = 0
        if outs:
            if safe_to_zero is None:
                safe_to_zero = _zeroable_saved_tensors(
                    bw_module.graph, num_symints_saved_for_bw
                )
            if i not in safe_to_zero:
                outs = 0
        if args or outs:
            fw_metadata.saved_tensor_grad_masks[i] = args, outs

    if torch._functorch.config.donated_buffer:
        fw_metadata.bw_donated_idxs = collect_bw_donated_buffer_idxs(
            fw_module,
            bw_module,
            inner_meta,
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
    inner_meta: ViewAndMutationMeta,
    fw_metadata: ViewAndMutationMeta,
) -> list[int]:
    # TODO: we should apply the below "detach inputs if their gradients are statically known to be None"
    # optimization even if we have subclass inputs/outputs (we do not handle this today).
    # Computing which our our inputs get None gradients is a bit more complicated,
    # if any of our inputs are subclasses. Why?
    # (a) we need to make sure that we call .detach() on the input subclasses, since autograd sees subclasses.
    # (b) The grad_outputs that we AOT computed in our backward graph are the desugared tensor tensors,
    #     so we need to figure out which subclass fw inputs they map to.
    if maybe_subclass_meta is not None:
        return []

    indices_of_inps_to_detach: list[int] = []

    # reversed() since we expect output at end of graph
    bw_output = next(reversed(bw_module.graph.find_nodes(op="output")))
    bw_outs = bw_output.args[0]

    num_backward_tokens = inner_meta.num_backward_tokens
    expected_bw_outs = (
        len(fw_metadata.input_info)
        + inner_meta.num_outputs_rng_offset
        + num_backward_tokens
    )
    if len(bw_outs) != expected_bw_outs:
        raise AssertionError(
            f"expected len(bw_outs) == {expected_bw_outs}, got {len(bw_outs)}"
        )

    bw_outs_no_rng_no_tokens = bw_outs
    if (inner_meta.num_outputs_rng_offset + num_backward_tokens) > 0:
        bw_outs_no_rng_no_tokens = bw_outs[
            : -(inner_meta.num_outputs_rng_offset + num_backward_tokens)
        ]
    if len(bw_outs_no_rng_no_tokens) != len(fw_metadata.input_info):
        raise AssertionError(
            f"expected len(bw_outs_no_rng_no_tokens) == {len(fw_metadata.input_info)}, "
            f"got {len(bw_outs_no_rng_no_tokens)}"
        )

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
                inner_meta,
                aot_config,
                inner_meta.static_input_indices,
            )
            num_fw_outs_saved_for_bw, num_symints_saved_for_bw = (
                _categorize_saved_tensors_for_backward(
                    fw_module,
                    bw_module,
                    inner_meta,
                    fw_metadata,
                    num_inner_fwd_outputs,
                )
            )

        _indices_of_inps_to_detach = _compute_indices_of_inps_to_detach(
            bw_module,
            maybe_subclass_meta,
            inner_meta,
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
    forward_saved_for_backwards_strides: list[tuple[IntLikeType, ...] | None],
    num_symints_saved_for_bw: int,
) -> None:
    """
    Saved activations can have different stride to eager if the compiler does
    layout optimization. Restride, in place, the placeholder values that are
    used to compile the backward graph to the strides of the saved tensors.
    """
    for i in range(len(placeholder_list)):
        ph_arg = placeholder_list[i]
        if not isinstance(ph_arg, torch.Tensor):
            continue

        inductor_stride = None
        # Per all_args calling convention
        j = i - num_symints_saved_for_bw
        if 0 <= j < len(forward_saved_for_backwards_strides):
            inductor_stride = forward_saved_for_backwards_strides[j]
        if inductor_stride is None:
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
            if fwd_output_strides is not None:
                inner_meta = _get_inner_meta(maybe_subclass_meta, fw_metadata)
                _restride_saved_tensors_for_backward(
                    placeholder_list,
                    fwd_output_strides[inner_meta.tensors_saved_for_backwards_slice],
                    num_symints_saved_for_bw,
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

        functionalized_rng_wrapper.pre_compile(
            fw_module, adjusted_flat_args, aot_config, fw_metadata=fw_metadata
        )

        # Set tracing context
        if tracing_context := torch._guards.TracingContext.try_get():
            tracing_context.fw_metadata = _get_inner_meta(
                maybe_subclass_meta, fw_metadata
            )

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
        compiled_fw_func = EffectTokensWrapper().post_compile(
            compiled_fw_func,
            aot_config,
            runtime_metadata=fw_metadata,
        )

        compiled_fw_func = AOTDispatchSubclassWrapper(
            fw_only=None,
            trace_joint=False,
            maybe_subclass_meta=maybe_subclass_meta,
            num_fw_outs_saved_for_bw=num_fw_outs_saved_for_bw,
        ).post_compile(
            compiled_fw_func,
            aot_config,
            runtime_metadata=fw_metadata,
        )

        compiled_fw_func = functionalized_rng_wrapper.post_compile(
            compiled_fw_func, aot_config, runtime_metadata=fw_metadata
        )

        compiled_fw_func = fakified_out_wrapper.post_compile(
            compiled_fw_func,
            aot_config,
            runtime_metadata=fw_metadata,
        )

        return fwd_output_strides, compiled_fw_func
