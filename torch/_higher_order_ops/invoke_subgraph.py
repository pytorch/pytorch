# mypy: allow-untyped-defs

import contextlib
import copy
import functools
import threading
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.utils._pytree as pytree
from torch._C import DispatchKey
from torch._dispatch.python import suspend_functionalization
from torch._higher_order_ops.utils import (
    _from_fun,
    _maybe_reenter_make_fx,
    clone_outputs_aliasing_inputs,
    FunctionalizeCtxWrapper,
    get_dummy_aot_autograd_config,
    HopInstance,
    prepare_fw_with_masks,
    redirect_to_mode,
    reenter_make_fx,
    register_fake,
    save_values_for_backward,
    saved_values,
    SubgraphCallableWrapper,
    validate_subgraph_args_types,
)
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import is_custom_class
from torch._ops import HigherOrderOperator
from torch._subclasses.functional_tensor import disable_functional_mode
from torch.amp.autocast_mode import (
    _autocast_state,
    _get_autocast_dtypes,
    _preserve_autocast_dtypes,
)
from torch.fx.experimental.proxy_tensor import (
    disable_proxy_modes_tracing,
    ProxyTorchDispatchMode,
    track_tensor_tree,
)
from torch.fx.graph_module import GraphModule
from torch.fx.immutable_collections import immutable_dict
from torch.fx.passes.runtime_assert import insert_deferred_runtime_asserts
from torch.utils._debug_mode import DebugMode
from torch.utils.checkpoint import _CachedTorchDispatchMode, _CachingTorchDispatchMode


invoke_subgraph_counter = 0


# Keep this list limited to configs with established region-local semantics: a
# key qualifies only if the decisions it drives (which kernels are generated
# and how they are tuned) are made while the region is compiled under its patch
# (graph passes, lowering, codegen), or are baked into the region's kernels'
# inductor_meta at codegen. Each entry notes where its value is consumed and
# any read outside the region's patch; check new keys the same way.
_SUPPORTED_NESTED_REGION_INDUCTOR_CONFIG_KEYS = frozenset(
    {
        # Read by the region's own scheduler. It only switches combo kernels on
        # or off: all other combo_kernel* and benchmark_combo_kernel settings,
        # e.g. combo_kernels_autotune, combo_kernel_max_distance and
        # combo_kernel_peak_memory_*, are not patchable per region and always
        # come from the enclosing compile.
        "combo_kernels",
        # Read per node while the region is lowered (GraphLowering).
        "fallback_by_default",
        # Read during lowering for GEMM autotuning choices, and baked into the
        # region's kernels' inductor_meta at codegen. Exception: when a kernel
        # is first autotuned, runtime/benchmarking.py reads the global value to
        # choose CUDA-graph timing (only with autotune_cudagraph_benchmarking).
        "max_autotune",
        # Read only during lowering, post-grad passes and scheduling for GEMM
        # autotuning choices; never baked into inductor_meta or read at runtime.
        # Unlike max_autotune, it does not affect pointwise/reduction tuning.
        "max_autotune_gemm",
        # Baked into the region's kernels' inductor_meta at codegen. The runtime
        # heuristics read max_autotune or this key to widen the configs tried
        # for pointwise, reduction, persistent and split reduction, and
        # foreach/combo kernels, so True costs compile and runtime for all of
        # them. False cannot turn off tuning that max_autotune enables, or
        # pointwise multi-config tuning that triton.autotune_pointwise enables.
        "max_autotune_pointwise",
        # Same, for the reduction families only; None follows
        # max_autotune_pointwise.
        "max_autotune_reduction",
        # Same, for the foreach heuristic (non-autotuned combo kernels) only;
        # None follows max_autotune_pointwise.
        "max_autotune_foreach",
    }
)


def _validate_nested_region_inductor_config_patches(
    patches: dict[str, Any] | None, direction: str | None = None
) -> None:
    if patches is None:
        return

    from torch._inductor import config as inductor_config

    for key in patches:
        if not hasattr(inductor_config, key):
            raise ValueError(
                f"Invalid inductor config key '{key}'. "
                "Available config keys can be found in torch._inductor.config"
            )
        if key not in _SUPPORTED_NESTED_REGION_INDUCTOR_CONFIG_KEYS:
            context = f"{direction} " if direction is not None else ""
            raise ValueError(
                f"Inductor config key '{key}' is not supported in {context}"
                "nested compile-region options"
            )


def _freeze_nested_region_inductor_config_patches(
    patches: dict[str, Any] | None,
) -> immutable_dict[str, Any] | None:
    if patches is None or isinstance(patches, immutable_dict):
        return patches
    return immutable_dict(patches)


# During the tracing of the joint graph, we construct this information. This is
# used to filter out grad_outs/tangents in the `backward` method of
# InvokeSubgraphAutogradOp.
@dataclass
class OutputMetadata:
    num_fw_outs: int | None = None
    indexes_with_symint: set[int] = field(default_factory=set)
    indexes_with_no_grad: set[int] = field(default_factory=set)


# This config will be stored in invoke_subgraph HOP node.meta["custom"]["nested_region_config"]
# as well as the subgraph's gm.meta["nested_region_config"].
@dataclass(frozen=True)
class NestedCompileRegionOptions:
    # A Callable that takes (gm, example_inputs, decompositions=None, **kwargs) as inputs.
    # Returns AOTCompiledArtifact
    fw_compiler: Callable | None = None
    bw_compiler: Callable | None = None

    # Note: [InvokeSubgraphHOP Partitioner]
    # If not None, add "partitioner" to HOP node meta.
    # If Callable, directly assign the callable, but the callable cannot be pickled
    # If str, the options are "default_partition" and "min_cut_rematerialization_partition".
    # The HOP joint graph will be partitioned using the corresponding functions in
    # torch/_functorch/partitioners.py
    partitioner: Callable | str | None = None

    # If it's None, we'll inherit the parent call's decompositions.
    # Otherwise, the nested region will use this decompositions.
    decompositions: dict[str, Any] | None = None

    # Immutable snapshot of the Inductor config patches to apply while compiling
    # this nested region. Also used for the backward unless
    # bw_inductor_config_patches replaces it.
    inductor_config_patches: dict[str, Any] | None = None

    # If set, an immutable snapshot of the full Inductor config for the backward
    # subgraph, used instead of inductor_config_patches (a replacement, not merged
    # with it), mirroring aot_autograd's separate fw_compiler/bw_compiler. If None,
    # the backward reuses the forward config.
    bw_inductor_config_patches: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        fw_patches = _freeze_nested_region_inductor_config_patches(
            self.inductor_config_patches
        )
        bw_patches = _freeze_nested_region_inductor_config_patches(
            self.bw_inductor_config_patches
        )
        object.__setattr__(
            self,
            "inductor_config_patches",
            fw_patches,
        )
        object.__setattr__(
            self,
            "bw_inductor_config_patches",
            bw_patches,
        )
        self.validate_inductor_config_patches()

    def validate_inductor_config_patches(self) -> None:
        _validate_nested_region_inductor_config_patches(
            self.inductor_config_patches, "forward"
        )
        _validate_nested_region_inductor_config_patches(
            self.bw_inductor_config_patches, "backward"
        )


def _unwrap_subgraph(fn):
    while isinstance(fn, SubgraphCallableWrapper):
        fn = fn.subgraph
    return fn


def _extract_nested_region_config(fn):
    """
    Extract the NestedCompileRegionOptions from the HOP subgraph gm.meta["nested_region_config"]
    """
    gm_to_compile = _unwrap_subgraph(fn)

    if (
        isinstance(gm_to_compile, torch.fx.GraphModule)
        and hasattr(gm_to_compile, "meta")
        and "nested_region_config" in gm_to_compile.meta
    ):
        if isinstance(
            gm_to_compile.meta["nested_region_config"], NestedCompileRegionOptions
        ):
            return gm_to_compile.meta["nested_region_config"].decompositions
    return None


def get_backward_nested_region_config(
    fw_config: NestedCompileRegionOptions | None,
) -> NestedCompileRegionOptions | None:
    """Region config for compiling the backward subgraph.

    When the region sets bw_inductor_config_patches, the backward compiles under
    it (a replacement for inductor_config_patches, not merged with it). Otherwise
    the forward config is reused unchanged, so the returned object is identical
    (callers rely on this identity to detect a distinct backward config).
    """
    if (
        isinstance(fw_config, NestedCompileRegionOptions)
        and fw_config.bw_inductor_config_patches is not None
    ):
        return replace(
            fw_config,
            inductor_config_patches=fw_config.bw_inductor_config_patches,
            bw_inductor_config_patches=None,
        )
    return fw_config


# Per-call id used by downstream graph passes to pair fw and bw
# invoke_subgraph HOP nodes (e.g. run_joint_graph_passes_on_hops). The
# autograd Function pushes the id around its fw and bw dispatches; the
# proxy-mode handler stamps it on the resulting FX nodes via
# meta["custom"]["call_id"].
_invoke_subgraph_call_state = threading.local()


def _next_invoke_subgraph_call_id() -> int:
    counter = getattr(_invoke_subgraph_call_state, "counter", 0)
    _invoke_subgraph_call_state.counter = counter + 1
    return counter


def _current_invoke_subgraph_call_id() -> int | None:
    return getattr(_invoke_subgraph_call_state, "current", None)


@contextlib.contextmanager
def _set_invoke_subgraph_call_id(call_id: int):
    prev = getattr(_invoke_subgraph_call_state, "current", None)
    _invoke_subgraph_call_state.current = call_id
    try:
        yield
    finally:
        _invoke_subgraph_call_state.current = prev


def warn_and_trace_duplicate_backward(
    identifier: str | None,
    suffix: int,
    bw_graph: torch.fx.GraphModule,
    num_primals: int,
    tangents: tuple[Any, ...],
) -> None:
    if suffix == 0:
        return

    from torch._dynamo.utils import warn_once
    from torch._logging import trace_structured

    placeholders = [node for node in bw_graph.graph.nodes if node.op == "placeholder"]
    tangent_summaries: list[dict[str, Any]] = []
    for idx, tangent in enumerate(tangents):
        summary: dict[str, Any] = {}
        backward_input_idx = num_primals + idx
        if backward_input_idx < len(placeholders):
            summary["backward_input_name"] = placeholders[backward_input_idx].name

        if not isinstance(tangent, torch.Tensor):
            summary["type"] = "non-Tensor"
            tangent_summaries.append(summary)
            continue

        summary.update(
            {
                "shape": [
                    int(s) if isinstance(s, int) else str(s) for s in tangent.shape
                ],
                "stride": [
                    int(s) if isinstance(s, int) else str(s) for s in tangent.stride()
                ],
                "dtype": str(tangent.dtype),
                "device": str(tangent.device),
            }
        )
        tangent_summaries.append(summary)

    warn_once(
        "invoke_subgraph traced multiple backward graphs for the same forward "
        f"identifier {identifier!r}. This usually means the incoming backward "
        "tangent metadata differs across backward invocations. This can happen "
        "when upstream backward formulas produce gradients with different "
        "layouts, aliases, or other tensor metadata. This can increase compile "
        "time and code size. Use tlparse and look for the "
        "invoke_subgraph_backward_duplicate artifact for tangent details."
    )
    trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "invoke_subgraph_backward_duplicate",
            "encoding": "json",
        },
        payload_fn=lambda: {
            "forward_identifier": identifier,
            "backward_identifier": f"bw_{identifier}_{suffix}",
            "new_variant_suffix": suffix,
            "num_variants_for_identifier": suffix + 1,
            "new_variant": {
                "backward_identifier": f"bw_{identifier}_{suffix}",
                "tangents": tangent_summaries,
            },
            "explanation": (
                "invoke_subgraph caches backward graphs by both the forward "
                "identifier and tangent metadata. Multiple backward variants "
                "for one forward identifier usually mean the backward tangents "
                "have different tensor metadata, commonly stride."
            ),
            "common_cause": (
                "This can happen when equivalent forward invocations receive backward "
                "tangents from different upstream formulas, or from the same "
                "formula with different input metadata. For example, an "
                "upstream backward may return a view, alias, slice, expanded "
                "tensor, or otherwise non-contiguous gradient whose metadata "
                "does not match the tangent seen by another use."
            ),
            "suggested_action": (
                "If the duplicate backward graph is undesirable, materialize a "
                "consistent tangent layout before the nested region backward. "
                "One model-level workaround is a custom autograd.Function whose "
                "forward returns the input and whose backward returns "
                "grad.contiguous()."
            ),
        },
    )


class InvokeSubgraphHOP(HigherOrderOperator):
    def __init__(self) -> None:
        # Invoke subgraph does not have any state, it is just a wrapper over a
        # subgraph, so we can safely cache the HOP.
        super().__init__("invoke_subgraph", cacheable=True)
        # This is used by the fake tensor cache key validator to extract the
        # subgraph and iterate over the nodes to find if all nodes are fake
        # tensor cacheable.
        self.subgraph_indexes = [
            0,
        ]

    # identifier is setup by upper part of the stack. This helps us in
    # identifying two invoke_subgraph calls have same subgraph.
    def __call__(
        self,
        subgraph: GraphModule | FunctionalizeCtxWrapper,
        identifier: str | None,
        *operands,
    ):
        if identifier is not None and not isinstance(identifier, str):
            raise AssertionError(
                f"identifier must be None or a string, got {type(identifier)}"
            )

        validate_subgraph_args_types(
            operands,
            extra_allowed_types=(torch.Generator, FakeScriptObject, type(None)),
            is_allowed=lambda o: is_custom_class(type(o)),
            hop_name="invoke_subgraph",
        )

        # pyrefly: ignore [missing-attribute]
        return super().__call__(subgraph, identifier, *operands)

    # pyrefly: ignore [bad-override]
    def gen_schema(self, subgraph, identifier, *operands):
        from torch._higher_order_ops.schema import HopSchemaGenerator
        from torch._higher_order_ops.utils import (
            check_input_alias_and_mutation_return_outputs,
            materialize_as_graph,
        )
        from torch._subclasses.functional_tensor import FunctionalTensor

        subgraph_decomp_table = _extract_nested_region_config(subgraph)
        # When the subgraph is a GraphModule whose captured buffers are
        # already FunctionalTensors (produced by an enclosing
        # FunctionalTensorMode, e.g. the non-strict export path or
        # ``run_decompositions`` on an ExportedProgram that preserved an
        # ``invoke_subgraph`` HOP), re-tracing through
        # ``materialize_as_graph`` would pop that mode via
        # ``_disable_current_modes`` and trigger "FunctionalTensor on its
        # own" when the inner trace touches the captured constants. In that
        # case the existing graph has already been functionalized by the
        # outer pass, so reuse it for schema / mutation analysis.
        gm: torch.fx.GraphModule | None = None
        if isinstance(subgraph, FunctionalizeCtxWrapper):
            candidate = subgraph.subgraph
        elif isinstance(subgraph, torch.fx.GraphModule):
            candidate = subgraph
        else:
            candidate = None
        bufs = (
            list(candidate.buffers())
            if isinstance(candidate, torch.fx.GraphModule)
            else []
        )
        if bufs and all(isinstance(buf, FunctionalTensor) for buf in bufs):
            gm = candidate
        if gm is None:
            gm = materialize_as_graph(
                subgraph, operands, subgraph_decomp_table=subgraph_decomp_table
            )

        schema_gen = HopSchemaGenerator(self)
        schema_gen.add_arg("subgraph", gm)
        schema_gen.add_arg("identifier", identifier)
        (
            _,
            _,
            _,
            mutated_inputs,
            outputs,
        ) = check_input_alias_and_mutation_return_outputs(gm)
        for idx, arg in enumerate(operands):
            schema_gen.add_arg(f"arg{idx}", arg, is_mutated=idx in mutated_inputs)
        for out in outputs:
            schema_gen.add_output(out)

        return schema_gen.gen_schema()


invoke_subgraph = InvokeSubgraphHOP()


def invoke_subgraph_infer(
    subgraph: GraphModule | FunctionalizeCtxWrapper,
    *operands,
):
    """Inference-only entrypoint for invoke_subgraph that auto-generates identifier.

    This is intended for use cases where we are building an inference graph and
    don't need the forward/backward caching that requires a stable identifier.
    The identifier is automatically computed based on the current proxy mode's
    tracer state.

    If no proxy mode is active, the subgraph is called directly.
    """
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    proxy_mode = get_proxy_mode()
    if proxy_mode is None:
        # No tracing active, just call the subgraph directly
        if getattr(subgraph, "_boxed_call", False):
            return subgraph(list(operands))
        else:
            return subgraph(*operands)

    from torch._dynamo.utils import get_unique_name_wrt

    # How exactly should we allocate names for the HOP invoke_subgraph we
    # are going to put into the graph?  This is a bit tricky.  In the
    # original design of invoke_subgraph, this HOP never shows up in the
    # wild: it is only generated Dynamo, so Dynamo can take sure of
    # ensuring it picks unique names in the context of the particular
    # Dynamo compilation.  However, these invoke_subgraph are different:
    # they live as Dynamo compiled code that can potentially get traced
    # multiple times!  If they get retraced several times in the same
    # trace, deduplication occurs; but if I make_fx a function f once,
    # and then do a separate new trace, there's no relationship between
    # these.  Additionally, we also want the name we put in the graph to
    # be deterministic, and for it to be indifferent to how many
    # unrelated invoke_subgraphs/make_fxs we've done, prior to THIS
    # particular make_fx.
    #
    # To satisfy all of these constraints, it's impossible to preallocate
    # a name before tracing actually goes through us (since those names
    # would have to all be unique even if a subgraph never gets used.)
    # So we allocate the subgraph a fresh name PER proxy mode, and then
    # consistently reuse it if it hits again.
    #
    # Note we do NOT do equality comparison subgraph, since it has
    # reference equality semantics.

    if subgraph in proxy_mode._invoke_subgraph_cache:
        name = proxy_mode._invoke_subgraph_cache[subgraph]
    else:
        name = get_unique_name_wrt(
            "invoke_subgraph",
            proxy_mode._invoke_subgraph_names,
            requires_suffix=True,
        )
        proxy_mode._invoke_subgraph_names.add(name)
        proxy_mode._invoke_subgraph_cache[subgraph] = name

    return invoke_subgraph(subgraph, name, *operands)


# Registers dispatches for SAC
redirect_to_mode(invoke_subgraph, _CachingTorchDispatchMode)
redirect_to_mode(invoke_subgraph, _CachedTorchDispatchMode)


def invoke_subgraph_placeholder(func, *args, **kwargs):
    if torch.compiler.is_dynamo_compiling():
        # This is just a placeholder for Dynamo to replace with invoke_subgraph
        raise RuntimeError("invoke_subgraph should not be called directly in Dynamo")

    if torch.compiler.is_exporting():
        # For non-strict export tracing, we still want to go through Dynamo

        def _invoke_subgraph_placeholder_wrapper(func, args, kwargs):
            return invoke_subgraph_placeholder(func, *args, **kwargs)

        from torch._higher_order_ops.utils import _hop_compile_and_call

        return _hop_compile_and_call(
            _invoke_subgraph_placeholder_wrapper, (func, args, kwargs)
        )

    return func(*args, **kwargs)


def mark_compile_region(
    fn=None,
    options: NestedCompileRegionOptions | None = None,
    max_reuse_entries: int = 8,
    reuse_hash_fn=None,
):
    """
    This wrapper instructs torch.compile to compile the wrapped region once and
    reuse the compiled artifact, instead of the usual way of aggressively
    inlining the function.

    Under the hood, it tells TorchDynamo to use InvokeSubgraph HOP for the
    region. For PyTorch eager, this is a no-op.

    Args:
        fn: The function to wrap
        options: Optional config to use for compiling the subgraph.
            Warning: this is an experimental feature under development and
            not ready for use yet.
        max_reuse_entries: Maximum number of reuse cache entries per function
            and autocast state before raising an error. If this limit is hit,
            guards keep failing across invocations and hierarchical compilation
            is not effective.
    """

    def wrap(func):
        def inner(*args, **kwargs):
            # Get the innermost function to avoid nested compile regions
            inner_func = func
            while hasattr(inner_func, "__marked_compile_region_fn__"):
                inner_func = inner_func.__marked_compile_region_fn__
            return invoke_subgraph_placeholder(inner_func, *args, **kwargs)

        inner.__marked_compile_region_fn__ = func  # type: ignore[attr-defined]
        func.__marked_compile_region_config__ = options  # type: ignore[attr-defined]
        func.__marked_compile_region_max_reuse_entries__ = max_reuse_entries  # type: ignore[attr-defined]
        func.__marked_compile_region_reuse_hash_fn__ = reuse_hash_fn  # type: ignore[attr-defined]

        return inner

    if fn:
        return wrap(fn)
    else:
        return wrap


def get_invoke_subgraph_cache():
    cache = None
    if tracing_ctx := torch._guards.TracingContext.try_get():
        cache = tracing_ctx.hop_dispatch_set_cache.get_cache(invoke_subgraph)
    return cache


# TODO (@anijain2305) - Delete this function when base_hop uses invoke_subgraph infra
def trace_joint_graph(fn, fw_inputs, fw_outputs):
    """
    Naively trace out a joint graph. This simplifies the reconstruction of joint
    graph in the min-cut partitioner later on.
    """
    from torch._functorch.aot_autograd import create_joint

    dummy_aot_config = get_dummy_aot_autograd_config()

    # This joint_fn is inserted as the backward graph as is. This simplifies the
    # min-cut partitioner work later on.
    #   Input signature - (*primals, *tangents)
    #   Output signature - (*grads, *fw_outs)
    # The output signature is deliberately kept grads first and fw_outs second.
    # Having grads first makes the min-cut partitioner HOP graph stitching
    # easier.
    def joint_fn(*primals_and_tangents):
        primals = primals_and_tangents[: len(fw_inputs)]
        tangents = primals_and_tangents[len(fw_inputs) :]

        fw_outs, grads = create_joint(
            prepare_fw_with_masks(fn), aot_config=dummy_aot_config
        )(primals, tangents)

        maybe_clone = clone_outputs_aliasing_inputs(primals_and_tangents)

        # return signature is deliberately kept (*grads, *fw_outs). This
        # simplifies partitioning work later on.
        return pytree.tree_map(maybe_clone, tuple(grads + list(fw_outs)))

    primals = list(fw_inputs)
    # This assumes that the tangent strides match fw_outputs strides. Check the
    # InvokeSubgraphAutogradOp backward op for the contiguous call.
    tangents = [_from_fun(out) for out in fw_outputs]

    joint_operands = primals + tangents

    return _maybe_reenter_make_fx(joint_fn)(*joint_operands)


# TODO (@anijain2305) - Delete this function when base_hop uses invoke_subgraph infra
def create_fw_bw_graph(subgraph, operands, grad_outputs=None):
    with suspend_functionalization(), disable_functional_mode():
        with disable_proxy_modes_tracing():
            # args are functional tensors, generate some example tensors
            fw_inputs = pytree.tree_map(_from_fun, operands)

            from torch._guards import detect_fake_mode

            fake_mode = detect_fake_mode(fw_inputs)
            context = (
                nullcontext()
                if fake_mode is None or fake_mode.shape_env is None
                else fake_mode.shape_env.ignore_fresh_unbacked_symbols()
            )

            with context:
                fw_outs = pytree.tree_map(_from_fun, subgraph(*fw_inputs))

            num_fw_outs = len(fw_outs)

            # Collect the indexes of none in the output to check that the grad
            # is None at the corresponding index in the backward. This check is
            # performed in the autograd.Function - InvokeSubgraphAutogradOp.
            # Also collect the indexes of no_grad in the output to filter out
            # the grad_outs in the `backward` method.
            output_metadata = OutputMetadata()

            output_metadata.num_fw_outs = num_fw_outs
            for idx, fw_out in enumerate(fw_outs):
                if isinstance(fw_out, torch.SymInt):
                    output_metadata.indexes_with_symint.add(idx)
                elif not fw_out.requires_grad:
                    output_metadata.indexes_with_no_grad.add(idx)

            if grad_outputs is None:
                # Infer grad_outputs to be the same properties as the fw_outputs
                # if they're not passed in
                # Although fw_outs are equivalent to grad_outputs for tracing
                # purposes, we have to carefully handle the None and fw_out that do
                # not have require_grad. At those indexes, we will have None in the
                # backward graph.
                grad_outputs = fw_outs
                grad_outputs = [grad for grad in grad_outputs if grad is not None]
                grad_outputs = [grad for grad in grad_outputs if grad.requires_grad]

                # Force grad_out to be contiguous. This is because at runtime,
                # grad_out could have different strides than fw_outs. So, we
                # force the grad_outs to be contiguous for both tracing and
                # runtime.
                grad_outputs = [grad.contiguous() for grad in grad_outputs]

            if any(
                not isinstance(out, torch.Tensor)
                for out in grad_outputs
                if out is not None
            ):
                raise RuntimeError(
                    "Expect outputs of invoke_subgraph to only contains tensors or None. "
                    f"Got types {[type(out) for out in grad_outputs]}."
                )

            # Trace the forward subgraph
            fw_graph = _maybe_reenter_make_fx(subgraph)(*fw_inputs)

            # Trace the joint graph and assign it to the bwd graph
            bw_graph = trace_joint_graph(
                subgraph,
                fw_inputs,
                grad_outputs,
            )
            return fw_graph, bw_graph, output_metadata


def get_output_metadata(subgraph, *operands):
    """
    Extract metadata about the subgraph outputs WITHOUT executing the subgraph.
    This avoids running side-effectful operations twice (once here, once in forward).
    We analyze the graph structure statically to extract metadata.
    """
    # Unwrap FunctionalizeCtxWrapper if present
    if isinstance(subgraph, FunctionalizeCtxWrapper):
        subgraph = subgraph.subgraph

    # If not a GraphModule, fall back to execution-based metadata extraction
    if not isinstance(subgraph, torch.fx.GraphModule):
        return _get_output_metadata_by_execution(subgraph, *operands)

    output_metadata = OutputMetadata()

    # Extract output arguments from the output node
    # The output node has args=(output_values,) where output_values is a tuple/list
    output_node = next(reversed(subgraph.graph.find_nodes(op="output")))
    output_metadata.num_fw_outs = len(output_node.args[0])

    tensor_out_idxs = []

    for idx, output_arg in enumerate(output_node.args[0]):
        if not isinstance(output_arg, torch.fx.Node):
            if isinstance(output_arg, int):
                output_metadata.indexes_with_symint.add(idx)
            output_metadata.indexes_with_no_grad.add(idx)
            continue

        # Check node metadata for type information
        if output_arg.meta.get("val") is None:
            # If we don't have complete metadata for all outputs, fall back to execution
            # This is important for correctness (e.g., detecting SymInts) even though it
            # runs side-effectful operations
            return _get_output_metadata_by_execution(subgraph, *operands)

        val = output_arg.meta["val"]
        if isinstance(val, torch.SymInt):
            output_metadata.indexes_with_symint.add(idx)
            output_metadata.indexes_with_no_grad.add(idx)
        elif isinstance(val, torch.Tensor):
            tensor_out_idxs.append(idx)
        else:
            # Non-tensor, non-symint (shouldn't happen but be safe)
            output_metadata.indexes_with_no_grad.add(idx)

    # meta["val"] is recorded below autograd, so its requires_grad can't be
    # trusted (see Note [invariants for node meta 'val']). Which tensor outputs
    # need a grad is only knowable by execution, and only matters if some
    # operand requires grad.
    if tensor_out_idxs and any(
        isinstance(operand, torch.Tensor) and operand.requires_grad
        for operand in operands
    ):
        return _get_output_metadata_by_execution(subgraph, *operands)

    output_metadata.indexes_with_no_grad.update(tensor_out_idxs)
    return output_metadata


def _get_output_metadata_by_execution(subgraph, *operands):
    """
    Fallback: Extract metadata by executing the subgraph.
    This should only be used when static analysis fails.
    WARNING: This will run side-effectful operations!
    """

    with suspend_functionalization(), disable_functional_mode():
        with disable_proxy_modes_tracing():
            # args are functional tensors, generate some example tensors
            fw_inputs = pytree.tree_map(_from_fun, operands)

            from torch._guards import detect_fake_mode

            fake_mode = detect_fake_mode(fw_inputs)
            context = (
                nullcontext()
                if fake_mode is None or fake_mode.shape_env is None
                else fake_mode.shape_env.ignore_fresh_unbacked_symbols()
            )

            with context:
                fw_outs = pytree.tree_map(_from_fun, subgraph(*fw_inputs))

            num_fw_outs = len(fw_outs)

            output_metadata = OutputMetadata()
            output_metadata.num_fw_outs = num_fw_outs

            for idx, fw_out in enumerate(fw_outs):
                if isinstance(fw_out, torch.SymInt):
                    output_metadata.indexes_with_symint.add(idx)
                elif not fw_out.requires_grad:
                    output_metadata.indexes_with_no_grad.add(idx)

            return output_metadata


def trace_joint_graph_as_bwd(
    subgraph,
    num_primals,
    joint_operands,
    include_key_set,
    exclude_key_set,
    fw_effects=None,
    fw_autocast_dtypes: dict[str, torch.dtype] | None = None,
):
    """
    Naively trace out a joint graph. This simplifies the reconstruction of joint
    graph in the min-cut partitioner later on.
    """
    from torch._functorch.aot_autograd import create_joint

    dummy_aot_config = get_dummy_aot_autograd_config()

    if isinstance(subgraph, torch.fx.GraphModule):

        def graph_with_interpreter(*args):
            # Running graph with interpreter is needed for propagating the stack_trace
            with torch.fx.traceback.preserve_node_meta():
                return torch.fx.Interpreter(subgraph).run(*args)

        fn = graph_with_interpreter
    else:
        fn = subgraph

    fw_effect = None
    if fw_effects:
        if len(fw_effects) != 1:
            raise AssertionError(
                f"Multiple effects within a subgraph NYI, got {len(fw_effects)} effects"
            )
        fw_effect = next(iter(fw_effects))

    # This joint_fn is inserted as the backward graph as is. This simplifies the
    # min-cut partitioner work later on.
    #   Input signature - (*primals, *tangents), or (fw_token, *primals, *tangents)
    #                     when the forward subgraph has effects
    #   Output signature - (*grads, *fw_outs), or (*grads, fw_token_out, *fw_outs)
    #                      when the forward subgraph has effects
    # The output signature is deliberately kept grads first and fw_outs second.
    # Having grads first makes the min-cut partitioner HOP graph stitching
    # easier.
    def joint_fn(*primals_and_tangents):
        if fw_effect is not None:
            from torch._functorch._aot_autograd.functional_utils import from_fun, to_fun
            from torch._subclasses.functional_tensor import FunctionalTensorMode

            fw_token = primals_and_tangents[0]
            primals = primals_and_tangents[1 : 1 + num_primals]
            tangents = primals_and_tangents[1 + num_primals :]

            inner_func_mode = FunctionalTensorMode(_allow_token_discovery=True)
            disable_above = torch._C._ExcludeDispatchKeyGuard(
                torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
            )
            with disable_above, inner_func_mode:
                f_fw_token = to_fun(fw_token)
                f_primals = pytree.tree_map(to_fun, primals)
                f_tangents = pytree.tree_map(to_fun, tangents)
                inner_func_mode._tokens[fw_effect] = f_fw_token

                fw_outs, grads = create_joint(
                    prepare_fw_with_masks(fn), aot_config=dummy_aot_config
                )(f_primals, f_tangents)

                if hasattr(inner_func_mode, "_tokens_forward_output"):
                    if inner_func_mode._tokens:
                        raise NotImplementedError(
                            "Effectful ops in backward of invoke_subgraph are not yet supported"
                        )
                    fwd_tokens = inner_func_mode._tokens_forward_output
                else:
                    fwd_tokens = inner_func_mode._tokens

                if set(fwd_tokens) != {fw_effect}:
                    raise AssertionError(
                        f"Expected forward effects {{{fw_effect}}}, got {set(fwd_tokens)}"
                    )
                fwd_out_token = from_fun(fwd_tokens[fw_effect])

                fw_outs = pytree.tree_map(from_fun, fw_outs)
                grads = pytree.tree_map(from_fun, grads)

            maybe_clone = clone_outputs_aliasing_inputs(primals + tangents)
            return (
                *pytree.tree_map(maybe_clone, grads),
                fwd_out_token,
                *pytree.tree_map(maybe_clone, list(fw_outs)),
            )

        primals = primals_and_tangents[:num_primals]
        tangents = primals_and_tangents[num_primals:]

        fw_outs, grads = create_joint(
            prepare_fw_with_masks(fn), aot_config=dummy_aot_config
        )(primals, tangents)

        maybe_clone = clone_outputs_aliasing_inputs(primals_and_tangents)

        # return signature is deliberately kept (*grads, *fw_outs). This
        # simplifies partitioning work later on.
        return pytree.tree_map(maybe_clone, tuple(grads + list(fw_outs)))

    # The key sets below restore the autocast on and off flags of the forward,
    # which the forward part of the joint needs. Its backward part needs the
    # current autocast.
    backward_pass_autocast = [
        {"device_type": device, "dtype": torch.get_autocast_dtype(device)}
        for device in torch._C._autocast_supported_devices()
        if torch.is_autocast_enabled(device)
    ]

    with suspend_functionalization(), disable_functional_mode():
        with disable_proxy_modes_tracing():
            joint_operands = [_from_fun(arg) for arg in joint_operands]
            if fw_effect is not None:
                from torch._guards import detect_fake_mode
                from torch._higher_order_ops.effects import new_token_tensor

                fake_mode = detect_fake_mode(joint_operands)
                with fake_mode if fake_mode is not None else nullcontext():
                    fw_token = new_token_tensor()
                joint_operands = [fw_token, *joint_operands]
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    torch._C._ForceDispatchKeyGuard(include_key_set, exclude_key_set),
                )
                if fw_autocast_dtypes is not None:
                    stack.enter_context(_preserve_autocast_dtypes())
                    for device, dtype in fw_autocast_dtypes.items():
                        torch.set_autocast_dtype(device, dtype)
                stack.enter_context(
                    torch._functorch.config.patch(
                        backward_pass_autocast=backward_pass_autocast
                    )
                )
                subgraph_decomp_table = _extract_nested_region_config(subgraph)
                with torch.enable_grad():
                    return _maybe_reenter_make_fx(
                        joint_fn, subgraph_decomp_table=subgraph_decomp_table
                    )(*joint_operands)


def get_non_differentiable_indices(subgraph) -> list[int]:
    """Inspect a subgraph's output node metadata to find outputs that
    were non-differentiable (requires_grad=False) during Dynamo tracing.

    This uses the example_value stored on each output node, which reflects
    the correct requires_grad from the original tracing (where inner
    autograd.Functions DID run and mark_non_differentiable was called).

    InvokeSubgraphAutogradOp runs the subgraph under
    _AutoDispatchBelowAutograd, which suppresses the autograd key.  Inner
    autograd.Functions (e.g. FlexAttentionAutogradOp) therefore never call
    mark_non_differentiable.  The outer autograd engine then sets
    requires_grad=True on ALL outputs because the inputs require grad.
    We use the Dynamo-traced example_value to restore the correct
    non-differentiable status at the outer level.
    """
    if not isinstance(subgraph, torch.fx.GraphModule):
        return []

    output_nodes = [n for n in subgraph.graph.nodes if n.op == "output"]
    if not output_nodes:
        return []

    output_args = output_nodes[0].args[0]
    if not isinstance(output_args, (tuple, list)):
        output_args = [output_args]

    non_differentiable: list[int] = []
    for out_idx, arg in enumerate(output_args):
        if not isinstance(arg, torch.fx.Node):
            continue
        example = arg.meta.get("example_value")
        if isinstance(example, torch.Tensor) and not example.requires_grad:
            non_differentiable.append(out_idx)

    return non_differentiable


class InvokeSubgraphAutogradOp(torch.autograd.Function):
    """
    Saves the subgraph, i.e. original callable, in the forward method. And then
    traces out a joint graph in the backward. This delaying of tracing in
    backward, also called as lazy backward, ensures that the assumptions about
    the grad_out strides and tensor-subclass-ness are already accounted for.
    """

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        subgraph,
        identifier,
        output_metadata,
        *operands,
    ):
        # We want to delay the backward graph construction until the backward.
        # So in forward, we just run the fw callable as is. And save all the
        # information necessary to construct the backward graph in the ctx.
        ctx._subgraph = subgraph
        ctx._identifier = identifier
        ctx._output_metadata = output_metadata
        ctx._call_id = _next_invoke_subgraph_call_id()
        # We snapshot the dispatch keys in forward for materializing
        # the bw_graph in backward.
        ctx._fw_include_key_set = torch._C._dispatch_tls_local_include_set()
        ctx._fw_exclude_key_set = torch._C._dispatch_tls_local_exclude_set()
        ctx._fw_autocast_dtypes = _get_autocast_dtypes()

        save_values_for_backward(ctx, operands)

        with (
            torch._C._AutoDispatchBelowAutograd(),
            _set_invoke_subgraph_call_id(ctx._call_id),
        ):
            out = invoke_subgraph(
                subgraph,
                f"fw_{identifier}",
                *operands,
            )

        # Check that int (coming from symint) is at expected indexes.
        for idx, o in enumerate(out):
            if isinstance(o, int):
                if idx not in output_metadata.indexes_with_symint:
                    raise AssertionError(
                        f"unexpected int output at index {idx}, not in indexes_with_symint"
                    )

        # Propagate non-differentiable status from the inner subgraph.
        # See get_non_differentiable_indices for details on why this is needed.
        non_differentiable_indices = get_non_differentiable_indices(subgraph)
        if non_differentiable_indices:
            non_differentiable = [
                out[i]
                for i in non_differentiable_indices
                if isinstance(out[i], torch.Tensor)
            ]
            if non_differentiable:
                ctx.mark_non_differentiable(*non_differentiable)
        ctx._non_differentiable_indices = non_differentiable_indices

        return out

    @staticmethod
    def backward(
        ctx,
        *grad_outs,
    ):
        from torch._dynamo.utils import dynamo_timed

        subgraph = ctx._subgraph
        identifier = ctx._identifier
        output_metadata = ctx._output_metadata
        primals = saved_values(ctx)

        # Filter out grads that are None or do not require_grad. This was
        # the assumption we made during the tracing of joint_graph.
        non_differentiable_indices = ctx._non_differentiable_indices
        filtered_grad_outs = []
        for idx, o in enumerate(grad_outs):
            if o is None:
                if (
                    idx not in output_metadata.indexes_with_symint
                    and idx not in non_differentiable_indices
                ):
                    raise AssertionError(
                        f"unexpected None grad_out at index {idx}, not in indexes_with_symint"
                    )
            elif (
                idx in output_metadata.indexes_with_no_grad
                or idx in non_differentiable_indices
            ):
                # Deliberately skip over the grad_outs which we know should be
                # None because the corresponding fwd_out does not require_grad.
                pass
            else:
                filtered_grad_outs.append(o)
        filtered_grad_outs = tuple(filtered_grad_outs)

        # Important note - Even though the forward graph can be same for
        # different invoke_subgraphs, the backward graph can be different
        # because the tangent strides can be different. So, here we cache on
        # tangent_metadata in addition to identifier
        from torch._guards import detect_fake_mode
        from torch._subclasses._fake_tensor_utils import _CacheKeyState
        from torch._subclasses.fake_tensor import extract_tensor_metadata

        fake_mode = detect_fake_mode(primals + filtered_grad_outs)
        if fake_mode is None:
            raise AssertionError("fake_mode should be enabled for HOPs")
        state = _CacheKeyState(fake_mode.shape_env)

        tangent_metadata: list[object] = []
        for tangent in filtered_grad_outs:
            metadata = extract_tensor_metadata(tangent)
            metadata._flatten_into(tangent_metadata, fake_mode, state)

        # Add aliasing information to tangent_metadata
        # Two tangents are aliased if they are the same tensor object (using id())
        # We create a tuple of tuples where each inner tuple contains indices of aliased tensors
        # e.g. ((0, 1),) would mean there is one aliasing group, and the first and second tangents are aliased
        # e.g. () would mean there is no aliasing between tangents
        tensor_to_indices: dict[int, list[int]] = defaultdict(list)
        for i, tangent in enumerate(filtered_grad_outs):
            if isinstance(tangent, torch.Tensor):
                tensor_to_indices[id(tangent)].append(i)

        aliasing_groups = tuple(
            sorted(
                tuple(indices)
                for indices in tensor_to_indices.values()
                if len(indices) > 1
            )
        )
        tangent_metadata.append(aliasing_groups)

        # pyrefly: ignore [bad-assignment]
        tangent_metadata = tuple(tangent_metadata)

        # bw_graph is a joint graph with signature (*primals_and_tangents) and
        # returns (*grads_and_fw_outs). To get the grads, we use the num_fw_outs
        # to extract the grads.
        primals_and_tangents = primals + filtered_grad_outs

        # Check if we have already traced the bwd subgraph.
        bw_graph = None
        suffix = None
        invoke_subgraph_cache = get_invoke_subgraph_cache()
        fw_effects = (
            invoke_subgraph_cache.get_effects(f"fw_{identifier}")
            if invoke_subgraph_cache
            else None
        )
        num_fw_tokens = len(fw_effects) if fw_effects else 0
        cache_hit = False
        if invoke_subgraph_cache:
            bw_graph, suffix = invoke_subgraph_cache.get_lazy_bwd_entry(
                identifier, tangent_metadata
            )
            cache_hit = bw_graph is not None

        if bw_graph is None:
            if suffix is not None:
                raise AssertionError(
                    f"suffix should be None when bw_graph is None, got {suffix}"
                )
            with dynamo_timed(
                "invoke_subgraph_trace_joint_graph", log_pt2_compile_event=True
            ):
                bw_graph = trace_joint_graph_as_bwd(
                    subgraph,
                    len(primals),
                    primals_and_tangents,
                    ctx._fw_include_key_set,
                    ctx._fw_exclude_key_set,
                    fw_effects=fw_effects,
                    fw_autocast_dtypes=ctx._fw_autocast_dtypes,
                )
                if (
                    hasattr(subgraph, "meta")
                    and "nested_region_config" in subgraph.meta
                ):
                    bw_graph.meta["nested_region_config"] = subgraph.meta[
                        "nested_region_config"
                    ]

        if invoke_subgraph_cache and not cache_hit:
            suffix = invoke_subgraph_cache.add_lazy_bwd_entry(
                identifier, tangent_metadata, bw_graph
            )
            warn_and_trace_duplicate_backward(
                identifier,
                suffix,
                bw_graph,
                len(primals) + num_fw_tokens,
                filtered_grad_outs,
            )

        # Like the example output run in the proxy mode below, bw_graph already
        # holds its casts, so the outer autocast must not apply to it again.
        with _set_invoke_subgraph_call_id(ctx._call_id), torch._C._DisableAutocast():
            if fw_effects:
                if num_fw_tokens != 1:
                    raise AssertionError(
                        f"Multiple effects within a subgraph NYI, got {num_fw_tokens} effects"
                    )
                bw_operands = (
                    torch.ops.prims._make_token.default(),
                    *primals_and_tangents,
                )
            else:
                bw_operands = primals_and_tangents
            grads = invoke_subgraph(
                bw_graph, f"bw_{identifier}_{suffix}", *bw_operands
            )[: -(output_metadata.num_fw_outs + num_fw_tokens)]
        return None, None, None, *grads


@invoke_subgraph.py_autograd_impl
def _(subgraph, identifier, *operands):
    from torch._guards import detect_fake_mode

    # Eager backends run the captured HOP with real tensors and no AOTAutograd
    # fake mode. Let regular autograd record through the subgraph in that case.
    if detect_fake_mode(operands) is None:
        if getattr(subgraph, "_boxed_call", False):
            return subgraph(list(operands))
        return subgraph(*operands)

    # Check if we have already traced the subgraph.
    invoke_subgraph_cache = get_invoke_subgraph_cache()
    if invoke_subgraph_cache:
        if saved_autograd_fn := invoke_subgraph_cache.get_autograd_key_entry(
            identifier
        ):
            return saved_autograd_fn(*operands)

    output_metadata = get_output_metadata(subgraph, *operands)

    def autograd_fn_callable(*args):
        return InvokeSubgraphAutogradOp.apply(
            subgraph, identifier, output_metadata, *args
        )

    # Save the autograd_fn_callable in the dispatch set cache.
    if invoke_subgraph_cache:
        invoke_subgraph_cache.add_autograd_key_entry(identifier, autograd_fn_callable)

    return autograd_fn_callable(*operands)


@invoke_subgraph.py_impl(DebugMode)
def _(debug_mode, subgraph, identifier, *operands):
    # record HOP call
    call = torch.utils._debug_mode._OpCall(
        invoke_subgraph,
        (identifier, *operands),
        kwargs={},
        call_depth=debug_mode.call_depth + 1,
        stack=debug_mode.record_stack_trace,
    )
    debug_mode._record_call(call)

    debug_mode.call_depth += 1
    debug_mode._handle_annotate(f"[enter InvokeSubgraph HOP] {identifier}")

    # If the HOP is dispatched from DebugMode, we should enable debug_mode
    # for the subgraph call.
    with debug_mode:
        if getattr(subgraph, "_boxed_call", False):
            result = subgraph(list(operands))
        else:
            result = subgraph(*operands)
    debug_mode._handle_annotate(f"[exit InvokeSubgraph HOP] {identifier}")
    debug_mode.call_depth -= 1
    # record output of HOP
    debug_mode._record_call_output(call, result)
    return result


@invoke_subgraph.py_impl(DispatchKey.CompositeExplicitAutograd)
def _(subgraph, identifier, *operands):
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    mode = _get_current_dispatch_mode()

    if mode is not None:
        raise AssertionError("Mode should never be enabled for CPU/CUDA key")

    if getattr(subgraph, "_boxed_call", False):
        return subgraph(list(operands))
    else:
        return subgraph(*operands)


@invoke_subgraph.py_functionalize_impl
def _(ctx, subgraph, identifier, *operands):
    from torch._higher_order_ops.auto_functionalize import (
        can_auto_functionalize,
        do_auto_functionalize_v2,
    )

    # (in the functionalization metadata phase) Capture tokens before
    tokens_before = dict(ctx.mode._tokens)

    # Check if this subgraph has effects stored in the cache
    invoke_subgraph_cache = get_invoke_subgraph_cache()
    effects = None
    if invoke_subgraph_cache:
        effects = invoke_subgraph_cache.get_effects(identifier)

    orig_subgraph = subgraph
    effect = None
    if effects:
        if len(effects) != 1:
            raise AssertionError(
                f"Multiple effects within a subgraph NYI, got {len(effects)} effects"
            )
        tokens = ctx.mode._tokens
        effect = next(iter(effects))
        token_input = tokens[effect]

        operands = (token_input, *operands)
        orig_boxed = getattr(orig_subgraph, "_boxed_call", False)

        def wrap_subgraph(subgraph):
            def wrapped_subgraph(*call_args):
                if (
                    orig_boxed
                    and len(call_args) == 1
                    and isinstance(call_args[0], list)
                ):
                    token, *args = call_args[0]
                else:
                    token, *args = call_args
                prev_token = ctx.mode._tokens.get(effect)
                ctx.mode._tokens[effect] = token
                try:
                    if isinstance(subgraph, torch.fx.GraphModule) and not orig_boxed:
                        with torch.fx.traceback.preserve_node_meta():
                            res = torch.fx.Interpreter(subgraph).run(*args)
                    elif orig_boxed:
                        res = subgraph(list(args))
                    else:
                        res = subgraph(*args)
                    out_token = ctx.mode._tokens[effect]
                finally:
                    if prev_token is not None:
                        ctx.mode._tokens[effect] = prev_token
                    else:
                        ctx.mode._tokens.pop(effect, None)
                return ctx.unwrap_tensors(out_token), *res

            return SubgraphCallableWrapper(wrapped_subgraph, subgraph)

        subgraph = wrap_subgraph(subgraph)

    unwrapped_operands = ctx.unwrap_tensors(operands)

    functionalize_schema = None
    schema_cache_key = None
    if invoke_subgraph_cache:
        schema_cache_key = (
            id(orig_subgraph),
            identifier,
            tuple(type(operand) for operand in operands),
        )
        functionalize_schema = invoke_subgraph_cache.get_functionalize_schema_entry(
            schema_cache_key
        )

    if functionalize_schema is None:
        hop_instance = HopInstance.create(
            invoke_subgraph, subgraph, identifier, *operands
        )
        if invoke_subgraph_cache and schema_cache_key is not None:
            invoke_subgraph_cache.add_functionalize_schema_entry(
                schema_cache_key, hop_instance._schema
            )
    else:
        hop_instance = HopInstance(invoke_subgraph, functionalize_schema)

    functionalized_identifier = None
    if can_auto_functionalize(hop_instance):
        # NOTE: [auto_functionalize x invoke_subgraph caching]
        # invoke_subgraph is special because of its identifier based caching mechanism.
        # In invoke_subgraph's functionalization key implementation, we create a new
        # identifier because the subgraph is replaced by FunctionWithNoFreeVars in a
        # functional + epilogue form.
        if not isinstance(identifier, str):
            raise AssertionError(
                f"identifier must be a string for auto_functionalize, got {type(identifier)}"
            )

        if ctx.mode._keep_input_mutations:
            # With keep_input_mutations=True, wrap invoke_subgraph in
            # auto_functionalized_v2. This allows copy_ epilogues in the subgraph for
            # Inductor to fuse where useful.
            # See NOTE [Support input mutation of hops] for the overall design.
            return do_auto_functionalize_v2(
                ctx.mode,
                hop_instance,
                (subgraph, "auto_functionalized_" + identifier, *operands),
                {},
            )

        # With keep_input_mutations=False, the subgraph must not mutate its inputs.
        # Return updated inputs so AOTAutograd can generate the copy_ epilogue.
        mutated_operand_indices = tuple(
            idx
            for idx, arg in enumerate(hop_instance._schema.arguments[2:])
            if arg.alias_info is not None and arg.alias_info.is_write
        )
        functionalized_subgraph = FunctionalizeCtxWrapper(
            ctx, subgraph, mutated_input_indices=mutated_operand_indices
        )
        functionalized_identifier = "functionalized_" + identifier
        with ctx.redispatch_to_next():
            out = invoke_subgraph(
                functionalized_subgraph,
                functionalized_identifier,
                *unwrapped_operands,
            )

        num_outputs = len(hop_instance._schema.returns)
        actual_out = out[:num_outputs]
        mutated_out = out[num_outputs:]
        for operand_idx, updated_operand in zip(mutated_operand_indices, mutated_out):
            operand = operands[operand_idx]
            ctx.replace(operand, updated_operand)
            ctx.commit_update(operand)
            ctx.sync(operand)
        out = actual_out
    else:
        with ctx.redispatch_to_next():
            # NB: There is an assumption that subgraph does not mutate inputs and
            # there is no aliasing. It's Dynamo's responsibility to prevent formation
            # of invoke_subgraph ops if input aliasing/mutation is detected.
            functionalized_subgraph = FunctionalizeCtxWrapper(ctx, subgraph)
            out = invoke_subgraph(
                functionalized_subgraph, identifier, *unwrapped_operands
            )

    if effect is not None:
        new_token, *rest = out
        # Starred unpacking yields a list, which autograd.Function.apply would
        # treat as a single opaque non-tensor output and drop grad tracking.
        out = tuple(rest)
        ctx.mode._tokens[effect] = ctx.wrap_tensors(new_token)

    # (in the functionalization metadata phase) Capture tokens after and see if
    # there are any differences (there are new effects or the token value for an
    # effect type has changed)
    tokens_after = dict(ctx.mode._tokens)
    discovered_effects = set()
    for effect_type, token in tokens_after.items():
        if effect_type not in tokens_before or tokens_before[effect_type] is not token:
            discovered_effects.add(effect_type)

    newly_discovered_effects = (
        discovered_effects - {effect} if effect is not None else discovered_effects
    )
    if newly_discovered_effects:
        if not ctx.mode._allow_token_discovery:
            raise AssertionError(
                f"Number of tokens changed by {len(newly_discovered_effects)} when tracing subgraph {subgraph}."
            )
        # Later passes look up effects using the identifier on the emitted HOP.
        if invoke_subgraph_cache:
            invoke_subgraph_cache.add_effects(identifier, discovered_effects)
            if functionalized_identifier is not None:
                invoke_subgraph_cache.add_effects(
                    functionalized_identifier, discovered_effects
                )
    elif (
        effect is not None
        and functionalized_identifier is not None
        and invoke_subgraph_cache
    ):
        invoke_subgraph_cache.add_effects(functionalized_identifier, {effect})

    return ctx.wrap_tensors(out)


# Register the hop fake fn. This will be called in the fake_tensor _dispatch_impl.
@register_fake(invoke_subgraph)
def _(subgraph, identifier, *operands):
    from torch._dynamo.utils import dynamo_timed

    with dynamo_timed("invoke_subgraph_fake_tensor", log_pt2_compile_event=True):
        if getattr(subgraph, "_boxed_call", False):
            return subgraph(list(operands))
        return subgraph(*operands)


@invoke_subgraph.py_impl(ProxyTorchDispatchMode)
def _(proxy_mode: ProxyTorchDispatchMode, subgraph, identifier, *operands):
    # Check if we have already traced the subgraph. Below pre-dispatch, the
    # traced graph holds the casts of the active autocast, so it is only reused
    # under the same autocast state. Non-strict export can give calls under
    # different states one identifier, since it traces each call on its own.
    autocast_state = None if proxy_mode.pre_dispatch else _autocast_state()
    graph = None
    invoke_subgraph_cache = get_invoke_subgraph_cache()
    if invoke_subgraph_cache:
        graph = invoke_subgraph_cache.get_proxy_dispatch_entry(
            identifier, autocast_state
        )

    if graph is None:
        from torch._dynamo.utils import dynamo_timed

        with dynamo_timed("invoke_subgraph_proxy_tensor", log_pt2_compile_event=True):
            subgraph_decomp_table = _extract_nested_region_config(subgraph)

            # NB: invoke_subgraph subgraph re-trace seq_nr
            # The joint graph seq_nr will get wrong in the subsequent re-trace (all nodes will have the same seq_nr),
            # so we preserve the original graph's seq_nr here.
            with torch.fx.traceback._preserve_node_seq_nr():
                graph = reenter_make_fx(
                    subgraph, subgraph_decomp_table=subgraph_decomp_table
                )(*operands)

        # Propagate nested_region_config from the original subgraph to the
        # re-traced graph so it's available for regional compilation.
        unwrapped_subgraph = _unwrap_subgraph(subgraph)
        if (
            isinstance(unwrapped_subgraph, torch.fx.GraphModule)
            and hasattr(unwrapped_subgraph, "meta")
            and "nested_region_config" in unwrapped_subgraph.meta
            and "nested_region_config" not in graph.meta
        ):
            graph.meta["nested_region_config"] = unwrapped_subgraph.meta[
                "nested_region_config"
            ]

        from torch._guards import detect_fake_mode

        fake_mode = detect_fake_mode(operands)
        # Only insert deferred runtime asserts when we have dynamic shapes.
        # When shape_env is None (static shapes), there are no deferred asserts to insert.
        if fake_mode is not None and fake_mode.shape_env is not None:
            insert_deferred_runtime_asserts(
                graph,
                fake_mode.shape_env,
                "invoke_subgraph_proxy_torch_dispatch_mode",
                export=True,
            )
            graph.recompile()

        if not isinstance(proxy_mode.tracer, torch.fx.Tracer):
            raise AssertionError(
                f"expected proxy_mode.tracer to be torch.fx.Tracer, got {type(proxy_mode.tracer)}"
            )
        if invoke_subgraph_cache:
            invoke_subgraph_cache.add_proxy_dispatch_entry(
                identifier, autocast_state, graph
            )

    node_args = (graph, identifier, *operands)

    def _unwrap_proxy(arg):
        if isinstance(arg, torch.fx.GraphModule):
            # NOTE: [invoke_subgraph proxy_mode x auto_functionalize]
            # Previously, we assumed that `invoke_subgraph` would always be traced with the same tracer.
            # This allowed us to cache modules by their identifiers, assuming they were already registered.
            #
            # However, this assumption no longer holds when we auto-functionalize `invoke_subgraph`.
            # auto_functionalize functionalizes the subgraph and wrap it with `FunctionWithNoFreeVars`.
            # In the proxy mode implementation of `auto_functionalized_v2`, we need to materialize `FunctionWithNoFreeVars`
            # input as a graph module. To do this, we re-trace the `invoke_subgraph` hop, which starts a new sub-tracer
            # (see NOTE [materialize callable inputs as graph]). # When the new sub-tracer traces the `invoke_subgraph`
            # with a previously cached identifier, the corresponding graph module might not
            # exist as a submodule in the new tracer's root. Therefore, we register it as a submodule below.
            #
            # The alternative is to give a new identifier when we re-trace the invoke_subgraph but this will increase
            # the compilation time, which defeats the purpose of caching.
            registered_before = False
            for (
                _,
                submod,
            ) in proxy_mode.tracer.root.named_modules():  # type: ignore[union-attr]
                if arg is submod:
                    registered_before = True

            if not registered_before:
                qualname = proxy_mode.tracer.get_fresh_qualname("repeated_subgraph")  # type: ignore[union-attr]
                proxy_mode.tracer.root.register_module(qualname, arg)  # type: ignore[union-attr]
        return proxy_mode.tracer.unwrap_proxy(arg)  # type: ignore[union-attr]

    proxy_args = pytree.tree_map(_unwrap_proxy, node_args)  # type: ignore[union-attr]
    out_proxy = proxy_mode.tracer.create_proxy(
        "call_function", invoke_subgraph, proxy_args, {}
    )

    # Propagate nested_region_config to the node metadata so the regional
    # inductor compiler can compile backward invoke_subgraph nodes.
    # Dynamo sets this for forward nodes during tracing.  For backward
    # nodes created during joint tracing, the config lives on the subgraph
    # module (set by InvokeSubgraphAutogradOp.backward) but may be wrapped
    # by FunctionalizeCtxWrapper — unwrap to find it.
    nested_config = None
    orig_subgraph = _unwrap_subgraph(subgraph)
    for gm in (graph, orig_subgraph):
        if (
            isinstance(gm, torch.fx.GraphModule)
            and hasattr(gm, "meta")
            and "nested_region_config" in gm.meta
        ):
            nested_config = gm.meta["nested_region_config"]
            break

    call_id = _current_invoke_subgraph_call_id()

    if nested_config is not None or call_id is not None:
        node = out_proxy.node
        if "custom" not in node.meta:
            node.meta["custom"] = {}
        if nested_config is not None:
            node.meta["custom"]["nested_region_config"] = nested_config
        if call_id is not None:
            node.meta["custom"]["call_id"] = call_id

    # Unlike a pre-dispatch graph, a graph traced below autocast already holds
    # its casts, but not the autocast blocks inside the region that chose them.
    # Running it under the outer autocast would cast ops those blocks excluded.
    with nullcontext() if proxy_mode.pre_dispatch else torch._C._DisableAutocast():
        example_out = invoke_subgraph(graph, identifier, *operands)
    return track_tensor_tree(
        example_out, out_proxy, constant=None, tracer=proxy_mode.tracer
    )


def invoke_subgraph_inductor_compile(
    gm, example_inputs, inductor_config_patches=None, **kwargs
):
    _validate_nested_region_inductor_config_patches(inductor_config_patches)
    if inductor_config_patches is None:
        inductor_config_patches = {}

    from torch._functorch._aot_autograd.runtime_wrappers import (
        SerializableCompiledFunction,
    )
    from torch._functorch._aot_autograd.utils import simple_wraps
    from torch._inductor import config
    from torch._inductor.compile_fx import compile_fx_inner
    from torch._inductor.standalone_compile import AOTCompiledArtifact

    # Used for testing only, should only be changed via _testing_capture_invoke_subgraph_inductor_compile_gms()
    if (
        torch._dynamo.testing._testing_invoke_subgraph_inductor_compile_captured_gms
        is not None
    ):
        torch._dynamo.testing._testing_invoke_subgraph_inductor_compile_captured_gms.append(
            copy.deepcopy(gm)
        )

    # Saved tensors flow across the HOP boundary into a separately-compiled bw
    # subgraph whose IR was traced with natural (unpadded) strides. Mark every
    # output of this subgraph as user-visible so Inductor's comprehensive_padding
    # leaves their strides alone — otherwise the bw's assert_size_stride on the
    # incoming saved tensor will fire (e.g. F.linear output padded 200008 -> 200064).
    from torch._inductor.compile_fx import _recursive_record_user_visible_output_idxs

    output_node = next(iter(gm.graph.find_nodes(op="output")))
    output_node.meta["user_visible_output_idxs"] = [
        idx
        for idx in range(len(output_node.args[0]))
        if isinstance(output_node.args[0][idx], torch.fx.Node)
    ]
    _recursive_record_user_visible_output_idxs(gm)

    compile_fn = config.patch(inductor_config_patches)(compile_fx_inner)
    compiled_fn_inner = compile_fn(gm, example_inputs)
    if not compiled_fn_inner._boxed_call:
        raise AssertionError(
            "compiled_fn_inner must have _boxed_call attribute set to True"
        )

    # Follow boxed calling convention
    @simple_wraps(compiled_fn_inner)
    def forward(*runtime_args: tuple[Any]):
        full_args = []
        full_args.extend(runtime_args)
        return compiled_fn_inner(full_args)

    # Just for convenience
    forward.zero_grad = gm.zero_grad  # type: ignore[attr-defined]
    forward.named_parameters = gm.named_parameters  # type: ignore[attr-defined]
    forward.named_buffers = gm.named_buffers  # type: ignore[attr-defined]

    # TODO: Do we need the post compile passes in _aot_stage2b_compile_forward_or_inference?
    # TODO: add a real serialize function for SerializableCompiledFunction like _cache_inference_info
    forward.serialize = SerializableCompiledFunction(forward, lambda: None)  # type: ignore[attr-defined]
    return AOTCompiledArtifact(forward)


def get_invoke_subgraph_compile_options(
    fw_inductor_config_patches=None,
    decompositions=None,
    partitioner="min_cut_rematerialization_partition",
    *,
    bw_inductor_config_patches=None,
):
    fw_patches = _freeze_nested_region_inductor_config_patches(
        fw_inductor_config_patches
    )
    if fw_patches is None:
        fw_patches = immutable_dict()
    bw_patches = _freeze_nested_region_inductor_config_patches(
        bw_inductor_config_patches
    )

    # The backward uses bw_inductor_config_patches when set (independently of the
    # forward), otherwise it reuses the forward config.
    effective_bw_patches = bw_patches if bw_patches is not None else fw_patches

    fw_compiler = functools.partial(
        invoke_subgraph_inductor_compile,
        inductor_config_patches=fw_patches,
    )
    bw_compiler = functools.partial(
        invoke_subgraph_inductor_compile,
        inductor_config_patches=effective_bw_patches,
    )

    return NestedCompileRegionOptions(
        fw_compiler=fw_compiler,
        bw_compiler=bw_compiler,
        partitioner=partitioner,
        decompositions=decompositions,
        inductor_config_patches=fw_patches,
        bw_inductor_config_patches=bw_patches,
    )
