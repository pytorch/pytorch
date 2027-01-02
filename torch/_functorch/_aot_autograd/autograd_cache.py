"""
Utils for caching the outputs of AOTAutograd
"""

from __future__ import annotations

import base64
import collections
import contextlib
import dataclasses
import functools
import json
import logging
import os
import pickle
import shutil
import time
import traceback
import uuid
import weakref
from copy import copy
from typing import Any, TYPE_CHECKING
from typing_extensions import override

import torch
from torch._dynamo.precompile_context import PrecompileContext
from torch._dynamo.trace_rules import torch_non_c_binding_in_graph_functions
from torch._dynamo.utils import (
    chromium_event_log_active,
    CompileEventLogger,
    counters,
    is_safe_constant,
    is_safe_numpy_wrapper,
    numpy_wrapper_cache_key,
    warn_once,
)
from torch._functorch import config
from torch._inductor.codecache import (
    _ident,
    _qualified_type_name,
    _TensorMetadataRef,
    add_ephemeral_timeout_increase_for_distributed,
    AOTAUTOGRAD_CACHE_PREFIX,
    BypassFxGraphCache,
    create_cache,
    extract_tensor_metadata_for_cache_key,
    FxGraphCache,
    FxGraphCachePickler,
    FxGraphHashDetails,
    GuardedCache,
    sha256_hash,
    write_atomic,
)
from torch._inductor.custom_graph_pass import (
    CustomKnapsackSolver,
    CustomRuntimeEstimator,
)
from torch._inductor.output_code import OutputCode
from torch._inductor.remote_cache import cache_stats
from torch._inductor.runtime.runtime_utils import cache_dir
from torch._inductor.utils import BoxedBool, should_use_remote_fx_graph_cache
from torch._library.fake_class_registry import FakeScriptObject
from torch._logging import LazyString
from torch._utils_internal import log_cache_bypass
from torch.compiler._cache import (
    CacheArtifact,
    CacheArtifactFactory,
    CacheArtifactRecorder,
)
from torch.fx.experimental.symbolic_shapes import (
    guarding_hint_or_throw,
    GuardOnDataDependentSymNode,
)
from torch.fx.node import Node
from torch.utils._triton import get_triton_version, has_triton_package

from .aot_autograd_result import (
    AOTAutogradResult,
    BundledAOTAutogradCacheArtifact,
    BundledAOTAutogradResult,
    BundledCompiledBackward,
    BundledCompiledForward,
    CompiledBackward,
    CompiledForward,
    GenericAOTAutogradResult,
    SerializedGraphModule,
)
from .input_output_analysis import (
    _use_storage_overlap_partition_guard,
    add_input_mutation_storage_overlap_partition_guard,
    storage_overlap_partition_for_cache_key,
)
from .runtime_wrappers import (
    CompilerWrapper,
    SerializableCompiledFunction,
    SubclassMeta,
)
from .schemas import (
    ActInputPaths,
    AOTAutogradCacheInfo,
    AOTConfig,
    CacheableAOTConfig,
    ViewAndMutationMeta,
)
from .utils import resolve_compiled_graph_wrapper


_CanonicalSetMetadata = collections.namedtuple(
    "_CanonicalSetMetadata", ["container_type", "elements"]
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from torch._inductor.compile_fx import _CompileFxKwargs, CompilerConfigExtra
    from torch._inductor.remote_cache import JsonDataTy, RemoteCache


log = logging.getLogger(__name__)


class BypassAOTAutogradCache(Exception):
    pass


# Used to signify when FXGraphCache missed when AOTAutogradCache uses it
class FXGraphCacheMiss(BypassAOTAutogradCache):
    pass


def should_use_remote_autograd_cache() -> bool:
    if torch.compiler.config.force_disable_caches:
        return False
    if config.enable_remote_autograd_cache is not None:
        return config.enable_remote_autograd_cache
    if not config.is_fbcode():
        return False

    if torch._utils_internal.is_fb_unit_test():
        return False

    try:
        from torch._inductor.fb.remote_cache import REMOTE_CACHE_VERSION
    except ModuleNotFoundError:
        return False

    jk_name = "pytorch/remote_cache:aot_autograd_cache_version"

    return REMOTE_CACHE_VERSION >= torch._utils_internal.justknobs_getval_int(jk_name)


def should_use_local_autograd_cache() -> bool:
    if torch.compiler.config.force_disable_caches:
        return False
    return config.enable_autograd_cache


def should_bundle_autograd_cache() -> bool:
    return config.bundled_autograd_cache or torch._dynamo.config.caching_precompile


def check_bundled_output_code(
    compiled: Callable[..., Any], aot_config: AOTConfig
) -> None:
    """Raise unless a compiler returned what make_entry can bundle."""
    from torch._dynamo.eval_frame import innermost_fn

    if aot_config.cache_info is None or not should_bundle_autograd_cache():
        return
    # make_entry reaches the OutputCode through __wrapped__, past AOTAutograd's
    # wrappers, so a wrapper the compiler put around it would be left out.
    # aot_autograd() returns a backward under torch._dynamo.disable.
    if not isinstance(innermost_fn(compiled), OutputCode):
        raise AssertionError(
            f"expected OutputCode, got {type(compiled)}: a graph is bundled into "
            "the AOTAutograd cache only when its compilers return an OutputCode"
        )


def sync_cache_decision_cross_ranks(local_hit: bool) -> bool:
    """
    Whether every rank hit AOTAutogradCache. The caller has to drop a lone hit.

    Compilation itself issues collectives (see config._sync_decision_cross_ranks and the
    inductor pass that reorders collectives), and only the ranks that actually compile
    reach them, so the hit/miss decision has to be unanimous. Every rank that could
    reach one of those collectives should call this.

    The outcome is synchronized rather than the cache key: a key only says which entries
    are candidates, while the hit is decided afterwards by evaluating each candidate's
    dynamic shape guards against rank local hints, which can diverge for equal keys.

    No attempt to skip collective free graphs: the partitioner can gate on the joint
    graph, but this sees the Dynamo graph, where a DTensor collective is still just a
    redistribute() call. Gating here would no-op the feature for the TP/SP jobs it is
    for, and a 4 byte gloo all_reduce is nothing next to a compile.
    """
    dist = torch.distributed
    if not (dist.is_available() and dist.is_initialized()):
        return local_hit
    if dist.get_world_size() < 2:
        return local_hit

    from torch._dynamo.distributed import (
        _compile_sync_pg_available,
        get_compile_sync_pg,
    )

    if not config._sync_cache_decision_cross_ranks:
        # Nothing to decide, but _sync_decision_cross_ranks builds this same group lazily
        # on the partitioner path, which a partial cache hit leaves to the ranks that
        # missed: a subset of ranks building a group hangs in the rendezvous, and worse,
        # advances _world.group_count only on those ranks, which is the salt every later
        # group name is derived from. Build it here instead, where every rank is. Skipped
        # where the group cannot be built (a real world without gloo), so such a build
        # keeps failing where it did before, in the partitioner and only for the graphs
        # it actually syncs.
        if config._sync_decision_cross_ranks and _compile_sync_pg_available():
            get_compile_sync_pg()
        return local_hit

    pg = get_compile_sync_pg()
    if pg is None:
        return local_hit

    from torch._subclasses.fake_tensor import unset_fake_temporarily
    from torch.utils._mode_utils import no_dispatch

    with no_dispatch(), unset_fake_temporarily():
        decision = torch.tensor(
            [local_hit],
            dtype=torch.int32,
            device=dist.distributed_c10d._get_object_coll_device(pg),
        )
        dist.all_reduce(decision, op=dist.ReduceOp.MIN, group=pg)
        all_ranks_hit = bool(decision.item())

    if all_ranks_hit:
        return True

    # The collective only carries whether every rank hit, so each rank reports its
    # own decision here: grep for local_hit=False to find the ranks that missed.
    log.info(
        "AOTAutograd cache cross rank miss: rank=%d local_hit=%s",
        dist.get_rank(),
        local_hit,
    )

    if local_hit:
        counters["aot_autograd"]["autograd_cache_cross_rank_miss"] += 1
    return False


_SAFE_TORCH_MODULES = ("torch.functional", "torch.nn.functional")
_SAFE_TORCH_FUNCTIONS = (
    "torch.Size",
    "torch.Tensor",
    "torch.sym_int",
    "torch._sym_sqrt",
    "torch.sym_float",
    "torch.sym_sum",
    "torch.autograd.grad",
    "torch.distributed.tensor._api.from_local",
    # Autocast/inference_mode regions inside a compiled function trace these
    # _enter_*/_exit_* nodes into the graph. Their args are hashed into the
    # cache key; autocast's dtype=None resolves to the ambient autocast
    # dtype, which _record_runtime_state also keys on. See #191106.
    "torch.amp.autocast_mode._enter_autocast",
    "torch.amp.autocast_mode._exit_autocast",
    "torch.autograd.grad_mode._enter_inference_mode",
    "torch.autograd.grad_mode._exit_inference_mode",
    # torch.tensor(data) with a data-dependent scalar in `data` traces a raw
    # torch._refs.tensor node instead of decomposing. Its behavior is fully
    # determined by its args (the data list), which are in the graph and
    # hashed into the cache key. See #191106.
    "torch._refs.tensor",
)
_SAFE_NON_TORCH_FUNCTIONS = (
    "einops.einops.rearrange",
    "einops.einops.repeat",
)


def _is_public_torch_api(target: Callable[..., Any]) -> bool:
    # Don't blindly allow private functions in the torch namespace
    is_private = target.__name__.startswith("_")

    return getattr(target, "__module__", None) in _SAFE_TORCH_MODULES and not is_private


def _is_safe_torch_function(target: Callable[..., Any]) -> bool:
    """Allowlisted torch functions"""
    function_name = f"{target.__module__}.{target.__name__}"
    # Allow torch.autograd.function.FunctionCtx if custom autograd functions are allowed
    if function_name == "torch.autograd.function.FunctionCtx":
        return torch._functorch.config.autograd_cache_allow_custom_autograd_functions

    # Functions in torch_non_c_binding_in_graph_functions
    # are guaranteed to be cache safe.
    # See NOTE: [Cacheability of in-graph torch functions]
    return (
        function_name in torch_non_c_binding_in_graph_functions
        or function_name in _SAFE_TORCH_FUNCTIONS
        or function_name in torch._inductor.config.unsafe_marked_cacheable_functions
    )


def _is_cacheable_function(target: Callable[..., Any]) -> bool:
    if isinstance(target, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
        return True
    if is_safe_numpy_wrapper(target):
        return True
    if _is_public_torch_api(target):
        return True
    # Technically, FXGraphCache._check_for_hop already checks this,
    # but better to error earlier anyway
    if isinstance(target, torch._ops.HigherOrderOperator):
        return target.cacheable()
    is_builtin_fun_or_type = type(target).__name__ == "builtin_function_or_method"
    if is_builtin_fun_or_type:
        return True
    if _is_safe_torch_function(target):
        return True
    function_name = f"{target.__module__}.{target.__name__}"
    if function_name in _SAFE_NON_TORCH_FUNCTIONS:
        return True
    return False


def check_node_safe(node: Node) -> None:
    """
    Checks that the node only uses supported operators. We are starting with very
    conservative cacheability constraints, and incrementally adding more support as we expand.

    [Note: AOTAutograd Cacheability checks]
    - Our cache key is computed from the FX graph produced by Dynamo and the input example values
    - A node is "safe" if the same cache key results in a compiled artifact that has the same behavior
        (i.e, the set of inputs that go into our cache key is sufficient to distinguish its behavior)

    To accomplish this safety check, we consider the following functions to be safe:
        - Public functions under modules torch, torch.functional, and torch.nn.functional: these are
        allowed in the graph by dynamo, so we can assume they are safe to cache.
        - method calls on base tensor types
        - Any call_module that dynamo deemed safe to allow AOTAutograd to trace
        - Non callable nodes, such as placeholder, output, get_attr

    The test suite test_aot_autograd_cache_pickler.py::AOTAutogradCachePicklerTests tries its best to fully cover/specify this behavior.
    """
    # I'd love to use a match statement here, but it wasn't introduced until py3.10
    if node.op == "call_function":
        if node.meta and node.meta.get("is_wrapped", False):
            # This is fx.wrap function
            # By default we BypassAOTAutogradCache for unknown functions,
            # But if user explicitly specified cache hash - allow caching it.
            if node.meta.get("user_cache_hash", None):
                return
        if isinstance(node.target, str):
            raise AssertionError(
                f"expected node.target to not be a string, got {node.target}"
            )
        if not _is_cacheable_function(node.target):
            module = getattr(node.target, "__module__", None)
            name = getattr(node.target, "__name__", None)
            raise BypassAOTAutogradCache(
                f"Unsupported call_function target {node.target}. \n Function module: {module}, \nFunction name: {name}"
            )
    elif node.op == "call_method":
        method_name = node.target
        method_target = node.args[0]
        # Only support method calls on base tensors
        if not isinstance(method_target, Node):
            raise AssertionError(
                f"expected method_target to be Node, got {type(method_target)}"
            )
        # Tensors always have example values in meta field
        if "example_value" not in method_target.meta:
            # Node.__str__ is just the node name, so name the method separately.
            try:
                receiver = method_target.format_node()
            except Exception:
                # Formatting is best-effort; preserve the cache bypass on failure.
                receiver = f"%{method_target.name} : {method_target.op}"
            raise BypassAOTAutogradCache(
                f"Unsupported call_method {method_name!r} on receiver "
                f"{receiver}, "
                f"which has no example_value and so is not known to be a Tensor"
            )
        if (
            type(method_name) is not str
            and type(method_name).__name__ != "method_descriptor"
        ):
            raise BypassAOTAutogradCache(
                f"Unsupported call_method method {method_name}"
            )
    # Cache safe
    elif node.op in ("placeholder", "get_attr", "call_module", "output"):
        # Assumption today for call_module being a safe op:
        # (1) today the only call_module ops that can show up in a graph come from "built-in-nn-modules"
        # that dynamo assumes are safe to trace. If dynamo assumes they are safely to blindly trace, then
        # they should be safe to cache as well.
        # (2) in the steady-state (some time in H2?) we shouldn't see these anymore, once inline builtin nn modules by default
        # (3) We do not allow user made nn modules in the graph today, only function calls.
        pass
    else:
        raise BypassAOTAutogradCache(f"Unsupported node op {node.op}")


def check_cacheable(gm: torch.fx.GraphModule) -> None:
    """
    Checks that the graph module only uses supported operators
    """
    if torch._inductor.config.freezing:
        raise BypassAOTAutogradCache("Cannot cache a graph with freezing enabled")

    if not (
        torch._inductor.config.fx_graph_cache or should_use_remote_fx_graph_cache()
    ):
        raise BypassAOTAutogradCache("FX graph cache is not enabled")

    tracing_context = torch._guards.TracingContext.try_get()
    if tracing_context and tracing_context.fakify_first_call:
        raise BypassAOTAutogradCache(
            "Won't cache a graph with fakify_first_call enabled"
        )
    # Nested GraphModules (HOP bodies, saved tensors hooks) are hashed as code, but
    # what they call (e.g. an allow_in_graph function) is not, so check them too.
    for module in _iter_graph_modules(gm):
        for node in module.graph.nodes:
            check_node_safe(node)


def _get_context_fn_cache_hash(context_fn: Callable[..., Any]) -> str | None:
    """
    Extract a cache hash from a context_fn used for selective activation checkpointing (SAC).

    The context_fn determines which ops are saved vs recomputed in the SAC region.
    Since context_fn can be an arbitrary Python function, we cannot reliably pickle
    it for cache key generation (pickle only captures the function name, not the code).

    Users must provide a stable hash by setting a `cache_hash` attribute on the context_fn.
    For functools.partial objects, set the cache_hash on the partial object itself, not on
    the underlying function.

    Returns:
        The cache hash if found
        None: If no hash is provided (caller should bypass caching)
    """
    if hasattr(context_fn, "cache_hash"):
        return context_fn.cache_hash

    return None


def _iter_graph_modules(
    gm: torch.fx.GraphModule,
) -> Generator[torch.fx.GraphModule, None, None]:
    for module in gm.modules():
        if isinstance(module, torch.fx.GraphModule):
            yield module


def _get_constant_annotations(node: Node) -> tuple[tuple[str, Any], ...]:
    """
    Read the fx.traceback.annotate entries of a node whose values are constants
    Dynamo can embed in bytecode, i.e. the annotations it carries across graph
    breaks.
    """
    custom = node.meta.get("custom")
    if not isinstance(custom, dict):
        return ()
    return tuple((k, v) for k, v in custom.items() if is_safe_constant(v))


def _collect_context_fn_hashes(gm: torch.fx.GraphModule) -> list[str]:
    """
    Collect cache hashes from all context_fn used in SAC HOPs within the graph module.

    Returns a list of hashes. Raises BypassAOTAutogradCache if any context_fn
    lacks a cache_hash attribute.
    """
    hashes = []
    for module in _iter_graph_modules(gm):
        context_fn = module.meta.get("_checkpoint_context_fn")
        if context_fn is not None:
            cache_hash = _get_context_fn_cache_hash(context_fn)
            if cache_hash is None:
                raise BypassAOTAutogradCache(
                    "SAC context_fn does not have a cache_hash attribute. "
                    "To enable caching with selective activation checkpointing, "
                    "add a 'cache_hash' attribute to your context_fn. This can be "
                    "a string or any hashable value that uniquely identifies the checkpointing "
                    "behavior (e.g., based on source code hash and closed-over globals). "
                    "For functools.partial objects, set cache_hash on the partial itself."
                )
            hashes.append(cache_hash)
    return hashes


def _collect_wrapped_user_cache_hashes(gm: torch.fx.GraphModule) -> list[str]:
    wrapped_user_cache_hashes = []
    for node in gm.graph.nodes:
        if node.meta and node.meta.get("is_wrapped", False):
            wrapped_user_cache_hashes.append(node.meta["user_cache_hash"])
    return wrapped_user_cache_hashes


def _collect_saved_tensors_hooks_fx_wrap_cache_hashes(
    gm: torch.fx.GraphModule,
) -> tuple[list[str], list[str]]:
    if not hasattr(gm, "saved_tensors_hooks_pack_0"):
        return ([], [])

    return (
        _collect_wrapped_user_cache_hashes(
            # pyrefly: ignore[bad-argument-type]
            gm.saved_tensors_hooks_pack_0
        ),
        _collect_wrapped_user_cache_hashes(
            # pyrefly: ignore[bad-argument-type]
            gm.saved_tensors_hooks_unpack_0
        ),
    )


def _get_custom_estimator_solver_uuids(
    autograd_config: Any,
) -> tuple[object | None, object | None]:
    """
    Extract uuid values from custom runtime estimator and solver configs if they have uuid() methods.

    Returns a tuple of (runtime_estimator_uuid, solver_uuid).

    Returns None for each component if:
    - The config field value is None
    - The config field value is a string (built-in option like "flops", "greedy")

    Raises BypassAOTAutogradCache if:
    - The config field value is a raw callable without uuid() method (caching not supported)
    - The CustomRuntimeEstimator/CustomKnapsackSolver's uuid() method returns None
    (caching explicitly disabled by implementation)
    """

    runtime_estimator = getattr(
        autograd_config, "activation_memory_budget_runtime_estimator", None
    )
    solver = getattr(autograd_config, "activation_memory_budget_solver", None)

    runtime_estimator_uuid = None
    solver_uuid = None

    if isinstance(runtime_estimator, CustomRuntimeEstimator):
        runtime_estimator_uuid = runtime_estimator.uuid()
        if runtime_estimator_uuid is None:
            raise BypassAOTAutogradCache(
                "CustomRuntimeEstimator.uuid() returned None, bypassing cache"
            )
    elif callable(runtime_estimator) and not isinstance(runtime_estimator, str):
        raise BypassAOTAutogradCache(
            "activation_memory_budget_runtime_estimator is a raw callable without uuid() method, "
            "bypassing cache. Use CustomRuntimeEstimator for cache support."
        )

    if isinstance(solver, CustomKnapsackSolver):
        solver_uuid = solver.uuid()
        if solver_uuid is None:
            raise BypassAOTAutogradCache(
                "CustomKnapsackSolver.uuid() returned None, bypassing cache"
            )
    elif callable(solver) and not isinstance(solver, str):
        raise BypassAOTAutogradCache(
            "activation_memory_budget_solver is a raw callable without uuid() method, "
            "bypassing cache. Use CustomKnapsackSolver for cache support."
        )

    return runtime_estimator_uuid, solver_uuid


def _collect_aliased_input_storage_offsets(
    example_inputs: Sequence[Any],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    storage_ref_to_idx: dict[StorageWeakRef, list[int]] = collections.defaultdict(list)
    for i, inp in enumerate(example_inputs):
        if (
            not isinstance(inp, torch.Tensor)
            or is_traceable_wrapper_subclass(inp)
            or not torch._C._has_storage(inp)
        ):
            continue
        storage_ref_to_idx[StorageWeakRef(inp.untyped_storage())].append(i)

    aliased_offsets: list[tuple[tuple[int, int], ...]] = []
    for indices in storage_ref_to_idx.values():
        if len(indices) <= 1:
            continue
        group_offsets = tuple(
            (idx, offset)
            for idx in indices
            if isinstance(offset := example_inputs[idx].storage_offset(), int)
        )
        if group_offsets:
            aliased_offsets.append(group_offsets)
    return tuple(aliased_offsets)


def _collect_aliased_input_base_metadata(
    example_inputs: Sequence[Any],
) -> tuple[
    tuple[tuple[int, ...] | None, tuple[int, ...] | None, int], ...
]:
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    storage_ref_to_idx: dict[StorageWeakRef, list[int]] = collections.defaultdict(list)
    for i, inp in enumerate(example_inputs):
        if (
            not isinstance(inp, torch.Tensor)
            or is_traceable_wrapper_subclass(inp)
            or not torch._C._has_storage(inp)
        ):
            continue
        storage_ref_to_idx[StorageWeakRef(inp.untyped_storage())].append(i)

    base_metadata: list[
        tuple[tuple[int, ...] | None, tuple[int, ...] | None, int]
    ] = []
    for indices in storage_ref_to_idx.values():
        if len(indices) <= 1:
            continue
        base = None
        for idx in indices:
            base = example_inputs[idx]._base
            if base is not None:
                break
        if base is None:
            example = example_inputs[indices[0]]
            size = (example.untyped_storage().nbytes() // example.element_size(),)
            stride = (1,)
            offset = 0
        else:
            size = tuple(base.size())
            stride = tuple(base.stride())
            offset = base.storage_offset()
        if not isinstance(offset, int):
            continue
        if base is not None:
            try:
                size = tuple(int(v) for v in size)
                stride = tuple(int(v) for v in stride)
            except (TypeError, RuntimeError):
                size, stride = None, None
        elif not all(isinstance(v, int) for v in (*size, *stride)):
            size, stride = None, None
        base_metadata.append((size, stride, offset))
    return tuple(base_metadata)


class AOTAutogradCacheDetails(FxGraphHashDetails):
    """
    Object to capture all the details for a dynamo graph module relevant to computing
    a safe and stable cache key for AOTAutograd.
    """

    def _iter_triton_kernels_from_node(self, node: Node) -> Generator[Any, None, None]:
        if isinstance(node.target, torch._ops.OpOverloadPacket):
            for attr in node.target._dir:
                custom_op = getattr(node.target, attr, None)
                if custom_op is not None:
                    yield from torch._library.triton.get_triton_kernels_for_op(
                        custom_op._name
                    )
            return
        if isinstance(node.target, torch._ops.OpOverload):
            yield from torch._library.triton.get_triton_kernels_for_op(
                node.target._name
            )

    def get_triton_source_codes_from_gm(
        self,
        gm: torch.fx.GraphModule,
    ) -> list[tuple[str, tuple[int, ...], tuple[int, ...]]]:
        if not has_triton_package():
            raise AssertionError("Triton is not available")

        triton_kernels = []
        for module in _iter_graph_modules(gm):
            for node in module.graph.nodes:
                triton_kernels.extend(self._iter_triton_kernels_from_node(node))

        triton_kernel_source_codes = []
        from torch._inductor.codegen.wrapper import (
            user_defined_triton_kernel_specialization,
            user_defined_triton_kernel_transitive_closure_source_code,
        )

        for kernel in triton_kernels:
            from triton.runtime.autotuner import Autotuner

            if isinstance(kernel, Autotuner):
                # Grab the Inner JITFunction
                kernel = kernel.fn
            source_code = user_defined_triton_kernel_transitive_closure_source_code(
                kernel
            )
            do_not_specialize, alignment_exclusions = (
                user_defined_triton_kernel_specialization(kernel)
            )
            triton_kernel_source_codes.append(
                (source_code, do_not_specialize, alignment_exclusions)
            )

        return triton_kernel_source_codes

    def __init__(
        self,
        gm: torch.fx.GraphModule,
        example_inputs: Sequence[Any],
        aot_config: AOTConfig,
        fx_config: _CompileFxKwargs,
        act_input_paths: ActInputPaths = (),
    ) -> None:
        # FxGraphHashDetails contains all the keys related to inductor. Also
        # includes some system info.
        self.aot_config = aot_config
        self.act_input_paths = tuple(act_input_paths)
        self._record_runtime_state(gm)
        self.saved_tensors_hooks_fx_wrap_cache_hashes = (
            _collect_saved_tensors_hooks_fx_wrap_cache_hashes(gm)
        )
        self.sac_context_fn_hashes = _collect_context_fn_hashes(gm)

        # node.meta is stripped by GraphModule.__reduce__, so preserve the
        # location and value of every constant fx.traceback.annotate entry in
        # the cache key. Joint passes may read them (e.g. the
        # region_activation_memory_budget partitioner), and Dynamo recompiles
        # a frame per annotation value, producing graphs that differ only here.
        self.constant_annotations = tuple(
            (module_name, node_index, annotations)
            for module_name, module in gm.named_modules()
            if isinstance(module, torch.fx.GraphModule)
            for node_index, node in enumerate(module.graph.nodes)
            if (annotations := _get_constant_annotations(node))
        )

        # Note: We use the live config module, not self.autograd_config (the
        # saved config), because activation_memory_budget_runtime_estimator and
        # activation_memory_budget_solver are excluded from save_config (in
        # _save_config_ignore) since they're not serializable. We must access the
        # config module directly to get the patched runtime values.
        self.custom_estimator_solver_uuids = _get_custom_estimator_solver_uuids(config)
        # extract_tensor_metadata_for_cache_key zeroes storage_offset, which is
        # safe for non-aliased inputs, but AOTSyntheticBaseWrapper bakes concrete
        # storage offsets into synthetic-base views when inputs share storage.
        self.aliased_input_storage_offsets = _collect_aliased_input_storage_offsets(
            example_inputs
        )
        self.aliased_input_base_metadata = _collect_aliased_input_base_metadata(
            example_inputs
        )
        # Input aliasing decides whether AOTAutograd builds synthetic bases, so
        # graphs traced with different input storage overlap must not share an entry.
        self.input_storage_overlap = storage_overlap_partition_for_cache_key(
            aot_config, example_inputs
        )
        # The killswitch decides whether inputs mutated only in the backward get
        # synthetic bases, and a hit only re-installs the overlap guard while it
        # is on.
        self.storage_overlap_partition_guard = _use_storage_overlap_partition_guard()
        self._init_fx_graph_hash_details(gm, example_inputs, fx_config)

    def _record_runtime_state(self, gm: torch.fx.GraphModule) -> None:
        self.grad_enabled = torch.is_grad_enabled()
        # Include per-device autocast state in cache key to avoid reusing
        # a graph compiled for one autocast dtype (e.g. bfloat16) when
        # running under a different autocast dtype (e.g. float16). The dtype
        # is recorded even when autocast is disabled because an in-graph
        # torch.autocast(device) with no dtype picks up the ambient one.
        self.autocast_state: dict[str, tuple[bool, torch.dtype]] = {
            device_type: (
                torch.is_autocast_enabled(device_type),
                torch.get_autocast_dtype(device_type),
            )
            for device_type in torch._C._autocast_supported_devices()
        }
        self.deterministic_algorithms = torch.are_deterministic_algorithms_enabled()
        self.autograd_config = config.save_config()
        if has_triton_package():
            self.triton_kernel_source_codes = self.get_triton_source_codes_from_gm(gm)

    def _init_fx_graph_hash_details(
        self,
        gm: torch.fx.GraphModule,
        example_inputs: Sequence[Any],
        fx_config: _CompileFxKwargs,
    ) -> None:
        try:
            # FXGraphCache has constraints on what can be pickled in its inductor
            # config. Check that the gm is cacheable by inductor first,
            # and if it raises an exception, also bypass on our end.
            FxGraphCache._check_can_cache(gm, example_inputs, fx_config)
            super().__init__(gm, example_inputs, fx_config, [])
        except BypassFxGraphCache as e:
            # Sometimes inductor configs are unpickleable and can fail
            raise BypassAOTAutogradCache(str(e)) from e


class AOTAutogradCachePickler(FxGraphCachePickler):
    def __init__(
        self,
        gm: torch.fx.GraphModule,
        symint_name_map: dict[str, str] | None = None,
        graph_symint_names: set[str] | None = None,
    ) -> None:
        super().__init__(gm)
        self._symint_name_map: dict[str, str] = symint_name_map or {}
        self._graph_symint_names: set[str] = graph_symint_names or set()
        # pyrefly: ignore[missing-attribute]
        self.dispatch_table.update(
            {
                AOTConfig: functools.partial(self._reduce_aot_config),
                torch.Tensor: functools.partial(self._reduce_tensor),
                FakeScriptObject: functools.partial(self._reduce_fake_script_object),
            }
        )

    def _reduce_symint(
        self, s: torch.SymInt
    ) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        name = str(s)
        normalized = self._symint_name_map.get(name)
        if normalized is not None:
            if name in self._graph_symint_names:
                return (_ident, (normalized,))
            # Non-graph SymInt with non-deterministic name (from MetaConverter).
            # Include the hint to distinguish different specializations.
            hint = s.node.hint
            if hint is not None:
                return (_ident, (normalized, hint))
        return (_ident, (name,))

    # pyrefly: ignore [bad-override]
    def reducer_override(self, obj: object) -> Any:
        """
        Override to handle tensor subclasses (like DTensor) that aren't caught
        by the dispatch_table's exact type matching.

        The dispatch_table only matches exact types, so subclasses like DTensor
        fall through to the default __reduce_ex__ which includes non-deterministic
        storage addresses. This method catches those cases using isinstance checks.
        """
        if isinstance(obj, torch.fx.GraphModule):
            return self._reduce_graph_module_for_cache_key(obj)
        if (numpy_key := numpy_wrapper_cache_key(obj)) is not None:
            return (_ident, (numpy_key,))
        # Handle tensor subclasses that aren't exactly torch.Tensor
        # dispatch_table already handles torch.Tensor exactly
        if isinstance(obj, torch.Tensor) and type(obj) is not torch.Tensor:
            return self._reduce_tensor_subclass(obj)
        # Fall back to parent class reducer which handles unpicklable types
        return super().reducer_override(obj)

    @staticmethod
    def _format_global_for_cache_key(name: str, obj: object) -> str:
        if (numpy_key := numpy_wrapper_cache_key(obj)) is not None:
            return f"# cache_key_numpy_wrapper {name}: {numpy_key!r}"

        from torch.fx.graph_module import _format_import_statement
        from torch.package import sys_importer

        return _format_import_statement(name, obj, sys_importer)

    def _reduce_graph_module_for_cache_key(
        self, gm: torch.fx.GraphModule
    ) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        recompile = getattr(gm, "_real_recompile", gm.recompile)
        python_code = recompile()
        # FxGraphCache strips user-defined Triton side-table indices from
        # Inductor wrapper code. This reducer handles arbitrary AOT GraphModule
        # code, so keep the generated code exact and let AOTAutogradCacheDetails
        # carry Triton source/constant-arg metadata separately.
        dict_without_graph = gm.__dict__.copy()
        dict_without_graph.pop("_graph", None)

        import_block = "\n".join(
            sorted(
                self._format_global_for_cache_key(name, obj)
                for name, obj in python_code.globals.items()
            )
        )
        return (_ident, ((dict_without_graph, import_block),))

    # [NOTE] Tensor subclass stable hashing for AOT autograd cache
    # EXTENSION POINT: Traceable wrapper subclasses can override cache key
    # generation by implementing _stable_hash_for_caching(self) -> str (see
    # DTensor). Otherwise `_tensor_subclass_cache_payload` reduces outer
    # metadata, stabilized flatten metadata, and inner tensors through this
    # pickler directly.

    @staticmethod
    def _is_custom_cached_tensor_subclass(tensor: torch.Tensor) -> bool:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass

        return hasattr(
            tensor, "_stable_hash_for_caching"
        ) or is_traceable_wrapper_subclass(tensor)

    def _reduce_tensor_metadata_ref(
        self, ref: _TensorMetadataRef
    ) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        tensor = ref.tensor
        if self._is_custom_cached_tensor_subclass(tensor):
            return self._reduce_tensor_subclass(tensor)
        return super()._reduce_tensor_metadata_ref(ref)

    def _tensor_subclass_cache_payload(self, tensor: torch.Tensor) -> tuple[Any, ...]:
        """Return the cache payload for a traceable wrapper subclass; this pickler reduces its SymInts.

        Example:
            TwoTensor(a=[s0, 4] f32, b=[s0, 4] f32)
            -> ("torch.testing._internal.two_tensor.TwoTensor", TensorMetadata(outer), None, (("a", a), ("b", b)))
        """
        inner_tensor_names, subclass_metadata = tensor.__tensor_flatten__()  # type: ignore[attr-defined]
        _, (outer_metadata,) = self._reduce_fake_tensor(tensor)
        # Pass inner tensors raw so plain Python and C++ FakeTensors reduce via
        # `_reduce_tensor` with identical keys, while nested subclasses hit
        # `reducer_override` -> `_reduce_tensor_subclass`.
        inner_items = []
        for name in inner_tensor_names:
            inner = getattr(tensor, name)
            inner_items.append(
                (
                    name,
                    inner
                    if isinstance(inner, torch.Tensor)
                    else self._stabilize_tensor_subclass_metadata(inner),
                )
            )
        return (
            _qualified_type_name(tensor),
            outer_metadata,
            self._stabilize_tensor_subclass_metadata(subclass_metadata),
            tuple(inner_items),
        )

    def _reduce_tensor_subclass(
        self, tensor: torch.Tensor
    ) -> tuple[Callable[..., Any], tuple[Any]]:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass

        if hasattr(tensor, "_stable_hash_for_caching"):
            return (_ident, (tensor._stable_hash_for_caching(),))
        if is_traceable_wrapper_subclass(tensor):
            warn_once(
                f"{type(tensor).__name__} does not implement _stable_hash_for_caching. "
                "For PT2-compatible tensor subclasses, it is recommended to implement "
                "_stable_hash_for_caching(self) -> str for stable AOT autograd caching."
            )
            return (_ident, (self._tensor_subclass_cache_payload(tensor),))
        return self._reduce_tensor(tensor)

    def _stabilize_tensor_subclass_metadata(self, obj: Any) -> Any:
        from torch._custom_class_base import CustomClassBase
        from torch._subclasses.fake_tensor import is_fake

        if isinstance(obj, CustomClassBase):
            return type(obj).__qualname__
        if isinstance(obj, torch.Tensor):
            # Flatten metadata rebuilds subclass outputs, so key plain dense
            # real tensors on both metadata and values.
            if (
                is_fake(obj)
                or obj.is_meta
                or obj.layout != torch.strided
                or type(obj) is not torch.Tensor
            ):
                return obj
            return (obj, obj.tolist())
        if isinstance(obj, tuple):
            return tuple(self._stabilize_tensor_subclass_metadata(x) for x in obj)
        if isinstance(obj, list):
            return [self._stabilize_tensor_subclass_metadata(x) for x in obj]
        if isinstance(
            obj, (dict, weakref.WeakValueDictionary, weakref.WeakKeyDictionary)
        ):
            return {
                self._stabilize_tensor_subclass_metadata(
                    k
                ): self._stabilize_tensor_subclass_metadata(v)
                for k, v in obj.items()
            }
        if isinstance(obj, (set, frozenset)):
            return _CanonicalSetMetadata(
                container_type=type(obj),
                elements=tuple(
                    sorted(
                        (self._stabilize_tensor_subclass_metadata(x) for x in obj),
                        key=pickle.dumps,
                    )
                ),
            )
        if isinstance(obj, weakref.WeakSet):
            return {self._stabilize_tensor_subclass_metadata(x) for x in obj}
        return obj

    def _reduce_aot_config(
        self, aot_config: AOTConfig
    ) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        """
        Reduce the config to a stable key for caching.
        """
        cacheable = aot_config.to_cacheable()
        return (
            # Cache entries persist the full CacheableAOTConfig, but cache keys
            # intentionally ignore the debug-only aot_id so equivalent graphs can hit.
            _ident,
            (
                cacheable.num_params_buffers,
                cacheable.keep_inference_input_mutations,
                cacheable.is_export,
                cacheable.no_tangents,
                cacheable.dynamic_shapes,
                cacheable.aot_autograd_arg_pos_to_source,
                cacheable.static_input_indices,
                cacheable.enable_log,
                cacheable.pre_dispatch,
                cacheable.precompile_backend_id,
            ),
        )

    def _reduce_tensor(self, t: torch.Tensor) -> tuple[Callable[..., Any], tuple[Any]]:
        """
        Reduce the tensor to a stable key for caching.
        """
        metadata = extract_tensor_metadata_for_cache_key(t)
        return (_ident, (metadata,))


@contextlib.contextmanager
def normalize_placeholder_names(
    gm: torch.fx.GraphModule,
) -> Generator[None, None, None]:
    """
    Context manager that normalizes the placeholder names in the graph module.
    This is used while generating a cache key for AOTAutogradCache, so that two graphs
    that are isomorphic when normalizing names can hit the same cache entry.
    This is safe because nothing underneath AOTAutograd uses the node names on the
    original dynamo graph: AOTAutograd re-traces with its own nodes, and guards are
    in terms of original sources rather than placeholder names.
    """
    # Standalone inductor: we're bypassing AOTAutogradCache anyway, so return the graph
    # as-is
    if not config.autograd_cache_normalize_inputs or not hasattr(gm, "graph"):
        yield
        return

    # Track all the old state of placeholders
    old_placeholder_names = []
    old_symint_names = []
    old_used_names = copy(gm.graph._graph_namespace._used_names)
    i = 0
    j = 0
    for n in gm.graph.find_nodes(op="placeholder", sort=True):
        if n.type == torch.SymInt:
            new_name = f"s_{j}"
            old_symint_names.append((n.name, n.target))
            n.target = new_name
            n._rename(new_name)
            j += 1
        else:
            # _rename renames the node in the body of the function,
            # but it doesn't change the raw name from node.target
            # So we also set the raw_name of node.target to a new placeholder name
            new_placeholder_name = f"p_{i}"
            old_placeholder_names.append((n.name, n.target))
            n.target = new_placeholder_name
            n._rename(new_placeholder_name)
            i += 1
    gm.recompile()
    try:
        yield
    finally:
        # Used_names contains all our old placeholder names,
        # so we clear it temporarily when we put them back
        gm.graph._graph_namespace._used_names = set()
        # Restore the placeholder names
        i = 0
        j = 0
        for n in gm.graph.find_nodes(op="placeholder", sort=True):
            if n.type == torch.SymInt:
                (name, target) = old_symint_names[j]
                n.target = target
                n._rename(name)
                j += 1
            else:
                (name, target) = old_placeholder_names[i]
                n.target = target
                n._rename(name)
                i += 1
        if i != len(old_placeholder_names):
            raise AssertionError(
                f"i={i} != len(old_placeholder_names)={len(old_placeholder_names)}"
            )
        if j != len(old_symint_names):
            raise AssertionError(
                f"j={j} != len(old_symint_names)={len(old_symint_names)}"
            )
        # Now restore the old namespace's used names
        gm.graph._graph_namespace._used_names = old_used_names
        gm.recompile()


def create_fx_config(
    compiler_config_extra: CompilerConfigExtra | None = None,
    compile_region_name: str | None = None,
) -> _CompileFxKwargs:
    if compiler_config_extra is None:
        cudagraphs = BoxedBool(torch._inductor.config.triton.cudagraphs)
        cudagraphs_bwd_override = None
        boxed_forward_device_index = None
    else:
        cudagraphs = compiler_config_extra.cudagraphs
        cudagraphs_bwd_override = compiler_config_extra.cudagraphs_bwd_override
        boxed_forward_device_index = compiler_config_extra.forward_device_index
    return {
        "cudagraphs": cudagraphs,
        # In the cache key beside the forward's box: gm.meta, where the
        # override_cudagraphs annotation lives, is cleared for the key.
        "cudagraphs_bwd_override": cudagraphs_bwd_override,
        "boxed_forward_device_index": boxed_forward_device_index,
        "compile_region_name": compile_region_name,  # pyrefly: ignore[bad-typed-dict-key]
    }


def _check_triton_cache_version() -> None:
    if not has_triton_package():
        return

    # Due to https://github.com/triton-lang/triton/issues/3729, if triton is <
    # 3.2.0, AOTAutogradCache may cause us to attempt to load a cache entry
    # without initializing the CUDA context on the autograd thread.
    #
    # Without caching, we naturally do this initialization when tracing through
    # the graph with the autograd engine.
    if get_triton_version() < (3, 2):
        raise BypassAOTAutogradCache("AOTAutogradCache requires triton 3.2.0")


def _get_debug_lines_for_cache_key(
    pickler: AOTAutogradCachePickler,
    details: AOTAutogradCacheDetails,
    key: str,
) -> list[str]:
    # debug_lines re-hashes every attribute individually and is expensive. Only
    # compute when debug logging is enabled.
    if not log.isEnabledFor(logging.DEBUG):
        return []

    debug_lines = pickler.debug_lines(details)
    log.debug(
        "Autograd graph cache hash details for key %s:\n%s",
        key,
        LazyString(lambda: "\n".join(debug_lines)),
    )
    return debug_lines


def autograd_cache_key(
    mod: torch.fx.GraphModule | torch._dynamo.utils.GmWrapper,
    example_inputs: Sequence[Any],
    config: AOTConfig,
    compiler_config_extra: CompilerConfigExtra | None = None,
    act_input_paths: ActInputPaths = (),
    # TODO: add args and parameters
) -> tuple[str, list[str]]:
    """
    Generate a unique hash of the FX graph for caching.
    """

    gm = mod.gm if isinstance(mod, torch._dynamo.utils.GmWrapper) else mod
    try:
        # Capture graph SymInt placeholder names before normalization so the
        # pickler can distinguish graph-native SymInts (deterministic names)
        # from MetaConverter-generated SymInts (non-deterministic names).
        graph_symint_names: set[str] = set()
        symint_name_map: dict[str, str] = {}
        if torch._functorch.config.autograd_cache_normalize_inputs:
            for n in gm.graph.find_nodes(op="placeholder", sort=True):
                if n.type == torch.SymInt:
                    graph_symint_names.add(n.target)
            j = 0
            for inp in example_inputs:
                if isinstance(inp, torch.SymInt):
                    symint_name_map[str(inp)] = f"s_{j}"
                    j += 1
        with sanitize_gm_for_cache(gm):
            check_cacheable(gm)
            _check_triton_cache_version()
            details = AOTAutogradCacheDetails(
                gm,
                example_inputs,
                config,
                create_fx_config(compiler_config_extra),
                act_input_paths,
            )
            pickler = AOTAutogradCachePickler(gm, symint_name_map, graph_symint_names)
            # The prefix distinguishes among the other kinds of objects we cache
            key = AOTAUTOGRAD_CACHE_PREFIX + pickler.get_hash(details)
            debug_lines = _get_debug_lines_for_cache_key(pickler, details, key)
            return key, debug_lines
    except Exception:
        # If enable_aot_compile is set, we're in AOT precompile mode where we always
        # want to use fallback nonce keys. Unlike caching, it's fine if we can't generate
        # a proper key because we are guaranteed in an AOT precompile world users are in
        # complete control of distributing and loading artifacts.
        if torch._functorch.config.bypass_autograd_cache_key:
            log.info(
                "Failed to generate AOTAutograd cache key; falling back to nonce due to enable_aot_compile",
                exc_info=True,
            )
            # Use UUID rather than random.random() so fallback keys are independent of
            # application RNG state and remain unique across processes with the same seed.
            return uuid.uuid4().hex, []
        else:
            raise


@contextlib.contextmanager
def sanitize_gm_for_cache(
    gm: torch.fx.GraphModule,
) -> Generator[None, None, None]:
    """
    Clears a few fields in a dynamo supplied Graph Module that are not stable between graph inputs, but don't
    affect inductor or aotdispatch correctness.

    These fields **can** be used by code calling into aotdispatch (namely, dynamo), so we can't null them out completely.

    To ensure that these fields are not accessed by inductor or aotdispatch, we clear them during AOTAutogradCache.load,
    and then put them back before returning. This way, we generate a cache key based off of a canonical graph
    without these fields, and also guarantee they aren't used to affect the cache's output.
    """
    # Mapping from each field to a default value
    IGNORED_FIELDS: dict[str, Any] = {
        # pyrefly: ignore [implicit-any]
        "meta": {},  # metadata used by export
        "compile_subgraph_reason": None,  # Used by dynamo only for logging, no change in inductor/autograd behavior
        "_param_name_to_source": None,  # Encapsulated by aot_config.aot_autograd_arg_pos_to_source
        "_backend_id": None,
    }
    saved_fields = {}
    for field, default_value in IGNORED_FIELDS.items():
        saved_fields[field] = getattr(gm, field, None)
        # Clear the field
        setattr(gm, field, default_value)
    try:
        with normalize_placeholder_names(gm):
            yield
    finally:
        for field, value in saved_fields.items():
            setattr(gm, field, value)


@CacheArtifactFactory.register
class AOTAutogradCacheArtifact(CacheArtifact):
    @override
    def populate_cache(self) -> None:
        AOTAutogradCache._write_to_local_cache(self.key, self.content)

    @override
    @staticmethod
    def type() -> str:
        return "aot_autograd"


# Helper function to unwrap all the wrappers we added during aotdispatch
# They get reapplied on cache load
def _unwrap_output_code(obj: object) -> OutputCode:
    while hasattr(obj, "__wrapped__"):
        obj = obj.__wrapped__
    if not isinstance(obj, OutputCode):
        raise AssertionError(f"expected OutputCode, got {type(obj)}")
    return obj


def _bundle_compiled_graphs(
    compiled_fw_func: OutputCode,
    compiled_bw_func: OutputCode | None,
    backward_state_indices: list[int] | None,
    num_symints_saved_for_bw: int | None,
) -> tuple[BundledCompiledForward[Any], BundledCompiledBackward[Any] | None]:
    """The forward and backward of a BundledAOTAutogradResult: the OutputCodes themselves."""
    compiled_fw_graph = _unwrap_output_code(compiled_fw_func)
    bundled_compiled_forward = BundledCompiledForward(compiled_fw_graph)
    bundled_compiled_backward = None
    if compiled_bw_func is not None:
        if backward_state_indices is None:
            raise AssertionError("backward_state_indices must not be None")
        if num_symints_saved_for_bw is None:
            raise AssertionError("num_symints_saved_for_bw must not be None")
        compiled_bw_graph = _unwrap_output_code(compiled_bw_func)
        bundled_compiled_backward = BundledCompiledBackward(
            compiled_bw_graph, backward_state_indices, num_symints_saved_for_bw
        )
    return bundled_compiled_forward, bundled_compiled_backward


def _fx_graph_cache_compiled_graphs(
    compiled_fw_func: OutputCode,
    compiled_bw_func: OutputCode | None,
    backward_state_indices: list[int] | None,
    num_symints_saved_for_bw: int | None,
) -> tuple[CompiledForward, CompiledBackward | None]:
    """The forward and backward of an AOTAutogradResult: their FXGraphCache keys."""
    fw_key = getattr(compiled_fw_func, "_fx_graph_cache_key", None)
    fw_debug_lines = getattr(compiled_fw_func, "_fx_graph_cache_debug_lines", [])

    if fw_key is None:
        raise AssertionError("fw_key must not be None")
    compiled_forward = CompiledForward(
        fx_graph_cache_info=(fw_key, fw_debug_lines),
        fx_graph_guard_expr=getattr(compiled_fw_func, "guards_expr", None),
    )
    compiled_backward = None
    if compiled_bw_func is not None:
        bw_key = getattr(compiled_bw_func, "_fx_graph_cache_key", None)
        bw_debug_lines = getattr(compiled_bw_func, "_fx_graph_cache_debug_lines", [])
        if bw_key is None:
            raise AssertionError("bw_key must not be None")
        if backward_state_indices is None:
            raise AssertionError("backward_state_indices must not be None")
        if num_symints_saved_for_bw is None:
            raise AssertionError("num_symints_saved_for_bw must not be None")
        compiled_backward = CompiledBackward(
            fx_graph_cache_info=(bw_key, bw_debug_lines),
            fx_graph_guard_expr=getattr(compiled_bw_func, "guards_expr", None),
            backward_state_indices=backward_state_indices,
            num_symints_saved_for_bw_=num_symints_saved_for_bw,
        )
    return compiled_forward, compiled_backward


@dataclasses.dataclass
class _CacheLoadReport:
    """
    What one AOTAutogradCache.try_load found (key, hit, miss or bypass, when that
    was decided, cache_info), and the steps that report it in counters, log lines
    and the events emitted at the end.
    """

    cache_info: dict[str, Any]
    cache_event_time: int
    cache_key: str | None = None
    cache_state: str | None = None

    def record_bypass(self, e: Exception, remote: bool) -> None:
        self.cache_key = None
        counters["aot_autograd"]["autograd_cache_bypass"] += 1
        log.info("Bypassing autograd cache due to: %s", e)
        self.cache_state = "bypass"
        self.cache_event_time = time.time_ns()
        self.cache_info["cache_bypass_reason"] = str(e)
        self.cache_info["cache_bypass_exception_type"] = type(e).__name__
        self.cache_info["cache_bypass_traceback"] = traceback.format_exc().split("\n")
        # TODO: this gets logged implicitly by cache_bypass_reason,
        # and here we explicitly log it into tlparse.
        # We may want to log this as an extra column in Scuba, though.
        self.cache_info["cache_bypass_hard_exception"] = not isinstance(
            e, BypassAOTAutogradCache
        )
        if remote:
            log_cache_bypass("bypass_aot_autograd", str(e))
        if config.strict_autograd_cache or torch._dynamo.config.strict_precompile:
            raise e

    def record_hit(self, entry: GenericAOTAutogradResult[Any, Any]) -> None:
        counters["aot_autograd"]["autograd_cache_hit"] += 1
        self.cache_state = "hit"
        self.cache_event_time = time.time_ns()
        forward_time_saved = entry.forward_time_taken_ns // 1e6
        backward_time_saved = entry.backward_time_taken_ns // 1e6
        self.cache_info.update(
            {
                "forward_time_saved_ms": forward_time_saved,
                "backward_time_saved_ms": backward_time_saved,
                "time_saved_ms": forward_time_saved + backward_time_saved,
            }
        )
        time_saved_ns = entry.forward_time_taken_ns + entry.backward_time_taken_ns
        # TODO: should we use the same field for remote cache time saved for both
        # FXGraphCache and AOTAutogradCache?
        # get_metrics_context().increment(...)
        if (
            ephemeral_increase := add_ephemeral_timeout_increase_for_distributed(
                time_saved_ns
            )
        ) != 0:
            self.cache_info["ephemeral_timeout_increase"] = ephemeral_increase

    def record_miss(self) -> None:
        log.info("AOTAutograd cache miss for key %s", self.cache_key)
        counters["aot_autograd"]["autograd_cache_miss"] += 1
        self.cache_state = "miss"
        self.cache_event_time = time.time_ns()

    def emit(self, debug_lines: list[str], local: bool, remote: bool) -> None:
        self.cache_info.update(
            {
                "key": self.cache_key,
                "cache_state": self.cache_state,
                "components": debug_lines,
            }
        )
        if chromium_event_log_active():
            CompileEventLogger.instant(
                f"autograd_cache_{self.cache_state}",
                metadata=self.cache_info,
                time_ns=self.cache_event_time,
            )
            CompileEventLogger.try_add_pt2_compile(
                "backend_compile",
                cache_state=self.cache_state,
                cache_event_time=self.cache_event_time,
                key=self.cache_info.get("key"),
                components=self.cache_info.get("components"),
                cache_bypass_reason=self.cache_info.get("cache_bypass_reason"),
                remote_cache_enabled=remote,
                local_cache_enabled=local,
            )

        torch._logging.trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": f"aotautograd_cache_{self.cache_state}",
                "encoding": "json",
            },
            payload_fn=lambda: json.dumps(self.cache_info),
        )


class AOTAutogradCache(GuardedCache[GenericAOTAutogradResult[Any, Any]]):
    """
    Caches the results of running AOTAutograd. This class mostly handles the save and load logic, whereas
    AOTAutogradResult handles the wrapping/unwrapping logic.

    Cache Inputs (AOTAutogradCacheDetails)
    - AOTAutogradCache takes in the following inputs, which are analogous to inputs given
        to AOTAutograd by dynamo:
        - A fx graph module generated by dynamo
        - A list of args, which consists of:
            - Symint inputs to the graph, generated by dynamo
            - The **real tensor** inputs, which inductor uses for cudagraphs
            - Notably, the real tensor inputs don't have symints in their metadata.
        AOTAutograd then retraces those real tensor arguments into FakeTensors later during execution.
        - A set of global configurations that affect AOTAutograd or Inductor behavior.

    It then generates a cache key given these values. Notably, this means AOTAutogradCache currently
    specializes on the sizes and strides of the real tensor inputs when dynamic shapes are turned on.
    In a later PR, we'll likely generate the cache key based on the FakeTensors AOTAutograd generates
    based on the real tensor inputs, which can contain symints.

    # Cache Outputs (AOTAutogradResult)
    - AOTAutogradCache caches the following values:
        - The compiled forward and backward functions from inductor, via keys to the FXGraphCache
        - Metadata to reconstruct the AOTModule from the compiled inductor artifacts
        - See AOTAutogradResult for more info

    [Note: Caching guards generated by AOTAutograd and Inductor]
    AOTAutograd and inductor both can introduce new guards to the shape environment. FXGraphCache saves guards with each
    compiled graph inductor generates. On a cache hit, AOTAutograd reloads the compiled forward and backward functions
    from FXGraphCache, giving it new symint arguments from the input args.
    FXGraphCache uses those symints and its saved guards to repopulate the ShapeEnv with guards.
    **No new guards are generated into the shape env after inductor finishes compiling**, so the guards
    saved by inductor are sufficient for correctness for both AOTAutograd and Inductor's caches.
    The exception is the StorageOverlapPartition guard AOTAutograd emits for graphs that mutate their inputs: it is
    not a ShapeEnv guard, so try_load re-emits it on a hit.
    """

    @staticmethod
    def clear() -> None:
        """Clear the cache"""
        shutil.rmtree(AOTAutogradCache._get_tmp_dir(), ignore_errors=True)

    @staticmethod
    def try_load(
        mod: torch.fx.GraphModule | torch._dynamo.utils.GmWrapper,
        args: list[Any],
        aot_config: AOTConfig,
        compiler_config_extra: CompilerConfigExtra | None,
        local: bool,
        remote: bool,
        act_input_paths: ActInputPaths = (),
        compile_region_name: str | None = None,
    ) -> tuple[Callable[..., Any] | None, AOTConfig]:
        """
        Load a result from the cache, and reconstruct a runtime wrapper around
        the object. On a cache miss, return an updated config carrying the
        cache metadata needed to save the eventual compile result.
        """
        compiled_fn = None
        report = _CacheLoadReport(cache_info={}, cache_event_time=time.time_ns())
        debug_lines: list[str] = []
        result: tuple[GenericAOTAutogradResult[Any, Any], bytes] | None = None

        # Most often this is BypassAOTAutogradCache, but
        # if there's ever different reason we can't cache,
        # we still never want to hard throw an exception, since
        # we can always fallback to a cache bypass.
        # As an example, if the user calls autograd via
        # standalone inductor, we will sometimes get a GraphModule
        # that doesn't actually have a `.graph` on it. Instead
        # of checking every single case, we safely catch the exception
        # in those cases.
        try:
            report.cache_key, debug_lines = autograd_cache_key(
                mod, args, aot_config, compiler_config_extra, act_input_paths
            )
            if resolve_compiled_graph_wrapper() is None:
                result = AOTAutogradCache._lookup(
                    report.cache_key, local, remote, args, report.cache_info, aot_config
                )
            else:
                report.cache_info["cache_status_detailed"] = (
                    "skipped: compiled_graph_wrapper is set"
                )
        except Exception as e:
            report.record_bypass(e, remote)

        # Outside the try so bypassing ranks reach it too, and before the load rather
        # than after: the load ends in _check_guards, which installs the entry's guards
        # into the ShapeEnv (see [Note: Caching guards generated by AOTAutograd and
        # Inductor]). Dropping the callable does not undo that, so a rank rejected post
        # load would recompile under constraints the cleanly missing ranks never saw.
        if not sync_cache_decision_cross_ranks(result is not None):
            result = None

        if result is not None:
            (entry, pickled_content) = result
            compiled_fn = AOTAutogradCache._load_entry(
                entry,
                pickled_content,
                args,
                aot_config,
                compiler_config_extra,
                compile_region_name,
                report,
                remote,
            )

            # Unanimous above, so every rank reaches this backstop. It catches the one
            # asymmetry the first sync cannot see: an entry that loaded here but whose
            # FXGraphCache missed on another rank. FXGraphCacheMiss is raised before
            # _check_guards, so this does leave the ShapeEnv lopsided and only buys
            # lockstep recompiling instead of a hang, which is enough for a window that
            # needs the two caches to disagree with each other.
            if not sync_cache_decision_cross_ranks(compiled_fn is not None):
                compiled_fn = None

            # Reported only once the hit is final, so a rank whose hit was rejected falls
            # through to the miss tail instead: no autograd_cache_hit, no time saved in
            # cache_info, and no ephemeral timeout bump for time it is about to spend
            # compiling anyway. cache_status_detailed, which _lookup already put in
            # cache_info, is deliberately left alone: it describes what the lookup found,
            # which is true either way.
            if compiled_fn is not None:
                log.info("AOTAutograd cache hit for key %s", report.cache_key)
                AOTAutogradCache._add_storage_overlap_guard_on_hit(
                    entry.runtime_metadata, aot_config, args
                )
                report.record_hit(entry)

        if compiled_fn is None and report.cache_state is None:
            report.record_miss()

        if compiled_fn is None:
            aot_config = AOTAutogradCache._with_cache_info_for_save(
                aot_config, report.cache_key, args
            )

        report.emit(debug_lines, local, remote)
        return compiled_fn, aot_config

    @staticmethod
    def _load_entry(
        entry: GenericAOTAutogradResult[Any, Any],
        pickled_content: bytes,
        args: list[Any],
        aot_config: AOTConfig,
        compiler_config_extra: CompilerConfigExtra | None,
        compile_region_name: str | None,
        report: _CacheLoadReport,
        remote: bool,
    ) -> Callable[..., Any] | None:
        """Build the runtime function of a cache hit, or return None if that fails."""
        compiled_fn = None
        try:
            fx_config = create_fx_config(compiler_config_extra, compile_region_name)
            if compiler_config_extra is not None:
                fx_config["graph_id"] = compiler_config_extra.graph_id
            compiled_fn = entry.wrap_post_compile(args, aot_config, fx_config)
            # Make the compiled_fn serializable, where the serialize function just
            # makes a copy of the original entry before post compile via the pickled content
            compiled_fn = SerializableCompiledFunction(
                compiled_fn, lambda: pickle.loads(pickled_content)
            )
        # Count missing the FXGraphCache as a miss not a bypass, which is what
        # leaving cache_state unset gets us from the tail of try_load.
        except FXGraphCacheMiss as e:
            if config.strict_autograd_cache or torch._dynamo.config.strict_precompile:
                raise e
        except Exception as e:
            report.record_bypass(e, remote)
        return compiled_fn

    @staticmethod
    def _with_cache_info_for_save(
        aot_config: AOTConfig, cache_key: str | None, args: list[Any]
    ) -> AOTConfig:
        # Set the cache key so we can save a cache result later
        symints = AOTAutogradCache._filter_backed_symints(args)
        if cache_key is not None:
            aot_config = dataclasses.replace(
                aot_config,
                cache_info=AOTAutogradCacheInfo(
                    cache_key,
                    time.time_ns(),
                    forward_symints=symints,
                ),
            )
        return aot_config

    @staticmethod
    def _add_storage_overlap_guard_on_hit(
        meta: ViewAndMutationMeta, aot_config: AOTConfig, args: list[Any]
    ) -> None:
        # The trace path emits this guard during graph capture, which a
        # cache hit skips.
        bw_mutated = meta.indices_of_inputs_that_requires_grad_with_mutations_in_bw
        if _use_storage_overlap_partition_guard():
            if any(i.mutates_data for i in meta.input_info):
                add_input_mutation_storage_overlap_partition_guard(aot_config, args)
            elif bw_mutated:
                # As on the trace path, inputs mutated only in the
                # backward get no guard when unbacked sizes make the
                # overlap undecidable.
                with contextlib.suppress(GuardOnDataDependentSymNode):
                    add_input_mutation_storage_overlap_partition_guard(aot_config, args)

    @classmethod
    def generate_guards_expression(
        cls: type[AOTAutogradCache], cache_info: AOTAutogradCacheInfo
    ) -> str | None:
        shape_env = cls._get_shape_env()

        if shape_env is None:
            return None

        symints = cache_info.forward_symints
        guards = shape_env.get_pruned_guards(symints)
        return shape_env.produce_guards_expression(placeholders=symints, guards=guards)

    @classmethod
    def _get_tmp_dir(cls: type[AOTAutogradCache]) -> str:
        """
        Get the toplevel temporary directory for storing compiled graphs.
        """
        return os.path.join(cache_dir(), "aotautograd")

    @classmethod
    def _get_tmp_dir_for_key(cls: type[AOTAutogradCache], _key: str) -> str:
        """
        Get the toplevel temporary directory for storing compiled graphs.
        """
        return os.path.join(cls._get_tmp_dir(), _key)

    @classmethod
    def _record_result(
        cls: type[AOTAutogradCache],
        key: str,
        local_hit: bool,
        local_miss: bool,
        remote_hit: bool,
        remote_miss: bool,
    ) -> None:
        """
        Called by GuardedCache to record hit/miss statistics.
        """
        if local_hit:
            cache_stats.hit("LocalAOTAutogradCache")
            CompileEventLogger.try_(
                CompileEventLogger.increment_toplevel,
                "aotautograd_local_cache_hit_count",
            )
        if remote_hit:
            CompileEventLogger.try_(
                CompileEventLogger.increment_toplevel,
                "aotautograd_remote_cache_hit_count",
            )
        if local_miss:
            cache_stats.miss("LocalAOTAutogradCache")
            CompileEventLogger.try_(
                CompileEventLogger.increment_toplevel,
                "aotautograd_local_cache_miss_count",
            )
        if remote_miss:
            CompileEventLogger.try_(
                CompileEventLogger.increment_toplevel,
                "aotautograd_remote_cache_miss_count",
            )

    @staticmethod
    def evaluate_guards(guard_expr: str, hints: list[int] | list[torch.SymInt]) -> bool:
        if torch._inductor.config.unsafe_skip_cache_dynamic_shape_guards:
            return True
        shape_env = AOTAutogradCache._get_shape_env()
        if shape_env is None:
            raise AssertionError("shape_env must not be None")
        result = shape_env.evaluate_guards_expression(guard_expr, hints)
        return result

    @staticmethod
    def _lookup(
        key: str,
        local: bool,
        remote: bool,
        args: list[Any],
        cache_info: dict[str, Any],
        aot_config: AOTConfig | None,
    ) -> tuple[GenericAOTAutogradResult[Any, Any], bytes] | None:
        """Given a key generated by AOTAutogradCachePickler, look up its location in the cache."""
        remote_cache: RemoteCache[JsonDataTy] | None = None
        if remote:
            remote_cache = AOTAutogradCache.get_remote_cache()

        symints = AOTAutogradCache._filter_backed_symints(args)
        hints = [guarding_hint_or_throw(s) for s in symints]
        entry = None
        pickled_content = None
        try:
            (
                entry,
                pickled_content,
                guard_info,
            ) = AOTAutogradCache.find_guarded_entry(
                key, local, remote_cache, AOTAutogradCache.evaluate_guards, hints
            )

            if entry is None and guard_info["cache_status_detailed"] == "guard_miss":
                counters["aot_autograd"]["autograd_cache_guard_miss"] += 1
            cache_info.update(guard_info)
            CacheArtifactRecorder(
                AOTAutogradCacheArtifact.type(), key
            ).record_if_present(pickled_content)
            if entry is not None:
                AOTAutogradCache._record_precompile_artifact(entry, aot_config)
        except Exception as e:
            log.info("AOTAutograd cache unable to load compiled graph: %s", e)
            if config.strict_autograd_cache:
                raise e
        if entry is None:
            return None
        if pickled_content is None:
            raise AssertionError(
                "pickled_content must not be None when entry is not None"
            )
        return (entry, pickled_content)

    @staticmethod
    def _record_precompile_artifact(
        entry: GenericAOTAutogradResult[Any, Any], aot_config: AOTConfig | None
    ) -> None:
        """
        On a cache hit while bundling for precompile, record the entry under the
        current run's precompile backend id.
        """
        if (
            should_bundle_autograd_cache()
            and aot_config is not None
            and aot_config.precompile_backend_id is not None
        ):
            # NB: We don't want to use the cached aot_config.precompile_backend_id
            # 1. because we set it to None on save 2. even if we didn't, this new run
            # that cache hit has a *new* backend id associated with it.
            PrecompileContext.record_artifact(
                BundledAOTAutogradCacheArtifact(aot_config.precompile_backend_id, entry)
            )

    @staticmethod
    def _write_to_local_cache(key: str, content: bytes) -> None:
        """Write an entry to the local cache."""
        subdir = AOTAutogradCache._get_tmp_dir_for_key(key)

        # Use a hash of the serialized entry to get a unique file
        # name. The specific name doesn't matter since a lookup involves
        # iterating over all entries in the parent subdir.
        path = os.path.join(subdir, sha256_hash(content))
        log.info("Writing AOTAutograd cache entry to %s", path)
        write_atomic(path, content, make_dirs=True)

    @staticmethod
    def _find_unpicklable_field(
        entry: GenericAOTAutogradResult[Any, Any],
    ) -> str | None:
        """Find which field of entry is causing pickle to fail."""
        # pyrefly: ignore [implicit-any]
        fields = []
        if hasattr(entry, "__dataclass_fields__"):
            fields = list(entry.__dataclass_fields__.keys())
        elif hasattr(entry, "__dict__"):
            fields = list(entry.__dict__.keys())

        for name in fields:
            try:
                pickle.dumps(getattr(entry, name))
            except Exception:
                return name
        return None

    @staticmethod
    def _pickle_entry(
        entry: GenericAOTAutogradResult[Any, Any], remote: bool
    ) -> bytes | None:
        """Pickle entry, returning None on failure."""
        try:
            with torch.utils._python_dispatch._disable_current_modes():
                return pickle.dumps(entry)
        except (pickle.PicklingError, TypeError, AttributeError) as e:
            bad_field = AOTAutogradCache._find_unpicklable_field(entry)
            error_str = str(e)
            log.warning("AOTAutograd cache unable to serialize compiled graph: %s", e)
            torch._logging.trace_structured(
                "artifact",
                metadata_fn=lambda: {
                    "name": "aotautograd_cache_pickle_failure",
                    "encoding": "json",
                },
                payload_fn=lambda: json.dumps({"error": error_str, "field": bad_field}),
            )
            if remote:
                log_cache_bypass(
                    "bypass_aot_autograd", "Unable to serialize: " + str(e)
                )
            if config.strict_autograd_cache:
                raise
            return None

    @staticmethod
    def _handle_save_error(e: Exception, remote: bool, is_bypass: bool) -> None:
        """Handle exceptions during save, re-raising if strict mode is enabled."""
        if is_bypass:
            counters["aot_autograd"]["autograd_cache_bypass"] += 1
            log.info("Bypassing autograd cache due to: %s", e)
            bypass_reason = str(e)
        else:
            log.warning("AOTAutograd cache unable to serialize compiled graph: %s", e)
            bypass_reason = "Unable to serialize: " + str(e)
        if remote:
            log_cache_bypass("bypass_aot_autograd", bypass_reason)
        if config.strict_autograd_cache:
            raise e

    @staticmethod
    def save(key: str, entry: GenericAOTAutogradResult[Any, Any], remote: bool) -> None:
        """Save a single entry into the cache."""
        content: bytes | None = None
        try:
            entry.pre_save()
            content = AOTAutogradCache._pickle_entry(entry, remote)
            if content is None:
                return None
            CacheArtifactRecorder(AOTAutogradCacheArtifact.type(), key).record(content)
            if (
                should_bundle_autograd_cache()
                and entry.sanitized_aot_config.precompile_backend_id is not None
            ):
                precompile_key = entry.sanitized_aot_config.precompile_backend_id
                artifact = BundledAOTAutogradCacheArtifact(precompile_key, entry)
                entry.sanitized_aot_config.precompile_backend_id = None
                PrecompileContext.record_artifact(artifact)
            try:
                AOTAutogradCache._write_to_local_cache(key, content)
            except OSError as e:
                # The local cache root is shared across processes, so a concurrent
                # AOTAutogradCache.clear() can remove the key's subdir between the
                # temp write and the rename inside write_atomic(). Losing that race
                # means we don't save the entry; it is not a bypass, and it is not a
                # reason to fail the compile, so don't re-raise even in strict mode.
                log.warning("AOTAutograd cache unable to write compiled graph: %s", e)
                return None
            counters["aot_autograd"]["autograd_cache_saved"] += 1
            cache_stats.put("LocalAOTAutogradCache")
        except BypassAOTAutogradCache as e:
            AOTAutogradCache._handle_save_error(e, remote, is_bypass=True)
            return None
        except Exception as e:
            AOTAutogradCache._handle_save_error(e, remote, is_bypass=False)
            return None

        if remote:
            remote_cache = AOTAutogradCache.get_remote_cache()
            if remote_cache is not None:
                time_taken_ms = int(
                    (entry.forward_time_taken_ns + entry.backward_time_taken_ns) // 1e6
                )
                cache_data: JsonDataTy = {
                    "data": base64.b64encode(content).decode("ascii"),
                    "time_taken_ms": time_taken_ms,
                }
                remote_cache.put(key, cache_data)

    @staticmethod
    @functools.cache
    def get_remote_cache() -> RemoteCache[JsonDataTy] | None:
        """
        Attempts to load the remote cache, returns None on error.
        """
        cache_id = "autograd-experimental"
        return create_cache(
            cache_id,
            config.is_fbcode(),
            "FbRemoteAOTAutogradCache",
            "RemoteAOTAutogradCache",
        )

    @staticmethod
    def make_entry(
        compiled_fw_func: OutputCode,
        compiled_bw_func: OutputCode | None,
        aot_joint_graph_str: str | None,
        aot_forward_graph_str: str | None,
        aot_backward_graph_str: str | None,
        runtime_metadata: ViewAndMutationMeta,
        dispatch_wrappers: list[CompilerWrapper],
        maybe_subclass_meta: SubclassMeta | None,
        num_fw_outs_saved_for_bw: int | None,
        indices_of_inps_to_detach: list[int],
        forward_time_taken_ns: int,
        backward_time_taken_ns: int,
        sanitized_aot_config: CacheableAOTConfig,
        guards_expr: str | None,
        backward_state_indices: list[int] | None,
        num_symints_saved_for_bw: int | None,
        serialized_bw_module: SerializedGraphModule | None,
        min_cut_info_str: str | None,
    ) -> GenericAOTAutogradResult[Any, Any]:
        if should_bundle_autograd_cache():
            compiled_forward, compiled_backward = _bundle_compiled_graphs(
                compiled_fw_func,
                compiled_bw_func,
                backward_state_indices,
                num_symints_saved_for_bw,
            )
            return BundledAOTAutogradResult(
                compiled_fw=compiled_forward,
                compiled_bw=compiled_backward,
                aot_joint_graph_str=aot_joint_graph_str,
                aot_forward_graph_str=aot_forward_graph_str,
                aot_backward_graph_str=aot_backward_graph_str,
                min_cut_info_str=min_cut_info_str,
                runtime_metadata=runtime_metadata,
                dispatch_wrappers=dispatch_wrappers,
                maybe_subclass_meta=maybe_subclass_meta,
                num_fw_outs_saved_for_bw=num_fw_outs_saved_for_bw,
                indices_of_inps_to_detach=indices_of_inps_to_detach,
                forward_time_taken_ns=forward_time_taken_ns,
                backward_time_taken_ns=backward_time_taken_ns,
                sanitized_aot_config=sanitized_aot_config,
                guards_expr=guards_expr,
                serialized_bw_module=serialized_bw_module,
            )

        else:
            compiled_forward, compiled_backward = _fx_graph_cache_compiled_graphs(
                compiled_fw_func,
                compiled_bw_func,
                backward_state_indices,
                num_symints_saved_for_bw,
            )
            return AOTAutogradResult(
                compiled_fw=compiled_forward,
                compiled_bw=compiled_backward,
                aot_joint_graph_str=aot_joint_graph_str,
                aot_forward_graph_str=aot_forward_graph_str,
                aot_backward_graph_str=aot_backward_graph_str,
                min_cut_info_str=min_cut_info_str,
                runtime_metadata=runtime_metadata,
                dispatch_wrappers=dispatch_wrappers,
                maybe_subclass_meta=maybe_subclass_meta,
                num_fw_outs_saved_for_bw=num_fw_outs_saved_for_bw,
                indices_of_inps_to_detach=indices_of_inps_to_detach,
                forward_time_taken_ns=forward_time_taken_ns,
                backward_time_taken_ns=backward_time_taken_ns,
                sanitized_aot_config=sanitized_aot_config,
                guards_expr=guards_expr,
                serialized_bw_module=serialized_bw_module,
            )
