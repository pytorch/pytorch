import os
import sys
from collections.abc import Callable
from typing import Any, cast, Literal, TYPE_CHECKING

import torch
import torch._inductor.custom_graph_pass
from torch._environment import is_fbcode
from torch.utils._config_module import (
    Config,
    deprecated_alias_fields_from,
    get_tristate_env,
    install_config_module,
)
from torch.utils._triton import triton_compile_iq_enabled


if TYPE_CHECKING:
    from torch._inductor.choices import InductorChoices
    from torch._inductor.cudagraph_utils import CUDAGraphPolicy

inplace_padding = os.environ.get("TORCHINDUCTOR_INPLACE_PADDING", "1") == "1"
can_inplace_pad_graph_input = False  # ease testing


def fx_graph_remote_cache_default() -> bool | None:
    return get_tristate_env("TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE")


def vec_isa_ok_default() -> bool | None:
    if os.environ.get("TORCHINDUCTOR_VEC_ISA_OK") == "1":
        return True
    if os.environ.get("TORCHINDUCTOR_VEC_ISA_OK") == "0":
        return False
    return None


def autotune_remote_cache_default() -> bool | None:
    return get_tristate_env("TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE")


def bundled_autotune_remote_cache_default() -> bool | None:
    return get_tristate_env("TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE")


def bundle_triton_into_fx_graph_cache_default() -> bool | None:
    return get_tristate_env(
        "TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE",
        True if not is_fbcode() else None,
    )


def autotune_at_compile_time_default() -> bool | None:
    return get_tristate_env("TORCHINDUCTOR_AUTOTUNE_AT_COMPILE_TIME")


def lite_mode_default(lite_value: bool, default: bool) -> bool:
    """Default for a knob that lite_mode_options overrides.

    TORCHINDUCTOR_LITE_MODE=1 installs the same bundle as
    torch.compile(mode="lite"), so an existing test list can be re-run under
    all-fallback mode without editing the tests, and so the setting reaches
    model-generation subprocesses (e.g. test/cpp/aoti_inference). Keep this a
    function rather than a module-level bool: a bool would be picked up as a
    settable config entry that silently does nothing after import.
    """
    if os.environ.get("TORCHINDUCTOR_LITE_MODE") == "1":
        return lite_value
    return default


def static_cuda_launcher_default() -> bool:
    STATIC_CUDA_LAUNCHER_VERSION = 2

    if triton_compile_iq_enabled():
        # fbtriton's compile_iq collect/apply hooks run in Triton's launcher, which the static
        # launcher bypasses.
        if os.environ.get("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER") == "1":
            import logging

            log = logging.getLogger(__name__)
            log.warning(
                "Ignoring TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=1: TRITON_COMPILE_IQ_COLLECT "
                "and TRITON_COMPILE_IQ_APPLY require Triton's launcher."
            )
        return False
    elif "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER" in os.environ:
        return os.environ.get("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER") == "1"
    elif is_fbcode():
        version = torch._utils_internal.justknobs_getval_int(
            "pytorch/inductor:static_cuda_launcher_version"
        )
        return version <= STATIC_CUDA_LAUNCHER_VERSION
    else:
        # Default true in OSS
        return True


def prologue_fusion_enabled() -> bool:
    ENABLE_PROLOGUE_FUSION_VERSION = 0

    if "TORCHINDUCTOR_PROLOGUE_FUSION" in os.environ:
        return os.environ.get("TORCHINDUCTOR_PROLOGUE_FUSION") == "1"
    elif is_fbcode():
        jk_name = "pytorch/inductor:prologue_fusion_version"
        version = torch._utils_internal.justknobs_getval_int(jk_name)
        return version <= ENABLE_PROLOGUE_FUSION_VERSION
    else:
        return True


# Enable auto_functionalized_v2 (enabled by default)
enable_auto_functionalized_v2 = (
    os.environ.get("TORCHDYNAMO_AUTO_FUNCTIONALIZED_V2", "1") == "1"
)

# add some debug printouts
debug = False

# Whether to disable a progress bar for autotuning
disable_progress = True

# Whether to enable printing the source code for each future
verbose_progress = False

# Configurable compile worker logging path for subproc_pool
worker_log_path = (
    "/logs/dedicated_log_torch_compile_worker_rank" if is_fbcode() else None
)

# precompilation timeout
precompilation_timeout_seconds: int = int(
    os.environ.get("TORCHINDUCTOR_PRECOMPILATION_TIMEOUT_SECONDS", 60 * 5)
)

# use fx aot graph codegen cache
fx_graph_cache: bool = Config(
    justknob="pytorch/remote_cache:enable_local_fx_graph_cache",
    env_name_default="TORCHINDUCTOR_FX_GRAPH_CACHE_DEFAULT",
    env_name_force="TORCHINDUCTOR_FX_GRAPH_CACHE",
    default=True,
)

remote_gemm_autotune_cache: bool = False

# use remote fx aot graph codegen cache
# False: Disables the cache
# True: Enables the cache
# None: Not set -- Off for OSS, JustKnobs based for internal
fx_graph_remote_cache: bool | None = fx_graph_remote_cache_default()

# should we bundle triton caching into fx graph cache
bundle_triton_into_fx_graph_cache: bool | None = (
    bundle_triton_into_fx_graph_cache_default()
)

non_blocking_remote_cache_write: bool = Config(
    justknob="pytorch/remote_cache:enable_non_blocking_remote_cache_write_v2",
    env_name_force="TORCHINDUCTOR_NON_BLOCKING_REMOTE_CACHE_WRITE",
    default=True,
)

# Enable autotune local cache.
#
# See bundled_autotune_remote_cache for the effect this flag has on the bundled
# remote cache.
autotune_local_cache: bool = True

# Enable autotune remote cache.
#
# Enables/disables the autotune remote cache regardless of the state of
# autotune_local_cache. If both local and remote are enabled then on write both
# are written and on read local is checked first and only on a cache miss is
# remote read.
#
# False: Disables the cache
# True: Enables the cache
# None: Not set -- Off for OSS, JustKnobs based for internal
autotune_remote_cache: bool | None = autotune_remote_cache_default()

# Enable bundled autotune cache.
#
# Enables/disables the bundled autotune cache regardless of the state of
# autotune_remote_cache. However it does depend on the local cache for local
# state management - as a result if the local cache is disabled this will also
# disable the bundled autotune cache.
#
# False: Disables the cache
# True: Enables the cache (requires autotune_local_cache)
# None: Not set -- Off for OSS, JustKnobs based for internal
bundled_autotune_remote_cache: bool | None = bundled_autotune_remote_cache_default()

# See torch.compiler.config.force_disable_caches
force_disable_caches: bool = Config(alias="torch.compiler.config.force_disable_caches")

# Unsafe way to skip dynamic shape guards to get faster cache load
unsafe_skip_cache_dynamic_shape_guards: bool = False

# Unsafe way to mark non torch functions as safe to cache
# dictionary is from function name -> cache key
# Any function name in the dictionary will be allowed to be cacheable
# by AOTAutogradCache and FxGraphCache.
# changing the cache key value will change the resulting
# FXGraphCache key.
# Example usage:
# torch._inductor.config.unsafe_marked_cacheable_functions = {
# 'torch.ops.my_function' : torch.__version__
# }
# The above example causes the custom op torch.ops.my_function to be cacheable,
# and for cache keys to be keyed by the current torch version
unsafe_marked_cacheable_functions: dict[str, str] = {}

# sleep in inductor for testing
sleep_sec_TESTING_ONLY: int | None = None

# The default layout constraint for user-defined triton kernels.
# See "The default layout constraint for custom operators" for options.
triton_kernel_default_layout_constraint: Literal[
    "needs_fixed_stride_order", "flexible_layout"
] = "needs_fixed_stride_order"

# use cpp wrapper instead of python wrapper
# incompatible with disable_cpp_codegen
cpp_wrapper: bool = os.environ.get("TORCHINDUCTOR_CPP_WRAPPER", "0") == "1"

# controls whether to compile entry and kernel separately for cpp_wrapper mode.
# turn on this option to compile entry and kernel separately and minimize compile time of the entry part.
# see https://github.com/pytorch/pytorch/pull/148773
# Note: compiling entry and kernel separately may have a non-negligible impact on the performance.
# see https://github.com/pytorch/pytorch/issues/156037
cpp_wrapper_build_separate: bool = (
    os.environ.get("TORCHINDUCTOR_CPP_WRAPPER_BUILD_SEPARATE", "0") == "1"
)

fx_wrapper: bool = os.environ.get("TORCHINDUCTOR_FX_WRAPPER", "0") == "1"

# Controls automatic precompiling of common include files for codecache.CppCodeCache
# (i.e. for cpp_wrapper mode and for cpp kernels on CPU).  AOTI header precompiling is
# controlled by a separate flag.
cpp_cache_precompile_headers: bool = (
    os.environ.get(
        "TORCHINDUCTOR_CPP_CACHE_PRECOMPILE_HEADERS", "0" if is_fbcode() else "1"
    )
    == "1"
)

online_softmax = os.environ.get("TORCHINDUCTOR_ONLINE_SOFTMAX", "1") == "1"

apply_gumbel_max_trick = (
    os.environ.get("TORCHINDUCTOR_APPLY_GUMBEL_MAX_TRICK", "1") == "1"
)

# dead code elimination
dce = False

# assume weight tensors are fixed size
static_weight_shapes = True

# put correctness assertions in generated code
size_asserts = os.environ.get("TORCHINDUCTOR_SIZE_ASSERTS", "1") == "1"
nan_asserts = os.environ.get("TORCHINDUCTOR_NAN_ASSERTS") == "1"
runtime_triton_nan_asserts = (
    os.environ.get("TORCHINDUCTOR_RUNTIME_TRITON_NAN_ASSERTS") == "1"
)
scalar_asserts = os.environ.get("TORCHINDUCTOR_SCALAR_ASSERTS", "1") == "1"

# Skips codegen for range bounds, a subset of scalar_asserts. These are
# inequalities between a symbol and a constant (e.g. u0 >= 4). This is unsafe
# because the skipped assertions check expected shape invariants, including
# hand-written torch._check().
unsafe_skip_scalar_range_asserts = (
    os.environ.get("TORCHINDUCTOR_UNSAFE_SKIP_SCALAR_RANGE_ASSERTS") == "1"
)

# Disable by default in fbcode
alignment_asserts = (
    os.environ.get("TORCHINDUCTOR_ALIGNMENT_ASSERTS", "0" if is_fbcode() else "1")
    == "1"
)

# Strict mode for input alignment: assert alignment of graph inputs which
# were codegenned under the assumption that they are aligned, instead of the
# runtime silently realigning misaligned inputs with a clone.
alignment_asserts_inputs = (
    os.environ.get("TORCHINDUCTOR_ALIGNMENT_ASSERTS_INPUTS") == "1"
)

# enable loop reordering based on input orders
pick_loop_orders = True

# reuse a kernel input as the output
inplace_buffers = True

# Ignore fusion profitability for view scatters in the post-grad FX reinplace pass.
# All-reduce retains its layout and symmetric-memory guards.
reinplace_whenever_possible = False

# reuse a buffer for an unrelated purpose
allow_buffer_reuse = lite_mode_default(False, True)

# Enable pooled allocations for non-output tensors
memory_planning = os.environ.get("TORCHINDUCTOR_MEMORY_PLANNING", "0") == "1"

# Enable to allow using ftz variant of exponenet instruction in triton codegen.
use_fast_math = os.environ.get("TORCHINDUCTOR_USE_FAST_MATH") == "1"

# Use slower compare/select reductions for their ordered signed-zero tie behavior.
# NaNs are propagated regardless of this setting.
strict_signed_zero = False

# How to organize memory under memory_planning=True:
# - "none": do not try to pool storage, just reuse
# - "intermediates": all non-outputs share storage, outputs each get unique storage
# - "outputs": two pools, one for intermediates (freed on return) and one for outputs
# - "combined": a single pool for both intermediates and outputs
# pyrefly: ignore [bad-assignment]
memory_pool: Literal["none", "intermediates", "outputs", "combined"] = os.environ.get(
    "TORCHINDUCTOR_MEMORY_POOL", "intermediates"
)  # type: ignore[assignment]

# codegen benchmark harness
benchmark_harness = True

# fuse pointwise into templates epilogues
epilogue_fusion = True

# fuse atomic-add scatter mutations into Triton template epilogues
# Disabled by default because performance depends on index contention.
epilogue_fusion_with_atomic_add = False

# fuse pointwise into template prologues
prologue_fusion = prologue_fusion_enabled()

# Fuse prologues that must compute in fp32 into low-precision templates too (e.g.
# a bit-feature expansion feeding an fp16 GEMM), skipping the check that such a
# prologue is not profitable. Without benchmark_template_fusion nothing measures
# whether such a fusion pays off.
prologue_fusion_allow_upcast: bool = False

# do epilogue fusions before other fusions
epilogue_fusion_first = False

# do epilogue fusions for user defined triton kernels
epilogue_fusion_user_defined_triton_kernel = False

# enable pattern match+replace optimizations
pattern_matcher = True

# set to True to enable the back-to-back GEMM pass
b2b_gemm_pass = False

# Rewrite mm(view(clone(T)), w), the copy of a strided activation T (e.g. a token-axis linear on
# x.transpose(1, 2)) folded into one GEMM, into a bmm with a broadcast weight that reads T in place and
# keeps the mm's output layout. See fx_passes/strided_mm_to_bmm.py. It only fires on CUDA (and ROCm)
# tensors and with numerics="default".
strided_mm_to_bmm = True

# fuse shared var/std reduction computations in the post-grad pattern matcher.
# opt-in until scheduler-level dedup is implemented.
var_std_reduction_dedup = False

# register custom graph optimization pass hook. so far, pre/post passes are
# only applied before/after pattern_matcher in post_grad_passes.
#
# Implement CustomGraphPass to allow Inductor to graph compiled artifacts
# to which your custom passes have been applied:
post_grad_custom_pre_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None
post_grad_custom_post_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None

# Allow users to pass in custom partition function
custom_partitioner_fn: torch._inductor.custom_graph_pass.CustomPartitionerFnType = None

# Registers a custom joint graph pass.
joint_custom_pre_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None
joint_custom_post_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None

# Registers a custom pregrad pass. Note that the pre-grad IR is 1.
# non-functional, 2. non-normalized, and 3. prone to change. Ideally we should
# use post-grad passes.
pre_grad_custom_pass: torch._inductor.custom_graph_pass.CustomGraphPassType = None

# Registers a custom pass to be run right before fusion in Inductor scheduler.
# WARNING: Inductor scheduler IR is at prototype stage and subject to change,
# hence custom IR passes built on top of it might break in the future.
_pre_fusion_custom_pass: (
    torch._inductor.custom_graph_pass.CustomSchedulerPassCallable | None
) = None

# Registers a custom pass to be run right after fusion in Inductor scheduler.
# WARNING: Inductor scheduler IR is at prototype stage and subject to change,
# hence custom IR passes built on top of it might break in the future.
_post_fusion_custom_pass: (
    torch._inductor.custom_graph_pass.CustomSchedulerPassCallable | None
) = None

# Deprecated
split_cat_fx_passes = True

# Optimize conv-batchnorm if batchnorm is in eval mode. Slightly reduces numerical stability.
efficient_conv_bn_eval_fx_passes = False

# Enable predispatch aten IR for export
is_predispatch = False

# Deprecated
group_fusion = False

# Deprecated
batch_fusion = True

# Pre grad fusion and options in order, set to empty dict to disable fusion.
# Call `torch._inductor.fx_passes.group_batch_fusion.list_group_batch_fusions()` to see available fusions.
# batch fusion options:
# batch_linear
# cat_linear
# batch_layernorm
# batch_tanh
# batch_relu
# batch_sigmoid

# split cat fusion options:
# normalization_pass
# remove_split_with_size_one_pass
# merge_getitem_cat_pass
# merge_stack_tahn_unbind
# merge_splits_pass
# mutate_cat_pass
# split_cat_pass
pre_grad_fusion_options: dict[str, dict[str, Any]] = {}

# Post grad fusion and options, set to empty dict to disable fusion.
# Call `torch._inductor.fx_passes.group_batch_fusion.list_group_batch_fusions(False)` to see available fusions.
# batch_linear_lhs is enabled by default on XPU with static split widths.
# Assign a merged dict to keep these defaults; assigning a new dict replaces
# them. Keys: devices (device types or torch.device), min_fuse_set_size,
# static_widths_only, max_fuse_tensor_bytes_batch_linear_lhs (max fused weight
# bytes plus copies for returned outputs), and skip_user_visible (skip
# projections whose outputs reach the graph output; enabled in the shipped
# default). All keys live only in the shipped entry: a partial
# batch_linear_lhs dict drops the unset keys (devices, static_widths_only,
# skip_user_visible, and the cap), so a partial opt-in can fuse on every device.
# A group whose fused bytes are not statically known is declined under a cap.
# The devices key is consumed by the graph-level group/batch fusion filter;
# other post-grad pattern passes that read post_grad_fusion_options directly do
# not consume it. Only batch_linear_lhs additionally checks it per node. Device
# indices are ignored at graph level.
post_grad_fusion_options: dict[str, dict[str, Any]] = {
    "batch_linear_lhs": {
        "devices": ("xpu",),
        "min_fuse_set_size": 2,
        "static_widths_only": True,
        "max_fuse_tensor_bytes_batch_linear_lhs": 4 << 20,
        "skip_user_visible": True,
    },
}

# enable reordering pass for improving memory locality
reorder_for_locality = True

# Also run reorder_for_locality (a semantics-preserving pass; see
# reorder_for_locality in fx_passes/post_grad.py for the cases it guards) on
# training graphs, not just inference. Default off. Gated by reorder_for_locality
# above: enabling this while that is False does nothing.
reorder_for_locality_in_training = (
    os.environ.get("TORCHINDUCTOR_REORDER_LOCALITY_TRAINING", "0") == "1"
)

# Scale down Rn_BLOCK for better occupancy
dynamic_scale_rblock = os.environ.get("TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK", "1") == "1"

# this forces fusion for int_mm with mul. Needed when you want to avoid realizing the int32
# but the mul gets fused with other pointwise ops instead.
force_fuse_int_mm_with_mul = False

# Prevent unfusing addmm into mm+add for bf16/fp16 to avoid precision loss
# from extra truncation at the mm output. Set to False to allow unfusing
# (may improve perf at the cost of accuracy for some models).
keep_addmm_fused_for_half_dtypes = True

use_mixed_mm: bool = Config(
    default=True, deprecated=True, deprecation_message="does not do anything"
)

# enable runtime numeric check for pre/post grad fx passes
# floating point provides limited accuracy (about 7 decimal digits for single precision
# floating point numbers,about 16 decimal digits for double precision floating point numbers)
# according to PyTorch documentation.
# https://pytorch.org/docs/stable/notes/numerical_accuracy.html#batched-computations-or-slice-computations
fx_passes_numeric_check: dict[str, Any] = {
    "pre_grad": False,
    "precision": 1e-4,
    "num_iterations": 1,
    "requires_optimizer": True,
}

mixed_mm_choice: Literal["default", "triton", "aten", "heuristic"] = Config(
    default="heuristic", deprecated=True, deprecation_message="does not do anything"
)

# enable reordering pass for increasing overlap between compute and communication
reorder_for_compute_comm_overlap = False

# Decompose DTensor Shard(dim) -> Shard(other_dim) all-to-all into explicit
# layout ops plus _c10d_functional.all_to_all_single/wait_tensor. This is
# experimental and intentionally opt-in.
decompose_shard_dim_alltoall = (
    os.environ.get("TORCHINDUCTOR_DECOMPOSE_SHARD_DIM_ALLTOALL", "0") == "1"
)

# passes (in execution order) for increasing overlap between compute and communication
# for built-in passes, use string name; for user-defined passes, pass in the function handle
# WARNING: Inductor scheduler IR is at prototype stage and subject to change,
# hence custom IR passes built on top of it might break in the future.
#
# See aten_distributed_optimizations, it is recommended way for distributed optimizations.
#
# Recommended configuration for reorder_for_compute_comm_overlap_passes:
# [
#     "reorder_communication_preserving_peak_memory",
#     "sink_waits_iterative",
#     "reorder_communication_preserving_peak_memory",
# ]
reorder_for_compute_comm_overlap_passes: list[
    str
    | Callable[
        [list["torch._inductor.scheduler.BaseSchedulerNode"]],
        list["torch._inductor.scheduler.BaseSchedulerNode"],
    ]
] = []

# Maximum number of positions to advance a given collective, unlimited by default
reorder_prefetch_limit: int | None = None

# enable operator reordering for peak memory optimization
reorder_for_peak_memory = lite_mode_default(False, True)
reorder_for_peak_memory_debug = False
# reject a reorder_for_peak_memory candidate that changes the input order of collectives and waits
reorder_for_peak_memory_preserve_collective_order = False

# In some cases, when all the nodes that can be scheduled are quite large,
# it is beneficial to switch the scheduling strategy. So instead of using
# size as the criterion, we choose a node that can unlock more nodes to
# become schedulable by analyzing their successor nodes. The default value
# is zero, which turns off this optimization.
size_threshold_for_succ_based_strategy: int = 0


bucket_all_gathers_fx: Literal["none", "all", "only_fsdp"] = "none"
# By default torch._inductor.fx_passes.bucketing.bucket_size_determinator is used
bucket_all_gathers_fx_bucket_size_determinator: Callable[[int], int] | None = None

bucket_all_gathers_bucket_mode: Literal[
    "default", "custom_ops", "custom_ops_multidtype"
] = "default"

# Fuse duplicate reduce_scatter ops whose waited results are summed via add.
dedup_reduce_scatters: bool = False

bucket_reduce_scatters_fx: Literal["none", "all"] = "none"
# By default torch._inductor.fx_passes.bucketing.bucket_size_determinator is used
bucket_reduce_scatters_fx_bucket_size_determinator: Callable[[int], int] | None = None

bucket_reduce_scatters_bucket_mode: Literal[
    "default", "custom_ops", "custom_ops_multidtype"
] = "default"


bucket_all_reduces_fx: Literal["none", "all"] = "none"
# By default torch._inductor.fx_passes.bucketing.bucket_size_determinator is used
bucket_all_reduces_fx_bucket_size_determinator: Callable[[int], int] | None = None

# runtime estimation function for ops
# for built-in estimation function, pass in "default"; for user-defined estimation function, pass in the function handle
estimate_op_runtime = "default"

runtime_estimations_mms_benchmark: bool = False

# unit: GB/s, uni-directional P2P bandwidth per card (NVLink).
# None = auto-detect from GPU generation; set to override.
# Not auto-detected on RDNA GPUs, so the analytical collective estimate and
# FSDP bucket sizing only use a model there when this is set.
intra_node_bw: int | None = None

# unit: GB/s, uni-directional P2P bandwidth per node (IB/RoCE).
# None = auto-detect from GPU generation; set to override.
# Not auto-detected on RDNA GPUs, so multi-node estimates there require this.
inter_node_bw: int | None = None

# unit: GB/s, uni-directional CPU<>GPU bandwidth
# default value is PCIe; modify for your hardware or measured bandwidth
cpu_gpu_bw = 50.0

# use Inductor's experimental benchmarker (runtime/benchmarking.py)
# to benchmark kernels during autotuning, otherwise fall back to
# Triton's `do_bench`. the experimental benchmarker may produce
# results that are not consistent with `do_bench`'s results
use_experimental_benchmarker: bool = Config(
    default=True,
    env_name_force="TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER",
    justknob="pytorch/inductor:use_experimental_benchmarker",
)

# Enable distributed autotuning. When this is enabled we will distribute the
# autotuning across distributed ranks in the same program group - so instead of
# each rank autotuning every kernel they only autotune 1/world size kernels and
# then share the results.
distributed_max_autotune_gemm = (
    os.environ.get("TORCHINDUCTOR_DISTRIBUTED_MAX_AUTOTUNE_GEMM") == "1"
)

# Pipeline autotuning for max-autotune-gemm. Overlap lowering and benchmarking on GPU
pipeline_max_autotune_gemm = (
    os.environ.get("TORCHINDUCTOR_PIPELINE_GEMM_AUTOTUNING") == "1"
)

# use torch profiler to benchmark kernels during autotuning
# when enabled, this takes precedence over use_experimental_benchmarker
use_torch_profiler_benchmarker: bool = Config(
    default=False,
    env_name_force="TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER",
    justknob="pytorch/inductor:use_torch_profiler_benchmarker",
)

# enable slow autotuning passes to select algorithms
max_autotune = os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE") == "1"

# enable slow autotuning passes to select pointwise algorithms. Until
# max_autotune_reduction and max_autotune_foreach stop defaulting to None,
# this also covers reductions and the foreach heuristic.
max_autotune_pointwise = os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE") == "1"

# Widen the configs tried for reduction, persistent reduction and split
# reduction kernels. None follows max_autotune_pointwise. max_autotune=True
# enables both regardless.
# TODO: once no callers rely on max_autotune_pointwise also covering reductions
# (they set max_autotune_reduction=True instead), default this to False and
# remove the None fallback, so that max_autotune_pointwise covers only pointwise
# kernels.
max_autotune_reduction: bool | None = get_tristate_env(
    "TORCHINDUCTOR_MAX_AUTOTUNE_REDUCTION"
)

# Widen the num_warps configs tried by the `foreach` heuristic, which handles
# combo kernels that are not autotuned. None follows max_autotune_pointwise.
# max_autotune=True enables this regardless.
# TODO: once no callers rely on max_autotune_pointwise also covering the
# foreach heuristic (they set max_autotune_foreach=True instead), default this
# to False and remove the None fallback.
max_autotune_foreach: bool | None = get_tristate_env(
    "TORCHINDUCTOR_MAX_AUTOTUNE_FOREACH"
)

# enable slow autotuning passes to select gemm algorithms
max_autotune_gemm = os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_GEMM") == "1"

# Minimum number of streaming multiprocessors a GPU needs for max_autotune_gemm
# to consider the Triton GEMM templates. Autotuning them costs compile time
# that only pays off on larger GPUs, so small ones fall back to ATen. None
# keeps the per-device default (68 for CUDA, 16 for XPU); lower it for GPUs
# such as Jetson (16-20 SMs) where the autotuned kernels still win.
max_autotune_gemm_min_sms: int | None = (
    int(os.environ["TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_MIN_SMS"])
    if "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_MIN_SMS" in os.environ
    else None
)

# When True, autotuning is spread across real kernel invocations instead of
# blocking on the first call. Each run() call executes one config and records
# timing via CUDA events, progressively eliminating underperforming configs.
# An additional JK gate inside the plugin can still block the feature on True.
incremental_autotune: bool | None = get_tristate_env(
    "TORCHINDUCTOR_INCREMENTAL_AUTOTUNE", default=False
)
# Extend the default kernel allowlist when incremental autotuning is enabled.
# An explicit TORCHINDUCTOR_INCREMENTAL_AUTOTUNE_INCLUDE still takes precedence.
incremental_autotune_reduction = False
# Per-state dispatch budget for incremental autotuning; 0 disables the cap.
# A torch.compile option overrides this default for every generated kernel.
incremental_autotune_max_dispatches = int(
    os.getenv("TORCHINDUCTOR_INCREMENTAL_AUTOTUNE_MAX_DISPATCHES", 200)
)

# Keep the template cudaGraph_t alive after CUDA Graph Trees finishes recording,
# instead of destroying it at capture_end. Costs the memory of the graph's node
# structure, and is what makes an already-instantiated graph mutable: the node
# handles cuGraphExecKernelNodeSetParams takes must come from the template the
# exec was instantiated from.
cudagraph_keep_graph: bool = os.environ.get("TORCHINDUCTOR_CUDAGRAPH_KEEP_GRAPH") == "1"

inductor_default_autotune_warmup = int(
    os.getenv("TORCHINDUCTOR_DEFAULT_AUTOTUNE_WARMUP", 25)
)
inductor_default_autotune_rep = int(
    os.getenv("TORCHINDUCTOR_DEFAULT_AUTOTUNE_REP", 100)
)

# When enabled, the autotuner captures each candidate kernel in a CUDA graph
# and benchmarks graph replay instead of eager kernel launches. This eliminates
# host-side dispatch overhead from timing measurements, giving results that are
# representative of CUDA graph replay execution. Useful when the compiled output
# will run under external CUDA graph capture. Only applies with max_autotune.
autotune_cudagraph_benchmarking: bool = (
    os.environ.get("TORCHINDUCTOR_AUTOTUNE_CUDAGRAPH_BENCHMARKING") == "1"
)

# Number of calls of the benchmarked callable captured into each CUDA graph by
# benchmark_gpu_with_cuda_graph; the replay time is divided by this count so the
# graph launch and inter-kernel gaps are amortized. With 1 (the default) each
# timed sample is a full graph launch, which for microsecond kernels exceeds the
# kernel time and hides the differences between autotune choices. Counts above
# 1 trade cold-cache fidelity for launch-overhead rejection: the L2 flush in
# benchmark_gpu runs once per replay, so only the first captured call is cold.
autotune_cudagraph_benchmarking_iters: int = int(
    os.environ.get("TORCHINDUCTOR_AUTOTUNE_CUDAGRAPH_BENCHMARKING_ITERS", "1")
)

# Device-side sleep (us) InductorBenchmarker enqueues between each L2 flush and the
# start event on NVIDIA GPUs whenever max_autotune(_gemm) is set at benchmark time
# (including Triton configs autotuned at first run), so host launch latency isn't
# timed as kernel time. Timed runs stretch it to the estimated runtime, keeping long
# kernels under the power cap. Off (0) by default since it adds compile time; 100 works.
benchmark_pre_start_sleep_us: float = float(
    os.environ.get("TORCHINDUCTOR_BENCHMARK_PRE_START_SLEEP_US", "0")
)


# Modifies the number of autotuning choices displayed, set to None for all
def _autotune_num_choices_displayed_default() -> int | None:
    env_val = os.environ.get("TORCHINDUCTOR_AUTOTUNE_NUM_CHOICES_DISPLAYED")
    if env_val is None:
        return 10
    if env_val.lower() in ("none", "all"):
        return None
    return int(env_val)


autotune_num_choices_displayed: int | None = _autotune_num_choices_displayed_default()

# Report the autotune choices and their benchmark results. Default is True.
max_autotune_report_choices_stats = (
    os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_REPORT_CHOICES_STATS", "1") == "1"
)

# Prune configs that have a theoretical maximum shared memory usage than the hardware limit
# Will over-prune - pruning some valid configs with theoretical shared memory usage higher
# than real shared memory usage, ensuring that invalid configs are not possibly autotuned
max_autotune_prune_choices_based_on_shared_mem = (
    os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_PRUNE_CHOICES_BASED_ON_SHARED_MEM", "0")
    == "1"
)

# Disable triton from trying to initialize and detect devices on the host
triton_disable_device_detection = (
    os.environ.get("TORCHINDUCTOR_TRITON_DISABLE_DEVICE_DETECTION", "0") == "1"
)

# enable inductor graph partition to allow multiple inductor graphs for the same dynamo graph
graph_partition: bool = (
    os.environ.get("TORCHINDUCTOR_GRAPH_PARTITION", "1" if not is_fbcode() else "0")
    == "1"
)

# Pluggable CUDAGraph wrapping policy.  When set to a ``CUDAGraphPolicy``
# instance, ``post_compile`` delegates cudagraph wrapping to the policy
# instead of the built-in ``cudagraphify`` pipeline.  This allows custom
# cudagraph implementations, selective inner-vs-outer wrapping for
# regional compilation, and shared memory pool management.
#
# See ``torch._inductor.cudagraph_utils.CUDAGraphPolicy`` for the base class.
cudagraph_policy: "CUDAGraphPolicy | None" = None

# register ops upon which inductor should partition the graph. name format should be
# "namespace::kernel_name" (e.g., aten::mm) for op overload packet, or
# "namespace::kernel_name.overload" (e.g., aten::mm.default).
custom_should_partition_ops: list[str] = []

# register ops whose OUTPUT unbacked symints should cause partition. Any tensors or ops
# that use these output unbacked symints (e.g. in their shapes, strides, or offsets)
# will be excluded from cudagraph partitions. This is useful for operators that produce
# data-dependent unbacked symints (e.g., from a custom op that returns a SymInt).
# Note: Input symints to these ops remain cudagraph-safe; only the output symints are
# marked as cudagraph-unsafe. Name format should be "namespace::kernel_name"
# (e.g., mylib::get_split_point) for op overload packet, or
# "namespace::kernel_name.overload" for specific overloads.
cudagraph_unsafe_unbacked_ops: list[str] = []

# whether template autotuning should allow flexible layouts if possible (e.g. only extern choices)
max_autotune_allow_flexible_layouts: bool = False

# Size hints for multi-kernel dispatch.
# A reasonable default value of this config would be [64, 256, 4096]
# TODO: @bobrenjc93 to roll this out to a few internal models to ensure this works
# as expected before turning it on for everyone.
multi_kernel_hints: list[int] = []


# Specify candidate backends for gemm autotune.
# Possible choices are combinations of: ATen, Triton, CUTLASS, CUTEDSL, FLYDSL, NVGEMM, CK, CKTILE, CPP.
# ATen: default Pytorch ATen kernels.
# Triton: Triton templates defined in torch inductor (AMD and NVidia GPUs).
# CUTLASS: Cutlass templates and kernels (NVidia GPUs only).
# CUTEDSL: CuteDSL templates for Blackwell GPUs (NVidia SM 10.x and 11.x only).
# FLYDSL: FlyDSL templates for ROCm GPUs (experimental).
# NVGEMM: NVIDIA Universal GEMM via cutlass.operators (NVidia GPUs only).
# CK: Composable Kernel templates and kernels (AMD Instinct GPUs only).
# CKTILE: Composable Kernel templates and kernels, new API (AMD Instinct GPUs only).
# CPP: CPP templates and kernels for CPU.
max_autotune_gemm_backends = os.environ.get(
    "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS", "ATEN,TRITON,CPP"
).upper()

# Opt-in for the shared-A bmm template (see kernel/bmm.py), off by default. The
# template is only ever an extra autotune choice, so leaving it off keeps the
# stock bmm choices and changes nothing else.
bmm_shared_a: bool = Config(
    default=False,
    env_name_force="TORCHINDUCTOR_BMM_SHARED_A_TEMPLATE_ENABLED",
)

# Experimental. Outside max-autotune, also try one Triton bmm config for small
# BF16/FP16 matrices and keep it when it benchmarks faster than aten (see
# CUDAMMTemplateConfigHeuristic). Only on compute capability 10.0 (B200, GB200),
# where it was tuned. Once benchmarks on more models and GPUs are in, it becomes
# the default or is removed.
bmm_small_template: bool = Config(
    default=False,
    env_name_default="TORCHINDUCTOR_BMM_SMALL_TEMPLATE",
)


# Configures the maximum number of NVIDIA Universal GEMM (NVGEMM)
# heuristic-ranked configs to profile per kernel family in max_autotune.
# Explicitly supplemental, shape-scoped configs may be added after this cap.
# Set to 0, None, or env var "none"/"all" to tune all configs.
def _nvgemm_max_profiling_configs_default() -> int | None:
    env_val = os.environ.get("TORCHINDUCTOR_NVGEMM_MAX_PROFILING_CONFIGS", "10")
    if env_val.lower() in ("none", "all"):
        return None
    return int(env_val)


# BF16 medium-M shapes can require a deeper heuristic pool; a sweep over
# GDN2/attention/MoE and FLUX shapes found that 10 recovered nearly all of the
# available performance while lower caps lost up to 11%.
nvgemm_max_profiling_configs: int | None = _nvgemm_max_profiling_configs_default()

# When enabled, adds supplement kernel configs that nvMatmulHeuristics
# doesn't explore (certain tile/cluster combos that empirically beat
# cuBLAS on decode shapes). These are added on top of the heuristic
# picks, increasing the total number of configs benchmarked.
nvgemm_supplement_configs: bool = (
    os.environ.get("TORCHINDUCTOR_NVGEMM_SUPPLEMENT_CONFIGS", "0") == "1"
)

# Force swap_ab NVGEMM choices outside the automatically selected NVFP4
# decode regime. Swapping A/B puts the large N dimension on the well-tiled
# M-axis; NVFP4 shapes with M <= 256 and N >= 1024 enable it automatically.
nvgemm_swap_ab: bool = os.environ.get("TORCHINDUCTOR_NVGEMM_SWAP_AB", "0") == "1"

# Control programmatic dependent launch for the vendored SM100 block-scaled
# NVGEMM kernel: "0" disables it, "auto" applies the measured NVFP4 shape
# policy, and "1" forces it for every eligible NVFP4 GEMM. Every thread waits
# before accessing global memory. All threads execute the common release at the
# kernel tail, so non-epilogue warps can let the dependent grid launch while
# the epilogue stores continue to drain.
# Eligible scheduler-adjacent same-stream Triton consumers also continue the
# PDL chain. Workspace-backed and composite launches are excluded; deferred
# alignment copies remain ordered on the same stream before the consumer.
nvgemm_pdl: str = os.environ.get("TORCHINDUCTOR_NVGEMM_PDL", "auto")

# Triton conv templates show wins on ROCm; on CUDA, profiling shows no gains on H100.
_conv_default_backends = "ATEN,TRITON" if torch.version.hip else "ATEN"

# As above, specify candidate backends for conv autotune.
# NB: in some cases for 1x1 convs we emit as matmul,
# which will use the backends of `max_autotune_gemm_backends`
max_autotune_conv_backends = os.environ.get(
    "TORCHINDUCTOR_MAX_AUTOTUNE_CONV_BACKENDS", "ATEN,TRITON"
).upper()

# As above, specify candidate backends for conv backward weight autotune.
max_autotune_conv_bwd_weight_backends = os.environ.get(
    "TORCHINDUCTOR_MAX_AUTOTUNE_BWD_WEIGHT_CONV_BACKENDS", _conv_default_backends
).upper()

# As above, specify candidate backends for conv backward input autotune.
max_autotune_conv_bwd_input_backends = os.environ.get(
    "TORCHINDUCTOR_MAX_AUTOTUNE_BWD_INPUT_CONV_BACKENDS", _conv_default_backends
).upper()

# When > 1.0, autotuning keeps the fastest ExternKernelCaller choice (cuBLAS,
# hipBLASLt, ...) unless another choice beats it by this factor; values <= 1.0
# disable it. It applies to every autotuned op with extern choices (mm, conv,
# custom-op fallbacks) and to MultiTemplateBuffer fusion decisions, benchmarked
# or estimated, where a fused template must beat an extern winner plus the fused
# prologue or epilogue by the factor. This is the default of
# V.choices.extern_choice_preference, which can set the factor per op. Isolated
# benchmarks can overrate templates against vendor GEMMs under concurrent,
# power-capped serving.
max_autotune_extern_gemm_preference: float = 1.0

# When V.choices.extern_choice_preference (pref) is > 1.0 and the best extern is
# slower than the best other choice by about pref (within min(pref, 1.05) of it),
# re-benchmark both this many times, keeping each one's min, before the preference
# decides. Collectives and prescreening skip it. 0 disables.
max_autotune_near_tie_rebenchmark_reps: int = int(
    os.environ.get("TORCHINDUCTOR_MAX_AUTOTUNE_NEAR_TIE_REBENCHMARK_REPS", "3")
)

# Specify the size of the search space for GEMM autotuning.
# DEFAULT     - balance between compile time overhead and performance
# EXHAUSTIVE  - maximize performance
# pyrefly: ignore [bad-assignment]
max_autotune_gemm_search_space: Literal["DEFAULT", "EXHAUSTIVE"] = os.environ.get(
    "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE", "DEFAULT"
).upper()  # type: ignore[assignment]

# Specify the size of the search space for flex attention autotuning.
# DEFAULT     - balance between compile time overhead and performance
# EXHAUSTIVE  - maximize performance
# pyrefly: ignore [bad-assignment]
max_autotune_flex_search_space: Literal["DEFAULT", "EXHAUSTIVE"] = os.environ.get(
    "TORCHINDUCTOR_MAX_AUTOTUNE_FLEX_SEARCH_SPACE", "DEFAULT"
).upper()  # type: ignore[assignment]


# Fall back to ATen for all ops by default, except those nodes that users explicitly
# annotated with regional inductor compile. Please read torch.fx.passes.regional_inductor
# on to explicitly annotate. This is currently only used by inductor lite mode.
# Different from default inductor mode that fuses all nodes, this config enables an
# opt-in mode that only fuse for user-specified nodes. The motivation is to provide
# guaranteed numeric correctness and give full control to users.
fallback_by_default: bool = lite_mode_default(True, False)


# This config allows selective decomposition of certain operators in the graph.
# Currently the only use case is to patch the same-name config in functorch, for
# inductor lite mode. See more details in [Note: Selective Decomposition]
selective_decompose: bool = lite_mode_default(True, False)


# Use dead code elimination
use_dce: bool = lite_mode_default(False, True)


# Use fx graph passes
use_pre_grad_passes: bool = lite_mode_default(False, True)

# "early": pre-grad passes run before cache lookup (every compile).
# "late": pre-grad passes run after cache lookup (only on cache miss);
#   requires custom passes to implement uuid() for the cache key.
# "default": resolves to "late" when possible (no custom pass, or custom pass
#   with uuid), falls back to "early" otherwise.
pre_grad_pass_timing: Literal["early", "late", "default"] = "default"


use_joint_graph_passes: bool = lite_mode_default(False, True)
use_post_grad_passes: bool = lite_mode_default(False, True)


cutedsl_enable_autotuning: bool = (
    os.environ.get("CUTEDSL_ENABLE_AUTOTUNING", "0") == "1"
)

# Search every tile the vendored FlyDSL kernels implement instead of taking
# the kernel's own analytic pick.
flydsl_enable_autotuning: bool = os.environ.get("FLYDSL_ENABLE_AUTOTUNING", "0") == "1"

# DEPRECATED. This setting is ignored.
autotune_fallback_to_aten = False

# the value used as a fallback for the unbacked SymInts
# that can appear in the input shapes (e.g., in autotuning)
unbacked_symint_fallback = 8192

# DEPRECATED. This setting is ignored.
search_autotune_cache = False

save_args = os.environ.get("TORCHINDUCTOR_SAVE_ARGS") == "1"

# We will disable creating subprocess for autotuning if this is False
autotune_in_subproc = os.environ.get("TORCHINDUCTOR_AUTOTUNE_IN_SUBPROC") == "1"

# The following three timeouts are applicable if autotune_in_subproc is True:

# Max time that a valid benchmark result may take during autotuning
max_autotune_subproc_result_timeout_seconds = 60.0
# DEPRECATED. This setting is ignored.
max_autotune_subproc_graceful_timeout_seconds = 0.0
# DEPRECATED. This setting is ignored.
max_autotune_subproc_terminate_timeout_seconds = 0.0

# If autotuning in subprocess, whether to use multiple devices
autotune_multi_device = os.environ.get("TORCHINDUCTOR_AUTOTUNE_MULTI_DEVICE") == "1"

# should_reinplace_scatter() controls whether a chain of scatter ops in the fxgraph is
# functionalized (scatter chain) or mutate in-place (mutation).
# Functionalized scatter usually can be fused into a single kernel, but each threadblock
# must bear of cost of wastefully loading all the input pointers for each scatter dim, while
# mutate in-place usually results in many smaller inductor kernels, but does not have the
# loading issue.
# Therefore, when you have a long chain of scatter ops, it is usually beneficial to use the
# mutate in-place form as the increased kernel launch cost is lower than wasted memory load
# cost. When you have a short chain of scatter ops, it is usually beneficial to use the
# functionalized form.
#
# This configuration value changes the chain length threshold. At a scatter chain length larger
# than TORCHINDUCTOR_REINPLACE_SCATTER_CHAIN_THRESHOLD, inductor will actively switches to
# mutate in-place (non-fused) form to avoid wastefully loading kernel inputs.
# At a scatter chain length lower than TORCHINDUCTOR_REINPLACE_SCATTER_CHAIN_THRESHOLD or when
# TORCHINDUCTOR_REINPLACE_SCATTER_CHAIN_THRESHOLD < 0, the original form is used.
reinplace_scatter_chain_threshold = int(
    os.environ.get("TORCHINDUCTOR_REINPLACE_SCATTER_CHAIN_THRESHOLD", "-1")
)

# Number of benchmark runs for collective operations
collective_benchmark_nruns = int(
    os.environ.get("TORCHINDUCTOR_COLLECTIVE_BENCHMARK_NRUNS", "50")
)

# Timeout in seconds for collective benchmarking
collective_benchmark_timeout = float(
    os.environ.get("TORCHINDUCTOR_COLLECTIVE_BENCHMARK_TIMEOUT", "30")
)

coordinate_descent_tuning = (
    os.environ.get("TORCHINDUCTOR_COORDINATE_DESCENT_TUNING") == "1"
)
coordinate_descent_check_all_directions = (
    os.environ.get("TORCHINDUCTOR_COORDINATE_DESCENT_CHECK_ALL_DIRECTIONS") == "1"
)
coordinate_descent_search_radius = int(
    os.environ.get("TORCHINDUCTOR_COORDINATE_DESCENT_RADIUS", "1")
)
# Compile the configs that coordinate descent is about to time in the compile workers, a
# batch at a time, when their process pool is ready. Off by default: it saves compile time
# on some kernels but not on all.
coordinate_descent_compile_ahead = (
    os.environ.get("TORCHINDUCTOR_COORDINATE_DESCENT_COMPILE_AHEAD") == "1"
)

# AutoHeuristic is a framework that allows one to collect data from autotuning, use the data to learn a heuristic, and
# generate the learned heuristic to code which is shipped with the compiler


def _parse_autoheuristic_collect_env():
    collect_env = os.environ.get("TORCHINDUCTOR_AUTOHEURISTIC_COLLECT", "").split(",")
    return collect_env


def _parse_autoheuristic_use_env():
    use_env = os.environ.get("TORCHINDUCTOR_AUTOHEURISTIC_USE", "").split(",")
    return use_env


class autoheuristic_collect:
    """
    Config for which autoheuristic optimizations should collect training data.
    """

    pad_mm = "pad_mm" in _parse_autoheuristic_collect_env()


class autoheuristic_use:
    """
    Config for which autoheuristic optimizations should use learned heuristics.
    """

    pad_mm = True if "pad_mm" in _parse_autoheuristic_use_env() else None


# If set to 1, will run a JIT post compile hook if one is set.
run_jit_post_compile_hook = (
    os.environ.get("TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK", "0") == "1"
)


def run_autoheuristic(name: str) -> bool:
    return collect_autoheuristic(name) or use_autoheuristic(name)


def collect_autoheuristic(name: str) -> bool:
    if hasattr(autoheuristic_collect, name):
        return getattr(autoheuristic_collect, name)
    else:
        # For test compatibility with non-standard ops (e.g. "test", "foo" used in tests)
        return name in _parse_autoheuristic_collect_env()


def use_autoheuristic(name: str) -> bool:
    if hasattr(autoheuristic_use, name):
        attr = getattr(autoheuristic_use, name)
        if attr is None:
            return torch._inductor.config.deterministic_mode_enabled()
        return attr
    else:
        # For test compatibility with non-standard ops (e.g. "test", "foo" used in tests)
        return name in _parse_autoheuristic_use_env()


# If set to "DEFAULT", this will use the default log path specified in autoheuristic.py.
# If set to another path, autoheuristic will instead log results to the given path.
autoheuristic_log_path = os.environ.get(
    "TORCHINDUCTOR_AUTOHEURISTIC_LOG_PATH", "DEFAULT"
)

# Disabled by default on ROCm, opt-in if model utilises NHWC convolutions
layout_opt_default = "1" if not torch.version.hip else "0"
layout_optimization = (
    os.environ.get("TORCHINDUCTOR_LAYOUT_OPTIMIZATION", layout_opt_default) == "1"
)

force_layout_optimization = os.environ.get("TORCHINDUCTOR_FORCE_LAYOUT_OPT", "0") == "1"

# Cache SDPA constraint results keyed by (tensor identity, stride_order) to avoid
# creating duplicate buffers when the same tensor feeds multiple SDPA positions
# (e.g., key=value in simplified PMA attention).
cache_sdpa_constraint = (
    os.environ.get("TORCHINDUCTOR_CACHE_SDPA_CONSTRAINT", "0") == "1"
)


# Whether to keep the output strides the same as eager after layout optimization.
keep_output_stride = os.environ.get("TORCHINDUCTOR_KEEP_OUTPUT_STRIDE", "1") == "1"

# Whether view outputs must match eager strides exactly instead of only matching
# their stride order. Exact matching can introduce additional copy kernels.
strict_output_strides = False

# Whether load/store indices may contain ModularIndexing/FloorDiv of loop
# variables (views that merge dims, flat split reductions, repeat, roll,
# strided slice_scatter, loop reindexing during fusion and %, // index
# arithmetic) or must stay affine as the scheduler's memory dependencies see
# them (realize the view, split the reduction at a dim boundary, undo a loop
# reindexing that leaves a non-affine index, keep the index arithmetic behind
# an indirect variable; the Triton backend still splits its flat block index
# with // and %). The indirect variable does not remove the %, //: it is
# computed as a value and the load becomes a data-dependent gather, like
# aten.index or an embedding lookup. That helps a backend that lowers direct
# loads only from affine addresses but has a gather path (MTIA); it is not
# faster elsewhere. None decides per backend: those declaring
# BackendFeature.PREFER_AFFINE_INDEXING (MTIA, Pallas) keep indices affine,
# Triton GPU backends follow the per-construct heuristic in
# InductorChoices.use_modular_indexing (overridable like every choice), the
# rest inline. True forces affine indices wherever a lowering has an affine
# form, False forces inlining; TORCHINDUCTOR_AVOID_MODULAR_INDEXING=0 restores
# the previous inlining on every backend. With the heuristic, split reductions
# on Triton GPUs regroup partial sums and no longer match the previous release
# bitwise (batch_invariant keeps the flat split). Index arithmetic on Pallas,
# which prefers affine indices but has no indirect indexing, stays inlined in
# every mode; adaptive pooling and upsample_nearest2d_backward with
# non-divisible sizes, split reductions over symbolic ranges and a strided
# slice_scatter whose dim is not provably a multiple of the step still use
# ModularIndexing.
avoid_modular_indexing: bool | None = get_tristate_env(
    "TORCHINDUCTOR_AVOID_MODULAR_INDEXING"
)

# In the automatic mode above, a dim-merging view of unrealized compute whose
# inlined loads would need ModularIndexing is realized instead when it has at
# least this many elements and realizing it costs no pass of its own: the
# view has several users or is computed from a reduction's result, and reads
# its large inputs in row-major order (Triton GPU backends only). Measured on
# CUDA (B200), per kernel region: realizing such views of 16M+ elements was
# 1.3x to 1.5x faster, realizing the other views of that size ranged from
# 5.3x slower to 1.5x faster; realizing 3M-12M element views was neutral to
# 7% slower at the model level.
realize_modular_view_min_numel = 2**24

# Enabling this will let compiler print warning messages if a generated triton
# kernel has inputs with mixed layouts.  This is helpful for perf debugging
# since kernel with mixed layout inputs may run much slower then one whose inputs
# have uniform layouts.
warn_mix_layout = os.environ.get("TORCHINDUCTOR_WARN_MIX_LAYOUT") == "1"

# control store vs recompute heuristic
# For fanouts, rematerialization can lead to exponential blowup. So, have
# smaller threshold
realize_reads_threshold = 4
# Broadcasts at least this wide also apply realize_reads_threshold to the
# broadcast producer, which is otherwise recomputed for every broadcast element
realize_broadcast_reuse_threshold = 64
_realize_opcount_threshold_default = 30
realize_opcount_threshold: int | None = None
realize_opusers_threshold = 5
# CPU kernels tolerate larger fused pointwise bodies than GPU kernels, and
# materializing moderate CPU expressions can add expensive full-buffer traffic.
realize_cpu_opcount_threshold = 50

# Threshold to prevent excessive accumulation of ops in one buffer during lowering
_realize_acc_reads_threshold_default = 8
realize_acc_reads_threshold: int | None = None
realize_cpu_acc_reads_threshold = 12
realize_acc_reads_size_threshold: int | None = (
    None  # TODO(xuanzh): harden this to make it non optional
)


# Defer early realization of cheap output nodes (0 buffer reads, small opcount)
# to prevent cascade materialization in fullgraph compilation.
# Shared constants/indices saved for backward get eagerly materialized because
# they are graph outputs with multiple users, which inflates downstream read
# counts and can trigger suboptimal Triton block size heuristics.
delay_realize_cheap_outputs: bool = Config(
    env_name_force="TORCHINDUCTOR_DELAY_REALIZE_CHEAP_OUTPUTS",
    default=True,
)

# fallback to eager for random/dropout, this is slow but useful for debugging
fallback_random = False

# align random/dropout as eager mode(aten) behavior, maintaining fused possibility and faster gpu kernel
# TODO: Currently only aligned, contiguous fp32/fp16/bf16 dropout approximately matches
# eager. Not yet handled: fp64 or misaligned/non-dense dropout, torch.rand values (and
# fp64 offsets), randn/randint/bernoulli/uniform_, and multi-round Halide kernels.
align_random_eager = False

# Use tl.rand4x/randn4x for 1D CUDA Triton random. Disabled pending
# https://github.com/pytorch/pytorch/issues/198333
use_rand4x = os.environ.get("TORCHINDUCTOR_USE_RAND4X") == "1"

# fallback embedding_bag_byte_unpack to eager
fallback_embedding_bag_byte_unpack = False

# automatically create fallbacks when encountering an unhandled op
implicit_fallbacks = True
assume_unaligned_fallback_output = (
    os.environ.get("TORCHINDUCTOR_ASSUME_UNALIGNED_FALLBACK_OUTPUT") == "1"
)

# Factory callable that returns a custom InductorChoices instance.
# A callable (rather than a class) is used to defer imports and avoid circular
# dependencies between config and the choices module. Example:
#
#     def _custom_choices_factory():
#         from my_package.choices import MyInductorChoices
#         return MyInductorChoices()
#
#     config.inductor_choices_class = _custom_choices_factory
#
# The returned instance must implement uuid() for cache key serialization.
inductor_choices_class: Callable[[], "InductorChoices"] | None = None

# fuse even in cases without common reads
aggressive_fusion = False

# For each fused kernel in the wrapper, comment with the nodes that get fused.
# Useful for debugging fusion.
debug_fusion: bool = os.environ.get("TORCHINDUCTOR_DEBUG_FUSION") == "1"
benchmark_fusion: bool = os.environ.get("TORCHINDUCTOR_BENCHMARK_FUSION") == "1"
enabled_metric_tables = os.environ.get("TORCHINDUCTOR_ENABLED_METRIC_TABLES", "")
loop_ordering_after_fusion: bool = (
    os.environ.get(
        "TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION", "0" if is_fbcode() else "1"
    )
    == "1"
)
loop_reindexing_after_fusion: bool = (
    os.environ.get("TORCHINDUCTOR_LOOP_REINDEXING_AFTER_FUSION", "1") == "1"
)


# When trying to fuse two nodes, one with:
# a[contiguous_writes] = fn(...)
# and another node:
# b[contiguous_writes] = a[discontiguous_reads]
# If b is unary, and we can figure out an inverse formula for
# discontiguous writes, invert b as :
# b[inverse(discontiguous_writes)] = a[contiguous_reads]
# so that the nodes can fuse. for more details: https://gist.github.com/eellison/6f9f4a7ec10a860150b15b719f9285a9
loop_index_inversion_in_fusion: bool = True

# If fusing two nodes only save less than score_fusion_memory_threshold memory,
# we should not bother fusing the nodes.
#
# This is especially helpful to resolve https://github.com/pytorch/pytorch/issues/133242
# Previously we fuse two nodes because of common read of a scalar tensor.
# If we skip it, the loop ordering after fusion mechanism kicks in and can
# brings more savings.
#
# For the cases loop ordering after fusion does not help, we don't lose much.
score_fusion_memory_threshold = 10

# Memory-timeline fusion gating.
#   None: disable that threshold dimension
#   0: allow no graph-peak increase
#   value: allow total graph-peak delta up to that limit
# The absolute threshold is in GiB: 1 means 1024**3 bytes.
# The percentage threshold is fractional: 0.1 means 10%.
# The accepted delta is measured against the original graph peak before fusion.
# When both thresholds are set, the tighter limit wins.
fusion_memory_timeline_peak_memory_increase_gb: float | None = None
fusion_memory_timeline_peak_memory_pct_threshold: float | None = None

# Benchmark template choices with legal prologue or epilogue fusion by deferring
# choice selection from lowering to scheduling, where fused and unfused
# alternatives can be compared. pipeline_max_autotune_gemm may independently
# defer selection without benchmarking fusion when this option is disabled.
benchmark_template_fusion: bool = (
    os.environ.get(
        "TORCHINDUCTOR_BENCHMARK_TEMPLATE_FUSION",
        os.environ.get("TORCHINDUCTOR_BENCHMARK_EPILOGUE_FUSION", "1"),
    )
    == "1"
)

# Deprecated compatibility alias for benchmark_template_fusion.
benchmark_epilogue_fusion: bool = Config(
    alias="torch._inductor.config.benchmark_template_fusion",
    deprecated=True,
    deprecation_message="use benchmark_template_fusion instead",
)

# Maximum number of top template choices to benchmark with fusion.
max_template_fusion_benchmarked_choices: int = 1

# Deprecated compatibility alias for max_template_fusion_benchmarked_choices.
max_epilogue_benchmarked_choices: int = Config(
    alias="torch._inductor.config.max_template_fusion_benchmarked_choices",
    deprecated=True,
    deprecation_message="use max_template_fusion_benchmarked_choices instead",
)

# how many nodes to allow into a single fusion
max_fusion_size = 64

# Disable fusion entirely: every lowered pointwise or reduction result that
# would otherwise be inlined into its consumers is realized into its own
# buffer during lowering, and the scheduler fuses nothing (vertical,
# horizontal, template prologue/epilogue, foreach or combo kernels), so each
# ATen-level op becomes its own kernel. Template kernels still run, unfused.
# Intended for debugging and for measuring the benefit of fusion.
no_fusion: bool = os.environ.get("TORCHINDUCTOR_NO_FUSION") == "1"

# Minimum overlap ratio to consider fusion beneficial when inputs are shared by no indices overlapped.
# Valid range: [0, 1]. Default to not fusion.
min_overlap_ratio = 1.1

# how many nodes to attempt pairwise fusion with in a buffer group
max_fusion_buffer_group_pairwise_attempts = 64

# maximum number of unique input/output buffers allowed in fused kernels.
# The check is disabled if set to None.
max_fusion_unique_io_buffers: int | None = None

# max number of inputs to always fuse cat as a pointwise op regardless of
# per-input op complexity. Beyond this limit (up to max_pointwise_cat_inputs),
# fusion is only applied when every input has a low op count.
max_complex_pointwise_cat_inputs = 8

# max number of inputs to generate cat as a pointwise op with masked loads.
# Inputs beyond max_complex_pointwise_cat_inputs but within this limit are
# only fused when every input has a simple computation (op count <= 2).
max_pointwise_cat_inputs = 8

# force concat to be generated as a pointwise op with masked loads
force_pointwise_cat = False

# Lower a cat input that is all of an already-laid-out computed buffer through
# ConcatKernel, so its copy can fuse into the producer instead of being re-read
# by a pointwise cat. Off by default: profitability depends on the destination
# layout (a permuted destination makes the fused stores uncoalesced).
# TODO: map out profitability and remove this flag. A stack's size-1 views
# freeze such buffers, which should not happen; once they don't, this rule is
# rarely needed.
cat_fuse_computed_input_copies = False

# replace small reductions with pointwise, disable with `= 1`
unroll_reductions_threshold = 8

# Add extra comments to output code (causes compile cache misses)
comment_origin = False

# Convert 1x1 convs into matmuls
conv_1x1_as_mm = False

# For reductions with a small output size (usually 1, e.g. x.sum()) there is not enough
# parallelism to saturate the GPU.  We have two ways of handling this, either `split_reductions`
# or `triton.cooperative_reductions` which are mutually exclusive.
#   split_reductions: uses multiple kernels to gain more parallelism
#   triton.cooperative_reductions: uses cross thread-block synchronization to gain more parallelism
# enabling both of these will implicitly disable split_reductions
split_reductions = os.getenv("TORCHINDUCTOR_SPLIT_REDUCTIONS", "1") == "1"

# A deterministic mode that skips any on device benchmarking in Inductor
# if we know they affect numerics. False does not opt out when deterministic
# algorithms are enabled for this thread. WARNING: Expect perf hit in this mode.
deterministic = os.getenv("TORCHINDUCTOR_DETERMINISTIC") == "1"


def deterministic_mode_enabled() -> bool:
    """Whether ``deterministic`` is set or deterministic algorithms are enabled
    for the current OS thread.
    """
    return (
        torch._inductor.config.deterministic
        or torch.are_deterministic_algorithms_enabled()
    )


# Batch-invariant mode: stable per-sample compiled kernel across batch sizes. Implies deterministic.
batch_invariant = os.getenv("TORCHINDUCTOR_BATCH_INVARIANT") == "1"

# "strict_pointwise" requests eager-compatible pointwise math, and
# "strict_reduction" requests eager INNER_TREE order for reductions.
# "strict" requests both. Strict modes may reduce performance.
# TODO: Route pointwise and reduction consumers through their respective modes.
# pyrefly: ignore [bad-assignment]
numerics: Literal["default", "strict_pointwise", "strict_reduction", "strict"] = Config(
    default=os.environ.get("TORCHINDUCTOR_NUMERICS", "default"),
    implies={
        "strict_pointwise": {"strict_pointwise": True},
        "strict_reduction": {"strict_reduction": True},
        "strict": {"strict_pointwise": True, "strict_reduction": True},
    },
)

strict_pointwise: bool = Config(
    default=False,
    implies={
        True: {
            "eager_numerics.disable_ftz": True,
            "eager_numerics.division_rounding": True,
            "emulate_precision_casts": True,
        }
    },
)

strict_reduction: bool = False

# When we do split reduction, this number control the minimum value for
# num_split. Too small num_split make the split reduction less efficient.
# It's a much bigger problem when we compile a dynamic shape kernel with
# non-representative inputs.
min_num_split = int(os.environ.get("TORCHINDUCTOR_MIN_NUM_SPLIT", 0))

benchmark_kernel = os.environ.get("TORCHINDUCTOR_BENCHMARK_KERNEL", "0") == "1"

# Enable constant and index_expr folding
constant_and_index_propagation = True

# we always add constants into graph.constants without
# performing any constant-inlining optimization
always_keep_tensor_constants = False

# assert that indirect indexing does not read / write out of bounds
assert_indirect_indexing = True

# skip emitting runtime assertions for unbacked symbols in generated code
do_not_emit_runtime_assertions = False

# compute CSE bounds on variables that do not appear in the FX graph
compute_all_bounds = False

# enable the combo kernel that combines data-independent kernels (additional
# to foreach kernels) into a single one (Experimental). With this off, the
# finalize kernels of mix-order reductions are still combo kernels, see
# triton.mix_order_reduction_finalize_combo_kernels.
combo_kernels = False
# benchmark combo kernels and only allow ones with perf gains
benchmark_combo_kernel = False
# combo_kernel autotuning options: 0 - disable, 1 - enable except for foreach,
# 2 - enable for all
combo_kernels_autotune = 1
# Enable masking for combining kernels of mixed sizes: 0 - disable, 1 - enable
# for all except for foreach, 2 - enable for all
combo_kernel_allow_mixed_sizes = 1
# Enable dynamic shapes for foreach kernels
combo_kernel_foreach_dynamic_shapes = True
# Maximum number of arguments (read/write buffers) allowed in a combo kernel
combo_kernel_max_num_args = 250
# Maximum number of sub-kernels allowed in a single combo kernel
combo_kernel_max_num_nodes = 8
# When True, each combo sub-kernel gets its own block sizes (XBLOCK_0, YBLOCK_0, etc.)
# allowing different sub-kernels to use different tile sizes based on their heuristics.
# When False, all sub-kernels share block sizes (XBLOCK, YBLOCK, etc.)
combo_kernel_per_subkernel_blocks = False
# When True, each combo sub-kernel autotunes its block sizes standalone at compile time; the
# winning per-subkernel blocks are stitched into the combo kernel and passed as args (the combo
# then autotunes num_warps/num_stages over the winners). Requires
# combo_kernel_per_subkernel_blocks.
combo_kernel_compile_time_autotune: bool = Config(
    justknob="pytorch/inductor:combo_kernel_compile_time_autotune",
    env_name_force="TORCHINDUCTOR_COMBO_KERNEL_COMPILE_TIME_AUTOTUNE",
    default=False,
)
# When True, combo-kernel autotuning groups sub-kernels that share the same
# candidate config set and kernel-analysis signature. Disabled by default.
combo_kernel_autotune_grouping = True
# When True, only pointwise kernels are eligible for combo kernel fusion.
combo_kernels_pointwise_only = False
# Memory-aware combo kernel gating.
#   None: disable that threshold dimension
#   0: allow no graph-peak increase
#   value: allow total graph-peak delta up to that limit
# The accepted delta is measured against the original graph peak before combo
# kernels. When both thresholds are set, the tighter limit wins.
combo_kernel_peak_memory_increase_gb: float | None = None  # Absolute cap in GB
combo_kernel_peak_memory_pct_threshold: float | None = 0.05
# Maximum baseline-schedule distance scanned for a memory-gated combo candidate.
# This is ignored when memory gating is disabled. Set to -1 (or any negative
# value) to scan the remaining schedule. Unbounded scans can take quadratic
# time on large schedules and are intended only for small graphs or debugging.
combo_kernel_max_distance: int = 64

# constant folding on the joint graph
joint_graph_constant_folding = True

# Enable indirect_indexing asserts for decompositions and lowerings
debug_index_asserts = False

# warnings intended for PyTorch developers, disable for point releases
is_nightly_or_source = "dev" in torch.__version__ or "git" in torch.__version__
developer_warnings = is_fbcode() or is_nightly_or_source

# Rewrite full(c) + scatter (scatter.value, plus GPU-only scatter.src and
# scatter_add such as gather backward) with a size-1 index along dim into a
# pointwise where kernel for better fusion and lower peak memory.
optimize_scatter_upon_const_tensor = (
    os.environ.get("TORCHINDUCTOR_OPTIMIZE_SCATTER_UPON_CONST_TENSOR", "1") == "1"
)

# options in caffe2/torch/_inductor/fx_passes/pre_grad.py
add_pre_grad_passes: str | None = None
remove_pre_grad_passes: str | None = None

# Comma-separated list of pass names to disable. Passes disabled via this config
# will be skipped when they go through GraphTransformObserver.
# Can be set via TORCHINDUCTOR_DISABLED_PASSES env var.
# Use uppercase pass names (e.g., "PASS1,PASS2").
disabled_passes: str = Config(
    env_name_force="TORCHINDUCTOR_DISABLED_PASSES",
    default="",
)


# The multiprocessing start method to use for inductor workers in the codecache.
def decide_worker_start_method() -> str:
    if "TORCHINDUCTOR_WORKER_START" in os.environ:
        start_method = os.environ["TORCHINDUCTOR_WORKER_START"]
    else:
        start_method = "subprocess"
    if start_method not in (
        "subprocess",
        "fork",
        "spawn",
    ):
        raise AssertionError(f"Invalid start method: {start_method}")
    return start_method


worker_start_method: str = decide_worker_start_method()

# Threshold to decide if a kernel has small memory access in bytes
# Default value is 16 MB which is arbitrarily selected.
small_memory_access_threshold: int = 16777216

# Whether to log from subprocess workers that are launched.
worker_suppress_logging: bool = Config(
    justknob="pytorch/compiler:worker_suppress_logging",
    env_name_force="TORCHINDUCTOR_WORKER_SUPPRESS_LOGGING",
    default=True,
)

# The compile-worker sidecar runs a watchdog that, every N seconds, reports any
# compile job still running after N seconds back to the parent, which emits it as
# a structured-trace artifact (viewable in tlparse). This leaves a breadcrumb for
# a stuck/slow worker that would otherwise wedge silently (the parent just blocks
# reading the result pipe). Read in the sidecar. 0 disables the watchdog.
compile_worker_watchdog_interval_seconds: int = int(
    os.environ.get("TORCHINDUCTOR_COMPILE_WORKER_WATCHDOG_INTERVAL", 60)
)

# Log per-operation runtime estimates for TLParse analysis.
log_tlparse: bool = Config(
    env_name_force="LOG_TLPARSE",
    default=False,
)

# Flags to turn on all_reduce fusion. These 2 flags should be automatically turned
# on by DDP and should not be set by the users.
_fuse_ddp_communication = False
_fuse_ddp_bucket_size = 25

# Flag to control which fusion passes to apply. Functions in the list will
# be applied in order. There are two different fusion passes
# --"fuse_ddp_with_concat_op" and "fuse_ddp_with_coalesced_op". The default
# one is "fuse_ddp_with_concat_op". Users can also change this to a customized
# fusion function.
#
# The fusion currently does not support multiple DDP with different PG or
# data type. This feature will be added in the future PRs.
#
# "schedule_comm_wait" is used to delay the wait ops to maximize comm/comp
# overlapping. At this moment, this pass performs better than
# reorder_for_compute_comm_overlap_passes but we will add the logic of
# "schedule_comm_wait" in the future and remove the one here.
_fuse_ddp_communication_passes: list[Callable[..., None] | str] = [
    "fuse_ddp_with_concat_op",
    "schedule_comm_wait",
]

_micro_pipeline_tp: bool = False


# Enable/disable partitioned scatter optimization for atomic add kernels.
# Improves kernel performance for high-contention accumulating scatters
# (index_put, index_add, scatter_add, scatter_reduce) at the cost of
# temporary memory for expanded partition buffers.
_partitioned_scatter_default = "1" if torch.version.hip else "0"
partitioned_scatter_enabled = (
    os.environ.get(
        "TORCHINDUCTOR_PARTITIONED_SCATTER_ENABLED", _partitioned_scatter_default
    )
    == "1"
)

# Power-of-2 bounds for num_partitions (bitwise AND partition assignment requires pow2).
# Capped at 64: contention relief saturates before that while the expanded buffer keeps
# growing, and P=128 measured slower than P=64 at every contention level on MI308X.
partitioned_scatter_min_partitions: int = 2
partitioned_scatter_max_partitions: int = 64

# Skip ops with fewer writes than this — small scatters don't generate meaningful contention.
partitioned_scatter_min_index_size: int = 4096

# Skip ops where (writes along the scatter dim) / scatter_dim_size is below
# this ratio. The numerator is index.numel() for index_put and index.shape[dim]
# for scatter_add / scatter_reduce.
# Contention is measured per scatter-dim slot; low density means most slots get ≤1 write.
# The partitioned form pays a zero-fill and reduce over the expanded buffer plus a
# slower scatter kernel (atomics over P copies lose cache residency), whether or not
# contention was actually relieved. Assumes indices spread uniformly over all slots;
# the real distribution is a runtime property, so concentrated indices are
# under-estimated here.
partitioned_scatter_min_contention_ratio: float = 4.0

# GPU memory reserved for state invisible to the FX profile: CUDA driver context,
# PyTorch caching allocator pool, and kernel scratch (cuBLAS/Triton). Subtracted from
# total GPU memory to compute available headroom for expanded partition buffers.
# 1.5 GB is conservative for MI300 (206 GB total); tune down to allow more partitions.
partitioned_scatter_non_model_floor_bytes: int = 1_500_000_000

# Accumulate the partial sums in fp32 when the scatter dtype is a narrower float,
# rounding once in the reduce. On by default because narrow partials stall once a
# hot slot outgrows the addend's ulp, and how far they stall depends on
# num_partitions, which the memory budget picks: the result would vary with free
# GPU memory. fp32 partials give the same result for any P, and let bf16 scatters
# be rewritten where bf16 atomic_add falls back (sm<90, XPU). Costs 2x the
# expanded buffer's bytes for bf16/fp16, charged against the memory budget.
partitioned_scatter_fp32_accumulation: bool = (
    os.environ.get("TORCHINDUCTOR_PARTITIONED_SCATTER_FP32_ACCUMULATION", "1") == "1"
)

# Bypass the heuristic skip gates (min_index_size, min_contention_ratio, and the
# traffic cap on num_partitions). Correctness gates and the hard memory
# budget are still enforced. Useful for benchmarking or skewed-index workloads where
# static estimates undercount real contention.
# Enable via: TORCHINDUCTOR_PARTITIONED_SCATTER_FORCE=1
partitioned_scatter_force: bool = (
    os.environ.get("TORCHINDUCTOR_PARTITIONED_SCATTER_FORCE", "0") == "1"
)


class _collective:
    auto_select: bool = False
    one_shot_all_reduce_threshold_bytes: int = 128 * 1024


class aten_distributed_optimizations:
    """Configuration for distributed optimization passes on ATen FX graphs."""

    # Move collectives earlier and waits later in the inductor schedule
    # to overlap communication with compute.
    #
    # Guarantees:
    #   - No collective reordering (preserves NCCL stream ordering)
    #   - No memory regression (each move verified individually)
    #   - Predictable (no runtime estimation, no heuristics)
    enable_simple_overlap: bool = True

    # Enable overlap scheduling pass
    enable_overlap_scheduling: bool = False

    # Enable overlap-preserving collective bucketing
    collective_bucketing: bool | None = None

    # Insert ordering dependencies to preserve overlap relationships. This should only be used if
    # compiling with inductor, or for subsequent passes before removing the ops prior to execution
    insert_overlap_deps: bool | None = None

    # Maximum compute node prefetch distance for overlap scheduling
    max_compute_pre_fetch: int | None = None

    compute_overlap_multipler: float | None = None

    # Custom runtime estimation function for ops
    # For user-defined estimation function, pass in the function handle
    # None means use default estimations
    # TODO - need estimated and profile based version
    custom_runtime_estimation: Callable[[torch.fx.Node], float | None] | None = None

    # Method for estimating collective runtime
    # "analytical": Use bandwidth formulas (default)
    # "benchmark": Use CUDA events with power-of-2 rounding and interpolation
    # In deterministic mode, this setting is ignored and "analytical" is used.
    collective_estimator: Literal["analytical", "benchmark"] = "analytical"

    # Method for estimating compute (ATen op) runtime
    # "analytical": Use roofline model estimates (deterministic, no GPU sync)
    # "benchmark": Use GPU benchmarking (more accurate, requires GPU sync)
    # In deterministic mode, this setting is ignored and "analytical" is used.
    compute_estimator: Literal["analytical", "benchmark"] = "benchmark"

    # Chrome Trace JSON path for profile-guided runtime estimation.
    profile_guided_estimations_profile_path: str | None = None

    # Maximum memory increase above baseline for prefetch operations
    # Uses maximum of absolute cap and ratio of baseline
    max_memory_increase_gb: float | None = None  # Absolute cap in GB
    max_memory_increase_ratio: float | None = None  # Ratio of baseline peak memory

    # Maximum GB of concurrent collective data in flight. Too much in flight memory
    # can cause memory fragmentation within the CUDA Caching Allocator.
    max_in_flight_gb: float | None = None

    # Maximum prefetch or bucketing candidates. Mainly intended for compile time.
    max_coll_distance: int | None = None
    log_final_collectives_estimations: bool = False

    # Bucket exposed collectives first (None means auto)
    bucket_exposed_first: bool | None = None

    # Experimental setting to bucket only internode communications
    bucket_only_internode_comms: bool = False

    # Enable fusion region detection for overlap scheduling cost estimation.
    # When enabled, groups of fusible ops (pointwise, reduction, etc.) have their
    # I/O costs corrected to exclude intermediates that inductor will not materialize.
    enable_fusion_regions: bool = True

    # Default bucketing mode for auto and manual overlap scheduling
    # "default": traced bucketing, fully lowered by inductor during compilation
    # "custom_ops": temporary bucketing using custom ops to hide parts from inductor
    # "custom_ops_multidtype": same as custom_ops but buckets multiple dtypes
    #     (e.g. bf16 and fp32) into one bucket
    # "coalesced": zero-copy batching via reduce_scatter_tensor_coalesced
    #     (reduce_scatter only; all_gather falls back to default)
    # None means "auto" — the compiler picks the best mode
    bucket_mode: (
        Literal["default", "custom_ops", "custom_ops_multidtype", "coalesced"] | None
    ) = None

    # Prioritize bucketing during overlap scheduling by grouping candidates by bucket key
    prioritize_bucketing_during_scheduling: bool = True

    # Verify FX graphs are identical across ranks before overlap scheduling.
    # Detects non-SPMD graphs that would cause NCCL collective ordering
    # mismatches and hangs.
    # Disabled: when one rank has a cache hit while another has a cache miss,
    # the check itself causes an NCCL hang. Re-enable once that is fixed.
    spmd_check: bool = False

    # Action on SPMD graph mismatch: "warn" logs a warning, "error" raises
    # RuntimeError. "error" fails fast instead of risking silent NCCL hang.
    # TODO(ivankobzarev): change default to "error" after real-world testing.
    spmd_mismatch: Literal["warn", "error"] = "warn"

    # When True, automatically remove extra deps that create cycles instead of
    # raising an error.  Set this to True as a workaround if overlap scheduling
    # fails with a cycle error, and file a bug so the root cause can be fixed.
    overlap_scheduling_autofix_cycles: bool = False

    # Replace NCCL collectives with low-contention variants that use
    # copy engine instead of SMs, freeing SMs for overlapping compute.
    enable_low_contention_collectives: bool = False

    # Replace collectives unconditionally, without checking for overlap.
    low_contention_skip_overlap_check: bool = False

    # Minimum per-rank bytes for LC replacement. Below this, LC barrier
    # overhead exceeds the benefit. Set to 0 to disable.
    low_contention_min_bytes_per_rank: int = 16 * 1024 * 1024

    # Pre-bucket FSDP collectives before overlap scheduling.
    # Merges per-parameter FSDP collectives into buckets sized to
    # saturate the process group's network bandwidth.
    pre_bucketing_fsdp_collectives: bool = True

    # Override bucket cap in MB for pre-bucketing. When None, auto-computes
    # from the NCCL analytical model using the configs below.
    pre_bucketing_fsdp_collectives_bucket_cap_mb: float | None = None

    # Floor for auto-computed bucket cap in MB.
    pre_bucketing_fsdp_collectives_min_bucket_cap_mb: float = 10.0

    # Ceiling for auto-computed bucket cap in MB.
    pre_bucketing_fsdp_collectives_max_bucket_cap_mb: float = 500.0

    # Verbose logging: per-collective sizes and bucket composition
    # via logger and trace_structured.
    pre_bucketing_fsdp_collectives_verbose: bool = False

    # Multiplier on the empirical saturation model's output.
    # With the empirical profiles this should be 1.0; kept for manual tuning.
    pre_bucketing_fsdp_collectives_saturation_calibration_multiplier: float = 1.0

    # Direct-input NVLS multicast + Copy Engine variant. Requires NVSwitch /
    # NVLink SHARP and uses cudaMemcpyAsync to the multicast pointer.
    low_contention_all_gather_ce_multicast: bool = False

    # Decompose collective patterns when mathematically equivalent local
    # computation exists. See torch/_inductor/fx_passes/decomp_comms.py.
    allow_comms_decompositions: bool = False


def parallel_compile_enabled_internally() -> bool:
    """
    TODO: Remove when parallel compiled is fully enabled internally. For rollout, use a
    knob to enable / disable. The justknob should not be performed at import, however.
    So for fbcode, we assign compile_threads to 'None' below and initialize lazily in
    async_compile.py.
    """
    ENABLE_PARALLEL_COMPILE_VERSION = 1

    jk_name = "pytorch/inductor:enable_parallel_compile_version"
    version = torch._utils_internal.justknobs_getval_int(jk_name)
    return ENABLE_PARALLEL_COMPILE_VERSION >= version


def decide_compile_threads() -> int:
    """
    Here are the precedence to decide compile_threads
    1. User can override it by TORCHINDUCTOR_COMPILE_THREADS.  One may want to disable async compiling by
       setting this to 1 to make pdb happy.
    2. Set to 1 on win32 unless it is a ROCm build with Triton
    3. Set to 1 in fbcode unless parallel compile is enabled internally.
    4. Decide by the number of CPU cores, capped at 32 (8 on Windows).
    """
    import logging

    from torch.utils._triton import has_triton_package

    # Defined locally so install_config_module doesn't try to parse
    # as a config option.
    log = logging.getLogger(__name__)

    if "TORCHINDUCTOR_COMPILE_THREADS" in os.environ:
        compile_threads = int(os.environ["TORCHINDUCTOR_COMPILE_THREADS"])
        log.info("compile_threads set to %d via env", compile_threads)
    elif sys.platform == "win32" and not (torch.version.hip and has_triton_package()):
        compile_threads = 1
        log.info("compile_threads set to 1 for win32 without ROCm and triton")
    elif is_fbcode() and not parallel_compile_enabled_internally():
        compile_threads = 1
        log.info("compile_threads set to 1 in fbcode")
    else:
        cpu_count = torch._utils.cpu_count()
        if not cpu_count:
            raise AssertionError(f"expected nonzero cpu_count, got {cpu_count}")
        # Windows spawns each worker (no fork CoW) at ~1.1 GB commit, which unified-memory GPUs share.
        max_threads = 8 if torch._utils.IS_WINDOWS else 32
        compile_threads = min(max_threads, cpu_count)
        log.info("compile_threads set to %d", compile_threads)

    return compile_threads


# TODO: Set directly after internal rollout.
compile_threads: int | None = None if is_fbcode() else decide_compile_threads()


def decide_compile_worker_mode() -> str:
    """
    Decide whether to use threads or processes for compilation workers.

    Returns one of: "auto", "process", "thread"
    - "auto": Automatically detect if Python is free-threaded (nogil) and use
              threads if available, otherwise use processes
    - "process": Force multiprocessing (current behavior, compatible with all Python)
    - "thread": Force threading (requires free-threaded Python build)

    Precedence:
    1. TORCH_COMPILE_WORKER_MODE environment variable
    2. Default to "process" for safe multiprocessing
    """
    mode = os.environ.get("TORCH_COMPILE_WORKER_MODE", "process")
    valid_modes = ("auto", "process", "thread")
    if mode not in valid_modes:
        import logging

        log = logging.getLogger(__name__)
        log.warning(
            "Invalid TORCH_COMPILE_WORKER_MODE='%s'. "
            "Valid options: %s. Defaulting to 'process'.",
            mode,
            ", ".join(sorted(valid_modes)),
        )
        mode = "process"
    return mode


# Controls whether compilation workers use threads or processes.
# Options: "auto" (detect nogil), "process" (force multiprocessing), "thread" (force threading)
compile_worker_mode: str = decide_compile_worker_mode()

# Whether to quiesce the Triton-compile subprocess pool at the end of each compilation.
quiesce_async_compile_pool: bool = Config(
    justknob="pytorch/inductor:quiesce_async_compile_pool",
    env_name_force="TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL",
    default=True,
)

# Time in seconds to wait before quiescing
quiesce_async_compile_time: int = Config(
    default=60,
)

# Whether or not to enable statically launching CUDA kernels
# compiled by triton (instead of using triton's own launcher)
use_static_cuda_launcher: bool = static_cuda_launcher_default()

# Alias of use_static_cuda_launcher, used by both CUDA/XPU.
use_static_triton_launcher: bool = Config(
    alias="torch._inductor.config.use_static_cuda_launcher"
)

# Attempt to statically launch user defined triton kernels
# Requires use_static_cuda_launcher
static_launch_user_defined_triton_kernels: bool = Config(
    justknob="pytorch/inductor:static_launch_user_defined_triton_kernels",
    env_name_force="TORCHINDUCTOR_STATIC_LAUNCH_USER_DEFINED_TRITON_KERNELS",
    default=False,
)

# Raise error if we bypass the launcher
strict_static_cuda_launcher: bool = (
    os.environ.get("TORCHINDUCTOR_STRICT_STATIC_CUDA_LAUNCHER", "0") == "1"
)

# Alias of strict_static_cuda_launcher, used by both CUDA/XPU.
strict_static_triton_launcher: bool = Config(
    alias="torch._inductor.config.strict_static_cuda_launcher"
)

# Retain raw cubin bytes on statically-launchable Triton kernels when caching
# them, instead of dropping them and relying on the per-kernel cubin files left
# in the local Triton cache dir. Makes a cached CachingAutotuner portable across
# machines (e.g. a remote cache restored on a cold container), where
# reload_cubin_path can rehydrate from the retained bytes instead of forcing a
# recompile. Trades cache size for portability.
keep_static_cubin_raw: bool = (
    os.environ.get("TORCHINDUCTOR_KEEP_STATIC_CUBIN_RAW", "0") == "1"
)

# Use _FastCudaLauncher / _FastXpuLauncher (vectorcall C extension) instead of
# StaticallyLaunchedTritonKernel.run for the CachingAutotuner fast path.
# Pre-binds kernel metadata at first launch and uses THPVariable_Unpack +
# tensor.data_ptr() in C++ to bypass PyArg_ParseTuple and, per pointer
# argument, cuPointerGetAttribute and cuCtxGetCurrent on CUDA, or
# zeMemGetAllocProperties and the context lookup it needs on XPU.
use_fast_triton_launcher: bool = (
    os.environ.get("TORCHINDUCTOR_USE_FAST_TRITON_LAUNCHER", "1") == "1"
)

# Use the Level 0 launch_metadata_schema from CompiledKernel.bin
# (versioned, stable contract) instead of hasattr probing of
# CompiledKernel internals in save_gpu_kernel().
# When True (default), prefers schema["entry_name"]/["num_warps"]/["shared_mem"].
# When False, forces the legacy hasattr fallback path.
use_launch_metadata_schema: bool = (
    os.environ.get("TORCHINDUCTOR_USE_LAUNCH_METADATA_SCHEMA", "1") == "1"
)

# gemm autotuning global cache dir
global_cache_dir: str | None
if is_fbcode():
    try:
        from libfb.py import parutil

        if __package__:
            global_cache_dir = parutil.get_dir_path(
                os.path.join(__package__.replace(".", os.sep), "fb/cache")
            )
        else:
            global_cache_dir = parutil.get_dir_path("fb/cache")
    except (ValueError, ImportError):
        global_cache_dir = None

else:
    global_cache_dir = None

# If kernel is fused, the name is generated from the origin node op names
# for larger kernels limit this
kernel_name_max_ops = 10

# Pad input tensors of matmul/bmm/addmm to leverage Tensor Cores in NVIDIA GPUs
shape_padding = os.environ.get("TORCHINDUCTOR_SHAPE_PADDING", "1") == "1"

# Control if we will do padding for pointwise/reductions
comprehensive_padding = (
    os.environ.get("TORCHINDUCTOR_COMPREHENSIVE_PADDING", "1") == "1"
)
pad_channels_last = False

# Control if we will do padding on dynamic shapes
pad_dynamic_shapes = False

# Disable comprehensive padding on the CPU
disable_padding_cpu = True

# Control if we will expand the dimension of pointwise nodes to fuse
expand_dimension_for_pointwise_nodes = False

# The width of comprehensive padding, in bytes.
# CUDA max memory transaction size is 128 bytes for a warp.
padding_alignment_bytes = 128

# Threshold on the minimum stride that will be padded.
#
# Don't align a too small stride since that causes too much memory increase.
# Pad too small stride may also cause perf loss. We may result in many tiny data blocks
# with gaps in between. That causes less coalesced GPU memory access!
#
# Initially we pick 320 as the threshold since for alignment=16,
# that results in at most 5% memory cost.
#
# But later on we raise the threshold to 1024 to avoid interfere with persistent reduction.
# Let's say an inner reduction has a row size 513. Inductor will generate
# persistent reduction code.
# If we do padding, the strides are not contiguous any more. Inductor
# uses a much smaller threshold for persistent reduction in this case and
# generates potentially worse non-persistent reduction code.
#
# This change turns HF AllenaiLongformerBase amp training from a loss of 1.09x to a win of 1.05x.
# (baseline: 71.09ms, padding w/o this change: 77.38ms, padding with this change: 67.77ms)
padding_stride_threshold = 1024

# Enable padding outputs, even if they would not be padded in eager mode.
# By default, we use the same strides as eager mode.
pad_outputs = False

# Whether to treat output of the backward graph as user visible.
# For user visible outputs, inductor will make sure the stride matches with eager.
bw_outputs_user_visible = True

# Whether to always use shape padding if it is enabled and possible
force_shape_pad: bool = False

# Fx-based linear/matmul/bmm + permute/transpose vertical fusion
permute_fusion = os.environ.get("TORCHINDUCTOR_PERMUTE_FUSION", "0") == "1"

# Mark the wrapper call in PyTorch profiler
profiler_mark_wrapper_call = False

# Generate hook calls to torch._inductor.hooks.run_intermediate_hooks for
# every intermediate for which we can correlate it with an intermediate
# from the original FX graph
generate_intermediate_hooks = False

# Populate traceback field on IRNode; good for debugging why origin_node is
# not populated, or finding out where an IRNode was constructed
debug_ir_traceback = False

# used for debugging to make sure config is properly set
_raise_error_for_testing = False

# Use fp64 for unbacked float scalars (from .item()) in Triton kernel signatures
# to preserve precision. When False, uses fp32 (legacy behavior with precision loss).
_use_fp64_for_unbacked_floats: bool = not is_fbcode()

_profile_var = os.environ.get("TORCHINDUCTOR_PROFILE", "")
profile_bandwidth = _profile_var != ""
profile_bandwidth_regex = "" if _profile_var == "1" else _profile_var
# Specify a file where we print out the profiling results.
# None means we do not dump results to a file.
profile_bandwidth_output: str | None = os.environ.get(
    "TORCHINDUCTOR_PROFILE_OUTPUT", None
)
# Switch to do_bench_using_profiling to exclude the CPU overheads
profile_bandwidth_with_do_bench_using_profiling = (
    os.environ.get("TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING") == "1"
)


# TODO: remove later
# incompatible with cpp_wrapper
disable_cpp_codegen = False


# Freezing will attempt to inline weights as constants in optimization
# and run constant folding and other optimizations on them. After freezing, weights
# can no longer be updated.
freezing: bool = os.environ.get("TORCHINDUCTOR_FREEZING", "0") == "1"

# Make freezing invalidate the eager Parameters of nn modules, to avoid memory overhead
# of potentially keeping multiple copies of weights.
freezing_discard_parameters: bool = False

# decompose some memory bound matmul/bmm to mul
decompose_mem_bound_mm: bool = False

# Wrap compiled regions in inductor_compiled_code HOP to make them visible to
# TorchDispatchModes like DebugMode and Selective Activation Checkpointing.
wrap_inductor_compiled_regions: bool = False

# assume_aligned_inputs means that we assume that inputs will be aligned; we generate
# code using this assumption, and clone tensors before use if they aren't aligned.
# In the common case, most inputs will be aligned.
assume_aligned_inputs: bool = False

# assume_32bit_indexing means that we assume 32-bit indexing is always safe; we always
# use 32-bit indices regardless of tensor sizes, except in kernels whose fused index
# expressions provably overflow int32, which use 64-bit indices. If
# assume_32bit_indexing contradicts with example inputs we throw. This is useful when
# all dynamic shapes are unbacked and you know you only operate with 32-bit sizes.
assume_32bit_indexing: bool = False

# By default, when a dynamic size cannot be proven to fit in int32, inductor reads its
# hint and, if the hint fits, uses 32-bit indexing and guards that the size stays in
# range. A later input past the bound fails that guard and recompiles a 64-bit variant,
# so a graph can end up with two variants split on a threshold no example has to
# cross. With avoid_32bit_indexing_guards, an unprovable size gets 64-bit indexing and
# no guard: one variant that serves every size, at the cost of 64-bit index math.
avoid_32bit_indexing_guards: bool = False

# When the sizes of a kernel cannot be proven to fit in int32, generate it with both
# 32-bit and 64-bit indexing and have the wrapper launch the 32-bit kernel whenever every
# size fits, instead of guarding on the sizes. Costs a second codegen of each covered
# kernel (of every variant, with triton.multi_kernel); Triton compiles the 64-bit kernel
# only on its first launch, when a size first passes int32, or with the graph in a
# compile with torch._functorch.config.bundled_autograd_cache, which saves it into an
# artifact; see Kernel.compile_on_first_launch. The 64-bit
# kernel is generated with hints past int32, see codegen/simd.py
# _int64_kernel_hint_overrides: its size_hints, from which its autotuning configs are
# generated, and the other hint-based choices made while generating it. Choices made
# before that keep the example's hints, e.g.
# Reduction.num_splits at lowering and the memory-coalescing analysis that ranks
# tilings. If the example inputs already exceed int32, only the 64-bit kernel is built,
# as without this flag. Unbacked sizes, which have no hint to guard on, already get one
# 64-bit kernel with no guard; for them, this adds the second codegen to get 32-bit
# speed when the sizes fit.
# So far covers Triton pointwise and reduction kernels from the main SIMD codegen path.
# Takes precedence over avoid_32bit_indexing_guards for the kernels it covers;
# assume_32bit_indexing takes precedence over it. Not applied with the cpp or FX
# wrapper or triton.autotune_at_compile_time.
dual_index_dtype_kernels: bool = False

# With dual_index_dtype_kernels, generate a kernel's body once, with placeholders for
# the index dtype, and make its int32 and int64 versions as copies of that kernel,
# instead of generating the body twice from the nodes. This covers most kernels, not
# all: when the body depends on the index dtype in another way, the int64 version is
# generated from the nodes. See
# Note [Shared body for the int32 and int64 versions] in codegen/simd.py.
dual_index_dtype_shared_body: bool = True

# For the user-written Triton kernels compiled with the model, ignore the unsupported
# arguments passed to the @triton.autotune in the user's code; this is unsafe, as
# ignoring the unsupported args may lead to unexpected autotuning behavior: don't
# set unless you know what you're doing.
unsafe_ignore_unsupported_triton_autotune_args: bool = False

# When True, we will check in scheduler.py _codegen that there are no "loops"
# in the call stack; that is to say, the same frame multiple times.  This
# ensures that a cProfile trace to this frame will be a straight line without
# any cycles. Incompatible with cpp_wrapper.
check_stack_no_cycles_TESTING_ONLY: bool = False

# When True, all compiled graphs report a cudagraph fail reason. Used by tests
# that need to exercise the cudagraph-skip path.
force_disable_cudagraph_TESTING_ONLY: bool = False

# enable linear binary folding
enable_linear_binary_folding = (
    os.environ.get("TORCHINDUCTOR_ENABLE_LINEAR_BINARY_FOLDING", "0") == "1"
)


# Adds NVTX annotations around training phases
annotate_training: bool = os.environ.get("TORCHINDUCTOR_ANNOTATE_TRAINING", "0") == "1"

# Enable caching codegen of triton templates.
enable_caching_generated_triton_templates: bool = True

# Lookup table for overriding autotune configs based on hash of Triton source code
autotune_lookup_table: dict[str, dict[str, Any]] = {}

file_lock_timeout: int = int(os.environ.get("TORCHINDUCTOR_FILE_LOCK_TIMEOUT", "600"))

# Per-future timeout (seconds) for AsyncCompile._wait_futures. 0 (the
# default) means no timeout; a positive value raises a RuntimeError naming
# the kernel when a compile worker does not finish in time. CI sets this
# via TORCHINDUCTOR_COMPILE_WORKER_WAIT_TIMEOUT (300s) so a stuck compile
# doesn't burn the whole shard budget, while non-CI users with legitimately
# long compiles are not affected.
compile_worker_wait_timeout: int = int(
    os.environ.get("TORCHINDUCTOR_COMPILE_WORKER_WAIT_TIMEOUT", "0")
)

enable_autograd_for_aot: bool = False


def get_worker_log_path() -> str | None:
    log_loc = None
    if is_fbcode():
        mast_job_name = os.environ.get("MAST_HPC_JOB_NAME", None)
        global_rank = os.environ.get("ROLE_RANK", "0")

        if mast_job_name is not None:
            log_loc = f"/logs/dedicated_log_torch_compile_worker_rank{global_rank}"

    return log_loc


torchinductor_worker_logpath: str = Config(
    env_name_force="TORCHINDUCTOR_WORKER_LOGPATH",
    default="",
)


class auto_chunker:
    enable: bool = os.environ.get("TORCHINDUCTOR_AUTO_CHUNKER") == "1"

    # Don't chunk from a node if the output size is not large enough
    output_size_threshold: int = 1024 * 1024

    # Don't chunk from a node if it does not 'amplify' the inputs a lot
    amplify_ratio_threshold: int = 8

    num_chunk: int | None = (
        int(os.environ.get("TORCHINDUCTOR_CHUNKER_NUM_CHUNKS"))  # type: ignore[arg-type]
        if os.environ.get("TORCHINDUCTOR_CHUNKER_NUM_CHUNKS") is not None
        else None
    )  # If not None, use this to force number of chunks


# config specific to codegen/cpp.py
class cpp:
    """
    Settings for cpp backend.
    This class provides a centralized location for managing cpp backend settings.
    """

    # set to torch.get_num_threads()
    threads = -1

    # Decompose output-only FP32 aten._scaled_dot_product_flash_attention_for_cpu
    # into Inductor ops; eligibility is in fx_passes/post_grad.py and numerics (incl.
    # a NaN difference from native) in Note [CPU flash attention accumulation order].
    # No size heuristic, so benchmark the model before enabling.
    enable_cpu_flash_attention_decomposition: bool = False

    # Do not generate loops when the condition doesn't hold, like:
    # for(long i0=4096; i0<4096; i0+=1)
    no_redundant_loops = (
        os.environ.get("TORCHINDUCTOR_CPP_NO_REDUNDANT_LOOPS", "1") == "1"
    )

    # On AVX2, reduce float vector lanes with a shuffle tree (simd_vec_reduce_all
    # in cpp_prefix.h) instead of at::vec::vec_reduce_all, whose tree path is
    # GCC-only. Changes the rounding of horizontal float sums.
    simd_horizontal_reduction: bool = False

    # Compute vectorized float exp with Vectorized<float>::exp_u20, an inline
    # polynomial accurate to within 2 ULP. The CPU flash attention kernel uses
    # exp_u20 for its softmax.
    vec_exp_u20: bool = False

    # Assume number of threads is dynamic, don't specialize thread number.
    # Kernels don't recompile on thread number changes with this flag on.
    # For single-threaded workload, turning it on would incur a slight
    # performance degradation.
    dynamic_threads = os.environ.get("TORCHINDUCTOR_CPP_DYNAMIC_THREADS", "0") == "1"

    simdlen: int | None = None
    min_chunk_size = int(os.environ.get("TORCHINDUCTOR_CPP_MIN_CHUNK_SIZE", "512"))

    cxx: tuple[None, str] = (
        None,  # download gcc12 from conda-forge if conda is installed
        os.environ.get("CXX", "clang++" if sys.platform == "darwin" else "g++"),
    )  # type: ignore[assignment]

    # Target CPU architecture for C++ wrapper compilation. When unset, Inductor
    # uses the platform default. Set to "" to suppress the architecture flag.
    march: str | None = os.environ.get("TORCHINDUCTOR_CPP_MARCH")

    # Linux only, ignored on other platforms: extra flags passed verbatim to
    # every C++ compiler command, e.g. ["-mllvm", "-enable-misched=false"].
    extra_cflags: list[str] = []

    # Linux only, ignored on other platforms: extra flags passed verbatim to the
    # C++ compiler commands that link. These go to the compiler, which runs the
    # linker, so linker options need the -Wl, prefix. With
    # aot_inductor.enable_lto, machine code is generated at link time, so code
    # generation flags go here, e.g. ["-Wl,-mllvm,-enable-misched=false"].
    extra_ldflags: list[str] = []

    # Allow kernel performance profiling via PyTorch profiler
    enable_kernel_profile = (
        os.environ.get("TORCHINDUCTOR_CPP_ENABLE_KERNEL_PROFILE", "0") == "1"
    )

    # Allow emitting KernelContextGuard metadata alongside kernel profiling.
    # This switch only works when enable_kernel_profile is set to 1.
    enable_kernel_context_guard = (
        os.environ.get("TORCHINDUCTOR_CPP_ENABLE_KERNEL_CONTEXT_GUARD", "0") == "1"
    )

    # enable weight prepacking to get a better performance; may lead to large memory footprint
    weight_prepack = os.environ.get("TORCHINDUCTOR_CPP_WEIGHT_PREPACK", "1") == "1"

    # Emit scalar sqrt / rsqrt as sqrt_without_errno (cpp_prefix.h), a square root
    # without the errno update that -fmath-errno keeps (the non-Windows build), so
    # the compiler can optimize it like other arithmetic. sqrt results are
    # unchanged; with enable_unsafe_math_opt_flag, 1 / sqrt(x) may become a
    # reciprocal-sqrt estimate, which changes rsqrt results in the last bits.
    # Where the SSE2 path isn't compiled in (see cpp_prefix.h) this is std::sqrt.
    # Off by default because of that numerics change.
    sqrt_without_errno = (
        os.environ.get("TORCHINDUCTOR_CPP_SQRT_WITHOUT_ERRNO", "0") == "1"
    )

    # Inject a bug into our relu implementation; useful for testing our repro
    # extraction and minification functionality.
    # Valid values: "compile_error", "runtime_error", "accuracy"
    inject_relu_bug_TESTING_ONLY: str | None = None
    inject_log1p_bug_TESTING_ONLY: str | None = None

    # If None, autodetect whether or not AVX512/AVX2 can be used.  Otherwise,
    # force usage as specified, without testing. Default None.
    vec_isa_ok: bool | None = get_tristate_env("TORCHINDUCTOR_VEC_ISA_OK")

    # similar to config.triton.descriptive_names
    descriptive_names: Literal["torch", "original_aten", "inductor_node"] = (
        "original_aten"
    )

    # how many nodes to allow into a single horizontal fusion
    max_horizontal_fusion_size = int(
        os.environ.get("TORCHINDUCTOR_CPP_MAX_HORIZONTAL_FUSION_SIZE", "16")
    )

    # Make scatter_reduce fallback when reduce is sum to avoid performance regression
    # using atomic_add.
    fallback_scatter_reduce_sum = (
        os.environ.get("TORCHINDUCTOR_CPP_FALLBACK_SCATTER_REDUCE_SUM", "1") == "1"
    )

    # Use funsafe-math-optimizations when compiling
    enable_unsafe_math_opt_flag = (
        os.environ.get("TORCHINDUCTOR_CPP_ENABLE_UNSAFE_MATH_OPT_FLAG", "0") == "1"
    )

    # Use ffp-contract when compiling
    # Options: "off" (default), "on", "fast"
    # Per https://godbolt.org/z/bf4bvfc9r , clang/gcc has different behavior for "fast"
    enable_floating_point_contract_flag = os.environ.get(
        "TORCHINDUCTOR_CPP_ENABLE_FLOATING_POINT_CONTRACT_FLAG", "off"
    )

    # Disable the tiling select heuristic
    enable_tiling_heuristics = (
        os.environ.get("TORCHINDUCTOR_CPP_ENABLE_TILING_HEURISTIC", "1") == "1"
    )

    # Enable the Grouped GEMM Fusion
    enable_grouped_gemm_template = False

    # Maximal allowed number of slices on K-dim for a GEMM kernel. This controls
    # the maximal parallelism of K-slicing. Since K-slicing requires extra thread
    # synchronization and buffers,  the maximal number of slices is limited to
    # mitigate the sync overhead and memory usage.
    # When set to 0, the number of slices is unlimited.
    gemm_max_k_slices = int(os.environ.get("TORCHINDUCTOR_CPP_GEMM_MAX_K_SLICES", "1"))

    # For perf tuning and debugging purpose, configure the pre-defined cache blocking for
    # MxNxK dims respectively. The blockings are separated by comma and the unit is
    # the number of register blocks.
    # For example, "4,1,10" means 4 register blocks on M, 1 on N and 10 on K respectively.
    gemm_cache_blocking = os.environ.get("TORCHINDUCTOR_CPP_GEMM_CACHE_BLOCKING", None)

    # For perf tuning and debugging purpose, configure the pre-defined thread blocking factors for
    # MxNxK dims respectively. The factors are separated by comma and their product
    # should be the same as the total number of threads.
    # For example, if the total number of threads is 56, "7,4,2" means the work is
    # decomposed into 7x4x2 thread blocks along MxNxK of a GEMM.
    gemm_thread_factors = os.environ.get("TORCHINDUCTOR_CPP_GEMM_THREAD_FACTORS", None)

    # Whether to enable masked vectorization for the tail_loop.
    enable_loop_tail_vec = True

    # Whether to enable concat linear for cpu device
    # Currently concat linear on CPU not always have benefit, depends on linear'shape or
    # computing resource. We set this default to False to avoid regressions. User and
    # enable this feature by their need.
    enable_concat_linear = False

    # Whether to use decomposed tanh for cpu device
    # Disable by default due to https://github.com/pytorch/pytorch/issues/148241
    use_decompose_tanh = (
        os.environ.get("TORCHINDUCTOR_CPP_USE_DECOMPOSE_TANH", "0") == "1"
    )

    # Use a small dequant buffer for wgt of woq int4 size as: [q_group_size, Nr]
    use_small_dequant_buffer = False

    force_inline_kernel = (
        os.environ.get("TORCHINDUCTOR_CPP_FORCE_INLINE_KERNEL", "0") == "1"
    )

    # Always inline the Welford helpers in cpp_prefix.h (welford_combine and
    # welford_vec_reduce_all), which the compiler can otherwise leave as calls in
    # Welford reduction loops. Code size can grow. The arithmetic is the same, but
    # with enable_unsafe_math_opt_flag or FP contraction the compiler can optimize
    # across the inlined code, which can change results in the last bits.
    force_inline_welford = (
        os.environ.get("TORCHINDUCTOR_CPP_FORCE_INLINE_WELFORD", "0") == "1"
    )

    # Use static constexpr or static const for int array
    use_constexpr_for_int_array = (
        os.environ.get("TORCHINDUCTOR_CPP_USE_CONSTEXPR_FOR_INT_ARRAY", "1") == "1"
    )

    # threshold between two step reduction algorithm and welford reduction algorithm
    use_two_step_variance_threshold = 1024


def tlx_mode_default() -> Literal["allow", "force"] | None:
    """Resolve torchTLX engagement, highest precedence first.

    1. ``TORCHINDUCTOR_TLX_MODE``: "off", "allow" or "force". Unset is a
       no-op. Any other value raises, so a typo fails loudly rather than
       silently leaving TLX in whatever state the fleet is in.
    2. ``pytorch/inductor:tlx_mode``, the fleet-wide rollout and killswitch:
       1 off, 2 allow, 3 force. 0 is a no-op, and is also what
       justknobs_getval_int reports for a knob that does not exist, an
       unreachable JK, and PYTORCH_DISABLE_JUSTKNOBS -- hence a no-op rather
       than a fleet-wide decision taken on absent information.
    3. ``DEFAULT_MODE`` from the active Triton, which is where the TLX
       templates live. Installing a Triton that ships the integration is
       itself the opt-in; one that does not -- upstream OAI Triton -- has no
       say and TLX stays off.

    No fbcode gate is needed: outside fbcode the JustKnob stub reports 0,
    which is already a no-op.

    Off is spelled None rather than "off": get_hash() hashes every
    non-compile-ignored config at its resolved value, so giving the off state
    a new spelling would change the key for every Inductor process, TLX or
    not, and invalidate the FX graph cache fleet-wide.
    """
    off_allow_force: tuple[Literal["allow", "force"] | None, ...] = (
        None,
        "allow",
        "force",
    )
    env_modes = dict(zip(("off", "allow", "force"), off_allow_force))
    # "default" was the documented spelling of off before this knob grew a
    # JustKnob and a build default; keep honoring it so a job that still sets
    # it does not die inside `import torch._inductor.config`.
    env_modes["default"] = None

    mode = os.environ.get("TORCHINDUCTOR_TLX_MODE")
    if mode is not None:
        if mode not in env_modes:
            raise ValueError(
                f"TORCHINDUCTOR_TLX_MODE={mode!r} is not one of {tuple(env_modes)}"
            )
        return env_modes[mode]

    # JustKnob values 1/2/3 index off/allow/force; 0 falls through.
    # Type-guarded, not just range-guarded: this runs at `import
    # torch._inductor.config`, and a test that mocks the justknobs layer hands
    # back a MagicMock, whose comparison would take that import down fleet-wide.
    jk = torch._utils_internal.justknobs_getval_int("pytorch/inductor:tlx_mode")
    if isinstance(jk, int) and 1 <= jk <= len(off_allow_force):
        return off_allow_force[jk - 1]

    # A Triton that does not ship torchTLX has no default, so TLX stays off.
    # Deliberately a module directly under `triton` rather than anything in
    # triton.language.extra.tlx: that package eagerly imports the whole TLX
    # DSL, and this runs in every Inductor process, GPU or not.
    try:
        from triton._torchtlx_default import DEFAULT_MODE
    except ImportError:
        return None
    return DEFAULT_MODE


class triton:
    """
    Config specific to codegen/triton.py
    """

    # Emit reductions reading the kernel module's REDUCTION_ORDER global
    # (default None, inheriting Triton's default) so a plugin can pick per kernel.
    per_kernel_reduction_order: bool = (
        os.environ.get("TORCHINDUCTOR_PER_KERNEL_REDUCTION_ORDER", "0") == "1"
    )
    # torchTLX enablement. None (off) means TLX is never considered (standard
    # Inductor behavior); "allow" lets TLX compete via autotuning; "force"
    # uses only TLX templates plus forced epilogue fusion. Also a no-op
    # unless the active Triton ships the integration (the import in
    # heuristics/template/tlx.py fails cleanly otherwise).
    tlx_mode: Literal["allow", "force"] | None = tlx_mode_default()

    # Use integer comparison facts from load masks to simplify load indices.
    # Tracks lt/le/gt/ge and and_/logical_and. Constant bounds folded by index
    # propagation carry no index expression; generic to_dtype drops it; and a
    # potentially narrowing int64-to-int32 cast clears it.
    mask_aware_index_simplification = False

    # Use cudagraphs on output code
    cudagraphs = os.environ.get("TORCHINDUCTOR_CUDAGRAPHS") == "1"

    # Use cudagraph trees for memory pooling if `cudagraphs` is True
    cudagraph_trees = True

    # Should we skip cudagraphing graphs with dynamic shape inputs
    # If False, we will re-record a graph for each unique set of shape inputs
    cudagraph_skip_dynamic_graphs = False

    # Specify dynamic shapes to capture cudagraphs and skip cudagraph for other shapes.
    # Default to None, which means we capture cudagraphs for all shapes.
    cudagraph_capture_sizes: tuple[int | tuple[int, ...]] | None = None

    # Minimum number of nodes (kernels) required for a cudagraph partition.
    # If a partition has fewer nodes than this threshold, it won't be cudagraphed.
    # This helps avoid overhead for very small partitions where cudagraph
    # recording/replay cost outweighs the benefits.
    # Set to 0 to disable this check.
    cudagraph_min_partition_size = 0

    # assertions not on the fast path, steady state
    slow_path_cudagraph_asserts = True

    # TODO - need to debug why this prevents cleanup
    cudagraph_trees_history_recording = False

    # Emit objgraph backref dumps for leaked cudagraph pool tensors
    cudagraph_trees_objgraph = False

    # Which live cudagraph tree storages to clone before starting a new
    # generation. None keeps the existing stale-output error behavior.
    # "user_visible" clones live user-visible output storages out of
    # the graph pool. Backward graph outputs are not selected for cloning.
    # This mode can add overhead because live outputs that cross generations
    # are explicitly copied and stop using cached TensorImpl outputs. Users
    # can leave this unset and manually clone/copy those outputs instead.
    cudagraph_trees_generation_cloning: Literal["user_visible"] | None = None

    # Enable cudagraph support for mutated inputs from prior cudagraph pool
    cudagraph_support_input_mutation = not is_fbcode()

    # Maximal number of allowed cudagraph re-record for a function and
    # a cudagraph node due to static input tensor address changes or
    # cudagraph managed tensor data pointer changed.
    # i.e., allow num_recording <= cudagraph_unexpected_rerecord_limit
    # note: we are conservative here and choose a large limit.
    cudagraph_unexpected_rerecord_limit = 128

    # Cudagraph-managed input pointer-change count at which the configured
    # action is applied for a parent/function edge. "copy" copies eligible
    # inputs into stable replay buffers; "skip" runs that edge eagerly.
    cudagraph_managed_input_rerecord_limit = 5
    cudagraph_managed_input_rerecord_action: Literal["copy", "skip"] = "copy"

    # If set, allocate this many GiB in the cudagraph memory pool when the
    # pool is created (once per device). The upfront allocation reserves one
    # large contiguous segment for later recordings to carve up, rather than
    # growing the pool a segment at a time, which reduces fragmentation.
    cudagraph_initial_mempool_allocation_gb: float | None = None

    # Let a graph that runs outside CUDA graphs, while a cudagraph tree is running
    # on its device, allocate its intermediate buffers in the dead memory of the
    # tree's pool between replays, instead of growing the eager pool. Outputs, and
    # buffers they alias, are allocated normally. See
    # cudagraph_pool_borrow.borrowing_graph_pool.
    borrow_cudagraph_pool = os.environ.get("TORCHINDUCTOR_BORROW_CUDAGRAPH_POOL") == "1"

    # Record Python allocation stacks, so an escape error from borrowing the
    # cudagraph pool (cudagraph_pool_borrow.borrowing_graph_pool) shows
    # where each escaped block was allocated. Costs host time on every allocation.
    borrow_cudagraph_pool_debug = (
        os.environ.get("TORCHINDUCTOR_BORROW_CUDAGRAPH_POOL_DEBUG") == "1"
    )

    # Check every call of a graph borrowing the cudagraph pool for borrowed
    # memory outliving it, not only the first calls at each input shapes.
    borrow_cudagraph_pool_always_check = (
        os.environ.get("TORCHINDUCTOR_BORROW_CUDAGRAPH_POOL_ALWAYS_CHECK") == "1"
    )

    # Warn loudly when the number of cudagraphs due to dynamic shape
    # exceeds this limit
    cudagraph_dynamic_shape_warn_limit: int | None = 8

    # Stop re-recording new cudagraphs after this many distinct dynamic shapes.
    # Shapes already recorded keep replaying; further new shapes run eager.
    cudagraph_dynamic_shape_rerecord_limit: int | None = None

    # synchronize after cudagraph invocation
    force_cudagraph_sync = False

    # always run cudagraphs in the eager warmup stage
    # instead of recording and executing cudagraphs
    force_cudagraphs_warmup = False

    # If False (default), torch.compile skips cudagraph for a graph if it
    # contains cudagraph-unsafe ops. If True, we require that all cuda ops
    # be captured into cudagraph. If this is not possible, this will raise
    # an error.
    cudagraph_or_error: bool = Config(
        env_name_force="TORCHINDUCTOR_CUDAGRAPH_OR_ERROR",
        default=False,
    )

    # reorder nodes to minimize the number of graph partitions while
    # not incurring large memory overhead
    reorder_for_reducing_graph_partitions: bool = lite_mode_default(False, True)

    # Memory budget multiplier for cudagraph partition reordering.
    # When reordering nodes to minimize partitions, the reordering is only
    # applied if the peak memory increase is within this budget.
    cudagraph_partition_memory_budget: float = 1.1

    # assertions on the fast path
    fast_path_cudagraph_asserts = False

    # skip warmup for cudagraph trees
    skip_cudagraph_warmup = False

    # Synchronize before and after every compiled graph.
    debug_sync_graph = False

    # Synchronize after every kernel launch, to help pinpoint bugs
    debug_sync_kernel = False

    # Extends CUDA graph kernel tracing with nn.Module FQN (fully qualified name)
    # annotations on a best-effort basis. Requires cuda-python and CUDA >= 13.1.
    # Covers fused pointwise/reduction, Triton template and extern kernels;
    # combo/foreach, mix-order reduction and user-defined Triton kernels are
    # left unannotated.
    # Python wrapper only (not cpp_wrapper or fx_wrapper).
    cudagraph_kernel_annotations: bool = False

    # Always load full blocks (rather than broadcasting inside the block)
    dense_indexing = False

    coalesce_tiling_analysis: bool = Config(
        justknob="pytorch/inductor:coalesce_tiling_analysis",
        env_name_force="TORCHINDUCTOR_COALESCE_TILING_ANALYSIS",
        default=True,
    )

    # limit tiling dimensions
    #   - max_tiles=1 disables tiling
    #   - max_tiles=2
    #   - max_tiles > 3 is experimental and may have bugs

    #  We use a max of 3 if coalesce_tiling_analysis is True, and 2 otherwise.
    #  Note - coalesce_tiling_analysis does not yet apply to dynamic shapes.
    max_tiles: int | None = None

    # Prefer higher dimensional tilings. This simplifies indexing expressions, making
    # it easier to identify block pointers.
    prefer_nd_tiling: bool = False

    # use triton.autotune for pointwise ops with complex layouts
    # this should only be disabled for debugging/testing
    autotune_pointwise = True

    # Let Triton contract multiply-adds in Inductor's generated kernels into FMAs.
    # Which multiply-adds become FMAs can depend on the block size, so disable this
    # for results that do not depend on the configs autotuning picks.
    # emulate_precision_casts also disables it.
    enable_fp_fusion = os.environ.get("TORCHINDUCTOR_ENABLE_FP_FUSION", "1") == "1"

    # max autotune gemm with cublasLt
    autotune_cublasLt = True

    # Tune the generated Triton kernels at compile time instead of first time they run
    # Setting to None means uninitialized
    autotune_at_compile_time: bool | None = autotune_at_compile_time_default()

    # We use random tensors for autotune by default. Setting this as true will let us
    # use inputs from sample inputs to autotune user defined triton kernels.
    # Side effect for this option is increased memory footprint during first pass compilation.
    autotune_with_sample_inputs: bool = False

    # Allows tiling reductions into multiple dimensions.
    # For best results, this should be used with prefer_nd_tiling.
    tile_reductions: bool = False

    # Codegen matmul natively with tl.dot without using a template.
    # This option makes Inductor generate matrix multiplication from scratch,
    # instead of calling predefined Triton templates (mm, bmm, mm_plus_mm).
    # Compile time may be longer because native matmul benchmarks more Triton configs
    # than regular pointwise or reduction kernels.
    # Native matmul often aggressively fuses operations around the matrix multiply,
    # which can make it faster or slower depending on your program.
    #
    # This option takes priority over other GEMM implementations. If Inductor determines
    # that a matmul can be generated, it will always generate it with native_matmul.
    # That means optimized kernels such as decompose_k or persistent_tma_matmul will
    # not be called when this option is enabled.
    #
    # Note: Native matmul does not currently support block pointers or TMA matmul.
    # If both native_matmul and (use_block_ptr or enable_persistent_tma_matmul) are enabled,
    # an error will be thrown.
    native_matmul: bool = os.getenv("TORCHINDUCTOR_NATIVE_MATMUL", "0") == "1"

    # should we stop a fusion to allow better tiling?
    tiling_prevents_pointwise_fusion = True
    tiling_prevents_reduction_fusion = True

    # should we give different names to kernels
    # Note: This is orthogonal to descriptive_names - this is deciding whether
    # our triton kernel names should all be `triton_` (to maximize caching) or
    # whether they should be unique.
    unique_kernel_names = (
        os.environ.get("TORCHINDUCTOR_UNIQUE_KERNEL_NAMES", "1") == "1"
    )

    # similar to the option above, but this is specific to user defined kernels,
    # while unique_kernel_name is for kernels generated by inductor.
    # We have this option because sometimes we reuse user's kernel code with different
    # configs which would result in the same name.
    # Note: This MODIFIES the user's kernel function name within inductor phase.
    unique_user_kernel_names = (
        os.environ.get("TORCHINDUCTOR_UNIQUE_USER_KERNEL_NAMES", "0") == "1"
    )

    # should we put op names in kernel names
    # "torch": Maps to the fx op in the Dynamo graph (module name, method name, etc.)
    # "original_aten": Maps to the highest-level aten op (i.e. pre-decompositions)
    # "inductor_node": Maps to the node name in the FX graph passed to Inductor
    descriptive_names: Literal["torch", "original_aten", "inductor_node"] = (
        "original_aten"
    )

    # use alternate codegen for smaller reductions
    persistent_reductions = (
        os.environ.get("TORCHINDUCTOR_PERSISTENT_REDUCTIONS", "1") == "1"
    )

    # Decompose sort-based ops (sort, mode, median) to generate Triton
    # kernels instead of falling back to ATen eager.  When enabled, sort
    # removes the default 512-element dimension limit and uses int32
    # indices (up to 2^31-1 elements), and mode/median decompose into
    # sort + reduction / pointwise ops that Inductor can lower to Triton.
    decompose_sort_ops: bool = (
        os.environ.get("TORCHINDUCTOR_DECOMPOSE_SORT_OPS", "0") == "1"
    )

    # For small output size reductions uses cross thread-block synchronization to gain more parallelism
    cooperative_reductions = (
        os.environ.get("TORCHINDUCTOR_COOPERATIVE_REDUCTIONS", "0") == "1"
    )

    # used for debugging cooperative reduction codegen, always generate cooperative_reductions
    force_cooperative_reductions = False

    # Lower a split reduction as an extra grid dim rather than reshaping the
    # reduction axis, so stage-1 loads stay block_ptr-eligible. Requires
    # split_reductions. Applies only to reductions with a single non-unit reduction
    # dim that are not strict; Welford, online softmax and other multi-output
    # reductions, and reductions taking the aligned split, keep the classic lowering.
    split_reductions_as_grid = (
        os.environ.get("TORCHINDUCTOR_SPLIT_REDUCTIONS_AS_GRID", "0") == "1"
    )

    # Lower/upper bounds between two-step variance and Welford variance for
    # non-split CUDA Triton half/bfloat16 reductions. Mid-sized reductions use
    # two-step for throughput; smaller reductions keep the old heuristic because
    # training gradients are more sensitive to the different accumulation order.
    use_two_step_variance_min_numel = 1024
    use_two_step_variance_threshold = 32768

    # 0: disable
    # 1/True: enable, use tuning to pick between different subkernels
    # 2: enable, force using persistent reduction (for debugging)
    # 3: enable, force using non-persistent reduction (for debugging)
    # pyrefly: ignore [bad-assignment]
    multi_kernel: Literal[0, 1, 2, 3] = int(
        os.environ.get("TORCHINDUCTOR_MULTI_KERNEL", "0")
    )  # type: ignore[assignment]

    # hint to Triton when arguments are divisible by 16
    divisible_by_16 = os.environ.get("TORCHINDUCTOR_DIVISIBLE_BY_16", "1") == "1"

    # On AMD/HIP, annotate pointer args with tt.pointer_range=32 when the
    # tensor storage provably fits in 2 GB. This lets Triton emit efficient
    # buffer load/store ops. Disable if a Triton compiler bug is triggered.
    emit_pointer_range_32 = (
        os.environ.get("TORCHINDUCTOR_EMIT_POINTER_RANGE_32", "1") == "1"
    )

    # Minimum R0_BLOCK to be used for a TritonSplitScanKernel
    # NOTE: This also indirectly controls the size of workspace buffer required
    min_split_scan_rblock = 256

    # Store the generated cubin files for cpp wrapper code to load
    store_cubin = False

    # the max number of spills we allow for the configs we benchmark.
    # Setting this to 0 means we skip a config if it spills even a single
    # register.
    # Setting it to a larger value allows a config spilling a small amount
    # of registers being benchmarked.
    #
    # NOTE: triton will always report >0 register spills for kernels using sin/cos.
    # (check this issue https://github.com/triton-lang/triton/issues/1756 )
    # So far we see a fixed 8 spilled registers for kernels using sin/cos.
    # Raise the threshold to 16 to be safe.
    # We should revisit this once we understand more of the source of register spills.
    spill_threshold: int = 32 if torch.version.hip else 16

    # Per-row scalar accumulators for large CUDA inner reduction loops that hold
    # an online softmax.
    scalar_accumulators: bool = (
        os.environ.get("TORCHINDUCTOR_SCALAR_ACCUMULATORS", "1") == "1"
    )

    # Generate code using the tl.make_block_ptr() API for loads/stores. Block
    # pointers were removed from the Triton frontend in triton-lang/triton#10833,
    # so this flag is honored only where the installed Triton still provides the
    # API; where it is gone the request is a no-op and use_block_ptr_enabled()
    # emits a one-time FutureWarning before falling back to masked indexing.
    #
    # TODO(#191012): remove use_block_ptr entirely (this flag + the block-pointer
    # codegen path in codegen/triton.py) once downstream backends still on block
    # pointers (e.g. MTIA) migrate.
    use_block_ptr = False

    # (Experimental)
    # Generate code using the tl.make_tensor_descriptor() API for loads/store
    # [Note: TMA API Restrictions] Currently the TMA API requires the following:
    # - For Nvidia GPUs, the compute capability should be >= 9.0
    # - The innermost stride of a descriptor should be 1
    # - The size of the block shape in the innermost dimension should load / store
    #   at least 16 bytes.
    # - Tensors are 16 byte aligned. Enabling this option therefore requires
    #   assume_aligned_inputs to also be enabled
    # TMA descriptors are only going to be generated if the above conditions
    # can be satisfied, along with any existing requirements for index expressions
    use_tensor_descriptor = False

    # Benchmarks TMA against pointer loads for pointwise and reduction kernels above 2**23
    # elements on NVIDIA sm90+ CUDA (with use_tensor_descriptor, assume_aligned_inputs, and
    # max_autotune(_pointwise)). "auto" races host-preferred TMA against pointer loads; "all"
    # adds device-side TMA. MultiKernel caches the fastest choice (keeping pointer loads under
    # 20 us), only the baseline is autotuned, and failing or duplicate TMA variants are dropped.
    # Default "off" keeps existing behavior.
    # pyrefly: ignore [bad-assignment]
    autotune_tensor_descriptor: Literal["off", "auto", "all"] = os.environ.get(
        "TORCHINDUCTOR_AUTOTUNE_TENSOR_DESCRIPTOR", "off"
    )  # type: ignore[assignment]
    if autotune_tensor_descriptor not in ("off", "auto", "all"):
        raise ValueError(
            f"TORCHINDUCTOR_AUTOTUNE_TENSOR_DESCRIPTOR={autotune_tensor_descriptor!r} "
            "must be one of ('off', 'auto', 'all')"
        )

    # Whether FlexAttention forward/decode may select AMD TDM descriptors on
    # gfx1250/gfx1250-strict. Defaults on: selection is capability-driven, so
    # this is a kill switch for callers that do not own the flex_attention()
    # call site and therefore cannot pass USE_TMA. It does not affect NVIDIA,
    # XPU, dense GEMM or generic descriptor codegen.
    enable_flex_tdm = True

    # (Experimental)
    # Whether to allow reordering tensor descriptor matches with descending
    # strides, at the expense of transposing values after load / before store.
    transpose_discontiguous_tensor_descriptor = True

    # Inject a bug into our relu implementation; useful for testing our repro
    # extraction and minification functionality.
    # Valid values: "compile_error", "runtime_error", "accuracy"
    inject_relu_bug_TESTING_ONLY: str | None = None

    # Whether to upcast float16 / bfloat16 to float32 in triton codegen (Experimental)
    codegen_upcast_to_fp32 = True

    # Whether persistent matmul kernels should be enabled. On NVIDIA H100+ with TMA support,
    # this enables TMA persistent kernels. On AMD GPUs without TMA, this enables
    # non-TMA persistent kernels as a fallback.
    enable_persistent_tma_matmul = (
        os.environ.get("ENABLE_PERSISTENT_TMA_MATMUL", "0") == "1"
    )
    # Intel XPU mm/bmm descriptor templates (mm_xpu_*, bmm_xpu_*) for BF16/FP16.
    enable_xpu_mm_templates = os.environ.get("ENABLE_XPU_MM_TEMPLATES", "1") == "1"
    # Try fusing row reductions of a Triton template's output into its epilogue,
    # for template configs whose output tile spans full rows. A fusion is kept
    # only when epilogue benchmarking shows it is faster, so this needs
    # benchmark_template_fusion.
    template_reduction_epilogue = (
        os.environ.get("TORCHINDUCTOR_TEMPLATE_REDUCTION_EPILOGUE", "1") == "1"
    )
    # Should TMA store be enable from templates. TODO: Remove once we
    # can autotune over the result.
    enable_template_tma_store = os.environ.get("ENABLE_TEMPLATE_TMA_STORE", "0") == "1"
    # Controls TMA load enablement in template epilogues
    enable_tma_load_for_template_epilogue = (
        os.environ.get("ENABLE_TMA_LOAD_FOR_TEMPLATE_EPILOGUE", "0") == "1"
    )
    # Host-side TMA: build TensorDescriptors on the host and pass them as kernel
    # args instead of creating them device-side inside the kernel. Selects the
    # descriptor flavor only. Pointwise/reduction kernels additionally require
    # use_tensor_descriptor and assume_aligned_inputs; GEMM templates do not.
    enable_host_side_tma = os.environ.get("ENABLE_HOST_SIDE_TMA", "0") == "1"

    # Expand the Blackwell GEMM search space with Meta Triton autoWS knobs
    # (no-op on archs/Triton builds without meta-WS).
    enable_template_autows = os.environ.get("ENABLE_TEMPLATE_AUTOWS", "0") == "1"

    # Skip L1 cache for buffers that are used only once.  Disabled by default
    skip_l1_cache = os.environ.get("TORCHINDUCTOR_SKIP_L1", "0") == "1"

    # During autotuning, if one of the kernels/configs fails for some reason,
    # Inductor will usually skip it (and assign its latency to inf).
    # For testing it's helpful to be able to assert that none of the configs fail.
    # Note: it may also need to be used with config.compile_threads = 1
    disallow_failing_autotune_kernels_TESTING_ONLY = False

    # specify number of splits to autotune on for decompose_k. 0 disables decompose_k
    # Disabled on ROCm by default pending performance validation.
    num_decompose_k_splits = int(
        os.environ.get(
            "TORCHINDUCTOR_NUM_DECOMPOSE_K_SPLITS", "0" if torch.version.hip else "10"
        )
    )

    # Backends for the partial BMM nested inside a decompose-K subgraph. This
    # is independent of max_autotune_gemm_backends, which gates the outer MM.
    # TRITON adds the Blackwell persistent TMA partial BMM on datacenter
    # Blackwell when enable_persistent_tma_matmul is also set.
    decompose_k_bmm_backends = os.environ.get(
        "TORCHINDUCTOR_DECOMPOSE_K_BMM_BACKENDS", "ATEN"
    )

    # specify minimum ratio of K to M AND N in order to autotune on decompose_k. 0 enables
    # it as an autotuning choice for all matmuls
    decompose_k_threshold = int(
        os.environ.get("TORCHINDUCTOR_DECOMPOSE_K_THRESHOLD", "32")
    )

    # Offer ATen decompose_k for a backed dynamic K when the hints clear the
    # threshold (not guarded); dims under a strict user min/max are skipped.
    decompose_k_dynamic_k = (
        os.environ.get("TORCHINDUCTOR_DECOMPOSE_K_DYNAMIC_K", "0") == "1"
    )

    # Skip decompose_k splits whose chunk (K // split) exceeds this: fp32 accumulation
    # error in each partial grows with the chunk length. 0 disables. Not applied when
    # K is symbolic.
    decompose_k_max_k_per_split = int(
        os.environ.get("TORCHINDUCTOR_DECOMPOSE_K_MAX_K_PER_SPLIT", "16384")
    )

    # Output tile size used to estimate how many tiles a decompose-K split launches,
    # for pruning split choices that rarely win. 0 disables the pruning, which is
    # also skipped for symbolic shapes and the EXHAUSTIVE search space.
    decompose_k_min_output_tile_size: int = int(
        os.environ.get("TORCHINDUCTOR_DECOMPOSE_K_MIN_OUTPUT_TILE_SIZE", "64")
    )

    # Programmatic Dependent Launch improves launch latency on Nvidia Hopper+ devices
    # If set to true, will generate PDL code on devices that support it.
    # If set to false, will never generate PDL code.
    enable_pdl = os.environ.get("TORCHINDUCTOR_ENABLE_PDL", "0") == "1"

    mix_order_reduction = (
        os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION", "0" if is_fbcode() else "1")
        == "1"
    )
    mix_order_reduction_initial_xblock = 1

    mix_order_reduction_split_size: int | None = None
    # If regular second stages finalize the column sums of a mix-order reduction
    # (see mix_order_reduction_finalize_pass), its split size sets the size of their
    # partials buffers, so it is fixed before codegen: mix_order_reduction_split_size
    # if set, else the heuristic one. This autotune, and the one that max_autotune
    # and coordinate_descent_tuning turn on, covers only the mix-order reductions
    # that keep the ATen finalize.
    mix_order_reduction_autotune_split_size = (
        os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION_AUTOTUNE_SPLIT_SIZE", "0")
        == "1"
    )
    # Finalize the column sums of mix-order reductions with regular Inductor second
    # stages (Scheduler.finalize_mix_order_reductions). For a column sum that
    # Inductor did not split, such as one with 64 * num_SMs outputs or more, the pass
    # also adds a first-stage node to the mix-order kernel and a second-stage
    # kernel. A rollback switch: if False, every mix-order reduction keeps the ATen
    # finalize of its partial sums from a workspace. It rolls back both kinds of
    # column sums together: no switch turns off only the column sums that Inductor
    # did not split.
    mix_order_reduction_finalize_pass = (
        os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION_FINALIZE_PASS", "1") == "1"
    )
    # Run the finalize kernels of the column sums of one mix-order reduction as
    # combo kernels (Scheduler._group_mix_order_finalizes), as part of
    # mix_order_reduction_finalize_pass. A rollback switch: if False, each finalize
    # is its own kernel. Unlike other combo kernels, these do not depend on
    # combo_kernels, combo_kernels_pointwise_only, combo_kernel_max_distance or the
    # peak-memory gate (combo_kernel_peak_memory_increase_gb and
    # combo_kernel_peak_memory_pct_threshold), and they skip the speedup check of
    # benchmark_combo_kernel. They take at most combo_kernel_max_num_nodes
    # containers each (none if it is below 2), where a container is a finalize with
    # its fused consumers and can hold several finalizes. They follow
    # combo_kernels_autotune, combo_kernel_per_subkernel_blocks and
    # combo_kernel_compile_time_autotune. Like other combo kernels, they get no
    # cudagraph_kernel_annotations, and codegen can split one into several kernels,
    # for example for combo_kernel_max_num_args, combo_kernel_allow_mixed_sizes or
    # benchmark_combo_kernel. The counter mix_order_sched_finalize_combo counts them
    # before that split. They also ignore a grouping installed with
    # ForeachKernelSchedulerNode.set_group_algorithm_for_combo_kernels. The pass
    # groups them before _post_fusion_custom_pass, so that pass can get
    # ForeachKernelSchedulerNodes that hold finalize reductions and their fused
    # consumers.
    mix_order_reduction_finalize_combo_kernels = (
        os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION_FINALIZE_COMBO_KERNELS", "1")
        == "1"
    )
    # If set to true, will skip some non-critical checks in the mix order reduction
    # this could be helpful to avoid recompilations in some cases
    mix_order_reduction_non_strict_mode = False

    # With mix_order_reduction, also fuse a row reduction over (B * G, F) rows with an
    # outer reduction over B that keeps (G, F), such as a norm's weight gradient. It
    # was tuned on B200 and runs only on NVIDIA GPUs. See
    # Note [Mix-order reductions over row groups] in scheduler.py.
    mix_order_reduction_row_groups = (
        os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION_ROW_GROUPS", "0") == "1"
    )

    # Make a mix-order kernel a looped reduction over column chunks when the fp32
    # accumulators of its column sums would take half of the registers of an SM or
    # more, unless it has row groups or a fixed config. A rollback switch: if False,
    # every mix-order kernel is persistent. It was tuned on B200 and runs only on
    # GPUs of compute capability 10.0 and 10.3 (B200/GB200, B300/GB300). See Note
    # [Column-chunked mix-order kernels] in codegen/simd.py.
    mix_order_reduction_chunked = (
        os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION_CHUNKED", "1") == "1"
    )

    # Maximum external read buffers (loads) in a mix-order reduction
    # kernel. Set to 0 to disable the check.
    mix_order_reduction_max_reads = 10

    # Don't allow multi-stages by default to avoid out of shared memory
    mix_order_reduction_allow_multi_stages = (
        os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION_ALLOW_MULTI_STAGES", "1")
        == "1"
    )

    # Load values that repeat over runs of reduction elements once per run in
    # persistent mix-order kernels. See Note [Reduction run loads] in
    # codegen/triton.py. Column-chunked mix-order kernels (see
    # mix_order_reduction_chunked) are not persistent, so they get no run loads.
    mix_order_reduction_run_loads = (
        os.environ.get("TORCHINDUCTOR_MIX_ORDER_REDUCTION_RUN_LOADS", "0") == "1"
    )

    # Fuse staged reduction pipelines, including block reductions and
    # lane-resolution pointwise epilogues.
    nested_reduction: bool = Config(
        justknob="pytorch/inductor:nested_reduction",
        env_name_force="TORCHINDUCTOR_NESTED_REDUCTION",
        default=True,
    )

    # Map for storing the amount of kernel runs with dumped input tensors
    # Based on hash of Triton source code to avoid bloating the folder
    debug_dump_kernel_inputs: dict[str, int] = {}

    # Value for the maximum amount of runs with dumped kernel input tensors
    # When the maximum is reached the first values get overwritten
    # This ensures the last N runs are saved, where N is this value
    max_kernel_dump_occurrences = 3

    proton_profiling: bool = (
        os.environ.get("TORCHINDUCTOR_TRITON_PROTON_PROFILING", "0") == "1"
    )
    # If not specified, proton traces will be saved to the debug directory
    proton_output_dir: str | None = os.environ.get(
        "TORCHINDUCTOR_TRITON_PROTON_OUTPUT_DIR"
    )
    # Group CTAs by SM in proton trace files.
    proton_group_by_sm: bool = (
        os.environ.get("TORCHINDUCTOR_TRITON_PROTON_GROUP_BY_SM", "1") == "1"
    )
    # Split proton trace files by kernel invocation.
    proton_split_invocations: bool = (
        os.environ.get("TORCHINDUCTOR_TRITON_PROTON_SPLIT_INVOCATIONS", "1") == "1"
    )
    # Process warp tracks into CTA tracks (min warp start, max warp end) and
    # assign CTAs to slots per SM such that CTAs do not overlap.
    proton_per_cta_occupancy: bool = (
        os.environ.get("TORCHINDUCTOR_TRITON_PROTON_PER_CTA_OCCUPANCY", "1") == "1"
    )

    dynamic_disable_pipelining = True

    # Experimental. Applies only on compute capability 10.0 (B200, GB200), not
    # on sm103 or sm110. It changes the config of non-persistent OUTER
    # reductions that have an x size hint of 65536 or more, one dynamic
    # dimension, and 3 or more loads: XBLOCK=64, R0_BLOCK=8, num_warps=2
    # instead of R0_BLOCK=1. Without max-autotune this is the only config for
    # these kernels, so the autotuner cannot fall back to the old one. It stays
    # off until benchmarks on more models show no regressions; then it becomes
    # the default or is removed.
    sm100_outer_reduction_r0_block_8: bool = (
        os.environ.get("TORCHINDUCTOR_SM100_OUTER_REDUCTION_R0_BLOCK_8", "0") == "1"
    )

    # Extra autotuning configs for generated Triton kernels, as plain data rules
    # parsed by torch._inductor.kernel_configs.kernel_config_rules and read by the
    # default InductorChoices.extra_kernel_configs. Column-chunked mix-order
    # kernels match REDUCTION rules and change their configs; see
    # torch._inductor.kernel_configs.
    #
    # Recommended setting for B300/GB300 (compute capability 10.3), derived from
    # comprehensively benchmarking the inductor kernels of 13 top internal Ads
    # ranking models on GB300. Every kernel was timed over a grid of block sizes
    # and warp counts. For each kernel type, the 3 configs below and the one that
    # heuristics/triton_codegen adds by default on compute capability 10.0 and
    # 10.3 are the 4 configs that saved the most kernel time in total; the 3 are
    # listed in order of added saving. They are not on by default because every
    # added config is compiled before autotuning, which lengthens cold compiles.
    # Enable them per model by setting this option to:
    #   {"version": 1, "rules": [
    #       {"kind": "REDUCTION", "hint": "INNER", "configs": [
    #           {"block": {"x": 1, "r0_": 4096}, "num_warps": 16},
    #           {"block": {"x": 1, "r0_": 2048}, "num_warps": 4},
    #           {"block": {"x": 1, "r0_": 2048}, "num_warps": 16}]},
    #       {"kind": "REDUCTION", "hint": "OUTER", "configs": [
    #           {"block": {"x": 64, "r0_": 8}, "num_warps": 2},
    #           {"block": {"x": 8, "r0_": 128}, "num_warps": 4},
    #           {"block": {"x": 128, "r0_": 8}, "num_warps": 2}]},
    #       {"kind": "REDUCTION", "hint": "DEFAULT", "configs": [
    #           {"block": {"x": 32, "r0_": 16}, "num_warps": 4},
    #           {"block": {"x": 2, "r0_": 1024}, "num_warps": 2},
    #           {"block": {"x": 128, "r0_": 8}, "num_warps": 2}]},
    #       {"kind": "PERSISTENT_REDUCTION", "hint": "INNER", "configs": [
    #           {"block": {"x": 4}, "num_warps": 1},
    #           {"block": {"x": 8}, "num_warps": 1},
    #           {"block": {"x": 1}, "num_warps": 2}]},
    #       {"kind": "POINTWISE", "ndim": 1, "configs": [
    #           {"block": {"x": 4096}, "num_warps": 4},
    #           {"block": {"x": 128}, "num_warps": 4},
    #           {"block": {"x": 512}, "num_warps": 4}]},
    #       {"kind": "POINTWISE", "hint": "SQUARE", "ndim": 2, "configs": [
    #           {"block": {"x": 32, "y": 16}, "num_warps": 16},
    #           {"block": {"x": 64, "y": 64}, "num_warps": 8},
    #           {"block": {"x": 64, "y": 32}, "num_warps": 16}]},
    #       {"kind": "POINTWISE", "hint": "DEFAULT", "ndim": 2, "configs": [
    #           {"block": {"x": 64, "y": 64}, "num_warps": 4},
    #           {"block": {"x": 32, "y": 64}, "num_warps": 4},
    #           {"block": {"x": 64, "y": 16}, "num_warps": 4}]},
    #   ]}
    extra_kernel_configs: dict[str, Any] = {}
    # Raise instead of warning when extra_kernel_configs or an
    # InductorChoices.extra_kernel_configs override targets another API version.
    strict_kernel_config_version: bool = False


class aot_inductor:
    """
    Settings for Ahead-Of-Time Inductor Compilation
    """

    # When True, each kernel in the autotune code allocates fresh tensors,
    # runs, then immediately dels all tensors. Shared tensors are re-allocated
    # for each consumer kernel. This prevents OOM from simultaneous live
    # tensors in star-shaped graphs at the cost of more allocations during
    # autotuning. When False (default), tensors are shared across kernels
    # and del'd at their last consumer (faster but higher peak memory).
    autotune_per_kernel_alloc: bool = False

    # Offload graph constants to disk across the autotune block once they occupy
    # this share of the device. AOT only.
    #
    # Defaults to 1.0, which never fires: constants are resident on the card, so
    # they cannot reach 100% of its capacity. The offload is opt-in until it has
    # more production mileage; set it to e.g. 0.10 to enable.
    #
    # A fraction rather than an absolute size so a chosen threshold scales with
    # the card: 0.10 is ~9.5 GiB on a 95 GiB H100 but ~29 GiB on a 288 GiB
    # MI350X, which should not pay the spill for a working set that only
    # threatens the smaller card.
    autotune_offload_constants_min_device_fraction: float = 1.0

    # AOTInductor output path
    # If an absolute path is specified, the generated lib files will be stored under the directory;
    # If a relative path is specified, it will be used as a subdirectory under the default caching path;
    # If not specified, a temp directory will be created under the default caching path.
    # If the specified path contains something like "model.so", the sub-string will be used
    # to name the generated library.
    output_path = ""

    debug_compile = os.environ.get("AOT_INDUCTOR_DEBUG_COMPILE", "0") == "1"
    debug_symbols = os.environ.get("AOT_INDUCTOR_DEBUG_SYMBOLS", "0") == "1"

    # Enable frame pointers for profiling tools (e.g. strobelight)
    enable_frame_pointer = (
        os.environ.get("AOT_INDUCTOR_ENABLE_FRAME_POINTER", "1") == "1"
    )

    # Enable lightweight line tables for profiling tools (e.g. strobelight)
    enable_line_tables = os.environ.get("AOT_INDUCTOR_ENABLE_LINE_TABLES", "1") == "1"

    # Annotate generated main wrapper function, i.e. AOTInductorModel::run_impl,
    # to use which cpp compiler optimization level, default to O1
    compile_wrapper_opt_level = os.environ.get(
        "AOT_INDUCTOR_COMPILE_WRAPPER_OPT_LEVEL", "O1"
    )

    # option for debug printing/saving for intermediate tensor values for aot inductor
    # 0: disable debug dumping
    # 1: enable saving intermediate tensor values
    # 2: enable printing intermediate tensor values
    # 3: enable printing kernel names only (useful for pinpointing troublesome kernels)
    # pyrefly: ignore [bad-assignment]
    debug_intermediate_value_printer: Literal["0", "1", "2", "3"] = os.environ.get(
        "AOT_INDUCTOR_DEBUG_INTERMEDIATE_VALUE_PRINTER", "0"
    )  # type: ignore[assignment]

    # filtered nodes to be printed for debug values. Specify this option when debug_intermediate_value_printer is set to 2
    filtered_kernel_names = os.environ.get(
        "AOT_INDUCTOR_FILTERED_KERNELS_TO_PRINT", None
    )

    # Serialized tree spec for flattening inputs
    # TODO: Move this into metadata
    serialized_in_spec = ""

    # Serialized tree spec for flattening outputs
    # TODO: Move this into metadata
    serialized_out_spec = ""

    # flag to decide whether to create a submodule for constant graph.
    use_runtime_constant_folding: bool = False

    # Whether to run the slow max-autotune passes and combo-kernel
    # benchmarking for the constant-folding graph. That graph runs once at
    # model load to pre-transform weights, so benchmarking many kernel
    # configs for it spends compile time on kernels whose runtime does not
    # recur. When False (the default), the constant graph is compiled with
    # only default autotuning; set to True to tune it like the main graph.
    autotune_const_graph: bool = False

    # Fail the compile unless AOTI's CUDA graph runtime can capture and correctly
    # replay the whole model, so it can run through
    # AOTInductorModelContainerRunWithLazyCudaGraphs.
    cudagraphs: bool = False

    # flag to force weight to be appended to the shared library and mapped by the runtime
    # rather than embedded into the data section. Needed to support 1B+ parameter models
    force_mmap_weights: bool = False

    # Default value of use_consts_asm_build is True, it will build by assembly language.
    # When the value is False, it will build by c++ language.
    use_consts_asm_build = True

    package: bool = False
    package_cpp_only: bool | None = None

    # If package_cpp_only is True, whether cpp files will be compiled to a
    # dynamically linked library or static linked library
    dynamic_linkage: bool = True

    # Dictionary of metadata users might want to save to pass to the runtime.
    # TODO: Move this somewhere else, since it's no longer really a config
    metadata: dict[str, str] = {}

    # fbcode only. Whether to raise error if C++ codegen is too big to optimize
    raise_error_on_ignored_optimization: bool = (
        os.environ.get("AOTINDUCTOR_RAISE_ERROR_ON_IGNORED_OPTIMIZATION", "1") == "1"
    )

    # Whether to check lowerbound constraints on dynamic shapes during runtime.
    # When disabled, allows models with dynamic sizes of 0 or 1 to work with
    # AOTI_RUNTIME_CHECK_INPUTS=1, avoiding errors from the [2+, ...] lowerbound
    # restriction when backed_size_oblivious is off.
    check_lowerbound: bool = True

    # Whether to check upperbound constraints on dynamic shapes during runtime.
    # The upperbound is inferred from the lowering inputs and the dynamic shape
    # spec, so it can be tighter than the traffic the model can actually serve.
    check_upperbound: bool = True

    # dump an aoti minifier if program errors
    dump_aoti_minifier: bool = os.environ.get("DUMP_AOTI_MINIFIER", "0") == "1"

    # Compiler compilation debug info
    # 1: Dumps the original graph out to repro.py if compilation fails
    # 2: Dumps a minifier_launcher.py if aoti fails.
    # 3: Always dumps a minifier_launcher.py. Good for segfaults.
    # 4: Dumps a minifier_launcher.py if the accuracy fails.
    repro_level: int = int(os.environ.get("AOTINDUCTOR_REPRO_LEVEL", 2))

    # Dictionary of presets that can be passed in
    presets: dict[str, Any] = {}

    # Kill switch for allowing temporary tensors to be allocated as stack arrays. Tests
    # should be run with this flag both on and off to make sure we have coverage.
    allow_stack_allocation: bool = False

    # Enables an alternate DSO interface (the "minimal ArrayRef interface") intended
    # to maximize performance for use cases that it can accommodate at the expense of
    # generality. In brief:
    # - inputs and outputs are ArrayRefTensor<T> (note that strides are required, but the
    #   tensor must be contiguous)
    # - constant handling is unchanged because it is not a per-inference-iteration bottleneck
    #
    # When the DSO is generated in this mode, the usual interface will also be supported,
    # but performance for that interface may be degraded.
    use_minimal_arrayref_interface: bool = False

    # Set to True to allocate weights with PyTorch's caching allocator (CUDA and XPU)
    weight_use_caching_allocator: bool = (
        os.environ.get("AOT_INDUCTOR_WEIGHT_USE_CACHING_ALLOCATOR", "0") == "1"
    )

    # Experimental. Flag to control whether to include weight in .so
    # Not supported for cross_target_platform="windows".
    package_constants_in_so: bool = True

    # Experimental. Flag to control whether to package weight separately on disk and which
    # format to package it in.
    # Options:
    # None:
    #       Do not package weight separately on disk.
    # "pickle_weights":
    #       Each weight is pickled and stored separately in data/weights. We also store the
    #       FQN names of each weight in a weights_config.json in each model's data/aot_inductor/model folder.
    #       Can only be load back from python using torch._inductor.aoti_load_package API now.
    # "binary_blob":
    #       Stores all weights in a single binary blob in data/aot_inductor/model folder for each model.
    #       This option and config.aot_inductor.force_mmap_weights cannot both be True
    package_constants_on_disk_format: str | None = None

    # Experimental.  Controls automatic precompiling of common AOTI include files.
    precompile_headers: bool = not is_fbcode()

    # Embed generated kernel binary files into model.so
    embed_kernel_binary: bool | None = None

    # Generate kernel files that support multiple archs.
    # For CUDA, this means generating fatbin files for kernels. The fatbin files
    # contain PTX for the compile target architecture (config.cuda.arch, or the
    # current GPU when unset), plus SASS for the compile target and compatible
    # TORCH_CUDA_ARCH_LIST architectures.
    # For XPU, this means generating SPIR-V files for kernels, and the SPIR-V files
    # will be compiled to target different XPU architectures at runtime.
    emit_multi_arch_kernel: bool | None = None

    # Target archs for emit_multi_arch_kernel, e.g. ["gfx90a", "gfx942"] for ROCm.
    multi_arch_kernel_targets: list[str] = []

    # If not None, the generated files with use this name in file stem.
    # If None, we will use a hash to name files.
    #
    # If package_cpp_only, this name is also used for the target name in CMakelists.txt
    # The default target name is "aoti_model"
    #
    # If compile_standalone, the aoti model class name is f"AOTInductorModel{name}"
    #
    # This name can only contain letters, numbers, and underscores.
    model_name_for_generated_files: str | None = None

    # Custom ops that have implemented C shim wrappers, defined as an op to C shim declaration dict
    custom_ops_to_c_shims: dict[torch._ops.OpOverload, list[str]] = {}
    # custom op libs that have implemented C shim wrappers
    custom_op_libs: list[str] | None = None

    # Whether to enable link-time-optimization
    enable_lto = os.environ.get("AOT_INDUCTOR_ENABLE_LTO", "0") == "1"

    # Whether the compiled .so should link to libtorch
    link_libtorch: bool = True

    # Currently the only valid option is "windows".
    # We'll use x86_64-w64-mingw32-gcc to cross-compile a .dll file
    # If using cuda, you also need to set WINDOWS_CUDA_HOME env var
    # to point to windows CUDA toolkit.
    # Example: WINDOWS_CUDA_HOME=cuda-windows-base/cuda_cudart/cudart/
    # The path should contain lib cuda and lib cudart
    cross_target_platform: str | None = None

    # If link_libtorch is False and cross_target_platform is windows,
    # a library needs to be provided to provide the shim implementations.
    aoti_shim_library: str | list[str] | None = None
    aoti_shim_library_path: str | None = None


# a convenient class that automatically sets a group of the configs in aot_inductor
# it should only control the flags in aot_inductor.
# it should not do anything else.
class aot_inductor_mode:
    # dynamic_linkage=False
    # link_libtorch=False
    # package_cpp_only=True
    # embed_kernel_binary=True
    # emit_multi_arch_kernel=True
    compile_standalone: bool = False


class cutlass:
    """
    Config specific to cutlass backend.
    """

    compile_opt_level: Literal["-O0", "-O1", "-O2", "-O3", "-OS"] = "-O1"

    # Whether to enable debug info, e.g. line number, cutlass debug info.
    enable_debug_info = False

    # Whether to use fast math.
    use_fast_math = False

    # Path to the CUTLASS repo root directory (SYCL-TLA on XPU).
    # The default path only works under PyTorch local development environment.
    cutlass_dir = os.path.realpath(
        os.environ.get(
            "TORCHINDUCTOR_CUTLASS_DIR",
            os.path.join(
                os.path.dirname(torch.__file__),
                "../third_party",
                "sycl-tla" if torch.xpu._is_compiled() else "cutlass",
            ),
        )
    )

    # Configures the maximum number of CUTLASS configs to profile in max_autotune.
    # By default it's None, so that all CUTLASS configs are tuned.
    # This is mainly used to reduce test time in CI.
    cutlass_max_profiling_configs: int | None = None

    # The L2 swizzle values to consider when profiling CUTLASS configs in max_autotune.
    cutlass_max_profiling_swizzle_options: list[int] = [1, 2, 4, 8]

    cutlass_dynamic_cluster_shape: tuple[int, int, int] = cast(
        tuple[int, int, int],
        tuple(
            int(x)
            for x in os.environ.get(
                "TORCHINDUCTOR_CUTLASS_DYNAMIC_CLUSTER_SHAPE", "2,1,1"
            ).split(",")
        ),
    )
    cutlass_dynamic_cluster_fallback: tuple[int, int, int] = cast(
        tuple[int, int, int],
        tuple(
            int(x)
            for x in os.environ.get(
                "TORCHINDUCTOR_CUTLASS_DYNAMIC_CLUSTER_FALLBACK",
                ",".join(str(v) for v in cutlass_dynamic_cluster_shape),
            ).split(",")
        ),
    )

    # Whether to use CUTLASS EVT for epilogue fusion
    cutlass_epilogue_fusion_enabled = (
        os.environ.get("CUTLASS_EPILOGUE_FUSION", "0") == "1"
    )

    # Whether to only use TMA-compatible kernels in CUTLASS
    cutlass_tma_only = False

    # Minimum value of M*N*K to consider the CUTLASS backend for GEMM ops.
    cutlass_backend_min_gemm_size: int = 1

    # enable generation of inline standalone runner in CUDA CPP generated code
    # which allows to compile the generated code into a standalone executable.
    generate_test_runner: bool = (
        os.environ.get("INDUCTOR_CUDA_BACKEND_GENERATE_TEST_RUNNER_CODE", "0") == "1"
    )

    # Keep only Cutlass op configs which contain this regular expression pattern
    # Set this to "warpspecialized_cooperative_epi_tma" to enable only SM90 TMA Cutlass Kernels for large GEMMs
    cutlass_op_allowlist_regex: str | None = os.environ.get(
        "TORCHINDUCTOR_CUTLASS_ALLOWLIST"
    )

    # Note: Names of Cutlass ops names can be obtained by calling
    # op.configuration_name() on a Cutlass op instance, for example those
    # returned from cutlass_utils.gen_ops() or the op argument passed to
    # CUTLASSGemmTemplate.render(...)

    # Filter Cutlass configs which contain this regular expression pattern
    # Set this to "pingpong" to avoid numerical issues
    # caused by the op ordering of the "pingpong" memory access
    # pattern used by some Cutlass Kernels.
    cutlass_op_denylist_regex: str | None = os.environ.get(
        "TORCHINDUCTOR_CUTLASS_DENYLIST"
    )

    # Non-negative integer which determines how many kernels are instantiated.
    # 0 = 0000 generates the fewest kernels, 9999 generates all possible combinations.
    # increasing first digit reduces schedule / mixed type pruning,
    # increasing second digit generates more cluster sizes,
    # increasing third digit generates more MMA multipliers,
    # increasing fourth digit generates more instruction shapes.
    cutlass_instantiation_level: str = os.environ.get(
        "TORCHINDUCTOR_CUTLASS_INSTANTIATION_LEVEL", "0"
    )

    # use compile command to create kernel .cu and .so name
    cutlass_hash_with_compile_cmd: bool = (
        os.environ.get("TORCHINDUCTOR_CUTLASS_HASH_WITH_COMPILE_CMD", "0") == "1"
    )

    # Experimental. Prescreen top x configs before tuning on swizzle.
    cutlass_prescreening: bool = (
        os.environ.get("TORCHINDUCTOR_CUTLASS_PRESCREENING", "1") == "1"
    )

    # Specify which operations should use CUTLASS backend
    # Comma-separated list like "mm,addmm,bmm", "all" for all operations, and "" for none.
    # Acceptable operations: mm, int_mm, addmm, sparse_semi_structured_mm, bmm, scaled_mm
    cutlass_enabled_ops: str = os.environ.get(
        "TORCHINDUCTOR_CUTLASS_ENABLED_OPS", "all"
    )

    # Whether to consult the binary remote cache
    use_binary_remote_cache: bool = True

    # Whether to upload compiled kernels to remote cache
    upload_to_binary_remote_cache: bool = False

    # Whether to force upload if the key already exists
    # Use this to overwrite and handle cache pollution
    binary_remote_cache_force_write: bool = False

    # Enable caching codegen of cuda templates.
    enable_caching_codegen: bool = True


@deprecated_alias_fields_from(cutlass)
class cuda(cutlass):
    # CUDA arch to use for CUDA template kernel compilation.
    # e.g. "70", "75", "80", "90", etc.
    # When arch is None, Inductor uses torch.cuda.get_device_capability(0).
    arch: str | None = None

    # CUDA version to use for CUDA template kernel compilation.
    # e.g. "11.4", "12.1", etc.
    # When version is None, Inductor uses torch.version.cuda.
    version: str | None = None

    # Path to CUDA NVCC.
    # NVCC search order:
    # 1) cuda_cxx set in this config
    # 2) CUDACXX environment variable
    # 3) CUDA_HOME environment variable
    # 4) default system search PATH.
    cuda_cxx: str | None = None

    # Whether to enable device LTO (link-time-optimization).
    enable_cuda_lto = False

    # Whether to keep intermediate files dring compilation.
    enable_ptxas_info = False

    # When True, inductor autotune pushes a per-op dynamic-dims mask for
    # symbolic GEMM dims so TunableOp persists wildcard kernel-map entries that
    # runtime concrete-miss lookups can reuse. False stops producing new
    # wildcard entries; existing rows in a loaded file still satisfy lookups.
    autotune_tunableop_dynamic_dims_wildcard: bool = False

    # Compile-time TunableOp integration for GEMMs, on both backends TunableOp
    # supports: hipBLASLt on ROCm and cuBLASLt on CUDA. "tune" tunes GEMMs during
    # autotuning and records the solutions; with autotune_tunableop_ladder it also
    # tunes a range of sizes of each GEMM's dynamic dim, the traced shape among
    # them. The skips are spread across queue_range_pretune (mode and ladder
    # flag), maybe_range_pretune (static shape, dynamic K, CPU winner, a choice
    # whose metas cannot be rebuilt, an operand still flexible after
    # finalize()) and Scheduler.finalize_multi_template_buffers (the layout
    # conflict fallback). A GEMM any of them skips has its traced shape tuned
    # only where autotune leaves it more than one choice, so the aten candidate
    # is benchmarked and routed through the
    # worker. With max-autotune off there is only the aten choice,
    # autotune returns without benchmarking, and the shape is covered only with
    # PYTORCH_TUNABLEOP_ENABLED set on a later run. Tuning happens while
    # lowering, so an FX or autotune cache hit skips it. A mode does not bypass
    # those caches, it warns unless they are disabled; pipelined autotuning is
    # turned off.
    # "reuse" instead borrows the nearest recorded shape, benchmarks it against
    # the default kernel, and records the winner. It borrows only where an aten
    # GEMM is actually benchmarked, so it shares the precondition above: with
    # max-autotune off, or on a single-choice or deterministic exit, or on an
    # autotune cache hit, reuse does nothing. Run as separate passes:
    # "tune" builds the results file, "reuse" borrows from it and appends its own
    # verdicts to the same file, so copy it first to keep the two apart.
    # Taken as given: tunableop._mode() normalizes the value and warns on
    # unknown values, for env and patched values alike.
    autotune_tunableop_mode: Literal["off", "tune", "reuse"] = cast(
        Literal["off", "tune", "reuse"],
        os.environ.get("TORCHINDUCTOR_AUTOTUNE_TUNABLEOP_MODE", "off"),
    )

    # Seconds allowed per GEMM for compile-time TunableOp work. hipBLASLt tuning
    # can hang, which subprocess isolation alone does not fix, so the wait is
    # bounded. Set below about a minute only the traced shape is tuned: a rung
    # needs a slice big enough to be a fair trial rather than a timeout.
    autotune_tunableop_timeout: float = float(
        os.environ.get("TORCHINDUCTOR_AUTOTUNE_TUNABLEOP_TIMEOUT", "900")
    )

    # Whether "tune" mode also tunes a ladder of sizes of each GEMM's dynamic dim.
    # The ladder is what gives runtime a chance of an exact hit on a size the
    # compile never saw, and is also nearly all of the tuning cost. With it off,
    # the most that is tuned is the traced shape of each GEMM, and only where
    # autotune benchmarks the aten choice at all -- see autotune_tunableop_mode.
    autotune_tunableop_ladder: bool = (
        os.environ.get("TORCHINDUCTOR_AUTOTUNE_TUNABLEOP_LADDER", "1") == "1"
    )


@deprecated_alias_fields_from(cutlass)
class xpu(cutlass):
    # Xe arch to use for SYCL kernel compilation.
    # eg. 12, 20, which corresponding to Xe12(PVC) and Xe20 (BMG)
    arch: str | None = None
    # oneAPI version to use for SYCL kernel compilation.
    # e.g. "20250201".
    version: str | None = None

    # Path to Intel OneAPI.
    oneapi_root: str | None = None


class rocm:
    """ROCm-specific inductor configuration (arch list, CK, origami, etc.)."""

    # Offload arch list for device code compilation, e.g. ["gfx90a", "gfx942"].
    # If empty, the `native` arch is used
    arch: list[str] = []

    # Enable the CK backend for CDNA2 and CDNA3 only (for now)
    # Processor name reference: https://llvm.org/docs/AMDGPUUsage.html#processors
    ck_supported_arch: list[Literal["gfx90a", "gfx942", "gfx950"]] = [
        "gfx90a",
        "gfx942",
        "gfx950",
    ]

    # Optimization level, use to balance compilation speed and runtime performance.
    # The type will not necessarily be comprehensive and won't be enforced at runtime.
    compile_opt_level: Literal[
        "-O0", "-O1", "-O2", "-O3", "-Os", "-Oz", "-Omin", "-Ofast", "-Omax"
    ] = "-O2"

    # Flag to keep debug information in compiled objects
    is_debug = False

    # Flag to keep intermediate files (assembly listings, preprocessed sources, etc.)
    save_temps = False

    # Flag to add `-ffast-math`` to compile flags
    use_fast_math = True

    # Flag to add `-fgpu-flush-denormals-to-zero` to compile flags
    flush_denormals = True

    # Flag to print register and LDS usage during compilation
    print_kernel_resource_usage = False

    # Path to ROCm installation, if None, use env variable ROCM_HOME.
    # In fbcode see triton/fb/TARGETS for how ROCM_HOME gets set.
    rocm_home: str | None = None

    # Path to Composable Kernel library.
    # Install with `pip install git+https://github.com/rocm/composable_kernel@develop`.
    ck_dir = os.environ.get("TORCHINDUCTOR_CK_DIR")

    # generate standalone executables for instances generated with the CK backend
    generate_test_runner: bool = (
        os.environ.get("INDUCTOR_CK_BACKEND_GENERATE_TEST_RUNNER_CODE", "0") == "1"
    )

    # Deprecated, use CK and/or CK-tile specific settings
    n_max_profiling_configs: int | None = None

    # Number of op instance choices to trade off between runtime perf and compilation time
    # For CK Kernels
    ck_max_profiling_configs: int | None = None

    # Number of op instance choices to trade off between runtime perf and compilation time
    # For CK-Tile Kernels
    ck_tile_max_profiling_configs: int | None = None

    # Flag to use a short list of CK instances which perform well across a variety of shapes.
    # Currently RCR and F16 only
    use_preselected_instances: bool = False

    # List to determine kBatch parameters to sweep over. By default, we calculate one in splitK
    # scenarios, and run on kBatch=1 in non-splitK scenarios
    kBatch_sweep: list[int] | None = None

    # The threshold at which we trigger a splitK config - K // max(M,N) has to be greater than this
    split_k_threshold: int = 16

    # The threshold at which we trigger a contiguous subgraph transformation
    contiguous_threshold: int = 16
    # Enable Origami analytical config selection for Triton templates (ROCm only).
    #
    # When True, the rocm-origami pip package is consulted at compile time to
    # pre-select Triton configs from the DEFAULT GEMM and FlexAttention search
    # spaces, reducing autotuning cost while retaining near-exhaustive runtime.
    # Read once at config import from TORCHINDUCTOR_ORIGAMI; on unless that is
    # set to something other than "1".
    #
    # config.patch behaviour: every origami call site in
    # heuristics/template/triton.py checks _origami_enabled(), which reads this
    # knob at call time. Patching to True or False therefore takes effect for
    # the compiles inside the patch only; TORCHINDUCTOR_ORIGAMI merely sets
    # this default at config import.
    #
    # The package is imported on first use, once per process, when all hold:
    #   - IS_ROCM (torch.version.hip is not None)
    #   - this knob is on when a consumer reaches the origami path
    #   - a consumer runs: GEMM templates are only generated under
    #     max_autotune or max_autotune_gemm; FlexAttention needs max_autotune.
    #     Enabling either via config.patch or torch.compile(mode=...) works.
    #   - rocm-origami is installed and compatible (else Origami stays inert)
    # Each consumer has additional gates. GEMM requires its DEFAULT search space
    # and logs at info level (once per process) when EXHAUSTIVE bypasses it.
    # FlexAttention currently requires its
    # DEFAULT search space, the stock config lookup, and a static, dense,
    # contiguous forward problem on a target listed in _ORIGAMI_FLEX_TARGETS
    # (currently gfx950) within that target's measured shape domain: equal QK/V
    # head dims, no K/V batch broadcast, Q/K/V sharing one fp16/bf16 dtype, no
    # user-pinned tuning kernel_options, and a score_mod that reads no captured
    # buffers. Every other case retains the regular config generator.
    #
    # Side-effect: when this is True, choices._need_to_fix_layout() returns True
    # so flexible layouts are disabled. Origami's grid/workgroup mappings depend
    # on exact strides and would mis-compile under flexible layouts.
    origami: bool = os.environ.get("TORCHINDUCTOR_ORIGAMI") in (None, "1")

    # Number of top configs origami selects per GEMM. Read once from
    # TORCHINDUCTOR_ORIGAMI_TOPK; defaults to 6 (sweet spot between compile
    # time and runtime within the validated 4-8 range).
    origami_topk: int = int(os.environ.get("TORCHINDUCTOR_ORIGAMI_TOPK", "6"))


# Backend to use for CPU codegen either "cpp" or "triton" (experimental) or "halide" (experimental) or "pallas" (experimental)
cpu_backend: Literal["cpp", "triton", "halide", "pallas"] = "cpp"

# Backend to use for CUDA codegen either
# "triton", "halide" (experimental) or "pallas" (experimental)
cuda_backend: Literal["triton", "halide", "pallas"] = "triton"

# Backend to use for TPU codegen
tpu_backend: Literal["pallas"] = "pallas"

# Backend to use for XPU codegen either "triton"
xpu_backend: Literal["triton"] = "triton"


class mtia:
    # Configuration to force inductor to never use welford reductions for MTIA backend
    disable_welford_reduction = False


class halide:
    # Base halide target to use for CPU devices
    cpu_target = "host"

    # Base halide target to use for CUDA devices
    gpu_target = "host-cuda"

    # Halide autoscheduler to use, choices are:
    # "Anderson2021" (gpu-only), "Li2018", "Adams2019" (cpu-only), or "Mullapudi2016" (cpu-only)
    scheduler_cuda: Literal["Anderson2021", "Li2018", "Adams2019", "Mullapudi2016"] = (
        "Anderson2021"
    )
    scheduler_cpu: Literal["Anderson2021", "Li2018", "Adams2019", "Mullapudi2016"] = (
        "Adams2019"
    )

    # Controls `no_asserts` flag passed to Halide target (warning: can false positive)
    asserts = False

    # Controls `debug` flag passed to Halide target
    debug = False

    # Enable (or fallback on) scan kernels such as cumsum
    # Halide autoschedulers struggle with these kernels
    scan_kernels = False


# create a directory containing lots of debug information
def _get_debug_graph_format(format_env_name: str, legacy_svg_env_name: str) -> str:
    if format_env_name in os.environ:
        return os.environ[format_env_name]
    if os.environ.get(legacy_svg_env_name, "0") == "1":
        return "svg"
    return os.environ.get("TORCH_COMPILE_GRAPH_FORMAT", "svg")


class trace:
    """Configuration for torch.compile debug trace artifacts."""

    # master switch for all debugging flags below
    enabled = os.environ.get("TORCH_COMPILE_DEBUG", "0") == "1"

    # save real tensors
    save_real_tensors = os.environ.get("TORCH_COMPILE_DEBUG_SAVE_REAL", "0") == "1"

    # Save debug information to a temporary directory
    # If not specified, a temp directory will be created by system
    debug_dir: str | None = None

    # Save python logger call >=logging.DEBUG
    debug_log = False

    # Save python logger call >=logging.INFO
    info_log = False

    # Save input FX graph (post decomps, pre optimization)
    fx_graph = True

    # Save FX graph after transformations
    fx_graph_transformed = True

    # Save TorchInductor IR before fusion pass
    ir_pre_fusion = True

    # Save TorchInductor IR after fusion pass
    ir_post_fusion = True

    # Copy generated code to trace dir
    output_code = True

    # Diagram showing post-fusion graph. INDUCTOR_POST_FUSION_SVG is the
    # legacy spelling for SVG output; INDUCTOR_POST_FUSION_GRAPH enables the
    # same dump for any graph_diagram_format.
    graph_diagram = (
        os.environ.get("INDUCTOR_POST_FUSION_SVG", "0") == "1"
        or os.environ.get("INDUCTOR_POST_FUSION_GRAPH", "0") == "1"
    )

    # Output format for post-fusion graph_diagram dumps.  Defaults to svg when
    # the legacy INDUCTOR_POST_FUSION_SVG flag is used; otherwise defaults to
    # the shared torch.compile graph format. Set to "dot" to dump raw DOT text
    # without invoking Graphviz layout.
    graph_diagram_format = _get_debug_graph_format(
        "INDUCTOR_POST_FUSION_GRAPH_FORMAT",
        "INDUCTOR_POST_FUSION_SVG",
    )

    # Diagram showing FX with fusion. INDUCTOR_ORIG_FX_SVG is the legacy
    # spelling for SVG output; INDUCTOR_ORIG_FX_GRAPH enables the same dump for
    # any orig_fx_graph_diagram_format.
    draw_orig_fx_graph = (
        os.environ.get("INDUCTOR_ORIG_FX_SVG", "0") == "1"
        or os.environ.get("INDUCTOR_ORIG_FX_GRAPH", "0") == "1"
    )

    # Output format for original FX graph dumps.  Defaults to svg when the
    # legacy INDUCTOR_ORIG_FX_SVG flag is used; otherwise defaults to the
    # shared torch.compile graph format. Set to "dot" to dump raw DOT text
    # without invoking Graphviz layout.
    orig_fx_graph_diagram_format = _get_debug_graph_format(
        "INDUCTOR_ORIG_FX_GRAPH_FORMAT",
        "INDUCTOR_ORIG_FX_SVG",
    )

    # We draw our fx graphs with the "record" shape attribute by default.
    # Sometimes, when the graph is very complex, we may hit dot errors like below:
    #   "flat edge between adjacent nodes one of which has a record shape -
    #    replace records with HTML-like labels"
    # and thus fail to generate a graph. So, let's give the user an option
    # to specify the shape attribute for the dot graph. For example, passing
    # INDUCTOR_DOT_GRAPH_SHAPE_SVG = "none" would let us generate HTML-like labels
    # to workaround the above failure.
    dot_graph_shape = os.environ.get("INDUCTOR_DOT_GRAPH_SHAPE_SVG", None)

    # If not None, this is the URL that saves the SVG files of the input/output
    # graph of each pass that changed the graph
    # The nodes that are being transformed in each pass will be colored in yellow
    # URL only supports local directory for now
    log_url_for_graph_xform = os.environ.get("INDUCTOR_LOG_URL_FOR_GRAPH_XFORM", None)

    # Store cProfile (see snakeviz to view)
    compile_profile = False

    # Upload the .tar.gz file
    # Needs to be overridden based on specific environment needs
    upload_tar: Callable[[str], None] | None = None

    log_autotuning_results = os.environ.get("LOG_AUTOTUNE_RESULTS", "0") == "1"

    # Add Inductor kernel stack traces back into exported PyTorch profiler timelines.
    provenance_tracking_to_timeline = (
        os.environ.get("TORCH_COMPILE_DEBUG_EXTEND", "0") == "1"
    )

    # Emit a profiler event "inductor_provenance:<kernel>:<debug_handle>" at each
    # kernel launch with a provenance debug handle (needs provenance tracking), so
    # profiler traces can be joined to the provenance artifacts. Per wrapper:
    # - Python wrapper: a zero-length event just before the launch.
    # - AOTInductor: a record held open until the next call site, so a launch's
    #   External id names its call site or a record nested in it. Costs a
    #   RecordFunction per call site even with no profiler attached; CUDA graph
    #   replays emit none.
    # - JIT cpp_wrapper (non-AOT) and the constant-folding graph: nothing.
    provenance_profiler_markers = (
        os.environ.get("TORCHINDUCTOR_PROVENANCE_PROFILER_MARKERS", "0") == "1"
    )

    # Maximum number of trace events to process in profiler timeline post-processing.
    # If the trace exceeds this limit, provenance tracking will be skipped to avoid OOM.
    # Set to 0 to disable this protection.
    provenance_tracking_max_events: int = int(
        os.environ.get("TORCH_COMPILE_DEBUG_MAX_EVENTS", "500000")
    )

    # Save mapping info from inductor generated kernel to post_grad/pre_grad fx nodes
    # Levels:
    #   0 - disabled (default)
    #   1 - normal
    #   2 - basic
    # Backward compatibility:
    #   If TORCH_COMPILE_DEBUG=1, level is set to at least 1.
    #   If INDUCTOR_PROVENANCE is set, use its integer value.
    provenance_tracking_level: int = int(
        os.environ.get(
            "INDUCTOR_PROVENANCE", os.environ.get("TORCH_COMPILE_DEBUG", "0")
        )
    )


def effective_provenance_tracking_level() -> int:
    if trace.provenance_tracking_to_timeline:
        return max(trace.provenance_tracking_level, 1)
    return trace.provenance_tracking_level


_save_config_ignore: list[str] = [
    # workaround: "Can't pickle <function ...>"
    "trace.upload_tar",
    "joint_custom_pre_pass",
    "joint_custom_post_pass",
    "pre_grad_custom_pass",
    "aot_inductor.repro_level",
    "aot_inductor.dump_aoti_minifier",
    "post_grad_custom_pre_pass",
    "post_grad_custom_post_pass",
    "_fuse_ddp_communication_passes",
    "_pre_fusion_custom_pass",
    # CUDAGraphPolicy objects are not picklable and only affect
    # post_compile wrapping, not compiled code itself.
    "cudagraph_policy",
]

_cache_config_ignore_prefix: list[str] = [
    # trace functions are not relevant to config caching
    "trace",
    # uses absolute path
    "cutlass.cutlass_dir",
    # not relevant
    "worker_start_method",
    "compile_threads",
    # only controls how often the sidecar watchdog reports a still-running job;
    # it has no effect on compiled output, so including it would change the
    # config hash and needlessly invalidate every cache entry
    "compile_worker_watchdog_interval_seconds",
    "compile_worker_mode",
    # see CustomGraphPass; these are handled specially
    "post_grad_custom_post_pass",
    "post_grad_custom_pre_pass",
    "joint_custom_pre_pass",
    "joint_custom_post_pass",
    "pre_grad_custom_pass",
    "_fuse_ddp_communication_passes",
    "_pre_fusion_custom_pass",
    # CUDAGraphPolicy only affects post_compile, not compiled output
    "cudagraph_policy",
    # tests assume that changes here don't invalidate cache
    "force_disable_cudagraph_TESTING_ONLY",
    # timing affects cache structure, not cache content
    "pre_grad_pass_timing",
    # cache related options are not relevant to cache results
    "fx_graph_cache",
    "fx_graph_remote_cache",
    "autotune_local_cache",
    "autotune_remote_cache",
    "bundled_autotune_remote_cache",
]


def _serialize_inductor_choices(config: dict[str, Any]) -> None:
    from .choices import inductor_choices_cache_key

    if "inductor_choices_class" in config:
        config["inductor_choices_class"] = inductor_choices_cache_key(
            config["inductor_choices_class"]
        )


_cache_config_serializer = _serialize_inductor_choices

# External callable for matmul tuning candidates
external_matmul: list[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = []

write_are_deterministic_algorithms_enabled = (
    os.getenv("TORCHINDUCTOR_WRITE_ARE_DETERMINISTIC_ALGORITHMS_ENABLED", "1") == "1"
)


class lookup_table:
    # Lookup table for template config overrides
    table: dict[str, list[dict[str, Any]]] | None = None

    # Enable template src_hash checking in lookup table to prevent using stale configs.
    # If True, configs with 'template_hash' field will be compared against the template's
    # src_hash at runtime and filtered out if they don't match. If False, no
    # hash checking is performed.
    check_src_hash: bool = True


class test_configs:
    force_extern_kernel_in_multi_template: bool = False

    # Raise on reads of an unfrozen FlexibleLayout's strides; see
    # Note [FlexibleLayout strides] in ir.py. Off in production; inductor tests opt in
    # via torch/_inductor/test_case.py.
    strict_flexible_layout_strides = (
        os.environ.get("TORCHINDUCTOR_STRICT_FLEXIBLE_LAYOUT_STRIDES", "0") == "1"
    )

    # Force custom op autotuning choice selection:
    # - None: normal autotuning (default)
    # - True: force decomposition to win
    # - False: force fallback to win
    force_custom_op_decomposition: bool | None = None

    # Force custom op autotuning to prevent grouping ranges by implementation.
    # When True, each range is treated as a separate impl group, forcing torch.cond dispatch.
    force_no_impl_grouping: bool = False

    max_mm_configs: int | None = None
    max_flex_configs: int | None = None

    runtime_triton_dtype_assert = False
    runtime_triton_shape_assert = False
    static_cpp_dtype_assert = False

    # Raise when a scheduler node's load/store index is not affine in the loop
    # variables (contains ModularIndexing, FloorDiv, Min/Max/Abs/Where or a
    # product of loop variables). Used together with avoid_modular_indexing to
    # find the places that still generate such indexing.
    raise_on_modular_indexing = (
        os.environ.get("TORCHINDUCTOR_RAISE_ON_MODULAR_INDEXING") == "1"
    )

    # regex to control the set of considered autotuning
    # choices (aka configs) by name and / or description
    # Can be set via TORCHINDUCTOR_AUTOTUNE_CHOICE_NAME_REGEX and
    # TORCHINDUCTOR_AUTOTUNE_CHOICE_DESC_REGEX environment variables

    autotune_choice_name_regex: str | None = os.environ.get(
        "TORCHINDUCTOR_AUTOTUNE_CHOICE_NAME_REGEX"
    )
    autotune_choice_desc_regex: str | None = os.environ.get(
        "TORCHINDUCTOR_AUTOTUNE_CHOICE_DESC_REGEX"
    )

    graphsafe_rng_func_ignores_fallback_random = False

    track_memory_lifecycle: Literal["assert", "log"] | None = None

    # If set to True, AOTI-generated CMakelists.txt will still use libtorch
    # for unit testing
    use_libtorch = False

    # Assume bucketing reduces latency (mostly for testing)
    assume_bucketing_reduces_latency: bool = True

    # A test config to ease the test for perf of reduction config filtering
    force_filter_reduction_configs = (
        os.getenv("TORCHINDUCTOR_FORCE_FILTER_REDUCTION_CONFIGS") == "1"
    )

    # a testing config to distort benchmarking result
    # - empty string to disable
    # - "inverse" to inverse the numbers
    # - "random" return a random value
    distort_benchmarking_result = os.getenv(
        "TORCHINDUCTOR_DISTORT_BENCHMARKING_RESULT", ""
    )

    bisect_pre_grad_graph = False
    bisect_keep_custom_backend_for_inductor = False


if TYPE_CHECKING:
    from torch.utils._config_typing import *  # noqa: F403


class eager_numerics:
    # x / y in Triton is lowered to div.full which is approx
    # PyTorch eager uses the equivalent of Triton's div_rn, which can
    # come at a performance penalty
    division_rounding: bool = (
        os.environ.get("TORCHINDUCTOR_EMULATE_DIVISION_ROUNDING", "0") == "1"
    )

    disable_ftz: bool = False

    # Use the CUDA toolkit's libdevice instead of Triton's bundled version.
    # Triton bundles its own libdevice.10.bc which may use different polynomial
    # approximations than the installed CUDA toolkit, causing ~1 ULP differences
    # in transcendental functions such as pow and erf.  The erf difference is
    # particularly visible in explicit GELU kernels
    # (0.5 * x * (1 + erf(x * sqrt(0.5)))) where a 1 ULP change in erf output
    # can flip the result of a subsequent ceil(log2(...)) and produce a
    # different uint8 encoded value (see gh-178045).
    # This can be enabled directly; Inductor also enables it while
    # emulate_precision_casts is active.
    use_pytorch_libdevice: bool = False


# Mode to emulate PyTorch eager numerics when doing lower precision compute
# (fp16, bf16).  PyTorch eager computes bf16/fp16 by upcasting inputs to fp32
# and downcasting after.  When two low precision operators are fused together,
# Inductor will elide the downcast-upcast pairs (effectively a precision
# truncation) that would occur between these two operators.  Typically,
# Inductor's behavior should be closer to fp64 ref numerics.  However, with
# this knob you can ensure the downcast-upcast are preserved so that you can
# emulate the eager numerics.
emulate_precision_casts: bool = (
    os.environ.get("TORCHINDUCTOR_EMULATE_PRECISION_CASTS", "0") == "1"
)


# Targeted variant of emulate_precision_casts for saved low-precision outputs.
# When a low-precision pointwise result is saved for backward and also used by
# later forward math, this inserts a downcast-upcast at the saved value so
# forward and backward consume the same precision.  It also gates the
# downcast-upcast that lowerings emit when they split one user-visible
# low-precision op into several nodes (e.g. peeling the bias off a
# convolution), so a fused consumer sees the op's declared output precision
# whether or not the output is saved.
emulate_precision_casts_on_saved_tensors: bool = (
    os.environ.get("TORCHINDUCTOR_EMULATE_PRECISION_CASTS_ON_SAVED_TENSORS", "1") == "1"
)

# adds patch, save_config, etc
install_config_module(sys.modules[__name__])
