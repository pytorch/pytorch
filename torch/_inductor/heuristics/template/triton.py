from __future__ import annotations

import dataclasses
import importlib.metadata
import itertools
import logging
import math
import os
import sys
from functools import cache, partial
from threading import Lock
from typing import Any, cast, TYPE_CHECKING

import sympy

import torch
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import counters
from torch._inductor.heuristics.registry import register_template_heuristic
from torch._vendor.packaging.version import InvalidVersion, Version
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import CeilDiv, Mod
from torch.utils._sympy.numbers import int_oo
from torch.utils._triton import has_triton_stable_tma_api

from ... import config
from ...autows_utils import has_two_ctas, meta_ws_enabled
from ...kernel.bmm import (
    bmm_template,
    xpu_non_persistent_bmm_template,
    xpu_persistent_bmm_template,
)
from ...kernel.mm import (
    blackwell_ws_persistent_tma_mm_template,
    mm_template,
    persistent_mm_template,
    persistent_tdm_mm_template,
    persistent_tma_mm_template,
    scaled_mm_device_tma_epilogue_scaling_template,
    scaled_mm_device_tma_main_loop_scaling_template,
    xpu_non_persistent_mm_template,
    xpu_persistent_mm_template,
)
from ...kernel.mm_grouped import (
    triton_grouped_mm_template,
    triton_scaled_grouped_mm_template,
)
from ...kernel.mm_plus_mm import mm_plus_mm_template
from ...kernel_inputs import GroupedMMKernelInputs, KernelInputs, MMKernelInputs
from ...runtime.hints import DeviceProperties
from ...runtime.runtime_utils import next_power_of_2
from ...runtime.triton_compat import tl
from ...utils import (
    _commit_xpu_descriptor_conditions,
    _descriptor_max_offset,
    _descriptor_shape_fits_in_int32,
    _rocm_version_tuple,
    _TDM_DIRECT_PATH_RELATIVE_POLICY_BYTES,
    _TDM_MIN_INNERMOST_REQUEST_BYTES,
    _tma_descriptor_max_offset_fits_in_int32,
    _xpu_descriptor_store_conditions,
    clear_on_fresh_cache,
    commit_tdm_operand_layout,
    get_backend_num_stages,
    get_default_kpack,
    get_gpu_shared_memory,
    get_num_sms,
    get_tma_workspace_arg,
    has_free_symbols,
    has_strict_constraint,
    is_gfx1250_arch,
    kpack_supported,
    mfma_kdim,
    mfma_supported,
    rocm_gfx_arch,
    tdm_descriptor_row_major,
    TMA_ALIGNMENT,
    TMA_DESCRIPTOR_SIZE,
    tma_inner_dim,
    triton_type,
    use_triton_xpu_bmm_template,
    use_triton_xpu_template,
    using_b200,
    using_rocm_rdna3,
    xpu_descriptor_store_compatible,
)
from ...virtualized import V
from .gemm import GemmMaxAutotuneTemplateConfigHeuristics
from .params import DictKernelTemplateParams
from .triton_addmm import AddMMConfigMixin


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from triton import Config as TritonConfig

    from ...ir import IRNode, Layout
    from ...utils import _IntLike
    from .params import KernelTemplateParams

else:
    from torch._inductor.runtime.triton_compat import Config as TritonConfig
log = logging.getLogger(__name__)


USE_META_WS = meta_ws_enabled()


def _use_template_autows() -> bool:
    """Whether to expand the Blackwell GEMM search space with Meta Triton autoWS
    configs: opt-in flag plus an enabled meta-WS Triton build."""
    return config.triton.enable_template_autows and USE_META_WS


# Check if running on ROCm
IS_ROCM = torch.version.hip is not None


def _origami_enabled() -> bool:
    """Check if Origami template config selection is enabled."""
    return config.rocm.origami


def _origami_package_supported(
    rocm_version: tuple[int, int], package_version: str
) -> bool:
    """On ROCm >= 10.0, rocm-origami < 0.0.3 lacks the API used here."""
    if rocm_version < (10, 0):
        return True
    try:
        return Version(package_version) >= Version("0.0.3")
    except InvalidVersion:
        return False


# AttributeError: the _origami_* wrappers below read private rocm-origami attributes.
_ORIGAMI_ERRORS = (ValueError, TypeError, RuntimeError, AttributeError)


def _log_origami_fallback(err: Exception) -> None:
    """Warn once per error type; the error text is logged at debug."""
    torch._logging.warning_once(
        log,
        "Origami could not select configs (%s); using the regular config "
        "generator. Run with TORCH_LOGS=+inductor for details.",
        type(err).__name__,
    )
    log.debug("Origami selection error: %s", err)


def _origami_config_key(cfg: BaseConfig) -> tuple[int, int, int, int]:
    """Tile dims plus Origami's occupancy (waves_per_eu); _filter_configs may
    change num_stages/num_warps but not these. Configs without the attribute
    (only reachable defensively) key at 0."""
    return (cfg.block_m, cfg.block_n, cfg.block_k, int(getattr(cfg, "waves_per_eu", 0)))


def _tdm_descriptor_orientation(kwargs: dict[str, Any]) -> tuple[bool, bool]:
    """Read the operand orientations a TDM heuristic must have injected.

    Fails closed rather than defaulting to row-major: which tile extent is
    contiguous depends on the orientation, so a wrong default would silently
    filter against the wrong axis and admit misaligned blocks.
    """
    missing = [
        key for key in ("tdm_a_row_major", "tdm_b_row_major") if key not in kwargs
    ]
    if missing:
        raise AssertionError(
            f"TDM config filtering requires {', '.join(missing)}; they are "
            "injected by the TDM template heuristics and must not be defaulted"
        )
    return kwargs["tdm_a_row_major"], kwargs["tdm_b_row_major"]


def _tdm_block_legal(block: int, dtype_size: int) -> bool:
    """Rule 1: the innermost request must hold >= 16 bytes.

    Kept independent of rule 3, which currently implies it but is provisional.
    """
    return int(block) * dtype_size >= _TDM_MIN_INNERMOST_REQUEST_BYTES


def _tdm_block_direct_path(block: int, dtype_size: int) -> bool:
    """Rule 3: relative 128-byte contiguous block width."""
    return (int(block) * dtype_size) % _TDM_DIRECT_PATH_RELATIVE_POLICY_BYTES == 0


def _tdm_block_aligned(block: int, dtype_size: int) -> bool:
    """Whether a tile's contiguous extent is both legal and selected."""
    if dtype_size <= 0:
        raise AssertionError(
            f"TDM config filtering requires a positive dtype_size, got {dtype_size}"
        )
    return _tdm_block_legal(block, dtype_size) and _tdm_block_direct_path(
        block, dtype_size
    )


def _tdm_descriptor_blocks_aligned(
    block_m: int,
    block_n: int,
    block_k: int,
    dtype_size: int,
    *,
    a_row_major: bool,
    b_row_major: bool,
    block_ok: Callable[[int, int], bool] = _tdm_block_aligned,
) -> bool:
    a_contiguous_block = block_k if a_row_major else block_m
    b_contiguous_block = block_n if b_row_major else block_k
    return block_ok(a_contiguous_block, dtype_size) and block_ok(
        b_contiguous_block, dtype_size
    )


def _tdm_descriptor_block_fits_k(k: Any, block_k: int) -> bool:
    """Whether a ``BLOCK_K``-wide descriptor block fits inside the K extent.

    A descriptor load bound-checks against ``shape`` and zero-fills, so a block
    wider than K is correct but mostly padding, and cannot win autotuning; this
    only trims such blocks from the pool. A last block overhanging K
    (``K % BLOCK_K != 0``) is the same bound-checked load and is kept.

    Only blocks provably wider than K are dropped, so a symbolic K keeps the full pool.
    """
    return not V.graph.sizevars.statically_known_lt(k, block_k)


def _filter_tdm_descriptor_block_configs(
    configs: list[BaseConfig],
    dtype_size: int,
    *,
    a_row_major: bool,
    b_row_major: bool,
) -> list[BaseConfig]:
    return [
        config
        for config in configs
        if _tdm_descriptor_blocks_aligned(
            config.block_m,
            config.block_n,
            config.block_k,
            dtype_size,
            a_row_major=a_row_major,
            b_row_major=b_row_major,
        )
    ]


# rocm-origami pip pkg is only available on ROCm builds. The import itself is
# deferred to first use in _get_origami(), which runs only after the caller's
# max-autotune gates and its call-time _origami_enabled() check, so that
# max-autotune or the rocm.origami knob enabled later by config.patch /
# torch.compile(mode="max-autotune") still gets Origami, and processes that
# never autotune -- or run with the knob off -- never import it.


def _load_origami() -> Any:
    """Import rocm-origami; return None if missing, broken or incompatible."""
    try:
        import origami as origami_module  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        log.info(
            "rocm-origami not installed; ROCm Origami config selection disabled. "
            "Install via pip install rocm-origami to enable."
        )
        return None
    except Exception as err:
        # Installed but broken: an undefined symbol or missing dependency in
        # the native extension surfaces as an ImportError at dlopen time, so
        # only ModuleNotFoundError above means "not installed". Cache the
        # failure instead of failing (and retrying) every max-autotune compile.
        log.warning(
            "rocm-origami failed to import (%s: %s); Origami disabled.",
            type(err).__name__,
            err,
        )
        return None
    try:
        origami_version = importlib.metadata.version("rocm-origami")
    except Exception:
        # Missing or malformed metadata: skip the version check.
        origami_version = None
    rocm_version = _rocm_version_tuple()
    if origami_version is not None and not _origami_package_supported(
        rocm_version, origami_version
    ):
        log.warning(
            "rocm-origami %s is not compatible with ROCm %d.%d; upgrade to "
            "rocm-origami>=0.0.3 or set TORCHINDUCTOR_ORIGAMI=0. Origami disabled.",
            origami_version,
            *rocm_version,
        )
        return None
    return origami_module


@cache
def _get_origami() -> Any:
    """Return the rocm-origami module, or None on non-ROCm builds or if the
    package is missing, broken or incompatible. Imports at most once per
    process. This does NOT read config.rocm.origami: every call site checks
    _origami_enabled() at call time first. Tests may mock.patch this getter or
    call _get_origami.cache_clear()."""
    if not IS_ROCM:
        return None
    return _load_origami()


@cache
def _log_origami_exhaustive_notice() -> None:
    """Notice that EXHAUSTIVE bypasses Origami; the @cache guard keeps it to
    one line per process. Info level, and gated by the caller on IS_ROCM and
    the config knob only: the notice never triggers the lazy import itself, so
    a process without a usable rocm-origami still gets the one-line message
    without paying for the import, and non-ROCm builds -- which cannot have
    Origami at all -- never see the message."""
    log.info(
        "Origami is enabled in config but not used: search space is set to "
        "EXHAUSTIVE. Origami only operates with the DEFAULT search space and "
        "when the rocm-origami package is installed and compatible. "
        'Set max_autotune_gemm_search_space="DEFAULT" to enable origami optimization, '
        "or silence this message with TORCHINDUCTOR_ORIGAMI=0 or "
        'config.patch({"rocm.origami": False}).'
    )


# TODO(rocm-origami): replace these wrappers with public accessors when the
# rocm-origami package exposes them. Centralizing the private-attribute access
# here keeps the noqa suppressions localized and makes the migration a one-line
# change per helper instead of ~10 scattered call sites.
def _origami_problem(selector):  # type: ignore[no-untyped-def]
    return selector._problem


def _origami_hardware(selector):  # type: ignore[no-untyped-def]
    return selector._hardware


def _origami_configs(selector):  # type: ignore[no-untyped-def]
    return selector._configs


@dataclasses.dataclass(frozen=True)
class _OrigamiFlexTarget:
    """Origami FlexAttention selection parameters measured on one gfx target."""

    # Shortest Q and KV length for each supported head dim.
    min_sequence_length: Mapping[int, int]
    # Smallest B * Hq; fewer batch-heads underfill the GPU.
    min_batch_heads: int
    # Tiles kept from Origami's separate QK and PV rankings.
    qk_topk: int
    pv_topk: int
    # Variants of each selected tile kept from the exhaustive space.
    num_stages: int
    mha_num_warps: tuple[int, ...]
    gqa_num_warps: tuple[int, ...]


# Only these targets use Origami for FlexAttention, each with its own measured
# values; every other target keeps the stock pool.
_ORIGAMI_FLEX_TARGETS: dict[str, _OrigamiFlexTarget] = {
    "gfx950": _OrigamiFlexTarget(
        # At 512 tokens the selected pool lost 5-13% to exhaustive tuning. At
        # 1024, D128 ran ~3% slower than stock and D256 gained nothing.
        min_sequence_length={32: 1024, 64: 1024, 128: 2048, 256: 2048},
        # Below 16, the selected pool missed the best tile or lost 6-52%.
        min_batch_heads=16,
        # PV top-2 kept the best tile in all 17 exhaustive sweeps. QK top-1
        # covers shapes where the rankings disagree; in those sweeps it was
        # already in PV's top 2.
        qk_topk=1,
        pv_topk=2,
        num_stages=2,
        mha_num_warps=(4,),
        gqa_num_warps=(2, 4),
    ),
}


def _origami_flex_problem(
    origami_module: Any,
    m: int,
    n: int,
    k: int,
    *,
    batch: int,
    dtype: Any,
    a_transpose: Any,
    b_transpose: Any,
) -> Any:
    problem = origami_module.problem_t()
    problem.size = origami_module.dim3_t(m, n, k)
    problem.batch = batch
    problem.a_transpose = a_transpose
    problem.b_transpose = b_transpose
    problem.a_dtype = dtype
    problem.b_dtype = dtype
    problem.c_dtype = dtype
    problem.d_dtype = dtype
    problem.mi_dtype = dtype
    return problem


def _origami_flex_config(
    origami_module: Any,
    hardware: Any,
    dtype: Any,
    block_m: int,
    block_n: int,
    block_k: int,
) -> Any:
    cfg = origami_module.config_t()
    cfg.mt = origami_module.dim3_t(block_m, block_n, block_k)
    cfg.mi = hardware.get_recommended_matrix_instruction(dtype)
    # Mirrors the retained variants' waves_per_eu=0; Origami's latency model
    # evaluates occupancy below 1 as 1.
    cfg.occupancy = 0
    return cfg


@clear_on_fresh_cache
@cache
def _origami_flex_attention_tiles(
    batch_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    head_dim_rounded: int,
    dtype: torch.dtype,
    device_index: int,
    candidate_tiles: tuple[tuple[int, int], ...],
    qk_topk: int,
    pv_topk: int,
) -> tuple[tuple[int, int], ...]:
    """Select FlexAttention tiles from Origami's two standalone GEMM rankings.

    FlexAttention does not materialize QK/P, so adding standalone GEMM latencies
    would pretend both intermediates went through HBM. Keep the union of each
    sub-GEMM's best tiles instead, then let measured autotuning choose among their
    backend variants.
    """
    origami_module = _get_origami()
    if origami_module is None:
        return ()

    dtype_name = {
        torch.float16: "f16",
        torch.bfloat16: "bf16",
    }.get(dtype)
    if dtype_name is None:
        return ()

    origami_dtype = origami_module.string_to_datatype(dtype_name)
    hardware = origami_module.get_hardware_for_device(device_index)
    qk_problem = _origami_flex_problem(
        origami_module,
        seq_len_q,
        seq_len_kv,
        head_dim,
        batch=batch_heads,
        dtype=origami_dtype,
        a_transpose=origami_module.transpose_t.N,
        b_transpose=origami_module.transpose_t.T,
    )
    pv_problem = _origami_flex_problem(
        origami_module,
        seq_len_q,
        head_dim,
        seq_len_kv,
        batch=batch_heads,
        dtype=origami_dtype,
        a_transpose=origami_module.transpose_t.N,
        b_transpose=origami_module.transpose_t.N,
    )

    # Only tiles both sub-GEMMs can run are ranked. Origami reports a config it
    # rejects as the largest double; the comparison also drops inf and NaN.
    qk_scores: dict[tuple[int, int], float] = {}
    pv_scores: dict[tuple[int, int], float] = {}
    for block_m, block_n in candidate_tiles:
        qk_config = _origami_flex_config(
            origami_module,
            hardware,
            origami_dtype,
            block_m,
            block_n,
            head_dim_rounded,
        )
        pv_config = _origami_flex_config(
            origami_module,
            hardware,
            origami_dtype,
            block_m,
            head_dim_rounded,
            block_n,
        )
        qk_latency = origami_module.compute_total_latency(
            qk_problem, hardware, qk_config, hardware.N_CU
        )
        pv_latency = origami_module.compute_total_latency(
            pv_problem, hardware, pv_config, hardware.N_CU
        )
        if qk_latency < sys.float_info.max and pv_latency < sys.float_info.max:
            qk_scores[block_m, block_n] = qk_latency
            pv_scores[block_m, block_n] = pv_latency

    if not qk_scores:
        return ()
    qk_ranked = sorted(qk_scores, key=lambda tile: (qk_scores[tile], tile))
    pv_ranked = sorted(pv_scores, key=lambda tile: (pv_scores[tile], tile))
    selected = []
    for tile in (*qk_ranked[:qk_topk], *pv_ranked[:pv_topk]):
        if tile not in selected:
            selected.append(tile)
    return tuple(selected)


# Gemm Configs
@dataclasses.dataclass
class BaseConfig:
    """
    Base Gemm configuration used for most backends (CPU, CUDA)
    """

    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    num_warps: int
    hint_override: int | None = dataclasses.field(kw_only=True, default=None)


@dataclasses.dataclass
class GemmConfig(BaseConfig):
    """
    Gemm configuration used for most backends (CPU, CUDA)
    """

    group_m: int = dataclasses.field(kw_only=True, default=8)


ConvConfig = BaseConfig


@dataclasses.dataclass
class XPUGemmConfig(GemmConfig):
    """Gemm configuration for the XPU descriptor templates."""

    # K-slices per output tile, reduced in-kernel through a workspace; 1 = off.
    split_k: int = dataclasses.field(kw_only=True, default=1)


@dataclasses.dataclass
class DepthwiseConvConfig:
    """
    Configuration for depthwise conv1d Triton template.
    Uses BLOCK_N x BLOCK_L x BLOCK_C tiling (channels-last NLC layout).
    Matches the hand-written NLC kernel from depthwise_conv1d_benchmark.py.
    """

    block_n: int
    block_l: int
    block_c: int
    num_stages: int
    num_warps: int


@dataclasses.dataclass
class BlackwellGPUGemmConfig(GemmConfig):
    """
    Gemm configuration used for templates with features explicitly
    targeting Nvidia Blackwell GPUs
    """

    # epilogue_subtile must be a power of 2 (1 means no subtiling)
    epilogue_subtile: int = dataclasses.field(kw_only=True, default=1)
    warp_specialize: bool = dataclasses.field(kw_only=True, default=True)
    flatten: bool = dataclasses.field(kw_only=True, default=True)
    # Meta Triton autoWS knobs (meta-WS builds only)
    use_meta_ws: bool = dataclasses.field(kw_only=True, default=False)
    data_partition_factor: int = dataclasses.field(kw_only=True, default=1)
    separate_epilogue_store: bool = dataclasses.field(kw_only=True, default=False)
    two_ctas: bool = dataclasses.field(kw_only=True, default=False)


# FlexAttention Configs
@dataclasses.dataclass
class FlexConfig:
    """
    Base Config class for flex attention
    - FlexAttn forward and backward will use this. For flex decoding,
      please use FlexDecodingConfig.

    NOTE:
    For flex_attn bwd block_m and block_n are reused for block_m1, block_m2, block_n1, block_n2

    """

    block_m: int
    block_n: int
    num_stages: int
    num_warps: int


@dataclasses.dataclass
class FlexBwDConfig:
    """
    Base Config class for flex attention backward
    - FlexAttn backward will use this.

    Note: flex bwd configs

    Kernel Constraints:
      * BLOCK_N1 % BLOCK_M1 == 0
      * BLOCK_M2 % BLOCK_N2 == 0

    Pattern 1 - Symmetric Pairing (M, N, N, M):
    - Used in autotune configs
    - block_m1=M, block_n1=N, block_m2=N, block_n2=M
    - Only requires checking BLOCK_N % BLOCK_M == 0
    - Second constraint (BLOCK_M2 % BLOCK_N2) automatically satisfied

    Pattern 2 - Independent Parameters (M1, N1, M2, N2):
    - Used in exhaustive search for maximum flexibility
    - All four parameters can be set independently
    - Requires checking both constraints

    """

    block_m1: int
    block_n1: int
    block_m2: int
    block_n2: int
    num_stages: int
    num_warps: int


@dataclasses.dataclass
class FlexDecodeConfig:
    """
    Config class for flex decoding
    """

    block_n: int
    num_stages: int
    num_warps: int


# ROCm classes
@dataclasses.dataclass
class ROCmGemmConfig(GemmConfig):
    """
    ROCm subclass for GEMMs, with AMD backend specific tuneable kernargs
    """

    matrix_instr_nonkdim: int = 16
    waves_per_eu: int = 0
    kpack: int = 1


@dataclasses.dataclass
class ROCmConvConfig(ConvConfig):
    """
    ROCm subclass for Conv, with AMD backend specific tuneable kernargs
    """

    matrix_instr_nonkdim: int = 16
    waves_per_eu: int = 0
    kpack: int = 1


@dataclasses.dataclass
class ROCmFlexConfig(FlexConfig):
    """
    ROCm subclass for FlexAttn, with AMD backend specific tuneable kernargs
    """

    matrix_instr_nonkdim: int = 0
    waves_per_eu: int = 0
    kpack: int = 1


@dataclasses.dataclass
class ROCmFlexBwDConfig(FlexBwDConfig):
    """
    ROCm subclass for FlexAttn backward, with AMD backend specific tuneable kernargs
    """

    matrix_instr_nonkdim: int = 0
    waves_per_eu: int = 0
    kpack: int = 1


@dataclasses.dataclass
class ROCmFlexDecodeConfig(FlexDecodeConfig):
    """
    ROCm subclass for FlexDecode, with AMD backend specific tuneable kernargs
    """

    matrix_instr_nonkdim: int = 0
    waves_per_eu: int = 0
    kpack: int = 1


@dataclasses.dataclass(frozen=True)
class FlexAttentionConfigContext:
    """Shape and layout facts needed to refine a forward config list.

    ``dtype`` is the query's; ``key_dtype`` and ``value_dtype`` may differ.
    """

    batch_size: int | sympy.Expr
    kv_batch_size: int | sympy.Expr
    num_heads: int | sympy.Expr
    num_kv_heads: int | sympy.Expr
    seq_len_q: int | sympy.Expr
    seq_len_kv: int | sympy.Expr
    qk_head_dim: int | sympy.Expr
    v_head_dim: int | sympy.Expr
    qk_head_dim_rounded: int
    v_head_dim_rounded: int
    dtype: torch.dtype
    key_dtype: torch.dtype
    value_dtype: torch.dtype
    device: torch.device
    inputs_contiguous: bool
    is_noop_block_mask: bool
    score_mod_reads_buffers: bool
    kernel_options: Mapping[str, Any] = dataclasses.field(hash=False)


class BaseHeuristicSingleton(type):
    """
    Thread-safe implementation of singleton to be used in the config heuristic subclasses
    to ensure heavy __init__ calls are not repeatedly run
    """

    _instances: dict[type[Any], Any] = {}
    _lock: Lock = Lock()

    def __call__(
        cls: BaseHeuristicSingleton, *args: Any, **kwargs: Any
    ) -> BaseConfigHeuristic:
        with cls._lock:
            if cls not in cls._instances:
                instance = super().__call__()
                cls._instances[cls] = instance
            return cls._instances[cls]


class BaseConfigHeuristic(metaclass=BaseHeuristicSingleton):
    """
    Base class for mm_configs, device specific triton kernels config inherit from here
    """

    def __init__(self) -> None:
        # Whether the heuristic is used for int8. Use this when the heuristic is int8 exclusive
        # but prefer the preprocess_mm_configs argument when it's used for both
        self.has_int8_tensor: bool = False
        # Whether descriptor-specific TDM config filtering is active.
        self.uses_tdm_configs: bool = False
        # Whether to scale configs at all
        # TODO(coconutruben): remove this once mm_plus_mm and tests support scaling
        self.should_scale_configs: bool = True
        # List of dictionaries to store the kernel configs. Configs that evaluate to true
        # will be utilised on the target platform. The configs are as follows:
        # (BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps)
        self.mm_configs: list[BaseConfig] = [
            GemmConfig(32, 32, 16, 1, 2),
            GemmConfig(32, 32, 128, 2, 4),
            GemmConfig(32, 64, 32, 5, 8),
            GemmConfig(64, 32, 32, 5, 8),
            GemmConfig(64, 32, 128, 5, 4),
            GemmConfig(64, 64, 16, 2, 4),
            GemmConfig(64, 64, 32, 2, 4),
            GemmConfig(64, 64, 64, 3, 8),
            GemmConfig(64, 64, 128, 5, 4),
            GemmConfig(64, 128, 32, 3, 4),
            GemmConfig(64, 128, 32, 4, 8),
            GemmConfig(64, 128, 64, 3, 4),
            GemmConfig(64, 128, 128, 4, 4),
            GemmConfig(128, 64, 32, 3, 4),
            GemmConfig(128, 64, 32, 4, 8),
            GemmConfig(128, 128, 32, 2, 8),
            GemmConfig(128, 128, 32, 3, 4),
            GemmConfig(128, 128, 64, 3, 4),
            GemmConfig(128, 128, 64, 5, 8),
            GemmConfig(128, 128, 128, 4, 8),
            # 128x256x64 NS=4: larger N-tile that wins on Hopper-class matmul
            GemmConfig(128, 256, 64, 4, 8),
        ]

        # Exhaustive search for mm configs
        self.exhaustive_configs: list[BaseConfig] = [
            GemmConfig(
                BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps, group_m=group_m
            )
            for BLOCK_M, BLOCK_N, BLOCK_K in itertools.product(
                [16, 32, 64, 128, 256], repeat=3
            )
            for num_stages in [1, 2, 3, 4, 5]
            for num_warps in [2, 4, 8]
            for group_m in [8]
        ]

        # these are only used in tuned_mm when AutoHeuristic is enabled
        # the idea is that when AutoHeuristic collects data to learn a heuristic, more configs are autotuned
        # when the learned heuristic is used, the learned heuristic reduces the number of configs down to 10
        # which saves compilation time (since less configs are autotuned) and potentially increase performance
        # because the learned heuristic might predict a config that is not part mm_configs
        self.extra_mm_configs: list[BaseConfig] = [
            GemmConfig(16, 32, 16, 3, 2),
            GemmConfig(16, 32, 32, 4, 2),
            GemmConfig(16, 32, 32, 5, 2),
            GemmConfig(64, 64, 128, 3, 4),
            GemmConfig(128, 64, 32, 2, 2),
            GemmConfig(128, 64, 64, 3, 8),
            GemmConfig(128, 64, 128, 4, 8),
            GemmConfig(128, 128, 32, 4, 4),
            GemmConfig(128, 128, 64, 3, 8),
            GemmConfig(128, 128, 64, 5, 4),
        ]

        self.int8_mm_configs: list[BaseConfig] = [
            GemmConfig(64, 64, 32, 2, 4),
            GemmConfig(64, 128, 32, 3, 4),
            GemmConfig(128, 64, 32, 3, 4),
            GemmConfig(64, 128, 32, 4, 8),
            GemmConfig(128, 64, 32, 4, 8),
            GemmConfig(64, 32, 32, 5, 8),
            GemmConfig(32, 64, 32, 5, 8),
            GemmConfig(128, 128, 32, 2, 8),
            GemmConfig(64, 64, 64, 3, 8),
            GemmConfig(128, 256, 128, 3, 8),
            GemmConfig(256, 128, 128, 3, 8),
        ]

        self.persistent_mm_configs: list[BaseConfig] = [
            GemmConfig(128, 256, 64, 3, 8),
            GemmConfig(128, 128, 64, 3, 8),
            GemmConfig(128, 128, 128, 3, 8),
            GemmConfig(128, 128, 128, 3, 4),
            GemmConfig(128, 128, 64, 4, 8),
            GemmConfig(128, 128, 64, 5, 8),
            GemmConfig(256, 128, 64, 4, 8),
            GemmConfig(128, 128, 64, 5, 4),
        ]

        self.blackwell_persistent_mm_configs: list[BaseConfig] = [
            BlackwellGPUGemmConfig(
                128,
                256,
                64,
                4,
                8,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                256,
                128,
                64,
                3,
                8,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                128,
                256,
                128,
                2,
                8,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                128,
                256,
                64,
                3,
                8,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                128,
                128,
                128,
                3,
                4,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                256,
                128,
                64,
                3,
                8,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                128,
                128,
                128,
                3,
                8,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            ),
            # Include no-subtiling. Always required for testing.
            BlackwellGPUGemmConfig(
                256,
                128,
                64,
                3,
                8,
                epilogue_subtile=1,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                128,
                128,
                128,
                3,
                8,
                epilogue_subtile=1,
                warp_specialize=True,
                flatten=True,
            ),
            # Include subtile=4. Always required for testing.
            BlackwellGPUGemmConfig(
                256,
                128,
                64,
                4,
                8,
                epilogue_subtile=4,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                128,
                128,
                128,
                4,
                8,
                epilogue_subtile=4,
                warp_specialize=True,
                flatten=True,
            ),
        ]

        self.blackwell_persistent_addmm_configs: list[BaseConfig] = [
            # Include each subtiling factor for testing.
            BlackwellGPUGemmConfig(
                256,
                128,
                64,
                2,
                4,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                256,
                128,
                64,
                2,
                4,
                epilogue_subtile=1,
                warp_specialize=True,
                flatten=True,
            ),
            BlackwellGPUGemmConfig(
                256,
                128,
                64,
                2,
                4,
                epilogue_subtile=4,
                warp_specialize=True,
                flatten=True,
            ),
        ]

        self.scaled_mm_configs: list[BaseConfig] = [
            GemmConfig(128, 256, 32, 3, 8),
            GemmConfig(256, 128, 32, 3, 8),
            GemmConfig(256, 64, 32, 4, 4),
            GemmConfig(64, 256, 32, 4, 4),
            GemmConfig(128, 128, 32, 4, 4),
            GemmConfig(128, 64, 32, 4, 4),
            GemmConfig(64, 128, 32, 4, 4),
            GemmConfig(128, 32, 32, 4, 4),
            GemmConfig(64, 32, 32, 5, 2),
            GemmConfig(256, 128, 128, 3, 8),
            GemmConfig(256, 64, 128, 4, 4),
            GemmConfig(64, 256, 128, 4, 4),
            GemmConfig(128, 128, 128, 4, 4),
            GemmConfig(128, 64, 64, 4, 4),
            GemmConfig(64, 128, 64, 4, 4),
            GemmConfig(128, 32, 64, 4, 4),
            GemmConfig(64, 32, 64, 5, 2),
            GemmConfig(16, 32, 32, 2, 2),
            GemmConfig(16, 64, 32, 2, 2),
            GemmConfig(16, 128, 32, 2, 4),
            GemmConfig(16, 256, 32, 2, 4),
            GemmConfig(16, 32, 64, 2, 2),
            GemmConfig(16, 64, 64, 2, 2),
            GemmConfig(16, 128, 64, 2, 4),
            GemmConfig(16, 256, 64, 2, 4),
            GemmConfig(32, 32, 32, 2, 2),
            GemmConfig(32, 64, 32, 2, 2),
            GemmConfig(32, 128, 32, 2, 4),
            GemmConfig(32, 256, 32, 2, 4),
            GemmConfig(32, 32, 64, 2, 2),
            GemmConfig(32, 64, 64, 2, 2),
            GemmConfig(32, 128, 64, 2, 4),
            GemmConfig(32, 256, 64, 2, 4),
            GemmConfig(16, 32, 32, 3, 2),
            GemmConfig(16, 64, 32, 3, 2),
            GemmConfig(16, 128, 32, 3, 4),
            GemmConfig(16, 256, 32, 3, 4),
            GemmConfig(16, 32, 64, 3, 2),
            GemmConfig(16, 64, 64, 3, 2),
            GemmConfig(16, 128, 64, 3, 4),
            GemmConfig(16, 256, 64, 3, 4),
            GemmConfig(32, 32, 32, 3, 2),
            GemmConfig(32, 64, 32, 3, 2),
            GemmConfig(32, 128, 32, 3, 4),
            GemmConfig(32, 256, 32, 3, 4),
            GemmConfig(32, 32, 64, 3, 2),
            GemmConfig(32, 64, 64, 3, 2),
            GemmConfig(32, 128, 64, 3, 4),
            GemmConfig(32, 256, 64, 3, 4),
            GemmConfig(16, 32, 32, 4, 2),
            GemmConfig(16, 64, 32, 4, 2),
            GemmConfig(16, 128, 32, 4, 4),
            GemmConfig(16, 256, 32, 4, 4),
            GemmConfig(16, 32, 64, 4, 2),
            GemmConfig(16, 64, 64, 4, 2),
            GemmConfig(16, 128, 64, 4, 4),
            GemmConfig(16, 256, 64, 4, 4),
            GemmConfig(32, 32, 32, 4, 2),
            GemmConfig(32, 64, 32, 4, 2),
            GemmConfig(32, 128, 32, 4, 4),
            GemmConfig(32, 256, 32, 4, 4),
            GemmConfig(32, 32, 64, 4, 2),
            GemmConfig(32, 64, 64, 4, 2),
            GemmConfig(32, 128, 64, 4, 4),
            GemmConfig(32, 256, 64, 4, 4),
            GemmConfig(16, 32, 32, 5, 2),
            GemmConfig(16, 64, 32, 5, 2),
            GemmConfig(16, 128, 32, 5, 4),
            GemmConfig(16, 256, 32, 5, 4),
            GemmConfig(16, 32, 64, 5, 2),
            GemmConfig(16, 64, 64, 5, 2),
            GemmConfig(16, 128, 64, 5, 4),
            GemmConfig(16, 256, 64, 5, 4),
            GemmConfig(32, 32, 32, 5, 2),
            GemmConfig(32, 64, 32, 5, 2),
            GemmConfig(32, 128, 32, 5, 4),
            GemmConfig(32, 256, 32, 5, 4),
            GemmConfig(32, 32, 64, 5, 2),
            GemmConfig(32, 64, 64, 5, 2),
            GemmConfig(32, 128, 64, 5, 4),
            GemmConfig(32, 256, 64, 5, 4),
            GemmConfig(16, 32, 32, 6, 2),
            GemmConfig(16, 64, 32, 6, 2),
            GemmConfig(16, 128, 32, 6, 4),
            GemmConfig(16, 256, 32, 6, 4),
            GemmConfig(16, 32, 64, 6, 2),
            GemmConfig(16, 64, 64, 6, 2),
            GemmConfig(16, 128, 64, 6, 4),
            GemmConfig(16, 256, 64, 6, 4),
            GemmConfig(32, 32, 32, 6, 2),
            GemmConfig(32, 64, 32, 6, 2),
            GemmConfig(32, 128, 32, 6, 4),
            GemmConfig(32, 256, 32, 6, 4),
            GemmConfig(32, 32, 64, 6, 2),
            GemmConfig(32, 64, 64, 6, 2),
            GemmConfig(32, 128, 64, 6, 4),
            GemmConfig(32, 256, 64, 6, 4),
            GemmConfig(64, 16, 256, 5, 4),
            GemmConfig(64, 32, 256, 5, 4),
            GemmConfig(64, 128, 128, 2, 4),
            GemmConfig(64, 128, 128, 3, 4),
            GemmConfig(128, 128, 128, 2, 4),
            GemmConfig(128, 256, 128, 4, 8),
            GemmConfig(256, 128, 128, 2, 4),
            GemmConfig(256, 128, 128, 2, 8),
        ]

        self.scaled_persistent_mm_configs: list[BaseConfig] = [
            GemmConfig(128, 128, 64, 3, 8),
            GemmConfig(128, 128, 128, 3, 8),
            GemmConfig(128, 128, 128, 4, 8),
            GemmConfig(128, 128, 128, 4, 4),
            GemmConfig(128, 128, 128, 3, 4),
            GemmConfig(128, 128, 128, 5, 4),
            GemmConfig(128, 128, 128, 5, 8),
            GemmConfig(128, 128, 128, 6, 8),
            GemmConfig(128, 128, 64, 4, 8),
            GemmConfig(64, 32, 256, 5, 4),
            GemmConfig(128, 256, 128, 3, 8),
            GemmConfig(64, 128, 256, 4, 4),
            GemmConfig(64, 256, 128, 4, 4),
        ]

        self.blackwell_scaled_persistent_mm_configs: list[BaseConfig] = [
            BlackwellGPUGemmConfig(
                block_m=c.block_m,
                block_n=c.block_n,
                block_k=c.block_k,
                num_stages=c.num_stages,
                num_warps=c.num_warps,
                hint_override=c.hint_override,
                group_m=8,
                epilogue_subtile=2,
                warp_specialize=True,
                flatten=True,
            )
            for c in self.scaled_persistent_mm_configs
        ]

        # TODO: Unify with other gemm patterns, mm_plus_mm currently follows
        # slightly different pattern than rest
        self.mm_plus_mm_configs: list[BaseConfig] = [
            GemmConfig(64, 64, 32, 2, 4),
            GemmConfig(64, 64, 32, 3, 8),
            GemmConfig(64, 64, 32, 4, 16),
            GemmConfig(64, 32, 32, 4, 8),
            GemmConfig(32, 64, 32, 4, 8),
            GemmConfig(128, 128, 32, 1, 8),
            GemmConfig(64, 64, 64, 1, 8),
            GemmConfig(32, 32, 128, 1, 8),
            GemmConfig(64, 64, 16, 2, 4),
            GemmConfig(32, 32, 16, 1, 2),
        ]

        # Pruned per problem by GroupedMMTemplateConfigMixin.
        self.grouped_mm_configs: list[BaseConfig] = [
            GemmConfig(block_m, block_n, block_k, num_stages, num_warps)
            for block_m in [16, 32, 64, 128]
            for block_n in [64, 128, 256]
            for block_k in [64, 128, 256]
            for num_stages in [3, 4]
            for num_warps in [4, 8]
        ]

        self.conv_configs: list[BaseConfig] = [
            # BLOCK_K=16 configs
            ConvConfig(64, 256, 16, 2, 4),
            ConvConfig(256, 64, 16, 2, 4),
            ConvConfig(1024, 16, 16, 1, 8),
            # BLOCK_K=32 configs
            ConvConfig(128, 128, 32, 2, 8),
            ConvConfig(64, 64, 32, 2, 4),
            ConvConfig(64, 256, 32, 2, 8),
            ConvConfig(256, 64, 32, 2, 8),
            # BLOCK_K=64 configs
            ConvConfig(128, 128, 64, 3, 8),
            ConvConfig(64, 128, 64, 4, 4),
            ConvConfig(128, 64, 64, 4, 4),
            ConvConfig(256, 128, 64, 2, 8),
            ConvConfig(128, 256, 64, 2, 8),
            # BLOCK_K=128 configs - optimal when IN_C=128 (single iteration over channels)
            ConvConfig(128, 128, 128, 2, 8),
            ConvConfig(128, 128, 128, 3, 8),
            ConvConfig(64, 128, 128, 4, 4),
            ConvConfig(256, 128, 128, 2, 8),
            ConvConfig(128, 256, 128, 2, 8),
        ]

        # Depthwise conv1d configs: BLOCK_N x BLOCK_L x BLOCK_C tiling
        # Derived from autotuning results on H100 for depthwise conv1d
        # channels-last (NLC) layout with shape x=[3072, 128, 202]
        # Matches _nlc_autotune_configs from depthwise_conv1d_benchmark.py
        self.depthwise_conv_configs: list[DepthwiseConvConfig] = [
            # BLOCK_C=32, BLOCK_L=32
            DepthwiseConvConfig(
                block_n=16, block_l=32, block_c=32, num_stages=4, num_warps=8
            ),
            DepthwiseConvConfig(
                block_n=16, block_l=32, block_c=32, num_stages=4, num_warps=4
            ),
            DepthwiseConvConfig(
                block_n=32, block_l=32, block_c=32, num_stages=5, num_warps=8
            ),
            DepthwiseConvConfig(
                block_n=32, block_l=32, block_c=32, num_stages=4, num_warps=4
            ),
            # BLOCK_C=32, BLOCK_L=64
            DepthwiseConvConfig(
                block_n=16, block_l=64, block_c=32, num_stages=4, num_warps=8
            ),
            DepthwiseConvConfig(
                block_n=16, block_l=64, block_c=32, num_stages=4, num_warps=4
            ),
            DepthwiseConvConfig(
                block_n=32, block_l=64, block_c=32, num_stages=3, num_warps=8
            ),
            # BLOCK_C=32, BLOCK_L=256
            DepthwiseConvConfig(
                block_n=16, block_l=256, block_c=32, num_stages=5, num_warps=8
            ),
            DepthwiseConvConfig(
                block_n=16, block_l=256, block_c=32, num_stages=4, num_warps=4
            ),
            DepthwiseConvConfig(
                block_n=32, block_l=256, block_c=32, num_stages=3, num_warps=8
            ),
            # BLOCK_C=64
            DepthwiseConvConfig(
                block_n=16, block_l=32, block_c=64, num_stages=4, num_warps=8
            ),
            DepthwiseConvConfig(
                block_n=16, block_l=32, block_c=64, num_stages=4, num_warps=4
            ),
            DepthwiseConvConfig(
                block_n=16, block_l=64, block_c=64, num_stages=3, num_warps=8
            ),
            # BLOCK_C=128
            DepthwiseConvConfig(
                block_n=16, block_l=32, block_c=128, num_stages=3, num_warps=8
            ),
            DepthwiseConvConfig(
                block_n=16, block_l=32, block_c=128, num_stages=3, num_warps=4
            ),
        ]

        self.flex_attn_fwd_autotune_configs: list[FlexConfig] = [
            FlexConfig(128, 64, 3, 4),
            FlexConfig(128, 128, 3, 4),
            FlexConfig(128, 128, 2, 8),
            FlexConfig(128, 128, 1, 8),
            FlexConfig(64, 128, 3, 4),
            FlexConfig(64, 64, 3, 4),
        ]

        self.flex_attn_bwd_autotune_configs: list[FlexBwDConfig] = [
            # See Note: flex bwd configs
            FlexBwDConfig(BLOCK_M, BLOCK_N, BLOCK_N, BLOCK_M, s, w)
            for BLOCK_M in [32, 64]
            for BLOCK_N in [32, 64, 128]
            for s in [1, 3, 4, 5]  # num_stages
            for w in ([4, 8] if BLOCK_M >= 128 or BLOCK_N >= 128 else [4])
            if BLOCK_N % BLOCK_M == 0
        ]

        self.flex_decode_autotune_configs: list[FlexDecodeConfig] = [
            FlexDecodeConfig(64, 3, 2),
            FlexDecodeConfig(32, 3, 2),
            FlexDecodeConfig(128, 3, 2),
        ]

        self.exhaustive_flex_attn_fwd_configs: list[FlexConfig] = [
            FlexConfig(BLOCK_M, BLOCK_N, num_stages, num_warps)
            for BLOCK_M in [16, 32, 64, 128]
            for BLOCK_N in [32, 64, 128]
            for num_stages in [1, 3, 4, 5]
            for num_warps in [2, 4, 8]
        ]

        self.exhaustive_flex_attn_bwd_configs: list[FlexBwDConfig] = [
            # See Note: flex bwd configs
            FlexBwDConfig(BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2, num_stages, num_warps)
            for BLOCK_M1 in [16, 32, 64, 128]
            for BLOCK_N1 in [16, 32, 64, 128]
            for BLOCK_M2 in [16, 32, 64, 128]
            for BLOCK_N2 in [16, 32, 64, 128]
            for num_stages in [1, 3, 4]
            for num_warps in [2, 4, 8]
            if BLOCK_N1 % BLOCK_M1 == 0
            and BLOCK_M2 % BLOCK_N2 == 0  # kernel static assertions
        ]

        self.exhaustive_flex_decode_configs: list[FlexDecodeConfig] = [
            FlexDecodeConfig(block_n, num_stages, num_warps)
            for block_n in [16, 32, 64, 128]
            for num_stages in [1, 3, 4, 5]
            for num_warps in [2, 4, 8]
        ]

    def _get_extra_config_key_and_kwargs(
        self, conf: BaseConfig
    ) -> tuple[tuple[int | None, ...], dict[str, Any]]:
        """Hook for subclasses to extend config dedup key and kwargs."""
        return (), {}

    def _finalize_mm_configs(
        self,
        configs: list[BaseConfig],
        dtype_size: int = 0,
    ) -> Generator[TritonConfig, None, None]:
        """
        Finalizes configs after scaling, applying additional constraints.
        """
        used: OrderedSet[tuple[int | None, ...]] = OrderedSet()

        max_mm_configs = config.test_configs.max_mm_configs

        for conf in configs:
            # Each warp computes a 16x16 tile = 256 elements
            num_warps = min(conf.num_warps, conf.block_m * conf.block_n // 256)

            # Construct key for finding duplicate configs
            key: tuple[int | None, ...] = (
                conf.block_m,
                conf.block_n,
                conf.block_k,
                conf.num_stages,
                conf.hint_override,
                num_warps,
            )

            # Check if gemm specific arg exists - add to key if does
            group_m = getattr(conf, "group_m", None)
            if group_m is not None:
                key += (group_m,)

            # Add BlackwellGPUGemmConfig specific fields to key if present
            if isinstance(conf, BlackwellGPUGemmConfig):
                key += (
                    conf.epilogue_subtile,
                    conf.warp_specialize,
                    conf.flatten,
                    conf.use_meta_ws,
                    conf.data_partition_factor,
                    conf.separate_epilogue_store,
                    conf.two_ctas,
                )

            extra_key, extra_kwargs = self._get_extra_config_key_and_kwargs(conf)
            key += extra_key

            if key not in used and (
                max_mm_configs is None or len(used) < max_mm_configs
            ):
                used.add(key)
                kwargs: dict[str, Any] = {
                    "BLOCK_M": conf.block_m,
                    "BLOCK_N": conf.block_n,
                    "BLOCK_K": conf.block_k,
                    "hint_override": conf.hint_override,
                }
                if group_m is not None:
                    kwargs["GROUP_M"] = group_m

                # Add BlackwellGPUGemmConfig specific fields if present
                if isinstance(conf, BlackwellGPUGemmConfig):
                    kwargs["EPILOGUE_SUBTILE"] = conf.epilogue_subtile
                    kwargs["WARP_SPECIALIZE"] = conf.warp_specialize
                    kwargs["FLATTEN"] = conf.flatten
                    kwargs["USE_META_WS"] = conf.use_meta_ws
                    kwargs["DATA_PARTITION_FACTOR"] = conf.data_partition_factor
                    kwargs["SEPARATE_EPILOGUE_STORE"] = conf.separate_epilogue_store
                    kwargs["TWO_CTAS"] = conf.two_ctas

                kwargs.update(extra_kwargs)

                yield self.triton_config(conf.num_stages, num_warps, **kwargs)

    def _scale_mm_configs(
        self,
        m: int,
        n: int,
        k: int,
        configs: list[BaseConfig],
        scale: float,
        has_int8_tensor: bool,
        exclude: Callable[[sympy.Integer, sympy.Integer, sympy.Integer], bool],
        hint_override: int | None = None,
    ) -> list[BaseConfig]:
        """
        Scales and filters matrix multiplication configs based on input size.
        """
        if not self.should_scale_configs:
            return configs
        from ...runtime.runtime_utils import next_power_of_2

        min_block_size = 16
        min_block_size_k = 32 if (has_int8_tensor or self.has_int8_tensor) else 16

        scaled_configs = []
        for hint_override in [None] + config.multi_kernel_hints:
            m_hint = max(
                next_power_of_2(
                    V.graph.sizevars.optimization_hint_with_override(
                        m,
                        hint_override=hint_override,
                    )
                ),
                min_block_size,
            )
            n_hint = max(
                next_power_of_2(
                    V.graph.sizevars.optimization_hint_with_override(
                        n,
                        hint_override=hint_override,
                    )
                ),
                min_block_size,
            )
            k_hint = max(
                next_power_of_2(
                    V.graph.sizevars.optimization_hint_with_override(
                        k,
                        hint_override=hint_override,
                    )
                ),
                min_block_size_k,
            )

            for c in configs:
                block_m = max(min(int(c.block_m * scale), m_hint), min_block_size)
                block_n = max(min(int(c.block_n * scale), n_hint), min_block_size)
                block_k = max(min(int(c.block_k * scale), k_hint), min_block_size_k)
                if not exclude(block_m, block_n, block_k):
                    # This copy is expensive, so avoid it if we can.
                    if (block_m, block_n, block_k, hint_override) != (
                        c.block_m,
                        c.block_n,
                        c.block_k,
                        c.hint_override,
                    ):
                        c = dataclasses.replace(
                            c,
                            block_m=block_m,
                            block_n=block_n,
                            block_k=block_k,
                            hint_override=hint_override,
                        )

                    scaled_configs.append(c)

        return scaled_configs

    # Estimate theoretical maximum shared memory
    def get_shared_memory_estimation(
        self,
        gemm_config: BaseConfig,
        dtype_size: int,
        has_sm_layout_conversion: bool,
        layout_conversion_byte_size: int,
    ):
        shared_mem_loads = dtype_size * (
            gemm_config.block_m * gemm_config.block_k
            + gemm_config.block_n * gemm_config.block_k
        )

        # Extra bytes to account for barriers in boundary conditions
        extra_bytes = 128

        # In persistent tma case, the layout conversion from mma -> blocked layout
        # is not free and takes additional shared memory, while next loads are prefetched
        # For addmm, the conversion is in the acc dtype, as it is needed before the bias addition
        # For mm, the conversion is in the output dtype, as it happens before the store
        if has_sm_layout_conversion:
            element_bits = layout_conversion_byte_size * 8
            # 8 bytes of padding for fp16/bf16
            max_padding = 128 // element_bits
            block_n = max_padding + gemm_config.block_n
            shared_mem_epilogue = (
                layout_conversion_byte_size * gemm_config.block_m * block_n
            )
        else:
            shared_mem_epilogue = 0

        return (
            shared_mem_loads * gemm_config.num_stages
            + shared_mem_epilogue
            + extra_bytes
        )

    def _get_exceeding_shared_memory_checker(
        self,
        has_sm_layout_conversion: bool,
        layout_conversion_byte_size: int,
    ) -> Callable[[BaseConfig, int], bool] | None:
        """
        Returns a function that checks whether a given configuration exceeds the available shared memory for the device.
        based on the config's theoretical maximum shared memory used.
        If the device does not report available shared memory, returns None.
        """

        try:
            if torch.cuda.is_available():
                device = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(device)
                if hasattr(props, "shared_memory_per_block_optin"):
                    sm_available = int(props.shared_memory_per_block_optin)
                elif hasattr(props, "shared_memory_per_block"):
                    sm_available = int(props.shared_memory_per_block)
                else:
                    return None
            elif torch.xpu.is_available():
                props = torch.xpu.get_device_properties()
                sm_available = int(props.local_mem_size)
            else:
                return None
        except Exception:
            # If device properties cannot be queried, return None
            return None

        # TODO make a BaseDeviceConfigHeuristics to handle different device configuration in its own implementation.
        def exceeds(gemm_config: BaseConfig, dtype_size: int) -> bool:
            estimation = self.get_shared_memory_estimation(
                gemm_config,
                dtype_size,
                has_sm_layout_conversion,
                layout_conversion_byte_size,
            )
            return estimation > sm_available

        return exceeds

    def _prune_exceeding_max_shared_mem_configs(
        self,
        configs: list[BaseConfig],
        dtype_size: int,
        has_sm_layout_conversion: bool = False,
        layout_conversion_byte_size: int = 0,
    ) -> list[BaseConfig]:
        if dtype_size <= 0:
            return configs

        is_exceeding_shared_memory = self._get_exceeding_shared_memory_checker(
            has_sm_layout_conversion, layout_conversion_byte_size
        )
        if is_exceeding_shared_memory is None:
            return configs

        return [c for c in configs if not is_exceeding_shared_memory(c, dtype_size)]

    def _prune_reg_spill_configs(
        self,
        configs: list[BaseConfig],
    ) -> list[BaseConfig]:
        try:
            device = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(device)
            warp_size = props.warp_size
        except (RuntimeError, AttributeError, AssertionError):
            return configs

        pruned_configs = []
        # NVIDIA-oriented approximation for the per-thread register limit.
        # TODO: generalize this threshold for ROCm devices.
        NUM_REG = 255
        for gemm_config in configs:
            acc_regs = math.ceil(
                gemm_config.block_m
                * gemm_config.block_n
                / (gemm_config.num_warps * warp_size)
            )
            # Lower bound for register spillage, if exceeds the kernel will certainly spill
            if acc_regs > NUM_REG:
                continue

            pruned_configs.append(gemm_config)

        return pruned_configs

    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:
        """
        Filter configs based on specific requirements.
        Subclasses can override this to implement custom filtering logic.
        """
        return configs

    def preprocess_mm_configs(
        self,
        m: int,
        n: int,
        k: int,
        configs: list[BaseConfig],
        has_int8_tensor: bool = False,
        scale: float = 1.0,
        exclude: Callable[
            [sympy.Integer, sympy.Integer, sympy.Integer], bool
        ] = lambda m, n, k: False,
        dtype_size: int = 0,
        op_name: str = "mm",  # For preprocessing overrides e.g. on CPU
        **kwargs,
    ) -> Generator[TritonConfig, None, None]:
        configs = self._filter_configs(configs)
        scaled_configs = self._scale_mm_configs(
            m, n, k, configs, scale, has_int8_tensor, exclude
        )

        # Filter out configs that require more shared memory than is available.
        # Theoretical upper bound, will over-prune configs. Off by default for maximum
        # performance
        if config.max_autotune_prune_choices_based_on_shared_mem:
            scaled_configs = self._prune_exceeding_max_shared_mem_configs(
                scaled_configs,
                dtype_size,
                kwargs.get("has_sm_layout_conversion", False),
                kwargs.get("layout_conversion_byte_size", 0),
            )

        if config.max_autotune_gemm_search_space == "EXHAUSTIVE":
            scaled_configs = self._prune_reg_spill_configs(scaled_configs)
        return self._finalize_mm_configs(scaled_configs, dtype_size=dtype_size)

    def triton_config(
        self, num_stages: int, num_warps: int, **kwargs: Any
    ) -> TritonConfig:
        return TritonConfig(kwargs, num_stages=num_stages, num_warps=num_warps)

    def get_mm_configs(self) -> partial[Generator[TritonConfig, None, None]]:
        return partial(self.preprocess_mm_configs, configs=self.mm_configs)

    def get_exhaustive_mm_configs(self) -> partial[Generator[TritonConfig, None, None]]:
        """Get exhaustive MM configs for origami optimization.

        Note: When these configs are used with origami (on ROCm with
        _origami_enabled()=True and max_autotune_gemm_search_space="DEFAULT"),
        origami will filter them to the top-K configurations. Origami currently
        only supports Triton backend, so only Triton-compatible configs will be
        used. ATEN backend is excluded from origami search space.
        """
        return partial(self.preprocess_mm_configs, configs=self.exhaustive_configs)

    def get_conv_configs(self) -> partial[Generator[TritonConfig, None, None]]:
        return partial(
            self.preprocess_mm_configs, configs=self.conv_configs, op_name="conv"
        )

    def get_depthwise_conv_configs(self) -> list[TritonConfig]:
        """Return TritonConfig list for depthwise conv1d autotuning."""
        return [
            TritonConfig(
                {
                    "BLOCK_N": cfg.block_n,
                    "BLOCK_L": cfg.block_l,
                    "BLOCK_C": cfg.block_c,
                },
                num_stages=cfg.num_stages,
                num_warps=cfg.num_warps,
            )
            for cfg in self.depthwise_conv_configs
        ]

    # Flex attn helpers
    def get_flex_attn_fwd_configs(
        self,
        head_dim: int,
        seq_len: sympy.Expr,
        dtype: Any,
        v_head_dim: int | None = None,
    ) -> list[FlexConfig]:
        flex_attn_fwd_configs: list[FlexConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_attn_fwd_configs
            flex_attn_fwd_configs += self.flex_attn_fwd_autotune_configs

        if head_dim <= 256:
            if dtype == torch.float32:
                default_config = FlexConfig(64, 64, 3, 4)
            else:
                default_config = FlexConfig(128, 64, 3, 4)
        else:
            if dtype == torch.float32:
                default_config = FlexConfig(32, 16, 3, 4)
            else:
                default_config = FlexConfig(64, 32, 3, 4)

        if default_config not in flex_attn_fwd_configs:
            flex_attn_fwd_configs.append(default_config)

        return flex_attn_fwd_configs

    def refine_flex_attn_fwd_configs(
        self,
        configs: list[FlexConfig],
        context: FlexAttentionConfigContext,
    ) -> list[FlexConfig]:
        """Return the forward configs to autotune, given the full attention context.

        The result may replace ``configs`` rather than subset it and must be
        non-empty unless ``configs`` is; a single config takes the lowering's
        one-config path.
        """
        return configs

    def get_flex_attn_bwd_configs(
        self, head_dim: int, dtype: Any, v_head_dim: int | None = None
    ) -> list[FlexBwDConfig]:
        flex_attn_bwd_configs: list[FlexBwDConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_attn_bwd_configs
            flex_attn_bwd_configs += self.flex_attn_bwd_autotune_configs

        default_config = FlexBwDConfig(16, 16, 16, 16, 1, 4)

        if default_config not in flex_attn_bwd_configs:
            flex_attn_bwd_configs.append(default_config)

        return flex_attn_bwd_configs

    def get_flex_decode_configs(
        self, head_dim: int, dtype: Any
    ) -> list[FlexDecodeConfig]:
        flex_decode_configs: list[FlexDecodeConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_decode_configs
            flex_decode_configs += self.flex_decode_autotune_configs

        default_config = FlexDecodeConfig(block_n=64, num_stages=1, num_warps=2)

        if default_config not in flex_decode_configs:
            flex_decode_configs.append(default_config)

        return flex_decode_configs


class CPUConfigHeuristic(BaseConfigHeuristic):
    """
    CPU-specific config heuristic with CPU-specific optimizations.
    """

    def _get_cpu_exclude_function(
        self, method: str = "bmm"
    ) -> Callable[[sympy.Integer, sympy.Integer, sympy.Integer], bool]:
        """
        Get CPU-specific exclude function based on method type.
        Returns a function that can be used as exclude condition.
        Moved from mm_common._is_large_block_for_cpu and refactored to return a function.
        """
        if method in ("conv"):

            def exclude_conv(
                m: sympy.Integer, n: sympy.Integer, k: sympy.Integer
            ) -> bool:
                # Thresholds are experimentally determined to reduce Triton CPU compile times
                if m > 256 or n > 256 or k > 256:
                    return True
                return m * n * k > 2**17

            return exclude_conv
        elif method in ("mm", "addmm", "int_mm"):

            def exclude_mm(
                m: sympy.Integer, n: sympy.Integer, k: sympy.Integer
            ) -> bool:
                return m * n > 2**13

            return exclude_mm
        else:  # Default to bmm implementation for unknown methods

            def exclude_bmm(
                m: sympy.Integer, n: sympy.Integer, k: sympy.Integer
            ) -> bool:
                if m > 128 or n > 128 or k > 128:
                    return True
                return m * n > 2**12

            return exclude_bmm

    def preprocess_mm_configs(
        self,
        m: int,
        n: int,
        k: int,
        configs: list[BaseConfig],
        has_int8_tensor: bool = False,
        scale: float = 1.0,
        exclude: Callable[
            [sympy.Integer, sympy.Integer, sympy.Integer], bool
        ] = lambda m, n, k: False,
        dtype_size: int = 0,
        op_name: str = "mm",  # For preprocessing overrides e.g. on CPU
        **kwargs,
    ) -> Generator[TritonConfig, None, None]:
        """
        CPU-specific preprocessing that applies CPU-specific scaling (0.5) and exclusion logic.
        """
        # Get CPU-specific exclude function based on operation type
        cpu_exclude_fn = self._get_cpu_exclude_function(op_name)

        # Apply CPU-specific scaling (0.5) and exclusion logic
        return super().preprocess_mm_configs(
            m,
            n,
            k,
            configs=configs,
            has_int8_tensor=has_int8_tensor,
            scale=0.5,
            exclude=cpu_exclude_fn,
            dtype_size=dtype_size,
            op_name=op_name,
            **kwargs,
        )


def _flex_needs_small_blocks(
    capability: tuple[int, int], head_dim: int, v_head_dim: int | None
) -> bool:
    # Triton miscompiles flex attention on sm_10x when the QK or V head_dim is
    # > 256 and a block dim is >= 64 (fwd BLOCK_M; bwd BLOCK_N1/BLOCK_M2),
    # faulting with "misaligned address" or "unspecified launch failure".
    # https://github.com/triton-lang/triton/issues/10309
    return capability[0] == 10 and max(head_dim, v_head_dim or 0) > 256


class CUDAConfigHeuristic(BaseConfigHeuristic):
    """
    Child class for CUDA device specific gemm/flex attention/conv/ configs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sm_120_default_flex_config = {
            (torch.float32, 64): FlexConfig(128, 32, 2, 4),
            (torch.float32, 128): FlexConfig(128, 32, 2, 4),
            (torch.float32, 256): FlexConfig(64, 16, 2, 4),
            (torch.bfloat16, 64): FlexConfig(128, 64, 2, 4),
            (torch.bfloat16, 128): FlexConfig(128, 64, 2, 8),
            (torch.bfloat16, 256): FlexConfig(32, 64, 2, 4),
            (torch.float16, 64): FlexConfig(128, 64, 2, 4),
            (torch.float16, 128): FlexConfig(128, 64, 2, 8),
            (torch.float16, 256): FlexConfig(32, 64, 2, 4),
        }

        self.sm_100_default_flex_config = {
            (torch.float32, 64): FlexConfig(128, 32, 3, 4),
            (torch.float32, 128): FlexConfig(32, 64, 3, 4),
            (torch.float32, 192): FlexConfig(32, 64, 2, 4),
            (torch.float32, 256): FlexConfig(32, 32, 3, 4),
            (torch.bfloat16, 64): FlexConfig(128, 64, 3, 4),
            (torch.bfloat16, 128): FlexConfig(128, 128, 2, 8),
            (torch.bfloat16, 192): FlexConfig(128, 128, 1, 8),
            (torch.bfloat16, 256): FlexConfig(64, 32, 3, 4),
            (torch.float16, 64): FlexConfig(128, 64, 3, 4),
            (torch.float16, 128): FlexConfig(128, 128, 2, 8),
            (torch.float16, 192): FlexConfig(128, 128, 1, 8),
            (torch.float16, 256): FlexConfig(64, 32, 3, 4),
        }

        self.h100_default_flex_config = {
            (torch.float32, 64): FlexConfig(128, 32, 3, 4),
            (torch.float32, 128): FlexConfig(32, 64, 3, 4),
            (torch.float32, 192): FlexConfig(32, 64, 1, 8),
            (torch.float32, 256): FlexConfig(32, 32, 3, 4),
            (torch.bfloat16, 64): FlexConfig(128, 128, 3, 4),
            (torch.bfloat16, 128): FlexConfig(128, 64, 3, 8),
            (torch.bfloat16, 256): FlexConfig(64, 32, 3, 4),
            (torch.float16, 64): FlexConfig(128, 128, 3, 4),
            (torch.float16, 128): FlexConfig(128, 64, 3, 8),
            (torch.float16, 256): FlexConfig(64, 32, 3, 4),
        }

        self.a100_default_flex_config = {
            (torch.float32, 64): FlexConfig(128, 32, 3, 4),
            (torch.float32, 128): FlexConfig(128, 32, 3, 4),
            (torch.float32, 256): FlexConfig(64, 16, 3, 4),
            (torch.bfloat16, 64): FlexConfig(128, 64, 3, 4),
            (torch.bfloat16, 128): FlexConfig(128, 64, 3, 8),
            (torch.bfloat16, 192): FlexConfig(128, 32, 2, 8),
            (torch.bfloat16, 256): FlexConfig(32, 64, 3, 4),
            (torch.float16, 64): FlexConfig(128, 64, 3, 4),
            (torch.float16, 128): FlexConfig(128, 64, 3, 8),
            (torch.float16, 192): FlexConfig(128, 32, 2, 8),
            (torch.float16, 256): FlexConfig(32, 64, 3, 4),
        }

        # Overwriting the configs omitting BLOCK_N of size 128 that cause ULFs
        self.flex_attn_bwd_autotune_configs: list[FlexBwDConfig] = [
            # See Note: flex bwd configs
            FlexBwDConfig(BLOCK_M, BLOCK_N, BLOCK_N, BLOCK_M, s, 4)
            for BLOCK_M in [32, 64]
            for BLOCK_N in [32, 64]
            for s in [1, 3, 4, 5]  # num_stages
            if BLOCK_N % BLOCK_M == 0
        ]

    def get_flex_attn_fwd_configs(
        self,
        head_dim: int,
        seq_len: sympy.Expr,
        dtype: Any,
        v_head_dim: int | None = None,
    ) -> list[FlexConfig]:
        capability = torch.cuda.get_device_capability()
        prune_large_blocks = _flex_needs_small_blocks(capability, head_dim, v_head_dim)
        flex_attn_fwd_configs: list[FlexConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                flex_attn_fwd_configs = self.exhaustive_flex_attn_fwd_configs
            else:
                flex_attn_fwd_configs += self.flex_attn_fwd_autotune_configs
            if prune_large_blocks:
                flex_attn_fwd_configs = [
                    c for c in flex_attn_fwd_configs if c.block_m < 64
                ]
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return flex_attn_fwd_configs

        if head_dim <= 256 and not prune_large_blocks:
            if dtype == torch.float32:
                default_config = FlexConfig(64, 64, 3, 4)
            else:
                default_config = FlexConfig(64, 64, 3, 4)
            # here we are using sm_120_default_flex_config on THOR as well
            if capability >= (11, 0):
                default_config = self.sm_120_default_flex_config.get(
                    (dtype, head_dim), default_config
                )
            elif capability >= (10, 0):
                default_config = self.sm_100_default_flex_config.get(
                    (dtype, head_dim), default_config
                )
            elif capability == (9, 0):
                default_config = self.h100_default_flex_config.get(
                    (dtype, head_dim), default_config
                )
            elif capability >= (8, 0):
                default_config = self.a100_default_flex_config.get(
                    (dtype, head_dim), default_config
                )
        elif dtype == torch.float32:
            default_config = FlexConfig(32, 16, 3, 4)
        elif prune_large_blocks:
            default_config = FlexConfig(32, 32, 2, 4)
        else:
            default_config = FlexConfig(64, 32, 3, 4)

        if default_config not in flex_attn_fwd_configs:
            flex_attn_fwd_configs.append(default_config)

        return flex_attn_fwd_configs

    def get_flex_attn_bwd_configs(
        self, head_dim: int, dtype: Any, v_head_dim: int | None = None
    ) -> list[FlexBwDConfig]:
        """Return flex attention backward configs for the current CUDA device."""
        capability = torch.cuda.get_device_capability()
        prune_large_blocks = _flex_needs_small_blocks(capability, head_dim, v_head_dim)
        flex_attn_bwd_configs: list[FlexBwDConfig] = []
        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                flex_attn_bwd_configs = self.exhaustive_flex_attn_bwd_configs
            else:
                flex_attn_bwd_configs += self.flex_attn_bwd_autotune_configs
            if prune_large_blocks:
                flex_attn_bwd_configs = [
                    c
                    for c in flex_attn_bwd_configs
                    if max(c.block_m1, c.block_n1, c.block_m2, c.block_n2) < 64
                ]
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return flex_attn_bwd_configs

        major, minor = capability
        if dtype == torch.float32:
            capability_class = "float32"
        elif major == 12:
            capability_class = "sm12x"
        elif major == 11:
            capability_class = "sm11x"
        elif major >= 10:
            capability_class = "sm10x"
        elif capability == (9, 0):
            capability_class = "sm90"
        elif major >= 8:
            capability_class = "sm8x"
        else:
            capability_class = "baseline"

        # fmt: off
        config_map = {
            "float32": lambda h: FlexBwDConfig(16, 16, 16, 16, 1, 4),
            "baseline": lambda h: FlexBwDConfig(16, 16, 16, 16, 1, 4),
            "sm90": lambda h: (
                FlexBwDConfig(64, 64, 64, 64, 3, 4) if h < 64 else
                FlexBwDConfig(64, 128, 128, 64, 3, 8) if h <= 128 else
                FlexBwDConfig(64, 64, 64, 64, 2, 4)
            ),
            "sm10x": lambda h: (
                FlexBwDConfig(32, 64, 64, 32, 3, 4) if h <= 64 else
                FlexBwDConfig(64, 128, 128, 64, 3, 4) if h <= 128 else
                FlexBwDConfig(64, 64, 64, 64, 1, 8) if h <= 192 else
                FlexBwDConfig(64, 64, 64, 64, 1, 4)
            ),
            "sm8x": lambda h: (
                FlexBwDConfig(32, 128, 128, 32, 3, 4)
                if h < 64
                else FlexBwDConfig(
                    64, 64, 64, 64, 3 if minor == 6 and h == 128 else 2, 4
                )
            ),
            "sm11x": lambda h: (
                FlexBwDConfig(32, 128, 128, 32, 3, 4)
                if h < 64
                else FlexBwDConfig(
                    64, 64, 64, 64, 1 if h >= 128 else 2, 4
                )
            ),
            "sm12x": lambda h: (
                FlexBwDConfig(32, 128, 128, 32, 3, 4) if h < 64 else
                FlexBwDConfig(64, 64, 64, 64, 2, 4) if h < 128 else
                FlexBwDConfig(64, 64, 64, 64, 1, 4) if h == 128 else
                FlexBwDConfig(32, 32, 32, 32, 2, 4)
            ),
        }
        # fmt: on

        if head_dim <= 256 and not prune_large_blocks:
            default_config = config_map[capability_class](head_dim)
        else:
            default_config = FlexBwDConfig(16, 16, 16, 16, 1, 4)

        if default_config not in flex_attn_bwd_configs:
            flex_attn_bwd_configs.append(default_config)

        return flex_attn_bwd_configs

    def get_flex_decode_configs(
        self, head_dim: int, dtype: Any
    ) -> list[FlexDecodeConfig]:
        capability = torch.cuda.get_device_capability()

        default_config = FlexDecodeConfig(64, 1, 2)

        flex_decode_configs: list[FlexDecodeConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_decode_configs
            flex_decode_configs += self.flex_decode_autotune_configs

        if capability in [(9, 0), (10, 0), (10, 3)]:  # sm_90, sm_100, sm_103
            if head_dim > 128 and dtype == torch.float32:
                default_config = FlexDecodeConfig(64, 1, 2)
            else:
                default_config = FlexDecodeConfig(64, 3, 2)
        if capability == (11, 0):
            default_config = FlexDecodeConfig(16, 1, 2)
        else:
            default_config = FlexDecodeConfig(64, 1, 2)

        if default_config not in flex_decode_configs:
            flex_decode_configs.append(default_config)

        return flex_decode_configs


class ROCmConfigHeuristic(BaseConfigHeuristic):
    """
    Child class for ROCm specific gemm/flex attention/conv/ configs.
    """

    def __init__(self) -> None:
        super().__init__()

        self.default_num_stages = get_backend_num_stages()

        kpack_choices = [1, 2] if kpack_supported() else [1]
        nonkdim_choices = [0, 16] if mfma_supported() else [0]

        self.mm_configs: list[BaseConfig] = [
            ROCmGemmConfig(
                16, 16, 256, self.default_num_stages, 4, group_m=4, waves_per_eu=2
            ),
            ROCmGemmConfig(32, 16, 256, self.default_num_stages, 4, group_m=4),
            ROCmGemmConfig(
                32, 32, 16, self.default_num_stages, 4, group_m=8, waves_per_eu=2
            ),
            ROCmGemmConfig(32, 32, 128, self.default_num_stages, 4, group_m=8),
            ROCmGemmConfig(32, 64, 64, self.default_num_stages, 4, group_m=8),
            ROCmGemmConfig(
                64, 16, 128, self.default_num_stages, 4, group_m=8, waves_per_eu=2
            ),
            ROCmGemmConfig(64, 32, 32, self.default_num_stages, 4, group_m=8),
            ROCmGemmConfig(64, 32, 64, self.default_num_stages, 4, group_m=8),
            ROCmGemmConfig(64, 32, 64, self.default_num_stages, 8, group_m=8),
            ROCmGemmConfig(64, 32, 128, self.default_num_stages, 4, group_m=8),
            ROCmGemmConfig(64, 64, 16, self.default_num_stages, 4, group_m=8),
            ROCmGemmConfig(64, 64, 64, self.default_num_stages, 4, group_m=4),
            ROCmGemmConfig(64, 64, 128, self.default_num_stages, 8, group_m=16),
            ROCmGemmConfig(64, 64, 256, self.default_num_stages, 8, group_m=4),
            ROCmGemmConfig(
                64, 128, 32, self.default_num_stages, 4, group_m=4, waves_per_eu=2
            ),
            ROCmGemmConfig(64, 128, 32, self.default_num_stages, 8, group_m=8),
            ROCmGemmConfig(64, 128, 64, self.default_num_stages, 8, group_m=4),
            ROCmGemmConfig(64, 128, 128, self.default_num_stages, 8, group_m=4),
            ROCmGemmConfig(128, 32, 32, self.default_num_stages, 4, group_m=8),
            ROCmGemmConfig(128, 32, 64, self.default_num_stages, 4, group_m=8),
            ROCmGemmConfig(
                128, 64, 32, self.default_num_stages, 4, group_m=8, waves_per_eu=2
            ),
            ROCmGemmConfig(128, 64, 64, self.default_num_stages, 4, group_m=16),
            ROCmGemmConfig(128, 64, 128, self.default_num_stages, 8, group_m=4),
            ROCmGemmConfig(
                128, 128, 32, self.default_num_stages, 4, group_m=16, waves_per_eu=2
            ),
            ROCmGemmConfig(128, 128, 32, self.default_num_stages, 8, group_m=16),
            ROCmGemmConfig(
                128, 128, 32, self.default_num_stages, 8, group_m=16, waves_per_eu=2
            ),
            ROCmGemmConfig(128, 128, 64, self.default_num_stages, 4, group_m=16),
            ROCmGemmConfig(128, 128, 64, self.default_num_stages, 8, group_m=8),
            ROCmGemmConfig(128, 128, 128, self.default_num_stages, 8, group_m=16),
            ROCmGemmConfig(
                128, 256, 32, self.default_num_stages, 4, group_m=16, waves_per_eu=2
            ),
            ROCmGemmConfig(128, 256, 64, self.default_num_stages, 8, group_m=4),
            ROCmGemmConfig(256, 64, 64, self.default_num_stages, 8, group_m=4),
            ROCmGemmConfig(
                256, 128, 32, self.default_num_stages, 4, group_m=4, waves_per_eu=2
            ),
            ROCmGemmConfig(256, 128, 32, self.default_num_stages, 8, group_m=16),
            ROCmGemmConfig(256, 128, 64, self.default_num_stages, 8, group_m=4),
            ROCmGemmConfig(256, 256, 64, self.default_num_stages, 8, group_m=4),
        ]

        # Exhaustive search for mm configs. num_stages is deliberately not an axis
        # here: _filter_configs forces every config to self.default_num_stages, so
        # enumerating it would only produce duplicates that get deduped later.
        self.exhaustive_configs: list[BaseConfig] = [
            ROCmGemmConfig(
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                self.default_num_stages,
                num_warps,
                group_m=group_m,
                matrix_instr_nonkdim=matrix_instr_nonkdim,
                waves_per_eu=waves_per_eu,
                kpack=kpack,
            )
            for BLOCK_M, BLOCK_N, BLOCK_K in itertools.product(
                [16, 32, 64, 128, 256], repeat=3
            )
            for num_warps in [4, 8]
            for group_m in [4, 8, 16]
            for matrix_instr_nonkdim in nonkdim_choices
            for waves_per_eu in [0, 2]
            for kpack in kpack_choices
        ]

        # Architecture-aware default kpack for flex configs
        default_kpack = get_default_kpack()

        self.gfx950_default_flex_config = {
            (torch.float32, 64): ROCmFlexConfig(128, 32, 1, 4, kpack=default_kpack),
            (torch.float32, 128): ROCmFlexConfig(128, 32, 1, 4, kpack=default_kpack),
            (torch.float32, 256): ROCmFlexConfig(64, 16, 1, 4, kpack=default_kpack),
            (torch.bfloat16, 64): ROCmFlexConfig(128, 64, 2, 4, kpack=default_kpack),
            (torch.bfloat16, 128): ROCmFlexConfig(128, 64, 2, 4, kpack=default_kpack),
            (torch.bfloat16, 256): ROCmFlexConfig(32, 64, 2, 4, kpack=default_kpack),
            (torch.float16, 64): ROCmFlexConfig(128, 64, 2, 4, kpack=default_kpack),
            (torch.float16, 128): ROCmFlexConfig(128, 64, 2, 4, kpack=default_kpack),
            (torch.float16, 256): ROCmFlexConfig(32, 64, 2, 4, kpack=default_kpack),
        }

        self.gfx942_default_flex_config = {
            (torch.float32, 64): ROCmFlexConfig(128, 32, 1, 4, kpack=default_kpack),
            (torch.float32, 128): ROCmFlexConfig(128, 32, 1, 4, kpack=default_kpack),
            (torch.float32, 256): ROCmFlexConfig(64, 16, 1, 4, kpack=default_kpack),
            (torch.bfloat16, 64): ROCmFlexConfig(64, 64, 2, 8, kpack=default_kpack),
            (torch.bfloat16, 128): ROCmFlexConfig(64, 64, 2, 8, kpack=default_kpack),
            (torch.bfloat16, 256): ROCmFlexConfig(32, 64, 2, 8, kpack=default_kpack),
            (torch.float16, 64): ROCmFlexConfig(64, 32, 1, 8, kpack=default_kpack),
            (torch.float16, 128): ROCmFlexConfig(64, 32, 1, 8, kpack=default_kpack),
            (torch.float16, 256): ROCmFlexConfig(32, 32, 1, 8, kpack=default_kpack),
        }

        # Backward defaults measured on gfx950. Only the head dims covered here were
        # measured; anything else keeps the shared ROCm values below. The block shape
        # and num_stages=2 have to move together: on gfx950 either one alone is a
        # regression at head_dim 128, while the pair is a gain at both head dims.
        self.gfx950_default_flex_bwd_config = {
            (torch.bfloat16, 64): ROCmFlexBwDConfig(
                32, 128, 128, 32, 2, 4, kpack=default_kpack
            ),
            (torch.bfloat16, 128): ROCmFlexBwDConfig(
                32, 128, 128, 32, 2, 4, kpack=default_kpack
            ),
            (torch.float16, 64): ROCmFlexBwDConfig(
                32, 128, 128, 32, 2, 4, kpack=default_kpack
            ),
            (torch.float16, 128): ROCmFlexBwDConfig(
                32, 128, 128, 32, 2, 4, kpack=default_kpack
            ),
        }

        # RDNA3 (gfx11xx) optimal configs profiled on gfx1151 (head_dim=256).
        # Three seq_len tiers to match CU occupancy on 16-CU RDNA3:
        #   short  (seq < 128): BLOCK_M=16, tiny tiles keep all CUs busy
        #   medium (128 <= seq < 512): BLOCK_M=32, transitional tile size
        #   long   (seq >= 512): BLOCK_M=64, enough seq rows to fill all CUs
        self.rdna3_short_seq_flex_config = {
            (torch.bfloat16, 256): ROCmFlexConfig(16, 16, 1, 4, waves_per_eu=2),
            (torch.float16, 256): ROCmFlexConfig(16, 16, 1, 4, waves_per_eu=2),
        }
        self.rdna3_medium_seq_flex_config = {
            (torch.bfloat16, 256): ROCmFlexConfig(
                32, 16, 1, 4, matrix_instr_nonkdim=16, waves_per_eu=2
            ),
            (torch.float16, 256): ROCmFlexConfig(
                32, 16, 1, 4, matrix_instr_nonkdim=16, waves_per_eu=2
            ),
        }
        self.rdna3_default_flex_config = {
            (torch.bfloat16, 256): ROCmFlexConfig(64, 16, 1, 4, waves_per_eu=2),
            (torch.float16, 256): ROCmFlexConfig(64, 16, 1, 4, waves_per_eu=2),
        }

        # Selection is an exact match on the gfx target, so a target only gets
        # values that were measured on it. gfx numbers neither order by
        # capability nor identify the product line -- gfx1250 is MI450, a CDNA5
        # part -- so there is no direction along which tuning can be inherited.
        # Targets absent here fall back to the shared ROCm defaults below.
        self.flex_fwd_config_by_arch = {
            "gfx942": self.gfx942_default_flex_config,
            "gfx950": self.gfx950_default_flex_config,
        }
        self.flex_bwd_config_by_arch = {
            "gfx950": self.gfx950_default_flex_bwd_config,
        }

        self.flex_attn_fwd_autotune_configs: list[FlexConfig] = [
            ROCmFlexConfig(BLOCK1, BLOCK2, 1, w, kpack=default_kpack)
            for BLOCK1 in [16, 64, 128]
            for BLOCK2 in [16, 32, 64, 128]
            for w in [4, 8]
        ]

        self.flex_attn_bwd_autotune_configs: list[FlexBwDConfig] = [
            # See Note: flex bwd configs
            ROCmFlexBwDConfig(
                BLOCK1, BLOCK2, BLOCK2, BLOCK1, 1, w, mfma, kpack=default_kpack
            )
            for BLOCK1 in [16, 32, 64]
            for BLOCK2 in [32, 64, 128]
            for w in ([4, 8] if BLOCK1 >= 128 or BLOCK2 >= 128 else [4])
            for mfma in nonkdim_choices
            if BLOCK2 % BLOCK1 == 0
        ]

        self.flex_decode_autotune_configs: list[FlexDecodeConfig] = [
            ROCmFlexDecodeConfig(32, 1, 4, kpack=default_kpack),
            ROCmFlexDecodeConfig(64, 1, 4, kpack=default_kpack),
            ROCmFlexDecodeConfig(128, 1, 4, kpack=default_kpack),
            ROCmFlexDecodeConfig(32, 1, 8, kpack=default_kpack),
            ROCmFlexDecodeConfig(64, 1, 8, kpack=default_kpack),
            ROCmFlexDecodeConfig(128, 1, 8, kpack=default_kpack),
        ]

        self.exhaustive_flex_attn_fwd_configs: list[FlexConfig] = [
            ROCmFlexConfig(BLOCK_M, BLOCK_N, num_stages, num_warps, mfma, wpeu, kpack)
            for BLOCK_M in [16, 32, 64, 128]
            for BLOCK_N in [32, 64, 128]
            for num_stages in [1, 2]
            for num_warps in [2, 4, 8]
            for mfma in nonkdim_choices
            for wpeu in [0, int(8 // num_warps)]
            for kpack in kpack_choices
        ]

        self.exhaustive_flex_attn_bwd_configs: list[FlexBwDConfig] = [
            # See Note: flex bwd configs
            ROCmFlexBwDConfig(
                BLOCK_M1,
                BLOCK_N1,
                BLOCK_M2,
                BLOCK_N2,
                num_stages,
                num_warps,
                mfma,
                wpeu,
                kpack,
            )
            for BLOCK_M1 in [16, 32, 64, 128]
            for BLOCK_N1 in [16, 32, 64, 128]
            for BLOCK_M2 in [16, 32, 64, 128]
            for BLOCK_N2 in [16, 32, 64, 128]
            for num_stages in [1, 2]
            for num_warps in [2, 4, 8]
            for mfma in nonkdim_choices
            for wpeu in [0, int(8 // num_warps)]
            for kpack in kpack_choices
            if BLOCK_N1 % BLOCK_M1 == 0
            and BLOCK_M2 % BLOCK_N2 == 0  # kernel static assertions
        ]

        self.exhaustive_flex_decode_configs: list[FlexDecodeConfig] = [
            ROCmFlexDecodeConfig(
                block_n, num_stages, num_warps, mfma, wpeu, kpack=kpack
            )
            for block_n in [16, 32, 64, 128]
            for num_stages in [1, 2]
            for num_warps in [2, 4, 8]
            for mfma in nonkdim_choices
            for wpeu in [0, int(8 // num_warps)]
            for kpack in kpack_choices
        ]

    def preprocess_mm_configs(
        self,
        m: int,
        n: int,
        k: int,
        configs: list[BaseConfig],
        has_int8_tensor: bool = False,
        scale: float = 1.0,
        exclude: Callable[
            [sympy.Integer, sympy.Integer, sympy.Integer], bool
        ] = lambda m, n, k: False,
        dtype_size: int = 0,
        op_name: str = "mm",
        **kwargs,
    ) -> Generator[TritonConfig, None, None]:
        tdm_report: tuple[int, int, bool, bool] | None = None
        if self.uses_tdm_configs:
            # Validate before filtering: an already-empty pool would skip a
            # per-config check entirely and report success for bad metadata.
            a_row_major, b_row_major = _tdm_descriptor_orientation(kwargs)
            if dtype_size <= 0:
                raise AssertionError(
                    "TDM config filtering requires a positive dtype_size, "
                    f"got {dtype_size}"
                )
            candidate_count = len(configs)
            configs = _filter_tdm_descriptor_block_configs(
                configs,
                dtype_size,
                a_row_major=a_row_major,
                b_row_major=b_row_major,
            )
            tdm_report = (candidate_count, dtype_size, a_row_major, b_row_major)
            caller_exclude = exclude

            def tdm_exclude(
                block_m: sympy.Integer,
                block_n: sympy.Integer,
                block_k: sympy.Integer,
            ) -> bool:
                return not _tdm_descriptor_blocks_aligned(
                    block_m,
                    block_n,
                    block_k,
                    dtype_size,
                    a_row_major=a_row_major,
                    b_row_major=b_row_major,
                ) or caller_exclude(block_m, block_n, block_k)

            exclude = tdm_exclude

        scaled = super().preprocess_mm_configs(
            m,
            n,
            k,
            configs,
            has_int8_tensor,
            scale,
            exclude,
            dtype_size,
            op_name,
            **kwargs,
        )
        if tdm_report is None:
            return scaled
        return self._report_empty_tdm_pool(scaled, *tdm_report)

    @staticmethod
    def _report_empty_tdm_pool(
        configs: Generator[TritonConfig, None, None],
        candidate_count: int,
        dtype_size: int,
        a_row_major: bool,
        b_row_major: bool,
    ) -> Generator[TritonConfig, None, None]:
        """Report when preprocessing leaves a TDM template with no configs.

        Counted after scaling, not right after the block filter: scaling clamps
        block sizes to the shape hints and re-applies ``tdm_exclude``, so a
        config that passed at full size can still be dropped by a small K.
        """
        surviving = 0
        for triton_config in configs:
            surviving += 1
            yield triton_config
        if not surviving:
            # debug, not warning: an empty pool is expected for any shape whose
            # clamped block width misses the 128-byte policy, and the cause is
            # not necessarily alignment -- caller exclusions and the other
            # preprocessing stages can empty it too.
            log.debug(
                "TDM: preprocessing left no usable configs out of %d candidates "
                "(dtype_size=%d, a_row_major=%s, b_row_major=%s); this template "
                "contributes no autotuning choices",
                candidate_count,
                dtype_size,
                a_row_major,
                b_row_major,
            )

    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:
        """
        ROCm specific filtering
        """
        for c in configs:
            c.num_stages = self.default_num_stages
        return super()._filter_configs(configs)

    def _finalize_mm_configs(
        self,
        configs: list[BaseConfig],
        dtype_size: int = 0,
    ) -> Generator[TritonConfig, None, None]:
        """
        Finalizes configs after scaling, applying additional constraints.
        """
        used: OrderedSet[tuple[int | None, ...]] = OrderedSet()

        max_mm_configs = config.test_configs.max_mm_configs

        for conf in configs:
            # Each warp computes a 16x16 tile = 256 elements
            conf.num_warps = min(conf.num_warps, conf.block_m * conf.block_n // 256)

            # Defaults for AMD triton backend kern args if not set
            matrix_instr_nonkdim: int = getattr(conf, "matrix_instr_nonkdim", 16)
            waves_per_eu: int = getattr(conf, "waves_per_eu", 0)
            # Use explicit kpack if set, otherwise determine optimal value based on
            # architecture and BLOCK_K
            explicit_kpack = getattr(conf, "kpack", None)
            kpack: int = explicit_kpack or get_default_kpack(conf.block_k)
            kdim = mfma_kdim(dtype_size, matrix_instr_nonkdim)

            # Policy: mfma_kdim returns None for a dtype not in the CDNA MFMA
            # table (e.g. fp64, or an unspecified dtype_size=0). Without the true
            # MFMA K-extent we cannot decide whether a kpack pack underfills the
            # operand, so we skip the kpack underfill check rather than guessing
            # from matrix_instr_nonkdim (which over-prunes small-kdim dtypes).
            if kdim is None:
                underfills_mfma = False
            else:
                underfills_mfma = kpack > 1 and conf.block_k < kpack * kdim

            # A default kpack that would underfill is dropped to 1
            # so a valid config is emitted instead of being pruned. An explicitly
            # requested kpack that underfills is left to be pruned below.
            if explicit_kpack is None and underfills_mfma:
                kpack = 1
                underfills_mfma = False

            if matrix_instr_nonkdim != 0 and (
                conf.block_m % matrix_instr_nonkdim != 0
                or conf.block_n % matrix_instr_nonkdim != 0
                or underfills_mfma
            ):
                #  block_m and block_n must be a multiple of matrix_instr_nonkdim
                #  an explicitly requested kpack > 1 must supply kpack whole MFMA
                #  K-steps (kpack * kdim) or packing miscompiles
                continue

            # Construct key for finding duplicate configs
            key: tuple[int | None, ...] = (
                conf.block_m,
                conf.block_n,
                conf.block_k,
                conf.num_stages,
                conf.num_warps,
                waves_per_eu,
                matrix_instr_nonkdim,
                kpack,
                conf.hint_override,
            )

            # Check if gemm specific arg exists - add to key if does
            group_m = getattr(conf, "group_m", None)
            # AMD GPU crashes if group_m = 0
            if group_m is not None and group_m <= 0:
                group_m = 8
            if group_m is not None:
                key += (group_m,)

            if waves_per_eu != 0:
                waves_per_eu = int(8 // conf.num_warps)

            if key not in used and (
                max_mm_configs is None or len(used) < max_mm_configs
            ):
                used.add(key)
                kwargs = {
                    "BLOCK_M": conf.block_m,
                    "BLOCK_N": conf.block_n,
                    "BLOCK_K": conf.block_k,
                    "num_stages": conf.num_stages,
                    "num_warps": conf.num_warps,
                    "matrix_instr_nonkdim": matrix_instr_nonkdim,
                    "waves_per_eu": waves_per_eu,
                    "kpack": kpack,
                    "hint_override": conf.hint_override,
                }
                if group_m is not None:
                    kwargs["GROUP_M"] = group_m
                yield self.triton_config(**kwargs)

    def get_flex_attn_fwd_configs(
        self,
        head_dim: int,
        seq_len: sympy.Expr,
        dtype: Any,
        v_head_dim: int | None = None,
    ) -> list[FlexConfig]:
        flex_attn_fwd_configs: list[FlexConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_attn_fwd_configs
            flex_attn_fwd_configs += self.flex_attn_fwd_autotune_configs

        default_kpack = get_default_kpack()

        if head_dim <= 256:
            default_config = self._generic_flex_attn_fwd_config(dtype)
            if using_rocm_rdna3():
                sizevars = V.graph.sizevars
                if sizevars.statically_known_lt(seq_len, 128):
                    default_config = self.rdna3_short_seq_flex_config.get(
                        (dtype, head_dim), default_config
                    )
                elif sizevars.statically_known_lt(seq_len, 512):
                    default_config = self.rdna3_medium_seq_flex_config.get(
                        (dtype, head_dim), default_config
                    )
                else:
                    default_config = self.rdna3_default_flex_config.get(
                        (dtype, head_dim), default_config
                    )
            else:
                default_config = self.flex_fwd_config_by_arch.get(
                    rocm_gfx_arch(), {}
                ).get((dtype, head_dim), default_config)
        else:
            if dtype == torch.float32:
                default_config = ROCmFlexConfig(32, 16, 1, 4, kpack=default_kpack)
            else:
                default_config = ROCmFlexConfig(64, 32, 1, 4, kpack=default_kpack)

        if default_config not in flex_attn_fwd_configs:
            flex_attn_fwd_configs.append(default_config)

        return flex_attn_fwd_configs

    def _generic_flex_attn_fwd_config(self, dtype: Any) -> ROCmFlexConfig:
        """Forward default for head_dim <= 256 when the target has no table entry."""
        if dtype == torch.float32:
            return ROCmFlexConfig(64, 64, 1, 4, kpack=get_default_kpack())
        return ROCmFlexConfig(128, 64, 1, 4, kpack=get_default_kpack())

    def _origami_may_select_flex_attn(self) -> bool:
        """Origami replaces the DEFAULT pool, so use it only for in-tree
        heuristics. Customize configs by subclassing; changing
        flex_attn_fwd_autotune_configs or get_flex_attn_fwd_configs on an in-tree
        heuristic has no effect on problems Origami refines (patch rocm.origami
        to False instead)."""
        return type(self).__module__ == __name__

    def refine_flex_attn_fwd_configs(
        self,
        configs: list[FlexConfig],
        context: FlexAttentionConfigContext,
    ) -> list[FlexConfig]:
        """Use Origami to replace the dense DEFAULT pool on measured targets."""
        if (
            not _origami_enabled()
            or not config.max_autotune
            or config.max_autotune_flex_search_space != "DEFAULT"
            or not context.is_noop_block_mask
            or context.dtype not in (torch.float16, torch.bfloat16)
            or context.key_dtype != context.dtype
            or context.value_dtype != context.dtype
        ):
            return configs
        if not self._origami_may_select_flex_attn():
            return configs
        # Origami models the two GEMMs; score_mods that stream captured buffers
        # add memory traffic outside that model and are unmeasured.
        if context.score_mod_reads_buffers:
            return configs

        # Origami models dense row/column-major GEMMs, not padding or overlap.
        if not context.inputs_contiguous:
            return configs

        # The lowering always takes kpack, matrix_instr_nonkdim and waves_per_eu
        # from the config, so only these pins are honored.
        tuning_keys = ("BLOCK_M", "BLOCK_N", "num_stages", "num_warps")
        if any(
            key in context.kernel_options or f"fwd_{key}" in context.kernel_options
            for key in tuning_keys
        ):
            return configs

        raw_dims = (
            context.batch_size,
            context.kv_batch_size,
            context.num_heads,
            context.num_kv_heads,
            context.seq_len_q,
            context.seq_len_kv,
            context.qk_head_dim,
            context.v_head_dim,
        )
        if any(getattr(dim, "free_symbols", None) for dim in raw_dims):
            return configs
        (
            batch_size,
            kv_batch_size,
            num_heads,
            num_kv_heads,
            seq_len_q,
            seq_len_kv,
            qk_head_dim,
            v_head_dim,
        ) = (int(dim) for dim in raw_dims)
        device_index = (
            context.device.index
            if context.device.index is not None
            else torch.cuda.current_device()
        )
        properties = torch.cuda.get_device_properties(device_index)
        arch = properties.gcnArchName.split(":", 1)[0]
        target = _ORIGAMI_FLEX_TARGETS.get(arch)
        if target is None:
            return configs
        min_sequence_length = target.min_sequence_length.get(qk_head_dim)
        if (
            min_sequence_length is None
            or min(seq_len_q, seq_len_kv) < min_sequence_length
            or batch_size * num_heads < target.min_batch_heads
            or batch_size != kv_batch_size
            or qk_head_dim != v_head_dim
        ):
            return configs

        if _get_origami() is None:
            return configs

        candidate_tiles = tuple(
            dict.fromkeys(
                (candidate.block_m, candidate.block_n)
                for candidate in self.exhaustive_flex_attn_fwd_configs
            )
        )
        try:
            selected_tiles = _origami_flex_attention_tiles(
                batch_size * num_heads,
                seq_len_q,
                seq_len_kv,
                qk_head_dim,
                context.qk_head_dim_rounded,
                context.dtype,
                device_index,
                candidate_tiles,
                target.qk_topk,
                target.pv_topk,
            )
        except _ORIGAMI_ERRORS as err:
            _log_origami_fallback(err)
            counters["inductor"]["origami_fallback"] += 1
            return configs
        if not selected_tiles:
            counters["inductor"]["origami_fallback"] += 1
            torch._logging.warning_once(
                log,
                "No valid Origami FlexAttention tiles remain, falling back to the "
                "stock configs",
            )
            return configs

        # Build the safety config from the target's default table instead of
        # recovering it from `configs`: for D=32 the generic default is also
        # present in the autotune list.
        stock_default = self.flex_fwd_config_by_arch.get(arch, {}).get(
            (context.dtype, qk_head_dim)
        )
        if stock_default is None:
            stock_default = self._generic_flex_attn_fwd_config(context.dtype)
        # Origami has no stage/warp/MFMA/kpack model for this fused kernel, so
        # selected tiles take the target's measured stages and warps with
        # unconstrained occupancy. The autotuner keeps the exhaustive space's
        # MFMA and kpack variants.
        allowed_warps = (
            target.gqa_num_warps if num_heads != num_kv_heads else target.mha_num_warps
        )
        selected: list[FlexConfig] = [
            candidate
            for candidate in self.exhaustive_flex_attn_fwd_configs
            if isinstance(candidate, ROCmFlexConfig)
            and (candidate.block_m, candidate.block_n) in selected_tiles
            and candidate.num_stages == target.num_stages
            and candidate.num_warps in allowed_warps
            and candidate.waves_per_eu == 0
        ]
        # Keep the stock architecture default even when Origami did not select
        # its tile (or when its generic D=32 form uses a different stage count).
        if stock_default not in selected:
            selected.append(stock_default)
        log.debug(
            "Origami selected FlexAttention tiles %s (%d configs)",
            selected_tiles,
            len(selected),
        )
        return selected

    def get_flex_attn_bwd_configs(
        self, head_dim: int, dtype: Any, v_head_dim: int | None = None
    ) -> list[FlexBwDConfig]:
        flex_attn_bwd_configs: list[FlexBwDConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_attn_bwd_configs
            flex_attn_bwd_configs += self.flex_attn_bwd_autotune_configs

        default_kpack = get_default_kpack()
        arch_bwd_config = self.flex_bwd_config_by_arch.get(rocm_gfx_arch(), {}).get(
            (dtype, head_dim)
        )
        if dtype == torch.float32:
            default_config = ROCmFlexBwDConfig(
                16, 16, 16, 16, 1, 4, kpack=default_kpack
            )
        elif arch_bwd_config is not None:
            default_config = arch_bwd_config
        elif head_dim <= 256:
            if head_dim == 64:
                default_config = ROCmFlexBwDConfig(
                    64, 64, 64, 64, 1, 4, kpack=default_kpack
                )
            elif head_dim == 128:
                default_config = ROCmFlexBwDConfig(
                    64, 128, 128, 64, 1, 4, kpack=default_kpack
                )
            else:
                default_config = ROCmFlexBwDConfig(
                    64, 64, 64, 64, 1, 4, kpack=default_kpack
                )
        else:
            default_config = ROCmFlexBwDConfig(
                16, 16, 16, 16, 1, 4, kpack=default_kpack
            )

        if default_config not in flex_attn_bwd_configs:
            flex_attn_bwd_configs.append(default_config)

        return flex_attn_bwd_configs

    def get_flex_decode_configs(
        self, head_dim: int, dtype: Any
    ) -> list[FlexDecodeConfig]:
        flex_decode_configs: list[FlexDecodeConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_decode_configs
            flex_decode_configs += self.flex_decode_autotune_configs

        default_kpack = get_default_kpack()
        default_config = ROCmFlexDecodeConfig(64, 1, 4, kpack=default_kpack)

        if default_config not in flex_decode_configs:
            flex_decode_configs.append(default_config)

        return flex_decode_configs


class XPUConfigHeuristic(BaseConfigHeuristic):
    """
    Placeholder child class for Intel GPU specific overrides.
    """

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = self.mm_configs + [
            GemmConfig(32, 64, 128, 2, 2),
            GemmConfig(64, 64, 32, 2, 8),
        ]
        # Xe2 (BMG) tile pools of the XPU descriptor mm templates.
        self.xpu_persistent_configs: list[BaseConfig] = [
            GemmConfig(16, 512, 64, 2, 8),
            GemmConfig(32, 256, 32, 2, 16),
            GemmConfig(32, 256, 128, 3, 32),
            GemmConfig(128, 128, 64, 2, 16),
            GemmConfig(128, 128, 64, 3, 16),
            GemmConfig(128, 128, 64, 3, 32),
            GemmConfig(128, 128, 128, 2, 16),
            GemmConfig(128, 256, 16, 4, 32),
            GemmConfig(128, 256, 32, 3, 32),
            GemmConfig(128, 256, 64, 2, 32),
            GemmConfig(128, 512, 32, 2, 32),
            GemmConfig(128, 512, 32, 3, 32),
            GemmConfig(128, 512, 32, 4, 32),
            GemmConfig(256, 128, 64, 2, 32),
            GemmConfig(256, 256, 32, 5, 32),
            GemmConfig(512, 128, 32, 1, 32),
        ]
        self.xpu_non_persistent_configs: list[BaseConfig] = [
            GemmConfig(4, 512, 256, 1, 8),
            GemmConfig(8, 128, 32, 2, 4),
            GemmConfig(8, 256, 128, 3, 8),
            GemmConfig(16, 64, 64, 4, 4),
            GemmConfig(16, 128, 64, 4, 8),
            GemmConfig(32, 128, 64, 3, 16),
            GemmConfig(32, 256, 64, 1, 8),
            GemmConfig(32, 512, 128, 1, 16),
            GemmConfig(64, 64, 64, 2, 16),
            # The pool above tops out at BM=64, which leaves the mid-M range
            # (M in the low hundreds) with no wide tile at all. Measured on
            # bmm(32x381x200, 32x200x1600): the pool's best is
            # (32,256,64,1,8) at 238.5us, while (128,128,32,2,8) reaches
            # 159.7us -- 1.49x, and it also wins 7 of the 24 workload bmm
            # shapes. (128,256,32,2,16) is the runner-up on the same shape
            # (171.0us) and wins 3. (64,128,64,2,16) is the sweep winner on
            # three mm/addmm shapes where the pool only has BN=64.
            GemmConfig(128, 128, 32, 2, 8),
            GemmConfig(128, 256, 32, 2, 16),
            GemmConfig(64, 128, 64, 2, 16),
        ]
        # For small M*N with a long K, where the tiles alone cannot fill the Xe
        # cores: each tile is split across `split_k` work-groups and the partials
        # are reduced in-kernel through a workspace.
        self.xpu_non_persistent_split_k_configs: list[BaseConfig] = [
            XPUGemmConfig(16, 128, 64, 2, 8, split_k=2),
            XPUGemmConfig(64, 64, 32, 2, 8, split_k=4),
            XPUGemmConfig(64, 128, 64, 2, 8, split_k=4),
            XPUGemmConfig(128, 64, 64, 2, 8, split_k=4),
            XPUGemmConfig(128, 64, 64, 2, 16, split_k=2),
        ]
        # Xe2 (BMG) tiles of the persistent XPU grouped mm template.
        self.xpu_grouped_mm_configs: list[BaseConfig] = [
            GemmConfig(256, 256, 32, 2, 32),
            GemmConfig(256, 256, 32, 3, 32),
            GemmConfig(256, 256, 32, 5, 32),
            GemmConfig(256, 128, 64, 2, 32),
            GemmConfig(128, 256, 64, 2, 32),
            GemmConfig(64, 512, 64, 2, 32),
            GemmConfig(64, 256, 64, 2, 16),
            GemmConfig(32, 256, 32, 2, 16),
            GemmConfig(32, 128, 64, 3, 16),
            GemmConfig(16, 256, 64, 3, 8),
        ]
        # Appended when the output has at most 2^20 elements (L2-resident).
        self.xpu_grouped_mm_small_problem_configs: list[BaseConfig] = [
            GemmConfig(64, 256, 64, 2, 32),
            GemmConfig(64, 128, 32, 2, 16),
            GemmConfig(64, 64, 128, 2, 16),
            GemmConfig(64, 64, 64, 2, 16),
        ]
        self.xpu_default_flex_config = {
            (torch.float32, 64): FlexConfig(128, 32, 1, 16),
            (torch.float32, 128): FlexConfig(128, 32, 1, 16),
            (torch.float32, 256): FlexConfig(64, 16, 1, 8),
            (torch.bfloat16, 64): FlexConfig(128, 64, 1, 16),
            (torch.bfloat16, 128): FlexConfig(128, 64, 1, 16),
            (torch.bfloat16, 256): FlexConfig(32, 64, 1, 4),
            (torch.float16, 64): FlexConfig(128, 64, 1, 16),
            (torch.float16, 128): FlexConfig(128, 64, 1, 16),
            (torch.float16, 256): FlexConfig(32, 64, 1, 4),
        }
        self.flex_attn_fwd_autotune_configs: list[FlexConfig] = [
            FlexConfig(32, 16, 2, 4),
            FlexConfig(128, 64, 2, 16),
            FlexConfig(128, 64, 2, 8),
            FlexConfig(128, 32, 2, 16),
            FlexConfig(128, 32, 2, 8),
        ]
        self.flex_attn_bwd_autotune_configs: list[FlexBwDConfig] = [
            FlexBwDConfig(32, 32, 32, 32, 2, 4),
            FlexBwDConfig(64, 64, 64, 64, 2, 4),
        ]
        self.flex_decode_autotune_configs: list[FlexDecodeConfig] = []

        if not bool(os.getenv("CI")):
            self.flex_attn_bwd_autotune_configs += [
                # See Note: flex bwd configs
                FlexBwDConfig(BLOCK1, BLOCK2, BLOCK2, BLOCK1, s, w)
                for BLOCK1 in [32, 64]
                for BLOCK2 in [32, 64, 128]
                for s in [1, 3, 4, 5]  # num_stages
                for w in ([4, 8] if BLOCK1 >= 128 or BLOCK2 >= 128 else [4])
                if BLOCK2 % BLOCK1 == 0
            ]
            self.flex_decode_autotune_configs += [
                FlexDecodeConfig(32, 1, 2),
                FlexDecodeConfig(32, 1, 1),
                FlexDecodeConfig(32, 2, 2),
                FlexDecodeConfig(32, 2, 1),
                FlexDecodeConfig(64, 1, 2),
                FlexDecodeConfig(64, 1, 1),
                FlexDecodeConfig(64, 2, 2),
                FlexDecodeConfig(64, 2, 1),
            ]

    def get_flex_attn_fwd_configs(
        self,
        head_dim: int,
        seq_len: sympy.Expr,
        dtype: Any,
        v_head_dim: int | None = None,
    ) -> list[FlexConfig]:
        flex_attn_fwd_configs: list[FlexConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_attn_fwd_configs
            flex_attn_fwd_configs += self.flex_attn_fwd_autotune_configs

        if head_dim <= 256:
            if dtype == torch.float32:
                default_config = FlexConfig(64, 64, 1, 8)
            else:
                default_config = FlexConfig(128, 64, 1, 16)
            default_config = self.xpu_default_flex_config.get(
                (dtype, head_dim), default_config
            )
        else:
            if dtype == torch.float32:
                default_config = FlexConfig(32, 16, 1, 4)
            else:
                default_config = FlexConfig(64, 32, 1, 8)

        if default_config not in flex_attn_fwd_configs:
            flex_attn_fwd_configs.append(default_config)

        return flex_attn_fwd_configs

    def get_flex_attn_bwd_configs(
        self, head_dim: int, dtype: Any, v_head_dim: int | None = None
    ) -> list[FlexBwDConfig]:
        flex_attn_bwd_configs: list[FlexBwDConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_attn_bwd_configs
            flex_attn_bwd_configs += self.flex_attn_bwd_autotune_configs

        if dtype == torch.float32:
            default_config = FlexBwDConfig(16, 16, 16, 16, 1, 4)
        elif head_dim <= 256:
            if head_dim == 64:
                default_config = FlexBwDConfig(64, 64, 64, 64, 1, 8)
            elif head_dim == 128:
                default_config = FlexBwDConfig(64, 64, 64, 64, 1, 8)
            else:
                default_config = FlexBwDConfig(64, 64, 64, 64, 1, 8)
        else:  # modest hardware or extremely large head_dim
            default_config = FlexBwDConfig(16, 16, 16, 16, 1, 4)

        if default_config not in flex_attn_bwd_configs:
            flex_attn_bwd_configs.append(default_config)

        return flex_attn_bwd_configs

    def get_flex_decode_configs(
        self, head_dim: int, dtype: Any
    ) -> list[FlexDecodeConfig]:
        flex_decode_configs: list[FlexDecodeConfig] = []

        if config.max_autotune:
            if config.max_autotune_flex_search_space == "EXHAUSTIVE":
                return self.exhaustive_flex_decode_configs
            flex_decode_configs += self.flex_decode_autotune_configs

        default_config = FlexDecodeConfig(64, 1, 2)

        if default_config not in flex_decode_configs:
            flex_decode_configs.append(default_config)

        return flex_decode_configs


class MTIAConfigHeuristic(BaseConfigHeuristic):
    """
    Placeholder child class for MTIA specific overrides.
    """


# Template-specific mixin classes
def _bounded_range_spans(dim: Any, threshold: int) -> bool:
    """Whether dim has a finite upper bound and its range spans threshold."""
    vr = V.graph.sizevars.shape_env.bound_sympy(sympy.sympify(dim))
    return vr.upper not in (int_oo, sympy.oo) and vr.lower < threshold <= vr.upper


def _cuda_tf32_major(device: torch.device) -> int | None:
    """Compute capability major of device if it supports TF32, else None.

    Reads the GEMM's device; torch.cuda.is_tf32_supported() reads the current one.
    """
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        supported = any(arch in props.gcnArchName for arch in ("gfx94", "gfx95"))
    else:
        supported = props.major >= 8
    return props.major if supported else None


def mm_allow_tf32(
    m: Any,
    n: Any,
    k: Any,
    device: torch.device | str | None,
    dtype: torch.dtype | None = None,
    *,
    batched: bool = False,
) -> bool:
    """Whether a Triton GEMM template should use TF32, matching eager matmul.

    ``batched`` selects the bmm/baddbmm thresholds.
    """
    if isinstance(device, str):
        device = torch.device(device)
    device_type = device.type if device is not None else None
    allow_tf32 = False
    if isinstance(device_type, str):
        try:
            iface = get_interface_for_device(device_type)
        except NotImplementedError:
            iface = None
        else:
            allow_tf32 = bool(iface.allow_tf32())
    if device_type == "cuda" and allow_tf32:
        # Match when cuBLAS uses TF32. SM10x, measured on B200 with cuBLAS 12.8.5.5
        # and 13.1.1.3 (no version gate): M >= 17 and min(N, K) >= 16 (64 for
        # batched GEMMs, whose cuBLAS choice depends on layout), or M == 16 and
        # min(N, K) >= 512, kept from H100 though cuBLAS runs a few such M == 16
        # layouts in fp32. Other GPUs, including the unmeasured SM11x/SM12x, keep
        # the H100-derived rule.
        # Only fp32 dots read ALLOW_TF32. Backed dynamic dims follow their hint
        # and get a guard; unbacked dims, AOT mode (no runtime guard check),
        # dims whose bounded range spans a threshold, and dims under a user
        # min/max (a guard would narrow the user's range) need a proof.
        tf32_major = (
            _cuda_tf32_major(device)
            if dtype == torch.float32 and device is not None
            else None
        )
        fp32_tf32 = tf32_major is not None
        if not torch.version.hip and tf32_major == 10:
            min_nk = 64 if batched else 16
            thresholds = [
                (m, 16),
                (m, 17),
                (n, min_nk),
                (k, min_nk),
                (n, 512),
                (k, 512),
            ]
            size_threshold = sympy.And(
                sympy.Ge(m, 16),
                sympy.Ge(n, min_nk),
                sympy.Ge(k, min_nk),
                sympy.Or(
                    sympy.Ge(m, 17), sympy.And(sympy.Ge(n, 512), sympy.Ge(k, 512))
                ),
            )
        else:
            thresholds = [(m, 16), (n, 512), (k, 512)]
            size_threshold = sympy.And(*(sympy.Ge(d, t) for d, t in thresholds))
        if (
            not fp32_tf32
            or V.graph.aot_mode
            or any(_bounded_range_spans(d, t) for d, t in thresholds)
            or has_strict_constraint([d for d, _ in thresholds])
        ):
            return V.graph.sizevars.statically_known_true(size_threshold)
        return bool(V.graph.sizevars.guard_or_false(size_threshold))
    return allow_tf32


def blackwell_tma_mma_layout_supported(
    dtype: torch.dtype,
    allow_tf32: bool,
    a_row_major: bool,
    block_m: int,
) -> bool:
    """Whether the Blackwell TMA GEMM templates can lower this A operand layout.

    tcgen05.mma does not support transposed FP32 operands in shared memory.
    With the layouts emitted by the Blackwell persistent-TMA mm template and
    the decompose-K partial-BMM template, the unsupported case is a transposed
    (column-major) A operand with TF32 enabled and BLOCK_M > 32. BLOCK_M=32
    and either orientation of B use supported MMA layouts.
    """
    return not (
        dtype == torch.float32 and allow_tf32 and not a_row_major and block_m > 32
    )


class MMTemplateConfigMixin(GemmMaxAutotuneTemplateConfigHeuristics):
    """
    Mixin class that converts config lists to template kwargs.
    This handles the logic that was previously in choices.get_mm_configs.

    This mixin expects to be used with BaseConfigHeuristic or its subclasses.
    """

    # Type annotations to ensure the mixin works with BaseConfigHeuristic
    get_mm_configs: Callable[[], partial[Generator[TritonConfig, None, None]]]
    get_exhaustive_mm_configs: Callable[
        [], partial[Generator[TritonConfig, None, None]]
    ]
    _filter_configs: Callable[[list[BaseConfig]], list[BaseConfig]]
    # Provided by ROCmConfigHeuristic / BaseConfigHeuristic when this mixin is
    # combined with a backend heuristic. Annotated here so type-checkers see the
    # attributes used by the origami branch in _get_template_configs_impl.
    default_num_stages: int
    exhaustive_configs: list[BaseConfig]
    uses_tdm_configs: bool
    blackwell_persistent_mm_configs: list[BaseConfig]
    _get_exceeding_shared_memory_checker: Callable[
        [bool, int], Callable[[BaseConfig, int], bool] | None
    ]
    preprocess_mm_configs: Callable[..., Generator[TritonConfig, None, None]]

    # Whether to render the K loop ascending (range(0, tl.cdiv(K, BLOCK_K)))
    # instead of descending (range(K, 0, -BLOCK_K)). XPU's Triton->SPIR-V
    # backend miscompiles the descending form when the loop runs more than one
    # iteration, so the XPU heuristics set this to True. Off XPU the flag stays
    # False and ASCENDING_K is never injected (see get_extra_kwargs), so those
    # kernels are unaffected.
    ascending_k: bool = False

    def _allow_tf32(self, kernel_inputs: KernelInputs, op_name: str) -> bool:
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError(f"Expected MMKernelInputs, got {type(kernel_inputs)}")
        m, n, k = kernel_inputs.mnk_symbolic()
        dtype = kernel_inputs.mat1mat2()[0].get_dtype()
        # Skip the gate (and its guard) when this template yields no configs.
        batched = op_name in ("bmm", "baddbmm")
        return self.should_run(kernel_inputs) and mm_allow_tf32(
            m, n, k, kernel_inputs.device(), dtype, batched=batched
        )

    def get_extra_kwargs(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> dict[str, Any]:
        extra_kwargs = {
            "ALLOW_TF32": self._allow_tf32(kernel_inputs, op_name),
        }
        # Scoped to XPU (self.ascending_k) and to the templates that reference
        # the key. The mm/addmm/... ops via mm_template are excluded because
        # triton_mm.py.jinja already renders ascending unconditionally.
        if self.ascending_k and op_name in ("bmm", "baddbmm", "mm_plus_mm"):
            extra_kwargs["ASCENDING_K"] = True
        return extra_kwargs

    def _valid(self, kernel_inputs: KernelInputs) -> bool:
        return True

    def _get_config_generator(
        self,
    ) -> partial[Generator[TritonConfig, None, None]]:
        """
        Get the appropriate config generator based on search space.
        Can be overridden by subclasses for template-specific behavior.
        """
        # Handle exhaustive search case
        if config.max_autotune_gemm_search_space == "EXHAUSTIVE":
            return self.get_exhaustive_mm_configs()
        else:
            return self.get_mm_configs()

    def _origami_may_select(self) -> bool:
        """Origami replaces the regular configs, so use it only for in-tree
        heuristics and not when max_mm_configs is set. Customize configs by
        subclassing; setting mm_configs on an in-tree instance has no effect while
        Origami is on (patch rocm.origami to False instead). Origami configs carry
        no hint_override, so multi_kernel_hints also uses the regular configs."""
        return (
            type(self).__module__ == __name__
            and config.test_configs.max_mm_configs is None
            and not config.multi_kernel_hints
        )

    def _origami_select_configs(
        self,
        origami_module: Any,
        allcfgs: Any,
        m: Any,
        n: Any,
        k: Any,
        dtype: Any,
        device: Any,
        a_stride: Any,
        b_stride: Any,
    ) -> tuple[list[BaseConfig], dict[tuple[int, int, int, int], tuple[Any, Any]]]:
        """Origami's picks, plus (occupancy, group_m) per (tile, occupancy) key.

        Raises whatever Origami raises; the caller falls back on _ORIGAMI_ERRORS.
        """
        selector = origami_module.OrigamiMatmulSelector(
            allcfgs,
            m,
            n,
            k,
            dtype,
            dtype,
            dtype,
            device,
            a_stride,
            b_stride,
        )
        # _origami_{problem,hardware,configs} wrap the private attrs;
        # see TODO at top of file for the upstream-API migration plan.
        problem = _origami_problem(selector)
        hardware = _origami_hardware(selector)
        # The generated pool carries several entries per (tile, occupancy)
        # that differ only in fields the perf model does not read, so they
        # score identically and a raw top-K spends most of its budget
        # re-returning the same configs (#208663). select_topk_configs ranks
        # the list it is given, so dedup the pool by (tile, occupancy) first.
        # Dropping the repeats discards their other config_t fields; that is
        # lossless for the model's ranking while equal (tile, occupancy)
        # entries score equally, which test_origami_topk_dedups_duplicate_
        # pool_entries pins (grid/workgroup mapping on the survivor is not
        # pinned; it only affects performance).
        unique_cfgs: list[Any] = []
        pool_seen: OrderedSet[tuple[int, int, int, int]] = OrderedSet()
        for cfg in _origami_configs(selector):
            pool_key = (cfg.mt.m, cfg.mt.n, cfg.mt.k, cfg.occupancy)
            if pool_key not in pool_seen:
                pool_seen.add(pool_key)
                unique_cfgs.append(cfg)
        topk_results = origami_module.select_topk_configs(
            problem,
            hardware,
            unique_cfgs,
            config.rocm.origami_topk,
        )

        # Each distinct (tile, occupancy) pick becomes its own autotune
        # choice: occupancy (waves_per_eu) variants of one tile measure
        # differently (#208663's wins come from benchmarking them), so
        # autotune must see all of them. The occupancy rides on the config
        # as waves_per_eu, which keys origami_params below and survives
        # _filter_configs (in-tree filters rewrite num_stages in place or
        # drop whole configs, never rebuild). The seen
        # guard keeps duplicate top-K entries from emitting the same kernel
        # twice.
        seen: OrderedSet[tuple[int, int, int, int]] = OrderedSet()
        origami_configs: list[BaseConfig] = []
        # (tile, occupancy) key -> (occupancy, group_m) for filtered configs.
        origami_params: dict[tuple[int, int, int, int], tuple[Any, Any]] = {}
        try:
            warp_size = DeviceProperties.create(device).warp_size or 64
        except (RuntimeError, AttributeError) as e:
            # Fall back to the standard warp size if device properties are unavailable.
            torch._logging.warning_once(
                log, "Failed to get device warp size (%s); using 64.", type(e).__name__
            )
            warp_size = 64
        for result in topk_results:
            cfg = result.config
            key = (cfg.mt.m, cfg.mt.n, cfg.mt.k, cfg.occupancy)
            if key in seen:
                continue
            seen.add(key)
            grid = origami_module.select_grid_size(
                problem,
                hardware,
                cfg,
                origami_module.grid_selection_t.data_parallel,
                hardware.N_CU,
            )
            wgm_result = origami_module.select_workgroup_mapping(
                problem, hardware, cfg, grid
            )
            # One MFMA per warp, capped at 2 * parallel_mi_cu.
            tile_area = cfg.mt.m * cfg.mt.n
            max_warps = 2 * hardware.parallel_mi_cu
            # mfma_dim from origami hardware object; fall back to 16.
            mfma_dim = getattr(hardware, "mfma_m", 16)
            num_warps = min(
                max_warps,
                max(1, tile_area // (mfma_dim * warp_size)),
            )
            # ROCmConfigHeuristic._filter_configs normalizes num_stages to
            # self.default_num_stages, so seed with that value to keep the
            # in-flight GemmConfig consistent with the post-filter state.
            base_config = ROCmGemmConfig(
                block_m=cfg.mt.m,
                block_n=cfg.mt.n,
                block_k=cfg.mt.k,
                num_stages=self.default_num_stages,
                num_warps=num_warps,
                group_m=wgm_result.wgm,
                waves_per_eu=cfg.occupancy,
            )
            origami_configs.append(base_config)
            origami_params[_origami_config_key(base_config)] = (
                cfg.occupancy,
                wgm_result.wgm,
            )
        return origami_configs, origami_params

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Convert config lists to template kwargs.
        This replaces the logic from choices.get_mm_configs and inlines mm_options.
        """
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError(f"{self.__class__.__name__} requires MMKernelInputs")
        input_nodes = kernel_inputs.nodes()
        if len(input_nodes) < 2:
            raise ValueError(f"Need at least 2 input tensors, got {len(input_nodes)}")
        if not self._valid(kernel_inputs):
            return

        # Extract M, N, K from kernel_inputs
        m, n, k = kernel_inputs.mnk_symbolic()

        # Extract dtype and device_type from kernel_inputs
        dtype = kernel_inputs.dtype()
        # Get the appropriate config generator
        configs = self._get_config_generator()
        # origami is a C++ perf model that requires concrete m, n, k; feeding it
        # sympy symbols (dynamic shapes, e.g. torch.cat with k=s0+s1) yields no
        # usable selection, so restrict origami to fully static problems and let
        # symbolic shapes fall through to the regular config generator below.
        mnk_static = all(not getattr(x, "free_symbols", None) for x in (m, n, k))
        # Debug-only logs: check the log level first so they import origami only
        # when debug logging is on.
        log_origami_skip = log.isEnabledFor(logging.DEBUG) and _origami_enabled()
        if (
            log_origami_skip
            and not mnk_static
            and config.max_autotune_gemm_search_space == "DEFAULT"
            and _get_origami() is not None
        ):
            log.debug("Origami skipped: symbolic m/n/k, using regular config generator")
        if (
            log_origami_skip
            and config.max_autotune_gemm_search_space == "DEFAULT"
            and not self._origami_may_select()
            and _get_origami() is not None
        ):
            log.debug(
                "Origami skipped: %s is not an in-tree heuristic, or max_mm_configs "
                "or multi_kernel_hints is set",
                type(self).__name__,
            )
        # `_get_origami()` imports rocm-origami on first use (None if unusable);
        # `_origami_enabled()` checks config.rocm.origami at call time so that
        # config.patch({"rocm.origami": False}) disables the origami path even
        # after the module has been imported.
        if (
            _origami_enabled()
            and self._origami_may_select()
            and config.max_autotune_gemm_search_space == "DEFAULT"
            and mnk_static
            and _get_origami() is not None
        ):
            # Extract device and strides for origami GEMM
            device = kernel_inputs.device()
            strides = kernel_inputs.strides_symbolic()
            a_stride = strides[kernel_inputs._mat1_idx]
            b_stride = strides[kernel_inputs._mat2_idx]
            # Pre-filter exhaustive_configs against LDS BEFORE origami sees them.
            # Origami otherwise ranks LDS-busting tiles in its top-K and we'd
            # have to drop its best picks at compile time (Triton OutOfResources
            # is not always caught on the HIP backend). Check against
            # self.default_num_stages because ROCmConfigHeuristic._filter_configs
            # normalizes num_stages to that value downstream.
            lds_check = self._get_exceeding_shared_memory_checker(False, 0)
            exhaustive = self.exhaustive_configs
            if lds_check is not None:
                exhaustive = [
                    c
                    for c in self.exhaustive_configs
                    if not lds_check(
                        dataclasses.replace(c, num_stages=self.default_num_stages),
                        dtype.itemsize,
                    )
                ]
                pruned = len(self.exhaustive_configs) - len(exhaustive)
                if pruned:
                    log.info(
                        "Origami: pruned %d/%d exhaustive configs "
                        "exceeding LDS for dtype %s",
                        pruned,
                        len(self.exhaustive_configs),
                        dtype,
                    )
            allcfgs = self.preprocess_mm_configs(
                m,
                n,
                k,
                configs=exhaustive,
                dtype_size=dtype.itemsize,
                op_name=op_name,
                **kwargs,
            )
            try:
                origami_configs, origami_triton_configs = self._origami_select_configs(
                    _get_origami(),
                    allcfgs,
                    m,
                    n,
                    k,
                    dtype,
                    device,
                    a_stride,
                    b_stride,
                )
                origami_error = False
            except _ORIGAMI_ERRORS as err:
                # This also covers Inductor's own code in the helper (num_warps math,
                # GemmConfig build): a ValueError/TypeError/RuntimeError/AttributeError
                # bug there falls back and is counted instead of failing the compile.
                _log_origami_fallback(err)
                origami_error = True
                origami_configs, origami_triton_configs = [], {}

            # Revalidate the reconstructed Origami tiles. The candidate pool was
            # filtered above, but selected results are rebuilt as ROCmGemmConfig objects.
            if self.uses_tdm_configs:
                a_row_major, b_row_major = _tdm_descriptor_orientation(kwargs)
                origami_config_count = len(origami_configs)
                origami_configs = _filter_tdm_descriptor_block_configs(
                    origami_configs,
                    dtype.itemsize,
                    a_row_major=a_row_major,
                    b_row_major=b_row_major,
                )
                pruned = origami_config_count - len(origami_configs)
                if pruned:
                    log.info(
                        "Origami: pruned %d/%d selected configs failing "
                        "TDM descriptor alignment",
                        pruned,
                        origami_config_count,
                    )

            # Apply backend filters (max block size, memory constraints, etc.).
            # LDS-overflow prune already happened upstream against
            # self.exhaustive_configs before origami selection.
            filtered_configs = self._filter_configs(origami_configs)

            # Use Origami's picks. Defensive: in-tree filters never change block
            # sizes, but if no pick survives filtering and lookup, fall back.
            yielded = False
            # Convert filtered configs to template kwargs and yield
            for filtered_config in filtered_configs:
                # Retrieve stored origami parameters using stable config key
                config_key = _origami_config_key(filtered_config)
                origami_params = origami_triton_configs.get(config_key)
                if origami_params is None:
                    # Debug only: if every lookup misses, the fallback below bumps the
                    # origami_fallback counter (and warns once per process).
                    log.debug(
                        "Config lookup failed for %s. "
                        "This may indicate a config rebuilding issue in _filter_configs.",
                        config_key,
                    )
                    continue
                occupancy, group_m = origami_params

                # Create TritonConfig from filtered config
                triton_config = self.triton_config(  # pyright: ignore[attr-defined]
                    num_stages=filtered_config.num_stages,
                    num_warps=filtered_config.num_warps,
                    BLOCK_M=filtered_config.block_m,
                    BLOCK_N=filtered_config.block_n,
                    BLOCK_K=filtered_config.block_k,
                    GROUP_M=group_m,
                    waves_per_eu=occupancy,
                )
                template_kwargs = self._convert_config_to_template_kwargs(
                    triton_config,
                    m,
                    n,
                    k,
                    kernel_inputs.out_dtype(),
                )
                yielded = True
                yield template_kwargs
            if not yielded:
                # No valid Origami configs remain; fall back to the regular generator.
                counters["inductor"]["origami_fallback"] += 1
                if not origami_error:
                    torch._logging.warning_once(
                        log,
                        "No valid Origami configs remain, falling back to regular config generator",
                    )
                for c in configs(
                    m,
                    n,
                    k,
                    dtype_size=dtype.itemsize,
                    op_name=op_name,
                    **kwargs,
                ):
                    template_kwargs = self._convert_config_to_template_kwargs(
                        c,
                        m,
                        n,
                        k,
                        kernel_inputs.out_dtype(),
                    )
                    yield template_kwargs

        else:
            # Notice that origami is idle under the EXHAUSTIVE search space
            # (info level, once per process; see _log_origami_exhaustive_notice).
            if (
                IS_ROCM
                and _origami_enabled()
                and config.max_autotune_gemm_search_space == "EXHAUSTIVE"
            ):
                _log_origami_exhaustive_notice()
            for c in configs(
                m,
                n,
                k,
                dtype_size=dtype.itemsize,
                op_name=op_name,
                **kwargs,
            ):
                template_kwargs = self._convert_config_to_template_kwargs(
                    c,
                    m,
                    n,
                    k,
                    kernel_inputs.out_dtype(),
                )
                yield template_kwargs

    def _convert_config_to_template_kwargs(
        self,
        triton_config: TritonConfig,
        m: sympy.Integer | sympy.Symbol,
        n: sympy.Integer | sympy.Symbol,
        k: sympy.Integer | sympy.Symbol,
        out_dtype: torch.dtype,
    ) -> dict[str, Any]:
        """
        Convert triton config to template kwargs.
        Moved from mm_common.mm_options.
        """
        # Calculate EVEN_K symbolic. (It isn't worth guarding on this)
        even_k_symbolic = sympy.Eq(Mod(k, triton_config.kwargs["BLOCK_K"]), 0)
        even_k_symbolic = V.graph.sizevars.statically_known_true(even_k_symbolic)

        # Build options dict

        options_dict = dict(
            EVEN_K=even_k_symbolic,
            USE_FAST_ACCUM=False,  # Option for _scaled_mm
            ACC_TYPE=self._get_acc_type(out_dtype),
            num_stages=triton_config.num_stages,
            num_warps=triton_config.num_warps,
            **triton_config.kwargs,
        )

        # If GROUP_M not specified then default to 8
        if "GROUP_M" not in triton_config.kwargs:
            group_m = triton_config.kwargs.get("GROUP_M", 8)
            options_dict["GROUP_M"] = group_m

        return options_dict

    @staticmethod
    def _dtype_to_triton(dtype: torch.dtype) -> str:
        """Convert a torch dtype to a triton type string."""
        return triton_type(dtype)

    def _get_acc_type(self, dtype: torch.dtype) -> str:
        """
        Get accumulator type for the given dtype.
        Moved from mm_common.acc_type.
        """
        if dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float8_e4m3fnuz,
            torch.float8_e4m3fn,
        ):
            return "tl.float32"
        return self._dtype_to_triton(dtype)


# INT8 specific mixin to filter correctly
class INT8MMTemplateConfigMixin(MMTemplateConfigMixin):
    """
    Ensure that we feed in has_int8_tensor=True
    """

    def __init__(self) -> None:
        super().__init__()
        self.has_int8_tensor = True


# MMPlusMM specific mixin to avoid running _scale_mm_configs
class MMPlusMMTemplateConfigMixin(MMTemplateConfigMixin):
    """
    Ensure that _should_scale_configs is False
    """

    # TODO(coconutruben): remove this once all tests work
    # with proper scaling on mm_plus_mm
    def __init__(self) -> None:
        super().__init__()
        self.should_scale_configs = False

    def preprocess_mm_configs(
        self,
        m: int,
        n: int,
        k: int,
        configs: list[BaseConfig],
        has_int8_tensor: bool = False,
        scale: float = 1.0,
        exclude: Callable[
            [sympy.Integer, sympy.Integer, sympy.Integer], bool
        ] = lambda m, n, k: False,
        dtype_size: int = 0,
        op_name: str = "mm",
        **kwargs,
    ) -> Generator[TritonConfig, None, None]:
        configs = [
            c for c in configs if V.graph.sizevars.statically_known_lt(c.block_k, k)
        ]
        return super().preprocess_mm_configs(
            m,
            n,
            k,
            configs=configs,
            has_int8_tensor=has_int8_tensor,
            scale=scale,
            exclude=exclude,
            dtype_size=dtype_size,
            op_name=op_name,
            **kwargs,
        )

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError("Expect MMKernelInputs")
        m, n, k = kernel_inputs.mnk_symbolic()
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            # Apply BLOCK_K constraint specific to mm_plus_mm
            # see https://github.com/triton-lang/triton/issues/1298
            # BLOCK_K = K causes llvm error
            if V.graph.sizevars.statically_known_lt(
                template_kwargs.get("BLOCK_K", k), k
            ):
                yield template_kwargs


class TMAWorkspaceMixin(MMTemplateConfigMixin):
    """
    Small mixin to ensure that the workspace arg is correct for TMA
    and TMA specific filtering can happen.
    """

    def get_extra_kwargs(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> dict[str, Any]:
        kwargs = super().get_extra_kwargs(kernel_inputs, op_name)
        kwargs["workspace_arg"] = get_tma_workspace_arg(
            num_tma_descriptors=2,
            device=kernel_inputs.device(),
        )
        return kwargs

    # pyrefly: ignore [bad-override]
    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:
        """
        TMA specific filtering, as num_warps=2 not safe for TMA
        """
        configs = [c for c in configs if c.num_warps != 2]
        return super()._filter_configs(configs)


def get_shared_memory_checker_opts(op_name: str, dtype_size: int):
    return {
        "has_sm_layout_conversion": True,
        # addmm requires the acc dtype for layout conversion due to adding bias
        # mm just input dtype
        "layout_conversion_byte_size": 4 if op_name == "addmm" else dtype_size,
    }


# TMA-specific mixin for TMA templates
class TMATemplateConfigMixin(TMAWorkspaceMixin, MMTemplateConfigMixin):
    """
    TMA-specific mixin that uses persistent configs and adds TMA options.
    This inherits from MMTemplateConfigMixin and overrides config generation.

    ``ROCmPersistentTDMTemplateConfigHeuristic`` feeds the same Jinja template
    with deliberately different probes (unit-stride row-majorness, stable
    descriptor API, no workspace). Keep both in sync when adding a variable.
    """

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Generate TMA template configs by calling super and adding TMA-specific options.
        """
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError("TMATemplateConfigMixin requires MMKernelInputs")
        mat1, mat2 = kernel_inputs.mat1mat2()

        def _row_major(node) -> bool:
            # TMA needs the contiguous dim last. Use tma_inner_dim, as
            # can_use_tma does -- deriving it separately here is how a [1, K]
            # operand ended up transposed. Unlike can_use_tma, resolve backed
            # symbols to hints first: its XPU path only checks the last
            # stride's hint, so raw strides could fail the assert below. On
            # CUDA the two can't disagree, since can_use_tma rejects a symbolic
            # outer stride whose hint is 1 as unaligned.
            stride = [
                V.graph.sizevars.replace_backed_symbols_with_hints(st)
                for st in node.layout.stride
            ]
            inner = tma_inner_dim(stride)
            if inner is None:
                raise AssertionError(
                    f"host-side TMA: expected exactly one stride-1 dim, got {stride}"
                )
            return inner == len(stride) - 1

        tma_opts = {
            "A_ROW_MAJOR": _row_major(mat1),
            "B_ROW_MAJOR": _row_major(mat2),
            "NUM_SMS": get_num_sms(),
            "TMA_SIZE": TMA_DESCRIPTOR_SIZE,
            "TMA_EXPERIMENTAL_API": not has_triton_stable_tma_api(),
            "tma_store": config.triton.enable_template_tma_store,
            "tma_load_for_template_epilogue": config.triton.enable_tma_load_for_template_epilogue,
            "transpose_discontiguous_tensor_descriptors_override": True,
        }

        # Get base template configs from superclass
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs,
            op_name,
            **get_shared_memory_checker_opts(
                op_name, dtype_size=kernel_inputs.dtype().itemsize
            ),
        ):
            yield {**template_kwargs, **tma_opts}


# TMA mixins for Blackwell templates
class BlackwellTMATemplateConfigMixin(TMATemplateConfigMixin):
    """Config mixin for the Blackwell persistent-TMA GEMM template.

    Generates the fb-triton autoWS (meta-WS) config sweep and prunes the
    combinations the lowering cannot support before they reach codegen.
    """

    @staticmethod
    def _supports_mma_layout(
        dtype: torch.dtype,
        allow_tf32: bool,
        template_kwargs: dict[str, Any],
    ) -> bool:
        return blackwell_tma_mma_layout_supported(
            dtype,
            allow_tf32,
            template_kwargs["A_ROW_MAJOR"],
            template_kwargs["BLOCK_M"],
        )

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Generate TMA template configs by calling super and adding TMA-specific options.
        """
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError("Blackwell GEMM requires MMKernelInputs")
        _, mat2 = kernel_inputs.mat1mat2()
        element_size = mat2.get_dtype().itemsize
        allow_tf32 = self._allow_tf32(kernel_inputs, op_name)

        # Get base template configs from superclass
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs,
            op_name,
            **kwargs,
        ):
            if not self._supports_mma_layout(
                kernel_inputs.dtype(), allow_tf32, template_kwargs
            ):
                continue
            use_meta_ws = template_kwargs.get("USE_META_WS", False)
            # autoWS configs come from a full sweep; drop combos the lowering
            # does not support so no invalid config reaches codegen.
            if use_meta_ws and not self._autows_constraints_ok(
                template_kwargs, element_size=element_size
            ):
                continue
            if not self._epilogue_tma_box_ok(template_kwargs):
                continue
            # Some Triton versions requires num_warps >= 4 for WS
            # to avoid compilation issues. Triton disables WS if num_warps < 4
            # or num_stages < 2. Similar issues have been seen with num_stages=1
            constraints_violated = (
                template_kwargs["num_warps"] < 4 or template_kwargs["num_stages"] < 2
            )
            ws = (
                template_kwargs.get("WARP_SPECIALIZE", True)
                and not constraints_violated
            )
            # Meta WS pass has only validated flatten=False; OSS Triton uses flatten=True.
            # The Meta WS knob is global in Triton, so it rewrites every WS kernel,
            # not just the use_meta_ws configs.
            flatten = (
                template_kwargs.get("FLATTEN", True)
                and not constraints_violated
                and not (use_meta_ws or USE_META_WS)
            )
            two_ctas = template_kwargs.get("TWO_CTAS", False)
            out = {
                **template_kwargs,
                "NUM_SMS": get_num_sms(two_ctas=two_ctas),
                "WARP_SPECIALIZE": ws,
                "FLATTEN": flatten,
                "HOST_SIDE_TMA": config.triton.enable_host_side_tma,
            }
            if two_ctas:
                out["ctas_per_cga"] = (2, 1, 1)
            yield out

    @staticmethod
    def _epilogue_tma_box_ok(template_kwargs: dict[str, Any]) -> bool:
        """TMA epilogue stores and loads use boxes BLOCK_N // EPILOGUE_SUBTILE
        wide, and a TMA box needs at least TMA_ALIGNMENT bytes in its last
        dimension. Fused epilogue buffers can be narrower than the GEMM output
        (e.g. an fp8 cast), so check the width at a 1-byte element size."""
        if not (
            template_kwargs.get("tma_store")
            or template_kwargs.get("tma_load_for_template_epilogue")
        ):
            return True
        subtile = template_kwargs.get("EPILOGUE_SUBTILE", 1)
        min_itemsize = 1
        return template_kwargs["BLOCK_N"] // subtile * min_itemsize >= TMA_ALIGNMENT

    @staticmethod
    def _autows_constraints_ok(
        template_kwargs: dict[str, Any], *, element_size: int
    ) -> bool:
        """autoWS lowering constraints; swept configs violating these are pruned."""
        block_m = template_kwargs["BLOCK_M"]
        block_n = template_kwargs["BLOCK_N"]
        subtile = template_kwargs.get("EPILOGUE_SUBTILE", 1)
        dp = template_kwargs.get("DATA_PARTITION_FACTOR", 1)
        # each epilogue subtile is BLOCK_N // EPILOGUE_SUBTILE wide
        if block_n // subtile < 32:
            return False
        # dp=2 splits the row tile into two MMA partitions; BLOCK_M=64 fails in
        # the fb-triton WS pass pipeline, so keep the tile at 128 or 256
        if dp == 2 and block_m not in (128, 256):
            return False
        if template_kwargs.get("TWO_CTAS", False):
            # This MetaWS 2CTA template currently requires TMA epilogue stores.
            if not (has_two_ctas() and config.triton.enable_template_tma_store):
                return False
            # 2CTA halves B along N. Each CTA's slice must still span at least
            # 128 bytes to use the required swizzle.
            if block_m < 128 or (block_n // 2) * element_size < 128:
                return False
        return True

    def _get_config_generator(self) -> partial[Generator[TritonConfig, None, None]]:
        if _use_template_autows():
            configs = (
                self._generate_autows_exhaustive_configs()
                if config.max_autotune_gemm_search_space == "EXHAUSTIVE"
                else self._generate_autows_configs()
            )
            return partial(self.preprocess_mm_configs, configs=configs)
        return super()._get_config_generator()

    def _generate_autows_configs(self) -> list[BaseConfig]:
        """The Blackwell persistent set crossed with the autoWS-specific knobs."""
        base = cast(list[BlackwellGPUGemmConfig], self.blackwell_persistent_mm_configs)
        return [
            dataclasses.replace(
                cfg,
                use_meta_ws=True,
                flatten=False,
                separate_epilogue_store=True,
                data_partition_factor=data_partition_factor,
                two_ctas=two_ctas,
            )
            for cfg in base
            for data_partition_factor in [1, 2]
            for two_ctas in [False, True]
        ]

    @staticmethod
    def _generate_autows_exhaustive_configs() -> list[BaseConfig]:
        configs: list[BaseConfig] = []
        for BLOCK_M, BLOCK_N, BLOCK_K in itertools.product(
            [32, 64, 128, 256], repeat=3
        ):
            for num_stages in [2, 3, 4, 5, 6, 7, 8]:
                # AutoWS doesn't work with num_warps < 4
                for num_warps in [4, 8]:
                    for epilogue_subtile in [1, 2, 4, 8]:
                        for data_partition_factor in [1, 2]:
                            for separate_epilogue_store in [False, True]:
                                for two_ctas in [False, True]:
                                    configs.append(
                                        BlackwellGPUGemmConfig(
                                            block_m=BLOCK_M,
                                            block_n=BLOCK_N,
                                            block_k=BLOCK_K,
                                            num_stages=num_stages,
                                            num_warps=num_warps,
                                            group_m=8,
                                            epilogue_subtile=epilogue_subtile,
                                            use_meta_ws=True,
                                            data_partition_factor=data_partition_factor,
                                            separate_epilogue_store=separate_epilogue_store,
                                            two_ctas=two_ctas,
                                            warp_specialize=True,
                                            flatten=False,
                                        )
                                    )
        return configs

    @staticmethod
    def _generate_exhaustive_configs() -> list[BaseConfig]:
        configs: list[BaseConfig] = []
        for BLOCK_M, BLOCK_N, BLOCK_K in itertools.product(
            [32, 64, 128, 256],
            repeat=3,
        ):
            for num_stages in [2, 3, 4, 5, 6]:
                # AutoWS doesn't work with num_warps < 4
                for num_warps in [4, 8]:
                    for EPILOGUE_SUBTILE in [1, 2, 4]:
                        configs.append(
                            BlackwellGPUGemmConfig(
                                block_m=BLOCK_M,
                                block_n=BLOCK_N,
                                block_k=BLOCK_K,
                                num_stages=num_stages,
                                num_warps=num_warps,
                                group_m=8,
                                epilogue_subtile=EPILOGUE_SUBTILE,
                                warp_specialize=True,
                                flatten=True,
                            )
                        )
        return configs


# Scaled MM-specific mixin for scaled MM templates
class BaseScaledMMConfigMixin(MMTemplateConfigMixin):
    """
    This is a base that handles the common case for ScaledMM

    The TMA and non-TMA should build on top of this
    """

    def adjust_kernel_inputs(
        self, kernel_inputs: KernelInputs, op_name: str
    ) -> KernelInputs:
        """
        for scaled_mm, we need to unsqueeze scale tensors, and bias
        """
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError("Expect MMKernelInputs for scaled MM")
        inputs = super().adjust_kernel_inputs(kernel_inputs, op_name)
        nodes = inputs.nodes()
        mat_a, mat_b, scale_a, scale_b, *bias = nodes
        bias = bias[0] if bias else None
        # Prepare triton input nodes and create kernel_inputs at the top
        from ...lowering import lowerings as L

        aten = torch.ops.aten
        if bias and len(mat_b.get_size()) == len(bias.get_size()) + 1:
            # Need to unsqueeze bias from [N] -> [1, N]
            bias = L[aten.unsqueeze](bias, 0)

        def is_tensorwise_scale(scale: IRNode) -> bool:
            size = scale.get_size()
            return len(size) == 0 or all(
                V.graph.sizevars.statically_known_equals(dim, 1) for dim in size
            )

        def normalize_tensorwise_scale(
            scale: IRNode, *, allow_high_rank: bool
        ) -> IRNode:
            if not is_tensorwise_scale(scale):
                return scale
            if not allow_high_rank and len(scale.get_size()) > 2:
                raise RuntimeError(
                    f"t() expects a tensor with <= 2 dimensions, "
                    f"but self is {len(scale.get_size())}D"
                )
            return L[aten.reshape](scale, [1, 1])

        # The templates load scale suffixes with 2D output indices. Eager accepts
        # high-rank all-ones scale_a, but scale_b is internally transposed and
        # rank > 2 is invalid.
        scale_a = normalize_tensorwise_scale(scale_a, allow_high_rank=True)
        scale_b = normalize_tensorwise_scale(scale_b, allow_high_rank=False)
        nodes = [mat_a, mat_b, scale_a, scale_b]
        if bias:
            nodes.append(bias)
        return MMKernelInputs(
            nodes,
            scalars=kernel_inputs._scalars,
            mat1_idx=kernel_inputs._mat1_idx,
            mat2_idx=kernel_inputs._mat2_idx,
            out_dtype=kernel_inputs._out_dtype,
        )

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Generate scaled MM template configs with scaled MM-specific options.
        Handles the remaining logic from mm_common, including assertions.
        """
        kernel_inputs = self.adjust_kernel_inputs(kernel_inputs, op_name)
        input_nodes = kernel_inputs.nodes()
        # Initial assertion from mm_common.scaled_mm_options
        if len(input_nodes) < 4:
            raise AssertionError(
                f"scaled_mm requires at least 4 inputs, got {len(input_nodes)}"
            )

        # Extract scale tensors (typically scale_a and scale_b are input_nodes[2] and input_nodes[3])
        scale_a = input_nodes[2]
        scale_b = input_nodes[3]

        # Scale compatibility assertion from mm_common.scaled_mm_options
        def are_compatible_scales(
            size_a: Sequence[_IntLike], size_b: Sequence[_IntLike]
        ) -> bool:
            # Same sized scales are compatible
            if len(size_a) == len(size_b):
                return True

            # Both need to be scalars or len(1) tensors
            if len(size_a) <= 1 and len(size_b) <= 1:
                return True

            return False

        size_a, size_b = scale_a.get_size(), scale_b.get_size()
        if not are_compatible_scales(size_a, size_b):
            raise AssertionError(
                "Expect scale_a and scale_b to be either both scalars (including single-element tensors) "
                f"or 1-dimensional tensors with the same size. Got scale_a: {len(size_a)} and scale_b: {len(size_b)}."
            )

        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError(f"{self.__class__.__name__} requires MMKernelInputs")

        if not self._valid(kernel_inputs):
            return

        # Get base template configs from superclass
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            # Add scaled MM-specific options (moved from mm_common.scaled_mm_options)
            # Override accumulator type for scaled MM using dynamic type resolution
            template_kwargs["ACC_TYPE"] = self._get_acc_type(kernel_inputs.out_dtype())

            yield template_kwargs


class ScaledMMConfigMixin(BaseScaledMMConfigMixin):
    """Mixin for scaled mm with the regular mm template"""

    def get_extra_kwargs(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> dict[str, Any]:
        kwargs = super().get_extra_kwargs(kernel_inputs, op_name)
        from ...kernel.mm_common import scale_mm_epilogue

        return {
            **kwargs,
            "suffix_args": kernel_inputs.count - 2,
            "epilogue_fn": scale_mm_epilogue(),
            "epilogue_fn_hash": "scale_mm_epilogue",
        }

    def _valid(self, kernel_inputs: KernelInputs) -> bool:
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError("Expect MMKernelInputs for ScaledMMConfigMixin")
        _, _, k = kernel_inputs.mnk_symbolic()
        if V.graph.sizevars.guard_or_false(sympy.Le(k, 16)):
            # Triton crashes however uncommon for real workloads
            return False

        # On NVIDIA B200 GPUs, K dim must be >= 32 for tcgen05.mma.kind::f8f6f4.* PTX instruction to be valid
        # source: https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-matrix-shape
        if using_b200() and V.graph.sizevars.guard_or_false(sympy.Lt(k, 32)):
            return False
        return True


# Scaled TMA-specific mixin for scaled MM templates with TMA
class ScaledTMAConfigMixin(TMAWorkspaceMixin, BaseScaledMMConfigMixin):
    """
    Scaled TMA-specific mixin that extends BaseScaledMMConfigMixin with TMA functionality.
    This is for scaled MM templates that use device TMA.
    This inherits from BaseScaledMMConfigMixin and adds TMA-specific options.
    """

    # pyrefly: ignore [bad-override]
    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:
        """
        TMA specific filtering:
        - num_warps=2 not safe for TMA
        - block_k >= 32 required for TMA (requires inner-most dimension >= 32)
        """
        configs = [c for c in configs if c.num_warps != 2 and c.block_k >= 32]
        return super()._filter_configs(configs)

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Generate scaled TMA template configs with both scaled MM and TMA-specific options.
        """
        # Get base scaled MM template configs from superclass
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs,
            op_name,
            **kwargs,
        ):
            # Add TMA-specific options for device TMA scaled MM
            template_kwargs["TMA_SIZE"] = TMA_DESCRIPTOR_SIZE
            template_kwargs["NUM_SMS"] = get_num_sms()
            template_kwargs["TMA_EXPERIMENTAL_API"] = not has_triton_stable_tma_api()

            yield template_kwargs


# Scaled Blackwell TMA-specific mixin for scaled MM templates with TMA
class ScaledBlackwellTMAConfigMixin(
    BlackwellTMATemplateConfigMixin, ScaledMMConfigMixin
):
    """
    Scaled Blackwell TMA-specific mixin that extends ScaledMMConfigMixin with TMA functionality.
    This is for scaled MM templates that use device TMA on Blackwell.
    This inherits from ScaledMMConfigMixin, which inherits the scale_mm_epilogue, and adds TMA-specific options.
    """

    # pyrefly: ignore [bad-override]
    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:
        """
        Warp specialization-specific filtering (BlackwellTMATemplateConfigMixin)
        (compilation issues occur in some versions of Triton)
        - num_warps < 4 unsafe for warpspec
        - num_stages < 2 unsafe for warpspec

        TMA-specific filtering:
        - block_k >= 32 required for TMA (requires inner-most dimension >= 32)
        """
        configs = [c for c in configs if c.block_k >= 32]
        return super()._filter_configs(configs)


class GroupedMMTemplateConfigMixin(GemmMaxAutotuneTemplateConfigHeuristics):
    """
    Configs of the persistent grouped mm template, for grouped_mm and
    scaled_grouped_mm. Expects GroupedMMKernelInputs and a BaseConfigHeuristic.
    """

    grouped_mm_configs: list[BaseConfig]

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(kernel_inputs, GroupedMMKernelInputs):
            raise AssertionError("Expect GroupedMMKernelInputs")
        mat_a, mat_b = kernel_inputs.mat1mat2()
        a_is_2d = len(mat_a.get_size()) == 2
        b_is_2d = len(mat_b.get_size()) == 2
        experimental_descriptor = hasattr(tl, "_experimental_make_tensor_descriptor")
        use_tma_load = (
            (hasattr(tl, "make_tensor_descriptor") or experimental_descriptor)
            and _descriptor_shape_fits_in_int32(mat_a.get_size(), add_guards=True)
            and _descriptor_shape_fits_in_int32(mat_b.get_size(), add_guards=True)
            and _tma_descriptor_max_offset_fits_in_int32(mat_a, add_guards=True)
            and _tma_descriptor_max_offset_fits_in_int32(mat_b, add_guards=True)
        )
        template_kwargs = {
            "SCALED": op_name == "scaled_grouped_mm",
            "A_IS_2D": a_is_2d,
            "B_IS_2D": b_is_2d,
            "A_IS_K_MAJOR": mat_a.get_stride()[-1] == 1,
            "B_IS_K_MAJOR": mat_b.get_stride()[-2] == 1,
            "USE_FAST_ACCUM": kernel_inputs.get_scalar("use_fast_accum"),
            "NUM_SMS": get_num_sms(),
            "USE_TMA_LOAD": use_tma_load,
            "USE_EXPERIMENTAL_MAKE_TENSOR_DESCRIPTOR": experimental_descriptor,
        }

        g = kernel_inputs.num_groups()
        m, _, _ = kernel_inputs.mnk_symbolic()
        dtype_size = kernel_inputs.dtype().itemsize
        max_shared_memory = get_gpu_shared_memory()
        for c in self.grouped_mm_configs:
            # 1. Prune configs depending on g and m.
            if not has_free_symbols((g, m)):
                m_avg = m // g if a_is_2d and not b_is_2d else m
                if m_avg <= 16:
                    if c.block_m > 32:
                        continue
                elif m_avg <= 32:
                    if c.block_m > 64:
                        continue
                elif m_avg <= 64:
                    if c.block_m <= 16:
                        continue
                elif c.block_m <= 32:
                    continue

            # 2. make sure we have enough smem
            smem = (c.block_m + c.block_n) * c.block_k * c.num_stages * dtype_size
            if smem > max_shared_memory:
                continue

            yield {
                **template_kwargs,
                "BLOCK_M": c.block_m,
                "BLOCK_N": c.block_n,
                "BLOCK_K": c.block_k,
                "num_stages": c.num_stages,
                "num_warps": c.num_warps,
            }


# Size bounds for the small-matrix bmm config, measured on B200 (see PR #207890).
# Each batch entry moves at most 12 KiB. Below 1 MiB in total, benchmarking cannot
# reliably tell the template and cuBLAS apart.
_SMALL_BMM_MAX_ENTRY_BYTES = 12 * 1024
_SMALL_BMM_MIN_TOTAL_BYTES = 1024 * 1024


# Template-specific heuristic classes using multiple inheritance


@register_template_heuristic(
    mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
)
@register_template_heuristic(
    bmm_template.uid,
    "cuda",
    register=torch.version.hip is None,
)
class CUDAMMTemplateConfigHeuristic(MMTemplateConfigMixin, CUDAConfigHeuristic):
    """Standard MM template heuristic for CUDA"""

    def get_template_configs(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> Generator[KernelTemplateParams, None, None]:
        """
        Outside max-autotune, with config.bmm_small_template, bmm gets one config
        sized to small matrices such as [B, 128, 16] @ [B, 16, 8], where cuBLAS
        reaches only a fraction of memory bandwidth. Default-mode autotuning
        benchmarks it against aten.
        """
        # This overrides get_template_configs because should_run is False outside
        # max-autotune. Max-autotune, or a subclass whose should_run enables the
        # stock configs, keeps the stock path.
        if (
            op_name != "bmm"
            or not config.bmm_small_template
            or config.max_autotune
            or config.max_autotune_gemm
            or self.should_run(kernel_inputs)
        ):
            yield from super().get_template_configs(kernel_inputs, op_name)
            return
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError(f"{self.__class__.__name__} requires MMKernelInputs")
        # Deterministic mode does not benchmark, and batch invariance forbids picks
        # that depend on the batch size.
        if config.deterministic or config.batch_invariant:
            return
        cc = DeviceProperties.create(kernel_inputs.device()).cc
        if cc != 100:
            log.debug(
                "bmm_small_template skipped, compute capability %s is not 10.0", cc
            )
            return
        mat1, _ = kernel_inputs.mat1mat2()
        dtype = mat1.get_dtype()
        if (
            dtype not in (torch.float16, torch.bfloat16)
            or kernel_inputs.out_dtype() != dtype
        ):
            return
        # M, N and K size the tile, so they must be static. The batch may be dynamic.
        mnk = kernel_inputs.mnk_symbolic()
        if has_free_symbols(mnk):
            return
        m, n, k = map(int, mnk)
        if m == 0 or n == 0:
            return
        # K up to 64 when M <= 32 and N <= 64, else up to 32. With a wider tile
        # (N > 64) or several tiles along M (M > 32), the template often measured
        # slower than cuBLAS above K = 32.
        entry_bytes = (m * k + k * n + m * n) * dtype.itemsize
        if (
            k > (64 if m <= 32 and n <= 64 else 32)
            or entry_bytes > _SMALL_BMM_MAX_ENTRY_BYTES
        ):
            return
        # A dynamic batch is offered unless it is known to be small, because its
        # size hint need not match the batches it runs at.
        total_bytes = mat1.get_size()[0] * entry_bytes
        if V.graph.sizevars.statically_known_lt(
            total_bytes, _SMALL_BMM_MIN_TOTAL_BYTES
        ):
            return
        # Tiles sized to the matrices, with one K block.
        block_m = min(max(next_power_of_2(m), 16), 32)
        block_n = min(max(next_power_of_2(n), 16), 128)
        block_k = max(next_power_of_2(k), 16)
        tile = self.triton_config(
            num_stages=2,
            num_warps=2 if block_m * block_n <= 512 else 4,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
        )
        yield DictKernelTemplateParams(
            self._convert_config_to_template_kwargs(tile, m, n, k, dtype)
        )


@register_template_heuristic(
    mm_template.uid, "cuda", register=torch.version.hip is None, op_name="addmm"
)
@register_template_heuristic(
    bmm_template.uid, "cuda", register=torch.version.hip is None, op_name="baddbmm"
)
class CUDAAddMMTemplateConfigHeuristic(AddMMConfigMixin, CUDAMMTemplateConfigHeuristic):
    """Addmm specific mixin for CUDA"""


# TODO(coconutruben): deprecate once autoheuristic is deprecated
@register_template_heuristic(
    mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="mm-ah",
)
class CUDAMMAHTemplateConfigHeuristic(MMTemplateConfigMixin, CUDAConfigHeuristic):
    """Standard MM template heuristic for CUDA using the extra mm configs only (for autoheuristic)"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_mm_configs
        self.mm_configs = self.extra_mm_configs
        self.exhaustive_configs = self.extra_mm_configs


@register_template_heuristic(
    persistent_tma_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
)
class CUDAPersistentTMATemplateConfigHeuristic(
    TMATemplateConfigMixin, CUDAConfigHeuristic
):
    """Persistent TMA template heuristic for CUDA"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use persistent_mm_configs
        self.mm_configs = self.persistent_mm_configs


@register_template_heuristic(
    persistent_mm_template.uid,
    "cuda",
    register=IS_ROCM,
)
class PersistentMMTemplateConfigHeuristic(
    MMTemplateConfigMixin,
    ROCmConfigHeuristic,  # type: ignore[misc]
):
    """Persistent MM template heuristic (no TMA, standard pointer loads)"""

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = self.persistent_mm_configs

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            yield {**template_kwargs, "NUM_SMS": get_num_sms()}


@register_template_heuristic(
    persistent_tdm_mm_template.uid,
    "cuda",
    register=IS_ROCM,
)
class ROCmPersistentTDMTemplateConfigHeuristic(
    MMTemplateConfigMixin,
    ROCmConfigHeuristic,  # type: ignore[misc]
):
    """Persistent descriptor MM heuristic for gfx1250 TDM.

    No `TMAWorkspaceMixin`: stable descriptors need no explicit TMA descriptor
    workspace. Its `num_warps != 2` filter is NVIDIA-TMA policy.
    """

    def __init__(self) -> None:
        super().__init__()
        # Persistent pool; ROCm finalization backfills the AMD kernargs.
        self.mm_configs = self.persistent_mm_configs
        self.uses_tdm_configs = True

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError(
                "ROCmPersistentTDMTemplateConfigHeuristic requires MMKernelInputs"
            )
        mat1, mat2 = kernel_inputs.mat1mat2()
        # Orientation is read from hints here; admission installed int32 bounds
        # only. Exact size/stride/offset guards are deferred to the commit below.
        a_row_major = tdm_descriptor_row_major(mat1)
        b_row_major = tdm_descriptor_row_major(mat2)
        if a_row_major is None or b_row_major is None:
            return

        kwargs = {
            **kwargs,
            "tdm_a_row_major": a_row_major,
            "tdm_b_row_major": b_row_major,
        }
        # Materialize before committing: alignment filtering, shape-hint
        # scaling, Origami selection and backend filters all run below and any
        # can empty the pool. Specializing for a template that then contributes
        # nothing is the defect this ordering avoids.
        generated = super()._get_template_configs_impl(kernel_inputs, op_name, **kwargs)
        # Same Jinja template as TMATemplateConfigMixin, deliberately different
        # probes; see that class for why the two option blocks stay separate.
        configs = [
            {
                **template_kwargs,
                "A_ROW_MAJOR": a_row_major,
                "B_ROW_MAJOR": b_row_major,
                "NUM_SMS": get_num_sms(),
                # The TDM capability gate requires make_tensor_descriptor.
                "TMA_EXPERIMENTAL_API": False,
            }
            for template_kwargs in generated
        ]
        if not configs:
            log.debug(
                "TDM: no configs survived filtering; leaving operands unspecialized"
            )
            return

        # The one production commit point; addmm inherits this method.
        commit_tdm_operand_layout(mat1, mat2)
        log.debug("TDM: committed operand layout for %d configs", len(configs))
        yield from configs


@register_template_heuristic(
    persistent_tdm_mm_template.uid,
    "cuda",
    register=IS_ROCM,
    op_name="addmm",
)
class ROCmAddMMPersistentTDMTemplateConfigHeuristic(
    AddMMConfigMixin, ROCmPersistentTDMTemplateConfigHeuristic
):
    """Addmm extension for the gfx1250 TDM persistent template."""


@register_template_heuristic(
    blackwell_ws_persistent_tma_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
)
class CUDABlackwellPersistentTMATemplateConfigHeuristic(
    BlackwellTMATemplateConfigMixin, CUDAConfigHeuristic
):
    """Blackwell Persistent TMA template"""

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = self.blackwell_persistent_mm_configs
        self.exhaustive_configs = self._generate_exhaustive_configs()

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            if template_kwargs.get("TWO_CTAS"):
                m, n, k = cast(MMKernelInputs, kernel_inputs).mnk_hinted()
                if (m + n) * k * kernel_inputs.dtype().itemsize > 64 * 2**20:
                    # Once A and B exceed 64 MiB, 2-CTA tiles re-read B from
                    # DRAM at GROUP_M=8 and run faster with 16.
                    template_kwargs["GROUP_M"] = 16
            yield template_kwargs

    def _generate_autows_configs(self) -> list[BaseConfig]:
        return [
            BlackwellGPUGemmConfig(
                block_m,
                block_n,
                block_k,
                num_stages,
                num_warps,
                epilogue_subtile=epilogue_subtile,
                data_partition_factor=data_partition_factor,
                separate_epilogue_store=separate_epilogue_store,
                two_ctas=two_ctas,
                use_meta_ws=True,
                flatten=False,
            )
            for (
                block_m,
                block_n,
                block_k,
                num_stages,
                num_warps,
                epilogue_subtile,
                data_partition_factor,
                separate_epilogue_store,
                two_ctas,
            ) in [
                (64, 32, 256, 4, 4, 1, 1, True, False),
                (128, 64, 64, 8, 4, 1, 1, True, False),
                (128, 256, 64, 7, 8, 8, 1, False, True),
                (128, 64, 64, 8, 4, 2, 1, False, False),
                (128, 256, 64, 6, 8, 8, 2, False, True),
                (32, 32, 256, 2, 4, 1, 1, True, False),
                (32, 32, 256, 4, 4, 1, 1, True, False),
                (128, 128, 128, 4, 4, 4, 2, True, True),
                (128, 256, 128, 3, 4, 8, 2, False, True),
                (64, 128, 128, 3, 4, 2, 1, True, False),
                (128, 256, 128, 3, 4, 8, 1, False, True),
                (128, 256, 64, 7, 4, 8, 1, False, True),
                (128, 256, 64, 5, 4, 4, 2, False, True),
                (128, 256, 128, 2, 4, 4, 1, False, True),
                (256, 256, 64, 5, 4, 8, 2, False, False),
                (128, 256, 64, 6, 8, 8, 1, False, True),
                (64, 64, 256, 4, 4, 1, 1, True, False),
                (256, 128, 64, 4, 4, 4, 2, True, False),
            ]
        ]


@register_template_heuristic(
    persistent_tma_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="addmm",
)
class CUDAAddmmPersistentTMATemplateConfigHeuristic(
    AddMMConfigMixin, CUDAPersistentTMATemplateConfigHeuristic
):
    """Addmm specific mixin for CUDA"""


@register_template_heuristic(
    blackwell_ws_persistent_tma_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="addmm",
)
class CUDABlackwellAddmmPersistentTMATemplateConfigHeuristic(
    AddMMConfigMixin, CUDABlackwellPersistentTMATemplateConfigHeuristic
):
    """Addmm extension for DataCenter Blackwell Templates"""

    def __init__(self) -> None:
        super().__init__()
        # NOTE: to ensure that we pass tests, addmm needs a small config
        self.mm_configs = (
            self.blackwell_persistent_mm_configs
            + self.blackwell_persistent_addmm_configs
        )
        self.exhaustive_configs = self._generate_exhaustive_configs()

    def _generate_autows_configs(self) -> list[BaseConfig]:
        return [
            BlackwellGPUGemmConfig(
                block_m,
                block_n,
                block_k,
                num_stages,
                num_warps,
                epilogue_subtile=epilogue_subtile,
                data_partition_factor=data_partition_factor,
                separate_epilogue_store=separate_epilogue_store,
                two_ctas=two_ctas,
                use_meta_ws=True,
                flatten=False,
            )
            for (
                block_m,
                block_n,
                block_k,
                num_stages,
                num_warps,
                epilogue_subtile,
                data_partition_factor,
                separate_epilogue_store,
                two_ctas,
            ) in [
                (64, 32, 256, 4, 4, 1, 1, True, False),
                (256, 128, 64, 4, 4, 4, 2, True, False),
                (256, 256, 64, 2, 8, 2, 2, True, True),
                (128, 64, 64, 8, 4, 1, 1, True, False),
                (128, 256, 64, 7, 4, 8, 1, True, True),
                (32, 32, 256, 2, 4, 1, 1, True, False),
                (32, 32, 64, 2, 4, 1, 1, True, False),
                (128, 256, 64, 7, 4, 8, 2, False, True),
                (128, 256, 64, 7, 4, 8, 2, True, True),
                (256, 256, 64, 6, 4, 8, 2, False, True),
                (128, 128, 128, 4, 4, 4, 2, True, True),
                (32, 64, 32, 2, 4, 1, 1, True, False),
                (256, 128, 64, 4, 4, 2, 2, True, False),
                (64, 32, 256, 5, 4, 1, 1, True, False),
                (128, 256, 64, 5, 4, 4, 1, False, True),
                (128, 256, 64, 7, 4, 8, 1, False, True),
                (128, 128, 64, 8, 4, 1, 1, True, False),
                (64, 64, 256, 7, 4, 1, 1, True, False),
            ]
        ]


@register_template_heuristic(
    mm_template.uid, "cuda", register=torch.version.hip is None, op_name="scaled_mm"
)
class CUDAScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, CUDAConfigHeuristic):
    """Scaled MM template heuristic for CUDA"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_mm_configs
        self.mm_configs = self.scaled_mm_configs

    # pyrefly: ignore [bad-override]
    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:
        configs = [c for c in configs if c.block_k >= 32]
        return super()._filter_configs(configs)


@register_template_heuristic(
    scaled_mm_device_tma_epilogue_scaling_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="scaled_mm",
)
class CUDAScaledTMAEpilogueScalingTemplateConfigHeuristic(
    ScaledTMAConfigMixin, CUDAConfigHeuristic
):
    """Scaled TMA template heuristic for CUDA: epilogue scaling variants (TensorWise, RowWise)"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_persistent_mm_configs for TMA
        self.mm_configs = self.scaled_persistent_mm_configs


@register_template_heuristic(
    scaled_mm_device_tma_main_loop_scaling_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="scaled_mm",
)
class CUDAScaledTMAMainLoopScalingTemplateConfigHeuristic(
    ScaledTMAConfigMixin, CUDAConfigHeuristic
):
    """Scaled TMA configurations for 128-element main-loop scale blocks."""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_persistent_mm_configs for TMA
        self.mm_configs = self.scaled_persistent_mm_configs

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Generate main loop scaling kernel inputs.
        """
        # Both main-loop recipes scale 128 elements along K. Inferring them
        # again from shapes misclassifies single-K-block inputs as rowwise.
        tile_size_a = tile_size_b = 128

        # Get base scaled MM template configs from superclass
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs,
            op_name,
            **kwargs,
        ):
            # Add scaling-specific options for main loop scaling variants

            # Inductor templates require compile-time constants passed in as tl.constexpr values.
            # When BLOCK_* is smaller than 128, broadcast scales to BLOCK_*
            # rather than to a full 128x128 tile.

            template_kwargs["TILE_SIZE_A"] = tile_size_a
            template_kwargs["TILE_SIZE_B"] = tile_size_b

            # Scaling the operands promotes them to fp32, where tl.dot defaults to
            # tf32 and drops most of the fp8 mantissa. Quoted because template
            # kwargs render verbatim. This heuristic is CUDA-and-not-ROCm only, so
            # tf32x3 is always available.
            template_kwargs["DOT_PRECISION"] = '"tf32x3"'

            template_kwargs["MIN_BLOCK_TILE_AM"] = min(
                template_kwargs["BLOCK_M"], tile_size_a
            )
            template_kwargs["MIN_BLOCK_TILE_AK"] = min(
                template_kwargs["BLOCK_K"], tile_size_a
            )
            template_kwargs["MIN_BLOCK_TILE_BK"] = min(
                template_kwargs["BLOCK_K"], tile_size_b
            )
            template_kwargs["MIN_BLOCK_TILE_BN"] = min(
                template_kwargs["BLOCK_N"], tile_size_b
            )

            yield template_kwargs


@register_template_heuristic(
    # regular Blackwell MM template + scaling epilogue from ScaledMMConfigMixin
    blackwell_ws_persistent_tma_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="scaled_mm",
)
class CUDAScaledBlackwellTMATemplateConfigHeuristic(
    ScaledBlackwellTMAConfigMixin, CUDAConfigHeuristic
):
    """Scaled Blackwell TMA template heuristic for CUDA"""

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = self.blackwell_scaled_persistent_mm_configs


@register_template_heuristic(
    mm_plus_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
)
class CUDAMMPlusMMTemplateConfigHeuristic(
    MMPlusMMTemplateConfigMixin, CUDAConfigHeuristic
):
    """MM Plus MM template heuristic for CUDA"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use mm_plus_mm_configs
        self.mm_configs = self.mm_plus_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.mm_plus_mm_configs


@register_template_heuristic(
    mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="int_mm",
)
class CUDAInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, CUDAConfigHeuristic):
    """Int8 MM template heuristic for CUDA"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use int8_mm_configs
        self.mm_configs = self.int8_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.int8_mm_configs


@register_template_heuristic(
    triton_grouped_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
)
@register_template_heuristic(
    triton_scaled_grouped_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
)
class CUDAGroupedMMTemplateConfigHeuristic(
    GroupedMMTemplateConfigMixin, CUDAConfigHeuristic
):
    """Grouped MM template heuristic for CUDA"""


# ROCm template-specific classes


@register_template_heuristic(
    mm_template.uid,
    "cuda",
    register=IS_ROCM,
)
@register_template_heuristic(
    bmm_template.uid,
    "cuda",
    register=IS_ROCM,
)
class ROCmMMTemplateConfigHeuristic(MMTemplateConfigMixin, ROCmConfigHeuristic):
    """Standard MM template heuristic for ROCm"""


# TODO(coconutruben): replace with template.name once templates are importable
@register_template_heuristic(mm_template.uid, "cuda", register=IS_ROCM, op_name="addmm")
# TODO(coconutruben): replace with template.name once templates are importable
@register_template_heuristic(
    bmm_template.uid, "cuda", register=IS_ROCM, op_name="baddbmm"
)
class ROCmAddMMTemplateConfigHeuristic(AddMMConfigMixin, ROCmMMTemplateConfigHeuristic):
    """Addmm specific mixin for ROCm"""


@register_template_heuristic(
    persistent_mm_template.uid,
    "cuda",
    register=IS_ROCM,
    op_name="addmm",
)
class ROCmAddMMPersistentTemplateConfigHeuristic(
    AddMMConfigMixin, PersistentMMTemplateConfigHeuristic
):
    """Addmm specific mixin for persistent MM on ROCm"""


# TODO(coconutruben): deprecate once autoheuristic is deprecated
@register_template_heuristic("mm-ah", "cuda", register=IS_ROCM)
class ROCmMMAHTemplateConfigHeuristic(MMTemplateConfigMixin, ROCmConfigHeuristic):
    """Standard MM template heuristic for ROCm using the extra mm configs only (for autoheuristic)"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_mm_configs
        self.mm_configs = self.extra_mm_configs
        self.exhaustive_configs = self.extra_mm_configs


@register_template_heuristic(
    mm_template.uid,
    "cuda",
    register=IS_ROCM,
    op_name="scaled_mm",
)
class ROCmScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, ROCmConfigHeuristic):
    """Scaled MM template heuristic for ROCm (non-TMA)"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_mm_configs
        self.mm_configs = self.scaled_mm_configs

    # pyrefly: ignore [bad-override]
    def _filter_configs(self, configs: list[BaseConfig]) -> list[BaseConfig]:
        configs = [c for c in configs if c.block_k >= 32]
        if rocm_gfx_arch() == "gfx950" or is_gfx1250_arch(rocm_gfx_arch()):
            configs = [c for c in configs if c.block_k > 64]
        return super()._filter_configs(configs)


@register_template_heuristic(
    mm_template.uid,
    "cuda",
    register=IS_ROCM,
    op_name="int_mm",
)
class ROCmInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, ROCmConfigHeuristic):
    """Int8 MM template heuristic for ROCm"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use int8_mm_configs
        self.mm_configs = self.int8_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.int8_mm_configs


@register_template_heuristic(
    mm_plus_mm_template.uid,
    "cuda",
    register=IS_ROCM,
)
class ROCmMMPlusMMTemplateConfigHeuristic(
    MMPlusMMTemplateConfigMixin, ROCmConfigHeuristic
):
    """MM Plus MM template heuristic for ROCm"""

    def __init__(self) -> None:
        super().__init__()
        # self.default_num_stages is used to make sure all configs have that in ROCm land
        # for mm_plus_mm, we actually just want stages = 1, as pipelining brings no benefits
        self.default_num_stages = 1
        # Override mm_configs to use mm_plus_mm_configs
        self.mm_configs = self.mm_plus_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.mm_plus_mm_configs


@register_template_heuristic(
    triton_grouped_mm_template.uid,
    "cuda",
    register=IS_ROCM,
)
@register_template_heuristic(
    triton_scaled_grouped_mm_template.uid,
    "cuda",
    register=IS_ROCM,
)
class ROCmGroupedMMTemplateConfigHeuristic(
    GroupedMMTemplateConfigMixin, ROCmConfigHeuristic
):
    """Grouped MM template heuristic for ROCm"""


# CPU template-specific classes


@register_template_heuristic(mm_template.uid, "cpu")
@register_template_heuristic(bmm_template.uid, "cpu")
class CPUMMTemplateConfigHeuristic(MMTemplateConfigMixin, CPUConfigHeuristic):
    """Standard MM template heuristic for CPU"""


@register_template_heuristic(mm_template.uid, "cpu", op_name="addmm")
@register_template_heuristic(bmm_template.uid, "cpu", op_name="baddbmm")
class CPUAddmmTemplateConfigHeuristic(AddMMConfigMixin, CPUMMTemplateConfigHeuristic):
    """Addmm specific mixin for CPU"""


@register_template_heuristic(mm_template.uid, "cpu", op_name="scaled_mm")
class CPUScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, CPUConfigHeuristic):
    """Scaled MM template heuristic for CPU (non-TMA)"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_mm_configs
        self.mm_configs = self.scaled_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.scaled_mm_configs


@register_template_heuristic(mm_template.uid, "cpu", op_name="int_mm")
class CPUInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, CPUConfigHeuristic):
    """Int8 MM template heuristic for CPU"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use int8_mm_configs
        self.mm_configs = self.int8_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.int8_mm_configs


@register_template_heuristic(mm_plus_mm_template.uid, "cpu")
class CPUMMPlusMMTemplateConfigHeuristic(
    MMPlusMMTemplateConfigMixin, CPUConfigHeuristic
):
    """MM Plus MM template heuristic for CPU"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use mm_plus_mm_configs
        self.mm_configs = self.mm_plus_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.mm_plus_mm_configs


# XPU template-specific classes


def _xpu_descriptor_row_major(kernel_inputs: KernelInputs) -> dict[str, bool] | None:
    """A_ROW_MAJOR / B_ROW_MAJOR for the XPU mm templates, or None when they do
    not take this mm."""
    if not isinstance(kernel_inputs, MMKernelInputs):
        return None
    mat1, mat2 = kernel_inputs.mat1mat2()
    if not use_triton_xpu_template(mat1, mat2, layout=kernel_inputs.output_layout()):
        return None
    return {
        "A_ROW_MAJOR": bool(tdm_descriptor_row_major(mat1)),
        "B_ROW_MAJOR": bool(tdm_descriptor_row_major(mat2)),
    }


@register_template_heuristic(mm_template.uid, "xpu")
@register_template_heuristic(bmm_template.uid, "xpu")
class XPUMMTemplateConfigHeuristic(MMTemplateConfigMixin, XPUConfigHeuristic):
    """Standard MM template heuristic for XPU"""

    # See MMTemplateConfigMixin.ascending_k. Applies to the bmm template
    # (also used by baddbmm via XPUAddmmTemplateConfigHeuristic).
    ascending_k = True

    # Used instead of mm_configs when the XPU mm templates take the mm: the
    # only triton_mm configs that still win next to them on BMG (Xe2).
    # Also used for the bmm template (plain triton_bmm next to the XPU bmm
    # descriptor templates): there it won 2/54 blocks and both winning configs
    # are in this list, so the 23 -> 7 shrink costs nothing measurable.
    xpu_template_companion_configs = [
        GemmConfig(64, 32, 32, 5, 8),
        GemmConfig(64, 64, 16, 2, 4),
        GemmConfig(64, 64, 32, 2, 4),
        GemmConfig(64, 64, 32, 2, 8),
        GemmConfig(64, 128, 32, 4, 8),
        GemmConfig(128, 64, 32, 3, 4),
        GemmConfig(128, 128, 32, 2, 8),
    ]

    def __init__(self) -> None:
        super().__init__()

        # TODO(etaf): Design proper exhaustive search space for XPU.
        self.exhaustive_configs = self.mm_configs

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        if config.max_autotune_gemm_search_space != "EXHAUSTIVE":
            # The 2D (mm/addmm) and 3D (bmm/baddbmm) descriptor templates have
            # separate admission checks; each has its own rank in the strides.
            if op_name in ("mm", "addmm"):
                admitted = _xpu_descriptor_row_major(kernel_inputs) is not None
            elif op_name in ("bmm", "baddbmm"):
                admitted = _xpu_bmm_descriptor_row_major(kernel_inputs) is not None
            else:
                admitted = False
            if admitted and isinstance(kernel_inputs, MMKernelInputs):
                _, _, k = kernel_inputs.mnk_symbolic()
                min_block_k = min(
                    c.block_k
                    for c in (
                        *self.xpu_persistent_configs,
                        *self.xpu_non_persistent_configs,
                    )
                )
                if _tdm_descriptor_block_fits_k(k, min_block_k):
                    # A call-time keyword overrides the partial's configs=self.mm_configs.
                    kwargs["configs"] = self.xpu_template_companion_configs
        yield from super()._get_template_configs_impl(kernel_inputs, op_name, **kwargs)


@register_template_heuristic(mm_template.uid, "xpu", op_name="addmm")
@register_template_heuristic(bmm_template.uid, "xpu", op_name="baddbmm")
class XPUAddmmTemplateConfigHeuristic(AddMMConfigMixin, XPUMMTemplateConfigHeuristic):
    """Addmm specific mixin for XPU"""


@register_template_heuristic(
    persistent_tma_mm_template.uid,
    "xpu",
)
class XPUPersistentTMATemplateConfigHeuristic(
    TMATemplateConfigMixin, XPUConfigHeuristic
):
    """Persistent TMA template heuristic for XPU"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use persistent_mm_configs
        self.mm_configs = self.persistent_mm_configs

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            yield {**template_kwargs, "K_LOOP_OVER_TILES": True}


@register_template_heuristic(persistent_tma_mm_template.uid, "xpu", op_name="addmm")
class XPUAddmmPersistentTMATemplateConfigHeuristic(
    AddMMConfigMixin, XPUPersistentTMATemplateConfigHeuristic
):
    """Addmm specific mixin for XPU"""


@register_template_heuristic(mm_template.uid, "xpu", op_name="scaled_mm")
class XPUScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, XPUConfigHeuristic):
    """Scaled MM template heuristic for XPU (non-TMA)"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_mm_configs
        self.mm_configs = self.scaled_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.scaled_mm_configs


@register_template_heuristic(mm_template.uid, "xpu", op_name="int_mm")
class XPUInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, XPUConfigHeuristic):
    """Int8 MM template heuristic for XPU"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use int8_mm_configs
        self.mm_configs = self.int8_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.int8_mm_configs


class XPUDescriptorMMTemplateConfigMixin(MMTemplateConfigMixin):
    """Shared logic for the XPU mm templates, which drive the persistent descriptor
    template (stable descriptor API) with their own Xe2-tuned pools."""

    # Store the output tile through a tensor descriptor when its layout allows it.
    descriptor_store = False

    # Size of the fixed split-K counter region, and so the largest tile count that
    # may split K. Past ~8 work-groups per Xe core the tiles already fill the GPU.
    SPLIT_K_MAX_TILES = 256

    def __init__(self) -> None:
        super().__init__()
        # Configs were tuned as exact tiles; do not rescale them per shape.
        self.should_scale_configs = False

    def _num_sms(self) -> int:
        return get_num_sms()

    def _get_extra_config_key_and_kwargs(
        self, conf: BaseConfig
    ) -> tuple[tuple[int | None, ...], dict[str, Any]]:
        # Configs that differ only in split_k must not be deduplicated.
        split_k = getattr(conf, "split_k", 1)
        return (split_k,), {"SPLIT_K": split_k}

    def _split_k_applies(
        self, kernel_inputs: MMKernelInputs, template_kwargs: dict[str, Any]
    ) -> bool:
        """Whether a split-K config fits the counter region and K_MAIN has >= split_k tiles."""
        split_k = template_kwargs["SPLIT_K"]
        if split_k <= 1:
            return True
        m, n, k = kernel_inputs.mnk_symbolic()
        bm, bn, bk = (template_kwargs[key] for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K"))
        num_tiles = CeilDiv(m, bm) * CeilDiv(n, bn)
        # Correctness: a tile id past the counter region would land in the partials.
        if not V.graph.sizevars.statically_known_leq(num_tiles, self.SPLIT_K_MAX_TILES):
            return False
        k_main = V.graph.sizevars.optimization_hint(k, fallback=0) // 2 * 2
        return (k_main + bk - 1) // bk >= split_k

    def _split_k_kwargs(
        self, kernel_inputs: MMKernelInputs, template_kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        from ...codegen.common import WorkspaceArg, WorkspaceZeroMode

        split_k = template_kwargs["SPLIT_K"]
        if split_k <= 1:
            return {}
        m, n, _ = kernel_inputs.mnk_symbolic()
        bm, bn = template_kwargs["BLOCK_M"], template_kwargs["BLOCK_N"]
        num_tiles = CeilDiv(m, bm) * CeilDiv(n, bn)
        device = kernel_inputs.device()
        # Keep arrival counters and partial tiles in separate workspaces:
        # - counters (fixed 1 KiB): ZERO_PER_GRAPH and shared across every
        #   split-K kernel in the graph, so the wrapper zero-fills only 1 KiB
        #   once per graph call and each kernel re-zeroes its counters on exit.
        # - partials: UNINITIALIZED (written before read), so no memset runs
        #   and the buffer is freed right after the kernel instead of staying
        #   live across the whole graph (and unbacked symbols in num_tiles are
        #   allocated at the call site where they are already defined).
        counters = WorkspaceArg(
            count=sympy.Integer(self.SPLIT_K_MAX_TILES),
            zero_mode=WorkspaceZeroMode.ZERO_PER_GRAPH,
            device=device,
            outer_name=WorkspaceArg.shared_name("splitk", device),
            inner_name="ws_ptr",
            dtype=torch.int32,
        )
        partials = WorkspaceArg(
            count=num_tiles * split_k * bm * bn,
            zero_mode=WorkspaceZeroMode.UNINITIALIZED,
            device=device,
            outer_name=WorkspaceArg.unique_name(),
            inner_name="partials_ptr",
            dtype=torch.float32,
        )
        return {"workspace_args": (counters, partials)}

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(kernel_inputs, MMKernelInputs):
            return
        flags = _xpu_descriptor_row_major(kernel_inputs)
        if flags is None:
            return
        dtype_size = kernel_inputs.dtype().itemsize
        _m, _n, k = kernel_inputs.mnk_symbolic()
        store_through_descriptor = (
            self.descriptor_store
            and xpu_descriptor_store_compatible(kernel_inputs.output_layout())
        )
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            if not _tdm_descriptor_blocks_aligned(
                template_kwargs["BLOCK_M"],
                template_kwargs["BLOCK_N"],
                template_kwargs["BLOCK_K"],
                dtype_size,
                a_row_major=flags["A_ROW_MAJOR"],
                b_row_major=flags["B_ROW_MAJOR"],
                block_ok=_tdm_block_legal,
            ):
                continue
            if not _tdm_descriptor_block_fits_k(k, template_kwargs["BLOCK_K"]):
                continue
            if not self._split_k_applies(kernel_inputs, template_kwargs):
                continue
            yield {
                **template_kwargs,
                **flags,
                "NUM_SMS": self._num_sms(),
                # A pointer store of an addmm epilogue goes through an SLM layout conversion.
                # A split-K reduction is the opposite: its descriptor store needs one.
                "tma_store": store_through_descriptor
                and template_kwargs["SPLIT_K"] == 1,
                **self._split_k_kwargs(kernel_inputs, template_kwargs),
            }


@register_template_heuristic(xpu_persistent_mm_template.uid, "xpu")
class XPUPersistentMMTemplateConfigHeuristic(
    XPUDescriptorMMTemplateConfigMixin, XPUConfigHeuristic
):
    """Persistent MM template heuristic for XPU; configs are tuned on Xe2 (BMG)."""

    descriptor_store = True

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = list(self.xpu_persistent_configs)
        self.exhaustive_configs = self.mm_configs

    # A work-group walking at least this many K steps gets a barrier after each tile.
    TILE_BARRIER_MIN_K_STEPS = 1024

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            yield {
                **template_kwargs,
                "TILE_BARRIER_MIN_K_STEPS": self.TILE_BARRIER_MIN_K_STEPS,
            }


@register_template_heuristic(xpu_non_persistent_mm_template.uid, "xpu")
class XPUNonPersistentMMTemplateConfigHeuristic(
    XPUDescriptorMMTemplateConfigMixin, XPUConfigHeuristic
):
    """Non-persistent MM template heuristic for XPU (small M); configs are tuned on Xe2 (BMG)."""

    # TODO: set descriptor_store = True once the Triton pin includes
    # intel/intel-xpu-backend-for-triton#9015 (fixes 1-D addmm bias loads, #8829).

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = list(self.xpu_non_persistent_configs) + list(
            self.xpu_non_persistent_split_k_configs
        )
        self.exhaustive_configs = self.mm_configs

    def _num_sms(self) -> int:
        # Above any reachable work-item count: one work-group per tile (or K-slice).
        return 2**30


@register_template_heuristic(xpu_persistent_mm_template.uid, "xpu", op_name="addmm")
class XPUAddmmPersistentMMTemplateConfigHeuristic(
    AddMMConfigMixin, XPUPersistentMMTemplateConfigHeuristic
):
    """Addmm specific mixin for the XPU persistent mm template"""


@register_template_heuristic(xpu_non_persistent_mm_template.uid, "xpu", op_name="addmm")
class XPUAddmmNonPersistentMMTemplateConfigHeuristic(
    AddMMConfigMixin, XPUNonPersistentMMTemplateConfigHeuristic
):
    """Addmm specific mixin for the XPU non-persistent mm template"""


def _xpu_bmm_descriptor_row_major(
    kernel_inputs: KernelInputs,
) -> dict[str, bool] | None:
    """A_ROW_MAJOR / B_ROW_MAJOR for the XPU bmm descriptor templates, or None when
    they do not take this bmm."""
    if not isinstance(kernel_inputs, MMKernelInputs):
        return None
    mat1, mat2 = kernel_inputs.mat1mat2()
    if not use_triton_xpu_bmm_template(
        mat1, mat2, layout=kernel_inputs.output_layout()
    ):
        return None
    return {
        "A_ROW_MAJOR": bool(tdm_descriptor_row_major(mat1, rank=3)),
        "B_ROW_MAJOR": bool(tdm_descriptor_row_major(mat2, rank=3)),
    }


class XPUDescriptorBMMTemplateConfigMixin(MMTemplateConfigMixin):
    """Kwargs shared by the XPU bmm descriptor templates (defaults NUM_SMS to
    ``get_num_sms()``; non-persistent overrides ``_num_sms()``).

    Unlike the mm templates there is no split-K yet.
    """

    # Subclasses opt in (`descriptor_store = True`) to store the output tile
    # through a rank-3 tensor descriptor when its layout allows it (pure bmm
    # and persistent baddbmm opt in; non-persistent baddbmm overrides back to
    # False pre-#9015). A pointer store of the bf16/fp16 DPAS accumulator
    # degenerates into per-element scatter (`store.ugm.d32x64t`), which costs
    # 4.4x the scalar ALU ops, 2.1x the SEND messages and 4.2x the L3 write
    # requests of one 2D block store, and leaves the DPAS engine at 56% instead
    # of 74% utilization.
    descriptor_store = False

    def __init__(self) -> None:
        super().__init__()
        self.should_scale_configs = False

    def _num_sms(self) -> int:
        return get_num_sms()

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(kernel_inputs, MMKernelInputs):
            return
        flags = _xpu_bmm_descriptor_row_major(kernel_inputs)
        if flags is None:
            return
        dtype_size = kernel_inputs.dtype().itemsize
        _m, _n, k = kernel_inputs.mnk_symbolic()
        store_through_descriptor = (
            self.descriptor_store
            and xpu_descriptor_store_compatible(kernel_inputs.output_layout())
        )
        # Only pure bmm pre-casts acc before the rank-3 reshape (needed for XPU
        # 2D block stores); baddbmm runs addmm_epilogue in fp32 so pre-casting
        # would double-round without unlocking block stores anyway.
        # TODO(intel/intel-xpu-backend-for-triton#9293): drop the pre-cast once
        # the Triton pin sinks the unit-dim reshape through the cast.
        pre_cast_acc = op_name == "bmm"
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            if not _tdm_descriptor_blocks_aligned(
                template_kwargs["BLOCK_M"],
                template_kwargs["BLOCK_N"],
                template_kwargs["BLOCK_K"],
                dtype_size,
                a_row_major=flags["A_ROW_MAJOR"],
                b_row_major=flags["B_ROW_MAJOR"],
                block_ok=_tdm_block_legal,
            ):
                continue
            if not _tdm_descriptor_block_fits_k(k, template_kwargs["BLOCK_K"]):
                continue
            yield {
                **template_kwargs,
                **flags,
                "NUM_SMS": self._num_sms(),
                "OUT_DTYPE": self._dtype_to_triton(kernel_inputs.out_dtype()),
                "PRE_CAST_ACC": pre_cast_acc,
                # `tma_store` is bound by TritonTemplate.generate's signature and
                # only sets kernel.tma_store; the jinja source sees the kwargs, so
                # it needs its own copy of the flag under a name it can read.
                "tma_store": store_through_descriptor,
                "TMA_STORE": store_through_descriptor,
            }


@register_template_heuristic(xpu_persistent_bmm_template.uid, "xpu")
class XPUPersistentBMMTemplateConfigHeuristic(
    XPUDescriptorBMMTemplateConfigMixin, XPUConfigHeuristic
):
    """Persistent descriptor bmm template heuristic for XPU (Xe2/BMG)."""

    descriptor_store = True

    # A work-group walking at least this many K steps gets a barrier after each tile.
    TILE_BARRIER_MIN_K_STEPS = 1024

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = list(self.xpu_persistent_configs)
        self.exhaustive_configs = self.mm_configs

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        for template_kwargs in super()._get_template_configs_impl(
            kernel_inputs, op_name, **kwargs
        ):
            yield {
                **template_kwargs,
                "TILE_BARRIER_MIN_K_STEPS": self.TILE_BARRIER_MIN_K_STEPS,
            }


@register_template_heuristic(xpu_non_persistent_bmm_template.uid, "xpu")
class XPUNonPersistentBMMTemplateConfigHeuristic(
    XPUDescriptorBMMTemplateConfigMixin, XPUConfigHeuristic
):
    """Non-persistent descriptor bmm template heuristic for XPU."""

    descriptor_store = True

    def __init__(self) -> None:
        super().__init__()
        self.mm_configs = list(self.xpu_non_persistent_configs)
        self.exhaustive_configs = self.mm_configs

    def _num_sms(self) -> int:
        # Above any reachable tile count, so the grid has one work-group per tile.
        return 2**30


@register_template_heuristic(xpu_persistent_bmm_template.uid, "xpu", op_name="baddbmm")
class XPUBaddbmmPersistentBMMTemplateConfigHeuristic(
    AddMMConfigMixin, XPUPersistentBMMTemplateConfigHeuristic
):
    """Baddbmm specific mixin for the XPU persistent bmm template"""


@register_template_heuristic(
    xpu_non_persistent_bmm_template.uid, "xpu", op_name="baddbmm"
)
class XPUBaddbmmNonPersistentBMMTemplateConfigHeuristic(
    AddMMConfigMixin, XPUNonPersistentBMMTemplateConfigHeuristic
):
    """Baddbmm specific mixin for the XPU non-persistent bmm template"""

    # TODO(intel/intel-xpu-backend-for-triton#9015): re-enable once the Triton
    # pin includes #9015/#8829. Because baddbmm runs addmm_epilogue in fp32
    # before casting to bf16/fp16, a rank-3 descriptor store falls back to SLM
    # staging on pre-#9015 Triton, costing 4-19% on small/medium non-persistent
    # shapes; persistent baddbmm still wins by 21-27% on large shapes and keeps
    # descriptor_store = True.
    descriptor_store = False


def _use_xpu_grouped_mm_descriptor_store(
    layout: Layout, a_is_2d: bool, b_is_2d: bool
) -> bool:
    """Whether a ragged-M grouped GEMM can store its output tiles through a
    descriptor ending at each group's last row: XPU masked pointer stores bound
    by a runtime group size cannot lower to 2D block stores, but a descriptor
    store can, letting the hardware drop rows past the group. A single output row
    drops out of the store index and leaves a 1D descriptor for the 2D tile. Each
    group's descriptor starts at row 0, so the whole output's max offset must fit
    in int32, as for the operand descriptors."""
    if (
        not a_is_2d
        or b_is_2d
        or V.graph.sizevars.statically_known_equals(layout.size[-2], 1)
    ):
        return False
    conditions = _xpu_descriptor_store_conditions(layout)
    max_offset = _descriptor_max_offset(layout.size, layout.stride)
    return conditions is not None and _commit_xpu_descriptor_conditions(
        conditions, [[*layout.size, max_offset]]
    )


@register_template_heuristic(triton_grouped_mm_template.uid, "xpu")
class XPUGroupedMMTemplateConfigHeuristic(
    GemmMaxAutotuneTemplateConfigHeuristics, XPUConfigHeuristic
):
    """Grouped MM template heuristic for XPU; configs are tuned on Xe2 (BMG)."""

    def _tiles(
        self, g: Any, m: Any, n: Any, k: Any, a_is_2d: bool, b_is_2d: bool
    ) -> tuple[list[BaseConfig], bool]:
        if has_free_symbols((g, m)):
            return self.xpu_grouped_mm_configs, False
        if g == 0:
            return [], False
        tiles = self.xpu_grouped_mm_configs
        small_problem = False
        if not has_free_symbols((n,)):
            # Ragged M or N gives a 2D output, otherwise it is [g, m, n].
            num_outputs = m * n if a_is_2d != b_is_2d else g * m * n
            if num_outputs <= 2**20:
                tiles = tiles + self.xpu_grouped_mm_small_problem_configs
                small_problem = True
        n_avg = (
            None
            if has_free_symbols((n,))
            else int(n // g if (not a_is_2d and b_is_2d) else n)
        )
        k_avg = (
            None
            if has_free_symbols((k,))
            else int(k // g if (a_is_2d and b_is_2d) else k)
        )
        fit_k = not (a_is_2d and b_is_2d) and not V.graph.sizevars.statically_known_lt(
            k, 32
        )
        m_avg = int(m // g if (a_is_2d and not b_is_2d) else m)
        large_gemm = (
            m_avg >= 2048
            and n_avg is not None
            and n_avg >= 4096
            and k_avg is not None
            and k_avg >= 4096
        )
        max_large_stages = 2 if (k_avg is not None and k_avg > 8192) else 3
        # Tall tiles waste the rows of small groups, short tiles lose on large groups,
        # and on large GEMMs narrower tiles or deep prefetch stages win short boost-clock
        # autotune runs before throttling or overfilling L1 under sustained load.
        return (
            [
                c
                for c in tiles
                if c.block_m <= max(16, 2 * m_avg)
                and not (m_avg >= 512 and c.block_m <= 32)
                and not (
                    large_gemm
                    and (
                        c.block_m * c.block_n < 256 * 256
                        or c.num_stages > max_large_stages
                    )
                )
                and not (m_avg >= 4096 and c.num_stages > 3)
                and (not fit_k or _tdm_descriptor_block_fits_k(k, c.block_k))
            ],
            small_problem,
        )

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
        **kwargs,
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(kernel_inputs, GroupedMMKernelInputs):
            raise AssertionError("Expect GroupedMMKernelInputs")
        mat_a, mat_b = kernel_inputs.mat1mat2()
        a_rank = len(mat_a.get_size())
        b_rank = len(mat_b.get_size())
        a_is_2d = a_rank == 2
        b_is_2d = b_rank == 2
        template_kwargs = {
            "SCALED": False,
            "A_IS_2D": a_is_2d,
            "B_IS_2D": b_is_2d,
            "A_IS_K_MAJOR": bool(tdm_descriptor_row_major(mat_a, rank=a_rank)),
            "B_IS_K_MAJOR": not tdm_descriptor_row_major(mat_b, rank=b_rank),
            "USE_FAST_ACCUM": False,
            "USE_TMA_LOAD": True,
            "USE_EXPERIMENTAL_MAKE_TENSOR_DESCRIPTOR": False,
            "TILE_BARRIER": True,
        }
        # Each tile also gets a config that stores through per-group descriptors.
        layout = kernel_inputs.output_layout()
        use_desc_store = _use_xpu_grouped_mm_descriptor_store(layout, a_is_2d, b_is_2d)
        g = kernel_inputs.num_groups()
        m, n, k = kernel_inputs.mnk_symbolic()
        static_gmn = not has_free_symbols((g, m, n))
        num_sms = get_num_sms()
        tiles, small_problem = self._tiles(g, m, n, k, a_is_2d, b_is_2d)
        for c in tiles:
            # L2-resident small problems benefit from 2 w16 work-groups per Xe-core;
            # larger problems keep 1 work-group per Xe-core to preserve L1/L2 capacity.
            programs = 2 * num_sms if (small_problem and c.num_warps <= 16) else num_sms
            if static_gmn:
                m_tiles = (int(m) + c.block_m - 1) // c.block_m
                n_tiles = (int(n) + c.block_n - 1) // c.block_n
                if a_is_2d and not b_is_2d:
                    max_tiles = (m_tiles + int(g)) * n_tiles
                elif b_is_2d and not a_is_2d:
                    max_tiles = m_tiles * (n_tiles + int(g))
                else:
                    max_tiles = int(g) * m_tiles * n_tiles
                programs = min(programs, max(1, max_tiles))
            # Minimize concurrent L2 working set on tall tiles: `programs` active tiles
            # in a GROUP_M band span `g * BLOCK_M` A-rows and `(programs / g) * BLOCK_N`
            # B-cols, minimized at g = sqrt(programs * BLOCK_N / BLOCK_M). Short tiles
            # (BLOCK_M <= 64) target small-M groups where a single band already covers M
            # and keep GROUP_M=1 to avoid int64 band div/mod in the inner loop.
            group_m = (
                max(1, round(math.sqrt(programs * c.block_n / c.block_m)))
                if c.block_m >= 128
                else 1
            )
            for desc_store in (False, True) if use_desc_store else (False,):
                yield {
                    **template_kwargs,
                    "BLOCK_M": c.block_m,
                    "BLOCK_N": c.block_n,
                    "BLOCK_K": c.block_k,
                    "GROUP_M": group_m,
                    "NUM_SMS": programs,
                    "num_stages": c.num_stages,
                    "num_warps": c.num_warps,
                    # tma_store only sets kernel.tma_store; the jinja reads TMA_STORE.
                    "tma_store": desc_store,
                    "TMA_STORE": desc_store,
                }


@register_template_heuristic(mm_plus_mm_template.uid, "xpu")
class XPUMMPlusMMTemplateConfigHeuristic(
    MMPlusMMTemplateConfigMixin, XPUConfigHeuristic
):
    """MM Plus MM template heuristic for XPU"""

    # See MMTemplateConfigMixin.ascending_k.
    ascending_k = True

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use mm_plus_mm_configs
        self.mm_configs = self.mm_plus_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.mm_plus_mm_configs


# MTIA template-specific classes


@register_template_heuristic(mm_template.uid, "mtia")
@register_template_heuristic(bmm_template.uid, "mtia")
class MTIAMMTemplateConfigHeuristic(MMTemplateConfigMixin, MTIAConfigHeuristic):
    """Standard MM template heuristic for MTIA"""


@register_template_heuristic(mm_template.uid, "mtia", op_name="addmm")
@register_template_heuristic(bmm_template.uid, "mtia", op_name="baddbmm")
class MTIAAddMMTemplateConfigHeuristic(AddMMConfigMixin, MTIAMMTemplateConfigHeuristic):
    """Addmm specific mixin for MTIA"""


@register_template_heuristic(mm_template.uid, "mtia", op_name="scaled_mm")
class MTIAScaledMMTemplateConfigHeuristic(ScaledMMConfigMixin, MTIAConfigHeuristic):
    """Scaled MM template heuristic for MTIA (non-TMA)"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use scaled_mm_configs
        self.mm_configs = self.scaled_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.scaled_mm_configs


@register_template_heuristic(mm_template.uid, "mtia", op_name="int_mm")
class MTIAInt8MMTemplateConfigHeuristic(INT8MMTemplateConfigMixin, MTIAConfigHeuristic):
    """Int8 MM template heuristic for MTIA"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use int8_mm_configs
        self.mm_configs = self.int8_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.int8_mm_configs


@register_template_heuristic(mm_plus_mm_template.uid, "mtia")
class MTIAMMPlusMMTemplateConfigHeuristic(
    MMPlusMMTemplateConfigMixin, MTIAConfigHeuristic
):
    """MM Plus MM template heuristic for MTIA"""

    def __init__(self) -> None:
        super().__init__()
        # Override mm_configs to use mm_plus_mm_configs
        self.mm_configs = self.mm_plus_mm_configs
        # NOTE: overriding exhaustive configs here to be the same as mm_configs
        # as we haven't validated exhaustive support here yet
        # TODO(coconutruben): remove this once we have validated exhaustive support
        # for scaled_mm
        self.exhaustive_configs = self.mm_plus_mm_configs
