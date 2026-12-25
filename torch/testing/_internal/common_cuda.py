# mypy: ignore-errors

r"""This file is allowed to initialize CUDA context when imported."""

import functools
import threading
from collections.abc import Callable
from typing import Any

import torch
import torch.cuda
from torch.testing._internal.common_utils import (
    _restore_fp32_precision, _snapshot_fp32_precision, LazyVal, TEST_NUMBA, TEST_WITH_ROCM,
    TEST_CUDA, IS_WINDOWS, IS_MACOS, TEST_XPU, TEST_MTIA)
from torch.testing._internal.common_xpu import PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU
from torch.utils._import_utils import _check_module_exists
import inspect
import contextlib
import os
import unittest


CUDA_ALREADY_INITIALIZED_ON_IMPORT = torch.cuda.is_initialized()


TEST_MULTIGPU = TEST_CUDA and torch.cuda.device_count() >= 2
CUDA_DEVICE = torch.device("cuda:0") if TEST_CUDA else None
CUDA_DEVICE_IS_INTEGRATED = LazyVal(
    lambda: TEST_CUDA
    and bool(torch.cuda.get_device_properties(CUDA_DEVICE).is_integrated)
)


def with_limited_cuda_memory_on_integrated_device(
    limit_mb: int,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(test: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(test)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not CUDA_DEVICE_IS_INTEGRATED:
                return test(*args, **kwargs)

            original_fraction = torch.cuda.get_per_process_memory_fraction(CUDA_DEVICE)
            torch.cuda.empty_cache()
            reserved = torch.cuda.memory_reserved(CUDA_DEVICE)
            total = torch.cuda.get_device_properties(CUDA_DEVICE).total_memory
            fraction = (reserved + limit_mb * 1024**2) / total
            torch.cuda.set_per_process_memory_fraction(fraction, CUDA_DEVICE)
            try:
                return test(*args, **kwargs)
            finally:
                torch.cuda.empty_cache()
                torch.cuda.set_per_process_memory_fraction(
                    original_fraction, CUDA_DEVICE
                )

        return wrapped

    return decorator


# note: if ROCm is targeted, TEST_CUDNN is code for TEST_MIOPEN
if TEST_WITH_ROCM:
    TEST_CUDNN = LazyVal(lambda: TEST_CUDA)
else:
    TEST_CUDNN = LazyVal(lambda: TEST_CUDA and torch.backends.cudnn.is_acceptable(torch.tensor(1., device=CUDA_DEVICE)))

TEST_CUDNN_VERSION = LazyVal(lambda: torch.backends.cudnn.version() if TEST_CUDNN else 0)

def _rocm_version_str():
    """ROCm release version string, or None when this is not a ROCm build.

    torch.version.hip is the HIP runtime version. It tracks the ROCm release
    version on shipped ROCm but not on preview builds, so prefer
    torch.version.rocm and fall back only for builds that never recorded it.
    """
    if torch.version.hip is None:
        return None
    return getattr(torch.version, 'rocm', None) or torch.version.hip

def _rocm_major_minor():
    version = _rocm_version_str()
    if version is None:
        return (0, 0)
    return tuple(int(v) for v in version.split('.')[:2])

ROCM_VERSION = LazyVal(_rocm_major_minor)

# Cuspy needs both the cupti-python bindings and the build-generated
# _cupti_stubs catalogs (emitted only on CUPTI >= 13.5 builds where the field-id codegen
# ran); the module hard-imports the latter, so guard on both to skip (not error) where
# the stubs were not generated.
TEST_CUPTI = (
    _check_module_exists("cupti")
    and _check_module_exists("torch.profiler._cuspy._cupti_stubs")
    and not TEST_WITH_ROCM
)

def _cupti_version():
    if not TEST_CUPTI:
        return 0
    try:
        from torch.profiler._cuspy.cupti_python import pylibcupti
        return pylibcupti().get_version()
    except Exception:
        return 0


# Also gate on the build's CUDA: the cupti-python wheel pulls in its own (newer) libcupti,
# so a CUDA 13.2 runner can still load a libcupti >= 13.5.
TEST_CUPTI_V13_5 = LazyVal(
    lambda: TEST_CUPTI and _get_torch_cuda_version() >= (13, 5) and _cupti_version() >= 130500
)


def _cuda_graph_tools_id_available():
    # cudaGraphNodeGetToolsId needs cuda-bindings >= 13.1 *and* a CUDA driver
    # >= 13.1 (or cuda-compat), which is independent of the libcupti version:
    # a CUDA 13.0 runner can ship libcupti >= 13.3 and still lack the API.
    # is_available() probes the driver and caches the result.
    try:
        from torch.cuda.graph_annotations import is_available
        return is_available()
    except Exception:
        return False


TEST_CUDA_GRAPH_TOOLS_ID = LazyVal(_cuda_graph_tools_id_available)

# NVIDIA SM only. On ROCm, get_device_capability() is a gfx version, not an SM
# number (gfx90a -> (9, 0), gfx1100 -> (11, 0), gfx1201 -> (12, 0)).
def _sm_or_later(major: int, minor: int) -> bool:
    return (
        torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (major, minor)
    )

SM53OrLater = LazyVal(lambda: _sm_or_later(5, 3))
SM60OrLater = LazyVal(lambda: _sm_or_later(6, 0))
SM70OrLater = LazyVal(lambda: _sm_or_later(7, 0))
SM75OrLater = LazyVal(lambda: _sm_or_later(7, 5))
SM80OrLater = LazyVal(lambda: _sm_or_later(8, 0))
SM89OrLater = LazyVal(lambda: _sm_or_later(8, 9))
SM90OrLater = LazyVal(lambda: _sm_or_later(9, 0))
SM100OrLater = LazyVal(lambda: _sm_or_later(10, 0))
SM120OrLater = LazyVal(lambda: _sm_or_later(12, 0))
# On ROCm the device capability is the gfx version, e.g. (9, 4) for gfx942.
GFX12OrLater = LazyVal(lambda: TEST_WITH_ROCM and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (12, 0))
BF16X9_API_SUPPORTED = LazyVal(
    lambda: TEST_CUDA
    and not TEST_WITH_ROCM
    and _get_torch_cuda_version() >= (12, 9)
)
BF16X9_SUPPORTED = LazyVal(
    lambda: BF16X9_API_SUPPORTED
    and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
)

IS_THOR = LazyVal(lambda: torch.cuda.is_available() and torch.version.cuda is not None and
                  ((torch.cuda.get_device_capability() == (11, 0) and int(torch.version.cuda[:2]) >= 13) or
                   (torch.cuda.get_device_capability() == (10, 1) and int(torch.version.cuda[:2]) < 13)))
IS_JETSON = LazyVal(lambda: torch.cuda.is_available() and (torch.cuda.get_device_capability() in [(7, 2), (8, 7)] or IS_THOR))
# A MIG slice reports its profile in the device name, e.g. "NVIDIA A100-SXM4-40GB MIG 1g.5gb".
IS_MIG = LazyVal(lambda: torch.cuda.is_available() and torch.version.cuda is not None and
                 "MIG" in torch.cuda.get_device_name().split())
# These exact-match SM predicates identify specific NVIDIA architectures and must
# be False on ROCm, where torch.cuda.get_device_capability() returns the gfx-arch
# version and collides with NVIDIA capability tuples (e.g. gfx90a reads as (9, 0)).
IS_SM89 = LazyVal(lambda: torch.version.hip is None and torch.cuda.is_available() and
                  torch.cuda.get_device_capability() == (8, 9))
IS_SM90 = LazyVal(lambda: torch.version.hip is None and torch.cuda.is_available() and
                  torch.cuda.get_device_capability() == (9, 0))
IS_SM100 = LazyVal(lambda: torch.version.hip is None and torch.cuda.is_available() and
                   torch.cuda.get_device_capability() == (10, 0))
IS_SM10X = LazyVal(lambda: torch.version.hip is None and torch.cuda.is_available() and
                   torch.cuda.get_device_capability()[0] == 10)
IS_SM12X = LazyVal(lambda: torch.version.hip is None and torch.cuda.is_available() and
                   torch.cuda.get_device_capability()[0] == 12)

# Substrings a subprocess prints when it dies from a device-side assert, or
# from the GPU fault ROCm reports instead when device-side asserts are not
# enabled. Tests that trigger a device assert in a child process should check
# its output with has_device_side_assert rather than growing a local copy.
DEVICE_ASSERT_MARKERS = (
    "device-side assert triggered",  # CUDA
    "Assertion `",  # CUDA/ROCm device-side printf: Assertion `cond` failed.
    "HSA_STATUS_ERROR_EXCEPTION",  # ROCm with TORCH_USE_HIP_DSA
    "Device-side assertion",  # ROCm with TORCH_USE_HIP_DSA
    "hipErrorLaunchFailure",
    "launch failure",  # covers "unspecified launch failure"
    "illegal memory access",
    "Memory access fault",  # ROCm 7.14+ VM fault abort
)

def has_device_side_assert(output):
    return any(marker in output for marker in DEVICE_ASSERT_MARKERS)

@contextlib.contextmanager
def blas_library_context(backend):
    prev_backend = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library(backend)
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(prev_backend)

# Same rule as CUDAHooks::isGPUArch: an unanchored substring match on
# gcnArchName. The match stops when the next character is '-'. A ':'
# feature suffix still belongs to the matched target, so "gfx1250"
# matches "gfx1250:xnack-" and not "gfx1250-strict". Family prefixes
# such as "gfx94" still match. evaluate_gfx_arch_within matches the
# offload target exactly after splitting on ':', so "gfx94" does not
# match "gfx942" there.
def gcn_arch_matches(gcn_name, arch):
    start = 0
    while True:
        found = gcn_name.find(arch, start)
        if found < 0:
            return False
        end = found + len(arch)
        if end >= len(gcn_name) or gcn_name[end] != "-":
            return True
        start = found + 1


def evaluate_gfx_arch_within(arch_list):
    if not torch.cuda.is_available():
        return False
    gcn_arch_name = torch.cuda.get_device_properties('cuda').gcnArchName
    effective_arch = os.environ.get('PYTORCH_DEBUG_FLASH_ATTENTION_GCN_ARCH_OVERRIDE', gcn_arch_name)
    # gcnArchName is "<offload-target>:<features>", for example
    # gfx90a:sramecc+:xnack-. Match the offload target exactly.
    # "gfx1250" does not match gfx1250-strict, and a family prefix such
    # as "gfx94" does not match gfx942.
    target = effective_arch.split(":", 1)[0]
    return target in arch_list

# Per-generation gfx targets, ordered oldest -> newest. Each "OrLater" helper
# below unions its own generation with every newer one, so the predicates are
# nested by construction: CDNA5OrLater => CDNA3OrLater => CDNA2OrLater.
_CDNA2_ARCHS = ["gfx90a"]
_CDNA3_ARCHS = ["gfx942", "gfx950"]
# GFX1250 / gfx1250-strict (CDNA 5)
_CDNA5_ARCHS = ["gfx1250", "gfx1250-strict"]
# GFX11 (RDNA 3 and RDNA 3.5)
_RDNA3_ARCHS = ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"]
# GFX11.7 uses the GFX12-style 128-bit WMMA interface.
_GFX117X_ARCHS = ["gfx1170", "gfx1171"]
# GFX12 (RDNA 4)
_RDNA4_ARCHS = ["gfx1200", "gfx1201"]

def CDNA5OrLater():
    return evaluate_gfx_arch_within(_CDNA5_ARCHS)

def CDNA3OrLater():
    return evaluate_gfx_arch_within(_CDNA3_ARCHS + _CDNA5_ARCHS)

def CDNA2OrLater():
    return evaluate_gfx_arch_within(_CDNA2_ARCHS + _CDNA3_ARCHS + _CDNA5_ARCHS)

def RDNA3OrLater():
    return evaluate_gfx_arch_within(_RDNA3_ARCHS + _GFX117X_ARCHS + _RDNA4_ARCHS)

# Archs that take the opportunistic_fastAtomicAdd path (packed 2x16 atomics + DPP
# lane coalescing) in ScatterGatherKernel.cu. Keep in sync with that kernel's arch
# gate; this is intentionally not CDNA3OrLater (gfx1250/gfx1250-strict use
# plain fastAtomicAdd).
def gfx_arch_supports_opportunistic_fastatomics():
    return evaluate_gfx_arch_within(["gfx942", "gfx950"])

def evaluate_platform_supports_flash_attention():
    if TEST_WITH_ROCM:
        # gfx1250-strict uses the AOTriton gfx1250 image.
        # The arch match is exact, so list strict itself; "gfx1250" does
        # not cover it.
        # The CK FAv3/AITER codegen is not wired for gfx1250
        # (see aten/src/ATen/native/transformers/hip/flash_attn/ck/fav_v3/CMakeLists.txt).
        arch_list = ["gfx90a", "gfx942", "gfx1100", "gfx1201", "gfx950", "gfx1250", "gfx1250-strict"]
        if os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0") != "0":
            arch_list += ["gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200"]
        return evaluate_gfx_arch_within(arch_list)
    if TEST_CUDA:
        return SM80OrLater
    if TEST_XPU:
        return PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU
    if TEST_MTIA:
        return True
    return False

def evaluate_platform_supports_ck_sdpa():
    if TEST_WITH_ROCM:
        return torch.backends.cuda.is_ck_sdpa_available()
    else:
        return False

# Gate for RDNA 3/3.5, which supports SDPA but up to 256
def evaluate_platform_sdpa_supports_hdim512():
    if not TEST_WITH_ROCM:
        return True
    if not torch.cuda.is_available():
        return False
    gcn_arch_name = torch.cuda.get_device_properties('cuda').gcnArchName
    if gcn_arch_name.startswith('gfx11'):
        return False
    return True


def evaluate_platform_supports_efficient_attention():
    if TEST_WITH_ROCM:
        # gfx1250-strict uses the AOTriton gfx1250 image.
        # The arch match is exact, so list strict itself; "gfx1250" does
        # not cover it.
        # The CK FAv3/AITER codegen is not wired for gfx1250
        # (see aten/src/ATen/native/transformers/hip/flash_attn/ck/fav_v3/CMakeLists.txt).
        arch_list = ["gfx90a", "gfx942", "gfx1100", "gfx1201", "gfx950", "gfx1250", "gfx1250-strict"]
        if os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0") != "0":
            arch_list += ["gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200"]
        return evaluate_gfx_arch_within(arch_list)
    if TEST_CUDA:
        return True
    if TEST_XPU:
        # XPU's EFFICIENT_ATTENTION resolves to the math fallback in
        # select_sdp_backend_xpu, not a fused kernel (intel/torch-xpu-ops#6282
        # tracks a real implementation).
        return False
    if TEST_MTIA:
        return True
    return False

def evaluate_platform_supports_cudnn_attention():
    return (not TEST_WITH_ROCM) and SM80OrLater and (TEST_CUDNN_VERSION >= 90000)

def evaluate_platform_supports_green_context():
    from torch.cuda._utils import _ensure_green_context_supported
    try:
        _ensure_green_context_supported()
        return True
    except RuntimeError:
        return False

PLATFORM_SUPPORTS_FLASH_ATTENTION: bool = LazyVal(lambda: evaluate_platform_supports_flash_attention())
PLATFORM_SUPPORTS_MEM_EFF_ATTENTION: bool = LazyVal(lambda: evaluate_platform_supports_efficient_attention())
PLATFORM_SUPPORTS_CUDNN_ATTENTION: bool = LazyVal(lambda: evaluate_platform_supports_cudnn_attention())
# This condition always evaluates to PLATFORM_SUPPORTS_MEM_EFF_ATTENTION but for logical clarity we keep it separate
PLATFORM_SUPPORTS_FUSED_ATTENTION: bool = LazyVal(lambda: PLATFORM_SUPPORTS_FLASH_ATTENTION or
                                                  PLATFORM_SUPPORTS_CUDNN_ATTENTION or
                                                  PLATFORM_SUPPORTS_MEM_EFF_ATTENTION)

PLATFORM_SUPPORTS_FUSED_SDPA: bool = TEST_CUDA and not TEST_WITH_ROCM

PLATFORM_SUPPORTS_CK_SDPA: bool = LazyVal(lambda: evaluate_platform_supports_ck_sdpa())

PLATFORM_FUSED_ATTENTION_SUPPORTS_HDIM512: bool = LazyVal(lambda: evaluate_platform_sdpa_supports_hdim512())

def evaluate_platform_supports_bf16():
    if torch.version.cuda:
        return SM80OrLater
    elif torch.version.hip:
        return True
    elif TEST_XPU:
        return True
    return False


def evaluate_platform_supports_bf16_atomics():
    if torch.version.cuda:
        return SM80OrLater
    elif torch.version.hip:
        return ROCM_VERSION >= (8, 0)
    return False


def evaluate_platform_supports_half_atomics():
    if torch.version.hip:
        return ROCM_VERSION >= (8, 0)
    return True


def _cuda_sm_or_any_rocm(sm_gate):
    if torch.version.cuda:
        return bool(sm_gate)
    return bool(torch.version.hip) and TEST_CUDA


def evaluate_platform_supports_async_input_mm():
    if torch.version.cuda:
        return SM90OrLater
    return evaluate_gfx_arch_within(["gfx942", "gfx950"])


PLATFORM_SUPPORTS_BF16: bool = LazyVal(lambda: evaluate_platform_supports_bf16())
PLATFORM_SUPPORTS_BF16_ATOMICS: bool = LazyVal(lambda: evaluate_platform_supports_bf16_atomics())
PLATFORM_SUPPORTS_HALF_ATOMICS: bool = LazyVal(lambda: evaluate_platform_supports_half_atomics())
# cuBLAS/cuSPARSE reduced-precision (fp16/bf16) GEMM and SDDMM
PLATFORM_SUPPORTS_REDUCED_PRECISION_BLAS: bool = LazyVal(lambda: _cuda_sm_or_any_rocm(SM53OrLater))
# A kernel spinning on a host-written flag with a system-scope relaxed load
PLATFORM_SUPPORTS_SYSTEM_SCOPE_SPIN_WAIT: bool = LazyVal(lambda: _cuda_sm_or_any_rocm(SM70OrLater))
# A GPU that Triton can target; says nothing about whether Triton is installed
PLATFORM_SUPPORTS_TRITON: bool = LazyVal(lambda: _cuda_sm_or_any_rocm(SM70OrLater))
PLATFORM_SUPPORTS_INT_MM: bool = LazyVal(lambda: _cuda_sm_or_any_rocm(SM80OrLater))
# Inductor GPU codegen (torch.compile, aoti_eager) in tests with an SM80 floor on CUDA
PLATFORM_SUPPORTS_INDUCTOR_GPU_CODEGEN: bool = LazyVal(lambda: _cuda_sm_or_any_rocm(SM80OrLater))
# Inductor bf16 index_put(accumulate=True): tl.atomic_add on SM90, a fallback on ROCm
PLATFORM_SUPPORTS_INDUCTOR_BF16_ATOMIC_ADD: bool = LazyVal(lambda: _cuda_sm_or_any_rocm(SM90OrLater))
# grouped_mm and foreach.mm tests: the grouped GEMM kernels need SM90 on CUDA
PLATFORM_SUPPORTS_GROUPED_GEMM: bool = LazyVal(lambda: _cuda_sm_or_any_rocm(SM90OrLater))
# FSDP comm over symmetric memory; ROCm archs are narrowed by PLATFORM_SUPPORTS_SYMM_MEM
PLATFORM_SUPPORTS_FSDP_SYMM_MEM: bool = LazyVal(lambda: _cuda_sm_or_any_rocm(SM90OrLater))
PLATFORM_SUPPORTS_ASYNC_INPUT_MM: bool = LazyVal(lambda: evaluate_platform_supports_async_input_mm())

PLATFORM_SUPPORTS_GREEN_CONTEXT: bool = LazyVal(lambda: evaluate_platform_supports_green_context())

def evaluate_platform_supports_workqueue_config():
    from torch.cuda._utils import _ensure_green_context_supported, _ensure_resource_partitioning_supported
    try:
        _ensure_green_context_supported()
        _ensure_resource_partitioning_supported()
        return True
    except RuntimeError:
        return False

PLATFORM_SUPPORTS_WORKQUEUE_CONFIG: bool = LazyVal(lambda: evaluate_platform_supports_workqueue_config())

def evaluate_platform_supports_fp8():
    if torch.cuda.is_available():
        if torch.version.hip:
            archs = ['gfx94']
            if ROCM_VERSION >= (6, 5):
                # OCP fp8 (e4m3fn/e5m2) in scaled_mm requires ROCm 6.5+; see
                # the ROCM_VERSION checks in aten/src/ATen/native/cuda/ScaledBlas.cpp.
                # gfx120 and gfx95 only support OCP, so gate them on 6.5.
                archs.extend(['gfx95', 'gfx120'])
            if ROCM_VERSION >= (7, 14):
                archs.extend(['gfx1250', 'gfx1250-strict'])
            if ROCM_VERSION >= (10, 3):
                archs.extend(["gfx1170", "gfx1171"])
            gcn_name = torch.cuda.get_device_properties(0).gcnArchName
            return any(gcn_arch_matches(gcn_name, arch) for arch in archs)
        else:
            return SM90OrLater or torch.cuda.get_device_capability() == (8, 9)
    if torch.xpu.is_available():
        return True
    # As CPU supports FP8 and is always available, return True.
    return True

def evaluate_platform_supports_fp8_grouped_gemm():
    if torch.cuda.is_available():
        if torch.version.hip:
            if "USE_MSLK" not in torch.__config__.show():
                return False
            # gfx1250/gfx1250-strict omitted: MSLK only builds gfx942/gfx950
            # kernels (see aten/src/ATen/CMakeLists.txt). Add them once MSLK does.
            archs = ['gfx942', 'gfx950']
            gcn_name = torch.cuda.get_device_properties(0).gcnArchName
            return any(gcn_arch_matches(gcn_name, arch) for arch in archs)
        else:
            return SM90OrLater and not SM100OrLater
    if torch.xpu.is_available():
        return True
    if torch.backends.mps.is_available():
        return True
    return False

def evaluate_platform_supports_mx_gemm():
    if torch.cuda.is_available():
        if torch.version.hip:
            if ROCM_VERSION >= (7, 0):
                gcn_name = torch.cuda.get_device_properties(0).gcnArchName
                if gcn_arch_matches(gcn_name, 'gfx950'):
                    return True
                # gcn_arch_matches("gfx1250") stops at '-', so name strict too.
                return ROCM_VERSION >= (7, 14) and any(
                    gcn_arch_matches(gcn_name, arch) for arch in _CDNA5_ARCHS
                )
        else:
            return SM100OrLater
    if torch.xpu.is_available():
        return True
    # MXFP8 and NVFP4 on MPS; MXFP4 is not implemented there
    if torch.backends.mps.is_available():
        return True
    return False

def evaluate_platform_supports_mxfp4_gemm():
    if IS_WINDOWS or not torch.cuda.is_available():
        return False
    if torch.version.hip:
        return evaluate_platform_supports_mx_gemm()
    return (
        "USE_MSLK" in torch.__config__.show()
        and torch.cuda.get_device_capability()[0] in (10, 11)
    )

def evaluate_platform_supports_mxfp8_cast():
    if torch.cuda.is_available():
        if torch.version.hip:
            # TODO(future PR): add ROCm support for hardware natively supporting
            # mxfp8 gemm. While technically the casts can be added on any
            # hardware with emulation, we have no plans to do so.
            return False
        else:
            # On NVIDIA, we have implementations for CUDA capability 10.0+
            return SM100OrLater
    # TODO(future PR): XPU, only on hardware which natively supports mxfp8
    # gemm. While technically the casts can be added on any hardware
    # with emulation, we have no plans to do so.
    return False

def evaluate_platform_supports_mxfp8_grouped_gemm():
    if torch.cuda.is_available() and not torch.version.hip:
        built_with_mslk = "USE_MSLK" in torch.__config__.show()
        return built_with_mslk and IS_SM100
    if torch.xpu.is_available():
        return True
    # MXFP8 and NVFP4 for 2d x 3d and 2d x 2d inputs on MPS
    if torch.backends.mps.is_available():
        return True
    return False

def hipsparselt_supported_archs():
    # Keep in sync with hipSparseLtSupportedArchs() in
    # aten/src/ATen/native/sparse/cuda/cuSPARSELtOps.cpp. Gating on a wider set
    # than the runtime supports turns a skip into a hard TORCH_CHECK failure.
    if ROCM_VERSION >= (7, 14):
        return ['gfx942', 'gfx950', 'gfx1250', 'gfx1250-strict']
    elif ROCM_VERSION >= (7, 12):
        return ['gfx942', 'gfx950']
    return []

def evaluate_platform_supports_hipsparselt():
    return bool(torch.version.hip) and evaluate_gfx_arch_within(hipsparselt_supported_archs())

def evaluate_platform_supports_cublaslt_grouped_gemm(min_cuda_version=(13, 3)):
    return (
        TEST_CUDA
        and not TEST_WITH_ROCM
        and SM90OrLater
        and not SM120OrLater
        and _get_torch_cuda_version() >= min_cuda_version
    )

def evaluate_platform_supports_cublaslt_mnk4():
    return (
        TEST_CUDA
        and not TEST_WITH_ROCM
        and torch.cuda.get_device_capability()[0] in (10, 11)
        and _get_torch_cuda_version() >= (13, 4)
        and int(dict(torch.cuda.tunable.get_validators())["CUBLASLT_VERSION"]) >= 130801
    )

def evaluate_platform_supports_fp8_sparse():
    if torch.cuda.is_available():
        if torch.version.hip:
            return evaluate_platform_supports_hipsparselt()
        else:
            return (
                (SM90OrLater or torch.cuda.get_device_capability() == (8, 9))
                and torch.backends.cusparselt.is_available()
                and torch.backends.cusparselt.version() >= 602
            )
    return False

PLATFORM_SUPPORTS_MX_GEMM: bool = LazyVal(lambda: evaluate_platform_supports_mx_gemm())
PLATFORM_SUPPORTS_MXFP4_GEMM: bool = LazyVal(lambda: evaluate_platform_supports_mxfp4_gemm())
PLATFORM_SUPPORTS_MXFP8_CAST: bool = LazyVal(lambda: evaluate_platform_supports_mxfp8_cast())
PLATFORM_SUPPORTS_FP8: bool = LazyVal(lambda: evaluate_platform_supports_fp8())
PLATFORM_SUPPORTS_FP8_SPARSE: bool = LazyVal(lambda: evaluate_platform_supports_fp8_sparse())
PLATFORM_SUPPORTS_FP8_GROUPED_GEMM: bool = LazyVal(lambda: evaluate_platform_supports_fp8_grouped_gemm())
PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM: bool = LazyVal(lambda: evaluate_platform_supports_mxfp8_grouped_gemm())
PLATFORM_SUPPORTS_CUBLASLT_GROUPED_GEMM: bool = LazyVal(lambda: evaluate_platform_supports_cublaslt_grouped_gemm())
PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM: bool = LazyVal(lambda: evaluate_platform_supports_cublaslt_grouped_gemm((13, 4)))
PLATFORM_SUPPORTS_CUBLASLT_FP32_BLOCK_GROUPED_GEMM: bool = LazyVal(
    lambda: bool(PLATFORM_SUPPORTS_CUBLASLT_FP8_GROUPED_GEMM and IS_SM90)
)
PLATFORM_SUPPORTS_CUBLASLT_MNK4: bool = LazyVal(lambda: evaluate_platform_supports_cublaslt_mnk4())

if TEST_NUMBA:
    try:
        import numba.cuda
        TEST_NUMBA_CUDA = numba.cuda.is_available()
    except (ImportError, RuntimeError, OSError):
        TEST_NUMBA_CUDA = False
        TEST_NUMBA = False
else:
    TEST_NUMBA_CUDA = False

_tf32_off_lock = threading.Lock()
_tf32_off_depth = 0
_tf32_off_saved_precision = None
_tf32_off_cudnn_ctx = None
_tf32_off_mkldnn_ctx = None


def _mkldnn_tf32_flags(allow_tf32):
    # allow_tf32 on oneDNN is XPU-only; elsewhere the setter just warns.
    if not TEST_XPU:
        return contextlib.nullcontext()
    return torch.backends.mkldnn.flags(
        enabled=None, deterministic=None, allow_tf32=allow_tf32, fp32_precision=None
    )


# The allow_tf32 setter writes both the legacy Float32MatmulPrecision enum and
# the backend-specific fp32_precision values, so all three are saved and
# restored together, as stored rather than resolved.
def _save_matmul_precision():
    return _snapshot_fp32_precision("float32_matmul_precision", "cuda.matmul", "mkldnn.matmul")


def _restore_matmul_precision(saved):
    _restore_fp32_precision(saved)


@contextlib.contextmanager
def tf32_off():
    # First-in saves state and disables tf32; last-out restores. Multithreaded
    # test runners (e.g. MultiThreadedTestCase) enter this context once per
    # rank thread over the same process-global flags, so per-entry
    # save/restore can interleave and leak a modified state past the last
    # exit, which the TestCase fp32 precision leak detector then flags.
    global _tf32_off_depth, _tf32_off_saved_precision, _tf32_off_cudnn_ctx, _tf32_off_mkldnn_ctx
    with _tf32_off_lock:
        if _tf32_off_depth == 0:
            _tf32_off_saved_precision = _save_matmul_precision()
            torch.backends.cuda.matmul.allow_tf32 = False
            _tf32_off_cudnn_ctx = torch.backends.cudnn.flags(enabled=None, benchmark=None, deterministic=None, allow_tf32=False)
            _tf32_off_cudnn_ctx.__enter__()
            _tf32_off_mkldnn_ctx = _mkldnn_tf32_flags(False)
            _tf32_off_mkldnn_ctx.__enter__()
        _tf32_off_depth += 1
    try:
        yield
    finally:
        with _tf32_off_lock:
            _tf32_off_depth -= 1
            if _tf32_off_depth == 0:
                _tf32_off_mkldnn_ctx.__exit__(None, None, None)
                _tf32_off_mkldnn_ctx = None
                _tf32_off_cudnn_ctx.__exit__(None, None, None)
                _tf32_off_cudnn_ctx = None
                _restore_matmul_precision(_tf32_off_saved_precision)
                _tf32_off_saved_precision = None


@contextlib.contextmanager
def tf32_on(self, tf32_precision=1e-5):
    old_matmul_precision = _save_matmul_precision()
    old_precision = self.precision
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        self.precision = tf32_precision
        with torch.backends.cudnn.flags(enabled=None, benchmark=None, deterministic=None, allow_tf32=True), \
                _mkldnn_tf32_flags(True):
            yield
    finally:
        _restore_matmul_precision(old_matmul_precision)
        self.precision = old_precision


@contextlib.contextmanager
def tf32_enabled():
    """
    Context manager to temporarily enable TF32 for CUDA and XPU operations.
    Restores the previous TF32 state after exiting the context.
    """
    old_matmul_precision = _save_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with torch.backends.cudnn.flags(
            enabled=None, benchmark=None, deterministic=None, allow_tf32=True
        ), _mkldnn_tf32_flags(True):
            yield
    finally:
        _restore_matmul_precision(old_matmul_precision)


# This is a wrapper that wraps a test to run this test twice, one with
# allow_tf32=True, another with allow_tf32=False. When running with
# allow_tf32=True, it will use reduced precision as specified by the
# argument. For example:
#    @dtypes(torch.float32, torch.float64, torch.complex64, torch.complex128)
#    @tf32_on_and_off(0.005)
#    def test_matmul(self, device, dtype):
#        a = ...; b = ...;
#        c = torch.matmul(a, b)
#        self.assertEqual(c, expected)
# In the above example, when testing torch.float32 and torch.complex64 on CUDA
# on a CUDA >= 11 build on an >=Ampere architecture, the matmul will be running at
# TF32 mode and TF32 mode off, and on TF32 mode, the assertEqual will use reduced
# precision to check values.
#
# This decorator can be used for function with or without device/dtype, such as
# @tf32_on_and_off(0.005)
# def test_my_op(self)
# @tf32_on_and_off(0.005)
# def test_my_op(self, device)
# @tf32_on_and_off(0.005)
# def test_my_op(self, device, dtype)
# @tf32_on_and_off(0.005)
# def test_my_op(self, dtype)
# if neither device nor dtype is specified, it will check if the system has ampere device
# if device is specified, it will check if device is cuda
# if dtype is specified, it will check if dtype is float32 or complex64
# tf32 and fp32 are different only when all the three checks pass
def tf32_on_and_off(tf32_precision=1e-5, *, only_if=True):
    def with_tf32_disabled(self, function_call):
        with tf32_off():
            function_call()

    def with_tf32_enabled(self, function_call):
        with tf32_on(self, tf32_precision):
            function_call()

    def wrapper(f):
        params = inspect.signature(f).parameters
        arg_names = tuple(params.keys())

        @functools.wraps(f)
        def wrapped(*args, **kwargs):
            kwargs.update(zip(arg_names, args, strict=False))
            device_type = None
            if 'device' in kwargs:
                device_type = torch.device(kwargs['device']).type
                if device_type == 'cuda':
                    device_supports_tf32 = torch.cuda.is_tf32_supported()
                elif device_type == 'xpu':
                    device_supports_tf32 = torch.xpu.is_tf32_supported()
                else:
                    device_supports_tf32 = False
            else:
                device_supports_tf32 = (
                    torch.cuda.is_tf32_supported() or torch.xpu.is_tf32_supported()
                )
            cond = device_supports_tf32 and only_if
            if 'dtype' in kwargs:
                supported_dtypes = (
                    {torch.float32, torch.complex64}
                    if device_type != 'xpu'
                    else {torch.float32}
                )
                cond = cond and (kwargs['dtype'] in supported_dtypes)
            if cond:
                with_tf32_disabled(kwargs['self'], lambda: f(**kwargs))
                with_tf32_enabled(kwargs['self'], lambda: f(**kwargs))
            else:
                f(**kwargs)

        return wrapped
    return wrapper

# This is a wrapper that wraps a test to run it with TF32 turned off.
# This wrapper is designed to be used when a test uses matmul or convolutions
# but the purpose of that test is not testing matmul or convolutions.
# Disabling TF32 will enforce torch.float tensors to be always computed
# at full precision.
def with_tf32_off(f):
    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        with tf32_off():
            return f(*args, **kwargs)

    wrapped._preserves_device_arguments = wrapped
    return wrapped

def _get_magma_version():
    if 'Magma' not in torch.__config__.show():
        return (0, 0)
    position = torch.__config__.show().find('Magma ')
    version_str = torch.__config__.show()[position + len('Magma '):].split('\n')[0]
    return tuple(int(x) for x in version_str.split("."))

def _get_torch_cuda_version():
    if torch.version.cuda is None:
        return (0, 0)
    cuda_version = str(torch.version.cuda)
    return tuple(int(x) for x in cuda_version.split("."))

def _get_torch_rocm_version():
    rocm_version = _rocm_version_str()
    if not TEST_WITH_ROCM or rocm_version is None:
        return (0, 0)
    rocm_version = rocm_version.split("-", maxsplit=1)[0]    # ignore git sha
    return tuple(int(x) for x in rocm_version.split("."))

def rocm_mx_swizzle(mat_dtype):
    """Whether this device takes MX block scales for `mat_dtype` pre-swizzled.

    gfx950 requests SWIZZLE_32_8, a 32x8 tile. gfx1250 requests SWIZZLE_128.
    `mx_scale_swizzle` builds the matching bytes.
    """
    if not torch.version.hip:
        return False
    version = _get_torch_rocm_version()
    if evaluate_gfx_arch_within(["gfx950"]):
        min_version = (7, 13) if mat_dtype == torch.float4_e2m1fn_x2 else (7, 14)
        return version >= min_version
    if evaluate_gfx_arch_within(["gfx1250", "gfx1250-strict"]):
        return version >= (7, 14)
    return False


def mx_scale_swizzle(scale, mat_dtype, block_size=32):
    """Flatten block scales into the layout this device's scaled_mm expects.

    gfx950 uses a 32x8 tile. gfx1250 uses its own order. block_size is 32 for
    MX and 16 for NVFP4. Other ROCm archs and XPU are returned unchanged.
    """
    from torch.testing._internal.common_quantized import to_blocked, to_mx_swizzled_gfx1250

    if torch.version.hip:
        if not rocm_mx_swizzle(mat_dtype):
            return scale
        if evaluate_gfx_arch_within(["gfx1250", "gfx1250-strict"]):
            return to_mx_swizzled_gfx1250(scale, block_size)
        return to_blocked(scale, swizzle_32_8=True)
    if scale.device.type == "xpu":
        return scale
    return to_blocked(scale)

def _get_torch_hipblaslt_version():
    if not TEST_WITH_ROCM:
        return None
    try:
        # Access through direct C binding
        # versionHipBLASLt returns: MAJOR * 10000 + MINOR * 100 + PATCH
        version_int = torch._C._cuda_getHipblasltVersion()
        if version_int is None or version_int == 0:
            return None
        major = version_int // 10000
        minor = (version_int % 10000) // 100
        patch = version_int % 100
        return (major, minor, patch)
    except (AttributeError, RuntimeError):
        return None

def _check_cusparse_generic_available():
    return not TEST_WITH_ROCM

def _check_hipsparse_generic_available():
    return TEST_WITH_ROCM and torch.version.hip is not None


TEST_CUSPARSE_GENERIC = _check_cusparse_generic_available()
TEST_HIPSPARSE_GENERIC = _check_hipsparse_generic_available()

# Shared by test_torch.py and test_multigpu.py
def _create_scaling_models_optimizers(device="cuda", optimizer_ctor=torch.optim.SGD, optimizer_kwargs=None):
    # Create a module+optimizer that will use scaling, and a control module+optimizer
    # that will not use scaling, against which the scaling-enabled module+optimizer can be compared.
    mod_control = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)).to(device=device)
    mod_scaling = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)).to(device=device)
    with torch.no_grad():
        for c, s in zip(mod_control.parameters(), mod_scaling.parameters(), strict=True):
            s.copy_(c)

    kwargs = {"lr": 1.0}
    if optimizer_kwargs is not None:
        kwargs.update(optimizer_kwargs)
    opt_control = optimizer_ctor(mod_control.parameters(), **kwargs)
    opt_scaling = optimizer_ctor(mod_scaling.parameters(), **kwargs)

    return mod_control, mod_scaling, opt_control, opt_scaling

# Shared by test_torch.py, test_cuda.py and test_multigpu.py
def _create_scaling_case(device="cuda", dtype=torch.float, optimizer_ctor=torch.optim.SGD, optimizer_kwargs=None):
    data = [(torch.randn((8, 8), dtype=dtype, device=device), torch.randn((8, 8), dtype=dtype, device=device)),
            (torch.randn((8, 8), dtype=dtype, device=device), torch.randn((8, 8), dtype=dtype, device=device)),
            (torch.randn((8, 8), dtype=dtype, device=device), torch.randn((8, 8), dtype=dtype, device=device)),
            (torch.randn((8, 8), dtype=dtype, device=device), torch.randn((8, 8), dtype=dtype, device=device))]

    loss_fn = torch.nn.MSELoss().to(device)

    skip_iter = 2

    return _create_scaling_models_optimizers(
        device=device, optimizer_ctor=optimizer_ctor, optimizer_kwargs=optimizer_kwargs,
    ) + (data, loss_fn, skip_iter)


def xfailIfSM89(func):
    return func if not IS_SM89 else unittest.expectedFailure(func)

def xfailIfSM90(func):
    return func if not IS_SM90 else unittest.expectedFailure(func)

def xfailIfSM89PreCUDA13(func):
    """xfail on SM89 only for CUDA < 13. On CUDA 13+, test should pass on all architectures."""
    if IS_SM89 and _get_torch_cuda_version() < (13, 0):
        return unittest.expectedFailure(func)
    return func

def xfailIfSM100OrLater(func):
    return func if not SM100OrLater else unittest.expectedFailure(func)

def xfailIfSM120OrLater(func):
    return func if not SM120OrLater else unittest.expectedFailure(func)

def xfailIfSM12X(func):
    return func if not IS_SM12X else unittest.expectedFailure(func)

def xfailIfDistributedNotSupported(func):
    return func if not (IS_MACOS or IS_JETSON) else unittest.expectedFailure(func)

def _xfail_cuda_on_windows_wrapper(test_fn):
    """Wraps a test to xfail when running on a CUDA device.

    Works for both device-parameterized tests (device_type == "cuda") and plain
    TestCase CUDA tests (device_type is None). Only passes through for tests
    explicitly running on a non-CUDA device type (e.g. "cpu", "xpu").
    """
    @functools.wraps(test_fn)
    def wrapper(slf, *args, **kwargs):
        import pytest
        device_type = getattr(slf, "device_type", None)
        if device_type is not None and device_type != "cuda":
            return test_fn(slf, *args, **kwargs)
        try:
            test_fn(slf, *args, **kwargs)
        except Exception as e:
            pytest.xfail(f"Expected failure for {test_fn.__name__}: {e}")

        raise AssertionError(f"Test {test_fn.__name__} was expected to fail but succeeded.")
    return wrapper


def xfailCUDAIfSM89OrLaterOnWindows(test_fn):
    """Mark a CUDA test as expected failure on Windows with NVIDIA SM >= 8.9.

    Works for both device-parameterized tests and plain TestCase CUDA tests.
    CPU/XPU variants of device-parameterized tests are unaffected.
    """
    return (
        _xfail_cuda_on_windows_wrapper(test_fn)
        if IS_WINDOWS and not TEST_WITH_ROCM and SM89OrLater
        else test_fn
    )


# When using nvcc from the CUDA toolkit its version must be at least the one from ptxas bundled with Triton
TRITON_PTXAS_VERSION = (12, 8)
requires_triton_ptxas_compat = unittest.skipIf(not torch.version.xpu
                                               and torch.version.hip is None
                                               and _get_torch_cuda_version() < TRITON_PTXAS_VERSION,
                                               "Requires CUDA {}.{} to match Tritons ptxas version".format(*TRITON_PTXAS_VERSION))

# Importing this module should NOT eagerly initialize CUDA
if not CUDA_ALREADY_INITIALIZED_ON_IMPORT:
    if torch.cuda.is_initialized():
        raise AssertionError("CUDA should not be initialized on import")
