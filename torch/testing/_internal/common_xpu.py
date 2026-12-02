import torch
import torch.xpu
from torch.testing._internal.common_utils import IS_WINDOWS, LazyVal, TEST_XPU
from torch.xpu._utils import get_xpu_arch, get_xpu_codename, XPUArch, XPUCodename


XPU_ALREADY_INITIALIZED_ON_IMPORT = torch.xpu.is_initialized()


# Architecture generation of the device. This says which Xe generation it is, not
# which kernels the build has for it -- see the two feature gates below.
Xe2_Or_Later = LazyVal(
    lambda: torch.xpu.is_available() and get_xpu_arch() >= XPUArch.Xe2
)


# Codenames the flash attention kernel is built for. Keep in sync with
# supported_architectures in
# aten/src/ATen/native/transformers/xpu/sdp_utils.cpp: a newer generation does
# not imply a flash attention kernel exists for it, and asking for the flash
# backend on a device without one raises "No available kernel".
FLASH_ATTENTION_XPU_CODENAMES = (XPUCodename.PVC, XPUCodename.BMG)


def evaluate_platform_supports_flash_attention():
    if TEST_XPU:
        return not IS_WINDOWS and get_xpu_codename() in FLASH_ATTENTION_XPU_CODENAMES
    return False


PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU: bool = LazyVal(
    lambda: evaluate_platform_supports_flash_attention()
)


def _sycl_tla_supported() -> bool:
    if not torch.xpu.is_available():
        return False
    # Imported here so that importing this module does not pull in inductor.
    from torch._inductor.codegen.xpu.xpu_env import get_xpu_arch_for_sycl_tla

    return get_xpu_arch_for_sycl_tla() is not None


# CUTLASS/SYCL-TLA can only target an architecture it has a mapping for.
# get_xpu_arch_for_sycl_tla() returns None for anything else, so the CUTLASS
# tests have to skip there instead of running and failing.
SYCL_TLA_Supported: bool = LazyVal(_sycl_tla_supported)

# Importing this module should NOT eagerly initialize XPU
if not XPU_ALREADY_INITIALIZED_ON_IMPORT:
    if torch.xpu.is_initialized():
        raise AssertionError("XPU should not be initialized on import")
