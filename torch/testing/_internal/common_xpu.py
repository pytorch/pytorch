import torch
import torch.xpu
from torch.testing._internal.common_utils import IS_WINDOWS, LazyVal, TEST_XPU
from torch.xpu._utils import get_xpu_arch, get_xpu_codename, XPUArch, XPUCodename


XPU_ALREADY_INITIALIZED_ON_IMPORT = torch.xpu.is_initialized()


# Architecture generation of the device. This says which Xe generation it is, not
# which kernels the build has for it -- see the two capability gates below.
Xe2_Or_Later = LazyVal(
    lambda: torch.xpu.is_available() and get_xpu_arch() >= XPUArch.Xe2
)


# Codenames the flash attention tests run on. This is a subset of
# supported_architectures in
# aten/src/ATen/native/transformers/xpu/sdp_utils.cpp: a newer generation does
# not imply a flash attention kernel exists for it, and asking for the flash
# backend on a device without one raises "No available kernel".
# PVC also has a kernel, but its SDPA backward precision is still open
# (https://github.com/intel/torch-xpu-ops/issues/4094), so it stays out of this
# list -- enabling it needs XPU CI coverage and its own skip in
# test/inductor/test_mix_order_reduction.py.
FLASH_ATTENTION_XPU_CODENAMES = (XPUCodename.BMG,)


def evaluate_platform_supports_flash_attention():
    if TEST_XPU:
        return not IS_WINDOWS and get_xpu_codename() in FLASH_ATTENTION_XPU_CODENAMES
    return False


PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU: bool = LazyVal(
    lambda: evaluate_platform_supports_flash_attention()
)


def _platform_supports_sycl_tla() -> bool:
    if not torch.xpu.is_available():
        return False
    # Imported here so that importing this module does not pull in inductor.
    from torch._inductor.codegen.cutlass.utils import is_cutlass_arch_supported

    # Same answer the backend itself uses, rather than a second copy of it.
    return is_cutlass_arch_supported("xpu")


# CUTLASS/SYCL-TLA can only target an architecture it has a mapping for, which
# is_cutlass_arch_supported() reports, so the CUTLASS tests have to skip on a
# device it does not support instead of running and failing.
PLATFORM_SUPPORTS_SYCL_TLA: bool = LazyVal(_platform_supports_sycl_tla)

# Importing this module should NOT eagerly initialize XPU
if not XPU_ALREADY_INITIALIZED_ON_IMPORT:
    if torch.xpu.is_initialized():
        raise AssertionError("XPU should not be initialized on import")
