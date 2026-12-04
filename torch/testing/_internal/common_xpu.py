import torch
import torch.xpu
from torch.testing._internal.common_utils import IS_WINDOWS, LazyVal, TEST_XPU
from torch.xpu._utils import get_xpu_arch, get_xpu_codename, XPUArch, XPUCodename


XPU_ALREADY_INITIALIZED_ON_IMPORT = torch.xpu.is_initialized()


Xe2_Or_Later = LazyVal(
    lambda: torch.xpu.is_available() and get_xpu_arch() >= XPUArch.Xe2
)

# SYCL-TLA tests are Linux-only and gated to BMG (PVC is excluded due to
# https://github.com/intel/torch-xpu-ops/issues/4094).
_SYCL_TLA_SUPPORTED_CODENAMES = (XPUCodename.BMG,)

PLATFORM_SUPPORTS_SYCL_TLA: bool = LazyVal(
    lambda: TEST_XPU
    and not IS_WINDOWS
    and get_xpu_codename() in _SYCL_TLA_SUPPORTED_CODENAMES
)

# Flash attention on XPU is currently backed by SYCL-TLA.
PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU: bool = PLATFORM_SUPPORTS_SYCL_TLA

# Importing this module should NOT eagerly initialize XPU
if not XPU_ALREADY_INITIALIZED_ON_IMPORT:
    if torch.xpu.is_initialized():
        raise AssertionError("XPU should not be initialized on import")
