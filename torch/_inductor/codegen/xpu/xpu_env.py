import functools
import logging

import torch
from torch._inductor.utils import clear_on_fresh_cache
from torch.xpu._utils import get_xpu_codename, XPUCodename


log = logging.getLogger(__name__)


@clear_on_fresh_cache
@functools.lru_cache(1)
def get_xpu_arch_for_sycl_tla() -> str | None:
    name2arch = {
        XPUCodename.PVC: "Xe12",
        XPUCodename.BMG: "Xe20",
    }

    codename = get_xpu_codename()
    if not codename or codename not in name2arch:
        # Expected, not an error: this also has to report no mapping for a
        # codename SYCL-TLA does not target yet, and it is queried at test
        # collection time, so a warning here would be pure noise.
        log.debug("SYCL-TLA has no arch for XPU codename %s", codename)
        return None

    return name2arch[codename]


@clear_on_fresh_cache
@functools.lru_cache(1)
def get_xpu_version() -> str | None:
    # string of version, like 20250101
    try:
        xpu_version = torch.version.xpu or ""
        return xpu_version
    except Exception:
        log.exception("Error getting xpu version")
        return None
