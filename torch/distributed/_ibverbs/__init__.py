"""Low-level Linux ``libibverbs`` RDMA bindings (experimental)."""

import sys

import torch


if not hasattr(torch._C, "_ibverbs_init"):
    if sys.platform == "win32":
        raise ImportError("torch.distributed._ibverbs is available only on Linux")
    raise ImportError(
        "torch.distributed._ibverbs requires PyTorch built with USE_DISTRIBUTED=1"
    )
if not torch._C._ibverbs_init():
    raise RuntimeError("Failed to initialize torch.distributed._ibverbs")

from torch._C._distributed_ibverbs import (
    Context,
    Device,
    DeviceAttr,
    get_device_list,
    has_dmabuf,
    IbVerbsError,
    is_available,
    LinkLayer,
    MTU,
    open_device,
    PortAttr,
    PortState,
    unavailable_reason,
)


__all__ = [
    "Context",
    "Device",
    "DeviceAttr",
    "IbVerbsError",
    "LinkLayer",
    "MTU",
    "PortAttr",
    "PortState",
    "get_device_list",
    "has_dmabuf",
    "is_available",
    "open_device",
    "unavailable_reason",
]
