from enum import IntEnum

import torch


_HAS_BINDINGS = hasattr(torch._C, "_rdma_init")

if _HAS_BINDINGS:
    if not torch._C._rdma_init():
        raise RuntimeError("Failed to initialize torch.distributed._rdma")
    from torch._C._distributed_rdma import (
        Context,
        Device,
        DeviceAttr,
        get_device_list,
        has_dmabuf as _has_dmabuf,
        open_device,
        PortAttr,
        RdmaError,
        unavailable_reason as _unavailable_reason,
    )
else:

    class RdmaError(OSError, torch._C._DistNetworkError):  # type: ignore[no-redef]
        pass


__all__ = [
    "LinkLayer",
    "MTU",
    "PortState",
    "RdmaError",
    "has_dmabuf",
    "is_available",
    "unavailable_reason",
]

if _HAS_BINDINGS:
    __all__ += [
        "Context",
        "Device",
        "DeviceAttr",
        "PortAttr",
        "get_device_list",
        "open_device",
    ]


class MTU(IntEnum):
    MTU_256 = 1
    MTU_512 = 2
    MTU_1024 = 3
    MTU_2048 = 4
    MTU_4096 = 5


class PortState(IntEnum):
    NOP = 0
    DOWN = 1
    INIT = 2
    ARMED = 3
    ACTIVE = 4
    ACTIVE_DEFER = 5


class LinkLayer(IntEnum):
    UNSPECIFIED = 0
    INFINIBAND = 1
    ETHERNET = 2


def is_available() -> bool:
    """Return True if libibverbs.so.1 and its required symbols loaded.

    Checks library loading only, not whether any RDMA device is present.
    """
    return _HAS_BINDINGS and torch._C._distributed_rdma.is_available()


def unavailable_reason() -> str:
    """Return the reason RDMA verbs are unavailable, or ``""`` when available."""
    if not _HAS_BINDINGS:
        return "PyTorch was built without RDMA support"
    return _unavailable_reason()


def has_dmabuf() -> bool:
    """Return True if ``ibv_reg_dmabuf_mr@IBVERBS_1.12`` resolved.

    Checks symbol availability only; kernel and provider support are checked
    when registering a DMA-BUF memory region.
    """
    return _HAS_BINDINGS and _has_dmabuf()
