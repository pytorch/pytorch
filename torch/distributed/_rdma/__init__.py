import torch


_HAS_BINDINGS = hasattr(torch._C, "_rdma_init")

if _HAS_BINDINGS:
    if not torch._C._rdma_init():
        raise RuntimeError("Failed to initialize torch.distributed._rdma")
    from torch._C._distributed_rdma import (
        has_dmabuf as _has_dmabuf,
        RdmaError,
        unavailable_reason as _unavailable_reason,
    )
else:

    class RdmaError(OSError, torch._C._DistNetworkError):  # type: ignore[no-redef]
        pass


__all__ = [
    "RdmaError",
    "has_dmabuf",
    "is_available",
    "unavailable_reason",
]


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
