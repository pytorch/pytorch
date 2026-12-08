import torch


_HAS_BINDINGS = hasattr(torch._C, "_rdma_init")

if _HAS_BINDINGS and not torch._C._rdma_init():
    raise RuntimeError("Failed to initialize torch.distributed._rdma")

__all__ = [
    "RdmaError",
    "has_dmabuf",
    "is_available",
    "unavailable_reason",
]

if _HAS_BINDINGS:
    from torch._C._distributed_rdma import has_dmabuf, RdmaError, unavailable_reason
else:

    class RdmaError(OSError, torch._C._DistNetworkError):  # type: ignore[no-redef]
        pass

    def unavailable_reason() -> str:
        return "this PyTorch build has no RDMA bindings (it needs USE_DISTRIBUTED=1)"

    def has_dmabuf() -> bool:
        return False


def is_available() -> bool:
    return _HAS_BINDINGS and torch._C._distributed_rdma.is_available()
