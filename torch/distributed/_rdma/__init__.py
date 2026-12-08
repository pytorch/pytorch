import mmap
import os
from enum import IntEnum, IntFlag

import torch


_HAS_BINDINGS = hasattr(torch._C, "_rdma_init")

if _HAS_BINDINGS and not torch._C._rdma_init():
    raise RuntimeError("Failed to initialize torch.distributed._rdma")

__all__ = [
    "AccessFlags",
    "LinkLayer",
    "MTU",
    "PortState",
    "QPState",
    "RdmaError",
    "WCOpcode",
    "WCStatus",
    "has_dmabuf",
    "is_available",
    "register_cuda_memory",
    "unavailable_reason",
]

if _HAS_BINDINGS:
    from torch._C._distributed_rdma import (
        CompletionQueue,
        Context,
        DEFAULT_MR_ACCESS,
        DEFAULT_QP_ACCESS,
        Device,
        DeviceAttr,
        get_device_list,
        has_dmabuf,
        MemoryRegion,
        open_device,
        PortAttr,
        ProtectionDomain,
        QPInfo,
        QueuePair,
        RdmaError,
        unavailable_reason,
        WorkCompletion,
    )

    __all__ += [
        "CompletionQueue",
        "Context",
        "DEFAULT_MR_ACCESS",
        "DEFAULT_QP_ACCESS",
        "Device",
        "DeviceAttr",
        "MemoryRegion",
        "PortAttr",
        "ProtectionDomain",
        "QPInfo",
        "QueuePair",
        "WorkCompletion",
        "get_device_list",
        "open_device",
    ]
else:

    class RdmaError(OSError, torch._C._DistNetworkError):  # type: ignore[no-redef]
        pass

    def unavailable_reason() -> str:
        return "this PyTorch build has no RDMA bindings (it needs USE_DISTRIBUTED=1)"

    def has_dmabuf() -> bool:
        return False


class AccessFlags(IntFlag):
    LOCAL_WRITE = 1 << 0
    REMOTE_WRITE = 1 << 1
    REMOTE_READ = 1 << 2
    REMOTE_ATOMIC = 1 << 3
    RELAXED_ORDERING = 1 << 20


class QPState(IntEnum):
    RESET = 0
    INIT = 1
    RTR = 2
    RTS = 3
    SQD = 4
    SQE = 5
    ERR = 6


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


class WCStatus(IntEnum):
    SUCCESS = 0
    LOC_LEN_ERR = 1
    LOC_QP_OP_ERR = 2
    LOC_PROT_ERR = 4
    WR_FLUSH_ERR = 5
    LOC_ACCESS_ERR = 8
    REM_INV_REQ_ERR = 9
    REM_ACCESS_ERR = 10
    REM_OP_ERR = 11
    RETRY_EXC_ERR = 12
    RNR_RETRY_EXC_ERR = 13
    FATAL_ERR = 19
    GENERAL_ERR = 21


class WCOpcode(IntEnum):
    SEND = 0
    RDMA_WRITE = 1
    RDMA_READ = 2
    COMP_SWAP = 3
    FETCH_ADD = 4
    RECV = 1 << 7
    RECV_RDMA_WITH_IMM = (1 << 7) + 1


def is_available() -> bool:
    return _HAS_BINDINGS and torch._C._distributed_rdma.is_available()


def register_cuda_memory(
    pd: "ProtectionDomain",
    tensor: torch.Tensor,
    access: int = AccessFlags.LOCAL_WRITE
    | AccessFlags.REMOTE_WRITE
    | AccessFlags.REMOTE_READ
    | AccessFlags.REMOTE_ATOMIC
    | AccessFlags.RELAXED_ORDERING,
) -> "MemoryRegion":
    from cuda.bindings import driver

    from torch.cuda._utils import _check_cuda_bindings

    if not tensor.is_cuda or not tensor.is_contiguous():
        raise ValueError("register_cuda_memory needs a contiguous CUDA tensor")
    ptr = tensor.data_ptr()
    length = tensor.numel() * tensor.element_size()
    if length == 0:
        raise ValueError("register_cuda_memory needs a tensor that is not empty")
    # The DMA-BUF range must start and end on a host page boundary.
    base = ptr & ~(mmap.PAGESIZE - 1)
    end = -(-(ptr + length) // mmap.PAGESIZE) * mmap.PAGESIZE
    fd = _check_cuda_bindings(
        driver.cuMemGetHandleForAddressRange(
            base,
            end - base,
            driver.CUmemRangeHandleType.CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
            0,
        ),
        msg="cuMemGetHandleForAddressRange failed. DMA-BUF export of PyTorch"
        " memory needs PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    )
    try:
        return pd.reg_dmabuf_mr(ptr - base, length, ptr, int(fd), int(access))
    finally:
        os.close(int(fd))
