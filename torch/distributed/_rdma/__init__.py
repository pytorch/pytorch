import mmap
import os
from enum import IntEnum, IntFlag

import torch


_SYSFS_IB = "/sys/class/infiniband"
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
    "default_gid_index",
    "has_dmabuf",
    "is_available",
    "nearest_devices",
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


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def default_gid_index(ctx: "Context", port: int = 1) -> int:
    """
    Return the index of the GID to use on ``port`` of ``ctx``. A RoCE v2 GID
    comes before a RoCE v1 GID, and a global GID before a link-local GID.
    """
    types = os.path.join(_SYSFS_IB, ctx.name, "ports", str(port), "gid_attrs", "types")
    best, best_score = None, -1
    for index in range(ctx.query_port(port).gid_tbl_len):
        gid = ctx.query_gid(port, index)
        kind = _read(os.path.join(types, str(index))).lower()
        if gid == bytes(16) or not kind:
            continue
        score = (2 if "v2" in kind else 0) + (gid[:2] != b"\xfe\x80")
        if score > best_score:
            best, best_score = index, score
    if best is None:
        raise RuntimeError(f"{ctx.name} has no GID on port {port}")
    return best


def nearest_devices(
    device: "torch.device | int | None" = None, port: int = 1
) -> list[str]:
    """
    Return the names of the RDMA devices nearest to the CUDA ``device``. Of
    the devices with an active ``port``, these are the ones on the NUMA node of
    the GPU (all of them if none are) that have the fastest port rate.
    """
    if not is_available():
        return []
    p = torch.cuda.get_device_properties(device)
    bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    node = _read(f"/sys/bus/pci/devices/{bus}/numa_node")
    nics = []
    for dev in get_device_list():
        root = os.path.join(_SYSFS_IB, dev.name)
        ports = os.path.join(root, "ports", str(port))
        if "ACTIVE" not in _read(os.path.join(ports, "state")):
            continue
        rate = _read(os.path.join(ports, "rate")).split()
        numa = _read(os.path.join(root, "device", "numa_node"))
        nics.append((dev.name, numa, float(rate[0]) if rate else 0.0))
    local = [nic for nic in nics if nic[1] == node] or nics
    fastest = max((nic[2] for nic in local), default=0.0)
    return sorted(name for name, _, rate in local if rate == fastest)
