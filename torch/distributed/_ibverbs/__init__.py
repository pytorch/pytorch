"""Low-level Linux ``libibverbs`` RDMA bindings (experimental)."""

import contextlib
import errno
import mmap
import os
import sys
from collections.abc import Iterator
from enum import IntEnum, IntFlag
from typing import Any

import torch


class AccessFlags(IntFlag):
    """Memory region and queue pair access flags (``ibv_access_flags``)."""

    LOCAL_WRITE = 1 << 0
    REMOTE_WRITE = 1 << 1
    REMOTE_READ = 1 << 2
    REMOTE_ATOMIC = 1 << 3
    RELAXED_ORDERING = 1 << 20


_HAS_BINDINGS = hasattr(torch._C, "_ibverbs_init")

if _HAS_BINDINGS:
    if not torch._C._ibverbs_init():
        raise RuntimeError("Failed to initialize torch.distributed._ibverbs")
    from torch._C._distributed_ibverbs import (
        CompletionQueue,
        Context,
        DEFAULT_MR_ACCESS,
        DEFAULT_QP_ACCESS,
        Device,
        DeviceAttr,
        get_device_list,
        has_dmabuf as _has_dmabuf,
        IbVerbsError,
        MemoryRegion,
        open_device,
        PortAttr,
        ProtectionDomain,
        QPInfo,
        QueuePair,
        unavailable_reason as _unavailable_reason,
        WorkCompletion,
    )
else:
    DEFAULT_QP_ACCESS = int(
        AccessFlags.LOCAL_WRITE
        | AccessFlags.REMOTE_WRITE
        | AccessFlags.REMOTE_READ
        | AccessFlags.REMOTE_ATOMIC
    )
    DEFAULT_MR_ACCESS = DEFAULT_QP_ACCESS | int(AccessFlags.RELAXED_ORDERING)

    class IbVerbsError(OSError, torch._C._DistNetworkError):  # type: ignore[no-redef]
        """Raised when an ibverbs call fails; inherits OSError and carries errno."""


__all__ = [
    "AccessFlags",
    "DEFAULT_MR_ACCESS",
    "DEFAULT_QP_ACCESS",
    "LinkLayer",
    "MTU",
    "PortState",
    "QPState",
    "IbVerbsError",
    "WCOpcode",
    "WCStatus",
    "has_dmabuf",
    "is_available",
    "unavailable_reason",
]

if _HAS_BINDINGS:
    __all__ += [
        "CompletionQueue",
        "Context",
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


class QPState(IntEnum):
    """Queue pair state machine values (``ibv_qp_state``)."""

    RESET = 0
    INIT = 1
    RTR = 2
    RTS = 3
    SQD = 4
    SQE = 5
    ERR = 6


class MTU(IntEnum):
    """InfiniBand / RoCE path MTU encoding (``ibv_mtu``)."""

    MTU_256 = 1
    MTU_512 = 2
    MTU_1024 = 3
    MTU_2048 = 4
    MTU_4096 = 5


class PortState(IntEnum):
    """Logical port state (``ibv_port_state``)."""

    NOP = 0
    DOWN = 1
    INIT = 2
    ARMED = 3
    ACTIVE = 4
    ACTIVE_DEFER = 5


class LinkLayer(IntEnum):
    """Port link layer protocol (``IBV_LINK_LAYER_*``)."""

    UNSPECIFIED = 0
    INFINIBAND = 1
    ETHERNET = 2


class WCStatus(IntEnum):
    """Work completion status codes (``ibv_wc_status``)."""

    SUCCESS = 0
    LOC_LEN_ERR = 1
    LOC_QP_OP_ERR = 2
    LOC_EEC_OP_ERR = 3
    LOC_PROT_ERR = 4
    WR_FLUSH_ERR = 5
    MW_BIND_ERR = 6
    BAD_RESP_ERR = 7
    LOC_ACCESS_ERR = 8
    REM_INV_REQ_ERR = 9
    REM_ACCESS_ERR = 10
    REM_OP_ERR = 11
    RETRY_EXC_ERR = 12
    RNR_RETRY_EXC_ERR = 13
    LOC_RDD_VIOL_ERR = 14
    REM_INV_RD_REQ_ERR = 15
    REM_ABORT_ERR = 16
    INV_EECN_ERR = 17
    INV_EEC_STATE_ERR = 18
    FATAL_ERR = 19
    RESP_TIMEOUT_ERR = 20
    GENERAL_ERR = 21
    TM_ERR = 22
    TM_RNDV_INCOMPLETE = 23


class WCOpcode(IntEnum):
    """Work completion operation codes (``ibv_wc_opcode``)."""

    SEND = 0
    RDMA_WRITE = 1
    RDMA_READ = 2
    COMP_SWAP = 3
    FETCH_ADD = 4
    RECV = 1 << 7
    RECV_RDMA_WITH_IMM = (1 << 7) + 1


def is_available() -> bool:
    """Return True if libibverbs.so.1 and its required symbols loaded.

    Checks library loading only, not whether any RDMA device is present.
    """
    return _HAS_BINDINGS and torch._C._distributed_ibverbs.is_available()


def unavailable_reason() -> str:
    """Return the reason ibverbs is unavailable, or ``""`` when available."""
    if not _HAS_BINDINGS:
        if sys.platform == "win32":
            return "ibverbs is available only on Linux"
        return "PyTorch was built without ibverbs bindings"
    return _unavailable_reason()


def has_dmabuf() -> bool:
    """Return True if ``ibv_reg_dmabuf_mr@IBVERBS_1.12`` resolved.

    Checks symbol availability only; kernel and provider support are checked
    when registering a DMA-BUF memory region.
    """
    return _HAS_BINDINGS and _has_dmabuf()


def _cuda_driver(caller: str) -> Any:
    from torch.cuda._utils import _cuda_bindings_driver, _HAS_CUDA_BINDINGS

    if not _HAS_CUDA_BINDINGS or _cuda_bindings_driver is None:
        raise RuntimeError(
            f"{caller} requires NVIDIA CUDA with cuda.bindings installed"
        )
    return _cuda_bindings_driver


@contextlib.contextmanager
def _primary_cuda_context(driver: Any, device_idx: int) -> Iterator[None]:
    """Bind the primary CUDA context for ``device_idx`` on the calling thread."""
    from torch.cuda._utils import _check_cuda_bindings

    torch.cuda.init()
    cu_dev = _check_cuda_bindings(driver.cuDeviceGet(device_idx))
    ctx = _check_cuda_bindings(driver.cuDevicePrimaryCtxRetain(cu_dev))
    failed = False
    try:
        try:
            _check_cuda_bindings(driver.cuCtxPushCurrent(ctx))
            try:
                yield
            except BaseException:
                failed = True
                raise
            finally:
                pop_res = driver.cuCtxPopCurrent()
                if not failed:
                    _check_cuda_bindings(pop_res)
        except BaseException:
            failed = True
            raise
    finally:
        rel_res = driver.cuDevicePrimaryCtxRelease(cu_dev)
        if not failed:
            _check_cuda_bindings(rel_res)


def _register_cuda_memory(
    pd: "ProtectionDomain",
    tensor: torch.Tensor,
    access: int = DEFAULT_MR_ACCESS,
) -> "MemoryRegion":
    """Private helper to export a contiguous CUDA tensor as a DMA-BUF and register it on ``pd``.

    Kept private (for tests and internal use) until MemPool caching-allocator
    hook registration lands in a follow-up. The caller must keep ``tensor``
    alive while the returned memory region is in use. ``DEFAULT_MR_ACCESS``
    grants local write, remote read/write/atomic, and relaxed ordering; pass a
    narrower ``AccessFlags`` mask to restrict remote access.
    """
    if not tensor.is_cuda or not tensor.is_contiguous():
        raise ValueError("_register_cuda_memory needs a contiguous CUDA tensor")
    ptr = tensor.data_ptr()
    length = tensor.nbytes
    if length == 0:
        raise ValueError("_register_cuda_memory needs a tensor that is not empty")
    if not has_dmabuf():
        raise IbVerbsError(
            errno.ENOSYS,
            "ibv_reg_dmabuf_mr is not available (needs libibverbs with "
            "ibv_reg_dmabuf_mr@IBVERBS_1.12)",
        )
    from torch.cuda._utils import _check_cuda_bindings

    driver = _cuda_driver("_register_cuda_memory")

    # The DMA-BUF range must start and end on a host page boundary.
    base = ptr & ~(mmap.PAGESIZE - 1)
    end = -(-(ptr + length) // mmap.PAGESIZE) * mmap.PAGESIZE
    device_idx = torch.cuda._get_device_index(tensor.device)
    fd: int | None = None
    try:
        with _primary_cuda_context(driver, device_idx):
            fd = int(
                _check_cuda_bindings(
                    driver.cuMemGetHandleForAddressRange(
                        base,
                        end - base,
                        driver.CUmemRangeHandleType.CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                        0,
                    ),
                    msg="cuMemGetHandleForAddressRange failed. DMA-BUF export of PyTorch"
                    " memory needs PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, a"
                    " VMM-backed MemPool (e.g. symm_mem.get_mempool_allocator), or a"
                    " symmetric memory allocation (symm_mem.empty)",
                )
            )
        return pd.reg_dmabuf_mr(ptr - base, length, ptr, fd, access=int(access))
    finally:
        if fd is not None:
            os.close(fd)
