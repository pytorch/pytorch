"""Low-level Linux ``libibverbs`` RDMA bindings (experimental)."""

import contextlib
import errno
import mmap
import os
import sys
from collections.abc import Iterator
from typing import Any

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
    AccessFlags,
    CompletionQueue,
    Context,
    DEFAULT_MR_ACCESS,
    DEFAULT_QP_ACCESS,
    Device,
    DeviceAttr,
    get_device_list,
    has_dmabuf,
    IbVerbsError,
    is_available,
    LinkLayer,
    MemoryRegion,
    MTU,
    open_device,
    PortAttr,
    PortState,
    ProtectionDomain,
    QPInfo,
    QPState,
    QueuePair,
    unavailable_reason,
    WCOpcode,
    WCStatus,
    WorkCompletion,
)


__all__ = [
    "AccessFlags",
    "CompletionQueue",
    "Context",
    "DEFAULT_MR_ACCESS",
    "DEFAULT_QP_ACCESS",
    "Device",
    "DeviceAttr",
    "IbVerbsError",
    "LinkLayer",
    "MTU",
    "MemoryRegion",
    "PortAttr",
    "PortState",
    "ProtectionDomain",
    "QPInfo",
    "QPState",
    "QueuePair",
    "WCOpcode",
    "WCStatus",
    "WorkCompletion",
    "get_device_list",
    "has_dmabuf",
    "is_available",
    "open_device",
    "unavailable_reason",
]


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
