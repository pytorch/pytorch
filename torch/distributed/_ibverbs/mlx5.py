"""
mlx5 direct verbs, for code that drives the queues of a queue pair itself, for
example a GPU kernel that writes work queue entries (WQEs), rings the doorbell
and polls completion queue entries (CQEs).

:func:`export_queue` gives the queues of a queue pair to such code and returns
an :class:`ExportedQueue` with their host addresses (libmlx5 allocates them in
host memory). From then on the host cannot post to the queue pair or poll its
completion queues, no other queue pair can use those completion queues, and
the queue pair cannot close until the exported queue closes. A queue pair can
be exported once. It cannot be exported after the host posted work requests
that complete on its completion queues, or while another queue pair uses one
of them. The state changes of the queue pair (``to_init``, ``to_rtr``,
``to_rts``) do not touch the queues, so they can come before or after
:func:`export_queue`.

The fields of :class:`ExportedQueue`:

- ``sq_buf``, ``rq_buf``: the send and receive rings of ``sq_wqe_cnt`` and
  ``rq_wqe_cnt`` entries of ``sq_stride`` and ``rq_stride`` bytes.
- ``sq_dbrec``, ``rq_dbrec``, ``send_cq.dbrec``, ``recv_cq.dbrec``: doorbell
  records, each a 32-bit big-endian counter.
- ``bf_reg``: the doorbell register. It is in a UAR page that other queue pairs
  of the context can share, so register that page once. A ``bf_size`` of 0
  means a plain doorbell. Otherwise the register is a BlueFlame buffer of
  ``bf_size`` bytes, and libmlx5 alternates between two such buffers. An
  8-byte doorbell write works for both.
- ``send_cq``, ``recv_cq``: the CQ rings (``buf``) of ``cqe_cnt`` entries of
  ``cqe_size`` bytes. They are the same CQ if the queue pair has one CQ.

:func:`map_queues` exports the queues of queue pairs and maps them for kernels
on a CUDA device.
"""

import mmap
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self, TYPE_CHECKING

import torch
from torch.distributed import _ibverbs


if TYPE_CHECKING:
    from torch._C._distributed_ibverbs import QueuePair


__all__ = [
    "GpuCq",
    "GpuQueue",
    "GpuQueues",
    "is_available",
    "is_supported",
    "map_queues",
    "unavailable_reason",
]

_PAGE = mmap.PAGESIZE
_CQE_INVALID = 0xF
# MLX5_INVALID_LKEY: ends the scatter list of a receive WQE.
_INVALID_LKEY = 0x100
_REGISTER_PORTABLE = 0x1
_REGISTER_DEVICEMAP = 0x2
_REGISTER_IOMEMORY = 0x4
_INTERNAL = object()

if _ibverbs._HAS_BINDINGS:
    from torch._C._distributed_ibverbs_mlx5 import (
        CqInfo,
        export_queue,
        ExportedQueue,
        is_supported,
        unavailable_reason,
    )

    __all__ += ["CqInfo", "ExportedQueue", "export_queue"]
else:

    def is_supported(ctx: object) -> bool:
        return False

    def unavailable_reason() -> str:
        return _ibverbs.unavailable_reason()


def is_available() -> bool:
    return _ibverbs._HAS_BINDINGS and torch._C._distributed_ibverbs_mlx5.is_available()


@dataclass(frozen=True)
class GpuCq:
    buf: int
    dbrec: int
    cqe_cnt: int
    cqe_size: int
    cqn: int


@dataclass(frozen=True)
class GpuQueue:
    """The fields of :class:`ExportedQueue`, with device addresses."""

    qpn: int
    sq_buf: int
    sq_wqe_cnt: int
    sq_stride: int
    rq_buf: int
    rq_wqe_cnt: int
    rq_stride: int
    sq_dbrec: int
    rq_dbrec: int
    bf_reg: int
    bf_size: int
    send_cq: GpuCq
    recv_cq: GpuCq


class GpuQueues:
    """
    The exported queues and their CUDA registrations that let kernels use
    them. Make one with :func:`map_queues`. Close it after the kernels that use
    the queues and before the queue pairs.
    """

    def __init__(self, device: int, *, _token: object = None) -> None:
        if _token is not _INTERNAL:
            raise TypeError(
                "GpuQueues cannot be constructed directly; use map_queues()"
            )
        self.queues: list[GpuQueue] = []
        self._device: int = device
        self._exports: list[ExportedQueue] = []
        # (host base, host end, device base) of each registration.
        self._mapped: list[tuple[int, int, int]] = []
        self._closed: bool = False

    @property
    def closed(self) -> bool:
        return self._closed

    def _register(self, base: int, end: int, flags: int) -> None:
        from cuda.bindings import driver

        from torch.cuda._utils import _check_cuda_bindings

        _check_cuda_bindings(
            driver.cuMemHostRegister(base, end - base, flags),
            msg="map_queues: cuMemHostRegister failed",
        )
        try:
            dev = _check_cuda_bindings(driver.cuMemHostGetDevicePointer(base, 0))
        except BaseException:
            driver.cuMemHostUnregister(base)
            raise
        self._mapped.append((base, end, int(dev)))

    def _device_ptr(self, addr: int) -> int:
        for base, end, dev in self._mapped:
            if base <= addr < end:
                return dev + addr - base
        raise AssertionError(f"host address 0x{addr:x} is not registered")

    def close(self) -> None:
        """Unregister CUDA mappings and close the exported queues.

        Does not synchronize running GPU kernels; synchronize any CUDA streams
        using these queues before calling ``close()``.
        """
        if self._closed:
            return
        from cuda.bindings import driver

        from torch.cuda._utils import _check_cuda_bindings

        first_err: BaseException | None = None
        remaining: list[tuple[int, int, int]] = []
        if self._mapped:
            with torch.cuda.device(self._device):
                for entry in reversed(self._mapped):
                    base, _, _ = entry
                    try:
                        _check_cuda_bindings(driver.cuMemHostUnregister(base))
                    except BaseException as exc:
                        remaining.append(entry)
                        if first_err is None:
                            first_err = exc
        self._mapped = list(reversed(remaining))
        if first_err is not None:
            raise first_err
        while self._exports:
            self._exports.pop().close()
        self.queues = []
        self._closed = True

    def __del__(self) -> None:
        if not getattr(self, "_closed", True) and sys.meta_path is not None:
            try:
                self.close()
            except Exception:
                pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _pages(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for addr, length in sorted(r for r in ranges if r[1]):
        base = addr & ~(_PAGE - 1)
        end = -(-(addr + length) // _PAGE) * _PAGE
        # Merge only overlapping page ranges; keep distinct adjacent VMAs separate
        # so cuMemHostRegister never spans incompatible kernel mappings.
        if merged and base < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((base, end))
    return merged


def _reset_cq(cq: GpuCq) -> None:
    from cuda.bindings import driver

    from torch.cuda._utils import _check_cuda_bindings

    op_own = (_CQE_INVALID << 4) | 1
    last = cq.buf + cq.cqe_size - 1
    _check_cuda_bindings(driver.cuMemsetD2D8(last, cq.cqe_size, op_own, 1, cq.cqe_cnt))
    _check_cuda_bindings(driver.cuMemsetD32(cq.dbrec, 0, 1))


def _post_receives(q: GpuQueue) -> None:
    from cuda.bindings import driver

    from torch.cuda._utils import _check_cuda_bindings

    wqe = bytes(4) + _INVALID_LKEY.to_bytes(4, "big")
    receives = wqe.ljust(q.rq_stride, b"\0") * q.rq_wqe_cnt
    _check_cuda_bindings(driver.cuMemcpyHtoD(q.rq_buf, receives, len(receives)))
    count = (q.rq_wqe_cnt & 0xFFFF).to_bytes(4, "big")
    _check_cuda_bindings(driver.cuMemcpyHtoD(q.rq_dbrec, count, 4))


def map_queues(
    qps: Sequence["QueuePair"], device: "torch.device | int | None" = None
) -> GpuQueues:
    """
    Export the queues of ``qps`` (see :func:`export_queue`) and give them to
    kernels on the CUDA ``device``.

    This registers the queues and doorbell records with CUDA, and the
    doorbell register pages as I/O memory. It sets each CQE to an invalid
    opcode with owner bit 1, so a kernel that polls entry ``i`` for owner bit
    ``(i // cqe_cnt) & 1`` finds no completion before the device writes one.
    It posts ``rq_wqe_cnt`` receives with no scatter entries. A kernel posts a
    receive again with an increment of the receive doorbell record.

    Map all queue pairs of a context in one call. The doorbell records of a
    context share pages, and CUDA registers a page only once. If the call
    fails, it closes the exports that it made, and the host still cannot use
    those queue pairs.
    """
    seen_qps: set[int] = set()
    for qp in qps:
        if id(qp) in seen_qps:
            raise ValueError("map_queues: duplicate queue pair in qps")
        seen_qps.add(id(qp))
    # Validate device before exporting any queue pairs.
    device_idx = torch.cuda._get_device_index(device, optional=True)
    gpu = GpuQueues(device_idx, _token=_INTERNAL)
    if not qps:
        return gpu
    try:
        for qp in qps:
            gpu._exports.append(export_queue(qp))
        ranges = []
        for q in gpu._exports:
            if q.rq_wqe_cnt:
                if q.rq_wqe_cnt >= 0x10000:
                    raise ValueError(
                        f"map_queues: rq_wqe_cnt ({q.rq_wqe_cnt}) must be less than 65536"
                    )
                if q.rq_stride < 16:
                    raise ValueError(
                        f"map_queues: rq_stride ({q.rq_stride}) must be at least 16"
                    )
            ranges += [
                (q.sq_buf, q.sq_wqe_cnt * q.sq_stride),
                (q.rq_buf, q.rq_wqe_cnt * q.rq_stride),
                (q.sq_dbrec, 4),
                (q.rq_dbrec, 4),
            ]
            for cq in (q.send_cq, q.recv_cq):
                ranges += [(cq.buf, cq.cqe_cnt * cq.cqe_size), (cq.dbrec, 4)]
        doorbells = sorted({q.bf_reg & ~(_PAGE - 1) for q in gpu._exports})
        host = _REGISTER_PORTABLE | _REGISTER_DEVICEMAP
        with torch.cuda.device(device_idx):
            # Makes the primary context current for the driver calls.
            torch.cuda.synchronize()
            for base, end in _pages(ranges):
                gpu._register(base, end, host)
            for base in doorbells:
                gpu._register(base, base + _PAGE, host | _REGISTER_IOMEMORY)
            reset_cqs: set[tuple[int, int]] = set()
            for q in gpu._exports:
                send_cq, recv_cq = (
                    GpuCq(
                        gpu._device_ptr(cq.buf),
                        gpu._device_ptr(cq.dbrec),
                        cq.cqe_cnt,
                        cq.cqe_size,
                        cq.cqn,
                    )
                    for cq in (q.send_cq, q.recv_cq)
                )
                queue = GpuQueue(
                    q.qpn,
                    gpu._device_ptr(q.sq_buf),
                    q.sq_wqe_cnt,
                    q.sq_stride,
                    gpu._device_ptr(q.rq_buf) if q.rq_wqe_cnt else 0,
                    q.rq_wqe_cnt,
                    q.rq_stride,
                    gpu._device_ptr(q.sq_dbrec),
                    gpu._device_ptr(q.rq_dbrec),
                    gpu._device_ptr(q.bf_reg),
                    q.bf_size,
                    send_cq,
                    recv_cq,
                )
                for cq in (send_cq, recv_cq):
                    key = (cq.buf, cq.cqn)
                    if key not in reset_cqs:
                        _reset_cq(cq)
                        reset_cqs.add(key)
                if q.rq_wqe_cnt:
                    _post_receives(queue)
                gpu.queues.append(queue)
            # Ensure asynchronous cuMemsetD2D8/cuMemsetD32 calls complete before
            # kernels on other streams or remote peers observe the queues.
            torch.cuda.synchronize()
    except BaseException:
        gpu.close()
        raise
    return gpu
