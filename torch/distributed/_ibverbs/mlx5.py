"""
mlx5 direct verbs, for code that drives the queues of a queue pair itself, for
example a GPU kernel that writes work queue entries (WQEs), rings the doorbell
and polls completion queue entries (CQEs).

:func:`export_queue` gives the queues of a queue pair to such code and returns
an :class:`ExportedQueue` with their host addresses (libmlx5 allocates them in
host memory). From then on the host permanently cannot post to the queue pair
or poll its completion queues and no other queue pair can use those completion
queues (even after the export closes). The queue pair cannot close until the
:class:`ExportedQueue` is closed or garbage-collected; keep the returned handle
alive until every external user (e.g. GPU kernel) has finished referencing its
exported addresses. A queue pair can be exported once. It cannot be exported
after the host posted work requests that complete on its completion queues, or
while another queue pair uses one of them. The state changes of the queue pair
(``to_init``, ``to_rtr``, ``to_rts``) do not touch the queues, so they can come
before or after :func:`export_queue`.

The fields of :class:`ExportedQueue`:

- ``sq_buf``, ``rq_buf``: the send and receive rings of ``sq_wqe_cnt`` and
  ``rq_wqe_cnt`` entries of ``sq_stride`` and ``rq_stride`` bytes.
- ``sq_dbrec``, ``rq_dbrec``, ``send_cq.dbrec``, ``recv_cq.dbrec``: doorbell
  records, each a 32-bit big-endian counter.
- ``bf_reg``: the doorbell register. It is in a UAR page that other queue pairs
  of the context can share, so register that page once. A ``bf_size`` of 0
  means a plain doorbell. Otherwise the register is a BlueFlame buffer of
  ``bf_size`` bytes, and libmlx5 alternates between two such buffers. An
  8-byte doorbell write works for both; if host queue pairs on the same context
  may share this register, set ``MLX5_SHUT_UP_BF=1`` so host 64-byte BlueFlame
  writes do not collide with external 8-byte doorbell writes.
- ``send_cq``, ``recv_cq``: the CQ rings (``buf``) of ``cqe_cnt`` entries of
  ``cqe_size`` bytes. They are the same CQ if the queue pair has one CQ.

:func:`map_queues` exports the queues of queue pairs and maps them for kernels
on a CUDA device.
"""

import mmap
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self, TYPE_CHECKING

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
        """Return ``True`` if ``ctx`` uses the ``mlx5`` provider."""
        return False

    def unavailable_reason() -> str:
        """Return the reason mlx5 direct verbs is unavailable, or ``""``."""
        return _ibverbs.unavailable_reason()


def is_available() -> bool:
    """Return ``True`` if ``libibverbs`` and ``libmlx5.so.1`` loaded with required symbols."""
    return _ibverbs._HAS_BINDINGS and torch._C._distributed_ibverbs_mlx5.is_available()


@dataclass(frozen=True)
class GpuCq:
    """Device-accessible addresses and geometry of a mapped mlx5 completion queue.

    Attributes:
        buf: CUDA device pointer to the CQE ring buffer.
        dbrec: CUDA device pointer to the 32-bit big-endian CQ doorbell record.
        cqe_cnt: Number of CQE slots in the ring.
        cqe_size: Size of each CQE slot in bytes.
        cqn: Hardware completion queue number.
    """

    buf: int
    dbrec: int
    cqe_cnt: int
    cqe_size: int
    cqn: int


@dataclass(frozen=True)
class GpuQueue:
    """The fields of :class:`ExportedQueue`, mapped to CUDA device addresses.

    Attributes:
        qpn: 24-bit hardware queue pair number.
        sq_buf: CUDA device pointer to the send queue WQE ring (``0`` if unused).
        sq_wqe_cnt: Number of send queue WQEBB slots.
        sq_stride: Send queue WQEBB stride in bytes.
        rq_buf: CUDA device pointer to the receive queue WQE ring (``0`` if unused).
        rq_wqe_cnt: Number of receive queue WQE slots.
        rq_stride: Receive queue WQE stride in bytes.
        sq_dbrec: CUDA device pointer to the 32-bit big-endian send doorbell record.
        rq_dbrec: CUDA device pointer to the 32-bit big-endian receive doorbell record.
        bf_reg: CUDA device pointer to the UAR doorbell / BlueFlame register.
        bf_size: BlueFlame buffer size in bytes, or ``0`` for a plain doorbell.
        send_cq: Mapped :class:`GpuCq` for the send completion queue.
        recv_cq: Mapped :class:`GpuCq` for the receive completion queue.
    """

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

    Attributes:
        queues (list[GpuQueue]): Mapped :class:`GpuQueue` descriptors in the
            same order as ``qps`` passed to :func:`map_queues`.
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
        self._cu_dev: Any = None
        self._cu_ctx: Any = None
        self._closed: bool = False

    @property
    def closed(self) -> bool:
        """``True`` if :meth:`close` has been called."""
        return self._closed

    def _register(self, driver: Any, base: int, end: int, flags: int) -> None:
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
        from torch.cuda._utils import _check_cuda_bindings

        first_err: BaseException | None = None
        remaining: list[tuple[int, int, int]] = []
        driver = None
        if self._mapped:
            driver = _ibverbs._cuda_driver("map_queues")
            _check_cuda_bindings(driver.cuCtxPushCurrent(self._cu_ctx))
            try:
                for entry in reversed(self._mapped):
                    base, _, _ = entry
                    try:
                        _check_cuda_bindings(driver.cuMemHostUnregister(base))
                    except BaseException as exc:
                        remaining.append(entry)
                        if first_err is None:
                            first_err = exc
            finally:
                pop_res = driver.cuCtxPopCurrent()
                if first_err is None:
                    try:
                        _check_cuda_bindings(pop_res)
                    except BaseException as exc:
                        first_err = exc
        self._mapped = list(reversed(remaining))
        if self._mapped:
            # Keep exports and primary context alive while pages remain
            # registered so qp.close() cannot free them and close() can retry.
            if first_err is not None:
                raise first_err
            raise RuntimeError("map_queues: failed to unregister mapped pages")
        while self._exports:
            self._exports.pop().close()
        self.queues = []
        if self._cu_dev is not None:
            if driver is None:
                driver = _ibverbs._cuda_driver("map_queues")
            cu_dev = self._cu_dev
            self._cu_dev = None
            self._cu_ctx = None
            rel_res = driver.cuDevicePrimaryCtxRelease(cu_dev)
            if first_err is None:
                try:
                    _check_cuda_bindings(rel_res)
                except BaseException as exc:
                    first_err = exc
        self._closed = True
        if first_err is not None:
            raise first_err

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


def _reset_cq(driver: Any, cq: GpuCq, stream: Any) -> None:
    from torch.cuda._utils import _check_cuda_bindings

    op_own = (_CQE_INVALID << 4) | 1
    last = cq.buf + cq.cqe_size - 1
    _check_cuda_bindings(
        driver.cuMemsetD2D8Async(last, cq.cqe_size, op_own, 1, cq.cqe_cnt, stream)
    )
    _check_cuda_bindings(driver.cuMemsetD32Async(cq.dbrec, 0, 1, stream))


def _post_receives(driver: Any, q: GpuQueue, stream: Any, staging: list[bytes]) -> None:
    from torch.cuda._utils import _check_cuda_bindings

    wqe = bytes(4) + _INVALID_LKEY.to_bytes(4, "big")
    receives = wqe.ljust(q.rq_stride, b"\0") * q.rq_wqe_cnt
    # Keep host buffers alive until cuStreamSynchronize completes (on ATS/HMM
    # systems cuMemcpyHtoDAsync may read pageable host memory asynchronously).
    staging.append(receives)
    _check_cuda_bindings(
        driver.cuMemcpyHtoDAsync(q.rq_buf, receives, len(receives), stream)
    )
    count = (q.rq_wqe_cnt & 0xFFFF).to_bytes(4, "big")
    staging.append(count)
    _check_cuda_bindings(driver.cuMemcpyHtoDAsync(q.rq_dbrec, count, 4, stream))


def map_queues(
    qps: Sequence["QueuePair"], device: "torch.device | int | None" = None
) -> GpuQueues:
    """
    Export the queues of ``qps`` (see :func:`export_queue`) and give them to
    kernels on the CUDA ``device`` (``None`` uses the current CUDA device).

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
    # Validate device and CUDA driver bindings before exporting any queue pairs.
    device_idx = torch.cuda._get_device_index(device, optional=True)
    device_count = torch.cuda.device_count()
    if device_idx is None or not (0 <= device_idx < device_count):
        raise ValueError(
            f"map_queues: invalid CUDA device index {device_idx} "
            f"(available devices: {device_count})"
        )
    gpu = GpuQueues(device_idx, _token=_INTERNAL)
    if not qps:
        return gpu
    driver = _ibverbs._cuda_driver("map_queues")
    from torch.cuda._utils import _check_cuda_bindings

    try:
        # Retain the primary context for the lifetime of GpuQueues so the
        # registrations remain alive even if CUDA runtime has not touched
        # device_idx yet; released in close().
        torch.cuda.init()
        cu_dev = _check_cuda_bindings(driver.cuDeviceGet(device_idx))
        cu_ctx = _check_cuda_bindings(driver.cuDevicePrimaryCtxRetain(cu_dev))
        gpu._cu_dev = cu_dev
        gpu._cu_ctx = cu_ctx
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
        host = driver.CU_MEMHOSTREGISTER_PORTABLE | driver.CU_MEMHOSTREGISTER_DEVICEMAP
        _check_cuda_bindings(driver.cuCtxPushCurrent(cu_ctx))
        try:
            for base, end in _pages(ranges):
                gpu._register(driver, base, end, host)
            for base in doorbells:
                gpu._register(
                    driver,
                    base,
                    base + _PAGE,
                    host | driver.CU_MEMHOSTREGISTER_IOMEMORY,
                )
            # Use a private non-blocking driver stream so synchronization waits
            # exclusively for our CQ/RQ initialization ops.
            stream = _check_cuda_bindings(
                driver.cuStreamCreate(
                    driver.CUstream_flags.CU_STREAM_NON_BLOCKING.value
                )
            )
            staging: list[bytes] = []
            try:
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
                        gpu._device_ptr(q.sq_buf) if q.sq_wqe_cnt else 0,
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
                            _reset_cq(driver, cq, stream)
                            reset_cqs.add(key)
                    if q.rq_wqe_cnt:
                        _post_receives(driver, queue, stream, staging)
                    gpu.queues.append(queue)
                _check_cuda_bindings(driver.cuStreamSynchronize(stream))
            except BaseException:
                # Synchronize before destroying the stream and freeing staging
                # buffers or unregistering mapped pages in gpu.close().
                driver.cuStreamSynchronize(stream)
                driver.cuStreamDestroy(stream)
                raise
            finally:
                staging.clear()
            _check_cuda_bindings(driver.cuStreamDestroy(stream))
        except BaseException:
            driver.cuCtxPopCurrent()
            raise
        _check_cuda_bindings(driver.cuCtxPopCurrent())
    except BaseException:
        try:
            gpu.close()
        except Exception:
            pass
        raise
    return gpu
