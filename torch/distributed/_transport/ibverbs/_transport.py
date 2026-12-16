from __future__ import annotations

import asyncio
import importlib
import socket
import threading
import time
import uuid
from concurrent.futures import Future as _ThreadFuture
from contextlib import contextmanager
from datetime import timedelta
from typing import Any, cast, Literal, TYPE_CHECKING

import torch

from .._api import MemoryView, MutableMemoryView, PeerId, RemoteBuffer, Transport
from .._work import _FutureWork, _validate_timeout, wait_all
from ._connection import _ConnectionManager, _is_positive_int, _MAX_QPS_PER_PEER, _Peer
from ._device import _query_capabilities, _select_rdma_device
from ._memory import (
    _Registration,
    IBVerbsMemory,
    IBVerbsMemoryView,
    IBVerbsMutableMemoryView,
    IBVerbsRemoteBuffer,
)
from ._progress import _load_ibverbs_cuda, _ProgressEngine


if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.distributed import Work

    from .._api import Memory, StorageView


# Keeps transports with active memory registrations alive until explicit
# unregister_memory() or close(), since peers may still perform one-sided DMA.
_live_transports: set[IBVerbsTransport] = set()
_live_lock = threading.Lock()


def _load_ibverbs() -> Any:
    try:
        return importlib.import_module("ibverbs")
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "ibverbs transport requires the 'ibverbs' package from rdma4py"
        ) from error


def _completed_work() -> _FutureWork:
    future: _ThreadFuture[None] = _ThreadFuture()
    future.set_result(None)
    return _FutureWork(future, None)


class IBVerbsTransport(Transport):
    """One-sided RDMA transport backed by the ``ibverbs`` package (rdma4py).

    Backend options accepted by :func:`new_transport`:
        - ``hca``: RDMA device name (auto-selected by PCIe affinity if ``None``).
        - ``host``: Hostname or IP advertised in ``bind()`` URLs for the TCP
          QP-exchange side channel (defaults to ``socket.gethostname()``).
        - ``ib_port``: InfiniBand/RoCE HCA port number (``1..255``, default ``1``).
        - ``gid_index``: GID table index on ``ib_port`` (auto-selected if ``None``).
        - ``num_qps``: Maximum RC queue pairs per peer; connections negotiate
          ``min(local, remote)`` (default ``4``).
        - ``stripe_threshold``: Minimum transfer size in bytes to stripe across
          multiple QPs (default ``1 << 20``).
        - ``queue_depth``: Requested hardware send queue depth per QP, clamped
          to HCA ``max_qp_wr`` and ``max_cqe // num_qps``; excess work requests
          are queued in software (default ``128``).
        - ``timeout``: Default timeout in seconds for operations (default ``30.0``).

    ``ibverbs`` is an optional dependency imported lazily on use. Supports
    multi-peer RC connections with simultaneous or one-sided ``connect(url)``
    over TCP, CPU and CUDA (dma-buf / GPUDirect) tensor registration, multi-QP
    striping and large-message splitting, and asynchronous ``Work`` /
    ``asyncio`` operations. A completion error transitions all QPs of the
    affected peer to ``ERR`` and fails its pending transfers.
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        *,
        hca: str | None = None,
        host: str | None = None,
        ib_port: int = 1,
        gid_index: int | None = None,
        num_qps: int = 4,
        stripe_threshold: int = 1 << 20,
        queue_depth: int = 128,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(device)
        if self.device is not None and self.device.type not in ("cpu", "cuda"):
            raise ValueError("ibverbs transport requires a CPU or CUDA device")
        if not _is_positive_int(ib_port) or ib_port > 255:
            raise ValueError(f"ib_port must be between 1 and 255, got {ib_port}")
        if not _is_positive_int(num_qps):
            raise ValueError("num_qps must be a positive integer")
        if num_qps > _MAX_QPS_PER_PEER:
            raise ValueError(
                f"num_qps ({num_qps}) exceeds maximum ({_MAX_QPS_PER_PEER})"
            )
        if not _is_positive_int(stripe_threshold):
            raise ValueError("stripe_threshold must be a positive integer")
        if not _is_positive_int(queue_depth):
            raise ValueError("queue_depth must be a positive integer")
        host = socket.gethostname() if host is None else host
        if not host:
            raise ValueError("host cannot be empty")
        _validate_timeout(timeout)

        self._ib = _load_ibverbs()
        devices = self._ib.get_device_list()
        if not devices:
            raise RuntimeError("ibverbs found no RDMA devices")
        if hca is None:
            select_device = self.device
            if (
                select_device is not None
                and select_device.type == "cuda"
                and select_device.index is None
                and torch.cuda.is_available()
            ):
                select_device = torch.device("cuda", torch.cuda.current_device())
            rdma_device = _select_rdma_device(devices, select_device, port=ib_port)
        else:
            rdma_device = next((d for d in devices if d.name == hca), None)
            if rdma_device is None:
                names = ", ".join(d.name for d in devices)
                raise RuntimeError(f"RDMA device {hca!r} not found; available: {names}")

        self._engine_id = uuid.uuid4().hex
        self._timeout = float(timeout)
        self._default_timeout = self._timeout

        self._context = rdma_device.open()
        self._pd: Any = None
        self._lock = threading.RLock()
        self._close_lock = threading.Lock()
        try:
            self._pd = self._context.alloc_pd()
            self._caps = _query_capabilities(
                self._context, rdma_device.name, ib_port, gid_index, queue_depth
            )
            self._conn = _ConnectionManager(
                self._ib,
                self._context,
                self._pd,
                self._caps,
                engine_id=self._engine_id,
                host=host,
                timeout=self._timeout,
                access_flags=self._access_flags(),
                num_qps=num_qps,
                stripe_threshold=stripe_threshold,
                lock=self._lock,
            )
        except Exception:
            if self._pd is not None:
                self._pd.close()
                self._pd = None
            self._context.close()
            self._context = None
            raise

        self._rdma_write_op = self._ib.WROpcode.RDMA_WRITE
        self._rdma_read_op = self._ib.WROpcode.RDMA_READ
        self._signaled_flag = self._ib.SendFlags.SIGNALED
        self._registrations: dict[tuple[int, int, str], _Registration] = {}
        self._progress = _ProgressEngine(self._ib)
        self._closing = False
        self._closed = False

    @staticmethod
    def supported() -> bool:
        try:
            ib = _load_ibverbs()
            get_devices = getattr(ib, "get_device_list", None)
            return callable(get_devices) and bool(get_devices())
        except Exception:
            return False

    @property
    def peer_id(self) -> PeerId:
        return self._engine_id

    def _ensure_open(self) -> None:
        if self._closed or self._closing:
            raise RuntimeError("transport is closed")

    @contextmanager
    def _locked(self, timeout: float | None = None) -> Iterator[None]:
        effective = self._timeout if timeout is None else timeout
        _validate_timeout(effective)
        if not self._lock.acquire(timeout=effective):
            raise TimeoutError("transport lock wait timed out")
        try:
            yield
        finally:
            self._lock.release()

    def _access_flags(self) -> int:
        flags = self._ib.AccessFlags
        return int(flags.LOCAL_WRITE | flags.REMOTE_WRITE | flags.REMOTE_READ)

    def bind(self, *, timeout: float | None = None) -> bytes:
        return self._conn.bind(timeout=timeout)

    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        return self._conn.connect(peer_url, timeout=timeout)

    def connected(self) -> bool:
        with self._lock:
            return not self._closed and not self._closing and self._conn.has_peers()

    def register_memory(
        self, tensor: torch.Tensor, *, timeout: float | None = None
    ) -> IBVerbsMemory:
        with self._locked(timeout):
            self._ensure_open()
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"expected a torch.Tensor, got {type(tensor).__name__}")
            if not tensor.is_contiguous():
                raise ValueError("registered tensor must be contiguous")
            if tensor.device.type not in ("cpu", "cuda"):
                raise ValueError(
                    f"ibverbs transport supports CPU and CUDA tensors, got {tensor.device}"
                )
            self._check_device(tensor.device)
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes <= 0:
                raise ValueError("cannot register an empty tensor")

            addr = int(tensor.data_ptr())
            key = (addr, nbytes, str(tensor.device))
            existing = self._registrations.get(key)
            if existing is not None:
                if (
                    existing.tensor.data_ptr() == addr
                    and existing.tensor.numel() * existing.tensor.element_size()
                    == nbytes
                ):
                    return IBVerbsMemory(self, existing)
                self._deregister_locked(existing)

            access = self._access_flags()
            if tensor.is_cuda:
                mr = _load_ibverbs_cuda().register_tensor(self._pd, tensor, access)
                device_index: int | None = tensor.device.index
            else:
                mr = self._ib.reg_tensor(self._pd, tensor, access)
                device_index = None

            reg = _Registration(
                tensor=tensor,
                storage=tensor.untyped_storage(),
                mr=mr,
                address=addr,
                length=nbytes,
                device_index=device_index,
            )
            self._registrations[key] = reg
            with _live_lock:
                _live_transports.add(self)
            return IBVerbsMemory(self, reg)

    def _deregister_locked(self, reg: _Registration) -> None:
        if any(
            cast(IBVerbsMemoryView, t.local)._memory._registration is reg
            for t in self._cuda_stream_transfers()
        ):
            raise RuntimeError("memory is retained by CUDA stream transfers or graphs")
        if self._progress.has_pending_for_registration(reg):
            raise RuntimeError("cannot unregister memory with pending transfers")
        reg.mr.close()
        reg.active = False
        key = next(
            (k for k, value in self._registrations.items() if value is reg), None
        )
        if key is not None:
            del self._registrations[key]
        if not self._registrations:
            with _live_lock:
                _live_transports.discard(self)

    def unregister_memory(
        self, memory: Memory, *, timeout: float | None = None
    ) -> None:
        with self._locked(timeout):
            self._ensure_open()
            if not isinstance(memory, IBVerbsMemory) or memory._transport is not self:
                raise TypeError("memory was not registered by this transport")
            if memory._registration.active:
                self._deregister_locked(memory._registration)

    def _remote_buffer(
        self, registration: _Registration, *, timeout: float | None = None
    ) -> IBVerbsRemoteBuffer:
        with self._locked(timeout):
            self._ensure_open()
            registration.ensure_valid()
            return IBVerbsRemoteBuffer(
                engine_id=self._engine_id,
                address=registration.address,
                length=registration.length,
                rkey=int(registration.mr.rkey),
            )

    def _check_transfer_locked(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        check_peer_health: bool = True,
    ) -> tuple[IBVerbsMemoryView, IBVerbsRemoteBuffer, _Registration, _Peer]:
        self._ensure_open()
        expected = IBVerbsMutableMemoryView if mutable else IBVerbsMemoryView
        if (
            not isinstance(local_buffer, expected)
            or local_buffer._memory._transport is not self
        ):
            raise TypeError(
                f"transfer requires an {expected.__name__} from this transport"
            )
        if not isinstance(remote_buffer, IBVerbsRemoteBuffer):
            raise TypeError("remote buffer must be an IBVerbsRemoteBuffer")
        reg = local_buffer._memory._registration
        reg.ensure_valid()
        if local_buffer.size() > remote_buffer.length:
            raise ValueError("local view does not fit in remote buffer")
        peer = self._conn.get_peer(remote_buffer.engine_id)
        if peer is None:
            raise ValueError("remote buffer belongs to an unconnected peer")
        if check_peer_health or local_buffer.size() == 0:
            peer.check_healthy()
        return local_buffer, remote_buffer, reg, peer

    def _check_transfer(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
    ) -> None:
        with self._locked():
            self._check_transfer_locked(local_buffer, remote_buffer, mutable=mutable)

    def _submit_async(
        self,
        operation: Literal["WRITE", "READ"],
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        timeout: float | None,
        notification: bytes | None,
        deadline: float | None = None,
    ) -> _FutureWork:
        _validate_timeout(timeout)
        effective_timeout = self._timeout if timeout is None else timeout
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0 and effective_timeout > 0:
                raise TimeoutError("transfer timed out")
            rem = max(0.0, rem)
        else:
            rem = effective_timeout
        opcode = self._rdma_read_op if operation == "READ" else self._rdma_write_op
        with self._locked(rem):
            self._ensure_open()
            if notification is not None:
                self._check_notification(notification)
            if deadline is not None and effective_timeout > 0:
                if deadline - time.monotonic() <= 0:
                    raise TimeoutError("transfer timed out")
            view, remote, reg, peer = self._check_transfer_locked(
                local_buffer,
                remote_buffer,
                mutable=mutable,
                check_peer_health=False,
            )
            if view.size() == 0:
                return _completed_work()
            chunks = peer.build_transfer_chunks(
                self._ib,
                opcode,
                reg.mr,
                view._offset,
                remote.address,
                remote.rkey,
                view._length,
                signaled_flag=self._signaled_flag,
            )
            cuda_device = reg.device_index if operation == "READ" else None
            work_timeout = (
                max(0.0, deadline - time.monotonic())
                if deadline is not None
                else effective_timeout
            )
            transfer = self._progress.register_transfer(
                peer,
                chunks,
                reg,
                view,
                cuda_device=cuda_device,
                timeout=work_timeout,
            )

        error, unposted, nothing_posted = peer.post_chunks(chunks)
        if error is not None:
            if self._progress.abort_unposted(
                transfer, unposted, error, nothing_posted=nothing_posted
            ):
                raise error
            self._progress.notify_posted()
            return transfer.work
        self._progress.notify_posted()
        return transfer.work

    def _submit(
        self,
        operation: Literal["WRITE", "READ"],
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        async_op: bool,
        timeout: float | None,
        notification: bytes | None,
    ) -> int | Work:
        _validate_timeout(timeout)
        effective_timeout = self._timeout if timeout is None else timeout
        deadline = None if async_op else time.monotonic() + effective_timeout
        work = self._submit_async(
            operation,
            local_buffer,
            remote_buffer,
            mutable=mutable,
            timeout=effective_timeout,
            notification=notification,
            deadline=deadline,
        )
        if async_op:
            return work
        rem = max(0.0, (deadline - time.monotonic()) if deadline is not None else 0.0)
        work.wait(timedelta(seconds=rem) or timedelta(microseconds=1))
        return 0

    async def _transfer_async(
        self,
        operation: Literal["WRITE", "READ"],
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        timeout: float | None,
        notification: bytes | None,
    ) -> None:
        effective_timeout = self._timeout if timeout is None else timeout
        _validate_timeout(effective_timeout)
        deadline = time.monotonic() + effective_timeout
        work = await asyncio.to_thread(
            self._submit_async,
            operation,
            local_buffer,
            remote_buffer,
            mutable=mutable,
            timeout=effective_timeout,
            notification=notification,
            deadline=deadline,
        )
        await wait_all([work], timeout=max(0.0, deadline - time.monotonic()))

    def write(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        async_op: bool = False,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> int | Work:
        return self._submit(
            "WRITE",
            local_buffer,
            remote_buffer,
            mutable=False,
            async_op=async_op,
            timeout=timeout,
            notification=notification,
        )

    def read(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        async_op: bool = False,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> int | Work:
        return self._submit(
            "READ",
            local_buffer,
            remote_buffer,
            mutable=True,
            async_op=async_op,
            timeout=timeout,
            notification=notification,
        )

    async def write_async(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> None:
        await self._transfer_async(
            "WRITE",
            local_buffer,
            remote_buffer,
            mutable=False,
            timeout=timeout,
            notification=notification,
        )

    async def read_async(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> None:
        await self._transfer_async(
            "READ",
            local_buffer,
            remote_buffer,
            mutable=True,
            timeout=timeout,
            notification=notification,
        )

    def _begin_close(self, timeout: float) -> list[_FutureWork]:
        self._closing = True
        with self._locked(timeout):
            self._conn.begin_close()
            return self._progress.pending_works()

    def _release_resources(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._progress.stop()
            self._closing = True
            self._conn.drain_handshakes()

            first_error = self._conn.close_peers()
            with self._lock:
                reg_items = list(self._registrations.items())
                pd, context = self._pd, self._context

            for key, reg in reg_items:
                if reg.active:
                    try:
                        reg.mr.close()
                    except Exception as error:
                        if first_error is None:
                            first_error = error
                        continue
                with self._lock:
                    reg.active = False
                    self._registrations.pop(key, None)

            with self._lock:
                can_close_pd = not self._registrations and not self._conn._peers
            if can_close_pd and pd is not None:
                try:
                    pd.close()
                except Exception as error:
                    if first_error is None:
                        first_error = error
                else:
                    with self._lock:
                        self._pd = None
                        pd = None
            if can_close_pd and pd is None and context is not None:
                try:
                    context.close()
                except Exception as error:
                    if first_error is None:
                        first_error = error
                else:
                    with self._lock:
                        self._context = None
                        context = None

            with self._lock:
                if (
                    not self._registrations
                    and not self._conn._peers
                    and self._pd is None
                    and self._context is None
                ):
                    self._closed = True
            if self._closed:
                with _live_lock:
                    _live_transports.discard(self)
            if first_error is not None:
                raise first_error

    def close(self, *, timeout: float | None = None) -> None:
        if self._closed:
            return
        self._progress.check_not_on_progress_thread()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        self._close_cuda_streams()
        pending = self._begin_close(max(0.0, deadline - time.monotonic()))
        error: BaseException | None = None
        for work in pending:
            rem = max(0.0, deadline - time.monotonic())
            try:
                work.wait(timedelta(seconds=rem) or timedelta(microseconds=1))
            except BaseException as failure:
                if not work.is_completed():
                    raise
                if error is None:
                    error = failure
        self._release_resources()
        if error is not None:
            raise error

    async def close_async(self, *, timeout: float | None = None) -> None:
        """Await outstanding DMA before synchronous native resource cleanup.

        Cancellation or timeout retains resources and rejects new submissions;
        retrying ``close_async`` after pending work completes finishes cleanup.
        """
        if self._closed:
            return
        self._progress.check_not_on_progress_thread()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        await asyncio.to_thread(self._close_cuda_streams)
        pending = await asyncio.to_thread(
            self._begin_close, max(0.0, deadline - time.monotonic())
        )
        error: BaseException | None = None
        try:
            await wait_all(pending, timeout=max(0.0, deadline - time.monotonic()))
        except BaseException as failure:
            if isinstance(failure, asyncio.CancelledError) or any(
                not w.is_completed() for w in pending
            ):
                raise
            error = failure
        await asyncio.to_thread(self._release_resources)
        if error is not None:
            raise error
