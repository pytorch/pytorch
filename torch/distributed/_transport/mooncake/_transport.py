from __future__ import annotations

import asyncio
import base64
import logging
import os
import socket
import stat
import sys
import time
import uuid
from concurrent.futures import Future as _ThreadFuture, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from importlib import import_module
from threading import Condition, RLock, Thread
from typing import Any, cast, TYPE_CHECKING

import torch

from .._api import (
    MemoryView,
    MutableMemoryView,
    Notification,
    PeerId,
    RemoteBuffer,
    Storage,
    StorageType,
    StorageView,
    Transport,
    Work,
)
from .._work import _FutureWork, _validate_timeout, wait_all
from ._memory import (
    _Registration,
    _StorageRegistration,
    MooncakeMemory,
    MooncakeMemoryView,
    MooncakeMutableMemoryView,
    MooncakeRemoteBuffer,
    MooncakeStorage,
    MooncakeStorageView,
)
from ._work import _live_transports, _MooncakeWork


logger = logging.getLogger(__name__)

_pinned_registrations: list[tuple[Any, _Registration]] = []
# Fds of storage pinned by timed-out transfers stay open with their engine.
_pinned_storage_fds: list[tuple[Any, int]] = []

# Payloads travel base64-encoded because Mooncake returns notify messages as
# str. 2 KiB encodes to well under Mooncake's default 4 KiB RDMA notify slot.
_MAX_NOTIFICATION_SIZE = 2048


if TYPE_CHECKING:
    from .._api import Memory


def _load_backend() -> Any:
    try:
        return import_module("mooncake.engine")
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "Mooncake transport requires the mooncake-transfer-engine package"
        ) from error


def _env_enabled(name: str) -> bool:
    # Matches Mooncake's isTransferEngineEnvEnabled.
    value = os.environ.get(name)
    return value is not None and value not in ("0", "false", "off", "no")


def _format_host(host: str) -> str:
    host = host.strip("[]")
    if ":" not in host:
        return host
    if "MC_USE_IPV6" not in os.environ:
        raise ValueError("Mooncake requires MC_USE_IPV6 to be set for IPv6 hosts")
    return f"[{host}]"


class MooncakeTransport(Transport):
    """One-sided tensor transport backed by Mooncake's Transfer Engine.

    By default uses Mooncake's P2P metadata exchange: ``bind`` returns the
    endpoint's ``host:rpc_port`` and ``connect`` records a peer endpoint without
    an external metadata server. With a ``metadata_server`` such as
    ``etcd://localhost:2379``, ``redis://localhost:6379`` or
    ``http://localhost:8080/metadata``, Mooncake publishes the endpoint's
    segment under ``segment_name`` (default: a unique name) and peers resolve it
    there; ``bind`` returns that name, which is also the peer id. An endpoint
    may connect to several peers; reconnecting with the same ``bind()`` bytes is
    a no-op. Peers are addressed by endpoint and their registered segments are
    reached directly, so remote descriptors carry no opaque metadata blob.
    Mooncake is an optional dependency, imported only when selected. Transfers
    require registered views; raw tensors are rejected rather than allocated or
    registered implicitly.

    There is no per-peer disconnect; ``close`` releases all peers. A failed
    transfer fails only its Work. A timed-out transfer also pins its local
    memory, which is never unregistered and rejects further transfers, because
    Mooncake may still be accessing it. The transfer's storage also rejects
    further transfers; unregistering it succeeds, but Mooncake may still write
    the file afterwards, even if the same path is registered again. Descriptors
    are not tied to the peer that sent them, so an endpoint serving several
    peers must authorize each request, for example by checking
    ``remote_buffer.endpoint``.

    Mooncake has no completion callback or fd yet, so transfers are submitted
    with ``batch_transfer_async`` and a single poller thread per transport checks
    them with ``transfer_check_status``, backing off while nothing completes and
    sleeping while nothing is in flight. The poller settles each Work, which
    wakes ``write_async``/``read_async``/``close_async`` through the asyncio
    future bridge without blocking the loop. The short lock-guarded
    submit/cleanup sections are offloaded with ``asyncio.to_thread`` rather than
    spinning on the lock.

    Notifications are sent by zero-length transfers carrying a Mooncake notify,
    on a small thread pool, since Mooncake's Python API has no standalone
    notify. A transfer's notification is sent the same way after the transfer
    succeeds: in Mooncake 0.3.14 a notify attached to a nonempty RDMA transfer
    can be lost. Mooncake cannot signal arriving notifies either, so
    ``wait_notifications`` polls for them with backoff. Peer ids are ``bind``
    endpoints. Mooncake keeps at most 1024 undrained notifies
    on some paths, silently dropping the oldest after the sender saw success,
    so receivers must drain them regularly. Notifications are unsupported with
    Mooncake's TENT engine (``MC_USE_TENT=1`` or ``MC_USE_TEV1=1``).

    With a metadata server, Mooncake picks the address it publishes (see
    ``MC_TCP_BIND_ADDRESS`` and ``MOONCAKE_LOCAL_HOSTNAME``) and ``host`` is
    unused.

    With TENT, :meth:`register_storage` registers local files. TENT may open
    them with ``O_DIRECT``; file offsets, lengths and local buffers should then
    be aligned to the file system's direct I/O block size.
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        *,
        host: str | None = None,
        protocol: str = "rdma",
        device_name: str = "",
        metadata_server: str = "P2PHANDSHAKE",
        segment_name: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(device)
        if self.device is not None and self.device.type not in ("cpu", "cuda"):
            raise ValueError("Mooncake transport requires a CPU or CUDA device")
        host = socket.gethostname() if host is None else host
        if not host or not protocol:
            raise ValueError("host and protocol cannot be empty")
        _validate_timeout(timeout)
        self._p2p = metadata_server == "P2PHANDSHAKE"
        if self._p2p:
            host = _format_host(host)
        if self._p2p and segment_name is not None:
            raise ValueError("segment_name requires a metadata_server")
        if segment_name is None:
            segment_name = f"{socket.gethostname()}/{uuid.uuid4().hex}"
        if not segment_name or segment_name.startswith("file://"):
            raise ValueError("invalid segment_name")
        local_name = host if self._p2p else segment_name
        backend = _load_backend()
        engine = backend.TransferEngine()
        if engine.initialize(local_name, metadata_server, protocol, device_name) != 0:
            raise RuntimeError("Mooncake transport initialization failed")
        self._backend = backend
        self._engine: Any = engine
        # With a metadata server, Mooncake names the segment local_name verbatim.
        self._endpoint = (
            f"{host}:{engine.get_rpc_port()}" if self._p2p else segment_name
        )
        # Mooncake reads these when the engine is constructed.
        self._tent = _env_enabled("MC_USE_TENT") or _env_enabled("MC_USE_TEV1")
        self._protocol = protocol
        self._timeout = timeout
        self._default_timeout = timeout
        self._peers: set[str] = set()
        self._registrations: dict[tuple[int, int, str], _Registration] = {}
        # TENT caches a file handle per /proc/self/fd/N target for the engine's
        # lifetime, so storage fds stay open until close to keep N unique.
        self._storage_fds: dict[int, _StorageRegistration] = {}
        # In-flight transfers; each entry is pruned by a done callback when its
        # transfer settles (see _submit), so a completed work is never revisited.
        self._pending: dict[int, _MooncakeWork] = {}
        self._batches: dict[
            int,
            tuple[_ThreadFuture[None], _Registration, _StorageRegistration | None],
        ] = {}
        self._poll_cv = Condition()
        self._poller: Thread | None = None
        self._poller_stopped = False
        # Threads start on first use; 4 keeps one slow peer from stalling the rest.
        self._notifier = ThreadPoolExecutor(4, thread_name_prefix="mooncake-notify")
        self._notify_cv = Condition()
        self._received: list[Notification] = []
        # Guarded by _operation_lock, so close() sees every submitted send.
        self._sends: set[_FutureWork] = set()
        self._operation_lock = RLock()
        # Closing rejects new operations and is terminal.
        # Registrations are released only by unregister or close,
        # independent of Work completion
        self._closed = False
        self._closing = False

    @staticmethod
    def supported() -> bool:
        try:
            return hasattr(_load_backend(), "TransferEngine")
        except Exception:
            return False

    def _ensure_open(self) -> Any:
        if self._closed or self._closing:
            raise RuntimeError("transport is closed")
        return self._engine

    @contextmanager
    def _locked(self, timeout: float | None):
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        if not self._operation_lock.acquire(timeout=timeout):
            raise TimeoutError("transport lock wait timed out")
        try:
            yield
        finally:
            self._operation_lock.release()

    def _run_locked(self, operation: Any, timeout: float) -> Any:
        with self._locked(timeout):
            return operation()

    def _call(self, operation: Any, timeout: float | None) -> Any:
        with self._locked(timeout):
            self._ensure_open()
            return operation()

    def bind(self, *, timeout: float | None = None) -> bytes:
        return self._call(lambda: self._endpoint.encode(), timeout)

    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        return self._call(lambda: self._connect(peer_url), timeout)

    def _connect(self, peer_url: bytes) -> int:
        try:
            endpoint = peer_url.decode()
        except UnicodeDecodeError:
            endpoint = ""
        host, _, port = endpoint.rpartition(":")
        if (
            not endpoint
            or endpoint.startswith("file://")
            or (self._p2p and (not host or not port.isdigit()))
        ):
            raise ValueError("peer_url is not a Mooncake bind() endpoint")
        # Mooncake handshakes lazily on the first transfer, hence record the endpoint
        self._peers.add(endpoint)
        return 0

    def connected(self) -> bool:
        return bool(self._peers) and not self._closed and not self._closing

    @property
    def peer_id(self) -> PeerId:
        return self._endpoint

    def max_notification_size(self) -> int:
        # Notifies ride zero-length transfers to remote address 0, which TENT
        # rejects since it lies in no registered buffer.
        return 0 if self._tent else _MAX_NOTIFICATION_SIZE

    def send_notification(
        self, peer: PeerId, payload: bytes, *, timeout: float | None = None
    ) -> Work:
        self._check_notification(payload)
        _validate_timeout(timeout)
        wait_timeout = self._timeout if timeout is None else timeout

        def submit() -> _FutureWork:
            if peer not in self._peers:
                raise ValueError("peer is not connected")
            notify = self._notify_message(payload)
            future = self._send_notify(self._engine, peer, notify)
            work = _FutureWork(future, wait_timeout)

            def untrack(_: _ThreadFuture[None]) -> None:
                with self._operation_lock:
                    self._sends.discard(work)

            self._sends.add(work)
            work._future.add_done_callback(untrack)
            return work

        return self._call(submit, timeout)

    def _notify_message(self, payload: bytes) -> Any:
        return self._backend.TransferNotify(
            self._endpoint, base64.b64encode(payload).decode()
        )

    def _send_notify(self, engine: Any, peer: str, notify: Any) -> _ThreadFuture[None]:
        def send() -> None:
            if engine.transfer_sync(
                peer, 0, 0, 0, self._backend.TransferOpcode.Write, notify
            ):
                raise RuntimeError("Mooncake notification send failed")

        return self._notifier.submit(send)

    def _then_notify(
        self,
        transfer: _ThreadFuture[None],
        engine: Any,
        peer: str,
        notify: Any,
    ) -> _ThreadFuture[None]:
        result: _ThreadFuture[None] = _ThreadFuture()

        def forward(done: _ThreadFuture[None]) -> None:
            if (error := done.exception()) is not None:
                result.set_exception(error)
            else:
                result.set_result(None)

        def send_after(done: _ThreadFuture[None]) -> None:
            if done.exception() is not None:
                forward(done)
                return
            # Runs on the poller thread, where an escaped exception would leave
            # the Work pending forever and wedge close().
            try:
                self._send_notify(engine, peer, notify).add_done_callback(forward)
            except BaseException as error:
                result.set_exception(error)

        transfer.add_done_callback(send_after)
        return result

    def wait_notifications(self, *, timeout: float | None = None) -> list[Notification]:
        _validate_timeout(timeout)
        if self._tent:
            raise NotImplementedError("transport does not support notifications")
        timeout = self._timeout if timeout is None else timeout
        deadline = time.monotonic() + timeout
        delay = 1e-6
        with self._notify_cv:
            while True:
                self._ensure_open()
                self._drain_notifies()
                remaining = deadline - time.monotonic()
                if self._received or remaining <= 0:
                    received, self._received = self._received, []
                    return received
                # close() notifies this condition so waiters fail promptly.
                self._notify_cv.wait(min(delay, remaining))
                delay = min(delay * 2, 1e-3)

    def _drain_notifies(self) -> None:
        # Caller holds _notify_cv.
        try:
            notifies = self._engine.get_notifies()
        except UnicodeDecodeError:
            # Mooncake's RDMA path raises on a non-UTF-8 notify from a sender
            # that is not a torch transport, losing the rest of this drain.
            logger.warning("dropped Mooncake notifies after a non-UTF-8 message")
            return
        for notify in notifies:
            try:
                payload = base64.b64decode(notify.msg, validate=True)
            except ValueError:
                continue  # Not sent by a torch transport.
            if payload:
                self._received.append(Notification(notify.name, payload))

    def register_memory(
        self, tensor: torch.Tensor, *, timeout: float | None = None
    ) -> MooncakeMemory:
        return self._call(lambda: self._register_memory(tensor), timeout)

    def deserialize_remote_buffer(self, data: bytes) -> MooncakeRemoteBuffer:
        return MooncakeRemoteBuffer.deserialize(data)

    def _register_memory(self, tensor: torch.Tensor) -> MooncakeMemory:
        engine = self._ensure_open()
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("tensor must be a torch.Tensor")
        if not tensor.is_contiguous():
            raise ValueError("Mooncake transport requires a contiguous tensor")
        if tensor.numel() == 0:
            raise ValueError("cannot register an empty tensor")
        self._check_device(tensor.device)
        if tensor.device.type not in ("cpu", "cuda"):
            raise ValueError("Mooncake transport requires CPU or CUDA tensors")
        length = tensor.numel() * tensor.element_size()
        key = tensor.data_ptr(), length, str(tensor.device)
        if registration := self._registrations.get(key):
            return MooncakeMemory(self, registration)
        device_id = max(tensor.get_device(), 0)
        # "*" lets Mooncake (>= 0.3.14) pick NICs by the memory's NUMA node;
        # "cpu:0" would use NUMA node 0's NICs for every host buffer.
        location = f"cuda:{device_id}" if tensor.is_cuda else "*"
        if engine.register_memory(tensor.data_ptr(), length, location) != 0:
            raise RuntimeError("Mooncake memory registration failed")
        registration = _Registration(
            tensor,
            tensor.untyped_storage(),
            tensor.data_ptr(),
            length,
            device_id,
            "VRAM" if tensor.is_cuda else "DRAM",
        )
        self._registrations[key] = registration
        _live_transports.add(self)
        return MooncakeMemory(self, registration)

    def register_storage(
        self,
        memory_type: StorageType,
        location: int | str | os.PathLike[str],
        length: int,
        *,
        timeout: float | None = None,
    ) -> MooncakeStorage:
        """Register the first ``length`` bytes of a local file.

        Only ``"FILE"`` is supported, with a path or a read-write file
        descriptor for a regular file this process can reopen read-write (TENT
        reopens the path), and requires the TENT engine (``MC_USE_TENT=1`` or
        ``MC_USE_TEV1=1``, set before constructing the transport).
        The file must hold at least ``length`` bytes. The transport holds its
        own file descriptors until it is closed, including after unregistering.
        See :meth:`Transport.register_storage`.
        """
        return self._call(
            lambda: self._register_storage(memory_type, location, length), timeout
        )

    def _register_storage(
        self,
        memory_type: StorageType,
        location: int | str | os.PathLike[str],
        length: int,
    ) -> MooncakeStorage:
        if memory_type not in ("FILE", "OBJ", "BLOCK"):
            raise ValueError("memory_type must be one of ('FILE', 'OBJ', 'BLOCK')")
        if memory_type != "FILE":
            raise NotImplementedError("Mooncake storage supports only FILE")
        if sys.platform != "linux":
            raise NotImplementedError("Mooncake FILE storage requires Linux")
        if not self._tent:
            raise NotImplementedError(
                "Mooncake storage requires MC_USE_TENT=1 or MC_USE_TEV1=1 set "
                "before constructing the transport"
            )
        if type(length) is not int:
            raise TypeError("length must be an int")
        if length <= 0:
            raise ValueError("cannot register empty storage")
        import fcntl

        if type(location) is int:
            if fcntl.fcntl(location, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDWR:
                raise ValueError("FILE storage requires a read-write file descriptor")
            if not stat.S_ISREG(os.fstat(location).st_mode):
                raise ValueError("FILE storage must be a regular file")
            # TENT reopens the path, so check that this process can.
            fd = os.open(f"/proc/self/fd/{location}", os.O_RDWR | os.O_CLOEXEC)
        elif isinstance(location, (str, os.PathLike)):
            path = os.fspath(location)
            if not isinstance(path, str):
                raise TypeError("FILE storage requires a path or file descriptor")
            if not path:
                raise ValueError("FILE storage path cannot be empty")
            fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
        else:
            raise TypeError("FILE storage requires a path or file descriptor")
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("FILE storage must be a regular file")
            if info.st_size < length:
                raise ValueError(f"file holds {info.st_size} bytes, less than {length}")
            registration = _StorageRegistration(f"/proc/self/fd/{fd}", length)
        except BaseException:
            os.close(fd)
            raise
        self._storage_fds[fd] = registration
        _live_transports.add(self)
        return MooncakeStorage(self, registration)

    def unregister_memory(
        self, memory: Memory, *, timeout: float | None = None
    ) -> None:
        with self._locked(timeout):
            engine = self._ensure_open()
            if not isinstance(memory, MooncakeMemory) or memory._transport is not self:
                raise TypeError("memory was not registered by this transport")
            registration = memory._registration
            if not registration.active:
                return
            if any(
                cast(MooncakeMemoryView, t.local)._memory._registration is registration
                for t in self._cuda_stream_transfers()
            ):
                raise RuntimeError(
                    "memory is retained by CUDA stream transfers or graphs"
                )
            if any(
                work._buffers[0]._memory._registration is registration
                for work in self._pending.values()
                if not work.is_completed()
            ):
                raise RuntimeError(
                    "memory has pending transfers; wait before unregistering"
                )
            if registration.pinned:
                _pinned_registrations.append((engine, registration))
            elif engine.unregister_memory(registration.address) != 0:
                raise RuntimeError("Mooncake memory unregistration failed")
            registration.active = False
            key = next(
                k for k, value in self._registrations.items() if value is registration
            )
            del self._registrations[key]
            if not self._registrations and not self._storage_fds:
                _live_transports.discard(self)

    def unregister_storage(
        self, storage: Storage, *, timeout: float | None = None
    ) -> None:
        self._call(lambda: self._unregister_storage(storage), timeout)

    def _unregister_storage(self, storage: Storage) -> None:
        if not isinstance(storage, MooncakeStorage) or storage._transport is not self:
            raise TypeError("storage was not registered by this transport")
        registration = storage._registration
        if not registration.active:
            return
        if any(
            isinstance(t.remote, MooncakeStorageView)
            and t.remote._storage._registration is registration
            for t in self._cuda_stream_transfers()
        ):
            raise RuntimeError("storage is retained by CUDA stream transfers or graphs")
        if any(
            isinstance(work._buffers[1], MooncakeStorageView)
            and work._buffers[1]._storage._registration is registration
            for work in self._pending.values()
            if not work.is_completed()
        ):
            raise RuntimeError(
                "storage has pending transfers; wait before unregistering"
            )
        # Storage fds stay open until close: TENT caches file handles by
        # path, and a pinned storage may still be accessed.
        registration.active = False

    def _remote_buffer(self, registration: _Registration) -> MooncakeRemoteBuffer:
        registration.ensure_active()
        return MooncakeRemoteBuffer(
            self._endpoint,
            registration.address,
            registration.length,
            registration.device_id,
            registration.memory_type,
        )

    def _check_transfer(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
    ) -> None:
        self._call(
            lambda: self._validate_transfer(
                local_buffer, remote_buffer, mutable=mutable
            ),
            None,
        )

    def _validate_transfer(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
    ) -> None:
        expected_type = MooncakeMutableMemoryView if mutable else MooncakeMemoryView
        if not isinstance(local_buffer, expected_type) or (
            local_buffer._memory._transport is not self
        ):
            raise TypeError("local_buffer was not registered by this transport")
        if isinstance(remote_buffer, MooncakeStorageView):
            if remote_buffer._storage._transport is not self:
                raise TypeError("storage view was not registered by this transport")
            storage = remote_buffer._storage._registration
            storage.ensure_active()
            if storage.pinned:
                raise RuntimeError(
                    "storage is pinned after a timed-out transfer; Mooncake may "
                    "still be accessing it"
                )
            if local_buffer.size() > remote_buffer.length:
                raise ValueError("local view does not fit in the storage view")
        elif isinstance(remote_buffer, MooncakeRemoteBuffer):
            if remote_buffer.memory_type not in ("DRAM", "VRAM"):
                raise ValueError(
                    f"unsupported remote memory type {remote_buffer.memory_type!r}"
                )
            if remote_buffer.endpoint not in self._peers:
                raise ValueError("remote buffer does not belong to a connected peer")
            if local_buffer.size() > remote_buffer.length:
                raise ValueError("local view does not fit in the remote buffer")
        else:
            raise TypeError("remote_buffer was not registered by a Mooncake transport")
        registration = local_buffer._memory._registration
        registration.ensure_active()
        if registration.pinned:
            raise RuntimeError(
                "memory is pinned after a timed-out transfer; Mooncake may still "
                "be accessing it"
            )
        if registration.tensor.data_ptr() != registration.address or (
            registration.tensor.numel() * registration.tensor.element_size()
            != registration.length
        ):
            raise RuntimeError(
                "registered tensor was resized or its storage was replaced"
            )

    def _submit(
        self,
        opcode: str,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        timeout: float,
        notification: bytes | None,
    ) -> _MooncakeWork:
        engine = self._ensure_open()
        self._validate_transfer(local_buffer, remote_buffer, mutable=mutable)
        local_buffer = cast(MooncakeMemoryView, local_buffer)
        remote_buffer = cast(MooncakeRemoteBuffer | MooncakeStorageView, remote_buffer)
        storage = (
            remote_buffer._storage._registration
            if isinstance(remote_buffer, MooncakeStorageView)
            else None
        )
        notify = None
        if notification is not None:
            if storage is not None:
                raise ValueError("storage transfers cannot carry notifications")
            self._check_notification(notification)
            if local_buffer.size() == 0:
                raise ValueError("zero-byte transfers cannot carry notifications")
            notify = self._notify_message(notification)
        if isinstance(remote_buffer, MooncakeStorageView):
            target = f"file://{remote_buffer._storage._registration.path}"
            remote_addr = remote_buffer._offset
        else:
            target = remote_buffer.endpoint
            remote_addr = remote_buffer.address
        registration = local_buffer._memory._registration
        size = local_buffer.size()
        if size == 0:
            return _MooncakeWork(self, local_buffer, remote_buffer, None, timeout)
        operation = (
            self._backend.TransferOpcode.Read
            if opcode == "READ"
            else self._backend.TransferOpcode.Write
        )
        batch_id = engine.batch_transfer_async(
            target,
            [registration.address + local_buffer._offset],
            [remote_addr],
            [size],
            operation,
        )
        if batch_id == 0:
            raise RuntimeError("Mooncake transfer submission failed")
        transfer: _ThreadFuture[None] = _ThreadFuture()
        future = (
            transfer
            if notification is None
            else self._then_notify(
                transfer,
                engine,
                cast(MooncakeRemoteBuffer, remote_buffer).endpoint,
                notify,
            )
        )
        work = _MooncakeWork(self, local_buffer, remote_buffer, future, timeout)
        self._pending[id(work)] = work
        # Prune on completion so a settled (including failed) transfer is not
        # revisited by close(); fires on the poller thread.
        future.add_done_callback(lambda _: self._prune(id(work)))
        _live_transports.add(self)
        with self._poll_cv:
            self._batches[batch_id] = (transfer, registration, storage)
            if self._poller is None:
                self._poller = Thread(target=self._poll, name="mooncake", daemon=True)
                self._poller.start()
            self._poll_cv.notify()
        return work

    def _poll(self) -> None:
        engine = self._engine
        delay = 0.0
        while True:
            with self._poll_cv:
                if delay:
                    self._poll_cv.wait(delay)
                while not self._batches and not self._poller_stopped:
                    self._poll_cv.wait()
                    delay = 0.0
                if self._poller_stopped:
                    return
                batches = list(self._batches.items())
            settled = []
            for batch_id, (future, registration, storage) in batches:
                # Every non-zero status is final: Mooncake frees the batch, so it
                # must not be polled again. 1 and -1 mean every slice of the one
                # request has completed or failed. -2 (TIMEOUT, with
                # MC_SLICE_TIMEOUT) or an unknown status may leave slices in
                # flight, so the local memory stays pinned.
                status = engine.transfer_check_status(batch_id)
                if status != 0:
                    settled.append((batch_id, future, registration, storage, status))
            with self._poll_cv:
                for batch_id, future, *_ in settled:
                    # A batch id is a BatchDesc address that Mooncake freed in
                    # the status check, so a concurrent submit may reuse it.
                    entry = self._batches.get(batch_id)
                    if entry is not None and entry[0] is future:
                        del self._batches[batch_id]
            for _, future, registration, storage, status in settled:
                if status == 1:
                    future.set_result(None)
                    continue
                message = "Mooncake transfer failed"
                if status != -1:
                    registration.pinned = True
                    message += (
                        f" with status {status}; it may still be running, so its "
                        "local memory stays pinned"
                    )
                    if storage is not None:
                        storage.pinned = True
                        message += " and its storage rejects further transfers"
                future.set_exception(RuntimeError(message))
            delay = 0.0 if settled else min(max(delay * 2, 1e-6), 1e-3)

    def _prune(self, key: int) -> None:
        with self._operation_lock:
            self._pending.pop(key, None)

    def _start(
        self,
        opcode: str,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        async_op: bool,
        timeout: float | None,
        notification: bytes | None,
    ) -> int | Work:
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        with self._locked(timeout):
            work = self._submit(
                opcode,
                local_buffer,
                remote_buffer,
                mutable=mutable,
                timeout=timeout,
                notification=notification,
            )
        if async_op:
            return work
        work._timeout = max(0.0, deadline - time.monotonic())
        work.wait()
        return 0

    def write(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        async_op: bool = False,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> int | Work:
        return self._start(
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
        return self._start(
            "READ",
            local_buffer,
            remote_buffer,
            mutable=True,
            async_op=async_op,
            timeout=timeout,
            notification=notification,
        )

    async def _transfer_async(
        self,
        opcode: str,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        timeout: float | None,
        notification: bytes | None,
    ) -> None:
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        # Offload the lock-guarded submit to a thread so a contended lock never
        # blocks the event loop; the poller settles the Work.
        work = await asyncio.to_thread(
            self._run_locked,
            lambda: self._submit(
                opcode,
                local_buffer,
                remote_buffer,
                mutable=mutable,
                timeout=timeout,
                notification=notification,
            ),
            max(0.0, deadline - time.monotonic()),
        )
        try:
            await wait_all([work], timeout=max(0.0, deadline - time.monotonic()))
        finally:
            # Mirror the sync wait() prune: a settled transfer (success or
            # failure) is observed here, so drop it before returning. A timed-out
            # or cancelled transfer is still running and stays pending.
            if work.is_completed():
                await asyncio.to_thread(self._prune, id(work))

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
        with self._notify_cv:
            self._notify_cv.notify_all()
        with self._locked(timeout):
            return [*self._pending.values(), *self._sends]

    def close(self, *, timeout: float | None = None) -> None:
        if self._closed:
            return
        self._close_cuda_streams()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        pending = self._begin_close(timeout)
        error: BaseException | None = None
        for work in pending:
            try:
                work.wait(
                    timedelta(seconds=max(0.0, deadline - time.monotonic()))
                    or timedelta(microseconds=1)
                )
            except BaseException as failure:
                if not work.is_completed():
                    raise
                if error is None:
                    error = failure
        with self._locked(max(0.0, deadline - time.monotonic())):
            self._release_resources()
        if error is not None:
            raise error

    async def close_async(self, *, timeout: float | None = None) -> None:
        """Await outstanding DMA before synchronous native resource cleanup.

        Cancellation/timeout retains resources and rejects new submissions.
        Retry close after pending work completes. Native cleanup is not
        interruptible, peer access must already have been stopped externally.
        """
        if self._closed:
            return
        self._close_cuda_streams()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        self._closing = True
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
        await asyncio.to_thread(
            self._run_locked,
            self._release_resources,
            max(0.0, deadline - time.monotonic()),
        )
        if error is not None:
            raise error

    def _release_resources(self) -> int:
        if self._closed:
            return 0
        with self._poll_cv:
            self._poller_stopped = True
            self._poll_cv.notify()
        self._notifier.shutdown(wait=False)
        engine = self._engine
        for key, registration in list(self._registrations.items()):
            if registration.pinned:
                _pinned_registrations.append((engine, registration))
            else:
                engine.unregister_memory(registration.address)
            registration.active = False
            del self._registrations[key]
        for fd, storage in self._storage_fds.items():
            storage.active = False
            if storage.pinned:
                # Mooncake may still access the file through this fd.
                _pinned_storage_fds.append((engine, fd))
                continue
            try:
                os.close(fd)
            except OSError:
                logger.warning("failed to close storage fd %d", fd, exc_info=True)
        self._storage_fds.clear()
        self._pending.clear()
        self._peers.clear()
        # Mooncake has no explicit shutdown
        self._engine = None
        self._closed = True
        _live_transports.discard(self)
        return 0
