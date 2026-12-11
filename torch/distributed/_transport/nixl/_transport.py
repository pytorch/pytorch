from __future__ import annotations

import asyncio
import itertools
import os
import time
import uuid
from collections import deque
from concurrent.futures import Future as _ThreadFuture
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta
from importlib import import_module
from threading import Condition, current_thread, Lock, RLock, Thread
from typing import Any, cast, Literal, TYPE_CHECKING

import torch

from .._api import (
    _remaining,
    MemoryView,
    MutableMemoryView,
    Notification,
    PeerId,
    RemoteBuffer,
    StorageType,
    StorageView,
    Transport,
    Work,
)
from .._work import _FutureWork, _validate_timeout, wait_all
from ._memory import (
    _Registration,
    _StorageRegistration,
    NIXLMemory,
    NIXLMemoryView,
    NIXLMutableMemoryView,
    NIXLRemoteBuffer,
    NIXLStorage,
    NIXLStorageView,
)
from ._work import _live_transports, _NIXLWork


if TYPE_CHECKING:
    from .._api import Memory, Storage


# Fits every NIXL network plugin: GPUNetIO caps a notification, including the
# sender's name, at 8 KiB.
_MAX_NOTIFICATION_SIZE = 4 << 10

# Storage memory types and the NIXL segment type plugins advertise for each.
_STORAGE_TYPES = {"FILE": "FILE_SEG", "OBJ": "OBJ_SEG", "BLOCK": "BLK_SEG"}


def _supported(device: torch.device) -> bool:
    # CPU, or this process's accelerator.
    if device.type == "cpu":
        return True
    accelerator = torch.accelerator.current_accelerator()
    return accelerator is not None and device.type == accelerator.type


def _load_backend() -> Any:
    try:
        return import_module("nixl")
    except (ImportError, OSError) as error:
        raise RuntimeError("NIXL transport requires the nixl package") from error


def _agent_name(name: str | bytes) -> str:
    return name.decode() if isinstance(name, bytes) else name


_Pair = tuple[NIXLMemoryView, NIXLRemoteBuffer | NIXLStorageView]


class NIXLTransport(Transport):
    """One-sided tensor transport backed by a NIXL plugin.

    Backend options accepted by :func:`new_transport` include ``plugin="UCX"``,
    ``agent_name=None``, ``num_threads=0``, ``capture_telemetry=False``,
    ``backend_options=None``, and ``timeout=30.0``.
    ``backend_options`` maps plugin parameter names to strings and is forwarded
    to NIXL's ``create_backend``. NIXL is an optional dependency, imported only
    when selected. Transfers require registered views; raw tensors are rejected
    rather than allocated or registered implicitly.

    Storage plugins such as ``POSIX``, ``GDS``, ``GDS_MT``, and ``OBJ`` move
    registered tensors to and from files or objects registered with
    :meth:`register_storage`.

    Notifications use the plugin's NIXL support; NIXL rejects them on plugins
    without it, such as storage plugins. Peer ids are agent names. A plugin may
    send a transfer's notification only when the initiator checks the transfer,
    as UCX does through NIXL 1.5.2 (ai-dynamo/nixl#2439), and NIXL cannot signal
    arriving notifications, so a thread polls transfers that carry a
    notification, and ``wait_notifications`` polls for incoming ones with
    backoff.

    Tensors must be on CPU or the current accelerator; which accelerators work
    depends on the NIXL build.

    ``write_batch`` and ``read_batch`` issue one NIXL request per remote agent
    and pair of memory types, and load each remote registration's metadata once
    per batch.
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        *,
        plugin: str = "UCX",
        agent_name: str | None = None,
        num_threads: int = 0,
        capture_telemetry: bool = False,
        backend_options: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(device)
        if self.device is not None and not _supported(self.device):
            raise ValueError("NIXL transport requires a CPU or accelerator device")
        if not plugin:
            raise ValueError("plugin cannot be empty")
        if num_threads < 0:
            raise ValueError("num_threads must be nonnegative")
        _validate_timeout(timeout)
        if backend_options and num_threads:
            raise ValueError(
                "set plugin thread parameters in backend_options, not num_threads"
            )
        if backend_options is not None and not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in backend_options.items()
        ):
            raise TypeError("backend_options must map strings to strings")
        backend = _load_backend()
        self._plugin = plugin.upper()
        config = backend.nixl_agent_config(
            backends=[] if backend_options else [self._plugin],
            num_threads=num_threads,
            # Passive endpoints have no Work to poll, so the backend needs
            # background progress to complete peers' one-sided transfers.
            enable_prog_thread=True,
            capture_telemetry=capture_telemetry,
        )
        self._agent = backend.nixl_agent(
            agent_name or f"torch-{uuid.uuid4().hex}", config
        )
        if backend_options:
            self._agent.create_backend(self._plugin, dict(backend_options))
        if self._plugin not in self._agent.backends:
            raise RuntimeError(f"NIXL plugin {self._plugin!r} is unavailable")
        self._timeout = timeout
        self._default_timeout = timeout
        self._peers: set[str] = set()
        self._remote_agents: set[str] = set()
        self._registrations: dict[tuple[int, int, str], _Registration] = {}
        self._storage: dict[tuple[str, int], _StorageRegistration] = {}
        # NIXL identifies objects by device id; keys are passed alongside.
        self._storage_ids = itertools.count()
        self._transfers: dict[int, Any] = {}
        self._pending: dict[int, _NIXLWork] = {}
        self._operation_lock = RLock()
        self._name: str = self._agent.name
        # Native polling is serialized by _operation_lock. Staged batches may
        # also be claimed by an async caller without taking that lock.
        self._progress_cv = Condition(self._operation_lock)
        self._progress_thread: Thread | None = None
        self._notifying: set[_NIXLWork] = set()
        self._received: deque[list[Notification] | Exception] = deque()
        self._async_poll_requested = False
        self._async_waiter_slot = Lock()
        self._async_waiter: asyncio.Future[None] | None = None
        # Whether a wait_notifications caller is polling NIXL for the others.
        self._draining = False
        # Lifecycle: open -> closing -> closed. Closing rejects new operations and
        # is terminal; a failed or timed-out close retains unreleased resources
        # and retrying close only finishes cleanup. Failed transfer-handle or
        # peer-metadata cleanup also starts closing. Registrations are released
        # only by unregister or close, independent of Work completion.
        self._closed = False
        self._closing = False

    @staticmethod
    def supported() -> bool:
        try:
            backend = _load_backend()
            return all(
                hasattr(backend, name) for name in ("nixl_agent", "nixl_agent_config")
            )
        except Exception:
            return False

    def _ensure_open(self) -> Any:
        if self._closed or self._closing:
            raise RuntimeError("transport is closed")
        return self._agent

    @contextmanager
    def _locked(self, timeout: float | None):
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        if not self._operation_lock.acquire(timeout=timeout):
            raise TimeoutError("transport lock wait timed out")
        try:
            yield
        finally:
            self._release_operation_lock()

    @asynccontextmanager
    async def _locked_async(self, deadline: float):
        while not self._operation_lock.acquire(blocking=False):
            if time.monotonic() >= deadline:
                raise TimeoutError("transport lock wait timed out")
            await asyncio.sleep(0)
        try:
            yield
        finally:
            self._release_operation_lock()

    def _release_operation_lock(self) -> None:
        try:
            if self._async_poll_requested:
                self._stage_notifications()
        finally:
            self._operation_lock.release()

    def _call(self, operation: Any, timeout: float | None) -> Any:
        # NIXL metadata/registration APIs are synchronous. The deadline bounds
        # lock acquisition, not execution inside the native library.
        with self._locked(timeout):
            self._ensure_open()
            return operation()

    def bind(self, *, timeout: float | None = None) -> bytes:
        return self._call(lambda: self._ensure_open().get_agent_metadata(), timeout)

    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        return self._call(lambda: self._connect(peer_url), timeout)

    def _connect(self, peer_url: bytes) -> int:
        name = _agent_name(self._ensure_open().add_remote_agent(peer_url))
        self._peers.add(name)
        self._remote_agents.add(name)
        return 0

    def connected(self) -> bool:
        return bool(self._peers) and not self._closed and not self._closing

    @property
    def peer_id(self) -> PeerId:
        return self._name

    def max_notification_size(self) -> int:
        return _MAX_NOTIFICATION_SIZE

    def send_notification(
        self, peer: PeerId, payload: bytes, *, timeout: float | None = None
    ) -> Work:
        self._check_notification(payload)

        def send() -> _FutureWork:
            if peer not in self._peers:
                raise ValueError("peer is not connected")
            # No backend argument: NIXL's send_notif fails with one
            # (ai-dynamo/nixl#2484), and this agent has only the one backend.
            self._agent.send_notif(peer, payload)
            future: _ThreadFuture[None] = _ThreadFuture()
            future.set_result(None)
            return _FutureWork(future, None)

        return self._call(send, timeout)

    def wait_notifications(self, *, timeout: float | None = None) -> list[Notification]:
        """See ``Transport.wait_notifications``.

        This takes the transport lock, which serializes NIXL calls, and
        waits up to the transport's default timeout for it whatever ``timeout``
        is, even ``timeout=0``, raising ``TimeoutError`` if it stays busy.
        A previously staged batch is returned before polling the agent again.
        """
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        with self._locked(None):
            while True:
                self._ensure_open()
                if not self._received:
                    self._drain_notifications()
                remaining = deadline - time.monotonic()
                received = self._take_notifications()
                if received or remaining <= 0:
                    return received
                if self._draining:
                    # One waiter polls at a time, so waiters do not compete with
                    # transfers for _operation_lock; it wakes the rest on return.
                    self._progress_cv.wait(remaining)
                    continue
                self._draining = True
                try:
                    delay = 1e-6
                    while not self._received:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        # Releases _operation_lock while backing off.
                        self._progress_cv.wait(min(delay, remaining))
                        delay = min(delay * 2, 1e-3)
                        self._ensure_open()
                        if not self._received:
                            self._drain_notifications()
                finally:
                    self._draining = False
                    self._progress_cv.notify_all()

    def _take_notifications(self) -> list[Notification]:
        try:
            batch = self._received.popleft()
        except IndexError:
            return []
        if isinstance(batch, Exception):
            raise batch
        return batch

    async def wait_notifications_async(
        self, *, timeout: float | None = None
    ) -> list[Notification]:
        """Yield while the native operation lock is busy.

        With timeout=0, return a staged batch or poll once if the lock is free.
        Cancellation leaves unclaimed batches available to another receiver.
        """
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        delay = 1e-6
        while True:
            received = self._poll_notifications(request_stage=timeout != 0)
            remaining = deadline - loop.time()
            if received or remaining <= 0:
                return received
            await self._sleep_notification_poll(min(delay, remaining))
            delay = min(delay * 2, 1e-3)

    def _poll_notifications(self, *, request_stage: bool) -> list[Notification]:
        self._ensure_open()
        if self._received:
            return self._take_notifications()
        if self._operation_lock.acquire(blocking=False):
            try:
                self._async_poll_requested = False
                self._ensure_open()
                self._drain_notifications()
            finally:
                self._operation_lock.release()
        elif request_stage:
            # Ask the current native operation to stage one batch on release.
            # A timer retries if the owner missed the request or only held the
            # lock for progress bookkeeping.
            self._async_poll_requested = True
        return self._take_notifications()

    async def _sleep_notification_poll(self, delay: float) -> None:
        if self._received:
            return
        # One sleeper per endpoint (across event loops) gets the early wakeup.
        if not self._async_poll_requested or not self._async_waiter_slot.acquire(False):
            await asyncio.sleep(delay)
            return
        try:
            loop = asyncio.get_running_loop()
            waiter = loop.create_future()
            self._async_waiter = waiter
            if not self._received:
                timer = loop.call_later(delay, self._wake_notification_waiter, waiter)
                try:
                    await waiter
                finally:
                    timer.cancel()
        finally:
            self._async_waiter = None
            self._async_waiter_slot.release()

    @staticmethod
    def _wake_notification_waiter(waiter: asyncio.Future[None]) -> None:
        if not waiter.done():
            waiter.set_result(None)

    def _stage_notifications(self) -> None:
        self._async_poll_requested = False
        if not self._closed and not self._closing:
            try:
                self._drain_notifications()
            except Exception as error:
                self._received.append(error)
            waiter = self._async_waiter
            if self._received and waiter is not None:
                try:
                    waiter.get_loop().call_soon_threadsafe(
                        self._wake_notification_waiter, waiter
                    )
                except RuntimeError:
                    pass  # Its event loop closed before the wakeup.

    def _drain_notifications(self) -> None:
        # Caller holds _operation_lock. Consumers can claim a staged batch
        # without that lock; deque's append and popleft are thread-safe.
        notifications = self._agent.get_new_notifs(backends=[self._plugin])
        if notifications:
            batch = []
            for name, messages in notifications.items():
                peer = _agent_name(name)
                batch.extend(Notification(peer, message) for message in messages)
            if batch:
                self._received.append(batch)

    def _start_progress(self) -> None:
        # Caller holds _operation_lock.
        if self._progress_thread is None:
            self._progress_thread = Thread(
                target=self._progress, name="nixl-progress", daemon=True
            )
            self._progress_thread.start()

    def _progress(self) -> None:
        # Polling needs _operation_lock, which serializes agent calls, so it
        # never holds the lock across a whole sweep: _poll takes it per transfer
        # and skips a transfer while another thread holds it. User calls usually
        # wait for one native call instead of a sweep, but the lock is not fair,
        # so some still wait for a sweep, and a call with timeout=0 can miss the
        # lock. Removing the polling needs NIXL completion callbacks.
        delay = 0.0
        try:
            while True:
                with self._progress_cv:
                    if delay:
                        self._progress_cv.wait(delay)
                    if self._closed or not self._notifying:
                        self._progress_thread = None
                        return
                    notifying = list(self._notifying)
                done = [work for work in notifying if work._poll()]
                with self._operation_lock:
                    self._notifying.difference_update(done)
                # Outside the lock: completion runs Work callbacks, which may
                # call back into this transport.
                for work in done:
                    work.is_completed()
                delay = 0.0 if done else min(max(delay * 2, 1e-6), 1e-3)
        finally:
            with self._operation_lock:
                if self._progress_thread is current_thread():
                    self._progress_thread = None

    def register_memory(
        self, tensor: torch.Tensor, *, timeout: float | None = None
    ) -> NIXLMemory:
        return self._call(lambda: self._register_memory(tensor), timeout)

    def _register_memory(self, tensor: torch.Tensor) -> NIXLMemory:
        agent = self._ensure_open()
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("tensor must be a torch.Tensor")
        if not tensor.is_contiguous():
            raise ValueError("NIXL transport requires a contiguous tensor")
        if tensor.numel() == 0:
            raise ValueError("cannot register an empty tensor")
        self._check_device(tensor.device)
        if not _supported(tensor.device):
            raise ValueError("NIXL transport requires CPU or accelerator tensors")
        length = tensor.numel() * tensor.element_size()
        key = tensor.data_ptr(), length, str(tensor.device)
        if registration := self._registrations.get(key):
            return NIXLMemory(self, registration)
        descs = agent.register_memory(tensor, backends=[self._plugin])
        registration = _Registration(
            tensor,
            tensor.untyped_storage(),
            descs,
            tensor.data_ptr(),
            length,
            max(tensor.get_device(), 0),
            "DRAM" if tensor.device.type == "cpu" else "VRAM",
        )
        self._registrations[key] = registration
        _live_transports.add(self)
        return NIXLMemory(self, registration)

    def register_storage(
        self,
        memory_type: StorageType,
        location: int | str | os.PathLike[str],
        length: int,
        *,
        timeout: float | None = None,
    ) -> NIXLStorage:
        """Register storage with the plugin for local reads and writes.

        ``"FILE"`` takes a path, opened read-write until unregistration, or an
        open file descriptor, duplicated until unregistration; ``"OBJ"`` takes
        the object key; ``"BLOCK"`` takes the plugin's block device id. Object
        plugins reject writes at nonzero offsets. See
        :meth:`Transport.register_storage`.
        """
        return self._call(
            lambda: self._register_storage(memory_type, location, length), timeout
        )

    def _register_storage(
        self,
        memory_type: StorageType,
        location: int | str | os.PathLike[str],
        length: int,
    ) -> NIXLStorage:
        agent = self._ensure_open()
        if memory_type not in _STORAGE_TYPES:
            raise ValueError(f"memory_type must be one of {tuple(_STORAGE_TYPES)}")
        if _STORAGE_TYPES[memory_type] not in agent.get_backend_mem_types(self._plugin):
            raise NotImplementedError(f"{self._plugin} does not support {memory_type}")
        if type(length) is not int:
            raise TypeError("length must be an int")
        if length <= 0:
            raise ValueError("cannot register empty storage")
        key = ""
        owned_fd = None
        if memory_type == "OBJ":
            if not isinstance(location, str):
                raise TypeError("OBJ storage requires an object key")
            if not location:
                raise ValueError("OBJ storage key cannot be empty")
            key, device_id = location, next(self._storage_ids)
        elif type(location) is int:
            if location < 0:
                raise ValueError("location must be non-negative")
            device_id = location
            if memory_type == "FILE":
                # Own a duplicate so closing the caller's fd cannot retarget it.
                owned_fd = device_id = os.dup(location)
        elif memory_type == "FILE" and isinstance(location, (str, os.PathLike)):
            path = os.fspath(location)
            if not isinstance(path, str):
                raise TypeError(f"{memory_type} storage location has the wrong type")
            if not path:
                raise ValueError("FILE storage path cannot be empty")
            owned_fd = device_id = os.open(
                path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            )
        else:
            raise TypeError(f"{memory_type} storage location has the wrong type")
        try:
            if (memory_type, device_id) in self._storage:
                raise ValueError(f"{memory_type} {device_id} is already registered")
            descs = agent.register_memory(
                [(0, length, device_id, key)], memory_type, backends=[self._plugin]
            )
        except BaseException:
            if owned_fd is not None:
                os.close(owned_fd)
            raise
        registration = _StorageRegistration(
            descs, memory_type, device_id, length, owned_fd
        )
        self._storage[memory_type, device_id] = registration
        _live_transports.add(self)
        return NIXLStorage(self, registration)

    def unregister_storage(
        self, storage: Storage, *, timeout: float | None = None
    ) -> None:
        self._call(lambda: self._unregister_storage(storage), timeout)

    def _unregister_storage(self, storage: Storage) -> None:
        if not isinstance(storage, NIXLStorage) or storage._transport is not self:
            raise TypeError("storage was not registered by this transport")
        registration = storage._registration
        if not registration.active:
            return
        if any(
            isinstance(t.remote, NIXLStorageView)
            and t.remote._storage._registration is registration
            for t in self._cuda_stream_transfers()
        ):
            raise RuntimeError("storage is retained by CUDA stream transfers or graphs")
        if any(
            storage_reg is registration
            for work in self._pending.values()
            for storage_reg in work._storages
        ):
            raise RuntimeError(
                "storage has pending transfers; wait before unregistering"
            )
        self._agent.deregister_memory(registration.descs, backends=[self._plugin])
        del self._storage[registration.memory_type, registration.device_id]
        registration.release()
        if not self._registrations and not self._storage and not self._transfers:
            _live_transports.discard(self)

    def unregister_memory(
        self, memory: Memory, *, timeout: float | None = None
    ) -> None:
        with self._locked(timeout):
            agent = self._ensure_open()
            if not isinstance(memory, NIXLMemory) or memory._transport is not self:
                raise TypeError("memory was not registered by this transport")
            registration = memory._registration
            if not registration.active:
                return
            if any(
                cast(NIXLMemoryView, t.local)._memory._registration is registration
                for t in self._cuda_stream_transfers()
            ):
                raise RuntimeError(
                    "memory is retained by CUDA stream transfers or graphs"
                )
            if any(
                view._memory._registration is registration
                for work in self._pending.values()
                for view in work._views
            ):
                raise RuntimeError(
                    "memory has pending transfers; wait before unregistering"
                )
            agent.deregister_memory(registration.descs, backends=[self._plugin])
            registration.active = False
            key = next(
                k for k, value in self._registrations.items() if value is registration
            )
            del self._registrations[key]
            if not self._registrations and not self._storage and not self._transfers:
                _live_transports.discard(self)

    def _remote_buffer(self, registration: _Registration) -> NIXLRemoteBuffer:
        registration.ensure_active()
        metadata = self._ensure_open().get_partial_agent_metadata(
            registration.descs,
            inc_conn_info=True,
            backends=[self._plugin],
        )
        return NIXLRemoteBuffer(
            self._agent.name,
            registration.address,
            registration.length,
            registration.device_id,
            registration.memory_type,
            metadata,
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
        expected_type = NIXLMutableMemoryView if mutable else NIXLMemoryView
        if not isinstance(local_buffer, expected_type) or (
            local_buffer._memory._transport is not self
        ):
            raise TypeError("local_buffer was not registered by this transport")
        if isinstance(remote_buffer, NIXLStorageView):
            if remote_buffer._storage._transport is not self:
                raise TypeError("storage view was not registered by this transport")
            remote_buffer._storage._registration.ensure_active()
            if local_buffer.size() > remote_buffer.length:
                raise ValueError("local view does not fit in the storage view")
        elif isinstance(remote_buffer, NIXLRemoteBuffer):
            if remote_buffer.memory_type not in ("DRAM", "VRAM"):
                raise ValueError(
                    f"unsupported remote memory type {remote_buffer.memory_type!r}"
                )
            if remote_buffer.agent_name not in self._peers:
                raise ValueError("remote buffer does not belong to a connected peer")
            if local_buffer.size() > remote_buffer.length:
                raise ValueError("local view does not fit in the remote buffer")
        else:
            raise TypeError("remote_buffer was not registered by a NIXL transport")
        registration = local_buffer._memory._registration
        registration.ensure_active()
        if registration.tensor.data_ptr() != registration.address or (
            registration.tensor.numel() * registration.tensor.element_size()
            != registration.length
        ):
            raise RuntimeError(
                "registered tensor was resized or its storage was replaced"
            )

    def _submit(
        self,
        operation: str,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        timeout: float,
        notification: bytes | None,
    ) -> _NIXLWork:
        agent = self._ensure_open()
        self._validate_transfer(local_buffer, remote_buffer, mutable=mutable)
        local_buffer = cast(NIXLMemoryView, local_buffer)
        remote_buffer = cast(NIXLRemoteBuffer | NIXLStorageView, remote_buffer)
        is_storage = isinstance(remote_buffer, NIXLStorageView)
        if notification is not None:
            if is_storage:
                raise ValueError("storage transfers cannot carry notifications")
            self._check_notification(notification)
            if local_buffer.size() == 0:
                raise ValueError("zero-byte transfers cannot carry notifications")
        if local_buffer.size() == 0:
            work = _NIXLWork(self, [local_buffer], timeout)
            work._done = True
            return work
        if not isinstance(remote_buffer, NIXLStorageView):
            self._load_remote_agent(agent, remote_buffer)
        work = self._prepare(agent, operation, [(local_buffer, remote_buffer)], timeout)
        self._post(agent, work, notification)
        return work

    def _load_remote_agent(self, agent: Any, remote_buffer: NIXLRemoteBuffer) -> None:
        loaded_name = _agent_name(agent.add_remote_agent(remote_buffer.metadata))
        if loaded_name != remote_buffer.agent_name:
            # Keep agents loaded by other peers; they may have transfers in flight.
            if loaded_name not in self._remote_agents:
                self._remote_agents.add(loaded_name)
                try:
                    agent.remove_remote_agent(loaded_name)
                except Exception:
                    # Preserve the agent for retryable close, including failed cleanup.
                    self._closing = True
                    _live_transports.add(self)
                    raise
                self._remote_agents.remove(loaded_name)
            raise ValueError("remote buffer metadata names a different agent")

    def _prepare(
        self, agent: Any, operation: str, pairs: list[_Pair], timeout: float | None
    ) -> _NIXLWork:
        """Create one request; all pairs share a remote agent and memory types."""
        local_entries, remote_entries = [], []
        storages: list[_StorageRegistration] = []
        for view, remote in pairs:
            reg, size = view._memory._registration, view.size()
            local_entries.append((reg.address + view._offset, size, reg.device_id))
            if isinstance(remote, NIXLStorageView):
                storage_reg = remote._storage._registration
                remote_entries.append((remote._offset, size, storage_reg.device_id))
                storages.append(storage_reg)
            else:
                remote_entries.append((remote.address, size, remote.device_id))
        view, remote = pairs[0]
        local_type = view._memory._registration.memory_type
        remote_agent = (
            self._name if isinstance(remote, NIXLStorageView) else remote.agent_name
        )
        local_descs = agent.get_xfer_descs(local_entries, mem_type=local_type)
        remote_descs = agent.get_xfer_descs(remote_entries, mem_type=remote.memory_type)
        work = _NIXLWork(self, [view for view, _ in pairs], timeout, storages)
        # A request handle belongs to exactly one live Work. Reusing a handle
        # while its previous transfer is pending corrupts native request state.
        work._handle = agent.initialize_xfer(
            operation,
            local_descs,
            remote_descs,
            remote_agent,
            backends=[self._plugin],
        )
        work._descriptors = (local_descs, remote_descs)
        return work

    def _post(self, agent: Any, work: _NIXLWork, notification: bytes | None) -> None:
        self._transfers[id(work)] = work._handle
        self._pending[id(work)] = work
        _live_transports.add(self)
        try:
            work._state = agent.transfer(work._handle, notif_msg=notification or b"")
        except BaseException as error:
            # Dispatch may have started DMA before raising. Keep polling and
            # retain buffers until a native terminal state establishes safety.
            work._error = error
        if notification is not None:
            self._notifying.add(work)
            self._start_progress()

    def _start(
        self,
        operation: str,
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
                operation,
                local_buffer,
                remote_buffer,
                mutable=mutable,
                timeout=timeout,
                notification=notification,
            )
        if async_op:
            return work
        # Native submission itself is synchronous and cannot be preempted.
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

    def _submit_batch(
        self,
        operation: Literal["WRITE", "READ"],
        transfers: list[tuple[MemoryView, RemoteBuffer | StorageView]],
        deadline: float | None,
    ) -> tuple[list[Work], Exception | None]:
        with self._locked(_remaining(deadline)):
            return self._submit_requests(operation, transfers, deadline)

    def _submit_requests(
        self,
        operation: Literal["WRITE", "READ"],
        transfers: list[tuple[MemoryView, RemoteBuffer | StorageView]],
        deadline: float | None,
    ) -> tuple[list[Work], Exception | None]:
        agent = self._ensure_open()
        mutable = operation == "READ"
        for local_buffer, remote_buffer in transfers:
            self._validate_transfer(local_buffer, remote_buffer, mutable=mutable)
        # A NIXL descriptor list has one memory type, and a request one peer.
        groups: dict[tuple[bool, str, str, str], list[_Pair]] = {}
        loaded: set[tuple[str, bytes]] = set()
        for local_buffer, remote_buffer in transfers:
            view = cast(NIXLMemoryView, local_buffer)
            remote = cast(NIXLRemoteBuffer | NIXLStorageView, remote_buffer)
            if view.size() == 0:
                continue
            local_type = view._memory._registration.memory_type
            if isinstance(remote, NIXLStorageView):
                key = (True, self._name, local_type, remote.memory_type)
            else:
                # Each remote registration carries its own partial metadata.
                if (remote.agent_name, remote.metadata) not in loaded:
                    if _remaining(deadline) == 0:
                        raise TimeoutError("transport batch timed out before dispatch")
                    self._load_remote_agent(agent, remote)
                    loaded.add((remote.agent_name, remote.metadata))
                key = (False, remote.agent_name, local_type, remote.memory_type)
            groups.setdefault(key, []).append((view, remote))
        # Requests start one at a time, without rollback: a request NIXL rejects
        # stops dispatch and is reported after the started ones finish, per the
        # backend-agnostic batch contract in Transport._transfer_batch.
        works: list[Work] = []
        for pairs in groups.values():
            try:
                remaining = _remaining(deadline)
                if remaining == 0:
                    raise TimeoutError("transport batch timed out before dispatch")
                work = self._prepare(agent, operation, pairs, remaining)
            except Exception as error:
                if not works:
                    raise
                return works, error
            self._post(agent, work, None)
            works.append(work)
            if work._error is not None:
                if isinstance(work._error, Exception):
                    return works, work._error
                raise work._error
            if work._state not in ("PROC", "DONE"):
                return works, None
        return works, None

    async def _transfer_async(
        self,
        operation: str,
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
        async with self._locked_async(deadline):
            work = self._submit(
                operation,
                local_buffer,
                remote_buffer,
                mutable=mutable,
                timeout=timeout,
                notification=notification,
            )
        await wait_all([work], timeout=max(0.0, deadline - time.monotonic()))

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

    def _begin_close(self, timeout: float) -> list[_NIXLWork]:
        self._closing = True
        with self._locked(timeout):
            self._progress_cv.notify_all()  # Fail blocked notification waits.
            return list(self._pending.values())

    def close(self, *, timeout: float | None = None) -> None:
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
        interruptible; peer access must already have been stopped externally.
        """
        self._close_cuda_streams()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        self._closing = True
        async with self._locked_async(deadline):
            self._progress_cv.notify_all()  # Fail blocked notification waits.
            pending = list(self._pending.values())
        error: BaseException | None = None
        try:
            await wait_all(pending, timeout=max(0.0, deadline - time.monotonic()))
        except BaseException as failure:
            if isinstance(failure, asyncio.CancelledError) or any(
                not w.is_completed() for w in pending
            ):
                raise
            error = failure
        async with self._locked_async(deadline):
            self._release_resources()
        if error is not None:
            raise error

    def _release_resources(self) -> int:
        if self._closed:
            return 0
        agent = self._agent
        for key, handle in list(self._transfers.items()):
            agent.release_xfer_handle(handle)
            del self._transfers[key]
        for key, registration in list(self._registrations.items()):
            agent.deregister_memory(registration.descs, backends=[self._plugin])
            registration.active = False
            del self._registrations[key]
        for key, storage in list(self._storage.items()):
            agent.deregister_memory(storage.descs, backends=[self._plugin])
            del self._storage[key]
            storage.release()
        for name in list(self._remote_agents):
            agent.remove_remote_agent(name)
            self._remote_agents.remove(name)
        self._peers.clear()
        self._notifying.clear()
        # A queued polling exception can keep the agent alive via its traceback.
        self._received.clear()
        self._agent = None
        self._closed = True
        _live_transports.discard(self)
        return 0
