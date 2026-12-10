from __future__ import annotations

import contextlib
import itertools
import threading
import time
import weakref
from concurrent.futures import Future as _ThreadFuture
from dataclasses import dataclass, replace
from typing import Any, cast, Literal, Self, TYPE_CHECKING

import torch

from .._api import (
    _slice_range,
    _subrange,
    MemoryView,
    MutableMemoryView,
    Notification,
    PeerId,
    RemoteBuffer,
    StorageView,
    Transport,
)
from .._serialization import _WireDescriptor
from .._work import _FutureWork, _validate_timeout


if TYPE_CHECKING:
    import builtins

    from torch.distributed import Work


_URL_PREFIX = "fake://"
_DEFAULT_MAX_NOTIFICATION_SIZE = 4 << 10

_endpoints_lock = threading.Lock()
_endpoints: weakref.WeakValueDictionary[str, FakeTransport] = (
    weakref.WeakValueDictionary()
)
_next_id = itertools.count()


def _as_uint8_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """Return a flat ``uint8`` view aliasing ``tensor``'s storage bytes (e.g. ``float32[4]`` -> ``uint8[16]``)."""
    offset_bytes = int(tensor.storage_offset()) * tensor.element_size()
    nbytes = tensor.numel() * tensor.element_size()
    storage = tensor.untyped_storage()
    if offset_bytes + nbytes > storage.nbytes():
        raise ValueError(
            f"FakeTransport does not support sub-byte packed dtype {tensor.dtype}"
        )
    with torch.inference_mode(False):
        return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
            storage, offset_bytes, (nbytes,), (1,)
        )


def _completed_work(
    timeout: float | None, error: BaseException | None = None
) -> _FutureWork:
    """Return an already-settled ``Work`` handle (resolved, or failed with ``error``)."""
    future: _ThreadFuture[None] = _ThreadFuture()
    if error is None:
        future.set_result(None)
    else:
        future.set_exception(error)
    return _FutureWork(future, timeout)


@dataclass(frozen=True)
class FakeRemoteBuffer(_WireDescriptor):
    """Serializable descriptor for memory registered on a ``FakeTransport`` peer."""

    _backend = "fake"
    _fields = {
        "peer": str,
        "registration_id": int,
        "offset": int,
        "length": int,
    }

    peer: str
    registration_id: int
    offset: int
    length: int

    @property
    def peer_id(self) -> PeerId:
        """Owning peer ID (e.g. ``"fake-0"``)."""
        return self.peer

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        """Return a sub-buffer descriptor at a byte offset/length (e.g. ``buf.slice(4, 8)`` -> 8-byte descriptor)."""
        rel_offset, length = _subrange(self.length, offset, length, "remote buffer")
        return replace(self, offset=self.offset + rel_offset, length=length)

    def __getitem__(self, key: builtins.slice) -> Self:
        """Slice by byte range (e.g. ``buf[4:12]`` -> 8-byte descriptor)."""
        return self.slice(*_slice_range(self.length, key))


@dataclass
class _Registration:
    reg_id: int
    key: tuple[int, int, str]
    tensor: torch.Tensor
    byte_view: torch.Tensor
    length: int
    active: bool = True

    def ensure_active(self) -> None:
        if not self.active:
            raise RuntimeError("memory has been unregistered")


class FakeMemoryView:
    """Read-only byte range in ``FakeTransport``-registered memory."""

    def __init__(self, memory: FakeMemory, offset: int, length: int) -> None:
        self._memory = memory
        self._offset = offset
        self._length = length

    def size(self) -> int:
        """Length in bytes (e.g. ``16`` for 4 ``float32`` elements)."""
        return self._length

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        """Return a sub-view at a byte offset/length (e.g. ``view.slice(4, 8)`` -> 8-byte view)."""
        self._memory._registration.ensure_active()
        rel_offset, length = _subrange(self._length, offset, length, "view")
        return type(self)(self._memory, self._offset + rel_offset, length)

    def __getitem__(self, key: builtins.slice) -> Self:
        """Slice by byte range (e.g. ``view[4:12]`` -> 8-byte view)."""
        return self.slice(*_slice_range(self._length, key))


class FakeMutableMemoryView(FakeMemoryView):
    """Writable byte range in ``FakeTransport``-registered memory."""

    writable: Literal[True] = True


class FakeMemory:
    """Handle to a tensor registered with a ``FakeTransport``."""

    def __init__(self, transport: FakeTransport, registration: _Registration) -> None:
        self._transport = transport
        self._registration = registration

    def _range(self, offset: int | None, length: int | None) -> tuple[int, int]:
        self._registration.ensure_active()
        return _subrange(self._registration.length, offset, length)

    def to_view(
        self, offset: int | None = None, length: int | None = None
    ) -> FakeMemoryView:
        """Create a read-only view (e.g. ``mem.to_view(0, 8)`` -> 8-byte ``FakeMemoryView``)."""
        return FakeMemoryView(self, *self._range(offset, length))

    def to_mutable_view(
        self, offset: int | None = None, length: int | None = None
    ) -> FakeMutableMemoryView:
        """Create a writable view for ``read()`` (e.g. ``mem.to_mutable_view()`` -> ``FakeMutableMemoryView``)."""
        return FakeMutableMemoryView(self, *self._range(offset, length))

    def to_remote_buffer(self, *, timeout: float | None = None) -> FakeRemoteBuffer:
        """Export a serializable remote descriptor (e.g. ``mem.to_remote_buffer().serialize()`` -> JSON bytes)."""
        _validate_timeout(timeout)
        self._transport._ensure_open()
        self._registration.ensure_active()
        return FakeRemoteBuffer(
            peer=self._transport.peer_id,
            registration_id=self._registration.reg_id,
            offset=0,
            length=self._registration.length,
        )


class FakeTransport(Transport):
    """In-process fake transport for testing without native RDMA backends.

    Endpoints in the same process discover each other via :meth:`bind` URLs and
    perform synchronous in-memory byte copies between registered tensors.
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        *,
        peer_id: str | None = None,
        max_notification_size: int = _DEFAULT_MAX_NOTIFICATION_SIZE,
        timeout: float | None = None,
    ) -> None:
        super().__init__(device)
        _validate_timeout(timeout)
        if type(max_notification_size) is not int or max_notification_size < 0:
            raise ValueError("max_notification_size must be a nonnegative integer")
        if peer_id is not None and (type(peer_id) is not str or not peer_id):
            raise ValueError("peer_id must be a nonempty string")
        self._default_timeout = timeout
        self._max_notification_size = max_notification_size
        self._lock = threading.Lock()
        self._notify_cv = threading.Condition(self._lock)
        self._closed = False
        self._peers: set[str] = set()
        self._registrations: dict[tuple[int, int, str], _Registration] = {}
        self._reg_by_id: dict[int, _Registration] = {}
        self._received: list[Notification] = []
        with _endpoints_lock:
            if peer_id is not None:
                if peer_id in _endpoints:
                    raise ValueError(f"fake peer_id {peer_id!r} is already in use")
                self._peer_id = peer_id
            else:
                while True:
                    candidate = f"fake-{next(_next_id)}"
                    if candidate not in _endpoints:
                        self._peer_id = candidate
                        break
            _endpoints[self._peer_id] = self

    @staticmethod
    def supported() -> bool:
        """Return ``True`` (always available in-process)."""
        return True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("FakeTransport is closed")

    def bind(self, *, timeout: float | None = None) -> bytes:
        """Return this endpoint's discovery URL (e.g. ``b"fake://fake-0"``)."""
        _validate_timeout(timeout)
        with self._lock:
            self._ensure_open()
            return f"{_URL_PREFIX}{self._peer_id}".encode()

    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        """Connect to an in-process peer by ``bind()`` URL (e.g. ``connect(b"fake://fake-1")`` -> ``0``)."""
        _validate_timeout(timeout)
        if type(peer_url) is not bytes:
            raise TypeError("peer_url must be bytes")
        try:
            url = peer_url.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("malformed FakeTransport peer_url") from error
        if not url.startswith(_URL_PREFIX) or len(url) == len(_URL_PREFIX):
            raise ValueError("malformed FakeTransport peer_url")
        peer_id = url[len(_URL_PREFIX) :]
        with _endpoints_lock:
            if peer_id not in _endpoints:
                raise ValueError(f"unknown FakeTransport peer {peer_id!r}")
        with self._lock:
            self._ensure_open()
            self._peers.add(peer_id)
        return 0

    def connected(self) -> bool:
        """Return ``True`` if connected to at least one peer and open."""
        with self._lock:
            return bool(self._peers) and not self._closed

    @property
    def peer_id(self) -> PeerId:
        """This endpoint's peer ID (e.g. ``"fake-0"``)."""
        return self._peer_id

    def max_notification_size(self) -> int:
        """Maximum notification payload size in bytes (``0`` if disabled)."""
        return self._max_notification_size

    def _deliver_notification(self, sender: PeerId, payload: bytes) -> None:
        with self._notify_cv:
            if self._closed:
                raise RuntimeError("remote FakeTransport is closed")
            self._received.append(Notification(sender, payload))
            self._notify_cv.notify_all()

    def _connected_peer(self, peer_id: PeerId) -> FakeTransport:
        with self._lock:
            self._ensure_open()
            if peer_id not in self._peers:
                raise ValueError(f"not connected to peer {peer_id!r}")
        with _endpoints_lock:
            peer = _endpoints.get(peer_id)
        if peer is None:
            raise RuntimeError(f"remote FakeTransport peer {peer_id!r} is closed")
        return peer

    def send_notification(
        self, peer: PeerId, payload: bytes, *, timeout: float | None = None
    ) -> Work:
        """Deliver a notification to ``peer`` (e.g. ``send_notification("fake-1", b"ok")`` -> completed ``Work``)."""
        _validate_timeout(timeout)
        self._check_notification(payload)
        self._connected_peer(peer)._deliver_notification(self._peer_id, payload)
        return _completed_work(timeout)

    def wait_notifications(self, *, timeout: float | None = None) -> list[Notification]:
        """Wait for and return pending notifications (e.g. ``[Notification("fake-0", b"ok")]`` or ``[]`` on timeout)."""
        _validate_timeout(timeout)
        if not self._max_notification_size:
            raise NotImplementedError("transport does not support notifications")
        timeout = self._default_timeout if timeout is None else timeout
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._notify_cv:
            while True:
                self._ensure_open()
                if self._received:
                    received, self._received = self._received, []
                    return received
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return []
                    self._notify_cv.wait(remaining)
                else:
                    self._notify_cv.wait()

    def register_memory(
        self, tensor: torch.Tensor, *, timeout: float | None = None
    ) -> FakeMemory:
        """Register a contiguous, non-empty tensor (e.g. ``register_memory(torch.zeros(4))`` -> ``FakeMemory``)."""
        _validate_timeout(timeout)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("tensor must be a torch.Tensor")
        if not tensor.is_contiguous():
            raise ValueError("FakeTransport requires a contiguous tensor")
        if tensor.numel() == 0:
            raise ValueError("cannot register an empty tensor")
        self._check_device(tensor.device)
        length = tensor.numel() * tensor.element_size()
        key = (tensor.data_ptr(), length, str(tensor.device))
        with self._lock:
            self._ensure_open()
            if registration := self._registrations.get(key):
                return FakeMemory(self, registration)
            reg_id = next(_next_id)
            registration = _Registration(
                reg_id=reg_id,
                key=key,
                tensor=tensor,
                byte_view=_as_uint8_bytes(tensor),
                length=length,
            )
            self._registrations[key] = registration
            self._reg_by_id[reg_id] = registration
            return FakeMemory(self, registration)

    def unregister_memory(self, memory: Any, *, timeout: float | None = None) -> None:
        """Unregister a ``FakeMemory`` handle (no-op if already unregistered while open)."""
        _validate_timeout(timeout)
        if not isinstance(memory, FakeMemory) or memory._transport is not self:
            raise TypeError("memory was not registered by this transport")
        with self._lock:
            self._ensure_open()
            reg = memory._registration
            if not reg.active:
                return
            reg.active = False
            self._registrations.pop(reg.key, None)
            self._reg_by_id.pop(reg.reg_id, None)

    def deserialize_remote_buffer(self, data: bytes) -> FakeRemoteBuffer:
        """Decode serialized descriptor bytes (e.g. ``deserialize_remote_buffer(buf.serialize())`` -> ``FakeRemoteBuffer``)."""
        return FakeRemoteBuffer.deserialize(data)

    def _remote_slice_locked(self, remote_buffer: FakeRemoteBuffer) -> torch.Tensor:
        self._ensure_open()
        reg = self._reg_by_id.get(remote_buffer.registration_id)
        if reg is None or not reg.active:
            raise RuntimeError("remote buffer is not registered")
        end = remote_buffer.offset + remote_buffer.length
        if remote_buffer.offset < 0 or end > reg.length:
            raise ValueError("remote buffer range exceeds registered memory")
        return reg.byte_view[remote_buffer.offset : end]

    def _remote_slice(self, remote_buffer: FakeRemoteBuffer) -> torch.Tensor:
        with self._lock:
            return self._remote_slice_locked(remote_buffer)

    def _check_transfer(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
    ) -> None:
        with self._lock:
            self._ensure_open()
            expected_type = FakeMutableMemoryView if mutable else FakeMemoryView
            if (
                not isinstance(local_buffer, expected_type)
                or local_buffer._memory._transport is not self
            ):
                raise TypeError("local_buffer was not registered by this transport")
            local_buffer._memory._registration.ensure_active()
            if not isinstance(remote_buffer, FakeRemoteBuffer):
                raise TypeError("remote buffer must be a FakeRemoteBuffer")
            if remote_buffer.peer_id not in self._peers:
                raise ValueError(f"not connected to peer {remote_buffer.peer_id!r}")
            if local_buffer.size() > remote_buffer.length:
                raise ValueError("local view does not fit in remote buffer")

    def _transfer(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
        async_op: bool,
        timeout: float | None,
        notification: bytes | None,
    ) -> int | Work:
        _validate_timeout(timeout)
        if notification is not None:
            self._check_notification(notification)
            if local_buffer.size() == 0:
                raise ValueError("cannot send a notification on a zero-byte transfer")
        self._check_transfer(local_buffer, remote_buffer, mutable=mutable)
        local_view = cast(FakeMemoryView, local_buffer)
        remote_buf = cast(FakeRemoteBuffer, remote_buffer)
        size = local_view.size()
        local_reg = local_view._memory._registration
        effective_timeout = self._default_timeout if timeout is None else timeout
        try:
            peer = self._connected_peer(remote_buf.peer_id)
            locks = (
                (self._lock,)
                if peer is self
                else (self._lock, peer._lock)
                if id(self) < id(peer)
                else (peer._lock, self._lock)
            )
            with contextlib.ExitStack() as stack:
                for lock in locks:
                    stack.enter_context(lock)
                self._ensure_open()
                local_reg.ensure_active()
                remote_slice = peer._remote_slice_locked(remote_buf)
                if size > 0:
                    local_slice = local_reg.byte_view[
                        local_view._offset : local_view._offset + size
                    ]
                    with torch.inference_mode():
                        if mutable:
                            local_slice.copy_(remote_slice[:size])
                        else:
                            remote_slice[:size].copy_(local_slice)
                    acc = torch.accelerator.current_accelerator()
                    for dev in {local_slice.device, remote_slice.device}:
                        if acc is not None and dev.type == acc.type:
                            event = torch.Event(device=dev)
                            event.record(torch.accelerator.current_stream(dev))
                            event.synchronize()
            if notification is not None:
                peer._deliver_notification(self._peer_id, notification)
        except Exception as exc:
            if async_op:
                return _completed_work(effective_timeout, exc)
            raise
        return _completed_work(effective_timeout) if async_op else 0

    def write(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        async_op: bool = False,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> int | Work:
        """Write ``local_buffer`` into ``remote_buffer`` (e.g. ``write(src.to_view(), dst_remote)`` -> ``0`` or ``Work``)."""
        return self._transfer(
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
        """Read ``remote_buffer`` into ``local_buffer`` (e.g. ``read(dst.to_mutable_view(), src_remote)`` -> ``0`` or ``Work``)."""
        return self._transfer(
            local_buffer,
            remote_buffer,
            mutable=True,
            async_op=async_op,
            timeout=timeout,
            notification=notification,
        )

    def write_stream(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        stream: torch.cuda.Stream | None = None,
        timeout: float | None = None,
    ) -> None:
        """Unsupported on ``FakeTransport``; always raises ``NotImplementedError``."""
        raise NotImplementedError("FakeTransport does not support stream transfers")

    def read_stream(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        stream: torch.cuda.Stream | None = None,
        timeout: float | None = None,
    ) -> None:
        """Unsupported on ``FakeTransport``; always raises ``NotImplementedError``."""
        raise NotImplementedError("FakeTransport does not support stream transfers")

    def close(self, *, timeout: float | None = None) -> None:
        """Invalidate registrations, wake notification waiters, and deregister this endpoint (idempotent)."""
        _validate_timeout(timeout)
        with self._notify_cv:
            if self._closed:
                return
            self._closed = True
            for reg in self._registrations.values():
                reg.active = False
            self._registrations.clear()
            self._reg_by_id.clear()
            self._peers.clear()
            self._received.clear()
            self._notify_cv.notify_all()
        with _endpoints_lock:
            if _endpoints.get(self._peer_id) is self:
                del _endpoints[self._peer_id]

    async def close_async(self, *, timeout: float | None = None) -> None:
        """Close this transport asynchronously (e.g. ``await t.close_async()`` -> ``None``)."""
        self.close(timeout=timeout)
