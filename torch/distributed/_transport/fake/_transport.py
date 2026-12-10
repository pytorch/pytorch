from __future__ import annotations

import asyncio
import contextlib
import itertools
import threading
import time
from concurrent.futures import Future as _ThreadFuture, ThreadPoolExecutor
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
_endpoints: dict[str, FakeTransport] = {}
_next_id = itertools.count()


def _copy_bytes(dst: torch.Tensor, src: torch.Tensor) -> None:
    devices = {dev for dev in (dst.device, src.device) if dev.type != "cpu"}
    with torch.inference_mode():
        if not devices:
            dst.copy_(src)
            return
        streams = [torch.Stream(device=dev) for dev in devices]
        events: list[torch.Event] = []
        with contextlib.ExitStack() as stack:
            for stream in streams:
                stack.enter_context(stream)
            dst.copy_(src, non_blocking=True)
            for stream in streams:
                event = torch.Event(device=stream.device)
                event.record(stream)
                events.append(event)
        for event in events:
            event.synchronize()


def _as_uint8_bytes(tensor: torch.Tensor) -> torch.Tensor:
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


def _completed_work(timeout: float | None) -> _FutureWork:
    future: _ThreadFuture[None] = _ThreadFuture()
    future.set_result(None)
    return _FutureWork(future, timeout)


@dataclass(frozen=True)
class FakeRemoteBuffer(_WireDescriptor):
    """A serializable descriptor for memory registered by a ``FakeTransport`` peer."""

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
        return self.peer

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        rel_offset, length = _subrange(self.length, offset, length, "remote buffer")
        return replace(self, offset=self.offset + rel_offset, length=length)

    def __getitem__(self, key: builtins.slice) -> Self:
        return self.slice(*_slice_range(self.length, key))


@dataclass
class _Registration:
    reg_id: int
    key: tuple[int, int, str]
    tensor: torch.Tensor
    storage: Any
    byte_view: torch.Tensor
    length: int
    active: bool = True

    def ensure_active(self) -> None:
        if not self.active:
            raise RuntimeError("memory has been unregistered")


class FakeMemoryView:
    """A read-only byte range in ``FakeTransport``-registered memory."""

    def __init__(self, memory: FakeMemory, offset: int, length: int) -> None:
        self._memory = memory
        self._offset = offset
        self._length = length

    def size(self) -> int:
        return self._length

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        self._memory._registration.ensure_active()
        rel_offset, length = _subrange(self._length, offset, length, "view")
        return type(self)(self._memory, self._offset + rel_offset, length)

    def __getitem__(self, key: builtins.slice) -> Self:
        return self.slice(*_slice_range(self._length, key))


class FakeMutableMemoryView(FakeMemoryView):
    """A writable byte range in ``FakeTransport``-registered memory."""

    writable: Literal[True] = True


class FakeMemory:
    """A tensor registered with a ``FakeTransport``."""

    def __init__(self, transport: FakeTransport, registration: _Registration) -> None:
        self._transport = transport
        self._registration = registration

    def _range(self, offset: int | None, length: int | None) -> tuple[int, int]:
        self._registration.ensure_active()
        return _subrange(self._registration.length, offset, length)

    def to_view(
        self, offset: int | None = None, length: int | None = None
    ) -> FakeMemoryView:
        return FakeMemoryView(self, *self._range(offset, length))

    def to_mutable_view(
        self, offset: int | None = None, length: int | None = None
    ) -> FakeMutableMemoryView:
        return FakeMutableMemoryView(self, *self._range(offset, length))

    def to_remote_buffer(self, *, timeout: float | None = None) -> FakeRemoteBuffer:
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
    """In-process one-sided transport for testing without native RDMA backends.

    Endpoints created in the same process discover each other by the URL
    returned from :meth:`bind` and copy registered tensor byte slices in memory.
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
        self._closing = False
        self._closed = False
        self._active_ops = 0
        self._peers: set[str] = set()
        self._registrations: dict[tuple[int, int, str], _Registration] = {}
        self._reg_by_id: dict[int, _Registration] = {}
        self._received: list[Notification] = []
        self._pending_regs: dict[int, int] = {}
        self._executor: ThreadPoolExecutor | None = None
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
        return True

    def _ensure_open(self) -> None:
        if self._closing or self._closed:
            raise RuntimeError("FakeTransport is closed")

    def bind(self, *, timeout: float | None = None) -> bytes:
        _validate_timeout(timeout)
        with self._lock:
            self._ensure_open()
            return f"{_URL_PREFIX}{self._peer_id}".encode()

    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        _validate_timeout(timeout)
        if type(peer_url) is not bytes:
            raise TypeError("peer_url must be bytes")
        try:
            url = peer_url.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("malformed FakeTransport peer_url") from error
        if not url.startswith(_URL_PREFIX):
            raise ValueError("malformed FakeTransport peer_url")
        peer_id = url[len(_URL_PREFIX) :]
        if not peer_id:
            raise ValueError("malformed FakeTransport peer_url")
        with _endpoints_lock:
            peer = _endpoints.get(peer_id)
        if peer is None:
            raise ValueError(f"unknown FakeTransport peer {peer_id!r}")
        with self._lock:
            self._ensure_open()
            self._peers.add(peer_id)
        return 0

    def connected(self) -> bool:
        with self._lock:
            return bool(self._peers) and not self._closing and not self._closed

    @property
    def peer_id(self) -> PeerId:
        return self._peer_id

    def max_notification_size(self) -> int:
        return self._max_notification_size

    def _deliver_notification(
        self, sender: PeerId, payload: bytes, *, admitted: bool = False
    ) -> None:
        with self._notify_cv:
            if self._closed or (not admitted and self._closing):
                raise RuntimeError("remote FakeTransport is closed")
            self._received.append(Notification(sender, payload))
            self._notify_cv.notify_all()

    def _begin_op(self, reg_id: int | None = None) -> None:
        with self._lock:
            self._ensure_open()
            if reg_id is not None:
                reg = self._reg_by_id.get(reg_id)
                if reg is None or not reg.active:
                    raise RuntimeError("memory has been unregistered")
                self._pending_regs[reg_id] = self._pending_regs.get(reg_id, 0) + 1
            self._active_ops += 1

    def _end_op(self, reg_id: int | None = None) -> None:
        with self._notify_cv:
            if reg_id is not None:
                count = self._pending_regs.get(reg_id, 0) - 1
                if count <= 0:
                    self._pending_regs.pop(reg_id, None)
                else:
                    self._pending_regs[reg_id] = count
            self._active_ops -= 1
            if self._active_ops == 0:
                self._notify_cv.notify_all()

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            self._ensure_open()
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=4,
                    thread_name_prefix=f"fake-transport-{self._peer_id}",
                )
            return self._executor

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
        _validate_timeout(timeout)
        self._check_notification(payload)
        remote_peer = self._connected_peer(peer)
        self._begin_op()
        try:
            remote_peer._deliver_notification(self._peer_id, payload)
        finally:
            self._end_op()
        return _completed_work(timeout)

    def wait_notifications(self, *, timeout: float | None = None) -> list[Notification]:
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
                storage=tensor.untyped_storage(),
                byte_view=_as_uint8_bytes(tensor),
                length=length,
            )
            self._registrations[key] = registration
            self._reg_by_id[reg_id] = registration
            return FakeMemory(self, registration)

    def unregister_memory(self, memory: Any, *, timeout: float | None = None) -> None:
        _validate_timeout(timeout)
        if not isinstance(memory, FakeMemory):
            raise TypeError("memory must be a FakeMemory")
        if memory._transport is not self:
            raise ValueError("memory does not belong to this FakeTransport")
        with self._lock:
            self._ensure_open()
            reg = memory._registration
            if not reg.active:
                return
            if self._pending_regs.get(reg.reg_id, 0) > 0 or any(
                isinstance(t.local, FakeMemoryView)
                and t.local._memory._registration is reg
                for t in self._cuda_stream_transfers()
            ):
                raise RuntimeError(
                    "cannot unregister memory while transfers using it are pending"
                )
            reg.active = False
            self._registrations.pop(reg.key, None)
            self._reg_by_id.pop(reg.reg_id, None)

    def deserialize_remote_buffer(self, data: bytes) -> FakeRemoteBuffer:
        return FakeRemoteBuffer.deserialize(data)

    def _remote_slice(
        self, remote_buffer: FakeRemoteBuffer, *, admitted: bool = False
    ) -> torch.Tensor:
        with self._lock:
            if self._closed or (not admitted and self._closing):
                raise RuntimeError("FakeTransport is closed")
            reg = self._reg_by_id.get(remote_buffer.registration_id)
            if reg is None or not reg.active:
                raise RuntimeError("remote buffer is not registered")
            end = remote_buffer.offset + remote_buffer.length
            if remote_buffer.offset < 0 or end > reg.length:
                raise ValueError("remote buffer range exceeds registered memory")
            return reg.byte_view[remote_buffer.offset : end]

    def _check_transfer(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
    ) -> None:
        with self._lock:
            self._ensure_open()
            if mutable:
                if not isinstance(local_buffer, FakeMutableMemoryView):
                    raise TypeError("read requires a FakeMutableMemoryView")
            elif not isinstance(local_buffer, FakeMemoryView):
                raise TypeError("write requires a FakeMemoryView")
            if local_buffer._memory._transport is not self:
                raise ValueError("local view does not belong to this FakeTransport")
            local_buffer._memory._registration.ensure_active()
            if not isinstance(remote_buffer, FakeRemoteBuffer):
                raise TypeError("remote buffer must be a FakeRemoteBuffer")
            if remote_buffer.peer_id not in self._peers:
                raise ValueError(f"not connected to peer {remote_buffer.peer_id!r}")
            if local_buffer.size() > remote_buffer.length:
                raise ValueError("local view does not fit in remote buffer")
        with _endpoints_lock:
            peer = _endpoints.get(remote_buffer.peer_id)
        if peer is None:
            raise RuntimeError(
                f"remote FakeTransport peer {remote_buffer.peer_id!r} is closed"
            )
        peer._remote_slice(remote_buffer)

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
        effective_timeout = self._default_timeout if timeout is None else timeout
        if size == 0:
            return _completed_work(effective_timeout) if async_op else 0
        peer = self._connected_peer(remote_buf.peer_id)
        local_reg = local_view._memory._registration
        remote_reg_id = remote_buf.registration_id
        self._begin_op(local_reg.reg_id)
        try:
            peer._begin_op(remote_reg_id)
        except BaseException:
            self._end_op(local_reg.reg_id)
            raise

        future: _ThreadFuture[None] = _ThreadFuture()

        def run() -> None:
            error: BaseException | None = None
            try:
                local_slice = local_reg.byte_view[
                    local_view._offset : local_view._offset + size
                ]
                remote_slice = peer._remote_slice(remote_buf, admitted=True)[:size]
                if mutable:
                    _copy_bytes(local_slice, remote_slice)
                else:
                    _copy_bytes(remote_slice, local_slice)
                if notification is not None:
                    peer._deliver_notification(
                        self._peer_id, notification, admitted=True
                    )
            except BaseException as exc:
                error = exc
            finally:
                if error is None:
                    future.set_result(None)
                else:
                    future.set_exception(error)
                peer._end_op(remote_reg_id)
                self._end_op(local_reg.reg_id)

        try:
            self._get_executor().submit(run)
        except BaseException:
            peer._end_op(remote_reg_id)
            self._end_op(local_reg.reg_id)
            raise
        work = _FutureWork(future, effective_timeout)
        if async_op:
            return work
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
        raise NotImplementedError("FakeTransport does not support stream transfers")

    def read_stream(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        stream: torch.cuda.Stream | None = None,
        timeout: float | None = None,
    ) -> None:
        raise NotImplementedError("FakeTransport does not support stream transfers")

    def close(self, *, timeout: float | None = None) -> None:
        _validate_timeout(timeout)
        timeout = self._default_timeout if timeout is None else timeout
        deadline = None if timeout is None else time.monotonic() + timeout
        self._close_cuda_streams()
        with self._notify_cv:
            if self._closed:
                return
            self._closing = True
            self._notify_cv.notify_all()
            while self._active_ops > 0:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            "FakeTransport.close timed out with transfers pending"
                        )
                    self._notify_cv.wait(remaining)
                else:
                    self._notify_cv.wait()
            self._closed = True
            for reg in self._registrations.values():
                reg.active = False
            self._registrations.clear()
            self._reg_by_id.clear()
            self._peers.clear()
            self._received.clear()
            executor, self._executor = self._executor, None
            self._notify_cv.notify_all()
        with _endpoints_lock:
            if _endpoints.get(self._peer_id) is self:
                del _endpoints[self._peer_id]
        if executor is not None:
            executor.shutdown(wait=False)

    async def close_async(self, *, timeout: float | None = None) -> None:
        await asyncio.to_thread(self.close, timeout=timeout)
