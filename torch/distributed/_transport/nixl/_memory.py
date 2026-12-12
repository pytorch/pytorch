from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Literal, Self, TYPE_CHECKING

from .._api import _slice_range, _subrange, StorageType
from .._serialization import _WireDescriptor


if TYPE_CHECKING:
    import builtins

    import torch

    from ._transport import NIXLTransport


@dataclass(frozen=True)
class NIXLRemoteBuffer(_WireDescriptor):
    """A serializable descriptor for memory registered by a NIXL peer."""

    _backend = "nixl"
    _fields = {
        "agent_name": str,
        "address": int,
        "length": int,
        "device_id": int,
        "memory_type": str,
        "metadata": bytes,
    }

    agent_name: str
    address: int
    length: int
    device_id: int
    memory_type: str
    metadata: bytes

    @property
    def peer_id(self) -> str:
        return self.agent_name

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        offset, length = _subrange(self.length, offset, length, "remote buffer")
        return replace(self, address=self.address + offset, length=length)

    def __getitem__(self, key: builtins.slice) -> Self:
        return self.slice(*_slice_range(self.length, key))


@dataclass
class _Registration:
    tensor: torch.Tensor
    storage: Any
    descs: Any
    address: int
    length: int
    device_id: int
    memory_type: str
    active: bool = True

    def ensure_active(self) -> None:
        if not self.active:
            raise RuntimeError("memory has been unregistered")

    def ensure_valid(self) -> None:
        self.ensure_active()
        if self.tensor.data_ptr() != self.address or (
            self.tensor.numel() * self.tensor.element_size() != self.length
        ):
            raise RuntimeError(
                "registered tensor was resized or its storage was replaced"
            )


@dataclass
class _StorageRegistration:
    descs: Any
    memory_type: StorageType
    device_id: int
    length: int
    owned_fd: int | None = None
    active: bool = True

    def ensure_active(self) -> None:
        if not self.active:
            raise RuntimeError("storage has been unregistered")

    def release(self) -> None:
        self.active = False
        fd, self.owned_fd = self.owned_fd, None
        if fd is not None:
            os.close(fd)


class NIXLStorageView:
    """A local-only byte range in NIXL-registered storage."""

    def __init__(self, storage: NIXLStorage, offset: int, length: int) -> None:
        self._storage = storage
        self._offset = offset
        self._length = length

    @property
    def memory_type(self) -> StorageType:
        return self._storage.memory_type

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def length(self) -> int:
        return self._length

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        self._storage._registration.ensure_active()
        offset, length = _subrange(self._length, offset, length, "storage view")
        return type(self)(self._storage, self._offset + offset, length)

    def __getitem__(self, key: builtins.slice) -> Self:
        return self.slice(*_slice_range(self._length, key))


class NIXLStorage:
    """A file, object, or block range registered with a NIXL storage plugin."""

    def __init__(
        self, transport: NIXLTransport, registration: _StorageRegistration
    ) -> None:
        self._transport = transport
        self._registration = registration

    @property
    def memory_type(self) -> StorageType:
        return self._registration.memory_type

    @property
    def length(self) -> int:
        return self._registration.length

    def to_view(
        self, offset: int | None = None, length: int | None = None
    ) -> NIXLStorageView:
        """Return a local-only view addressing a byte range of this storage."""
        self._registration.ensure_active()
        offset, length = _subrange(self._registration.length, offset, length, "storage")
        return NIXLStorageView(self, offset, length)


class NIXLMemoryView:
    """A byte range in NIXL-registered memory."""

    def __init__(self, memory: NIXLMemory, offset: int, length: int) -> None:
        self._memory = memory
        self._offset = offset
        self._length = length

    def size(self) -> int:
        return self._length

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        self._memory._registration.ensure_active()
        offset, length = _subrange(self._length, offset, length, "view")
        return type(self)(self._memory, self._offset + offset, length)

    def __getitem__(self, key: builtins.slice) -> Self:
        return self.slice(*_slice_range(self._length, key))


class NIXLMutableMemoryView(NIXLMemoryView):
    """A writable byte range in NIXL-registered memory."""

    writable: Literal[True] = True


class NIXLMemory:
    """A tensor registered with a NIXL transport."""

    def __init__(self, transport: NIXLTransport, registration: _Registration) -> None:
        self._transport = transport
        self._registration = registration

    def _range(self, offset: int | None, length: int | None) -> tuple[int, int]:
        self._registration.ensure_active()
        return _subrange(self._registration.length, offset, length)

    def to_view(
        self, offset: int | None = None, length: int | None = None
    ) -> NIXLMemoryView:
        return NIXLMemoryView(self, *self._range(offset, length))

    def to_mutable_view(
        self, offset: int | None = None, length: int | None = None
    ) -> NIXLMutableMemoryView:
        return NIXLMutableMemoryView(self, *self._range(offset, length))

    def to_remote_buffer(self, *, timeout: float | None = None) -> NIXLRemoteBuffer:
        return self._transport._call(
            lambda: self._transport._remote_buffer(self._registration), timeout
        )
