from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal, Self, TYPE_CHECKING

from .._api import _slice_range, _subrange
from .._serialization import _WireDescriptor


if TYPE_CHECKING:
    import builtins

    import torch


@dataclass(frozen=True)
class IBVerbsRemoteBuffer(_WireDescriptor):
    """A serializable descriptor for memory registered by an ibverbs peer."""

    _backend = "ibverbs"
    _fields = {
        "engine_id": str,
        "address": int,
        "length": int,
        "rkey": int,
    }

    engine_id: str
    address: int
    length: int
    rkey: int

    @classmethod
    def _validate(cls, fields: dict[str, Any]) -> None:
        super()._validate(fields)
        if not fields["engine_id"]:
            raise ValueError("invalid descriptor field 'engine_id'")
        if fields["address"] >= (1 << 64) or fields["address"] + fields["length"] > (
            1 << 64
        ):
            raise ValueError("remote buffer address range exceeds 64-bit space")
        if fields["rkey"] >= (1 << 32):
            raise ValueError("remote buffer rkey exceeds 32-bit space")

    @property
    def peer_id(self) -> str:
        return self.engine_id

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        offset, length = _subrange(self.length, offset, length, "remote buffer")
        return replace(self, address=self.address + offset, length=length)

    def __getitem__(self, key: builtins.slice) -> Self:
        return self.slice(*_slice_range(self.length, key))


@dataclass(frozen=True)
class _PeerUrl(_WireDescriptor):
    """Connection URL exchanged via ``bind()`` / ``connect()``."""

    _backend = "ibverbs-url"
    _fields = {
        "engine_id": str,
        "host": str,
        "port": int,
    }

    engine_id: str
    host: str
    port: int

    @classmethod
    def _validate(cls, fields: dict[str, Any]) -> None:
        super()._validate(fields)
        if not fields["engine_id"]:
            raise ValueError("invalid peer URL field 'engine_id'")
        if not fields["host"]:
            raise ValueError("invalid peer URL field 'host'")
        if not 1 <= fields["port"] <= 65535:
            raise ValueError("invalid peer URL field 'port'")


@dataclass
class _Registration:
    tensor: torch.Tensor
    storage: Any
    mr: Any
    address: int
    length: int
    device_index: int | None
    active: bool = True

    def ensure_active(self) -> None:
        if not self.active:
            raise RuntimeError("memory has been unregistered")

    def ensure_valid(self) -> None:
        self.ensure_active()
        if (
            self.tensor.data_ptr() != self.address
            or self.tensor.numel() * self.tensor.element_size() != self.length
        ):
            raise RuntimeError(
                "registered tensor was resized or its storage was replaced"
            )


class IBVerbsMemoryView:
    """A byte range in ibverbs-registered memory."""

    def __init__(self, memory: IBVerbsMemory, offset: int, length: int) -> None:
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


class IBVerbsMutableMemoryView(IBVerbsMemoryView):
    """A writable byte range in ibverbs-registered memory."""

    writable: Literal[True] = True


class IBVerbsMemory:
    """A tensor registered with an ibverbs transport."""

    def __init__(self, transport: Any, registration: _Registration) -> None:
        self._transport = transport
        self._registration = registration

    def _range(self, offset: int | None, length: int | None) -> tuple[int, int]:
        self._registration.ensure_active()
        return _subrange(self._registration.length, offset, length)

    def to_view(
        self, offset: int | None = None, length: int | None = None
    ) -> IBVerbsMemoryView:
        return IBVerbsMemoryView(self, *self._range(offset, length))

    def to_mutable_view(
        self, offset: int | None = None, length: int | None = None
    ) -> IBVerbsMutableMemoryView:
        return IBVerbsMutableMemoryView(self, *self._range(offset, length))

    def to_remote_buffer(self, *, timeout: float | None = None) -> IBVerbsRemoteBuffer:
        return self._transport._remote_buffer(self._registration, timeout=timeout)
