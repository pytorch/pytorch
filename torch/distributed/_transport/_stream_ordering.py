"""Order host-driven transport operations on accelerator streams.

A host function enqueued on the stream schedules the transfer on a shared
asyncio loop, which awaits it and marks the transfer's slot complete. The stream
waits for that before later work. Backends differ only in how the host function
is launched and how the stream waits; ``_cuda_stream.py`` and ``_xpu_stream.py``
implement those.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import threading
from typing import Any, TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from ._api import _StreamTransfer


logger = logging.getLogger(__name__)

_NUM_SLOTS = 64

_HostFn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()
# Captured callbacks outlive their transport: a graph may replay after close.
_closed_captures: list[Any] = []


def _event_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _loop_lock:
        if _loop is None:
            # Unlike the host function's thread, this loop may call the
            # accelerator runtime.
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, daemon=True).start()
        return _loop


def _fatal(message: str, error: BaseException) -> None:
    # Consumers already wait on this transfer. Exiting is the only way to keep
    # them from observing incomplete data.
    logger.critical(message, exc_info=error)
    os._exit(1)


class _StreamOrdering:
    """Orders transfers on one stream and owns their host functions."""

    _backend = ""  # "CUDA" or "XPU", for messages

    def __init__(self, stream: torch.Stream) -> None:
        self._loop = _event_loop()
        self._stream = stream
        self._free_slots = list(range(_NUM_SLOTS))
        self._lock = threading.Lock()
        self._closed = False
        # Host functions and buffers must outlive every launch that uses them,
        # not merely the completion of their transfer.
        # Entries are (retired event, transfer, slot, keepalive);
        # captured entries have no event and are released only on close.
        self._retained: list[tuple[torch.Event | None, _StreamTransfer, int, Any]] = []

    # Backend parts.

    def _capturing(self) -> bool:
        """Whether the stream is capturing a graph; raise if capture is unsupported."""
        raise NotImplementedError

    def _reset(self, slot: int) -> None:
        """Mark the slot's transfer pending."""
        raise NotImplementedError

    def _complete(self, slot: int) -> None:
        """Mark the slot's transfer done, releasing the stream's wait."""
        raise NotImplementedError

    def _launch(self, callback: Any, slot: int) -> Any:
        """Enqueue ``callback`` as a host function, then a stream wait until the
        slot is complete. Return what must stay alive with the launch."""
        raise NotImplementedError

    # Shared.

    def _reap(self) -> None:
        retained = []
        for item in self._retained:
            if item[0] is not None and item[0].query():
                self._free_slots.append(item[2])
            else:
                retained.append(item)
        self._retained = retained

    def retained_transfers(self) -> list[_StreamTransfer]:
        with self._lock:
            return [
                item[1]
                for item in self._retained
                if item[0] is None or not item[0].query()
            ]

    def enqueue(self, transfer: _StreamTransfer) -> None:
        with self._lock, self._stream:
            if self._closed:
                raise RuntimeError("transport is closed")
            capturing = self._capturing()
            if not capturing:
                self._reap()
            if not self._free_slots:
                raise RuntimeError(
                    f"too many pending {self._backend} stream transfers; "
                    "synchronize the stream"
                )
            slot = self._free_slots.pop()
            self._reset(slot)
            device = self._stream.device
            backend = self._backend

            async def run() -> None:
                try:
                    torch.accelerator.set_device_index(device)
                    await transfer.run()
                except BaseException as error:
                    _fatal(f"{backend} stream transfer failed", error)
                self._complete(slot)

            def start() -> None:
                self._loop.create_task(run())

            @_HostFn
            def callback(_: int) -> None:
                try:
                    if self._closed:
                        raise RuntimeError(
                            f"{backend} graph replayed after transport close"
                        )
                    # Each graph replay resets its slot before the stream waits.
                    self._reset(slot)
                    self._loop.call_soon_threadsafe(start)
                except BaseException as error:
                    _fatal(f"{backend} stream transfer callback failed", error)

            try:
                keepalive = self._launch(callback, slot)
            except BaseException:
                self._free_slots.append(slot)
                raise
            retired = None
            if not capturing:
                retired = torch.Event(device)
                retired.record(self._stream)
            self._retained.append((retired, transfer, slot, keepalive))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            torch.accelerator.synchronize(self._stream.device)
            # The device-wide sync may skip queues outside PyTorch's pools
            # (external XPU queues); host functions must not run after close.
            self._stream.synchronize()
            _closed_captures.extend(
                item[3] for item in self._retained if item[0] is None
            )
            self._retained.clear()
            self._closed = True
