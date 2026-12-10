"""Order host-driven transport operations on XPU streams.

The XPU counterpart of ``_cuda_stream.py``. SYCL has no ``cuLaunchHostFunc``,
so each transfer submits a host task on the stream's queue: it starts the
transfer on the shared asyncio loop, then holds the stream until the transfer
sets a host flag. SYCL tracks the host task, so its events and synchronize()
wait for the transfer.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Any, TYPE_CHECKING

import torch

from ._cuda_stream import _event_loop, _fatal, _HostFn


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


_NUM_SLOTS = 64


class _XPUStreamOrdering:
    """Orders transfers on one XPU stream and owns their host tasks."""

    def __init__(self, stream: torch.xpu.Stream) -> None:
        self._loop = _event_loop()
        self._stream = stream
        # One 32-bit host flag per slot; a host task waits until its flag is set.
        self._flags = torch.zeros(_NUM_SLOTS, dtype=torch.int32)
        self._free_slots = list(range(_NUM_SLOTS))
        self._lock = threading.Lock()
        self._closed = False
        # Entries are (retired event, view, slot, callback); they are released
        # once the stream passed the transfer's host task.
        self._retained: list[tuple[torch.Event, Any, int, Any]] = []

    def _flag(self, slot: int) -> ctypes.c_uint32:
        return ctypes.c_uint32.from_address(self._flags.data_ptr() + slot * 4)

    def _reap(self) -> None:
        retained = []
        for item in self._retained:
            if item[0].query():
                self._free_slots.append(item[2])
            else:
                retained.append(item)
        self._retained = retained

    def retained_views(self) -> list[Any]:
        with self._lock:
            return [item[1] for item in self._retained if not item[0].query()]

    def enqueue(
        self, submit: Callable[[], Coroutine[Any, Any, None]], view: Any
    ) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("transport is closed")
            if self._stream.is_capturing():
                raise RuntimeError("XPU stream transfers cannot be captured in a graph")
            self._reap()
            if not self._free_slots:
                raise RuntimeError(
                    "too many pending XPU stream transfers; synchronize the stream"
                )
            slot = self._free_slots.pop()
            flag = self._flag(slot)
            flag.value = 0
            device = self._stream.device

            async def transfer() -> None:
                try:
                    torch.accelerator.set_device_index(device)
                    await submit()
                except BaseException as error:
                    _fatal("XPU stream transfer failed", error)
                flag.value = 1

            def start() -> None:
                self._loop.create_task(transfer())

            # Runs on a SYCL host-task thread, so it must not call into SYCL.
            @_HostFn
            def callback(_: int) -> None:
                try:
                    self._loop.call_soon_threadsafe(start)
                except BaseException as error:
                    _fatal("XPU stream transfer callback failed", error)

            try:
                torch._C._xpu_launchHostFunc(
                    self._stream.stream_id,
                    self._stream.device_index,
                    self._stream.device_type,
                    ctypes.cast(callback, ctypes.c_void_p).value,
                    self._flags.data_ptr() + slot * 4,
                )
            except BaseException:
                self._free_slots.append(slot)
                raise
            retired = torch.Event(device)
            retired.record(self._stream)
            self._retained.append((retired, view, slot, callback))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            torch.accelerator.synchronize(self._stream.device)
            self._retained.clear()
            self._closed = True
