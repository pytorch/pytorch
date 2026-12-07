"""Order host-driven transport operations on XPU streams.

The XPU counterpart of ``_cuda_stream.py``. Level Zero has no host callback on
a command list, so each transfer uses two host-visible events: the stream
signals a start event once its earlier work is done, the shared asyncio loop
polls that event and runs the transfer, then signals a done event that the
stream waits on before later work. No host thread blocks inside the stream.
"""

from __future__ import annotations

import asyncio
import ctypes
import sys
import threading
from typing import Any, TYPE_CHECKING

import torch

from ._cuda_stream import _event_loop, _fatal


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


_NUM_SLOTS = 64
_ZE_STRUCTURE_TYPE_EVENT_POOL_DESC = 0x10
_ZE_STRUCTURE_TYPE_EVENT_DESC = 0x11
_ZE_EVENT_POOL_FLAG_HOST_VISIBLE = 1 << 0
_ZE_EVENT_SCOPE_FLAG_HOST = 1 << 2
_ZE_RESULT_NOT_READY = 1
# Seconds between polls of a start event; the delay grows up to the maximum.
_POLL_MIN, _POLL_MAX = 1e-6, 1e-3

_libze: ctypes.CDLL | None = None
_libze_lock = threading.Lock()


class _EventPoolDesc(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("count", ctypes.c_uint32),
    ]


class _EventDesc(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("index", ctypes.c_uint32),
        ("signal", ctypes.c_uint32),
        ("wait", ctypes.c_uint32),
    ]


def _driver() -> ctypes.CDLL:
    global _libze
    with _libze_lock:
        if _libze is None:
            if sys.platform != "linux":
                raise RuntimeError("XPU stream transfers require Linux")
            lib = ctypes.CDLL("libze_loader.so.1")
            handle = ctypes.c_void_p
            lib.zeEventPoolCreate.argtypes = [
                handle,
                ctypes.POINTER(_EventPoolDesc),
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(handle),
            ]
            lib.zeEventCreate.argtypes = [
                handle,
                ctypes.POINTER(_EventDesc),
                ctypes.POINTER(handle),
            ]
            lib.zeCommandListAppendSignalEvent.argtypes = [handle, handle]
            lib.zeCommandListAppendWaitOnEvents.argtypes = [
                handle,
                ctypes.c_uint32,
                ctypes.POINTER(handle),
            ]
            for name in ("zeEventHostSignal", "zeEventHostReset", "zeEventQueryStatus"):
                getattr(lib, name).argtypes = [handle]
            lib.zeEventDestroy.argtypes = [handle]
            lib.zeEventPoolDestroy.argtypes = [handle]
            _libze = lib
        return _libze


def _check(result: int, what: str) -> None:
    if result:
        raise RuntimeError(f"{what} failed with Level Zero error {result:#x}")


class _XPUStreamOrdering:
    """Orders transfers on one XPU stream and owns their events."""

    def __init__(self, stream: torch.xpu.Stream) -> None:
        driver = _driver()
        self._driver = driver
        self._loop = _event_loop()
        self._stream = stream
        # SYCL does not track the Level Zero commands enqueue() appends, so its
        # events and synchronize could complete before a pending transfer. A
        # one-byte fill after each wait gives SYCL a command that runs after it.
        self._fence = torch.zeros(1, dtype=torch.uint8, device=stream.device)
        self._command_list = ctypes.c_void_p(
            torch._C._xpu_getLevelZeroCommandList(stream.sycl_queue)
        )
        context = ctypes.c_void_p(torch._C._xpu_getLevelZeroContext())
        self._pool = ctypes.c_void_p()
        _check(
            driver.zeEventPoolCreate(
                context,
                ctypes.byref(
                    _EventPoolDesc(
                        _ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
                        None,
                        _ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
                        2 * _NUM_SLOTS,
                    )
                ),
                0,
                None,
                ctypes.byref(self._pool),
            ),
            "zeEventPoolCreate",
        )
        # Slot i owns events 2i (start, signaled by the stream) and 2i + 1
        # (done, signaled by the host); both are visible to the host.
        self._events = []
        for index in range(2 * _NUM_SLOTS):
            event = ctypes.c_void_p()
            _check(
                driver.zeEventCreate(
                    self._pool,
                    ctypes.byref(
                        _EventDesc(
                            _ZE_STRUCTURE_TYPE_EVENT_DESC,
                            None,
                            index,
                            _ZE_EVENT_SCOPE_FLAG_HOST,
                            _ZE_EVENT_SCOPE_FLAG_HOST,
                        )
                    ),
                    ctypes.byref(event),
                ),
                "zeEventCreate",
            )
            self._events.append(event)
        self._free_slots = list(range(_NUM_SLOTS))
        self._lock = threading.Lock()
        self._closed = False
        # Entries are (retired event, view, slot); a slot and its view are
        # released once the stream passed the transfer's wait.
        self._retained: list[tuple[torch.Event, Any, int]] = []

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
            start, done = self._events[2 * slot], self._events[2 * slot + 1]
            driver = self._driver
            _check(driver.zeEventHostReset(start), "zeEventHostReset")
            _check(driver.zeEventHostReset(done), "zeEventHostReset")
            device = self._stream.device

            async def transfer() -> None:
                try:
                    delay = _POLL_MIN
                    while (status := driver.zeEventQueryStatus(start)) == (
                        _ZE_RESULT_NOT_READY
                    ):
                        await asyncio.sleep(delay)
                        delay = min(2 * delay, _POLL_MAX)
                    _check(status, "zeEventQueryStatus")
                    torch.accelerator.set_device_index(device)
                    await submit()
                    _check(driver.zeEventHostSignal(done), "zeEventHostSignal")
                except BaseException as error:
                    _fatal("XPU stream transfer failed", error)

            try:
                _check(
                    driver.zeCommandListAppendSignalEvent(self._command_list, start),
                    "zeCommandListAppendSignalEvent",
                )
            except BaseException:
                self._free_slots.append(slot)
                raise
            try:
                _check(
                    driver.zeCommandListAppendWaitOnEvents(
                        self._command_list, 1, ctypes.byref(done)
                    ),
                    "zeCommandListAppendWaitOnEvents",
                )
            except BaseException as error:
                _fatal("XPU stream transfer completion wait failed", error)
            self._loop.call_soon_threadsafe(self._loop.create_task, transfer())
            with self._stream:
                self._fence.fill_(0)
            retired = torch.Event(device)
            retired.record(self._stream)
            self._retained.append((retired, view, slot))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            torch.accelerator.synchronize(self._stream.device)
            self._retained.clear()
            for event in self._events:
                self._driver.zeEventDestroy(event)
            self._driver.zeEventPoolDestroy(self._pool)
            self._closed = True
