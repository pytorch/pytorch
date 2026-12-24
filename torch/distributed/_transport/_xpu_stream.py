"""Order host-driven transport operations on XPU streams.

The XPU counterpart of ``_cuda_stream.py``. ``torch._C._xpu_launchHostFunc``
(a SYCL host task, like ``cuLaunchHostFunc``) starts each transfer on the shared
asyncio loop. SYCL has no ``cuStreamWaitValue32``, so the host function then
waits until the transfer is done; the stream continues when it returns. SYCL
tracks the host task, so synchronize() and events recorded on the stream after
the transfer wait for it. Interprocess events (``torch.Event(interprocess=True)``)
are excluded: they are reusable SYCL events, which do not order after host tasks
(``c10/xpu/XPUEvent.h``).

Limits:

- The wait holds a host-task thread. SYCL runs host tasks on one thread per
  process by default (the Level Zero v2 adapter ignores
  ``SYCL_QUEUE_THREAD_POOL_SIZE``), so pending transfers on different streams of
  a process run one at a time, and other host tasks wait behind them.
- The host function and the transfer need the GIL. A call that holds the GIL
  while waiting for the stream deadlocks while a transfer is pending;
  ``synchronize()``, ``empty_cache()`` and deleting a ``MemPool`` release it.
- Transfers cannot be captured in an XPU graph.

TODO: a device-side wait on a host value (like ``cuStreamWaitValue32``) needs a
SYCL extension; with it the host-task thread would not be held.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Any, cast

import torch

from ._stream_ordering import _HostFn, _NUM_SLOTS, _StreamOrdering


class _XPUStreamOrdering(_StreamOrdering):
    """Orders transfers on one XPU stream with SYCL host tasks."""

    _backend = "XPU"

    def __init__(self, stream: torch.Stream) -> None:
        super().__init__(stream)
        self._done = [threading.Event() for _ in range(_NUM_SLOTS)]

    def _capturing(self) -> bool:
        if self._stream.is_capturing():
            raise RuntimeError("XPU stream transfers cannot be captured in a graph")
        return False

    def _reset(self, slot: int) -> None:
        self._done[slot].clear()

    def _complete(self, slot: int) -> None:
        self._done[slot].set()

    def _launch(self, callback: Any, slot: int) -> Any:
        done = self._done[slot]

        # Runs on a SYCL host-task thread and must not call SYCL. Waiting on
        # the event releases the GIL.
        @_HostFn
        def hold(_: int) -> None:
            callback(None)
            done.wait()

        fn = cast(int, ctypes.cast(hold, ctypes.c_void_p).value)
        torch._C._xpu_launchHostFunc(self._stream.native_handle, fn, 0)
        return callback, hold
