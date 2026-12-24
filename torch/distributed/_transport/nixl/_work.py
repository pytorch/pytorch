from __future__ import annotations

import asyncio
import threading
import time
from datetime import timedelta
from typing import Any, TYPE_CHECKING

import torch
from torch.distributed import Work

from .._work import _validate_timeout


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._memory import _StorageRegistration, NIXLMemoryView
    from ._transport import _NIXLBatchState, NIXLTransport


# Registered memory can still receive remote DMA after the last local transfer.
# Retain its owner until explicit unregister/close, not merely Work completion.
_live_transports: set[NIXLTransport] = set()


class _PollingWork(Work):
    """Work that resolves a future from backend status checks.

    Subclasses implement a nonblocking, thread-safe ``_poll`` and record a
    terminal error in ``_error``. A failed status query must not report completion
    unless it establishes that the backend has stopped accessing memory.
    """

    def __init__(self, timeout: float | None = None) -> None:
        super().__init__()
        _validate_timeout(timeout)
        self._timeout = timeout
        self._error: BaseException | None = None
        self._future: torch.futures.Future[Any] | None = None
        self._future_lock = threading.Lock()
        self._future_completed = False
        self._progress_task: asyncio.Task[None] | None = None

    def _poll(self) -> bool:
        raise NotImplementedError

    def _resolve_future(self, future: torch.futures.Future[Any]) -> None:
        if self._error is None:
            future.set_result([])
        else:
            error = self._error
            if not isinstance(error, Exception):
                error = RuntimeError(str(error))
            future.set_exception(error)

    def is_completed(self) -> bool:
        if not self._poll():
            return False
        with self._future_lock:
            future = self._future if not self._future_completed else None
            if future is not None:
                self._future_completed = True
        # Future callbacks may synchronously call is_completed()/get_future() again.
        # Notify outside _future_lock to avoid deadlocking on that reentrancy.
        if future is not None:
            self._resolve_future(future)
        return True

    def wait(self, timeout: timedelta = timedelta(0)) -> bool:
        seconds = timeout.total_seconds()
        _validate_timeout(seconds)
        seconds = seconds or self._timeout
        deadline = None if seconds is None else time.monotonic() + seconds
        while not self.is_completed():
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    "transport wait timed out; operation remains pending"
                )
            # Yielding alone would immediately poll again and consume a CPU core.
            time.sleep(0.001)
        if self._error is not None:
            raise self._error
        return True

    def is_success(self) -> bool:
        return self.is_completed() and self._error is None

    def exception(self) -> BaseException | None:
        return self._error if self.is_completed() else None

    async def _drive_future(self) -> None:
        while not self.is_completed():
            await asyncio.sleep(0.001)

    def get_future(self) -> torch.futures.Future[list[torch.Tensor]]:
        completed = self._poll()
        notify = False
        with self._future_lock:
            if self._future is None:
                self._future = torch.futures.Future()
            future = self._future
            if completed and not self._future_completed:
                self._future_completed = True
                notify = True
        if notify:
            self._resolve_future(future)
        if not completed:
            loop = asyncio.get_running_loop()
            if self._progress_task is None or self._progress_task.done():
                self._progress_task = loop.create_task(self._drive_future())
        return future

    def result(self) -> list[torch.Tensor]:
        self.wait()
        return []

    def synchronize(self) -> None:
        self.wait()


class _NIXLWork(_PollingWork):
    def __init__(
        self,
        transport: NIXLTransport,
        views: list[NIXLMemoryView],
        timeout: float | None,
        storages: Sequence[_StorageRegistration] = (),
        *,
        batch_state: _NIXLBatchState | None = None,
    ) -> None:
        super().__init__(timeout)
        self._transport = transport
        self._views = views
        self._storages = tuple(storages)
        self._batch_state = batch_state
        self._descriptors: Any = None
        self._handle: Any = None
        self._state = "PROC"
        self._done = False

    def _poll(self) -> bool:
        if self._done:
            return True
        transport = self._transport
        if not transport._operation_lock.acquire(blocking=False):
            return False
        try:
            return self._poll_locked()
        finally:
            transport._release_operation_lock()

    def _poll_locked(self) -> bool:
        if self._done:
            return True
        transport = self._transport
        if self._state == "PROC":
            try:
                self._state = transport._agent.check_xfer_state(self._handle)
            except BaseException as error:
                if self._error is None:
                    self._error = error.with_traceback(None)
                # NIXL raises nixlNotPostedError when transfer() failed before
                # posting; treat it as terminal so wait()/close() do not hang.
                if type(error).__name__ != "nixlNotPostedError":
                    return False
                self._state = "ERR"
        if self._state == "PROC":
            return False
        if self._state != "DONE" and self._error is None:
            self._error = RuntimeError(f"NIXL transfer failed: {self._state}")
        batch_state = self._batch_state
        if batch_state is None:
            try:
                transport._agent.release_xfer_handle(self._handle)
                transport._transfers.pop(id(self))
            except BaseException as error:
                # Keep unreleased handles for close; disallow new requests so
                # an old Work's identity cannot be reused as a new handle key.
                # This is a one-way shutdown latch: close may be retried, but
                # the transport must never accept new transfers after this error.
                transport._closing = True
                if self._error is None:
                    self._error = error.with_traceback(None)
        transport._pending.pop(id(self))
        release_abandoned = False
        if batch_state is not None:
            self._batch_state = None
            release_abandoned = batch_state._on_work_done_locked(self)
        # Lock-free readers use the recorded error and finalized bookkeeping.
        # Publish completion last; completed Works are never reset.
        try:
            if release_abandoned and batch_state is not None:
                transport._release_abandoned_locked(batch_state)
        finally:
            self._done = True
        # Completion ends this Work, not the lifetime of exposed registrations.
        # unregister_memory()/close() remove the transport's retention root.
        return True
