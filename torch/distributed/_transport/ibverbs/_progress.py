from __future__ import annotations

import importlib
import threading
import time
from concurrent.futures import Future as _ThreadFuture
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import torch

from .._work import _FutureWork


if TYPE_CHECKING:
    from ._connection import _Peer
    from ._memory import _Registration


_ibverbs_cuda: Any = None


def _load_ibverbs_cuda() -> Any:
    global _ibverbs_cuda
    if _ibverbs_cuda is None:
        try:
            _ibverbs_cuda = importlib.import_module("ibverbs.cuda")
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "ibverbs CUDA support requires 'ibverbs.cuda' from rdma4py"
            ) from error
    return _ibverbs_cuda


def _bind_cuda_device(device_index: int) -> None:
    # Force cudaSetDevice so a fresh progress thread binds a CUDA driver context
    # even for device 0 (torch.cuda.device(0) short-circuits on cur_device == 0,
    # leaving cuCtxGetCurrent() NULL and failing cuFlushGPUDirectRDMAWrites).
    set_dev = getattr(torch._C, "_cuda_setDevice", None)
    if set_dev is not None:
        set_dev(device_index)
    else:
        torch.cuda.set_device(device_index)


def _wc_error(peer_id: str, wc: Any) -> Exception:
    raise_for_status = getattr(wc, "raise_for_status", None)
    if callable(raise_for_status):
        try:
            raise_for_status()
        except Exception as error:
            return RuntimeError(f"RDMA completion failed on peer {peer_id}: {error}")
    status = getattr(wc, "status", None)
    return RuntimeError(f"RDMA completion failed on peer {peer_id} (status={status})")


@dataclass(eq=False)
class _InFlightTransfer:
    wr_id: int
    future: _ThreadFuture[None]
    work: _FutureWork
    peer: _Peer
    registration: _Registration
    retained_view: Any
    cuda_device: int | None


class _ProgressEngine:
    """Drives send-CQ completions and settles ``_FutureWork`` objects.

    Polls active peer completion queues on a dedicated daemon thread and sleeps
    on a condition variable when no transfers are in flight.
    """

    def __init__(self, ib: Any) -> None:
        self._ib = ib
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._slot_cv = threading.Condition(self._lock)
        self._transfers: dict[int, _InFlightTransfer] = {}
        self._flushing: set[_InFlightTransfer] = set()
        self._peer_counts: dict[_Peer, int] = {}
        self._next_wr_id = 1
        self._woken = False
        self._closing = False
        self._stopped = False
        self._thread: threading.Thread | None = None

    def _ensure_started_locked(self) -> None:
        if self._thread is None and not self._stopped:
            thread = threading.Thread(
                target=self._run, name="ibverbs-progress", daemon=True
            )
            thread.start()
            self._thread = thread

    def _dec_peer_locked(self, peer: _Peer, count: int = 1) -> None:
        remaining = self._peer_counts.get(peer, 0) - count
        if remaining <= 0:
            self._peer_counts.pop(peer, None)
        else:
            self._peer_counts[peer] = remaining
        self._slot_cv.notify_all()

    def register_transfer(
        self,
        peer: _Peer,
        registration: _Registration,
        view: Any,
        *,
        cuda_device: int | None,
        timeout: float | None,
        queue_depth: int | None = None,
    ) -> _InFlightTransfer | None:
        with self._lock:
            if self._stopped or self._closing:
                raise RuntimeError("transport is closed")
            if (
                queue_depth is not None
                and self._peer_counts.get(peer, 0) >= queue_depth
            ):
                return None
            self._ensure_started_locked()
            future: _ThreadFuture[None] = _ThreadFuture()
            wr_id = self._next_wr_id
            self._next_wr_id += 1
            transfer = _InFlightTransfer(
                wr_id=wr_id,
                future=future,
                work=_FutureWork(future, timeout),
                peer=peer,
                registration=registration,
                retained_view=view,
                cuda_device=cuda_device,
            )
            self._transfers[wr_id] = transfer
            self._peer_counts[peer] = self._peer_counts.get(peer, 0) + 1
            return transfer

    def wait_for_slot(self, peer: _Peer, queue_depth: int, deadline: float) -> None:
        with self._lock:
            while (
                not self._stopped
                and not self._closing
                and not peer.failed
                and not peer.closed
                and self._peer_counts.get(peer, 0) >= queue_depth
            ):
                if self._thread is threading.current_thread():
                    raise RuntimeError(
                        "cannot wait for send-queue slot from a completion callback"
                    )
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("send queue full: transfer timed out")
                self._slot_cv.wait(timeout=rem)

    def begin_close(self) -> None:
        with self._lock:
            self._closing = True
            self._slot_cv.notify_all()

    def notify_posted(self) -> None:
        with self._lock:
            self._woken = True
            self._cv.notify()

    def cancel_unposted(
        self, transfer: _InFlightTransfer, error: BaseException
    ) -> None:
        with self._lock:
            claimed = self._transfers.pop(transfer.wr_id, None) is not None
            if claimed:
                self._dec_peer_locked(transfer.peer)
        if claimed:
            transfer.future.set_exception(error)

    def has_pending_for_registration(self, registration: _Registration) -> bool:
        with self._lock:
            return any(
                t.registration is registration for t in self._transfers.values()
            ) or any(t.registration is registration for t in self._flushing)

    def pending_works(self) -> list[_FutureWork]:
        with self._lock:
            return [
                *(t.work for t in self._transfers.values()),
                *(t.work for t in self._flushing),
            ]

    def _flush_cuda_device(self, device_index: int) -> None:
        ib_cuda = _load_ibverbs_cuda()
        _bind_cuda_device(device_index)
        ib_cuda.flush_gpudirect_writes()

    def _fail_peer(self, peer: _Peer, error: Exception) -> None:
        peer.mark_failed(error, ib=self._ib)
        with peer.lock:
            cq = peer.send_cq
            if not peer.closed and cq is not None:
                try:
                    while cq.poll(64):
                        pass
                except Exception:
                    pass
        to_fail: list[_InFlightTransfer] = []
        with self._lock:
            self._peer_counts.pop(peer, None)
            self._slot_cv.notify_all()
            for wr_id, transfer in list(self._transfers.items()):
                if transfer.peer is peer:
                    del self._transfers[wr_id]
                    to_fail.append(transfer)
        for transfer in to_fail:
            transfer.future.set_exception(error)

    def _handle_cqes(self, peer: _Peer, wcs: list[Any]) -> None:
        ok_ids: list[int] = []
        failed_wc: Any = None
        for wc in wcs:
            if getattr(wc, "status", 0) != 0:
                failed_wc = wc
                break
            wr_id = getattr(wc, "wr_id", None)
            if wr_id is not None:
                ok_ids.append(wr_id)

        ready: list[_InFlightTransfer] = []
        cuda_reads: list[_InFlightTransfer] = []
        if ok_ids:
            with self._lock:
                claimed_count = 0
                for wr_id in ok_ids:
                    transfer = self._transfers.pop(wr_id, None)
                    if transfer is None:
                        continue
                    claimed_count += 1
                    if transfer.cuda_device is None:
                        ready.append(transfer)
                    else:
                        self._flushing.add(transfer)
                        cuda_reads.append(transfer)
                if claimed_count:
                    self._dec_peer_locked(peer, claimed_count)

        for transfer in ready:
            transfer.future.set_result(None)

        if cuda_reads:
            flush_errors: dict[int, Exception | None] = {}
            for dev_idx in {
                t.cuda_device for t in cuda_reads if t.cuda_device is not None
            }:
                try:
                    self._flush_cuda_device(dev_idx)
                    flush_errors[dev_idx] = None
                except Exception as flush_error:
                    flush_errors[dev_idx] = flush_error
            with self._lock:
                self._flushing.difference_update(cuda_reads)
            for transfer in cuda_reads:
                err = (
                    flush_errors.get(transfer.cuda_device)
                    if transfer.cuda_device is not None
                    else None
                )
                if err is None:
                    transfer.future.set_result(None)
                else:
                    transfer.future.set_exception(err)

        if failed_wc is not None:
            self._fail_peer(peer, _wc_error(peer.engine_id, failed_wc))

    def _run(self) -> None:
        delay = 0.0
        while True:
            with self._lock:
                while not self._stopped and not self._transfers:
                    delay = 0.0
                    self._woken = False
                    self._cv.wait()
                if self._stopped:
                    return
                if self._woken:
                    self._woken = False
                    delay = 0.0
                elif delay > 0.0:
                    self._cv.wait(timeout=delay)
                    if self._stopped:
                        return
                    if self._woken:
                        self._woken = False
                        delay = 0.0
                active_peers = list(self._peer_counts)

            progressed = False
            for peer in active_peers:
                poll_error: Exception | None = None
                wcs: list[Any] | None = None
                with peer.lock:
                    cq = peer.send_cq
                    if peer.failed:
                        poll_error = peer.error or RuntimeError(
                            f"peer {peer.engine_id} failed"
                        )
                    elif peer.closed or cq is None:
                        poll_error = RuntimeError(
                            f"peer {peer.engine_id} connection closed"
                        )
                    else:
                        try:
                            wcs = cq.poll(64)
                        except Exception as error:
                            poll_error = error
                if poll_error is not None:
                    self._fail_peer(peer, poll_error)
                    progressed = True
                elif wcs:
                    progressed = True
                    self._handle_cqes(peer, wcs)

            if progressed:
                delay = 0.0
            else:
                delay = 1e-6 if delay == 0.0 else min(delay * 2, 1e-3)

    def check_not_on_progress_thread(self) -> None:
        with self._lock:
            if self._thread is threading.current_thread():
                raise RuntimeError(
                    "cannot close ibverbs transport from a completion callback"
                )

    def stop(self) -> None:
        with self._lock:
            if self._thread is threading.current_thread():
                raise RuntimeError(
                    "cannot close ibverbs transport from a completion callback"
                )
            self._closing = True
            self._stopped = True
            self._cv.notify_all()
            self._slot_cv.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join()
        with self._lock:
            self._thread = None
