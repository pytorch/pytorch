# Owner(s): ["oncall: distributed"]

from __future__ import annotations

import asyncio
import ctypes
import gc
import importlib
import itertools
import os
import threading
import unittest
import weakref
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest import mock

from test_transport_ibverbs_connection import (
    _Context,
    _CQ,
    _Device,
    _FakeIBVerbs,
    _PD,
    _QP,
)
from transport_test_utils import rdma_device, TransportTestMixin

import torch
from torch.distributed._transport import _registry, new_transport
from torch.distributed._transport.ibverbs import _progress, _transport, IBVerbsTransport
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class _WC:
    def __init__(self, wr_id: int, status: int = 0) -> None:
        self.wr_id = wr_id
        self.status = status

    def raise_for_status(self) -> None:
        if self.status != 0:
            raise RuntimeError(f"fake CQE error status={self.status}")


class _DataCQ(_CQ):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.completions: list[_WC] = []
        self.hold = False
        self.held: list[_WC] = []
        self.in_flight = 0

    def push(self, wc: _WC) -> None:
        with self._lock:
            (self.held if self.hold else self.completions).append(wc)

    def release(self) -> None:
        with self._lock:
            self.hold = False
            self.completions.extend(self.held)
            self.held.clear()

    def poll(self, count: int) -> list[_WC]:
        with self._lock:
            if self.closed:
                raise RuntimeError("polled closed CQ")
            out = self.completions[:count]
            del self.completions[:count]
            self.in_flight = max(0, self.in_flight - len(out))
            return out

    def close(self) -> None:
        with self._lock:
            self.closed = True


class _DataQP(_QP):
    def __init__(
        self, cq: _DataCQ, ib: _DataIBVerbs, *, max_send_wr: int = 128
    ) -> None:
        super().__init__(cq, ib)
        self.max_send_wr = max_send_wr
        self.max_observed_in_flight = 0

    def post_send(self, requests: SimpleNamespace | list[SimpleNamespace]) -> None:
        wrs = requests if isinstance(requests, list) else [requests]
        with self.cq._lock:
            if self.cq.in_flight + len(wrs) > self.max_send_wr:
                raise OSError("send queue overflow: ENOMEM")
            self.cq.in_flight += len(wrs)
            self.max_observed_in_flight = max(
                self.max_observed_in_flight, self.cq.in_flight
            )
        for wr in wrs:
            local = wr.sg_list[0]
            if wr.opcode == self._ib.WROpcode.RDMA_WRITE:
                ctypes.memmove(wr.remote_addr, local.addr, local.length)
            elif wr.opcode == self._ib.WROpcode.RDMA_READ:
                ctypes.memmove(local.addr, wr.remote_addr, local.length)
            if wr.send_flags & self._ib.SendFlags.SIGNALED:
                status = self._ib.next_wc_status
                self._ib.next_wc_status = 0
                self.cq.push(_WC(wr.wr_id, status=status))


class _MR:
    _next_key = itertools.count(101)

    def __init__(self, tensor: torch.Tensor) -> None:
        key = next(_MR._next_key)
        self.addr = int(tensor.data_ptr())
        self.length = tensor.numel() * tensor.element_size()
        self.lkey = key
        self.rkey = key + 1000
        self.closed = False

    def sge(self, length: int | None = None, offset: int = 0) -> SimpleNamespace:
        size = self.length - offset if length is None else length
        return SimpleNamespace(addr=self.addr + offset, length=size, lkey=self.lkey)

    def close(self) -> None:
        self.closed = True


class _DataPD(_PD):
    def create_qp(self, init: SimpleNamespace) -> _DataQP:
        return _DataQP(init.send_cq, self._ib, max_send_wr=init.max_send_wr)


class _DataContext(_Context):
    def alloc_pd(self) -> _DataPD:
        return _DataPD(self._ib)

    def create_cq(self, depth: int) -> _DataCQ:
        return _DataCQ()


class _DataDevice(_Device):
    def open(self) -> _DataContext:
        return _DataContext(
            self._ib,
            max_qp_rd_atom=self._max_qp_rd_atom,
            max_cqe=self._max_cqe,
        )


class _DataIBVerbs(_FakeIBVerbs):
    SendFlags = SimpleNamespace(SIGNALED=1)
    WROpcode = SimpleNamespace(RDMA_WRITE=0, RDMA_READ=4)

    def __init__(self, *, max_qp_rd_atom: int = 16, max_cqe: int = 4096) -> None:
        super().__init__(max_qp_rd_atom=max_qp_rd_atom, max_cqe=max_cqe)
        self.device = _DataDevice(
            "fake_hca0", self, max_qp_rd_atom=max_qp_rd_atom, max_cqe=max_cqe
        )
        self.next_wc_status = 0

    def get_device_list(self) -> list[_DataDevice]:
        return [self.device]

    def reg_tensor(self, pd: _DataPD, tensor: torch.Tensor, access: int) -> _MR:
        return _MR(tensor)

    def SendWR(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)


class TestIBVerbsTransport(TransportTestMixin, TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        self.ibverbs = _DataIBVerbs()
        self._patch = mock.patch.object(
            _transport, "_load_ibverbs", return_value=self.ibverbs
        )
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()
        super().tearDown()

    def _make_transport(self, **kwargs: Any) -> IBVerbsTransport:
        kwargs.setdefault("host", "127.0.0.1")
        transport = IBVerbsTransport(**kwargs)
        self.addCleanup(transport.close)
        return transport

    def make_transport_pair(self) -> tuple[IBVerbsTransport, IBVerbsTransport]:
        first = self._make_transport()
        second = self._make_transport()
        self.assertEqual(first.connect(second.bind()), 0)
        return first, second

    def test_supported_and_entry_point(self) -> None:
        self.assertTrue(IBVerbsTransport.supported())
        with mock.patch.object(
            _transport, "_load_ibverbs", side_effect=RuntimeError("missing")
        ):
            self.assertFalse(IBVerbsTransport.supported())

        cls = importlib.import_module(
            "torch.distributed._transport.ibverbs"
        ).IBVerbsTransport
        self.assertIs(cls, IBVerbsTransport)
        ep = SimpleNamespace(name="ibverbs", load=lambda: cls)
        with (
            mock.patch.dict(_registry._registered_transports, clear=True),
            mock.patch.object(_registry, "_iter_entry_points", return_value=iter([ep])),
        ):
            transport = new_transport("ibverbs", host="127.0.0.1")
            self.addCleanup(transport.close)
            self.assertIsInstance(transport, IBVerbsTransport)
            self.assertEqual(transport.peer_id, transport._engine_id)

    def test_validation(self) -> None:
        for bad_port in (0, 256):
            with self.assertRaisesRegex(
                ValueError, "ib_port must be between 1 and 255"
            ):
                self._make_transport(ib_port=bad_port)
        with self.assertRaisesRegex(ValueError, "host cannot be empty"):
            self._make_transport(host="")

        first, second = self.make_transport_pair()
        mem = first.register_memory(torch.arange(8, dtype=torch.uint8))
        rem = second.register_memory(
            torch.zeros(8, dtype=torch.uint8)
        ).to_remote_buffer()
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            second.unregister_memory(mem)
        with self.assertRaisesRegex(TypeError, "from this transport"):
            second.write(mem.to_view(), rem)

    def test_self_connect_and_unconnected_peer(self) -> None:
        first, stranger = self._make_transport(), self._make_transport()
        self.assertEqual(first.connect(first.bind()), 0)
        src = torch.arange(32, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        src_view = first.register_memory(src).to_view()
        self.assertEqual(
            first.write(src_view, first.register_memory(dst).to_remote_buffer()), 0
        )
        self.assertEqual(dst, src)
        stranger_rem = stranger.register_memory(
            torch.zeros_like(src)
        ).to_remote_buffer()
        with self.assertRaisesRegex(ValueError, "unconnected peer"):
            first.write(src_view, stranger_rem)

    def test_cqe_error_and_send_wr_failure_cleanup(self) -> None:
        first, second = self.make_transport_pair()
        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        mem = first.register_memory(src)
        view = mem.to_view()
        rem = second.register_memory(dst).to_remote_buffer()

        with mock.patch.object(
            self.ibverbs, "SendWR", side_effect=RuntimeError("bad wr")
        ):
            with self.assertRaisesRegex(RuntimeError, "bad wr"):
                first.write(view, rem)
        self.assertFalse(
            first._progress.has_pending_for_registration(mem._registration)
        )
        first.unregister_memory(mem)

        view = first.register_memory(src).to_view()
        self.ibverbs.next_wc_status = 12
        with self.assertRaisesRegex(RuntimeError, "RDMA completion failed"):
            first.write(view, rem)
        peer = first._conn.get_peer(second.peer_id)
        if peer is None:
            raise AssertionError("expected peer")
        self.assertEqual(peer.qp.state, self.ibverbs.QPState.ERR)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            first.write(view, rem)

        # Calling cancel_unposted after _fail_peer already claimed the transfer
        # must be a safe no-op (no InvalidStateError).
        stale = first._progress.register_transfer(
            peer, mem._registration, view, cuda_device=None, timeout=5.0
        )
        if stale is None:
            raise AssertionError("expected transfer")
        first._progress._fail_peer(peer, RuntimeError("boom"))
        first._progress.cancel_unposted(stale, RuntimeError("post failed"))
        self.assertTrue(stale.future.done())

    def test_unregister_memory_guards_and_live_retention(self) -> None:
        first, second = self.make_transport_pair()
        peer = first._conn.get_peer(second.peer_id)
        if peer is None:
            raise AssertionError("expected peer")
        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        mem = first.register_memory(src)
        alias = first.register_memory(src)
        rem = second.register_memory(dst).to_remote_buffer()

        with mock.patch.object(
            first,
            "_cuda_stream_transfers",
            return_value=[SimpleNamespace(local=mem.to_view())],
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA stream"):
                first.unregister_memory(mem)

        peer.send_cq.hold = True
        try:
            work = first.write(mem.to_view(), rem, async_op=True)
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                first.unregister_memory(mem)
        finally:
            peer.send_cq.release()
        work.wait(timedelta(seconds=5))

        first.unregister_memory(mem)
        self.assertTrue(mem._registration.mr.closed)
        first.unregister_memory(mem)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            alias.to_view()

        retained = IBVerbsTransport(host="127.0.0.1")
        ref = weakref.ref(retained)
        try:
            retained.register_memory(src)
            del retained
            gc.collect()
            owner = ref()
            self.assertIsNotNone(owner)
            self.assertIn(owner, _transport._live_transports)
            owner.unregister_memory(owner.register_memory(src))
            self.assertNotIn(owner, _transport._live_transports)
            owner.close()
            del owner
            gc.collect()
            self.assertIsNone(ref())
        finally:
            if (owner := ref()) is not None:
                owner.close()

    def test_close_ordering_timeout_and_callback_guard(self) -> None:
        first, second = self.make_transport_pair()
        peer = first._conn.get_peer(second.peer_id)
        if peer is None:
            raise AssertionError("expected peer")
        src = torch.arange(16, dtype=torch.uint8)
        view = first.register_memory(src).to_view()
        rem = second.register_memory(torch.zeros_like(src)).to_remote_buffer()

        with mock.patch.object(first, "_close_cuda_streams") as close_streams:
            with self.assertRaisesRegex(ValueError, "timeout"):
                first.close(timeout=-1.0)
            close_streams.assert_not_called()

        peer.send_cq.hold = True
        try:
            work = first.write(view, rem, async_op=True, timeout=0.05)
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                work.wait()
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                first.close(timeout=0.05)
            self.assertFalse(first._closed)
        finally:
            peer.send_cq.release()
        first.close(timeout=5.0)
        self.assertTrue(first._closed)
        asyncio.run(second.close_async(timeout=5.0))
        self.assertTrue(second._closed)

        # _close_cuda_streams() runs while open; callback close() fails fast.
        a, b = self.make_transport_pair()
        a_view = a.register_memory(src).to_view()
        b_dst = torch.zeros_like(src)
        b_rem = b.register_memory(b_dst).to_remote_buffer()
        a_peer = a._conn.get_peer(b.peer_id)
        if a_peer is None:
            raise AssertionError("expected peer")
        cb_errors: list[BaseException] = []
        cb_done = threading.Event()
        a_peer.send_cq.hold = True
        try:
            cb_work = a.write(a_view, b_rem, async_op=True)

            def on_done(_fut: Any) -> None:
                try:
                    a.close(timeout=5.0)
                except BaseException as exc:
                    cb_errors.append(exc)
                finally:
                    cb_done.set()

            cb_work.get_future().add_done_callback(on_done)
        finally:
            a_peer.send_cq.release()
        self.assertTrue(cb_done.wait(timeout=5.0))
        self.assertEqual(len(cb_errors), 1)
        self.assertRegex(str(cb_errors[0]), "completion callback")

        observed_closing: list[bool] = []
        orig_close_streams = a._close_cuda_streams

        def drain_and_submit() -> None:
            observed_closing.append(a._closing)
            self.assertEqual(a.write(a_view, b_rem), 0)
            orig_close_streams()

        with mock.patch.object(a, "_close_cuda_streams", side_effect=drain_and_submit):
            a.close(timeout=5.0)
        self.assertEqual(observed_closing, [False])
        self.assertEqual(b_dst, src)

    def test_cuda_read_flushes_gpudirect_writes(self) -> None:
        first, second = self.make_transport_pair()
        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        src_rem = second.register_memory(src).to_remote_buffer()
        dst_mem = first.register_memory(dst)
        dst_mem._registration.device_index = 0
        fake_cuda = mock.Mock()
        with (
            mock.patch.object(_progress, "_load_ibverbs_cuda", return_value=fake_cuda),
            mock.patch.object(_progress, "_bind_cuda_device") as bind_device,
        ):
            self.assertEqual(first.read(dst_mem.to_mutable_view(), src_rem), 0)
        bind_device.assert_called_once_with(0)
        fake_cuda.flush_gpudirect_writes.assert_called_once_with()
        self.assertEqual(dst, src)

    def _run_slot_blocked(
        self,
        transport: IBVerbsTransport,
        cq: _DataCQ,
        submit_fn: Any,
        on_waiting: Any,
    ) -> Any:
        waiting = threading.Event()
        orig_wait = transport._progress.wait_for_slot
        out: list[Any] = []

        def tracked(p: Any, depth: int, dl: float) -> None:
            waiting.set()
            orig_wait(p, depth, dl)

        def runner() -> None:
            try:
                out.append(submit_fn())
            except BaseException as exc:
                out.append(exc)

        with mock.patch.object(transport._progress, "wait_for_slot", tracked):
            t = threading.Thread(target=runner, daemon=True)
            t.start()
            try:
                self.assertTrue(waiting.wait(timeout=5.0))
                on_waiting(t)
                t.join(5.0)
            finally:
                cq.release()
                t.join(5.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(out), 1)
        return out[0]

    def test_send_queue_flow_control(self) -> None:
        a = self._make_transport(queue_depth=2)
        b = self._make_transport(queue_depth=2)
        a.connect(b.bind())
        peer = a._conn.get_peer(b.peer_id)
        if peer is None:
            raise AssertionError("expected peer")
        cq = peer.send_cq

        srcs = [torch.full((16,), i, dtype=torch.uint8) for i in range(12)]
        dsts = [torch.zeros(16, dtype=torch.uint8) for _ in range(12)]
        pairs = [
            (
                a.register_memory(s).to_view(),
                b.register_memory(d).to_remote_buffer(),
            )
            for s, d in zip(srcs, dsts)
        ]
        self.assertEqual(a.write_batch(pairs), 0)
        for src, dst in zip(srcs, dsts):
            self.assertEqual(dst, src)
        self.assertLessEqual(peer.qp.max_observed_in_flight, 2)

        view, rem = pairs[0]

        def submit() -> Any:
            return a.write(view, rem, async_op=True, timeout=5.0)

        cq.hold = True
        try:
            w1 = a.write(view, rem, async_op=True)
            w2 = a.write(view, rem, async_op=True)
            with self.assertRaisesRegex(TimeoutError, "send queue full"):
                a.write(view, rem, async_op=True, timeout=0.05)
            w3 = self._run_slot_blocked(a, cq, submit, lambda _t: cq.release())
            self.assertNotIsInstance(w3, BaseException)
            for w in (w1, w2, w3):
                w.wait()
            self.assertLessEqual(peer.qp.max_observed_in_flight, 2)

            cb_works: list[Any] = []
            cb_errors: list[BaseException] = []
            cb_done = threading.Event()
            cq.hold = True
            cb_trigger = a.write(view, rem, async_op=True)

            def on_done(_fut: Any) -> None:
                try:
                    cb_works.append(a.write(view, rem, async_op=True))
                    cb_works.append(a.write(view, rem, async_op=True))
                    a.write(view, rem, async_op=True, timeout=5.0)
                except BaseException as exc:
                    cb_errors.append(exc)
                finally:
                    cb_done.set()

            cb_trigger.get_future().add_done_callback(on_done)
            cq.release()
            self.assertTrue(cb_done.wait(timeout=5.0))
            self.assertEqual(len(cb_works), 2)
            self.assertEqual(len(cb_errors), 1)
            self.assertIsInstance(cb_errors[0], RuntimeError)
            self.assertRegex(str(cb_errors[0]), "completion callback")
            for w in cb_works:
                w.wait()

            cq.hold = True
            a.write(view, rem, async_op=True)
            a.write(view, rem, async_op=True)
            close_res: list[Any] = []

            def close_while_held(waiter: threading.Thread) -> None:
                def run_close() -> None:
                    try:
                        a.close(timeout=5.0)
                    except BaseException as exc:
                        close_res.append(exc)
                    else:
                        close_res.append(None)

                ct = threading.Thread(target=run_close, daemon=True)
                ct.start()
                try:
                    waiter.join(5.0)
                    self.assertFalse(waiter.is_alive())
                finally:
                    cq.release()
                    ct.join(5.0)
                self.assertFalse(ct.is_alive())

            err = self._run_slot_blocked(a, cq, submit, close_while_held)
            self.assertEqual(close_res, [None])
            self.assertIsInstance(err, RuntimeError)
            self.assertRegex(str(err), "closed")
        finally:
            cq.release()

    def test_closed_replaced_peer_settles_pending_transfers(self) -> None:
        first = self._make_transport(queue_depth=1)
        second = self._make_transport(queue_depth=1)
        url_first = first.bind()
        self.assertEqual(second.connect(url_first), 0)

        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        mem = first.register_memory(src)
        view = mem.to_view()
        rem = second.register_memory(dst).to_remote_buffer()
        old_peer = first._conn.get_peer(second.peer_id)
        second_peer = second._conn.get_peer(first.peer_id)
        if old_peer is None or second_peer is None:
            raise AssertionError("expected connected peers")

        old_cq = old_peer.send_cq
        old_cq.hold = True
        try:
            work = first.write(view, rem, async_op=True, timeout=5.0)

            def replace_peer(_waiter: threading.Thread) -> None:
                second_peer.mark_failed(RuntimeError("remote boom"), ib=second._ib)
                self.assertEqual(second.connect(url_first), 0)
                self.assertTrue(old_peer.closed)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    work.wait(timedelta(seconds=5))

            res = self._run_slot_blocked(
                first,
                old_cq,
                lambda: first.write(view, rem, async_op=True, timeout=5.0),
                replace_peer,
            )
            self.assertNotIsInstance(res, BaseException)
            res.wait(timedelta(seconds=5))
            self.assertEqual(dst, src)
        finally:
            old_cq.release()

        first.unregister_memory(mem)
        first.close(timeout=5.0)
        self.assertTrue(first._closed)


def _has_real_ibverbs() -> bool:
    if os.environ.get("TORCH_TEST_IBVERBS") != "1":
        return False
    if not IBVerbsTransport.supported():
        return False
    try:
        ib = _transport._load_ibverbs()
        hca = rdma_device(0)
        devices = ib.get_device_list()
        dev = (
            next((d for d in devices if d.name == hca), None)
            if hca is not None
            else devices[0]
        )
        if dev is None:
            return False
        with dev.open() as ctx:
            return int(getattr(ctx.query_port(1), "state", 4)) == 4
    except Exception:
        return False


_HAS_REAL_IBVERBS = _has_real_ibverbs()


@unittest.skipUnless(
    _HAS_REAL_IBVERBS, "requires TORCH_TEST_IBVERBS=1 and an active RDMA port"
)
class TestIBVerbsHardwareCPU(TransportTestMixin, TestCase):
    hw_classification = HardwareClassification.CPU

    def make_transport_pair(self) -> tuple[IBVerbsTransport, IBVerbsTransport]:
        first = IBVerbsTransport(hca=rdma_device(0), host="127.0.0.1")
        self.addCleanup(first.close)
        second = IBVerbsTransport(hca=rdma_device(1), host="127.0.0.1")
        self.addCleanup(second.close)
        self.assertEqual(first.connect(second.bind()), 0)
        return first, second


@unittest.skipUnless(
    _HAS_REAL_IBVERBS, "requires TORCH_TEST_IBVERBS=1 and an active RDMA port"
)
@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestIBVerbsHardwareCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_cuda_round_trip(self) -> None:
        first = IBVerbsTransport("cuda:0", hca=rdma_device(0), host="127.0.0.1")
        self.addCleanup(first.close)
        second = IBVerbsTransport("cuda:0", hca=rdma_device(1), host="127.0.0.1")
        self.addCleanup(second.close)
        self.assertEqual(first.connect(second.bind()), 0)
        src = torch.arange(4096, dtype=torch.int32, device="cuda:0")
        dst = torch.zeros_like(src)
        read_back = torch.zeros_like(src)
        try:
            src_mem = first.register_memory(src)
            dst_mem = second.register_memory(dst)
            read_mem = first.register_memory(read_back)
        except RuntimeError as exc:
            if "GPUDirect registration failed" in str(exc):
                self.skipTest(f"GPUDirect registration unavailable: {exc}")
            raise
        torch.cuda.synchronize("cuda:0")
        self.assertEqual(first.write(src_mem.to_view(), dst_mem.to_remote_buffer()), 0)
        self.assertEqual(
            first.read(read_mem.to_mutable_view(), dst_mem.to_remote_buffer()), 0
        )
        self.assertEqual(dst, src)
        self.assertEqual(read_back, src)


if __name__ == "__main__":
    run_tests()
