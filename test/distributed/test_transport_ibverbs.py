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
from pathlib import Path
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
from torch.distributed._transport.ibverbs import (
    _connection,
    _progress,
    _transport,
    IBVerbsTransport,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class _WC:
    def __init__(
        self,
        wr_id: int,
        status: int = 0,
        *,
        qp: _DataQP | None = None,
        wr_count: int = 1,
    ) -> None:
        self.wr_id = wr_id
        self.status = status
        self._qp = qp
        self._wr_count = wr_count

    def raise_for_status(self) -> None:
        if self.status != 0:
            raise RuntimeError(f"fake CQE error status={self.status}")


class _DataCQ(_CQ):
    def __init__(self, depth: int = 128) -> None:
        super().__init__(depth)
        self._lock = threading.Lock()
        self.completions: list[_WC] = []
        self.hold = False
        self.held: list[_WC] = []

    def push(self, wc: _WC) -> None:
        with self._lock:
            if len(self.completions) + len(self.held) >= self.depth:
                raise MemoryError(f"CQ overflow: depth={self.depth}")
            (self.held if self.hold else self.completions).append(wc)

    def release(self) -> None:
        with self._lock:
            self.hold = False
            self.completions.extend(self.held)
            self.held.clear()

    def poll(self, count: int) -> list[_WC]:
        with self._lock:
            out = self.completions[:count]
            del self.completions[:count]
        for wc in out:
            if wc._qp is not None:
                wc._qp._release_sq(wc._wr_count)
        return out


class _DataQP(_QP):
    def __init__(
        self, cq: _DataCQ, ib: _DataIBVerbs, *, max_send_wr: int = 128
    ) -> None:
        super().__init__(cq, ib, max_send_wr=max_send_wr)
        self._sq_lock = threading.Lock()
        self.in_flight = 0
        self._unsignaled = 0
        self.post_count = 0
        self.posted_batches: list[list[SimpleNamespace]] = []

    def _release_sq(self, count: int) -> None:
        with self._sq_lock:
            self.in_flight = max(0, self.in_flight - count)

    def post_send(self, requests: SimpleNamespace | list[SimpleNamespace]) -> None:
        wrs = requests if isinstance(requests, list) else [requests]
        if self.state == self._ib.QPState.ERR:
            raise RuntimeError("QP is in ERR state")
        with self._sq_lock:
            if self.in_flight + len(wrs) > self.max_send_wr:
                raise MemoryError(
                    f"SQ overflow: {self.in_flight} + {len(wrs)} > {self.max_send_wr}"
                )
            self.in_flight += len(wrs)
            self.post_count += 1
            self.posted_batches.append(list(wrs))
        for wr in wrs:
            self._unsignaled += 1
            local = wr.sg_list[0]
            if wr.opcode == self._ib.WROpcode.RDMA_WRITE:
                ctypes.memmove(wr.remote_addr, local.addr, local.length)
            elif wr.opcode == self._ib.WROpcode.RDMA_READ:
                ctypes.memmove(local.addr, wr.remote_addr, local.length)
            if wr.send_flags & self._ib.SendFlags.SIGNALED:
                status = self._ib.next_wc_status
                self._ib.next_wc_status = 0
                self.cq.push(
                    _WC(wr.wr_id, status=status, qp=self, wr_count=self._unsignaled)
                )
                self._unsignaled = 0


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
        qp = _DataQP(init.send_cq, self._ib, max_send_wr=init.max_send_wr)
        self.created_qps.append(qp)
        return qp


class _DataContext(_Context):
    def alloc_pd(self) -> _DataPD:
        return _DataPD(self._ib)

    def create_cq(self, depth: int) -> _DataCQ:
        return _DataCQ(depth)


class _DataDevice(_Device):
    def open(self) -> _DataContext:
        return _DataContext(
            self._ib,
            max_qp_rd_atom=self._max_qp_rd_atom,
            max_cqe=self._max_cqe,
            max_msg_sz=self._max_msg_sz,
        )


class _DataIBVerbs(_FakeIBVerbs):
    SendFlags = SimpleNamespace(SIGNALED=1)
    WROpcode = SimpleNamespace(RDMA_WRITE=0, RDMA_READ=4)

    def __init__(
        self,
        *,
        max_qp_rd_atom: int = 16,
        max_cqe: int = 4096,
        max_msg_sz: int = 1 << 30,
    ) -> None:
        super().__init__(
            max_qp_rd_atom=max_qp_rd_atom,
            max_cqe=max_cqe,
            max_msg_sz=max_msg_sz,
        )
        self.device = _DataDevice(
            "fake_hca0",
            self,
            max_qp_rd_atom=max_qp_rd_atom,
            max_cqe=max_cqe,
            max_msg_sz=max_msg_sz,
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

        target = "torch.distributed._transport.ibverbs:IBVerbsTransport"
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        if pyproject.is_file():
            self.assertIn(f'ibverbs = "{target}"', pyproject.read_text())
        mod_name, attr_name = target.split(":")
        cls = getattr(importlib.import_module(mod_name), attr_name)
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

    def test_validation_and_bare_cuda_device(self) -> None:
        with self.assertRaisesRegex(ValueError, "ib_port must be between 1 and 255"):
            self._make_transport(ib_port=0)
        with self.assertRaisesRegex(ValueError, "ib_port must be between 1 and 255"):
            self._make_transport(ib_port=257)
        with self.assertRaisesRegex(ValueError, "num_qps must be a positive integer"):
            self._make_transport(num_qps=0)
        with self.assertRaisesRegex(ValueError, "num_qps must be a positive integer"):
            self._make_transport(num_qps=2.5)
        with self.assertRaisesRegex(ValueError, "exceeds maximum"):
            self._make_transport(num_qps=2048)
        with self.assertRaisesRegex(
            ValueError, "stripe_threshold must be a positive integer"
        ):
            self._make_transport(stripe_threshold=0)
        with self.assertRaisesRegex(
            ValueError, "stripe_threshold must be a positive integer"
        ):
            self._make_transport(stripe_threshold=float("nan"))
        with self.assertRaisesRegex(ValueError, "host cannot be empty"):
            self._make_transport(host="")

        # num_qps > HCA max_cqe must fail cleanly and close context/PD.
        opened: list[_DataContext] = []
        pds: list[_DataPD] = []
        tiny_cqe = _DataIBVerbs(max_cqe=2)
        orig_open = tiny_cqe.device.open

        def track_open() -> _DataContext:
            ctx = orig_open()
            orig_alloc = ctx.alloc_pd

            def track_pd() -> _DataPD:
                pd = orig_alloc()
                pds.append(pd)
                return pd

            ctx.alloc_pd = track_pd  # type: ignore[method-assign]
            opened.append(ctx)
            return ctx

        tiny_cqe.device.open = track_open  # type: ignore[method-assign]
        with mock.patch.object(_transport, "_load_ibverbs", return_value=tiny_cqe):
            with self.assertRaisesRegex(ValueError, "exceeds HCA max_cqe"):
                self._make_transport(num_qps=4)
        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].closed)
        self.assertEqual(len(pds), 1)
        self.assertTrue(pds[0].closed)

        seen_devices: list[torch.device | None] = []

        def fake_select(devices: Any, device: Any, *, port: int = 1) -> Any:
            seen_devices.append(device)
            return devices[0]

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.current_device", return_value=2),
            mock.patch.object(
                _transport, "_select_rdma_device", side_effect=fake_select
            ),
        ):
            cuda_t = self._make_transport(device="cuda")
        self.assertEqual(seen_devices, [torch.device("cuda", 2)])
        self.assertEqual(cuda_t.device, torch.device("cuda"))
        self.assertIsNone(cuda_t.device.index)

        first, second = self.make_transport_pair()
        mem = first.register_memory(torch.arange(8, dtype=torch.uint8))
        rem = second.register_memory(
            torch.zeros(8, dtype=torch.uint8)
        ).to_remote_buffer()
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            second.unregister_memory(mem)
        with self.assertRaisesRegex(TypeError, "from this transport"):
            second.write(mem.to_view(), rem)

    def test_self_connect_and_multi_peer_transfers(self) -> None:
        first = self._make_transport()
        second = self._make_transport()
        third = self._make_transport()
        stranger = self._make_transport()

        url = first.bind()
        self.assertEqual(first.connect(url), 0)
        self.assertEqual(first.connect(second.bind()), 0)
        self.assertEqual(first.connect(third.bind()), 0)

        src = torch.arange(32, dtype=torch.uint8)
        dst_self, dst_second, dst_third = (torch.zeros_like(src) for _ in range(3))
        src_view = first.register_memory(src).to_view()
        self.assertEqual(
            first.write(src_view, first.register_memory(dst_self).to_remote_buffer()), 0
        )
        self.assertEqual(
            first.write(
                src_view, second.register_memory(dst_second).to_remote_buffer()
            ),
            0,
        )
        self.assertEqual(
            first.write(src_view, third.register_memory(dst_third).to_remote_buffer()),
            0,
        )
        self.assertEqual(dst_self, src)
        self.assertEqual(dst_second, src)
        self.assertEqual(dst_third, src)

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
        self.assertEqual(len(peer.qps), 4)
        for qp in peer.qps:
            self.assertEqual(qp.state, self.ibverbs.QPState.ERR)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            first.write(view, rem)

        # Calling abort_unposted after _fail_peer already claimed the transfer
        # must be a safe no-op (no InvalidStateError).
        chunk = _connection._QueuedChunk(wrs=[SimpleNamespace(wr_id=0)])
        stale = first._progress.register_transfer(
            peer, [(0, chunk)], mem._registration, view, cuda_device=None, timeout=5.0
        )
        first._progress._fail_peer(peer, RuntimeError("boom"))
        first._progress.abort_unposted(
            stale,
            [chunk.signaled_wr_id],
            RuntimeError("post failed"),
            nothing_posted=True,
        )
        self.assertTrue(stale.future.done())

        # Partial-post failure on a striped transfer must keep the registration
        # pinned until already-posted lanes finish DMA, then settle with error.
        a = self._make_transport(num_qps=4, stripe_threshold=32)
        b = self._make_transport(num_qps=4, stripe_threshold=32)
        self.assertEqual(a.connect(b.bind()), 0)
        a_peer = a._conn.get_peer(b.peer_id)
        if a_peer is None:
            raise AssertionError("expected peer")
        big_src = torch.arange(128, dtype=torch.uint8)
        big_dst = torch.zeros_like(big_src)
        big_mem = a.register_memory(big_src)
        big_rem = b.register_memory(big_dst).to_remote_buffer()
        a_peer.send_cq.hold = True
        try:
            with mock.patch.object(
                a_peer.qps[1], "post_send", side_effect=OSError("qp1 down")
            ):
                work = a.write(big_mem.to_view(), big_rem, async_op=True)
            self.assertFalse(work.is_completed())
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                a.unregister_memory(big_mem)
        finally:
            a_peer.send_cq.release()
        with self.assertRaisesRegex(OSError, "qp1 down"):
            work.wait(timedelta(seconds=5))
        self.assertFalse(
            a._progress.has_pending_for_registration(big_mem._registration)
        )
        a.unregister_memory(big_mem)

        # If earlier lanes were only software-queued (not posted to hardware)
        # when a later lane fails post_send, rollback must purge queued chunks
        # and raise immediately with zero deferred DMA.
        q_a = self._make_transport(num_qps=2, queue_depth=1, stripe_threshold=32)
        q_b = self._make_transport(num_qps=2, queue_depth=1, stripe_threshold=32)
        self.assertEqual(q_a.connect(q_b.bind()), 0)
        q_peer = q_a._conn.get_peer(q_b.peer_id)
        if q_peer is None:
            raise AssertionError("expected peer")
        fill_src = torch.full((16,), 7, dtype=torch.uint8)
        fill_dst = torch.zeros_like(fill_src)
        fail_src = torch.full((64,), 9, dtype=torch.uint8)
        fail_dst = torch.zeros_like(fail_src)
        fill_view = q_a.register_memory(fill_src).to_view()
        fill_rem = q_b.register_memory(fill_dst).to_remote_buffer()
        fail_mem = q_a.register_memory(fail_src)
        fail_rem = q_b.register_memory(fail_dst).to_remote_buffer()
        q_peer.send_cq.hold = True
        try:
            # Fill QP 0 SQ (advancing next_qp to 1), then reset next_qp to 0 so
            # the striped write queues on QP 0 first and hits QP 1's error.
            fill_work = q_a.write(fill_view, fill_rem, async_op=True)
            q_peer.next_qp = 0
            with mock.patch.object(
                q_peer.qps[1], "post_send", side_effect=OSError("qp1 down")
            ):
                with self.assertRaisesRegex(OSError, "qp1 down"):
                    q_a.write(fail_mem.to_view(), fail_rem, async_op=True)
            self.assertEqual(sum(len(q) for q in q_peer.pending_wrs), 0)
            self.assertFalse(
                q_a._progress.has_pending_for_registration(fail_mem._registration)
            )
        finally:
            q_peer.send_cq.release()
        fill_work.wait(timedelta(seconds=5))
        self.assertEqual(fill_dst, fill_src)
        self.assertEqual(fail_dst, torch.zeros_like(fail_src))

    def test_multi_qp_striping_and_large_message_splitting(self) -> None:
        first = self._make_transport(num_qps=4, stripe_threshold=1024)
        second = self._make_transport(num_qps=4, stripe_threshold=1024)
        self.assertEqual(first.connect(second.bind()), 0)
        peer = first._conn.get_peer(second.peer_id)
        if peer is None:
            raise AssertionError("expected peer")

        # Small transfers use 1 QP each and round-robin across QPs.
        small_src = torch.arange(64, dtype=torch.uint8)
        small_dst = torch.zeros_like(small_src)
        small_view = first.register_memory(small_src).to_view()
        small_rem = second.register_memory(small_dst).to_remote_buffer()
        for _ in range(4):
            self.assertEqual(first.write(small_view, small_rem), 0)
        self.assertEqual([qp.post_count for qp in peer.qps], [1, 1, 1, 1])

        # Transfers >= stripe_threshold stripe across all 4 QPs for write & read.
        large_src = torch.arange(4096, dtype=torch.int32)
        large_dst = torch.zeros_like(large_src)
        large_back = torch.zeros_like(large_src)
        src_view = first.register_memory(large_src).to_view()
        dst_rem = second.register_memory(large_dst).to_remote_buffer()
        back_mem = first.register_memory(large_back)
        self.assertEqual(first.write(src_view, dst_rem), 0)
        self.assertEqual(large_dst, large_src)
        self.assertEqual([qp.post_count for qp in peer.qps], [2, 2, 2, 2])

        # Striped CUDA read flushes GPUDirect writes once for the transfer.
        back_mem._registration.device_index = 0
        fake_cuda = mock.Mock()
        with (
            mock.patch.object(_progress, "_load_ibverbs_cuda", return_value=fake_cuda),
            mock.patch.object(_progress, "_bind_cuda_device") as bind_device,
        ):
            self.assertEqual(first.read(back_mem.to_mutable_view(), dst_rem), 0)
        self.assertEqual(large_back, large_src)
        self.assertEqual([qp.post_count for qp in peer.qps], [3, 3, 3, 3])
        bind_device.assert_called_once_with(0)
        fake_cuda.flush_gpudirect_writes.assert_called_once_with()

        # Transfers exceeding max_msg_sz split into <= max_msg_sz WRs with
        # selective signaling (only chunk tail WRs are signaled).
        tiny_ib = _DataIBVerbs(max_msg_sz=16)
        with mock.patch.object(_transport, "_load_ibverbs", return_value=tiny_ib):
            split_a = self._make_transport(
                num_qps=2, stripe_threshold=64, queue_depth=8
            )
            split_b = self._make_transport(
                num_qps=2, stripe_threshold=64, queue_depth=8
            )
            self.assertEqual(split_a.connect(split_b.bind()), 0)
            split_peer = split_a._conn.get_peer(split_b.peer_id)
            if split_peer is None:
                raise AssertionError("expected peer")
            payload = torch.arange(200, dtype=torch.uint8)
            recv = torch.zeros_like(payload)
            self.assertEqual(
                split_a.write(
                    split_a.register_memory(payload).to_view(),
                    split_b.register_memory(recv).to_remote_buffer(),
                ),
                0,
            )
            self.assertEqual(recv, payload)
            batches = [batch for qp in split_peer.qps for batch in qp.posted_batches]
            self.assertEqual(len(batches), 4)
            for batch in batches:
                self.assertGreaterEqual(len(batch), 1)
                self.assertLessEqual(len(batch), 4)
                for wr in batch:
                    self.assertLessEqual(wr.sg_list[0].length, 16)
                for wr in batch[:-1]:
                    self.assertEqual(wr.send_flags, 0)
                    self.assertEqual(wr.wr_id, 0)
                self.assertEqual(batch[-1].send_flags, tiny_ib.SendFlags.SIGNALED)
                self.assertNotEqual(batch[-1].wr_id, 0)

    def test_sq_credit_pacing_and_overflow_drain(self) -> None:
        first = self._make_transport(num_qps=2, queue_depth=4, stripe_threshold=1024)
        second = self._make_transport(num_qps=2, queue_depth=4, stripe_threshold=1024)
        self.assertEqual(first.connect(second.bind()), 0)
        peer = first._conn.get_peer(second.peer_id)
        if peer is None:
            raise AssertionError("expected peer")

        srcs = [torch.full((32,), i + 1, dtype=torch.uint8) for i in range(20)]
        dsts = [torch.zeros_like(t) for t in srcs]
        views = [first.register_memory(t).to_view() for t in srcs]
        rems = [second.register_memory(t).to_remote_buffer() for t in dsts]

        # Submit 20 concurrent transfers (> 2 * num_qps * queue_depth = 16) while
        # CQ is held so draining requires multiple CQE rounds without overflow.
        peer.send_cq.hold = True
        try:
            works = [
                first.write(v, r, async_op=True, timeout=5.0)
                for v, r in zip(views, rems)
            ]
            queued = sum(len(q) for q in peer.pending_wrs)
            self.assertEqual(queued, 12)
        finally:
            peer.send_cq.release()

        for work in works:
            work.wait(timedelta(seconds=5))
        for src, dst in zip(srcs, dsts):
            self.assertEqual(dst, src)
        self.assertEqual(peer.sq_in_flight, [0, 0])

        # A post_send error while draining overflow must fail remaining work
        # cleanly without hanging, while already-completed transfers still settle.
        drain_a = self._make_transport(num_qps=1, queue_depth=1, stripe_threshold=1024)
        drain_b = self._make_transport(num_qps=1, queue_depth=1, stripe_threshold=1024)
        self.assertEqual(drain_a.connect(drain_b.bind()), 0)
        drain_peer = drain_a._conn.get_peer(drain_b.peer_id)
        if drain_peer is None:
            raise AssertionError("expected peer")
        dv = drain_a.register_memory(srcs[0]).to_view()
        dr = drain_b.register_memory(torch.zeros_like(srcs[0])).to_remote_buffer()
        drain_peer.send_cq.hold = True
        try:
            w1 = drain_a.write(dv, dr, async_op=True, timeout=5.0)
            w2 = drain_a.write(dv, dr, async_op=True, timeout=5.0)
            self.assertEqual(len(drain_peer.pending_wrs[0]), 1)
            with mock.patch.object(
                drain_peer.qps[0], "post_send", side_effect=OSError("drain failed")
            ):
                drain_peer.send_cq.release()
                w1.wait(timedelta(seconds=5))
                with self.assertRaisesRegex(OSError, "drain failed"):
                    w2.wait(timedelta(seconds=5))
        finally:
            drain_peer.send_cq.release()

        # A CQE error while overflow chunks are queued must fail both in-flight
        # and queued transfers without hanging.
        peer.send_cq.hold = True
        try:
            self.ibverbs.next_wc_status = 12
            err_works = [
                first.write(v, r, async_op=True, timeout=5.0)
                for v, r in zip(views, rems)
            ]
            self.assertGreater(sum(len(q) for q in peer.pending_wrs), 0)
        finally:
            peer.send_cq.release()
        for work in err_works:
            with self.assertRaisesRegex(RuntimeError, "RDMA completion failed"):
                work.wait(timedelta(seconds=5))
        self.assertEqual(sum(len(q) for q in peer.pending_wrs), 0)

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

        resizable = torch.arange(16, dtype=torch.uint8)
        res_view = first.register_memory(resizable).to_view()
        resizable.resize_(32)
        with self.assertRaisesRegex(RuntimeError, "resized"):
            first.write(res_view, rem)

        buf = torch.arange(16, dtype=torch.uint8)
        retained = IBVerbsTransport(host="127.0.0.1")
        ref = weakref.ref(retained)
        try:
            retained.register_memory(buf)
            del retained
            gc.collect()
            owner = ref()
            self.assertIsNotNone(owner)
            self.assertIn(owner, _transport._live_transports)
            owner.unregister_memory(owner.register_memory(buf))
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
        dst = torch.zeros_like(src)
        view = first.register_memory(src).to_view()
        rem = second.register_memory(dst).to_remote_buffer()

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

        # _close_cuda_streams() must run while the transport is still open so
        # queued stream callbacks can submit transfers without aborting.
        a, b = self.make_transport_pair()
        a_src = torch.arange(16, dtype=torch.uint8)
        b_dst = torch.zeros_like(a_src)
        a_view = a.register_memory(a_src).to_view()
        b_rem = b.register_memory(b_dst).to_remote_buffer()
        observed_closing: list[bool] = []
        orig_close_streams = a._close_cuda_streams

        def drain_and_submit() -> None:
            observed_closing.append(a._closing)
            self.assertEqual(a.write(a_view, b_rem), 0)
            orig_close_streams()

        with mock.patch.object(a, "_close_cuda_streams", side_effect=drain_and_submit):
            a.close(timeout=5.0)
        self.assertEqual(observed_closing, [False])
        self.assertEqual(b_dst, a_src)

        # Calling close() from a completion callback must fail fast, not deadlock.
        c, d = self.make_transport_pair()
        c_view = c.register_memory(a_src).to_view()
        d_dst = torch.zeros_like(a_src)
        d_rem = d.register_memory(d_dst).to_remote_buffer()
        cb_errors: list[BaseException] = []
        cb_done = threading.Event()
        c_peer = c._conn.get_peer(d.peer_id)
        if c_peer is None:
            raise AssertionError("expected peer")
        c_peer.send_cq.hold = True
        try:
            work = c.write(c_view, d_rem, async_op=True)

            def on_done(_fut: Any) -> None:
                try:
                    c.close(timeout=5.0)
                except BaseException as exc:
                    cb_errors.append(exc)
                finally:
                    cb_done.set()

            work.get_future().add_done_callback(on_done)
        finally:
            c_peer.send_cq.release()
        self.assertTrue(cb_done.wait(timeout=5.0))
        self.assertEqual(len(cb_errors), 1)
        self.assertIsInstance(cb_errors[0], RuntimeError)
        self.assertRegex(str(cb_errors[0]), "completion callback")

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

    def test_multi_qp_striped_round_trip(self) -> None:
        first, second = self.make_transport_pair()
        src = torch.arange(512 * 1024, dtype=torch.int32)
        dst = torch.zeros_like(src)
        read_back = torch.zeros_like(src)
        src_mem = first.register_memory(src)
        dst_mem = second.register_memory(dst)
        read_mem = first.register_memory(read_back)
        self.assertEqual(first.write(src_mem.to_view(), dst_mem.to_remote_buffer()), 0)
        self.assertEqual(
            first.read(read_mem.to_mutable_view(), dst_mem.to_remote_buffer()), 0
        )
        self.assertEqual(dst, src)
        self.assertEqual(read_back, src)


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
        for numel in (4096, 512 * 1024):
            src = torch.arange(numel, dtype=torch.int32, device="cuda:0")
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
            self.assertEqual(
                first.write(src_mem.to_view(), dst_mem.to_remote_buffer()), 0
            )
            self.assertEqual(
                first.read(read_mem.to_mutable_view(), dst_mem.to_remote_buffer()), 0
            )
            self.assertEqual(dst, src)
            self.assertEqual(read_back, src)


if __name__ == "__main__":
    run_tests()
