# Owner(s): ["oncall: distributed"]

from __future__ import annotations

import asyncio
import ctypes
import gc
import importlib
import os
import socket
import struct
import threading
import time
import unittest
import weakref
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest import mock

from transport_test_utils import rdma_device, TransportTestMixin

import torch
from torch.distributed._transport import _registry, new_transport
from torch.distributed._transport.ibverbs import (
    _device,
    _progress,
    _transport,
    IBVerbsRemoteBuffer,
    IBVerbsTransport,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class _QPInfo:
    _STRUCT = struct.Struct("!IIH16sBB")

    def __init__(
        self,
        qp_num: int,
        psn: int = 0,
        lid: int = 1,
        gid: bytes = b"\x01" * 16,
        port: int = 1,
        mtu: int = 4,
    ) -> None:
        self.qp_num, self.psn, self.lid = qp_num, psn, lid
        self.gid, self.port, self.mtu = gid, port, mtu

    def to_bytes(self) -> bytes:
        return self._STRUCT.pack(
            self.qp_num, self.psn, self.lid, self.gid, self.port, self.mtu
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> _QPInfo:
        return cls(*cls._STRUCT.unpack(data))


class _WC:
    def __init__(self, wr_id: int, status: int = 0) -> None:
        self.wr_id = wr_id
        self.status = status

    def raise_for_status(self) -> None:
        if self.status != 0:
            raise RuntimeError(f"fake CQE error status={self.status}")


class _CQ:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.completions: list[_WC] = []
        self.hold = False
        self.held: list[_WC] = []
        self.closed = False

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
            out = self.completions[:count]
            del self.completions[:count]
            return out

    def close(self) -> None:
        self.closed = True


class _QP:
    _next_qp = 1

    def __init__(self, cq: _CQ, ib: _FakeIBVerbs) -> None:
        self.qp_num = _QP._next_qp
        _QP._next_qp += 1
        self.cq = cq
        self._ib = ib
        self.remote_qp_num: int | None = None
        self.rtr_kwargs: dict[str, Any] = {}
        self.rts_kwargs: dict[str, Any] = {}
        self.state: int | None = None
        self.closed = False

    def modify(self, attr_mask: int, **fields: Any) -> None:
        if "qp_state" in fields:
            self.state = fields["qp_state"]

    def to_init(self, port: int, access: int) -> None:
        pass

    def to_rtr(self, remote: _QPInfo, **kwargs: Any) -> None:
        self.remote_qp_num = remote.qp_num
        self.rtr_kwargs = dict(kwargs)

    def to_rts(self, psn: int, **kwargs: Any) -> None:
        self.rts_kwargs = dict(kwargs)

    def post_send(self, requests: SimpleNamespace | list[SimpleNamespace]) -> None:
        wrs = requests if isinstance(requests, list) else [requests]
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

    def close(self) -> None:
        self.closed = True


class _MR:
    _next_key = 100

    def __init__(self, tensor: torch.Tensor) -> None:
        _MR._next_key += 1
        self.addr = int(tensor.data_ptr())
        self.length = tensor.numel() * tensor.element_size()
        self.lkey = _MR._next_key
        self.rkey = _MR._next_key + 1000
        self.closed = False

    def sge(self, length: int | None = None, offset: int = 0) -> SimpleNamespace:
        size = self.length - offset if length is None else length
        return SimpleNamespace(addr=self.addr + offset, length=size, lkey=self.lkey)

    def close(self) -> None:
        self.closed = True


class _PD:
    def __init__(self, ib: _FakeIBVerbs) -> None:
        self._ib = ib
        self.closed = False

    def create_qp(self, init: SimpleNamespace) -> _QP:
        return _QP(init.send_cq, self._ib)

    def close(self) -> None:
        self.closed = True


class _Context:
    def __init__(self, ib: _FakeIBVerbs, *, max_qp_rd_atom: int = 16) -> None:
        self._ib = ib
        self._max_qp_rd_atom = max_qp_rd_atom
        self.closed = False

    def alloc_pd(self) -> _PD:
        return _PD(self._ib)

    def query_device(self) -> SimpleNamespace:
        return SimpleNamespace(
            max_qp_rd_atom=self._max_qp_rd_atom, max_qp_wr=1024, max_cqe=4096
        )

    def query_port(self, port: int) -> SimpleNamespace:
        return SimpleNamespace(lid=1, active_mtu=4, gid_tbl_len=2, max_msg_sz=1 << 30)

    def query_gid(self, port: int, index: int) -> SimpleNamespace:
        return SimpleNamespace(raw=bytes(16) if index == 0 else b"\x01" * 16)

    def create_cq(self, depth: int) -> _CQ:
        return _CQ()

    def close(self) -> None:
        self.closed = True


class _Device:
    def __init__(
        self, name: str, ib: _FakeIBVerbs, *, max_qp_rd_atom: int = 16
    ) -> None:
        self.name = name
        self._ib = ib
        self._max_qp_rd_atom = max_qp_rd_atom

    def open(self) -> _Context:
        return _Context(self._ib, max_qp_rd_atom=self._max_qp_rd_atom)


class _FakeIBVerbs:
    AccessFlags = SimpleNamespace(LOCAL_WRITE=1, REMOTE_WRITE=2, REMOTE_READ=4)
    QPType = SimpleNamespace(RC=2)
    QPAttrMask = SimpleNamespace(STATE=1)
    QPState = SimpleNamespace(ERR=6)
    SendFlags = SimpleNamespace(SIGNALED=1)
    WROpcode = SimpleNamespace(RDMA_WRITE=0, RDMA_READ=4)
    QPInfo = _QPInfo

    def __init__(self, *, max_qp_rd_atom: int = 16) -> None:
        self.device = _Device("mlx5_0", self, max_qp_rd_atom=max_qp_rd_atom)
        self.next_wc_status = 0

    def get_device_list(self) -> list[_Device]:
        return [self.device]

    def QPInitAttr(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)

    def local_qp_info(self, qp: _QP, port_attr: Any, gid: Any, *, port: int) -> _QPInfo:
        return _QPInfo(qp.qp_num, port=port, gid=bytes(gid.raw))

    def reg_tensor(self, pd: _PD, tensor: torch.Tensor, access: int) -> _MR:
        return _MR(tensor)

    def SendWR(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)


class TestIBVerbsTransport(TransportTestMixin, TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        self.ibverbs = _FakeIBVerbs()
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

        # Verify the module:attr target declared in pyproject.toml resolves cleanly.
        target = "torch.distributed._transport.ibverbs:IBVerbsTransport"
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
        with self.assertRaisesRegex(ValueError, "host cannot be empty"):
            self._make_transport(host="")
        with self.assertRaisesRegex(ValueError, "64-bit"):
            IBVerbsRemoteBuffer(
                engine_id="peer",
                address=(1 << 64) - 8,
                length=16,
                rkey=1,
            ).serialize()
        with self.assertRaisesRegex(ValueError, "64-bit"):
            IBVerbsRemoteBuffer(
                engine_id="peer",
                address=1 << 64,
                length=0,
                rkey=1,
            ).serialize()

        # Exercise the hca=None bare-CUDA selection branch without mutating self.device.
        seen_devices: list[torch.device | None] = []

        def fake_select(devices: Any, device: torch.device | None) -> Any:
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

    def test_self_connect_and_multi_peer(self) -> None:
        first = self._make_transport()
        second = self._make_transport()
        third = self._make_transport()
        stranger = self._make_transport()

        url = first.bind()
        self.assertEqual(first.bind(), url)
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

    def test_simultaneous_and_mutual_connect(self) -> None:
        for _ in range(5):
            first = self._make_transport()
            second = self._make_transport()
            url_a = first.bind()
            url_b = second.bind()
            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def run_connect(src: IBVerbsTransport, dst_url: bytes) -> None:
                try:
                    barrier.wait(timeout=5)
                    self.assertEqual(src.connect(dst_url), 0)
                except BaseException as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=run_connect, args=(first, url_b))
            t2 = threading.Thread(target=run_connect, args=(second, url_a))
            t1.start()
            t2.start()
            t1.join(10)
            t2.join(10)
            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertEqual(errors, [])

            # Both sides must hold mutually paired, open QPs.
            qp_a = first._peers[second.peer_id].qp
            qp_b = second._peers[first.peer_id].qp
            self.assertFalse(qp_a.closed)
            self.assertFalse(qp_b.closed)
            self.assertEqual(qp_a.remote_qp_num, qp_b.qp_num)
            self.assertEqual(qp_b.remote_qp_num, qp_a.qp_num)

            # Subsequent mutual connect is an immediate idempotent no-op.
            self.assertEqual(first.connect(url_b), 0)
            self.assertEqual(second.connect(url_a), 0)

            a_src = torch.arange(32, dtype=torch.uint8)
            b_dst = torch.zeros_like(a_src)
            b_src = torch.arange(32, 64, dtype=torch.uint8)
            a_dst = torch.zeros_like(b_src)
            self.assertEqual(
                first.write(
                    first.register_memory(a_src).to_view(),
                    second.register_memory(b_dst).to_remote_buffer(),
                ),
                0,
            )
            self.assertEqual(
                second.write(
                    second.register_memory(b_src).to_view(),
                    first.register_memory(a_dst).to_remote_buffer(),
                ),
                0,
            )
            self.assertEqual(b_dst, a_src)
            self.assertEqual(a_dst, b_src)

    def test_max_rd_atomic_negotiation_and_mismatched_engine_id(self) -> None:
        ib_small = _FakeIBVerbs(max_qp_rd_atom=4)
        first = self._make_transport()
        with mock.patch.object(_transport, "_load_ibverbs", return_value=ib_small):
            second = self._make_transport()

        self.assertEqual(first.connect(second.bind()), 0)
        self.assertEqual(
            first._peers[second.peer_id].qp.rtr_kwargs["max_dest_rd_atomic"], 4
        )
        self.assertEqual(first._peers[second.peer_id].qp.rts_kwargs["max_rd_atomic"], 4)
        self.assertEqual(
            second._peers[first.peer_id].qp.rtr_kwargs["max_dest_rd_atomic"], 4
        )

        third = self._make_transport()
        parsed = _transport._PeerUrl.deserialize(third.bind())
        stale = _transport._PeerUrl(
            engine_id="0" * 32, host=parsed.host, port=parsed.port
        ).serialize()
        with self.assertRaisesRegex(RuntimeError, "engine_id mismatch"):
            first.connect(stale)

    def test_device_and_gid_selection(self) -> None:
        devices = [SimpleNamespace(name="first"), SimpleNamespace(name="second")]
        self.assertIs(_device._select_rdma_device(devices, None), devices[0])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            gpu = root / "devices/pci0/switch0/gpu"
            near = root / "devices/pci0/switch0/nic"
            far = root / "devices/pci1/nic"
            for path in (gpu, near, far):
                path.mkdir(parents=True, exist_ok=True)
            pci = root / "bus/pci/devices"
            pci.mkdir(parents=True)
            (pci / "0000:01:00.0").symlink_to(gpu)
            ib_dir = root / "class/infiniband"
            for name, target in (("far", far), ("near", near)):
                (ib_dir / name).mkdir(parents=True)
                (ib_dir / name / "device").symlink_to(target)
            props = SimpleNamespace(pci_domain_id=0, pci_bus_id=1, pci_device_id=0)
            with mock.patch("torch.cuda.get_device_properties", return_value=props):
                selected = _device._select_rdma_device(
                    [SimpleNamespace(name="far"), SimpleNamespace(name="near")],
                    torch.device("cuda:0"),
                    sysfs_root=root,
                )
            self.assertEqual(selected.name, "near")

            types_dir = root / "class/infiniband/mlx5_0/ports/1/gid_attrs/types"
            types_dir.mkdir(parents=True)
            (types_dir / "1").write_text("IB/RoCE v1\n")
            (types_dir / "2").write_text("RoCE v2\n")
            (types_dir / "3").write_text("RoCE v2\n")
            gids = {
                0: bytes(16),
                1: b"\x00" * 10 + b"\xff\xff\x0a\x00\x00\x01",
                2: b"\xfe\x80" + b"\x00" * 13 + b"\x01",
                3: b"\x00" * 10 + b"\xff\xff\x0a\x00\x00\x02",
            }
            ctx = SimpleNamespace(
                query_gid=lambda port, idx: SimpleNamespace(raw=gids[idx])
            )
            port_attr = SimpleNamespace(gid_tbl_len=4)
            self.assertEqual(
                _device._select_gid_index(
                    ctx, "mlx5_0", 1, port_attr, gid_index=None, sysfs_root=root
                ),
                3,
            )
            with self.assertRaisesRegex(ValueError, "out of range"):
                _device._select_gid_index(
                    ctx, "mlx5_0", 1, port_attr, gid_index=4, sysfs_root=root
                )
            zero_ctx = SimpleNamespace(
                query_gid=lambda port, idx: SimpleNamespace(raw=bytes(16))
            )
            with self.assertRaisesRegex(RuntimeError, "no usable GID"):
                _device._select_gid_index(
                    zero_ctx, "mlx5_0", 1, port_attr, gid_index=None, sysfs_root=root
                )

    def test_cqe_error_and_send_wr_failure_cleanup(self) -> None:
        first, second = self.make_transport_pair()
        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        mem = first.register_memory(src)
        view = mem.to_view()
        rem = second.register_memory(dst).to_remote_buffer()

        # A SendWR construction failure must not orphan an in-flight transfer.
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
        self.assertEqual(
            first._peers[second.peer_id].qp.state, self.ibverbs.QPState.ERR
        )
        with self.assertRaisesRegex(RuntimeError, "failed"):
            first.write(view, rem)

    def test_unregister_memory_guards_and_live_retention(self) -> None:
        first, second = self.make_transport_pair()
        peer = first._peers[second.peer_id]
        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        mem = first.register_memory(src)
        alias = first.register_memory(src)
        rem = second.register_memory(dst).to_remote_buffer()

        with mock.patch.object(
            first, "_cuda_stream_views", return_value=[mem.to_view()]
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
            # Drop both the transport and memory handle so only _live_transports pins it.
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

    def test_close_ordering_and_callback_deadlock_guard(self) -> None:
        first, second = self.make_transport_pair()
        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        view = first.register_memory(src).to_view()
        rem = second.register_memory(dst).to_remote_buffer()

        # _close_cuda_streams() must run while the transport is still open so
        # queued stream callbacks can submit transfers without aborting.
        observed_closing: list[bool] = []
        orig_close_streams = first._close_cuda_streams

        def drain_and_submit() -> None:
            observed_closing.append(first._closing)
            self.assertEqual(first.write(view, rem), 0)
            orig_close_streams()

        with mock.patch.object(
            first, "_close_cuda_streams", side_effect=drain_and_submit
        ):
            first.close(timeout=5.0)
        self.assertEqual(observed_closing, [False])
        self.assertEqual(dst, src)

        # Calling close() from a completion callback on the progress thread must
        # fail fast instead of deadlocking.
        a, b = self.make_transport_pair()
        a_src = torch.arange(16, dtype=torch.uint8)
        b_dst = torch.zeros_like(a_src)
        a_view = a.register_memory(a_src).to_view()
        b_rem = b.register_memory(b_dst).to_remote_buffer()
        cb_errors: list[BaseException] = []
        cb_done = threading.Event()
        peer = a._peers[b.peer_id]
        peer.send_cq.hold = True
        try:
            work = a.write(a_view, b_rem, async_op=True)

            def on_done(_fut: Any) -> None:
                try:
                    a.close(timeout=5.0)
                except BaseException as exc:
                    cb_errors.append(exc)
                finally:
                    cb_done.set()

            work.get_future().add_done_callback(on_done)
        finally:
            peer.send_cq.release()
        self.assertTrue(cb_done.wait(timeout=5.0))
        self.assertEqual(len(cb_errors), 1)
        self.assertIsInstance(cb_errors[0], RuntimeError)
        self.assertRegex(str(cb_errors[0]), "completion callback")

    def test_timeout_retryable_close_and_stalled_connect(self) -> None:
        first, second = self.make_transport_pair()
        peer = first._peers[second.peer_id]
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

        # Expired deadline raises TimeoutError rather than sock.settimeout(0.0).
        sock = mock.Mock()
        with self.assertRaisesRegex(TimeoutError, "timed out"):
            _transport._apply_socket_deadline(sock, time.monotonic() - 1.0)
        sock.settimeout.assert_not_called()

        # Close unblocks a stalled TCP handshake cleanly.
        srv: socket.socket | None = None
        at: threading.Thread | None = None
        ct: threading.Thread | None = None
        t: IBVerbsTransport | None = None
        accepted = threading.Event()
        stop_accept = threading.Event()
        conns: list[socket.socket] = []
        errs: list[BaseException | None] = []
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            srv.settimeout(0.5)

            def accept_only(sock: socket.socket) -> None:
                while not stop_accept.is_set():
                    try:
                        c, _ = sock.accept()
                        conns.append(c)
                        accepted.set()
                        return
                    except TimeoutError:
                        continue
                    except OSError:
                        return

            at = threading.Thread(target=accept_only, args=(srv,), daemon=True)
            at.start()
            t = self._make_transport(timeout=10.0)
            url = _transport._PeerUrl(
                engine_id="deadbeef" * 4,
                host="127.0.0.1",
                port=srv.getsockname()[1],
            ).serialize()
            ct = threading.Thread(
                target=lambda: errs.append(self._call_connect(t, url)), daemon=True
            )
            ct.start()
            self.assertTrue(accepted.wait(timeout=5))
            t.close(timeout=5.0)
            ct.join(5)
            self.assertFalse(ct.is_alive())
            self.assertEqual(len(errs), 1)
            self.assertIsInstance(errs[0], RuntimeError)
            self.assertRegex(str(errs[0]), "closed")
            self.assertTrue(t._closed)
        finally:
            stop_accept.set()
            if t is not None:
                t.close(timeout=5.0)
            if srv is not None:
                srv.close()
            for c in conns:
                c.close()
            if ct is not None:
                ct.join(5)
            if at is not None:
                at.join(5)

    def _call_connect(
        self, transport: IBVerbsTransport, url: bytes
    ) -> BaseException | None:
        try:
            transport.connect(url)
        except BaseException as exc:
            return exc
        return None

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
        first.connect(second.bind())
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
        torch.cuda.synchronize()
        self.assertEqual(first.write(src_mem.to_view(), dst_mem.to_remote_buffer()), 0)
        self.assertEqual(
            first.read(read_mem.to_mutable_view(), dst_mem.to_remote_buffer()), 0
        )
        self.assertEqual(dst, src)
        self.assertEqual(read_back, src)


if __name__ == "__main__":
    run_tests()
