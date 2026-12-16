# Owner(s): ["oncall: distributed"]

from __future__ import annotations

import itertools
import socket
import struct
import threading
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
from torch.distributed._transport.ibverbs import (
    _connection,
    _device,
    _memory,
    IBVerbsRemoteBuffer,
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


class _CQ:
    def __init__(self, depth: int = 128) -> None:
        self.depth = depth
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _QP:
    _next_qp = itertools.count(1)

    def __init__(self, cq: _CQ, ib: _FakeIBVerbs, *, max_send_wr: int = 128) -> None:
        self.qp_num = next(_QP._next_qp)
        self.cq = cq
        self._ib = ib
        self.max_send_wr = max_send_wr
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

    def close(self) -> None:
        self.closed = True


class _PD:
    def __init__(self, ib: _FakeIBVerbs) -> None:
        self._ib = ib
        self.created_qps: list[_QP] = []
        self.closed = False

    def create_qp(self, init: SimpleNamespace) -> _QP:
        qp = _QP(init.send_cq, self._ib, max_send_wr=init.max_send_wr)
        self.created_qps.append(qp)
        return qp

    def close(self) -> None:
        self.closed = True


class _Context:
    def __init__(
        self,
        ib: _FakeIBVerbs,
        *,
        max_qp_rd_atom: int = 16,
        max_cqe: int = 4096,
        max_msg_sz: int = 1 << 30,
    ) -> None:
        self._ib = ib
        self._max_qp_rd_atom = max_qp_rd_atom
        self._max_cqe = max_cqe
        self._max_msg_sz = max_msg_sz
        self.closed = False

    def alloc_pd(self) -> _PD:
        return _PD(self._ib)

    def query_device(self) -> SimpleNamespace:
        return SimpleNamespace(
            max_qp_rd_atom=self._max_qp_rd_atom,
            max_qp_wr=1024,
            max_cqe=self._max_cqe,
        )

    def query_port(self, port: int) -> SimpleNamespace:
        return SimpleNamespace(
            lid=1, active_mtu=4, gid_tbl_len=2, max_msg_sz=self._max_msg_sz, state=4
        )

    def query_gid(self, port: int, index: int) -> SimpleNamespace:
        return SimpleNamespace(raw=bytes(16) if index == 0 else b"\x01" * 16)

    def create_cq(self, depth: int) -> _CQ:
        return _CQ(depth)

    def close(self) -> None:
        self.closed = True


class _Device:
    def __init__(
        self,
        name: str,
        ib: _FakeIBVerbs,
        *,
        max_qp_rd_atom: int = 16,
        max_cqe: int = 4096,
        max_msg_sz: int = 1 << 30,
    ) -> None:
        self.name = name
        self._ib = ib
        self._max_qp_rd_atom = max_qp_rd_atom
        self._max_cqe = max_cqe
        self._max_msg_sz = max_msg_sz

    def open(self) -> _Context:
        return _Context(
            self._ib,
            max_qp_rd_atom=self._max_qp_rd_atom,
            max_cqe=self._max_cqe,
            max_msg_sz=self._max_msg_sz,
        )


class _FakeIBVerbs:
    AccessFlags = SimpleNamespace(LOCAL_WRITE=1, REMOTE_WRITE=2, REMOTE_READ=4)
    QPType = SimpleNamespace(RC=2)
    QPAttrMask = SimpleNamespace(STATE=1)
    QPState = SimpleNamespace(ERR=6)
    QPInfo = _QPInfo

    def __init__(
        self,
        *,
        max_qp_rd_atom: int = 16,
        max_cqe: int = 4096,
        max_msg_sz: int = 1 << 30,
    ) -> None:
        self.device = _Device(
            "fake_hca0",
            self,
            max_qp_rd_atom=max_qp_rd_atom,
            max_cqe=max_cqe,
            max_msg_sz=max_msg_sz,
        )

    def QPInitAttr(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)

    def local_qp_info(self, qp: _QP, port_attr: Any, gid: Any, *, port: int) -> _QPInfo:
        return _QPInfo(qp.qp_num, port=port, gid=bytes(gid.raw))


class TestIBVerbsConnection(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _make_manager(
        self,
        ib: _FakeIBVerbs | None = None,
        *,
        host: str = "127.0.0.1",
        timeout: float = 10.0,
        num_qps: int = 4,
    ) -> _connection._ConnectionManager:
        ib = _FakeIBVerbs() if ib is None else ib
        ctx = ib.device.open()
        pd = ctx.alloc_pd()
        caps = _device._query_capabilities(ctx, ib.device.name, 1, None, 128)
        access = int(
            ib.AccessFlags.LOCAL_WRITE
            | ib.AccessFlags.REMOTE_WRITE
            | ib.AccessFlags.REMOTE_READ
        )
        mgr = _connection._ConnectionManager(
            ib,
            ctx,
            pd,
            caps,
            engine_id=uuid.uuid4().hex,
            host=host,
            timeout=timeout,
            access_flags=access,
            num_qps=num_qps,
        )
        self.addCleanup(mgr.close)
        return mgr

    def test_device_and_gid_selection(self) -> None:
        devices = [SimpleNamespace(name="first"), SimpleNamespace(name="second")]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIs(
                _device._select_rdma_device(devices, None, sysfs_root=root), devices[0]
            )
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
                (ib_dir / name / "ports/1").mkdir(parents=True)
                (ib_dir / name / "device").symlink_to(target)
                (ib_dir / name / "ports/1/state").write_text("4: ACTIVE\n")
            fake_gpu: Any = SimpleNamespace(type="cuda", index=0)
            with mock.patch.object(
                _device, "_pci_address", return_value="0000:01:00.0"
            ):
                selected = _device._select_rdma_device(
                    [SimpleNamespace(name="far"), SimpleNamespace(name="near")],
                    fake_gpu,
                    sysfs_root=root,
                )
                self.assertEqual(selected.name, "near")
                # A closer port that is DOWN must be skipped in favor of an ACTIVE port.
                (ib_dir / "near/ports/1/state").write_text("1: DOWN\n")
                selected = _device._select_rdma_device(
                    [SimpleNamespace(name="far"), SimpleNamespace(name="near")],
                    fake_gpu,
                    sysfs_root=root,
                )
                self.assertEqual(selected.name, "far")
            (ib_dir / "far/ports/1/state").write_text("1: DOWN\n")
            with self.assertRaisesRegex(RuntimeError, "active port"):
                _device._select_rdma_device(
                    [SimpleNamespace(name="far"), SimpleNamespace(name="near")],
                    None,
                    sysfs_root=root,
                )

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
            with self.assertRaisesRegex(ValueError, "all-zero"):
                _device._select_gid_index(
                    ctx, "mlx5_0", 1, port_attr, gid_index=0, sysfs_root=root
                )
            zero_ctx = SimpleNamespace(
                query_gid=lambda port, idx: SimpleNamespace(raw=bytes(16))
            )
            with self.assertRaisesRegex(RuntimeError, "no usable GID"):
                _device._select_gid_index(
                    zero_ctx, "mlx5_0", 1, port_attr, gid_index=None, sysfs_root=root
                )

            small_ib = _FakeIBVerbs(max_qp_rd_atom=4, max_cqe=32)
            small_ctx = small_ib.device.open()
            caps = _device._query_capabilities(
                small_ctx, "mlx5_0", 1, None, 128, sysfs_root=root
            )
            self.assertEqual(caps.max_rd_atomic, 4)
            self.assertEqual(caps.queue_depth, 32)
            self.assertEqual(caps.max_cqe, 32)
            with self.assertRaisesRegex(ValueError, "queue_depth"):
                _device._query_capabilities(
                    small_ctx, "mlx5_0", 1, None, 0, sysfs_root=root
                )
            down_ctx = SimpleNamespace(
                query_port=lambda port: SimpleNamespace(
                    lid=1, active_mtu=4, gid_tbl_len=2, max_msg_sz=1 << 30, state=1
                )
            )
            with self.assertRaisesRegex(RuntimeError, "not ACTIVE"):
                _device._query_capabilities(
                    down_ctx, "mlx5_0", 1, None, 128, sysfs_root=root
                )

    def test_remote_buffer_and_registration_validation(self) -> None:
        buf = IBVerbsRemoteBuffer(
            engine_id="peer-1", address=4096, length=64, rkey=1234
        )
        restored = IBVerbsRemoteBuffer.deserialize(buf.serialize())
        self.assertEqual(restored, buf)
        self.assertEqual(restored.peer_id, "peer-1")
        sliced = restored[16:48]
        self.assertEqual(sliced.address, 4096 + 16)
        self.assertEqual(sliced.length, 32)

        with self.assertRaisesRegex(ValueError, "64-bit"):
            IBVerbsRemoteBuffer(
                engine_id="peer", address=(1 << 64) - 8, length=16, rkey=1
            ).serialize()
        with self.assertRaisesRegex(ValueError, "64-bit"):
            IBVerbsRemoteBuffer(
                engine_id="peer", address=1 << 64, length=0, rkey=1
            ).serialize()

        tensor = torch.arange(16, dtype=torch.uint8)
        reg = _memory._Registration(
            tensor=tensor,
            storage=tensor.untyped_storage(),
            mr=SimpleNamespace(),
            address=int(tensor.data_ptr()),
            length=16,
            device_index=None,
        )
        reg.ensure_valid()
        tensor.resize_(32)
        with self.assertRaisesRegex(RuntimeError, "resized"):
            reg.ensure_valid()
        reg.active = False
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            reg.ensure_active()

    def test_self_connect_multi_peer_and_negotiation(self) -> None:
        first = self._make_manager(num_qps=4)
        second = self._make_manager(
            _FakeIBVerbs(max_qp_rd_atom=4, max_msg_sz=65536), num_qps=2
        )
        third = self._make_manager(num_qps=4)

        url = first.bind()
        self.assertEqual(first.bind(), url)
        self.assertEqual(first.connect(url), 0)
        self.assertEqual(first.connect(second.bind()), 0)
        # Also test reverse asymmetry: dialer(2) -> listener(4).
        self.assertEqual(second.connect(third.bind()), 0)
        self.assertTrue(first.has_peers())
        peer_self = first.get_peer(first._engine_id)
        peer_rev_s = second.get_peer(third._engine_id)
        peer_rev_t = third.get_peer(second._engine_id)
        if peer_self is None or peer_rev_s is None or peer_rev_t is None:
            raise AssertionError("expected self and negotiated peers")
        self.assertEqual(len(peer_self.qps), 4)
        for qp in peer_self.qps:
            self.assertEqual(qp.remote_qp_num, qp.qp_num)
        self.assertEqual(len(peer_rev_s.qps), 2)
        self.assertEqual(len(peer_rev_t.qps), 2)
        self.assertEqual(peer_rev_s.max_msg_sz, 65536)
        self.assertEqual(peer_rev_t.max_msg_sz, 65536)

        # Asymmetric num_qps negotiates min(4, 2) = 2, closes excess dialer QPs,
        # and clamps max_msg_sz and max_rd_atomic to min(local, remote).
        peer_second = first.get_peer(second._engine_id)
        peer_first = second.get_peer(first._engine_id)
        if peer_second is None or peer_first is None:
            raise AssertionError("expected connected peers")
        self.assertEqual(len(peer_second.qps), 2)
        self.assertEqual(len(peer_first.qps), 2)
        self.assertEqual(peer_second.max_msg_sz, 65536)
        self.assertEqual(peer_first.max_msg_sz, 65536)
        for qp_a, qp_b in zip(peer_second.qps, peer_first.qps):
            self.assertEqual(qp_a.remote_qp_num, qp_b.qp_num)
            self.assertEqual(qp_b.remote_qp_num, qp_a.qp_num)
            self.assertEqual(qp_a.rtr_kwargs["max_dest_rd_atomic"], 4)
            self.assertEqual(qp_a.rts_kwargs["max_rd_atomic"], 4)
            self.assertEqual(qp_b.rtr_kwargs["max_dest_rd_atomic"], 4)
        closed_excess = [qp for qp in first._pd.created_qps if qp.closed]
        self.assertEqual(len(closed_excess), 2)

        # Tight max_cqe clamps per-QP depth so num_qps * qp_depth <= cqe_depth.
        tight = self._make_manager(_FakeIBVerbs(max_cqe=32), num_qps=4)
        self.assertEqual(tight.connect(tight.bind()), 0)
        tight_peer = tight.get_peer(tight._engine_id)
        if tight_peer is None:
            raise AssertionError("expected tight self peer")
        self.assertEqual(tight_peer.queue_depth, 8)
        self.assertEqual(tight_peer.send_cq.depth, 32)
        self.assertTrue(all(qp.max_send_wr == 8 for qp in tight_peer.qps))

        fourth = self._make_manager()
        parsed = _memory._PeerUrl.deserialize(fourth.bind())
        stale = _memory._PeerUrl(
            engine_id="0" * 32, host=parsed.host, port=parsed.port
        ).serialize()
        with self.assertRaisesRegex(RuntimeError, "engine_id mismatch"):
            first.connect(stale)

    def test_simultaneous_and_mutual_connect(self) -> None:
        for _ in range(5):
            first = self._make_manager()
            second = self._make_manager()
            url_a = first.bind()
            url_b = second.bind()
            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def run_connect(
                src: _connection._ConnectionManager, dst_url: bytes
            ) -> None:
                try:
                    barrier.wait(timeout=5)
                    self.assertEqual(src.connect(dst_url), 0)
                except BaseException as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=run_connect, args=(first, url_b), daemon=True)
            t2 = threading.Thread(target=run_connect, args=(second, url_a), daemon=True)
            try:
                t1.start()
                t2.start()
            finally:
                t1.join(10)
                t2.join(10)
            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertEqual(errors, [])

            peer_a = first.get_peer(second._engine_id)
            peer_b = second.get_peer(first._engine_id)
            if peer_a is None or peer_b is None:
                raise AssertionError("expected mutually connected peers")
            self.assertEqual(len(peer_a.qps), 4)
            self.assertEqual(len(peer_b.qps), 4)
            for qp_a, qp_b in zip(peer_a.qps, peer_b.qps):
                self.assertFalse(qp_a.closed)
                self.assertFalse(qp_b.closed)
                self.assertEqual(qp_a.remote_qp_num, qp_b.qp_num)
                self.assertEqual(qp_b.remote_qp_num, qp_a.qp_num)
            self.assertEqual(first.connect(url_b), 0)
            self.assertEqual(second.connect(url_a), 0)

    def test_peer_failure_and_stalled_connect_close(self) -> None:
        first = self._make_manager(num_qps=4)
        second = self._make_manager(num_qps=4)
        self.assertEqual(first.connect(second.bind()), 0)
        peer = first.get_peer(second._engine_id)
        if peer is None:
            raise AssertionError("expected peer")
        peer.mark_failed(RuntimeError("boom"), ib=first._ib)
        self.assertEqual(len(peer.qps), 4)
        for qp in peer.qps:
            self.assertEqual(qp.state, first._ib.QPState.ERR)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            peer.check_healthy()

        # Partial close failure must mark peer closing so concurrent calls fail
        # cleanly rather than indexing a shrunk qps list.
        with mock.patch.object(
            peer.qps[1], "close", side_effect=RuntimeError("busy qp")
        ):
            with self.assertRaisesRegex(RuntimeError, "busy qp"):
                peer.close()
        self.assertTrue(peer.closing)
        self.assertFalse(peer.closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            peer.check_healthy()
        err, _, nothing_posted = peer.post_chunks(
            [
                (
                    3,
                    _connection._QueuedChunk(
                        wrs=[SimpleNamespace(wr_id=1)], signaled_wr_id=1
                    ),
                )
            ]
        )
        self.assertIsInstance(err, RuntimeError)
        self.assertTrue(nothing_posted)
        peer.close()
        self.assertTrue(peer.closed)

        sock = mock.Mock()
        with self.assertRaisesRegex(TimeoutError, "timed out"):
            _connection._apply_socket_deadline(sock, time.monotonic() - 1.0)
        sock.settimeout.assert_not_called()

        srv = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(srv.close)
        srv.settimeout(5.0)
        accepted = threading.Event()
        conns: list[socket.socket] = []
        errs: list[BaseException | None] = []

        def accept_only() -> None:
            try:
                conns.append(srv.accept()[0])
                accepted.set()
            except OSError:
                pass

        at = threading.Thread(target=accept_only, daemon=True)
        at.start()
        mgr = self._make_manager(timeout=10.0)
        url = _memory._PeerUrl(
            "deadbeef" * 4, "127.0.0.1", srv.getsockname()[1]
        ).serialize()

        def call_connect() -> None:
            try:
                mgr.connect(url)
            except BaseException as exc:
                errs.append(exc)
            else:
                errs.append(None)

        ct = threading.Thread(target=call_connect, daemon=True)
        ct.start()
        try:
            self.assertTrue(accepted.wait(timeout=5))
            mgr.close()
            ct.join(5)
            self.assertFalse(ct.is_alive())
            self.assertEqual(len(errs), 1)
            self.assertIsInstance(errs[0], RuntimeError)
            self.assertRegex(str(errs[0]), "closed")
            self.assertTrue(mgr._closed)
        finally:
            mgr.close()
            srv.close()
            ct.join(5)
            at.join(5)
            for c in conns:
                c.close()

    def test_handshake_commit_race_and_reconnect(self) -> None:
        orig_recv = _connection._recv_frame

        def fail_once(status: str) -> Any:
            failed = False

            def wrapper(sock: socket.socket, **kwargs: Any) -> dict[str, Any]:
                nonlocal failed
                frame = orig_recv(sock, **kwargs)
                if not failed and frame.get("status") == status:
                    failed = True
                    raise TimeoutError("handshake timed out")
                return frame

            return wrapper

        # 1. If the dialer fails on "ok" before sending "ack", the inbound side
        # never installs a peer and closes its QP cleanly.
        first = self._make_manager()
        second = self._make_manager()
        url_b = second.bind()
        with mock.patch.object(_connection, "_recv_frame", fail_once("ok")):
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                first.connect(url_b)

        deadline = time.monotonic() + 5.0
        while not (
            len(second._pd.created_qps) == 4
            and all(qp.closed for qp in second._pd.created_qps)
        ):
            if time.monotonic() >= deadline:
                raise AssertionError("inbound QPs were not closed after failed commit")
            time.sleep(0.005)
        self.assertIsNone(first.get_peer(second._engine_id))
        self.assertIsNone(second.get_peer(first._engine_id))

        self.assertEqual(first.connect(url_b), 0)
        self.assertTrue(second.has_peers())
        peer_a = first.get_peer(second._engine_id)
        peer_b = second.get_peer(first._engine_id)
        if peer_a is None or peer_b is None:
            raise AssertionError("expected connected peers after retry")
        self.assertEqual(len(peer_a.qps), 4)
        self.assertEqual(len(peer_b.qps), 4)
        for qp_a, qp_b in zip(peer_a.qps, peer_b.qps):
            self.assertEqual(qp_a.remote_qp_num, qp_b.qp_num)
            self.assertEqual(qp_b.remote_qp_num, qp_a.qp_num)

        # 2. If the dialer fails on "committed" (residual Two-Generals window),
        # retry must recover via already_connected -> replace_token.
        third = self._make_manager()
        fourth = self._make_manager()
        url_d = fourth.bind()
        with mock.patch.object(_connection, "_recv_frame", fail_once("committed")):
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                third.connect(url_d)
        stale_peer = fourth.get_peer(third._engine_id)
        if stale_peer is None:
            raise AssertionError("expected orphaned inbound peer after commit drop")
        self.assertIsNone(third.get_peer(fourth._engine_id))

        before_qps = len(third._pd.created_qps)
        self.assertEqual(third.connect(url_d), 0)
        # First attempt gets already_connected(peer_token), second replaces it.
        self.assertEqual(len(third._pd.created_qps) - before_qps, 8)
        self.assertTrue(
            all(qp.closed for qp in third._pd.created_qps[before_qps : before_qps + 4])
        )
        self.assertTrue(stale_peer.closed)
        self.assertTrue(fourth.has_peers())
        peer_c = third.get_peer(fourth._engine_id)
        peer_d = fourth.get_peer(third._engine_id)
        if peer_c is None or peer_d is None:
            raise AssertionError("expected peers after stale-peer replacement")
        self.assertIsNot(peer_d, stale_peer)
        for qp_c, qp_d in zip(peer_c.qps, peer_d.qps):
            self.assertEqual(qp_c.remote_qp_num, qp_d.qp_num)
            self.assertEqual(qp_d.remote_qp_num, qp_c.qp_num)

        # 3. connect() must replace a failed peer cleanly (remote and self) and
        # has_peers() must exclude failed peers.
        peer_c.mark_failed(RuntimeError("boom"), ib=third._ib)
        self.assertFalse(third.has_peers())
        self.assertEqual(third.connect(url_d), 0)
        self.assertTrue(peer_c.closed)
        self.assertTrue(peer_d.closed)
        self.assertTrue(third.has_peers())
        self.assertTrue(fourth.has_peers())
        new_c = third.get_peer(fourth._engine_id)
        new_d = fourth.get_peer(third._engine_id)
        if new_c is None or new_d is None:
            raise AssertionError("expected healthy peers after reconnect")
        self.assertFalse(new_c.failed)
        self.assertFalse(new_d.failed)
        for qp_c, qp_d in zip(new_c.qps, new_d.qps):
            self.assertEqual(qp_c.remote_qp_num, qp_d.qp_num)
            self.assertEqual(qp_d.remote_qp_num, qp_c.qp_num)

        # A stale replace_token must not tear down a newer healthy peer.
        parsed_d = _memory._PeerUrl.deserialize(url_d)
        with _connection._connect_tcp_socket(
            parsed_d.host, parsed_d.port, deadline=time.monotonic() + 5.0
        ) as probe:
            _connection._send_frame(
                probe,
                {
                    "v": 1,
                    "engine_id": third._engine_id,
                    "max_rd_atomic": 1,
                    "qps": [
                        _connection.base64.b64encode(_QPInfo(999).to_bytes()).decode(
                            "ascii"
                        )
                    ],
                    "replace_token": stale_peer.token,
                },
            )
            probe_resp = _connection._recv_frame(probe, deadline=time.monotonic() + 5.0)
        self.assertEqual(probe_resp.get("status"), "already_connected")
        self.assertEqual(probe_resp.get("peer_token"), new_d.token)
        self.assertIs(fourth.get_peer(third._engine_id), new_d)
        self.assertFalse(new_d.closed)

        self_url = third.bind()
        self.assertEqual(third.connect(self_url), 0)
        self_peer = third.get_peer(third._engine_id)
        if self_peer is None:
            raise AssertionError("expected self peer")
        self_peer.mark_failed(RuntimeError("self boom"), ib=third._ib)
        self.assertEqual(third.connect(self_url), 0)
        self.assertTrue(self_peer.closed)
        new_self = third.get_peer(third._engine_id)
        if new_self is None or new_self.failed:
            raise AssertionError("expected healthy self peer after reconnect")
        for qp in new_self.qps:
            self.assertEqual(qp.remote_qp_num, qp.qp_num)

    def test_timeout_validation_lock_free_qp_create_and_accept_cap(self) -> None:
        for bad_timeout in (None, -1.0, float("nan"), float("inf"), True):
            with self.assertRaisesRegex(ValueError, "timeout"):
                self._make_manager(timeout=bad_timeout)  # type: ignore[arg-type]

        # _create_qp_set must run without holding manager.lock on self, outbound,
        # and inbound paths.
        first, second = self._make_manager(), self._make_manager()
        url_a, url_b = first.bind(), second.bind()
        lock_by_pd = {first._pd: first.lock, second._pd: second.lock}
        orig_create = _connection._create_qp_set
        lock_free: list[bool] = []

        def check_lock_free(ib: Any, ctx: Any, pd: Any, caps: Any, num_qps: int) -> Any:
            lock = lock_by_pd[pd]

            def probe() -> None:
                got = lock.acquire(timeout=0.5)
                if got:
                    lock.release()
                lock_free.append(got)

            t = threading.Thread(target=probe, daemon=True)
            t.start()
            t.join(5)
            self.assertFalse(t.is_alive())
            return orig_create(ib, ctx, pd, caps, num_qps)

        with mock.patch.object(_connection, "_create_qp_set", check_lock_free):
            self.assertEqual(first.connect(url_a), 0)
            self.assertEqual(first.connect(url_b), 0)
        self.assertEqual(lock_free, [True, True, True])

        # Exceeding _MAX_CONCURRENT_HANDSHAKES pauses accept rather than dropping.
        server = self._make_manager()
        paused, release = threading.Event(), threading.Event()
        held = False
        real_sel = _connection.selectors.DefaultSelector

        def make_selector() -> Any:
            sel: Any = real_sel()
            orig_select = sel.select

            def tracked_select(timeout: float | None = None) -> Any:
                if server._accept_paused:
                    paused.set()
                return orig_select(timeout=timeout)

            sel.select = tracked_select
            return sel

        def hold_first(ib: Any, ctx: Any, pd: Any, caps: Any, num_qps: int) -> Any:
            nonlocal held
            if pd is server._pd and not held:
                held = True
                release.wait(timeout=5)
            return orig_create(ib, ctx, pd, caps, num_qps)

        peers = [self._make_manager(timeout=5.0) for _ in range(3)]
        errors: list[BaseException] = []

        def dial(peer: _connection._ConnectionManager, target_url: bytes) -> None:
            try:
                self.assertEqual(peer.connect(target_url), 0)
            except BaseException as exc:
                errors.append(exc)

        started: list[threading.Thread] = []
        patch = mock.patch.object
        with (
            patch(_connection, "_MAX_CONCURRENT_HANDSHAKES", 1),
            patch(_connection.selectors, "DefaultSelector", make_selector),
            patch(
                server, "_wake_accept_locked", wraps=server._wake_accept_locked
            ) as wake_spy,
            patch(_connection, "_create_qp_set", hold_first),
        ):
            url_s = server.bind()
            try:
                for p in peers:
                    t = threading.Thread(target=dial, args=(p, url_s), daemon=True)
                    t.start()
                    started.append(t)
                self.assertTrue(paused.wait(timeout=5))
            finally:
                release.set()
                for t in started:
                    t.join(10)
        self.assertTrue(all(not t.is_alive() for t in started))
        self.assertEqual(errors, [])
        self.assertGreaterEqual(wake_spy.call_count, 1)
        for p in peers:
            p_peer = p.get_peer(server._engine_id)
            s_peer = server.get_peer(p._engine_id)
            if p_peer is None or s_peer is None:
                raise AssertionError("expected connected peer under accept cap")
            for qp_p, qp_s in zip(p_peer.qps, s_peer.qps):
                self.assertEqual(qp_p.remote_qp_num, qp_s.qp_num)


if __name__ == "__main__":
    run_tests()
