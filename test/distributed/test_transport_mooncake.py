# Owner(s): ["oncall: distributed"]

import asyncio
import ctypes
import itertools
import os
import pathlib
import socket
import tempfile
import threading
from dataclasses import dataclass, replace
from datetime import timedelta
from types import SimpleNamespace
from unittest import skipUnless
from unittest.mock import MagicMock, patch

from transport_test_utils import rdma_device, TransportTestMixin

import torch
from torch.distributed._transport import (
    MemoryView,
    new_transport,
    register_transport,
    RemoteBuffer,
    Storage,
    StorageView,
)
from torch.distributed._transport.mooncake import (
    _transport as _mooncake,
    MooncakeMemory,
    MooncakeRemoteBuffer,
    MooncakeStorage,
    MooncakeStorageView,
    MooncakeTransport,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_LINUX,
    run_tests,
    TestCase,
)


class _Opcode:
    Read = "READ"
    Write = "WRITE"


@dataclass(frozen=True)
class _Notify:
    name: str
    msg: str | bytes


class _Engine:
    """In-process fake of mooncake.engine.TransferEngine.

    Transfers copy bytes directly between the real process addresses of the
    registered tensors, so the shared conformance assertions observe real data
    movement without RDMA hardware. Like Mooncake, a transfer resolves ``peer``
    to that engine and fails unless the local range is registered here and the
    remote range is registered on the peer. A peer is a P2P ``host:port``, a
    segment name published to a metadata server, or a ``file://`` segment that
    TENT reads and writes with positioned I/O. Mooncake batch ids are freed
    BatchDesc addresses, so a settled batch id is handed out again.

    Notifies model Mooncake 0.3.14's RDMA path: messages come back as str and
    a non-UTF-8 one makes ``get_notifies`` raise, and a notify attached to a
    nonempty transfer is dropped, as real ones can be.
    """

    _next_port = 20000
    _by_port: dict[int, "_Engine"] = {}
    _by_name: dict[str, "_Engine"] = {}

    def __init__(self):
        self._regions: dict[int, int] = {}
        self._port = 0
        self._batches: set[int] = set()
        self._failed: set[int] = set()
        self._notifies: list[_Notify] = []
        self._notify_lock = threading.Lock()
        self.options = None

    def initialize(self, host, metadata_server, protocol, device_name):
        self.options = (metadata_server, protocol, device_name)
        type(self)._next_port += 1
        self._port = type(self)._next_port
        self._by_port[self._port] = self
        if metadata_server != "P2PHANDSHAKE":
            self._by_name[host] = self
        return 0

    def get_rpc_port(self):
        return self._port

    def register_memory(self, address, length, location="*"):
        if address in self._regions:
            raise AssertionError("allocation registered twice")
        self._regions[address] = length
        return 0

    def unregister_memory(self, address):
        self._regions.pop(address, None)
        return 0

    def _covers(self, address, length):
        return any(
            start <= address and address + length <= start + size
            for start, size in self._regions.items()
        )

    def _peer(self, peer):
        if peer in self._by_name:
            return self._by_name[peer]
        port = peer.rpartition(":")[2]
        return self._by_port.get(int(port)) if port.isdigit() else None

    def _file_transfer(self, path, requests, opcode):
        fd = os.open(path, os.O_RDWR)
        try:
            size = os.fstat(fd).st_size
            if not all(
                self._covers(buffer, length) and offset + length <= size
                for buffer, offset, length in requests
            ):
                return False
            for buffer, offset, length in requests:
                if opcode == _Opcode.Write:
                    os.pwrite(fd, ctypes.string_at(buffer, length), offset)
                else:
                    ctypes.memmove(buffer, os.pread(fd, length, offset), length)
            return True
        finally:
            os.close(fd)

    def batch_transfer_async(self, peer, buffers, peer_buffers, lengths, opcode):
        batch_id = next(i for i in itertools.count(1) if i not in self._batches)
        self._batches.add(batch_id)
        requests = list(zip(buffers, peer_buffers, lengths))
        if peer.startswith("file://"):
            if not self._file_transfer(peer[len("file://") :], requests, opcode):
                self._failed.add(batch_id)
            return batch_id
        target = self._peer(peer)
        if target is None or not all(
            self._covers(buffer, length) and target._covers(peer_buffer, length)
            for buffer, peer_buffer, length in requests
        ):
            self._failed.add(batch_id)
            return batch_id
        for buffer, peer_buffer, length in requests:
            if opcode == _Opcode.Write:
                ctypes.memmove(peer_buffer, buffer, length)
            else:
                ctypes.memmove(buffer, peer_buffer, length)
        return batch_id

    def transfer_check_status(self, batch_id):
        self._batches.discard(batch_id)
        if batch_id in self._failed:
            self._failed.discard(batch_id)
            return -1
        return 1

    def transfer_sync(self, peer, buffer, peer_buffer, length, opcode, notify=None):
        target = self._peer(peer)
        if target is None:
            return -1
        if length:
            if not (
                self._covers(buffer, length) and target._covers(peer_buffer, length)
            ):
                return -1
            source, destination = (
                (buffer, peer_buffer)
                if opcode == _Opcode.Write
                else (peer_buffer, buffer)
            )
            ctypes.memmove(destination, source, length)
        elif notify is not None:
            with target._notify_lock:
                target._notifies.append(notify)
        return 0

    def get_notifies(self):
        with self._notify_lock:
            notifies, self._notifies = self._notifies, []
        return [
            _Notify(n.name, n.msg if isinstance(n.msg, str) else n.msg.decode())
            for n in notifies
        ]


def _backend():
    return SimpleNamespace(
        TransferEngine=_Engine, TransferOpcode=_Opcode, TransferNotify=_Notify
    )


class TestMooncakeTransport(TransportTestMixin, TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        register_transport("mooncake", MooncakeTransport, replace=True)
        self.addCleanup(_mooncake._pinned_registrations.clear)
        self.addCleanup(self._close_pinned_storage_fds)
        self.addCleanup(_Engine._by_port.clear)
        self.addCleanup(_Engine._by_name.clear)
        # The fake engine models the classic engine unless a test enables TENT.
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MC_USE_TENT", None)
        os.environ.pop("MC_USE_TEV1", None)

    def make_transport_pair(self):
        with patch.object(_mooncake, "_load_backend", return_value=_backend()):
            first = new_transport("mooncake", host="127.0.0.1")
            second = new_transport("mooncake", host="127.0.0.1")
        self.addCleanup(second.close)
        self.addCleanup(first.close)
        self.assertEqual(first.connect(second.bind()), 0)
        self.assertEqual(second.connect(first.bind()), 0)
        return first, second

    @staticmethod
    def _close_pinned_storage_fds():
        while _mooncake._pinned_storage_fds:
            os.close(_mooncake._pinned_storage_fds.pop()[1])

    def test_initialize_uses_p2p_handshake(self):
        with patch.object(_mooncake, "_load_backend", return_value=_backend()):
            transport = new_transport(
                "mooncake", host="127.0.0.1", protocol="tcp", device_name="mlx5_0"
            )
        self.addCleanup(transport.close)
        self.assertEqual(transport._engine.options, ("P2PHANDSHAKE", "tcp", "mlx5_0"))
        self.assertTrue(transport._endpoint.startswith("127.0.0.1:"))

    def test_ipv6_host_requires_mc_use_ipv6(self):
        with patch.object(_mooncake, "_load_backend", return_value=_backend()):
            with patch.dict(os.environ, {"MC_USE_IPV6": "1"}):
                transport = new_transport("mooncake", host="::1")
            self.addCleanup(transport.close)
            self.assertTrue(transport._endpoint.startswith("[::1]:"))
            with patch.dict(os.environ):
                os.environ.pop("MC_USE_IPV6", None)
                with self.assertRaises(RuntimeError) as ctx:
                    new_transport("mooncake", host="::1")
                # host is unused with a metadata server.
                server = "redis://127.0.0.1:6379"
                MooncakeTransport(host="::1", metadata_server=server).close()
        self.assertIsInstance(ctx.exception.__cause__, ValueError)

    def test_initialization_failure_raises(self):
        with patch.object(_mooncake, "_load_backend", return_value=_backend()):
            with patch.object(_Engine, "initialize", return_value=-1):
                with self.assertRaises(RuntimeError):
                    new_transport("mooncake")

    def test_descriptor_roundtrip_excludes_metadata_blob(self):
        descriptor = MooncakeRemoteBuffer("[::1]:20001", 4096, 64, 0, "DRAM")
        restored = MooncakeRemoteBuffer.deserialize(descriptor.serialize())
        self.assertEqual(descriptor, restored)
        self.assertEqual(
            set(MooncakeRemoteBuffer._fields),
            {
                "endpoint",
                "address",
                "length",
                "device_id",
                "memory_type",
            },
        )

    def test_registration_reuse_and_validation(self):
        first, _ = self.make_transport_pair()
        tensor = torch.zeros(32, dtype=torch.uint8)
        with patch.object(_Engine, "register_memory", return_value=0) as native:
            memory = first.register_memory(tensor)
            self.assertIs(
                memory._registration, first.register_memory(tensor)._registration
            )
        native.assert_called_once_with(tensor.data_ptr(), 32, "*")
        self.assertIsInstance(memory, MooncakeMemory)
        with self.assertRaises(ValueError):
            first.register_memory(torch.empty(0))
        with self.assertRaises(ValueError):
            first.register_memory(torch.zeros(4, 4).t())
        with self.assertRaises(TypeError):
            first.register_memory(None)

    def test_transfer_to_unconnected_peer_rejected(self):
        first, second = self.make_transport_pair()
        source = first.register_memory(torch.ones(8, dtype=torch.uint8))
        stranger = MooncakeRemoteBuffer("[::1]:9", 0, 8, 0, "DRAM")
        with self.assertRaises(ValueError):
            first.write(source.to_view(), stranger)

    def test_stream_transfers_after_close_raise(self):
        first, second = self.make_transport_pair()
        source = first.register_memory(torch.ones(8, dtype=torch.uint8))
        view, mutable_view = source.to_view(), source.to_mutable_view()
        remote = second.register_memory(torch.zeros(8, dtype=torch.uint8))
        remote = remote.to_remote_buffer()
        first.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.write_stream(view, remote, stream=MagicMock())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.read_stream(mutable_view, remote, stream=MagicMock())
        self.assertFalse(first._cuda_streams)

    def test_connects_multiple_peers(self):
        first, second = self.make_transport_pair()
        with patch.object(_mooncake, "_load_backend", return_value=_backend()):
            peers = [new_transport("mooncake", host="127.0.0.1") for _ in range(2)]
        third, fourth = peers
        self.addCleanup(fourth.close)
        self.addCleanup(third.close)
        self.assertEqual(first.connect(third.bind()), 0)
        self.assertEqual(first.connect(third.bind()), 0)
        self.assertEqual(first._peers, {second._endpoint, third._endpoint})
        source = first.register_memory(torch.arange(8, dtype=torch.uint8))
        targets = [torch.zeros(8, dtype=torch.uint8) for _ in range(3)]
        remotes = [
            peer.register_memory(target).to_remote_buffer()
            for peer, target in zip((second, third, fourth), targets)
        ]
        works = [first.write(source.to_view(), r, async_op=True) for r in remotes[:2]]
        for work in works:
            work.wait()
        self.assertEqual(targets[0], torch.arange(8, dtype=torch.uint8))
        self.assertEqual(targets[1], targets[0])
        with self.assertRaisesRegex(ValueError, "connected peer"):
            first.write(source.to_view(), remotes[2])
        first.close()
        self.assertFalse(first.connected())
        self.assertEqual(first._peers, set())

    def test_transfers_reach_the_descriptor_peer(self):
        first, second = self.make_transport_pair()
        with patch.object(_mooncake, "_load_backend", return_value=_backend()):
            third = new_transport("mooncake", host="127.0.0.1")
        self.addCleanup(third.close)
        first.connect(third.bind())
        source = first.register_memory(torch.arange(8, dtype=torch.uint8))
        targets = [torch.zeros(8, dtype=torch.uint8) for _ in range(2)]
        memories = [p.register_memory(t) for p, t in zip((second, third), targets)]
        remotes = [memory.to_remote_buffer() for memory in memories]
        first.write(source.to_view(), remotes[1])
        self.assertEqual(targets[1], torch.arange(8, dtype=torch.uint8))
        self.assertEqual(targets[0].count_nonzero(), 0)
        misrouted = replace(remotes[1], endpoint=remotes[0].endpoint)
        targets[1].zero_()
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            first.write(source.to_view(), misrouted)
        self.assertEqual(targets[1].count_nonzero(), 0)
        second.unregister_memory(memories[0])
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            first.write(source.to_view(), remotes[0])
        self.assertEqual(targets[0].count_nonzero(), 0)

    def test_remote_slice_ranges(self):
        _, second = self.make_transport_pair()
        remote = second.register_memory(
            torch.zeros(8, dtype=torch.uint8)
        ).to_remote_buffer()
        part = remote.slice(2, 4).slice(1, 2)
        self.assertEqual((part.address, part.length), (remote.address + 3, 2))
        self.assertEqual(part.endpoint, remote.endpoint)
        self.assertEqual(remote.slice(remote.length).length, 0)

    def test_slice_unregistered_view(self):
        first, _ = self.make_transport_pair()
        source = first.register_memory(torch.ones(8, dtype=torch.uint8))
        view = source.to_view()
        first.unregister_memory(source)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            view.slice(1)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            view[1:]

    def test_unregister_then_use_fails(self):
        first, second = self.make_transport_pair()
        source = first.register_memory(torch.ones(8, dtype=torch.uint8))
        remote = second.register_memory(
            torch.zeros(8, dtype=torch.uint8)
        ).to_remote_buffer()
        stale_view = source.to_view()
        first.unregister_memory(source)
        with self.assertRaises(RuntimeError):
            source.to_view()
        with self.assertRaises(RuntimeError):
            first.write(stale_view, remote)

    def test_close_after_handled_failure_does_not_reraise(self):
        first, second = self.make_transport_pair()
        source = first.register_memory(torch.ones(8, dtype=torch.uint8))
        remote = second.register_memory(
            torch.zeros(8, dtype=torch.uint8)
        ).to_remote_buffer()
        with patch.object(_Engine, "transfer_check_status", return_value=-1):
            with self.assertRaises(RuntimeError):
                first.write(source.to_view(), remote)
        # The handled failure settled and was dropped; close must not resurface
        # it, and a second close/__exit__ must stay a no-op.
        self.assertEqual(first._pending, {})
        first.close()
        first.close()

    def test_failed_transfer_fails_only_its_work(self):
        first, second = self.make_transport_pair()
        with patch.object(_mooncake, "_load_backend", return_value=_backend()):
            third = new_transport("mooncake", host="127.0.0.1")
        self.addCleanup(third.close)
        first.connect(third.bind())
        source = first.register_memory(torch.arange(8, dtype=torch.uint8))
        target = torch.zeros(8, dtype=torch.uint8)
        dead = second.register_memory(torch.zeros(8, dtype=torch.uint8))
        live = third.register_memory(target).to_remote_buffer()
        with patch.object(_Engine, "transfer_check_status", return_value=-1):
            with self.assertRaisesRegex(RuntimeError, "transfer failed"):
                first.write(source.to_view(), dead.to_remote_buffer())
        first.write(source.to_view(), live)
        self.assertEqual(target, torch.arange(8, dtype=torch.uint8))
        with patch.object(_Engine, "unregister_memory", return_value=0) as native:
            first.unregister_memory(source)
        native.assert_called_once_with(source._registration.address)

    def test_timeout_status_pins_memory(self):
        first, second = self.make_transport_pair()
        timed_out = first.register_memory(torch.ones(8, dtype=torch.uint8))
        other = first.register_memory(torch.ones(8, dtype=torch.uint8))
        remote = second.register_memory(
            torch.zeros(8, dtype=torch.uint8)
        ).to_remote_buffer()
        with patch.object(_Engine, "transfer_check_status", return_value=-2) as check:
            with self.assertRaisesRegex(RuntimeError, "stays pinned"):
                first.write(timed_out.to_view(), remote)
        check.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "pinned after a timed-out"):
            first.write(timed_out.to_view(), remote)
        first.write(other.to_view(), remote)
        engine = first._engine
        with patch.object(_Engine, "unregister_memory", return_value=0) as native:
            first.unregister_memory(timed_out)
            first.close()
        native.assert_called_once_with(other._registration.address)
        self.assertEqual(
            _mooncake._pinned_registrations, [(engine, timed_out._registration)]
        )

    def test_connect_rejects_malformed_peer_url(self):
        first, _ = self.make_transport_pair()
        peers = set(first._peers)
        for url in (b"", b"host", b"host:", b":1234", b"host:port", b"\xff:1"):
            with self.assertRaisesRegex(ValueError, r"bind\(\) endpoint"):
                first.connect(url)
        self.assertEqual(first._peers, peers)
        self.assertEqual(first.connect(b"[::1]:1234"), 0)

    def test_reused_batch_id_is_not_dropped(self):
        first, second = self.make_transport_pair()
        source = first.register_memory(torch.ones(8, dtype=torch.uint8))
        remote = second.register_memory(
            torch.zeros(8, dtype=torch.uint8)
        ).to_remote_buffer()
        check = _Engine.transfer_check_status
        resubmitted = []

        def check_then_submit(engine, batch_id):
            # Submit while the poller is between the status check, which frees
            # batch_id, and its bookkeeping, as a concurrent caller could.
            status = check(engine, batch_id)
            if not resubmitted:
                work = first.write(source.to_view(), remote, async_op=True)
                resubmitted.append((work, batch_id in first._batches))
            return status

        with patch.object(_Engine, "transfer_check_status", check_then_submit):
            first.write(source.to_view(), remote)
            work, reused = resubmitted[0]
            self.assertTrue(reused)
            work.wait(timedelta(seconds=5))
        self.assertEqual(first._batches, {})

    def test_close_async_after_handled_failure_does_not_reraise(self):
        first, second = self.make_transport_pair()
        source = first.register_memory(torch.ones(8, dtype=torch.uint8))
        remote = second.register_memory(
            torch.zeros(8, dtype=torch.uint8)
        ).to_remote_buffer()

        async def run():
            with patch.object(_Engine, "transfer_check_status", return_value=-1):
                with self.assertRaises(RuntimeError):
                    await first.write_async(source.to_view(), remote)
            self.assertEqual(first._pending, {})
            await first.close_async()
            await first.close_async()

        asyncio.run(run())

    def test_notifications_from_unconnected_peers(self):
        first, second = self.make_transport_pair()
        with patch.object(_mooncake, "_load_backend", return_value=_backend()):
            third = new_transport("mooncake", host="127.0.0.1")
        self.addCleanup(third.close)
        third.connect(first.bind())
        third.send_notification(first.peer_id, b"third").wait()
        second.send_notification(first.peer_id, b"second").wait()
        self.assertEqual(
            sorted(self._receive(first, 2)),
            sorted([(third.peer_id, b"third"), (second.peer_id, b"second")]),
        )
        with self.assertRaisesRegex(ValueError, "not connected"):
            first.send_notification(third.peer_id, b"reply")

    def test_failed_transfer_sends_no_notification(self):
        first, second = self.make_transport_pair()
        view = first.register_memory(torch.ones(8, dtype=torch.uint8)).to_view()
        memory = second.register_memory(torch.zeros(8, dtype=torch.uint8))
        remote = memory.to_remote_buffer()
        second.unregister_memory(memory)
        work = first.write(view, remote, async_op=True, notification=b"lost")
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            work.wait()
        first.send_notification(second.peer_id, b"after").wait()
        self.assertEqual(self._receive(second), [(first.peer_id, b"after")])

    def test_notify_construction_failure_raises_before_transfer(self):
        first, second = self.make_transport_pair()
        view = first.register_memory(torch.ones(8, dtype=torch.uint8)).to_view()
        remote = second.register_memory(torch.zeros(8, dtype=torch.uint8))
        error = AttributeError("no TransferNotify")
        with patch.object(first._backend, "TransferNotify", side_effect=error):
            with self.assertRaisesRegex(AttributeError, "no TransferNotify"):
                first.write(view, remote.to_remote_buffer(), notification=b"x")
        self.assertEqual(first._pending, {})
        first.close()

    def test_notify_dispatch_failure_settles_work(self):
        first, second = self.make_transport_pair()
        view = first.register_memory(torch.ones(8, dtype=torch.uint8)).to_view()
        remote = second.register_memory(torch.zeros(8, dtype=torch.uint8))
        error = TypeError("bad binding call")
        with patch.object(first, "_send_notify", side_effect=error):
            work = first.write(
                view, remote.to_remote_buffer(), async_op=True, notification=b"x"
            )
            with self.assertRaisesRegex(TypeError, "bad binding call"):
                work.wait(timedelta(seconds=30))
        first.close()

    def test_foreign_notifies_are_dropped(self):
        first, second = self.make_transport_pair()
        engine = second._engine
        engine._notifies += [_Notify("raw", "not base64!"), _Notify("ok", "b2s=")]
        self.assertEqual(second.wait_notifications(timeout=0), [("ok", b"ok")])
        engine._notifies.append(_Notify("raw", b"\xff"))
        with self.assertLogs(_mooncake.logger, "WARNING"):
            self.assertEqual(second.wait_notifications(timeout=0), [])
        first.send_notification(second.peer_id, b"still works").wait()
        self.assertEqual(self._receive(second), [(first.peer_id, b"still works")])

    def test_drain_failure_propagates(self):
        first, second = self.make_transport_pair()
        error = RuntimeError("transient native error")
        with patch.object(second._engine, "get_notifies", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "transient native error"):
                second.wait_notifications(timeout=0)
        first.send_notification(second.peer_id, b"after").wait()
        self.assertEqual(self._receive(second), [(first.peer_id, b"after")])

    def test_close_wakes_blocked_waiter(self):
        first, second = self.make_transport_pair()
        drained = threading.Event()
        drain = second._drain_notifies
        errors = []

        def drain_and_signal():
            drain()
            drained.set()

        def blocked():
            try:
                second.wait_notifications(timeout=30)
            except RuntimeError as error:
                errors.append(error)

        with patch.object(second, "_drain_notifies", drain_and_signal):
            waiter = threading.Thread(target=blocked)
            waiter.start()
            self.assertTrue(drained.wait(30))
            second.close()
            waiter.join(30)
        self.assertFalse(waiter.is_alive())
        self.assertRegex(str(errors[0]), "closed")

    def _new_transport(self, tent=False, **kwargs):
        env = {"MC_USE_TENT": "1"} if tent else {}
        with (
            patch.dict(os.environ, env),
            patch.object(_mooncake, "_load_backend", return_value=_backend()),
        ):
            transport = new_transport("mooncake", host="127.0.0.1", **kwargs)
        self.addCleanup(transport.close)
        return transport

    def test_metadata_server_uses_segment_names(self):
        server = "redis://127.0.0.1:6379"
        first = self._new_transport(metadata_server=server)
        second = self._new_transport(metadata_server=server, segment_name="peer-b")
        self.assertEqual(first._engine.options[0], server)
        self.assertEqual(second.bind(), b"peer-b")
        self.assertIn("/", first.peer_id)
        self.assertEqual(first.connect(second.bind()), 0)
        with self.assertRaisesRegex(ValueError, r"bind\(\) endpoint"):
            first.connect(b"file:///tmp/x")
        source = torch.arange(8, dtype=torch.uint8)
        target = torch.zeros(8, dtype=torch.uint8)
        remote = second.register_memory(target).to_remote_buffer()
        first.write(first.register_memory(source).to_view(), remote)
        self.assertEqual(target, source)
        with self.assertRaisesRegex(ValueError, "metadata_server"):
            MooncakeTransport(segment_name="peer-c")
        with self.assertRaisesRegex(ValueError, "segment_name"):
            MooncakeTransport(metadata_server=server, segment_name="file://x")

    def _tent_transport(self):
        return self._new_transport(tent=True)

    def _temp_file(self, size):
        file = tempfile.NamedTemporaryFile()  # noqa: SIM115
        self.addCleanup(file.close)
        os.ftruncate(file.fileno(), size)
        return file

    @skipUnless(IS_LINUX, "Mooncake FILE storage requires Linux")
    def test_file_storage(self):
        transport = self._tent_transport()
        self.assertEqual(transport.max_notification_size(), 0)
        size = 64
        file = self._temp_file(size)
        source = torch.arange(size, dtype=torch.uint8)
        destination = torch.zeros_like(source)
        source_memory = transport.register_memory(source)
        destination_memory = transport.register_memory(destination)
        source_view = source_memory.to_view()
        destination_view = destination_memory.to_mutable_view()
        storage = transport.register_storage("FILE", pathlib.Path(file.name), size)
        self.assertIsInstance(storage, MooncakeStorage)
        self.assertIsInstance(storage, Storage)
        self.assertEqual((storage.memory_type, storage.length), ("FILE", size))
        self.assertNotIsInstance(source_memory, Storage)
        storage_view = storage.to_view()
        self.assertIsInstance(storage_view, MooncakeStorageView)
        self.assertIsInstance(storage_view, StorageView)
        self.assertNotIsInstance(storage_view, RemoteBuffer)
        self.assertNotIsInstance(storage_view, MemoryView)
        self.assertEqual(
            (storage_view.memory_type, storage_view.offset, storage_view.length),
            ("FILE", 0, size),
        )
        half = size // 2
        transport.write(source_view[:half], storage_view[half:])
        transport.write(source_view[half:], storage_view[:half], async_op=True).wait()
        transport.read(destination_view[:half], storage_view[half:])
        transport.read(destination_view[half:], storage_view[:half])
        self.assertEqual(destination, source)
        self.assertEqual(os.pread(file.fileno(), 4, half), bytes(range(4)))

        destination.zero_()
        transport.write_batch(
            [
                (source_view[:half], storage_view[:half]),
                (source_view[half:], storage_view[half:]),
            ]
        )
        transport.read_batch(
            [
                (destination_view[:half], storage_view[:half]),
                (destination_view[half:], storage_view[half:]),
            ]
        )
        self.assertEqual(destination, source)

        fd = os.dup(file.fileno())
        self.addCleanup(os.close, fd)
        by_fd = transport.register_storage("FILE", fd, half)
        transport.read(destination_view[:half], by_fd.to_view())
        self.assertEqual(destination[:half], source[:half])
        # Targets stay unique after unregistering: Mooncake caches a file
        # handle per target for the engine's lifetime.
        old_path = by_fd._registration.path
        transport.unregister_storage(by_fd)
        renewed = transport.register_storage("FILE", file.name, half)
        self.assertNotEqual(renewed._registration.path, old_path)
        os.stat(old_path)
        transport.unregister_storage(renewed)

        with self.assertRaisesRegex(ValueError, "does not fit"):
            transport.write(source_view[:8], storage_view.slice(size - 4))
        with self.assertRaisesRegex(ValueError, "storage transfers cannot carry"):
            transport.write(source_view, storage_view, notification=b"done")
        with self.assertRaisesRegex(NotImplementedError, "notifications"):
            transport.wait_notifications(timeout=0)
        peer_remote = source_memory.to_remote_buffer()
        self.assertNotIsInstance(peer_remote, StorageView)
        for memory_type in ("FILE", "OBJ", "BLOCK"):
            forged = replace(peer_remote, memory_type=memory_type)
            with self.assertRaisesRegex(ValueError, "unsupported remote memory type"):
                transport.read(destination_view, forged)
        with patch.object(transport, "_cuda_stream") as cuda_stream:
            transport.write_stream(source_view, storage_view, stream=MagicMock())
            transport.read_stream(destination_view, storage_view, stream=MagicMock())
        self.assertEqual(cuda_stream.return_value.enqueue.call_count, 2)
        transfer = cuda_stream.return_value.enqueue.call_args.args[0]
        transfer = transfer._replace(remote=storage_view[8:])
        with (
            patch.object(transport, "_cuda_stream_transfers", return_value=[transfer]),
            self.assertRaisesRegex(RuntimeError, "CUDA stream"),
        ):
            transport.unregister_storage(storage)
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            transport.unregister_memory(storage)
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            self._tent_transport().unregister_storage(storage)
        transport.unregister_storage(storage)
        transport.unregister_storage(storage)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            transport.read(destination_view, storage_view)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            storage.to_view()
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            storage_view.slice(1)
        # Open storage fds keep the transport alive until close.
        transport.unregister_memory(source_memory)
        transport.unregister_memory(destination_memory)
        self.assertIn(transport, _mooncake._live_transports)
        transport.close()
        self.assertNotIn(transport, _mooncake._live_transports)

    @skipUnless(IS_LINUX, "Mooncake FILE storage requires Linux")
    def test_file_storage_validation(self):
        file = self._temp_file(16)
        with self.assertRaisesRegex(NotImplementedError, "MC_USE_TENT"):
            self._new_transport().register_storage("FILE", file.name, 16)
        transport = self._tent_transport()
        with self.assertRaisesRegex(ValueError, "memory_type"):
            self._new_transport().register_storage("FOO", file.name, 16)
        with self.assertRaisesRegex(NotImplementedError, "only FILE"):
            transport.register_storage("OBJ", "key", 16)
        with self.assertRaisesRegex(ValueError, "less than"):
            transport.register_storage("FILE", file.name, 17)
        with self.assertRaisesRegex(IsADirectoryError, "Is a directory"):
            transport.register_storage("FILE", tempfile.gettempdir(), 16)
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            transport.register_storage("FILE", os.devnull, 16)
        s1, s2 = socket.socketpair()
        self.addCleanup(s1.close)
        self.addCleanup(s2.close)
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            transport.register_storage("FILE", s1.fileno(), 16)
        with self.assertRaisesRegex(ValueError, "empty"):
            transport.register_storage("FILE", file.name, 0)
        with self.assertRaisesRegex(ValueError, "empty"):
            transport.register_storage("FILE", "", 16)
        with self.assertRaisesRegex(TypeError, "length"):
            transport.register_storage("FILE", file.name, True)
        with self.assertRaisesRegex(TypeError, "path or file descriptor"):
            transport.register_storage("FILE", b"path", 16)
        read_only = os.open(file.name, os.O_RDONLY)
        self.addCleanup(os.close, read_only)
        with self.assertRaisesRegex(ValueError, "read-write"):
            transport.register_storage("FILE", read_only, 16)
        if os.geteuid() != 0:
            # TENT reopens the fd path, which rechecks file permissions.
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            path = os.path.join(directory.name, "read-only")
            unopenable = os.open(path, os.O_RDWR | os.O_CREAT, 0o400)
            self.addCleanup(os.close, unopenable)
            os.ftruncate(unopenable, 16)
            with self.assertRaisesRegex(PermissionError, "/proc/self/fd"):
                transport.register_storage("FILE", unopenable, 16)
        other = self._tent_transport()
        storage_view = other.register_storage("FILE", file.name, 16).to_view()
        view = transport.register_memory(torch.zeros(16, dtype=torch.uint8)).to_view()
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            transport.write(view, storage_view)

    @skipUnless(IS_LINUX, "Mooncake FILE storage requires Linux")
    def test_unregister_storage_with_pending_transfer(self):
        transport = self._tent_transport()
        file = self._temp_file(16)
        storage = transport.register_storage("FILE", file.name, 16)
        view = transport.register_memory(torch.zeros(16, dtype=torch.uint8)).to_view()
        with patch.object(_Engine, "transfer_check_status", return_value=0):
            work = transport.write(view, storage.to_view(), async_op=True)
            with self.assertRaisesRegex(RuntimeError, "pending"):
                transport.unregister_storage(storage)
        work.wait()
        transport.unregister_storage(storage)

    @skipUnless(IS_LINUX, "Mooncake FILE storage requires Linux")
    def test_timed_out_storage_transfer_pins_storage(self):
        transport = self._tent_transport()
        file = self._temp_file(16)
        storage = transport.register_storage("FILE", file.name, 16)
        storage_view = storage.to_view()
        view = transport.register_memory(torch.zeros(16, dtype=torch.uint8)).to_view()
        with patch.object(_Engine, "transfer_check_status", return_value=-2):
            with self.assertRaisesRegex(
                RuntimeError, "storage rejects further transfers"
            ):
                transport.write(view, storage_view)
        with self.assertRaisesRegex(RuntimeError, "storage is pinned"):
            transport.write(view, storage_view)
        fd = int(storage._registration.path.rsplit("/", 1)[1])
        transport.unregister_storage(storage)
        self.assertFalse(storage._registration.active)
        # The descriptor stays open until close, so it is never reused.
        os.fstat(fd)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            transport.write(view, storage_view)
        engine = transport._engine
        transport.close()
        # Mooncake may still access pinned storage, so close keeps its fd.
        os.fstat(fd)
        self.assertEqual(_mooncake._pinned_storage_fds, [(engine, fd)])

    @skipUnless(IS_LINUX, "Mooncake FILE storage requires Linux")
    def test_close_releases_storage(self):
        transport = self._tent_transport()
        file = self._temp_file(16)
        storage = transport.register_storage("FILE", file.name, 16)
        fd = int(storage._registration.path.rsplit("/", 1)[1])
        transport.close()
        self.assertFalse(storage._registration.active)
        self.assertEqual(transport._storage_fds, {})
        with self.assertRaisesRegex(OSError, "Bad file descriptor"):
            os.fstat(fd)

    @skipUnless(IS_LINUX, "Mooncake FILE storage requires Linux")
    def test_close_continues_after_fd_close_failure(self):
        transport = self._tent_transport()
        storages = [
            transport.register_storage("FILE", self._temp_file(16).name, 16)
            for _ in range(2)
        ]
        fds = [int(s._registration.path.rsplit("/", 1)[1]) for s in storages]
        real_close = os.close
        failed: list[int] = []

        def fail_storage_fds(fd):
            if fd in fds:
                failed.append(fd)
                raise OSError("boom")
            real_close(fd)

        try:
            with patch.object(_mooncake.os, "close", side_effect=fail_storage_fds):
                transport.close()
        finally:
            for fd in fds:
                real_close(fd)
        self.assertCountEqual(failed, fds)
        self.assertTrue(transport._closed)
        self.assertEqual(transport._storage_fds, {})
        self.assertNotIn(transport, _mooncake._live_transports)

    def test_send_notification_wait_honors_timeout(self):
        first, second = self.make_transport_pair()
        real_sync = first._engine.transfer_sync
        release = threading.Event()

        def held_sync(*args):
            release.wait(30)
            return real_sync(*args)

        with patch.object(first._engine, "transfer_sync", held_sync):
            work = first.send_notification(second.peer_id, b"x", timeout=0.05)
            with self.assertRaises(TimeoutError):
                work.wait()
            release.set()
            self.assertTrue(work.wait(timedelta(seconds=30)))
        self.assertEqual(self._receive(second), [(first.peer_id, b"x")])


_RUN_INTEGRATION = os.environ.get("RUN_MOONCAKE_INTEGRATION") == "1"


_SKIP_INTEGRATION = skipUnless(
    _RUN_INTEGRATION and MooncakeTransport.supported(),
    "set RUN_MOONCAKE_INTEGRATION=1 with a working Mooncake install to run",
)


class _MooncakeIntegrationMixin:
    protocol = os.environ.get("MOONCAKE_PROTOCOL", "rdma")
    # For example redis://host:6379; notifications are skipped under MC_USE_TENT=1.
    metadata_server = os.environ.get("MOONCAKE_METADATA_SERVER", "P2PHANDSHAKE")

    def _new_transport(self, index=0, device="cpu"):
        transport = new_transport(
            "mooncake",
            device,
            host="127.0.0.1",
            protocol=self.protocol,
            metadata_server=self.metadata_server,
            device_name=rdma_device(index) or "",
        )
        self.addCleanup(transport.close)
        return transport

    def make_transport_pair(self, device="cpu"):
        first = self._new_transport(0, device)
        second = self._new_transport(1, device)
        self.assertEqual(first.connect(second.bind()), 0)
        self.assertEqual(second.connect(first.bind()), 0)
        return first, second


@_SKIP_INTEGRATION
class TestMooncakeTransportIntegration(
    _MooncakeIntegrationMixin, TransportTestMixin, TestCase
):
    hw_classification = HardwareClassification.GENERIC

    def test_connects_multiple_peers(self):
        first, second = self.make_transport_pair()
        third = self._new_transport(2)
        self.assertEqual(first.connect(third.bind()), 0)
        source = torch.arange(64, dtype=torch.uint8)
        view = first.register_memory(source).to_view()
        targets = [torch.zeros(64, dtype=torch.uint8) for _ in range(2)]
        remotes = [
            peer.register_memory(target).to_remote_buffer()
            for peer, target in zip((second, third), targets)
        ]
        works = [
            first.write(view[:32], remotes[0][16:48], async_op=True),
            first.write(view[32:], remotes[1][:32], async_op=True),
        ]
        for work in works:
            work.wait()
        self.assertEqual(targets[0][16:48], source[:32])
        self.assertEqual(targets[1][:32], source[32:])
        self.assertEqual(targets[0][:16].count_nonzero(), 0)
        self.assertEqual(targets[1][32:].count_nonzero(), 0)

    @skipUnless(IS_LINUX, "Mooncake FILE storage requires Linux")
    def test_file_storage(self):
        transport = self._new_transport()
        if not transport._tent:
            self.skipTest("set MC_USE_TENT=1 or MC_USE_TEV1=1")
        size = 1 << 20
        with tempfile.NamedTemporaryFile() as file:
            os.ftruncate(file.fileno(), size)
            source = torch.arange(size // 4, dtype=torch.int32)
            destination = torch.zeros_like(source)
            source_view = transport.register_memory(source).to_view()
            destination_view = transport.register_memory(destination).to_mutable_view()
            storage = transport.register_storage("FILE", file.name, size)
            storage_view = storage.to_view()
            half = size // 2
            transport.write(source_view.slice(0, half), storage_view.slice(half, half))
            transport.write(source_view.slice(half, half), storage_view.slice(0, half))
            transport.read(
                destination_view.slice(0, half), storage_view.slice(half, half)
            )
            transport.read(
                destination_view.slice(half, half), storage_view.slice(0, half)
            )
            self.assertEqual(destination, source)
            self.assertEqual(
                os.pread(file.fileno(), 16, half), source[:4].numpy().tobytes()
            )
            transport.unregister_storage(storage)


@_SKIP_INTEGRATION
@skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestMooncakeTransportCUDAIntegration(_MooncakeIntegrationMixin, TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_cuda_transfers(self):
        # VRAM to VRAM, DRAM to VRAM and VRAM to DRAM, on different GPUs if present.
        first, second = self.make_transport_pair(device=None)
        devices = [torch.device("cuda", i % torch.cuda.device_count()) for i in (0, 1)]
        # Distinct offsets per direction catch swapped sources or destinations.
        source = torch.arange(1 << 20, dtype=torch.int32, device=devices[0])
        vram_to_dram_source = source + 10
        host_source = source.cpu() + 20
        targets = [torch.zeros_like(source, device=devices[1]) for _ in range(2)]
        host_target = torch.zeros_like(host_source)
        read_target = torch.zeros_like(source)
        for device in devices:
            torch.cuda.synchronize(device)
        source_memory = first.register_memory(source)
        remote_vram, remote_from_dram, remote_dram = (
            second.register_memory(target).to_remote_buffer()
            for target in (*targets, host_target)
        )
        first.write(source_memory.to_view(), remote_vram)
        first.write(first.register_memory(host_source).to_view(), remote_from_dram)
        first.write(first.register_memory(vram_to_dram_source).to_view(), remote_dram)
        first.read(first.register_memory(read_target).to_mutable_view(), remote_vram)
        expected = source.cpu()
        for target, offset in zip((*targets, host_target, read_target), (0, 20, 10, 0)):
            self.assertEqual(target.cpu(), expected + offset)


if __name__ == "__main__":
    run_tests()
