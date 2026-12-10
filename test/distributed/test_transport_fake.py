# Owner(s): ["oncall: distributed"]

import asyncio
import threading
from unittest.mock import patch

from transport_test_utils import TransportTestMixin

import torch
from torch.distributed._transport import available_transports, new_transport
from torch.distributed._transport.fake import FakeTransport
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestFakeTransport(TransportTestMixin, TestCase):
    hw_classification = HardwareClassification.GENERIC

    def make_transport_pair(self):
        first = new_transport("fake")
        second = new_transport("fake")
        first.connect(second.bind())
        second.connect(first.bind())
        return first, second

    def test_registry_and_peer_id(self):
        self.assertIn("fake", available_transports())
        with FakeTransport(peer_id="rank-0") as first:
            self.assertEqual(first.peer_id, "rank-0")
            self.assertEqual(first.bind(), b"fake://rank-0")
            with self.assertRaisesRegex(ValueError, "already in use"):
                FakeTransport(peer_id="rank-0")
            with FakeTransport() as second:
                self.assertEqual(second.connect(first.bind()), 0)
                self.assertTrue(second.connected())
        # Peer ID can be reused after close.
        with FakeTransport(peer_id="rank-0") as reused:
            self.assertEqual(reused.peer_id, "rank-0")

    def test_connect_and_register_validation(self):
        with FakeTransport() as transport:
            with self.assertRaisesRegex(TypeError, "must be bytes"):
                transport.connect("fake://peer")  # type: ignore[arg-type]
            with self.assertRaisesRegex(ValueError, "malformed"):
                transport.connect(b"other://peer")
            with self.assertRaisesRegex(ValueError, "malformed"):
                transport.connect(b"fake://")
            with self.assertRaisesRegex(ValueError, "unknown"):
                transport.connect(b"fake://nonexistent")
            with self.assertRaisesRegex(ValueError, "contiguous"):
                transport.register_memory(torch.zeros(4, 4).t())
            with self.assertRaisesRegex(ValueError, "empty"):
                transport.register_memory(torch.empty(0, dtype=torch.float32))

    def test_unconnected_and_closed_peer_errors(self):
        with FakeTransport() as first, FakeTransport() as second:
            mem = first.register_memory(torch.arange(8, dtype=torch.uint8))
            remote = second.register_memory(
                torch.zeros(8, dtype=torch.uint8)
            ).to_remote_buffer()
            with self.assertRaisesRegex(ValueError, "not connected"):
                first.write(mem.to_view(), remote)
            first.connect(second.bind())
            second.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                first.write(mem.to_view(), remote)
            work = first.write(mem.to_view(), remote, async_op=True)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                work.wait()

    def test_storage_offset_and_scalar_tensors(self):
        first, second = self.make_transport_pair()
        try:
            base = torch.arange(16, dtype=torch.float32)
            src = base[4:12]
            dst = torch.zeros_like(src)
            src_mem = first.register_memory(src)
            dst_mem = second.register_memory(dst)
            first.write(src_mem.to_view(), dst_mem.to_remote_buffer())
            self.assertEqual(dst, src)

            scalar_src = torch.tensor(42.5, dtype=torch.float32)
            scalar_dst = torch.tensor(0.0, dtype=torch.float32)
            s_mem = first.register_memory(scalar_src)
            d_mem = second.register_memory(scalar_dst)
            second.read(d_mem.to_mutable_view(), s_mem.to_remote_buffer())
            self.assertEqual(scalar_dst, scalar_src)
        finally:
            first.close()
            second.close()

    def test_notifications_disabled(self):
        with FakeTransport(max_notification_size=0) as transport:
            self.assertEqual(transport.max_notification_size(), 0)
            with self.assertRaisesRegex(NotImplementedError, "notifications"):
                transport.wait_notifications(timeout=0)
            with self.assertRaisesRegex(NotImplementedError, "notifications"):
                transport.send_notification("peer", b"x")

    def test_close_wakes_notification_waiter_and_async_close(self):
        transport = FakeTransport()
        self.addCleanup(transport.close)
        waiting = threading.Event()
        orig_wait = transport._notify_cv.wait

        def signaled_wait(timeout=None):
            waiting.set()
            return orig_wait(timeout)

        errors: list[BaseException] = []

        def wait():
            try:
                transport.wait_notifications(timeout=30)
            except BaseException as exc:
                errors.append(exc)

        with patch.object(transport._notify_cv, "wait", side_effect=signaled_wait):
            thread = threading.Thread(target=wait)
            thread.start()
            self.assertTrue(waiting.wait(timeout=5))
            asyncio.run(transport.close_async())
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)
        # Idempotent close.
        transport.close()

    def test_stream_transfers_unsupported(self):
        first, second = self.make_transport_pair()
        try:
            src_mem = first.register_memory(torch.zeros(16, dtype=torch.uint8))
            dst_mem = second.register_memory(torch.zeros(16, dtype=torch.uint8))
            remote = dst_mem.to_remote_buffer()
            with self.assertRaisesRegex(NotImplementedError, "stream transfers"):
                first.write_stream(src_mem.to_view(), remote)
            with self.assertRaisesRegex(NotImplementedError, "stream transfers"):
                first.read_stream(src_mem.to_mutable_view(), remote)
        finally:
            first.close()
            second.close()


class TestFakeTransportDeviceType(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_write_and_read_on_device(self, device):
        with FakeTransport() as first, FakeTransport() as second:
            first.connect(second.bind())
            second.connect(first.bind())
            src = torch.arange(16, dtype=torch.float32, device=device)
            dst = torch.zeros_like(src)
            src_mem = first.register_memory(src)
            dst_mem = second.register_memory(dst)
            first.write(src_mem.to_view(), dst_mem.to_remote_buffer())
            self.assertEqual(dst, src)

            read_dst = torch.zeros_like(src)
            read_mem = first.register_memory(read_dst)
            first.read(read_mem.to_mutable_view(), dst_mem.to_remote_buffer())
            self.assertEqual(read_dst, src)


instantiate_device_type_tests(TestFakeTransportDeviceType, globals())


if __name__ == "__main__":
    run_tests()
