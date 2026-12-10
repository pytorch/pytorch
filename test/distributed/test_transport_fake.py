# Owner(s): ["oncall: distributed"]

import asyncio
import itertools
import threading
from datetime import timedelta
from typing import Any, cast
from unittest.mock import patch

from transport_test_utils import TransportTestMixin

import torch
from torch.distributed._transport import new_transport
from torch.distributed._transport.fake import (
    _transport as _fake,
    FakeMemory,
    FakeRemoteBuffer,
    FakeTransport,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestFakeTransport(TransportTestMixin, TestCase):
    hw_classification = HardwareClassification.GENERIC

    def make_transport_pair(self):
        first = FakeTransport()
        second = FakeTransport()
        first_url = first.bind()
        second_url = second.bind()
        first.connect(second_url)
        second.connect(first_url)
        return first, second

    def test_new_transport_entry_point(self):
        with new_transport("fake", "cpu") as transport:
            self.assertIsInstance(transport, FakeTransport)
            self.assertEqual(transport.device, torch.device("cpu"))
            self.assertTrue(transport.supported())

    def test_peer_id_validation_and_uniqueness(self):
        with self.assertRaisesRegex(ValueError, "peer_id"):
            FakeTransport(peer_id="")
        with FakeTransport(peer_id="unique-peer") as first:
            self.assertEqual(first.peer_id, "unique-peer")
            with self.assertRaisesRegex(ValueError, "already in use"):
                FakeTransport(peer_id="unique-peer")
        # Reusable after close.
        with FakeTransport(peer_id="unique-peer") as second:
            self.assertEqual(second.peer_id, "unique-peer")
        # Generated IDs skip explicit peer_ids already in use.
        with patch.object(_fake, "_next_id", itertools.count(0)):
            with FakeTransport(peer_id="fake-0"):
                with FakeTransport() as generated:
                    self.assertEqual(generated.peer_id, "fake-1")

    def test_connect_validation(self):
        with FakeTransport() as first:
            with self.assertRaisesRegex(TypeError, "bytes"):
                first.connect(cast(Any, "fake://peer"))
            for bad_url in (b"", b"not-fake", b"fake://", b"\xff"):
                with self.assertRaisesRegex(ValueError, "malformed"):
                    first.connect(bad_url)
            with self.assertRaisesRegex(ValueError, "unknown"):
                first.connect(b"fake://missing-peer")
            self.assertFalse(first.connected())

    def test_register_and_unregister_lifecycle(self):
        first, second = self.make_transport_pair()
        try:
            with self.assertRaisesRegex(TypeError, "torch.Tensor"):
                first.register_memory(cast(Any, b"bytes"))
            with self.assertRaisesRegex(ValueError, "contiguous"):
                first.register_memory(torch.zeros(4, 4).t())
            with self.assertRaisesRegex(ValueError, "empty"):
                first.register_memory(torch.empty(0))

            src = torch.arange(16, dtype=torch.int32)
            dst = torch.zeros_like(src)
            src_mem = first.register_memory(src)
            dst_mem = second.register_memory(dst)
            self.assertIsInstance(src_mem, FakeMemory)
            remote = dst_mem.to_remote_buffer()
            self.assertIsInstance(remote, FakeRemoteBuffer)

            with self.assertRaisesRegex(ValueError, "does not belong"):
                first.unregister_memory(dst_mem)

            second.unregister_memory(dst_mem)
            # Idempotent while open.
            second.unregister_memory(dst_mem)
            with self.assertRaisesRegex(RuntimeError, "unregistered"):
                dst_mem.to_view()
            with self.assertRaisesRegex(RuntimeError, "not registered"):
                first.write(src_mem.to_view(), remote)
        finally:
            first.close()
            second.close()

    def test_non_zero_storage_offset_and_scalar(self):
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

    def test_close_drains_active_transfer(self):
        first, second = self.make_transport_pair()
        try:
            src = torch.arange(16, dtype=torch.uint8)
            dst = torch.zeros_like(src)
            src_mem = first.register_memory(src)
            dst_mem = second.register_memory(dst)
            remote = dst_mem.to_remote_buffer()

            started = threading.Event()
            release = threading.Event()
            orig_remote_slice = second._remote_slice

            def slow_remote_slice(buf, *args, **kwargs):
                if first._active_ops > 0:
                    started.set()
                    release.wait(timeout=5)
                return orig_remote_slice(buf, *args, **kwargs)

            writer_errors: list[BaseException] = []

            def do_write():
                try:
                    first.write(src_mem.to_view(), remote)
                except BaseException as exc:
                    writer_errors.append(exc)

            with patch.object(second, "_remote_slice", side_effect=slow_remote_slice):
                writer = threading.Thread(target=do_write)
                writer.start()
                self.assertTrue(started.wait(timeout=5))
                with self.assertRaisesRegex(TimeoutError, "pending"):
                    first.close(timeout=0.01)
                release.set()
                writer.join(5)
            self.assertFalse(writer.is_alive())
            self.assertEqual(writer_errors, [])
            self.assertEqual(dst, src)
            first.close()
        finally:
            first.close()
            second.close()

    def test_close_async_does_not_block_event_loop(self):
        first, second = self.make_transport_pair()
        try:
            src = torch.arange(16, dtype=torch.uint8)
            dst = torch.zeros_like(src)
            src_mem = first.register_memory(src)
            dst_mem = second.register_memory(dst)
            remote = dst_mem.to_remote_buffer()

            started = threading.Event()
            release = threading.Event()
            released_by_loop = False
            orig_remote_slice = second._remote_slice

            def slow_remote_slice(buf, *args, **kwargs):
                if first._active_ops > 0:
                    started.set()
                    if not release.wait(timeout=5):
                        raise TimeoutError("release callback did not run")
                return orig_remote_slice(buf, *args, **kwargs)

            def release_from_loop():
                nonlocal released_by_loop
                released_by_loop = True
                release.set()

            writer_errors: list[BaseException] = []

            def do_write():
                try:
                    first.write(src_mem.to_view(), remote)
                except BaseException as exc:
                    writer_errors.append(exc)

            async def run():
                loop = asyncio.get_running_loop()
                writer = threading.Thread(target=do_write)
                writer.start()
                self.assertTrue(started.wait(timeout=5))
                loop.call_later(0.02, release_from_loop)
                await first.close_async(timeout=5)
                writer.join(5)
                self.assertFalse(writer.is_alive())

            with patch.object(second, "_remote_slice", side_effect=slow_remote_slice):
                asyncio.run(run())
            self.assertTrue(released_by_loop)
            self.assertEqual(writer_errors, [])
            self.assertEqual(dst, src)
        finally:
            first.close()
            second.close()

    def test_async_op_timeout_and_unregister_guard(self):
        first, second = self.make_transport_pair()
        try:
            src = torch.arange(16, dtype=torch.uint8)
            dst = torch.zeros_like(src)
            src_mem = first.register_memory(src)
            dst_mem = second.register_memory(dst)
            remote = dst_mem.to_remote_buffer()

            started = threading.Event()
            release = threading.Event()
            orig_remote_slice = second._remote_slice

            def slow_remote_slice(buf, *args, **kwargs):
                if first._active_ops > 0:
                    started.set()
                    release.wait(timeout=5)
                return orig_remote_slice(buf, *args, **kwargs)

            with patch.object(second, "_remote_slice", side_effect=slow_remote_slice):
                work = first.write(
                    src_mem.to_view(), remote, async_op=True, timeout=0.01
                )
                self.assertTrue(started.wait(timeout=5))
                with self.assertRaisesRegex(RuntimeError, "pending"):
                    first.unregister_memory(src_mem)
                with self.assertRaisesRegex(TimeoutError, "timed out"):
                    work.wait()
                release.set()
                self.assertTrue(work.wait(timedelta(seconds=5)))
            self.assertEqual(dst, src)
            first.unregister_memory(src_mem)
        finally:
            first.close()
            second.close()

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
