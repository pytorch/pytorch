# Owner(s): ["oncall: distributed"]

import asyncio
import gc
import multiprocessing
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transport_test_utils import rdma_device

import torch
from torch.distributed._transport.nixl import NIXLTransport
from torch.distributed._transport.nixl._memory import NIXLRemoteBuffer
from torch.testing._internal.common_utils import run_tests, TestCase


_accelerator = torch.accelerator.current_accelerator()
_DEVICE = _accelerator.type if _accelerator is not None else "cuda"


def _worker(rank, pipe, capture=False):
    if device := rdma_device(rank):
        os.environ["UCX_NET_DEVICES"] = f"{device}:1"
    torch.accelerator.set_device_index(rank)
    transport = NIXLTransport()
    stream = torch.Stream()
    source = torch.empty(1024, device=_DEVICE)
    destination = torch.zeros(1024, device=_DEVICE)
    producer = torch.full((1024,), rank + 1.0, device=_DEVICE)
    consumer = torch.zeros_like(producer)
    # Prewarm kernels and memory copies before queuing host callbacks.
    source.copy_(producer)
    consumer.copy_(destination)
    torch.accelerator.synchronize()
    source.zero_()
    local_source = transport.register_memory(source)
    local_destination = transport.register_memory(destination)
    pipe.send_bytes(transport.bind())
    transport.connect(pipe.recv_bytes())
    for memory in (local_source, local_destination):
        pipe.send_bytes(memory.to_remote_buffer().serialize())
    remote_source = NIXLRemoteBuffer.deserialize(pipe.recv_bytes())
    remote_destination = NIXLRemoteBuffer.deserialize(pipe.recv_bytes())
    if capture:
        # Initialize native UCX CUDA resources outside graph execution.
        with stream:
            transport.write_stream(local_source.to_view(), remote_destination)
        stream.synchronize()
        pipe.send_bytes(b"warm")
        if pipe.recv_bytes() != b"warm":
            raise AssertionError("warmup rendezvous")
        with stream:
            transport.read_stream(local_destination.to_mutable_view(), remote_source)
        stream.synchronize()
        write_graph, read_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(write_graph, stream=stream):
            source.copy_(producer, non_blocking=True)
            transport.write_stream(local_source.to_view(), remote_destination)
        with torch.cuda.graph(read_graph, stream=stream):
            transport.read_stream(local_destination.to_mutable_view(), remote_source)
            consumer.copy_(destination, non_blocking=True)
        torch.testing.assert_close(source, torch.zeros_like(source))
        torch.testing.assert_close(destination, torch.zeros_like(destination))
        pipe.send_bytes(b"captured")
        if not (pipe.recv_bytes() == b"captured"):
            raise AssertionError("unexpected capture result or peer message")
        try:
            transport.unregister_memory(local_source)
        except RuntimeError:
            pass
        else:
            raise AssertionError("graph registration was unregistered")
        for iteration in range(3):
            producer.fill_(rank + 1.0 + 10 * iteration)
            # Replay on the default stream, not the original capture stream.
            write_graph.replay()
            torch.accelerator.synchronize()
            pipe.send_bytes(b"written")
            if not (pipe.recv_bytes() == b"written"):
                raise AssertionError("unexpected capture result or peer message")
            read_graph.replay()
            torch.accelerator.synchronize()
            torch.testing.assert_close(
                consumer, torch.full_like(consumer, 2 - rank + 10 * iteration)
            )
            # Eager completion/reaping and GC must not free graph callbacks.
            transport.read_stream(local_destination.to_mutable_view(), remote_source)
            torch.accelerator.synchronize()
            gc.collect()
            pipe.send_bytes(b"iteration")
            if not (pipe.recv_bytes() == b"iteration"):
                raise AssertionError("unexpected capture result or peer message")
    else:
        with stream:
            source.copy_(producer, non_blocking=True)
            transport.write_stream(local_source.to_view(), remote_destination)
        stream.synchronize()
        # Local write completion does not imply peer write completion.
        pipe.send_bytes(b"written")
        if pipe.recv_bytes() != b"written":
            raise RuntimeError("unexpected control message")
        torch.testing.assert_close(destination, torch.full_like(destination, 2 - rank))
        # An explicit stream overrides the current stream.
        transport.read_stream(
            local_destination.to_mutable_view(), remote_source, stream=stream
        )
        with stream:
            consumer.copy_(destination, non_blocking=True)
        stream.synchronize()  # Verify results only; no synchronization in enqueue.
        torch.testing.assert_close(consumer, torch.full_like(consumer, 2 - rank))
    if not capture:
        asyncio.run(
            transport.read_async(local_destination.to_mutable_view(), remote_source)
        )
        torch.testing.assert_close(destination, torch.full_like(destination, 2 - rank))
    # Stop peer accesses before closing local registrations.
    pipe.send_bytes(b"finished")
    pipe.recv_bytes()
    orderings = list(transport._cuda_streams.values())
    transport.close()
    if any(o._retained for o in orderings):
        raise AssertionError("graph resources retained after close")


def _callback_worker(fail, capture, failure_reached):
    torch.accelerator.set_device_index(0)
    transport = NIXLTransport()
    tensor = torch.zeros(8, device=_DEVICE)
    memory = transport.register_memory(tensor)
    remote = memory.to_remote_buffer()
    transport._peers.add(remote.agent_name)
    stream = torch.Stream()
    if not fail:
        native_work = SimpleNamespace(wait=lambda: True)
        with (
            patch.object(transport, "_submit", return_value=native_work),
            patch.object(
                transport,
                "_cuda_stream",
                side_effect=AssertionError("ordinary API used stream ordering"),
            ),
        ):
            if transport.write(memory.to_view(), remote) != 0:
                raise AssertionError("ordinary synchronous write changed")
            if (
                transport.read(memory.to_mutable_view(), remote, async_op=True)
                is not native_work
            ):
                raise AssertionError("ordinary asynchronous read changed")
    entered, release = threading.Event(), threading.Event()
    active = 0

    async def transfer(*args, **kwargs):
        nonlocal active
        active += 1
        if active > 1:
            raise AssertionError("transfer started before prior stream work")
        entered.set()
        if fail:
            failure_reached.set()
            raise RuntimeError("injected callback failure")
        if not await asyncio.to_thread(release.wait, 5):
            raise TimeoutError("enqueue blocked the submitting thread")
        active -= 1

    with (
        patch.object(transport, "_transfer_async", side_effect=transfer),
        stream,
    ):
        if capture:
            transport._cuda_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                transport.write_stream(memory.to_view(), remote)
            graph.replay()
        else:
            # Earlier device work: events recorded after the transfers must
            # still wait for them, not only for this kernel.
            tensor.fill_(1)
            # The second transfer must wait for the first on the stream.
            transport.write_stream(memory.to_view(), remote)
            transport.write_stream(memory.to_view(), remote)
        done = torch.Event()
        done.record()
        if fail:
            torch.accelerator.synchronize()
            return  # The parent expects the fatal handler to exit with status 1.
        if not entered.wait(5) or done.query():
            raise AssertionError("expected pending callback after enqueue returned")
        try:
            transport.unregister_memory(memory)
        except RuntimeError:
            pass
        else:
            raise AssertionError("queued device memory was unregistered")
        release.set()
        transport.close()
        if not done.query():
            raise AssertionError("missing callback completion")
    transport.close()


def _empty_cache_worker():
    torch.accelerator.set_device_index(0)
    device = getattr(torch, _DEVICE)
    transport = NIXLTransport()
    memory = transport.register_memory(torch.zeros(8, device=_DEVICE))
    remote = memory.to_remote_buffer()
    transport._peers.add(remote.agent_name)

    async def transfer(*args, **kwargs):
        await asyncio.sleep(0.2)

    pool = device.MemPool()
    with device.use_mem_pool(pool):
        block = torch.empty(1 << 20, device=_DEVICE)
    del block  # A cached block, so deleting the pool empties its cache.
    stream = torch.Stream()
    with patch.object(transport, "_transfer_async", side_effect=transfer), stream:
        # Each waits for the pending transfer, whose host function needs the GIL.
        transport.write_stream(memory.to_view(), remote)
        torch.accelerator.empty_cache()
        transport.write_stream(memory.to_view(), remote)
        device.empty_cache()
        transport.write_stream(memory.to_view(), remote)
        del pool
        stream.synchronize()
    transport.close()


@unittest.skipUnless(
    os.getenv("TORCH_TEST_CUDA_TRANSPORT") == "1"
    and torch.accelerator.device_count() >= 2,
    "requires TORCH_TEST_CUDA_TRANSPORT=1 and two GPUs or XPUs",
)
class TestStreamTransport(TestCase):
    def test_enqueue_returns_before_completion(self):
        self._check_callback_worker(False, 0)

    def test_callback_failure_terminates_process(self):
        self._check_callback_worker(True, 1)

    @unittest.skipIf(_DEVICE != "cuda", "graph capture is CUDA-only")
    def test_graph_callback_failure_terminates_process(self):
        self._check_callback_worker(True, 1, capture=True)

    def test_empty_cache_with_pending_transfer(self):
        process = multiprocessing.get_context("spawn").Process(
            target=_empty_cache_worker
        )
        process.start()
        try:
            process.join(30)
            self.assertEqual(process.exitcode, 0, "empty_cache hung or failed")
        finally:
            if process.is_alive():
                process.kill()
            process.join()

    def _check_callback_worker(self, fail, exitcode, capture=False):
        ctx = multiprocessing.get_context("spawn")
        failure_reached = ctx.Event()
        process = ctx.Process(
            target=_callback_worker, args=(fail, capture, failure_reached)
        )
        process.start()
        try:
            process.join(30)
            self.assertEqual(process.exitcode, exitcode)
            if fail:
                self.assertTrue(
                    failure_reached.is_set(), "injected failure was not reached"
                )
        finally:
            if process.is_alive():
                process.kill()
            process.join()

    @unittest.skipIf(_DEVICE != "xpu", "XPU only")
    def test_xpu_graph_capture_is_rejected(self):
        transport = NIXLTransport()
        self.addCleanup(transport.close)
        memory = transport.register_memory(torch.zeros(8, device="xpu"))
        remote = memory.to_remote_buffer()
        transport._peers.add(remote.agent_name)
        with self.assertRaisesRegex(RuntimeError, "cannot be captured"):
            with torch.Stream(), torch.accelerator.Graph():
                transport.write_stream(memory.to_view(), remote)

    def test_native_stream_write_and_read(self):
        self._check_native(False)

    @unittest.skipIf(_DEVICE != "cuda", "graph capture is CUDA-only")
    def test_native_cuda_graph_replay(self):
        self._check_native(True)

    def _check_native(self, capture):
        ctx = multiprocessing.get_context("spawn")
        pipes = ctx.Pipe()
        processes = [
            ctx.Process(target=_worker, args=(rank, pipes[rank], capture))
            for rank in range(2)
        ]
        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(40)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.kill()
                process.join()


class TestStreamOrderingConcurrency(TestCase):
    def _make_transport(self):
        from torch.distributed._transport._api import Transport

        class _StubTransport(Transport):
            @staticmethod
            def supported() -> bool:
                return True

            def bind(self, *, timeout=None):
                return b""

            def connect(self, remote_url, *, timeout=None):
                return ""

            def register_memory(self, tensor, *, timeout=None):
                raise NotImplementedError

            def unregister_memory(self, memory, *, timeout=None):
                raise NotImplementedError

            def write(
                self,
                local_buffer,
                remote_buffer,
                *,
                async_op=False,
                timeout=None,
                notification=None,
            ):
                return 0

            def read(
                self,
                local_buffer,
                remote_buffer,
                *,
                async_op=False,
                timeout=None,
                notification=None,
            ):
                return 0

            def close(self, *, timeout=None):
                self._close_cuda_streams()

        return _StubTransport()

    @staticmethod
    def _make_stream(stream_id, device_type="cuda", device_index=0):
        return SimpleNamespace(
            device_type=1 if device_type == "cuda" else 2,
            device_index=device_index,
            stream_id=stream_id,
            device=SimpleNamespace(type=device_type, index=device_index),
        )

    def test_concurrent_first_use_creates_single_ordering(self):
        transport = self._make_transport()
        stream = self._make_stream(1)
        barrier = threading.Barrier(4)
        created = []
        created_lock = threading.Lock()
        results = []
        errors = []

        class _FakeOrdering:
            def __init__(self, _stream):
                with created_lock:
                    created.append(self)
                self.closed = False

            def retained_transfers(self):
                return []

            def close(self):
                self.closed = True

        def worker():
            try:
                barrier.wait(timeout=5)
                results.append(transport._cuda_stream(stream))
            except BaseException as exc:
                errors.append(exc)

        with patch(
            "torch.distributed._transport._cuda_stream._CudaStreamOrdering",
            _FakeOrdering,
        ):
            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)

        self.assertEqual(errors, [])
        self.assertEqual(len(created), 1)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r is created[0] for r in results))
        transport.close()
        self.assertTrue(created[0].closed)

    def test_cuda_stream_transfers_snapshots_under_lock(self):
        transport = self._make_transport()
        entered_retained = threading.Event()
        release_retained = threading.Event()
        inserted = threading.Event()
        errors = []
        transfers = []

        class _FakeOrdering:
            def __init__(self, stream):
                self.stream_id = stream.stream_id
                self.closed = False

            def retained_transfers(self):
                if self.stream_id == 1:
                    entered_retained.set()
                    release_retained.wait(timeout=5)
                return [f"t{self.stream_id}"]

            def close(self):
                self.closed = True

        with patch(
            "torch.distributed._transport._cuda_stream._CudaStreamOrdering",
            _FakeOrdering,
        ):
            transport._cuda_stream(self._make_stream(1))

            def reader():
                try:
                    transfers.extend(transport._cuda_stream_transfers())
                except BaseException as exc:
                    errors.append(exc)

            def writer():
                try:
                    entered_retained.wait(timeout=5)
                    transport._cuda_stream(self._make_stream(2))
                    inserted.set()
                    release_retained.set()
                except BaseException as exc:
                    errors.append(exc)

            rt = threading.Thread(target=reader)
            wt = threading.Thread(target=writer)
            rt.start()
            wt.start()
            rt.join(timeout=5)
            wt.join(timeout=5)

        self.assertEqual(errors, [])
        self.assertTrue(inserted.is_set())
        self.assertEqual(transfers, ["t1"])
        transport.close()

    def test_close_rejects_new_streams_while_closing(self):
        transport = self._make_transport()
        entered_close = threading.Event()
        release_close = threading.Event()
        writer_errors = []
        closer_errors = []
        created = []

        class _FakeOrdering:
            def __init__(self, stream):
                self.stream_id = stream.stream_id
                self.closed = False
                created.append(self)

            def retained_transfers(self):
                return []

            def close(self):
                if self.stream_id == 1:
                    entered_close.set()
                    release_close.wait(timeout=5)
                self.closed = True

        with patch(
            "torch.distributed._transport._cuda_stream._CudaStreamOrdering",
            _FakeOrdering,
        ):
            first = transport._cuda_stream(self._make_stream(1))

            def closer():
                try:
                    transport._close_cuda_streams()
                except BaseException as exc:
                    closer_errors.append(exc)

            def writer():
                try:
                    entered_close.wait(timeout=5)
                    transport._cuda_stream(self._make_stream(2))
                except BaseException as exc:
                    writer_errors.append(exc)
                finally:
                    release_close.set()

            ct = threading.Thread(target=closer)
            wt = threading.Thread(target=writer)
            ct.start()
            wt.start()
            ct.join(timeout=5)
            wt.join(timeout=5)

        self.assertEqual(closer_errors, [])
        self.assertEqual(len(writer_errors), 1)
        self.assertIsInstance(writer_errors[0], RuntimeError)
        self.assertIn("closed", str(writer_errors[0]))
        self.assertEqual(created, [first])
        self.assertTrue(first.closed)
        self.assertFalse(transport._cuda_streams)

    def test_close_retains_streams_until_all_orderings_close(self):
        transport = self._make_transport()
        fail_first = True
        created = []

        class _FakeOrdering:
            def __init__(self, stream):
                self.stream_id = stream.stream_id
                self.closed = False
                created.append(self)

            def retained_transfers(self):
                return []

            def close(self):
                nonlocal fail_first
                if self.closed:
                    return
                if self.stream_id == 1 and fail_first:
                    fail_first = False
                    raise RuntimeError("transient close error")
                self.closed = True

        with patch(
            "torch.distributed._transport._cuda_stream._CudaStreamOrdering",
            _FakeOrdering,
        ):
            first = transport._cuda_stream(self._make_stream(1))
            second = transport._cuda_stream(self._make_stream(2))
            with self.assertRaisesRegex(RuntimeError, "transient close error"):
                transport._close_cuda_streams()
            self.assertEqual(len(transport._cuda_streams), 2)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                transport._cuda_stream(self._make_stream(3))
            transport._close_cuda_streams()

        self.assertTrue(first.closed)
        self.assertTrue(second.closed)
        self.assertFalse(transport._cuda_streams)
        self.assertEqual(created, [first, second])


if __name__ == "__main__":
    run_tests()
