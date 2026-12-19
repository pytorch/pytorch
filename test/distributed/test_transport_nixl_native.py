# Owner(s): ["oncall: distributed"]

import asyncio
import multiprocessing
import os
import tempfile
import unittest

from transport_test_utils import rdma_device

import torch
import torch.distributed as dist
from torch.distributed._transport import new_transport, wait_all
from torch.distributed._transport.nixl import NIXLRemoteBuffer, NIXLTransport
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


def _receive(connection, timeout=10):
    if not connection.poll(timeout):
        raise TimeoutError("peer did not send control-plane metadata")
    return connection.recv_bytes()


def _native_worker(rank, connection):
    with new_transport("nixl", "cpu", timeout=5) as transport:
        connection.send_bytes(transport.bind())
        transport.connect(_receive(connection))
        source = torch.arange(1024, dtype=torch.float32) + rank
        target = torch.zeros_like(source)
        other_target = torch.zeros_like(source)
        source_memory = transport.register_memory(source)
        target_memory = transport.register_memory(target)
        other_memory = transport.register_memory(other_target)
        for memory in (source_memory, target_memory, other_memory):
            connection.send_bytes(memory.to_remote_buffer().serialize())
        remote_source, remote_target, remote_other = (
            NIXLRemoteBuffer.deserialize(_receive(connection)) for _ in range(3)
        )
        work = transport.write(source_memory.to_view(), remote_target, async_op=True)
        other_work = transport.write(
            source_memory.to_view(), remote_other, async_op=True
        )
        asyncio.run(wait_all([work, other_work], timeout=5))
        connection.send_bytes(b"written")
        if _receive(connection) != b"written":
            raise AssertionError("unexpected control-plane message")
        torch.testing.assert_close(
            target, torch.arange(1024, dtype=torch.float32) + 1 - rank
        )
        torch.testing.assert_close(other_target, target)
        asyncio.run(
            transport.read_async(
                target_memory.to_mutable_view(), remote_source, timeout=5
            )
        )
        torch.testing.assert_close(
            target, torch.arange(1024, dtype=torch.float32) + 1 - rank
        )
        part = NIXLRemoteBuffer.deserialize(remote_source.slice(400, 800).serialize())
        transport.read(other_memory.to_mutable_view(0, 800), part)
        torch.testing.assert_close(other_target[:200], target[100:300])
        connection.send_bytes(b"finished")
        if _receive(connection) != b"finished":
            raise AssertionError("unexpected control-plane message")
        for memory in (source_memory, target_memory, other_memory):
            transport.unregister_memory(memory)
        old_registrations = (source_memory._registration, target_memory._registration)
        source.add_(10)
        target.zero_()
        source_memory = transport.register_memory(source)
        target_memory = transport.register_memory(target)
        if any(
            memory._registration is old
            for memory, old in zip((source_memory, target_memory), old_registrations)
        ):
            raise AssertionError("unregistered allocation was reused")
        connection.send_bytes(target_memory.to_remote_buffer().serialize())
        remote_target = NIXLRemoteBuffer.deserialize(_receive(connection))
        transport.write(source_memory.to_view(), remote_target)
        connection.send_bytes(b"rewritten")
        if _receive(connection) != b"rewritten":
            raise AssertionError("unexpected control-plane message")
        torch.testing.assert_close(
            target, torch.arange(1024, dtype=torch.float32) + 11 - rank
        )
        connection.send_bytes(b"checked")
        if _receive(connection) != b"checked":
            raise AssertionError("unexpected control-plane message")
        batch = transport.prepare_write_batch(
            [(source_memory.to_view(), remote_target)]
        )
        for step in range(1, 3):
            source.add_(1)
            if step == 1:
                transport.write_batch(batch)
            else:
                transport.write_batch(batch, async_op=True).wait()
            connection.send_bytes(b"replayed")
            if _receive(connection) != b"replayed":
                raise AssertionError("unexpected control-plane message")
            torch.testing.assert_close(
                target, torch.arange(1024, dtype=torch.float32) + 11 - rank + step
            )
            connection.send_bytes(b"checked")
            if _receive(connection) != b"checked":
                raise AssertionError("unexpected control-plane message")
        transport.unregister_memory(source_memory)
        transport.unregister_memory(target_memory)
        asyncio.run(transport.close_async(timeout=5))
    connection.close()


def _cuda_worker(rank, connection):
    # VRAM to VRAM, DRAM to VRAM and VRAM to DRAM between processes.
    device = torch.device("cuda", rank % torch.cuda.device_count())
    torch.cuda.set_device(device)
    # Distinct offsets per direction catch swapped sources or destinations.
    expected = torch.arange(1 << 20, dtype=torch.int32) + 1 - rank
    with new_transport("nixl", timeout=10) as transport:
        connection.send_bytes(transport.bind())
        transport.connect(_receive(connection, timeout=30))
        source = torch.arange(1 << 20, dtype=torch.int32, device=device) + rank
        vram_to_dram_source = source + 10
        host_source = source.cpu() + 20
        targets = [torch.zeros_like(source) for _ in range(3)]
        host_target = torch.zeros_like(host_source)
        torch.cuda.synchronize(device)
        source_memory = transport.register_memory(source)
        host_view = transport.register_memory(host_source).to_view()
        target_memories = [transport.register_memory(t) for t in targets]
        host_memory = transport.register_memory(host_target)
        source_view = source_memory.to_view()
        dram_source_view = transport.register_memory(vram_to_dram_source).to_view()
        for memory in (source_memory, *target_memories[:2], host_memory):
            connection.send_bytes(memory.to_remote_buffer().serialize())
        remote_source, remote_vram, remote_from_dram, remote_dram = (
            NIXLRemoteBuffer.deserialize(_receive(connection, timeout=30))
            for _ in range(4)
        )
        works = [
            transport.write(source_view, remote_vram, async_op=True),
            transport.write(host_view, remote_from_dram, async_op=True),
            transport.write(dram_source_view, remote_dram, async_op=True),
        ]
        asyncio.run(wait_all(works, timeout=10))
        transport.read(target_memories[2].to_mutable_view(), remote_source)
        connection.send_bytes(b"written")
        if _receive(connection, timeout=30) != b"written":
            raise AssertionError("unexpected control-plane message")
        for target, offset in zip(targets, (0, 20, 0)):
            torch.testing.assert_close(target.cpu(), expected + offset)
        torch.testing.assert_close(host_target, expected + 10)
        connection.send_bytes(b"finished")
        if _receive(connection, timeout=30) != b"finished":
            raise AssertionError("unexpected control-plane message")
        asyncio.run(transport.close_async(timeout=10))
    connection.close()


def _mixed_batch_worker(rank, connection):
    device = torch.device("cuda", rank % torch.cuda.device_count())
    torch.cuda.set_device(device)
    with new_transport("nixl", timeout=10) as transport:
        tensors = [
            torch.tensor(
                [2 * i + 1, 2 * i + 2, 0, 0] if rank else [0] * 4,
                dtype=torch.uint8,
                device=target,
            )
            for i, target in enumerate(("cpu", device))
        ]
        memories = [transport.register_memory(t) for t in tensors]
        torch.cuda.synchronize(device)

        def check_buffers(expected):
            for tensor, values in zip(tensors, expected):
                torch.testing.assert_close(
                    tensor.cpu(), torch.tensor(values, dtype=torch.uint8)
                )

        if rank == 1:
            connection.send_bytes(transport.bind())
            for memory in memories:
                connection.send_bytes(memory.to_remote_buffer().serialize())
            if _receive(connection, timeout=30) != b"done":
                raise AssertionError("unexpected control-plane message")
            check_buffers([[1, 2, 1, 2], [3, 4, 3, 4]])
            connection.send_bytes(b"checked")
        else:
            transport.connect(_receive(connection, timeout=30))
            remotes = [
                NIXLRemoteBuffer.deserialize(_receive(connection, timeout=30))
                for _ in memories
            ]
            reads, writes = [], []
            for i, memory in enumerate(memories):
                for j, remote in enumerate(remotes):
                    # Read one byte from each peer memory type, then write it back
                    # into a disjoint slot on the peer.
                    view = memory.to_mutable_view(j, 1)
                    reads.append((view, remote[i : i + 1]))
                    writes.append((view, remote[2 + i : 3 + i]))
            asyncio.run(transport.read_batch_async(reads))
            check_buffers([[1, 3, 0, 0], [2, 4, 0, 0]])
            transport.write_batch(writes, async_op=True).wait()
            connection.send_bytes(b"done")
            if _receive(connection, timeout=30) != b"checked":
                raise AssertionError("unexpected control-plane message")
    connection.close()


def _multi_peer_worker(rank, connections):
    # Rank 0 reads from ranks 1 and 2 through one endpoint.
    with new_transport("nixl", "cpu", timeout=5) as transport:
        tensor = torch.arange(1024.0) + 1024 * rank
        memory = transport.register_memory(tensor)
        if rank == 0:
            urls = [_receive(connection) for connection in connections]
            for url in urls:
                transport.connect(url)
            remotes = [NIXLRemoteBuffer.deserialize(_receive(c)) for c in connections]
            extras = [NIXLRemoteBuffer.deserialize(_receive(c)) for c in connections]
            targets = [torch.zeros(1024) for _ in remotes]
            expected = [torch.arange(1024.0) + 1024 * peer for peer in (1, 2)]
            views = [transport.register_memory(t).to_mutable_view() for t in targets]
            for _ in range(2):
                works = [
                    transport.read(view, remote, async_op=True)
                    for view, remote in zip(views, remotes)
                ]
                for work in works:
                    work.wait()
                for target, values in zip(targets, expected):
                    torch.testing.assert_close(target, values)
                    target.zero_()
                # Reconnecting with the same bind() bytes is a no-op.
                transport.connect(urls[0])
            # One batch reads from both peers; each peer's request spans two
            # registrations, so NIXL must merge both partial metadata loads.
            half = targets[0].nbytes // 2
            pairs = []
            for view, remote, extra_remote in zip(views, remotes, extras):
                pairs += [(view[:half], remote[half:]), (view[half:], extra_remote)]
            transport.read_batch(pairs)
            for target, values in zip(targets, expected):
                want = torch.cat([values[512:], -values[:512]])
                torch.testing.assert_close(target, want)
            batch = transport.prepare_read_batch(pairs)
            for step in range(3):
                for target in targets:
                    target.zero_()
                if step == 0:
                    transport.read_batch(batch)
                elif step == 1:
                    transport.read_batch(batch, async_op=True).wait()
                else:
                    asyncio.run(transport.read_batch_async(batch))
                for target, values in zip(targets, expected):
                    want = torch.cat([values[512:], -values[:512]])
                    torch.testing.assert_close(target, want)
        else:
            connections[0].send_bytes(transport.bind())
            # Registered after bind(), so only its own partial metadata describes it.
            extra = transport.register_memory(-tensor[:512].clone())
            connections[0].send_bytes(memory.to_remote_buffer().serialize())
            connections[0].send_bytes(extra.to_remote_buffer().serialize())
        for connection in connections:
            connection.send_bytes(b"done")
            if _receive(connection) != b"done":
                raise AssertionError("unexpected control-plane message")
        transport.unregister_memory(memory)
        asyncio.run(transport.close_async(timeout=5))
    for connection in connections:
        connection.close()


def _passive_worker(rank, connection, operation):
    # Rank 1 only waits on the pipe; the progress thread must service rank 0's
    # one-sided transfer over TCP. TCP can't use the pinned RDMA device.
    os.environ.pop("UCX_NET_DEVICES", None)
    with new_transport(
        "nixl", "cpu", timeout=5, backend_options={"engine_config": "TLS=tcp"}
    ) as transport:
        expected = torch.arange(4096, dtype=torch.int64)
        source_rank = 0 if operation == "write" else 1
        tensor = expected.clone() if rank == source_rank else torch.zeros_like(expected)
        memory = transport.register_memory(tensor)
        if rank == 1:
            connection.send_bytes(transport.bind())
            connection.send_bytes(memory.to_remote_buffer().serialize())
            if _receive(connection) != b"done":
                raise AssertionError("unexpected control-plane message")
        else:
            transport.connect(_receive(connection))
            remote = NIXLRemoteBuffer.deserialize(_receive(connection))
            if operation == "write":
                transport.write(memory.to_view(), remote)
            else:
                transport.read(memory.to_mutable_view(), remote)
            connection.send_bytes(b"done")
        torch.testing.assert_close(tensor, expected)
    connection.close()


def _connect_rank_worker(rank, port):
    # Rank 0 connects to ranks 1 and 2 with connect_rank and reads from both.
    store = dist.TCPStore("127.0.0.1", port, is_master=False)
    with new_transport("nixl", "cpu", timeout=5) as transport:
        memory = transport.register_memory(torch.full((1024,), float(rank)))
        if rank == 0:
            for peer in (1, 2):
                transport.connect_rank(
                    peer, store=store, rank=0, tag="nixl", timeout=10
                )
            for peer in (1, 2):
                remote = NIXLRemoteBuffer.deserialize(store.get(f"remote/{peer}"))
                target = torch.zeros(1024)
                view = transport.register_memory(target).to_mutable_view()
                transport.read(view, remote)
                torch.testing.assert_close(target, torch.full_like(target, peer))
            store.set("done", "1")
        else:
            transport.connect_rank(0, store=store, rank=rank, tag="nixl", timeout=10)
            # pyrefly: ignore [bad-argument-type]
            store.set(f"remote/{rank}", memory.to_remote_buffer().serialize())
            store.wait(["done"])
        asyncio.run(transport.close_async(timeout=5))


def _next_notifications(transport):
    notifications = transport.wait_notifications(timeout=10)
    if not notifications:
        raise AssertionError("timed out waiting for a notification")
    return notifications


def _notification_worker(rank, connection):
    with new_transport("nixl", "cpu", timeout=10) as transport:
        connection.send_bytes(transport.bind())
        transport.connect(_receive(connection))
        data = torch.full((1 << 20,), rank + 1, dtype=torch.uint8)
        memory = transport.register_memory(data)
        connection.send_bytes(memory.to_remote_buffer().serialize())
        remote = NIXLRemoteBuffer.deserialize(_receive(connection))
        if rank == 0:
            # Never waited on before the reply: the transport sends it itself.
            work = transport.write(
                memory.to_view(), remote, async_op=True, notification=b"written"
            )
            if _next_notifications(transport) != [(remote.peer_id, b"read")]:
                raise AssertionError("unexpected notification")
            work.wait()
            connection.send_bytes(b"done")
        else:
            if _next_notifications(transport) != [(remote.peer_id, b"written")]:
                raise AssertionError("unexpected notification")
            torch.testing.assert_close(data, torch.ones_like(data))
            transport.send_notification(remote.peer_id, b"read").wait()
            _receive(connection)  # Stay open until the reply arrives.


def _run_worker(worker, *args):
    # Some NIXL 0.6-1.5 wheels segfault at exit on hosts with libefa, whose UCX modules
    # load a second libnl-route-3: https://github.com/ai-dynamo/nixl/issues/2428
    os.environ.setdefault("UCX_MODULES", "^efa,rdmacm")
    if device := rdma_device(args[0]):
        os.environ["UCX_NET_DEVICES"] = f"{device}:1"
    worker(*args)


@instantiate_parametrized_tests
@unittest.skipUnless(
    os.environ.get("TORCH_TEST_NIXL") == "1",
    "set TORCH_TEST_NIXL=1 with NIXL/UCX installed",
)
class TestNIXLNative(TestCase):
    def test_two_process_cpu_transfers(self):
        connections = multiprocessing.Pipe()
        self._spawn(
            _native_worker, [(connection,) for connection in connections], connections
        )

    @parametrize("operation", ["read", "write"])
    def test_passive_peer_tcp(self, operation):
        connections = multiprocessing.Pipe()
        self._spawn(
            _passive_worker,
            [(connection, operation) for connection in connections],
            connections,
        )

    def test_two_process_notifications(self):
        connections = multiprocessing.Pipe()
        self._spawn(
            _notification_worker,
            [(connection,) for connection in connections],
            connections,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_two_process_cuda_transfers(self):
        connections = multiprocessing.Pipe()
        self._spawn(
            _cuda_worker, [(connection,) for connection in connections], connections
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_two_process_mixed_device_batches(self):
        connections = multiprocessing.Pipe()
        self._spawn(
            _mixed_batch_worker,
            [(connection,) for connection in connections],
            connections,
        )

    def test_three_process_cpu_multi_peer(self):
        pipes = [multiprocessing.Pipe() for _ in range(2)]
        self._spawn(
            _multi_peer_worker,
            [([first for first, _ in pipes],), ([pipes[0][1]],), ([pipes[1][1]],)],
            [connection for pipe in pipes for connection in pipe],
        )

    def test_three_process_cpu_connect_rank(self):
        store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
        self._spawn(_connect_rank_worker, [(store.port,)] * 3, [])

    def _check_file_storage(self, plugin, device):
        with (
            tempfile.TemporaryDirectory() as directory,
            NIXLTransport(device, plugin=plugin, timeout=10) as transport,
        ):
            size = 1 << 20
            path = os.path.join(directory, "storage.bin")
            flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
            if plugin == "GDS":
                flags |= os.O_DIRECT
            fd = os.open(path, flags, 0o600)
            try:
                os.ftruncate(fd, size)
                storage = transport.register_storage("FILE", fd, size)
            finally:
                os.close(fd)
            source = torch.arange(size // 4, dtype=torch.int32, device=device)
            destination = torch.zeros_like(source)
            if TEST_CUDA:
                torch.cuda.synchronize()
            source_view = transport.register_memory(source).to_view()
            destination_view = transport.register_memory(destination).to_mutable_view()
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
            with open(path, "rb") as reader:
                reader.seek(half)
                self.assertEqual(reader.read(16), source[:4].cpu().numpy().tobytes())

            destination.zero_()
            transport.write_batch(
                [
                    (source_view.slice(0, half), storage_view.slice(0, half)),
                    (source_view.slice(half, half), storage_view.slice(half, half)),
                ]
            )
            transport.read_batch(
                [
                    (destination_view.slice(0, half), storage_view.slice(0, half)),
                    (
                        destination_view.slice(half, half),
                        storage_view.slice(half, half),
                    ),
                ]
            )
            self.assertEqual(destination, source)

            if TEST_CUDA:
                stream = torch.cuda.Stream()
                destination.zero_()
                stream.wait_stream(torch.cuda.current_stream())
                transport.write_stream(source_view, storage_view, stream=stream)
                transport.read_stream(destination_view, storage_view, stream=stream)
                stream.synchronize()
                self.assertEqual(destination, source)

            with self.assertRaisesRegex(ValueError, "does not fit"):
                transport.write(source_view.slice(0, 8), storage_view.slice(size - 4))
            with self.assertRaisesRegex(ValueError, "notifications"):
                transport.write(source_view, storage_view, notification=b"done")
            transport.unregister_storage(storage)
            with self.assertRaisesRegex(RuntimeError, "unregistered"):
                transport.read(destination_view, storage_view)
            with self.assertRaisesRegex(RuntimeError, "unregistered"):
                storage.to_view()

    def test_posix_file_storage(self):
        self._check_file_storage("POSIX", "cpu")

    @unittest.skipUnless(
        TEST_CUDA and os.environ.get("TORCH_TEST_NIXL_GDS") == "1",
        "set TORCH_TEST_NIXL_GDS=1 with CUDA and GPUDirect Storage",
    )
    def test_gds_file_storage(self):
        self._check_file_storage("GDS", "cuda")

    def _spawn(self, worker, args, connections):
        context = multiprocessing.get_context("spawn")
        processes = [
            context.Process(target=_run_worker, args=(worker, rank, *rank_args))
            for rank, rank_args in enumerate(args)
        ]
        try:
            for process in processes:
                process.start()
            for connection in connections:
                connection.close()
            for process in processes:
                process.join(60)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                if process.pid is not None:
                    process.join(5)


if __name__ == "__main__":
    run_tests()
