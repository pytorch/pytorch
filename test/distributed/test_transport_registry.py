# Owner(s): ["oncall: distributed"]

import asyncio
import itertools
import json
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import torch
from torch.distributed._transport import (
    _api,
    _registry,
    available_transports,
    Batch,
    Memory,
    MemoryView,
    MutableMemoryView,
    new_transport,
    register_transport,
    RemoteBuffer,
    Storage,
    StorageView,
    Transport,
    wait_all,
)
from torch.distributed._transport._api import _StreamTransfer
from torch.distributed._transport._serialization import _WireDescriptor
from torch.distributed._transport._work import _FutureWork
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


@dataclass(frozen=True)
class _Descriptor(_WireDescriptor):
    _backend = "test"
    _fields = {"address": int, "name": str, "metadata": bytes}

    address: int
    name: str
    metadata: bytes


class _TestTransport(Transport):
    is_supported = True

    def __init__(self, device=None, *, value=None, operation=None):
        super().__init__(device)
        self.value = value
        self.operation = operation or (lambda local, remote: 0)
        self.closed = False

    @staticmethod
    def supported() -> bool:
        return _TestTransport.is_supported

    def bind(self) -> bytes:
        return b"test://"

    def connect(self, peer_url: bytes) -> int:
        return 0

    def connected(self) -> bool:
        return True

    def register_memory(self, tensor):
        return tensor

    def write(
        self,
        local_buffer,
        remote_buffer,
        *,
        async_op=False,
        timeout=None,
        notification=None,
    ):
        self.operation(local_buffer, remote_buffer)
        return _completed_work() if async_op else 0

    def read(
        self,
        local_buffer,
        remote_buffer,
        *,
        async_op=False,
        timeout=None,
        notification=None,
    ):
        return self.write(
            local_buffer, remote_buffer, async_op=async_op, timeout=timeout
        )

    def close(self) -> None:
        self.closed = True


class _EntryPoint:
    def __init__(self, name, value):
        self.name = name
        self.value = value

    def load(self):
        return self.value


class TestTransportRegistry(TestCase):
    def setUp(self):
        self.registered = patch.dict(_registry._registered_transports, clear=True)
        self.registered.start()

    def tearDown(self):
        self.registered.stop()

    def test_register_and_create(self):
        register_transport("test", _TestTransport)
        transport = new_transport("TEST", "cpu", value=3)
        self.assertIsInstance(transport, _TestTransport)
        self.assertEqual(transport.device, torch.device("cpu"))
        self.assertEqual(transport.value, 3)

    def test_unregister_unsupported(self):
        with _TestTransport() as transport:
            with self.assertRaisesRegex(NotImplementedError, "unregistration"):
                transport.unregister_memory(None)

    def test_deserialize_remote_buffer_unsupported(self):
        with _TestTransport() as transport:
            with self.assertRaisesRegex(NotImplementedError, "deserialization"):
                transport.deserialize_remote_buffer(b"")

    def test_mutable_view_protocol(self):
        class View:
            def size(self):
                return 8

            def slice(self, offset=None, length=None):
                return self

            def __getitem__(self, key):
                return self

        class MutableView(View):
            writable = True

        readonly, mutable = View(), MutableView()
        self.assertIsInstance(readonly, MemoryView)
        self.assertNotIsInstance(readonly, MutableMemoryView)
        self.assertIsInstance(mutable, MutableMemoryView)

    def test_descriptor_roundtrip(self):
        descriptor = _Descriptor(2**64 - 1, "peer\u2603", b"\x00\xffdata")
        encoded = descriptor.serialize()
        self.assertIsInstance(encoded, bytes)
        self.assertEqual(_Descriptor.deserialize(encoded), descriptor)
        self.assertEqual(json.loads(encoded)["backend"], "test")

    def test_descriptor_rejects_invalid_wire_data(self):
        valid = json.loads(_Descriptor(1, "peer", b"data").serialize())
        cases = [
            b"not json",
            b"\xff",
            b"[]",
            b"null",
            b'{"version":1,"version":1,"backend":"test","fields":{}}',
        ]
        for key, value in [
            ("version", 2),
            ("version", True),
            ("backend", "nixl"),
            ("fields", []),
            ("unexpected", 0),
        ]:
            cases.append(json.dumps({**valid, key: value}).encode())
        for key, value in [
            ("address", -1),
            ("address", True),
            ("address", 1.5),
            ("name", 1),
            ("metadata", "%%%"),
            ("metadata", []),
            ("extra", 0),
        ]:
            cases.append(
                json.dumps(
                    {**valid, "fields": {**valid["fields"], key: value}}
                ).encode()
            )
        cases.append(json.dumps({**valid, "fields": {}}).encode())
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                _Descriptor.deserialize(data)
        with self.assertRaises(TypeError):
            _Descriptor.deserialize("not bytes")
        with self.assertRaises(ValueError):
            _Descriptor(-1, "peer", b"").serialize()

    def test_factory_without_device(self):
        register_transport("test", lambda *, value: _TestTransport(value=value))
        transport = new_transport("test", value=3)
        self.assertIsNone(transport.device)
        self.assertEqual(transport.value, 3)

    def test_duplicate_registration(self):
        register_transport("test", _TestTransport)
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_transport("test", _TestTransport)

    def test_factory_must_be_callable(self):
        with self.assertRaisesRegex(TypeError, "must be callable"):
            register_transport("test", cast(Any, None))

    def test_entry_point(self):
        entry_point = _EntryPoint("external", _TestTransport)
        with patch.object(
            _registry, "_iter_entry_points", return_value=iter([entry_point])
        ):
            transport = new_transport("external", "cpu")
        self.assertIsInstance(transport, _TestTransport)

    def test_entry_point_must_return_transport(self):
        entry_point = _EntryPoint("broken", lambda **kwargs: object())
        with patch.object(
            _registry, "_iter_entry_points", return_value=iter([entry_point])
        ):
            with self.assertRaisesRegex(TypeError, "expected a Transport"):
                new_transport("broken", "cpu")

    def test_duplicate_entry_points(self):
        entry_points = [
            _EntryPoint("duplicate", _TestTransport),
            _EntryPoint("duplicate", _TestTransport),
        ]
        with patch.object(
            _registry, "_iter_entry_points", return_value=iter(entry_points)
        ):
            with self.assertRaisesRegex(RuntimeError, "multiple entry points"):
                new_transport("duplicate", "cpu")

    def test_unknown_transport(self):
        with patch.object(_registry, "_iter_entry_points", return_value=iter(())):
            with self.assertRaisesRegex(ValueError, "unknown transport"):
                new_transport("missing", "cpu")

    def test_unsupported_transport_is_closed(self):
        register_transport("test", _TestTransport)
        _TestTransport.is_supported = False
        try:
            with self.assertRaisesRegex(RuntimeError, "is not supported"):
                new_transport("test", "cpu")
        finally:
            _TestTransport.is_supported = True

    def test_available_transports(self):
        register_transport("local", _TestTransport)
        entry_point = _EntryPoint("EXTERNAL", _TestTransport)
        with patch.object(
            _registry, "_iter_entry_points", return_value=iter([entry_point])
        ):
            self.assertEqual(available_transports(), ("external", "local"))

    def test_entry_point_registration_requires_replace(self):
        entry_point = _EntryPoint("EXTERNAL", _TestTransport)
        with patch.object(
            _registry, "_iter_entry_points", side_effect=lambda: iter([entry_point])
        ):
            with self.assertRaisesRegex(ValueError, "already registered"):
                register_transport("external", _TestTransport)
            register_transport("external", _TestTransport, replace=True)
            self.assertIsInstance(new_transport("external"), _TestTransport)

    def test_no_implicit_backends(self):
        with patch.object(
            _registry, "_iter_entry_points", side_effect=lambda: iter(())
        ):
            self.assertEqual(available_transports(), ())
            with self.assertRaisesRegex(ValueError, "unknown transport"):
                new_transport("nixl")


def _completed_work(error=None):
    future = torch.futures.Future()
    future.set_result([])
    if error is not None:

        def fail(_):
            raise error

        future = future.then(fail)
    return torch._C._distributed_c10d._create_work_from_future(future)


@instantiate_parametrized_tests
class TestTransportWork(TestCase):
    @parametrize("timeout", [-1, float("nan"), float("inf")])
    def test_invalid_timeout_does_not_submit(self, timeout):
        with _TestTransport() as transport:
            with patch.object(transport, "write") as write:
                with self.assertRaises(ValueError):
                    asyncio.run(transport.write_async(None, None, timeout=timeout))
                write.assert_not_called()

    @parametrize("operation", ["read", "write"])
    def test_async_timeout_reaches_submission(self, operation):
        async def run():
            with _TestTransport() as transport:
                with patch.object(
                    transport, operation, return_value=_completed_work()
                ) as submit:
                    await getattr(transport, operation + "_async")(
                        None, None, timeout=0.5
                    )
                    submit.assert_called_once_with(
                        None, None, async_op=True, timeout=0.5, notification=None
                    )

        asyncio.run(run())

    @parametrize("operation", ["read", "write"])
    def test_async_submission_consumes_timeout(self, operation):
        async def run():
            with _TestTransport() as transport:
                loop = asyncio.get_running_loop()
                with (
                    patch.object(transport, operation, return_value=_completed_work()),
                    patch("torch.distributed._transport._api.wait_all") as wait,
                    patch.object(loop, "time", side_effect=[10, 10.25]),
                ):
                    await getattr(transport, operation + "_async")(
                        None, None, timeout=0.5
                    )
                    self.assertEqual(wait.call_args.kwargs["timeout"], 0.25)

        asyncio.run(run())

    def test_async_close_requires_backend_support(self):
        with _TestTransport() as transport:
            with self.assertRaisesRegex(NotImplementedError, "async close"):
                asyncio.run(transport.close_async())

    def test_storage_protocols_are_distinct(self):
        class _Memory:
            def to_view(self, offset=None, length=None): ...

            def to_mutable_view(self, offset=None, length=None): ...

            def to_remote_buffer(self, *, timeout=None): ...

        class _MemoryView:
            def size(self):
                return 8

            def slice(self, offset=None, length=None):
                return self

            def __getitem__(self, key):
                return self

        class _RemoteBuffer:
            peer_id = "peer"
            memory_type = "DRAM"
            length = 8

            def serialize(self):
                return b""

            @classmethod
            def deserialize(cls, data):
                return cls()

            def slice(self, offset=None, length=None):
                return self

            def __getitem__(self, key):
                return self

        class _Storage:
            memory_type = "FILE"
            length = 8

            def to_view(self, offset=None, length=None): ...

        class _StorageView:
            memory_type = "FILE"
            offset = 0
            length = 8

            def slice(self, offset=None, length=None):
                return self

            def __getitem__(self, key):
                return self

        mem, mem_view, remote, storage, storage_view = (
            _Memory(),
            _MemoryView(),
            _RemoteBuffer(),
            _Storage(),
            _StorageView(),
        )
        self.assertIsInstance(mem, Memory)
        self.assertNotIsInstance(mem, Storage)
        self.assertIsInstance(storage, Storage)
        self.assertNotIsInstance(storage, Memory)
        self.assertNotIsInstance(storage, StorageView)
        self.assertIsInstance(storage_view, StorageView)
        self.assertNotIsInstance(storage_view, MemoryView)
        self.assertNotIsInstance(storage_view, RemoteBuffer)
        self.assertNotIsInstance(storage_view, Storage)
        self.assertNotIsInstance(mem_view, StorageView)
        self.assertNotIsInstance(remote, StorageView)

    def test_stream_transfers_retain_buffers(self):
        transport = _TestTransport()
        ordering = MagicMock()
        with patch.object(transport, "_cuda_stream", return_value=ordering):
            transport.write_stream("view", "remote", stream=MagicMock(), timeout=1.0)
            transport.read_stream("view", "remote", stream=MagicMock())
        write, read = (call.args[0] for call in ordering.enqueue.call_args_list)
        self.assertEqual(
            write, _StreamTransfer(transport.write_async, "view", "remote", 1.0)
        )
        self.assertEqual(
            read, _StreamTransfer(transport.read_async, "view", "remote", None)
        )
        ordering.retained_transfers.return_value = [write]
        transport._cuda_streams[0, 0] = ordering
        self.assertEqual(transport._cuda_stream_transfers(), [write])

    def test_storage_requires_backend_support(self):
        with _TestTransport() as transport:
            with self.assertRaisesRegex(NotImplementedError, "storage"):
                transport.register_storage("FILE", "/tmp/x", 1)
            with self.assertRaisesRegex(NotImplementedError, "storage"):
                transport.unregister_storage(None)

    def test_future_only_work_does_not_poll(self):
        future = torch.futures.Future()

        class FutureOnlyWork(torch.distributed.Work):
            def get_future(self):
                return future

            def is_completed(self):
                raise AssertionError("must use the completion future")

            def wait(self, *args):
                raise AssertionError("must not block on Work.wait")

        async def run():
            task = asyncio.create_task(wait_all([FutureOnlyWork()]))
            await asyncio.sleep(0)
            thread = threading.Thread(target=lambda: future.set_result([]))
            thread.start()
            try:
                await asyncio.wait_for(task, 1)
            finally:
                thread.join(5)

        asyncio.run(run())

    def test_c10d_future_wrapped_work(self):
        future = torch.futures.Future()
        work = torch._C._distributed_c10d._create_work_from_future(future)

        async def run():
            asyncio.get_running_loop().call_soon(future.set_result, [])
            await wait_all([work], timeout=1)

        asyncio.run(run())

    def test_completed_future_zero_timeout(self):
        asyncio.run(wait_all([_completed_work()], timeout=0))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            asyncio.run(
                wait_all([_completed_work(error=RuntimeError("failed"))], timeout=0)
            )

    def test_cancelled_waiter_does_not_cancel_shared_future(self):
        future = torch.futures.Future()
        work = torch._C._distributed_c10d._create_work_from_future(future)

        async def run():
            first = asyncio.create_task(wait_all([work]))
            second = asyncio.create_task(wait_all([work]))
            await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertFalse(future.done())
            future.set_result([])
            await asyncio.wait_for(second, 1)

        asyncio.run(run())

    def test_future_completion_after_loop_closes(self):
        future = torch.futures.Future()
        work = torch._C._distributed_c10d._create_work_from_future(future)
        with self.assertRaises(TimeoutError):
            asyncio.run(wait_all([work], timeout=0.001))
        future.set_result([])
        asyncio.run(wait_all([work], timeout=0))

    def test_empty_batch(self):
        asyncio.run(wait_all([]))


class _View:
    def size(self) -> int:
        return 8


_PAIR = (_View(), None)


class _ChainedWork(_FutureWork):
    """A transfer whose future comes from ``then()``, so its error is held in C++."""

    def __init__(self, transfer: Future[None]) -> None:
        super().__init__(transfer, None)

    def get_future(self):
        return super().get_future().then(lambda future: future.wait())

    def wait(self, timeout=timedelta(0)):
        # There is no default timeout, so this wait would hang the test.
        if not timeout and not self._future.done():
            raise AssertionError("unbounded wait on a pending transfer")
        return super().wait(timeout)


class _PolledWork(torch.distributed.Work):
    """A transfer whose one future settles only while the calling loop polls it."""

    def __init__(self, transfer: Future[None]) -> None:
        super().__init__()
        self._transfer = transfer
        self._future = torch.futures.Future()
        self._poller: asyncio.Task[None] | None = None

    def is_completed(self) -> bool:
        if self._transfer.done() and not self._future.done():
            self._future.set_result([])
        return self._future.done()

    async def _poll(self) -> None:
        while not self.is_completed():
            await asyncio.sleep(0.001)

    def get_future(self):
        if self.is_completed():
            return self._future
        loop = asyncio.get_running_loop()
        if self._poller is None or self._poller.done():
            self._poller = loop.create_task(self._poll())
        return self._future


class _ScriptedTransport(_TestTransport):
    """A transport without a native batch path whose transfers the test settles."""

    def __init__(self, work=_ChainedWork, fail_dispatch_at=None) -> None:
        super().__init__()
        self.work = work
        self.fail_dispatch_at = fail_dispatch_at
        self.transfers: list[Future[None]] = []
        self.timeouts: list[float | None] = []

    def write(self, local_buffer, remote_buffer, *, async_op=False, timeout=None):
        if len(self.transfers) == self.fail_dispatch_at:
            raise RuntimeError("dispatch failed")
        self.timeouts.append(timeout)
        self.transfers.append(Future())
        return self.work(self.transfers[-1])


class TestTransportBatch(TestCase):
    def test_failure_waits_for_every_transfer(self):
        transport = _ScriptedTransport()
        work = transport.write_batch([_PAIR] * 2, async_op=True)
        future = work.get_future()
        failed, pending = transport.transfers
        failed.set_exception(RuntimeError("first failed"))
        self.assertFalse(work.is_completed())
        self.assertIsNone(work.exception())
        self.assertFalse(future.done())
        with self.assertRaises(TimeoutError):
            work.wait(timedelta(milliseconds=10))

        pending.set_result(None)
        self.assertTrue(work.is_completed())
        for wait in (work.wait, future.wait):
            with self.assertRaisesRegex(RuntimeError, "first failed"):
                wait()

    def test_dispatch_failure(self):
        with self.assertRaisesRegex(RuntimeError, "dispatch failed"):
            _ScriptedTransport(fail_dispatch_at=0).write_batch([_PAIR], async_op=True)

        transport = _ScriptedTransport(fail_dispatch_at=1)
        work = transport.write_batch([_PAIR] * 3, async_op=True)
        self.assertEqual(len(transport.transfers), 1)
        self.assertFalse(work.is_completed())
        with self.assertRaises(TimeoutError):
            work.wait(timedelta(milliseconds=10))
        transport.transfers[0].set_exception(RuntimeError("transfer failed"))
        self.assertRegex(str(work.exception()), "dispatch failed")
        for wait in (work.wait, work.get_future().wait):
            with self.assertRaisesRegex(RuntimeError, "dispatch failed"):
                wait()

    def test_timeout_bounds_the_whole_batch(self):
        transport = _ScriptedTransport()
        ticks = itertools.count()
        clock = SimpleNamespace(monotonic=lambda: float(next(ticks)))
        with patch.object(_api, "time", clock):
            transport.write_batch([_PAIR] * 2, async_op=True, timeout=10)
        # Each dispatch gets what is left of the batch's deadline.
        self.assertEqual(transport.timeouts, [9.0, 8.0])

        transport = _ScriptedTransport()
        with self.assertRaisesRegex(TimeoutError, "before dispatch"):
            transport.write_batch([_PAIR] * 2, timeout=0)
        self.assertEqual(transport.transfers, [])
        batch = transport.write_batch_async([_PAIR], timeout=0)
        with self.assertRaisesRegex(TimeoutError, "before dispatch"):
            asyncio.run(asyncio.wait_for(batch, 5))
        self.assertEqual(transport.transfers, [])

    def test_no_dispatch_after_deadline(self):
        transport = _ScriptedTransport()
        # Pairs are dispatched at 1 and 2; the deadline is 2.
        ticks = itertools.count()
        clock = SimpleNamespace(monotonic=lambda: float(next(ticks)))
        with patch.object(_api, "time", clock):
            work = transport.write_batch([_PAIR] * 2, async_op=True, timeout=2)
        self.assertEqual(transport.timeouts, [1.0])
        transport.transfers[0].set_result(None)
        with self.assertRaisesRegex(TimeoutError, "before dispatch"):
            work.wait()

    def test_async_timeout_includes_executor_queueing(self):
        transport = _ScriptedTransport()
        # The deadline is set at 0; the executor thread starts the dispatch at 1.
        ticks = itertools.count()
        clock = SimpleNamespace(monotonic=lambda: float(next(ticks)))
        with patch.object(_api, "time", clock):
            batch = transport.write_batch_async([_PAIR], timeout=0.5)
            with self.assertRaisesRegex(TimeoutError, "before dispatch"):
                asyncio.run(asyncio.wait_for(batch, 5))
        self.assertEqual(transport.transfers, [])

        ticks = itertools.count()
        with patch.object(_api, "time", clock):
            batch = transport.write_batch_async([_PAIR], timeout=4)
            with self.assertRaisesRegex(TimeoutError, "remain pending"):
                asyncio.run(asyncio.wait_for(batch, 5))
        # Dispatch at 1 passes on the 3 left, which write_batch re-anchors at 2,
        # so the transfer gets 2; the final wait at 5 is past the deadline.
        self.assertEqual(transport.timeouts, [2.0])

    def test_future_outlives_its_event_loop(self):
        transport = _ScriptedTransport(work=_PolledWork)
        work = transport.write_batch([_PAIR], async_op=True)
        with self.assertRaisesRegex(RuntimeError, "no running event loop"):
            work.get_future()
        with self.assertRaises(TimeoutError):
            asyncio.run(wait_all([work], timeout=0))
        transport.transfers[0].set_result(None)
        asyncio.run(wait_all([work], timeout=5))

    def test_async_dispatch_leaves_the_event_loop_running(self):
        transport = _ScriptedTransport()
        released = threading.Event()
        write = transport.write

        def blocking_write(*args, **kwargs):
            # The event loop releases this, so it must keep running meanwhile.
            if not released.wait(5):
                raise RuntimeError("dispatch blocked the event loop")
            work = write(*args, **kwargs)
            transport.transfers[-1].set_result(None)
            return work

        async def run():
            batch = asyncio.create_task(transport.write_batch_async([_PAIR]))
            await asyncio.sleep(0)
            released.set()
            await asyncio.wait_for(batch, 5)

        with patch.object(transport, "write", blocking_write):
            asyncio.run(run())

    def test_prepared_batch_unsupported_by_default(self):
        class _DummyBatch(Batch):
            pass

        transport = _ScriptedTransport()
        with self.assertRaisesRegex(NotImplementedError, "prepared batches"):
            transport.prepare_write_batch([_PAIR])
        with self.assertRaisesRegex(NotImplementedError, "prepared batches"):
            transport.prepare_read_batch([_PAIR])
        with self.assertRaisesRegex(TypeError, "does not belong"):
            transport.write_batch(_DummyBatch())
        with self.assertRaisesRegex(TypeError, "does not belong"):
            transport.read_batch(_DummyBatch())
        with self.assertRaisesRegex(TypeError, "cannot be instantiated"):
            Batch()
        for attr in ("close", "__enter__", "__exit__"):
            self.assertFalse(hasattr(Batch, attr))


if __name__ == "__main__":
    run_tests()
