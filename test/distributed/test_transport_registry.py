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
from unittest.mock import patch

import torch
from torch.distributed._transport import (
    _api,
    _registry,
    available_transports,
    MemoryView,
    MutableMemoryView,
    new_transport,
    register_transport,
    Transport,
    wait_all,
)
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

    def test_prepared_batch_one_in_flight_and_timeout_stays_busy(self):
        transport = _ScriptedTransport()
        batch = transport.prepare_write_batch([_PAIR])
        work = transport.write_batch(batch, async_op=True)
        with self.assertRaisesRegex(RuntimeError, "in flight"):
            transport.write_batch(batch)
        with self.assertRaisesRegex(TimeoutError, "remains pending"):
            work.wait(timedelta(milliseconds=10))
        # A wait timeout does not free the batch while DMA is still pending.
        with self.assertRaisesRegex(RuntimeError, "in flight"):
            transport.write_batch(batch)
        transport.transfers[0].set_result(None)
        self.assertTrue(work.wait())
        # Once terminal and successful, the batch can be submitted again.
        work2 = transport.write_batch(batch, async_op=True)
        transport.transfers[1].set_result(None)
        self.assertTrue(work2.wait())

        # A sync submit timeout also keeps the batch busy until terminal.
        with self.assertRaisesRegex(TimeoutError, "remains pending"):
            transport.write_batch(batch, timeout=0.01)
        with self.assertRaisesRegex(RuntimeError, "in flight"):
            transport.write_batch(batch)
        transport.transfers[2].set_result(None)

        # An asyncio submit timeout also keeps the batch busy until terminal.
        clock = SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now
        orig_write = transport.write

        def write_and_expire(*args, **kwargs):
            work = orig_write(*args, **kwargs)
            clock.now = 1.0
            return work

        with (
            patch.object(_api, "time", clock),
            patch.object(transport, "write", side_effect=write_and_expire),
        ):
            with self.assertRaisesRegex(TimeoutError, "remain pending"):
                asyncio.run(transport.write_batch_async(batch, timeout=0.5))
        with self.assertRaisesRegex(RuntimeError, "in flight"):
            transport.write_batch(batch)
        transport.transfers[3].set_result(None)
        work3 = transport.write_batch(batch, async_op=True)
        transport.transfers[4].set_result(None)
        self.assertTrue(work3.wait())
        batch.close()

    def test_prepared_batch_failure_retires(self):
        transport = _ScriptedTransport()
        batch = transport.prepare_write_batch([_PAIR])
        work = transport.write_batch(batch, async_op=True)
        transport.transfers[0].set_exception(RuntimeError("transfer failed"))
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            work.wait()
        with self.assertRaisesRegex(RuntimeError, "retired"):
            transport.write_batch(batch)
        # Closing a retired batch succeeds cleanly so callers can release it.
        batch.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            transport.write_batch(batch)

        # Dispatch failure also retires the batch.
        failing = _ScriptedTransport(fail_dispatch_at=0)
        batch2 = failing.prepare_write_batch([_PAIR])
        with self.assertRaisesRegex(RuntimeError, "dispatch failed"):
            failing.write_batch(batch2)
        with self.assertRaisesRegex(RuntimeError, "retired"):
            failing.write_batch(batch2)
        batch2.close()

        # Asyncio transfer failure retires the batch immediately on completion.
        async_transport = _ScriptedTransport()
        batch3 = async_transport.prepare_write_batch([_PAIR])

        async def run_failing():
            task = asyncio.create_task(async_transport.write_batch_async(batch3))
            while not async_transport.transfers:
                await asyncio.sleep(0)
            async_transport.transfers[0].set_exception(RuntimeError("async failed"))
            with self.assertRaisesRegex(RuntimeError, "async failed"):
                await asyncio.wait_for(task, 5)

        asyncio.run(run_failing())
        self.assertEqual(batch3._state, "retired")
        with self.assertRaisesRegex(RuntimeError, "retired"):
            async_transport.write_batch(batch3)
        batch3.close()

    def test_prepared_batch_close_drains_and_retries(self):
        transport = _ScriptedTransport()
        batch = transport.prepare_write_batch([_PAIR])
        transport.write_batch(batch, async_op=True)
        with patch.object(
            batch, "_release_prepared", wraps=batch._release_prepared
        ) as release:
            with self.assertRaisesRegex(TimeoutError, "remains pending"):
                batch.close(timeout=0.01)
            self.assertEqual(release.call_count, 0)
            self.assertIn(batch, transport._prepared_batches)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                transport.write_batch(batch)
            transport.transfers[0].set_result(None)
            batch.close(timeout=1)
            self.assertEqual(release.call_count, 1)
        self.assertNotIn(batch, transport._prepared_batches)

        # Same retryable drain behavior on close_async.
        batch2 = transport.prepare_write_batch([_PAIR])
        transport.write_batch(batch2, async_op=True)
        with patch.object(
            batch2, "_release_prepared", wraps=batch2._release_prepared
        ) as release:
            with self.assertRaisesRegex(TimeoutError, "remain pending"):
                asyncio.run(batch2.close_async(timeout=0.01))
            self.assertEqual(release.call_count, 0)
            self.assertIn(batch2, transport._prepared_batches)
            transport.transfers[1].set_result(None)
            asyncio.run(batch2.close_async(timeout=1))
            self.assertEqual(release.call_count, 1)
        self.assertNotIn(batch2, transport._prepared_batches)

    def test_prepared_batch_close_async_cancellation_propagates(self):
        transport = _ScriptedTransport()
        batch = transport.prepare_write_batch([_PAIR])
        transport.write_batch(batch, async_op=True)

        async def cancel_and_complete(works, *, timeout=None):
            transport.transfers[0].set_result(None)
            raise asyncio.CancelledError

        with (
            patch.object(_api, "wait_all", side_effect=cancel_and_complete),
            patch.object(
                batch, "_release_prepared", wraps=batch._release_prepared
            ) as release,
        ):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(batch.close_async(timeout=1))
            self.assertEqual(release.call_count, 0)
            self.assertIn(batch, transport._prepared_batches)
            asyncio.run(batch.close_async(timeout=1))
            self.assertEqual(release.call_count, 1)
        self.assertNotIn(batch, transport._prepared_batches)

    def test_prepared_batch_close_waits_for_submit_and_serializes(self):
        transport = _ScriptedTransport()
        batch = transport.prepare_write_batch([_PAIR])
        entered = threading.Event()
        proceed = threading.Event()
        orig_submit = batch._submit_prepared

        def gated_submit(deadline):
            entered.set()
            if not proceed.wait(5):
                raise RuntimeError("timed out waiting to finish submit")
            return orig_submit(deadline)

        async def run():
            submit_task = asyncio.create_task(transport.write_batch_async(batch))
            while not entered.is_set():
                await asyncio.sleep(0)
            submit_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await submit_task
            close_task = asyncio.create_task(batch.close_async(timeout=5))
            await asyncio.sleep(0)
            self.assertFalse(close_task.done())
            proceed.set()
            while not transport.transfers:
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            # Still draining the work dispatched by the cancelled submit.
            self.assertFalse(close_task.done())
            transport.transfers[0].set_result(None)
            await asyncio.wait_for(close_task, 5)

        with patch.object(batch, "_submit_prepared", side_effect=gated_submit):
            asyncio.run(run())
        self.assertNotIn(batch, transport._prepared_batches)

        # Concurrent close() calls serialize and run release exactly once.
        batch2 = transport.prepare_write_batch([_PAIR])
        in_release = threading.Event()
        finish_release = threading.Event()
        calls = 0

        def gated_release(deadline):
            nonlocal calls
            calls += 1
            in_release.set()
            if not finish_release.wait(5):
                raise RuntimeError("timed out waiting to finish release")

        with patch.object(batch2, "_release_prepared", side_effect=gated_release):
            first = threading.Thread(target=batch2.close, kwargs={"timeout": 5})
            second = threading.Thread(target=batch2.close, kwargs={"timeout": 5})
            first.start()
            self.assertTrue(in_release.wait(5))
            second.start()
            finish_release.set()
            first.join(5)
            second.join(5)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(calls, 1)

    def test_prepare_batch_rejects_direct_batch_override(self):
        class _CustomBatchTransport(_ScriptedTransport):
            def write_batch(self, transfers, *, async_op=False, timeout=None):
                return 0

        transport = _CustomBatchTransport()
        with self.assertRaisesRegex(NotImplementedError, "write_batch"):
            transport.prepare_write_batch([_PAIR])
        # Unoverridden read_batch still supports the default prepared batch path.
        batch = transport.prepare_read_batch([_PAIR])
        batch.close()


if __name__ == "__main__":
    run_tests()
