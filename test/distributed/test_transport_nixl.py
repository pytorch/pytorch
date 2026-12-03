# Owner(s): ["oncall: distributed"]

import asyncio
import gc
import json
import os
import pathlib
import tempfile
import threading
import unittest
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from transport_test_utils import TransportTestMixin

import torch
import torch.distributed as dist
from torch.distributed._transport import (
    _api,
    MemoryView,
    new_transport,
    RemoteBuffer,
    Storage,
    StorageView,
    wait_all,
)
from torch.distributed._transport.nixl import _transport as _nixl
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
    run_tests,
    TestCase,
)


@dataclass
class _Descriptors:
    memory_type: str
    entries: list[tuple[int, int, int]]


@dataclass(eq=False)
class _RegistrationDescriptors:
    tensor: torch.Tensor
    memory_type: str


@dataclass
class _Transfer:
    operation: str
    local: _Descriptors
    remote: _Descriptors
    remote_agent: str
    notification: bytes = b""


@dataclass
class _AgentConfig:
    backends: list[str]
    num_threads: int
    enable_prog_thread: bool
    capture_telemetry: bool = False


class _Agent:
    agents = {}
    plugins = ("UCX", "LIBFABRIC", "UCCL")
    transfer_state = "DONE"

    def __init__(self, name, config):
        self.name = name
        self.config = config
        self.backends = dict.fromkeys(
            plugin for plugin in config.backends if plugin in self.plugins
        )
        self.registrations = []
        self.remote_metadata = {}
        self.released = 0
        self.notifications = {}
        self.notification_lock = threading.Lock()
        self.agents[name] = self

    def create_backend(self, plugin, options):
        self.backends[plugin] = dict(options)

    def get_backend_mem_types(self, plugin):
        return ["DRAM_SEG", "VRAM_SEG", "FILE_SEG", "OBJ_SEG", "BLK_SEG"]

    def _metadata(self, registrations):
        entries = [
            (
                registration.tensor.data_ptr(),
                registration.tensor.nbytes,
                max(registration.tensor.get_device(), 0),
                registration.memory_type,
            )
            for registration in registrations
        ]
        return json.dumps((self.name, entries)).encode()

    def get_agent_metadata(self):
        return self._metadata(self.registrations)

    def get_partial_agent_metadata(self, registrations, *, inc_conn_info, backends):
        if not inc_conn_info or backends != list(self.backends):
            raise AssertionError("unexpected metadata options")
        return self._metadata([registrations])

    def add_remote_agent(self, metadata):
        name, entries = json.loads(metadata)
        self.remote_metadata.setdefault(name, set()).update(map(tuple, entries))
        return name.encode()

    def remove_remote_agent(self, name):
        self.remote_metadata.pop(name, None)

    def register_memory(self, tensor, *, backends):
        if backends != list(self.backends):
            raise AssertionError("unexpected registration backend")
        memory_type = "DRAM" if tensor.device.type == "cpu" else "VRAM"
        descs = _RegistrationDescriptors(tensor, memory_type)
        self.registrations.append(descs)
        return descs

    def deregister_memory(self, descs, *, backends):
        if backends != list(self.backends):
            raise AssertionError("unexpected deregistration backend")
        self.registrations.remove(descs)

    def get_xfer_descs(self, entries, *, mem_type):
        return _Descriptors(mem_type, entries)

    def initialize_xfer(self, operation, local, remote, remote_agent, *, backends):
        if backends != list(self.backends):
            raise AssertionError("unexpected transfer backend")
        if [e[1] for e in local.entries] != [e[1] for e in remote.entries]:
            raise RuntimeError("descriptor lists do not match")
        registered = self.remote_metadata.get(remote_agent, set())
        for address, length, device_id in remote.entries:
            if not any(
                start <= address
                and address + length <= start + registered_length
                and device_id == registered_device
                and remote.memory_type == memory_type
                for start, registered_length, registered_device, memory_type in registered
            ):
                raise RuntimeError("remote memory is absent from NIXL metadata")
        return _Transfer(operation, local, remote, remote_agent)

    def _view(self, address, length):
        for registration in self.registrations:
            tensor = registration.tensor
            offset = address - tensor.data_ptr()
            if 0 <= offset and offset + length <= tensor.nbytes:
                return tensor.view(torch.uint8).flatten()[offset : offset + length]
        raise RuntimeError("unknown local memory")

    def transfer(self, handle, notif_msg=b""):
        # Like UCX, a transfer's notification is sent once the initiator sees it
        # done: here, or in a later check_xfer_state (ai-dynamo/nixl#2439).
        handle.notification = notif_msg
        if self.transfer_state != "DONE":
            return self.transfer_state
        peer = self.agents[handle.remote_agent]
        for (address, length, _), (remote_address, _, _) in zip(
            handle.local.entries, handle.remote.entries
        ):
            local = self._view(address, length)
            remote = peer._view(remote_address, length)
            if handle.operation == "WRITE":
                remote.copy_(local.clone())
            else:
                local.copy_(remote.clone())
        self._send_transfer_notification(handle)
        return "DONE"

    def check_xfer_state(self, handle):
        if self.transfer_state == "DONE":
            self._send_transfer_notification(handle)
        return self.transfer_state

    def _send_transfer_notification(self, handle):
        if handle.notification:
            self.agents[handle.remote_agent]._deliver(self.name, handle.notification)
            handle.notification = b""

    def _deliver(self, sender, message):
        with self.notification_lock:
            self.notifications.setdefault(sender, []).append(message)

    def send_notif(self, remote_agent_name, notif_msg, backend=None):
        if remote_agent_name not in self.remote_metadata:
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        self.agents[remote_agent_name]._deliver(self.name, notif_msg)

    def get_new_notifs(self, backends=()):
        with self.notification_lock:
            notifications, self.notifications = self.notifications, {}
        return notifications

    def release_xfer_handle(self, handle):
        self.released += 1


@instantiate_parametrized_tests
class TestNIXLTransport(TransportTestMixin, TestCase):
    plugin = "UCX"

    def setUp(self):
        super().setUp()
        _Agent.agents.clear()
        _Agent.transfer_state = "DONE"

    @staticmethod
    def backend():
        return SimpleNamespace(nixl_agent=_Agent, nixl_agent_config=_AgentConfig)

    def make_transport_pair(self):
        with patch.object(_nixl, "_load_backend", return_value=self.backend()):
            first = new_transport("nixl", agent_name="first", plugin=self.plugin)
            second = new_transport("nixl", agent_name="second", plugin=self.plugin)
        self.addCleanup(second.close)
        self.addCleanup(first.close)
        self.assertEqual(first.connect(second.bind()), 0)
        self.assertEqual(second.connect(first.bind()), 0)
        self.assertTrue(first._agent.config.enable_prog_thread)
        return first, second

    def registered_pair(self, tensor=None):
        first, second = self.make_transport_pair()
        tensor = torch.ones(8) if tensor is None else tensor
        source = first.register_memory(tensor)
        target = second.register_memory(torch.zeros_like(tensor))
        return first, second, source, target.to_remote_buffer()

    def test_device_restriction_follows_the_accelerator(self):
        with (
            patch.object(_nixl, "_load_backend", return_value=self.backend()),
            patch.object(
                torch.accelerator,
                "current_accelerator",
                return_value=torch.device("xpu"),
            ),
        ):
            transport = new_transport("nixl", "xpu", plugin=self.plugin)
            self.addCleanup(transport.close)
            self.assertEqual(transport.device, torch.device("xpu"))
            with self.assertRaisesRegex(RuntimeError, "failed to create transport"):
                new_transport("nixl", "meta", plugin=self.plugin)

    def test_device_restriction_without_an_accelerator(self):
        with (
            patch.object(_nixl, "_load_backend", return_value=self.backend()),
            patch.object(torch.accelerator, "current_accelerator", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "failed to create transport"):
                new_transport("nixl", "xpu", plugin=self.plugin)

    @unittest.skipUnless(torch.xpu.is_available(), "requires an XPU")
    def test_xpu_memory_is_registered_as_vram(self):
        first, _, source, _ = self.registered_pair(torch.ones(8, device="xpu"))
        self.assertEqual(source._registration.memory_type, "VRAM")
        self.assertEqual(first._agent.registrations[0].memory_type, "VRAM")

    def test_unregister_invalidates_aliases_and_views(self):
        tensor = torch.ones(8)
        first, second, memory, remote = self.registered_pair(tensor)
        with patch.object(first._agent, "register_memory") as register:
            alias = first.register_memory(tensor)
            register.assert_not_called()
        view = alias.to_view()
        agent = first._agent
        with patch.object(
            agent, "deregister_memory", wraps=agent.deregister_memory
        ) as deregister:
            first.unregister_memory(memory)
            first.unregister_memory(alias)
            self.assertEqual(deregister.call_count, 1)
        self.assertFalse(agent.registrations)
        self.assertFalse(first._registrations)
        for handle in (memory, alias):
            with self.assertRaisesRegex(RuntimeError, "unregistered"):
                handle.to_view()
            with self.assertRaisesRegex(RuntimeError, "unregistered"):
                handle.to_mutable_view()
            with self.assertRaisesRegex(RuntimeError, "unregistered"):
                handle.to_remote_buffer()
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            first.write(view, remote)
        fresh = first.register_memory(tensor)
        self.assertIsNot(fresh._registration, memory._registration)
        self.assertEqual(len(agent.registrations), 1)
        first.unregister_memory(memory)
        self.assertEqual(first.write(fresh.to_view(), remote), 0)
        first.unregister_memory(fresh)
        first.close()
        self.assertFalse(agent.registrations)

    @parametrize("operation", ["read", "write"])
    def test_unregister_rejects_pending_dma(self, operation):
        first, second, memory, remote = self.registered_pair()
        other = first.register_memory(torch.ones(16))
        view = memory.to_mutable_view() if operation == "read" else memory.to_view()
        with patch.object(first._agent, "transfer_state", "PROC"):
            work = getattr(first, operation)(view, remote, async_op=True)
            first.unregister_memory(other)
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                first.unregister_memory(memory)
            self.assertTrue(memory._registration.active)
            self.assertEqual(len(first._agent.registrations), 1)
        work.wait()
        first.unregister_memory(memory)
        self.assertFalse(first._agent.registrations)

    def test_storage_is_local(self):
        first, second, memory, peer_remote = self.registered_pair()
        agent = first._agent
        with patch.object(agent, "register_memory", return_value="descs") as register:
            storage = first.register_storage("BLOCK", 7, 64)
            with self.assertRaisesRegex(ValueError, "already registered"):
                first.register_storage("BLOCK", 7, 64)
            with self.assertRaisesRegex(ValueError, "memory_type"):
                first.register_storage("VRAM", 8, 64)
            with self.assertRaisesRegex(TypeError, "wrong type"):
                first.register_storage("FILE", True, 64)
            with self.assertRaisesRegex(TypeError, "wrong type"):
                first.register_storage("BLOCK", "/dev/nvme0n1", 64)
            with self.assertRaisesRegex(TypeError, "object key"):
                first.register_storage("OBJ", 8, 64)
            with self.assertRaisesRegex(ValueError, "empty"):
                first.register_storage("OBJ", "", 64)
            with self.assertRaisesRegex(ValueError, "non-negative"):
                first.register_storage("FILE", -1, 64)
            with (
                patch.object(agent, "get_backend_mem_types", return_value=["DRAM_SEG"]),
                self.assertRaisesRegex(NotImplementedError, "does not support FILE"),
            ):
                first.register_storage("FILE", 8, 64)
            with (
                patch.object(agent, "get_backend_mem_types", return_value=["BLK_SEG"]),
                self.assertRaisesRegex(TypeError, "wrong type"),
            ):
                # Passes the plugin check: NIXL names BLOCK segments BLK_SEG.
                first.register_storage("BLOCK", "/dev/nvme0n1", 64)
        register.assert_called_once_with([(0, 64, 7, "")], "BLOCK", backends=["UCX"])
        storage_view = storage.to_view()
        self.assertIsInstance(storage, Storage)
        self.assertNotIsInstance(memory, Storage)
        self.assertIsInstance(storage_view, StorageView)
        self.assertNotIsInstance(storage_view, RemoteBuffer)
        self.assertNotIsInstance(storage_view, MemoryView)
        self.assertNotIsInstance(peer_remote, StorageView)
        self.assertEqual((storage.memory_type, storage.length), ("BLOCK", 64))
        self.assertEqual(
            (storage_view.memory_type, storage_view.offset, storage_view.length),
            ("BLOCK", 0, 64),
        )
        sliced = storage_view[16:48]
        self.assertEqual((sliced.offset, sliced.length), (16, 32))
        other = second.register_memory(torch.ones(8)).to_view()
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            second.write(other, storage_view)
        for memory_type in ("FILE", "OBJ", "BLOCK", "FILE_SEG"):
            forged = replace(peer_remote, memory_type=memory_type)
            with self.assertRaisesRegex(ValueError, "unsupported remote memory type"):
                first.write(memory.to_view(), forged)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            first.write(memory.to_view(), storage_view.slice(40))
        for notification in (b"done", "malformed"):
            with self.assertRaisesRegex(ValueError, "storage transfers cannot carry"):
                first.write(memory.to_view(), storage_view, notification=notification)
        with patch.object(first, "_cuda_stream") as cuda_stream:
            first.write_stream(memory.to_view(), storage_view, stream=MagicMock())
            first.read_stream(
                memory.to_mutable_view(), storage_view, stream=MagicMock()
            )
        self.assertEqual(cuda_stream.return_value.enqueue.call_count, 2)
        transfer = cuda_stream.return_value.enqueue.call_args.args[0]
        transfer = transfer._replace(remote=storage_view.slice(32))
        with (
            patch.object(first, "_cuda_stream_transfers", return_value=[transfer]),
            self.assertRaisesRegex(RuntimeError, "CUDA stream"),
        ):
            first.unregister_storage(storage)

        transfer = _Transfer("WRITE", None, None, "first")
        with (
            patch.object(agent, "initialize_xfer", return_value=transfer) as init,
            patch.object(agent, "add_remote_agent") as add_remote_agent,
            patch.object(agent, "transfer_state", "PROC"),
        ):
            work = first.write(memory.to_view(), storage_view.slice(32), async_op=True)
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                first.unregister_storage(storage)
        add_remote_agent.assert_not_called()
        _, local, remote_descs, remote_agent = init.call_args.args
        self.assertEqual(remote_agent, "first")
        self.assertEqual(remote_descs, _Descriptors("BLOCK", [(32, 32, 7)]))
        work.wait()

        # Batched storage transfers coalesce into one NIXL request and block unregister.
        batch_transfer = _Transfer("WRITE", None, None, "first")
        with (
            patch.object(agent, "initialize_xfer", return_value=batch_transfer) as init,
            patch.object(agent, "add_remote_agent") as add_remote_agent,
            patch.object(agent, "transfer_state", "PROC"),
        ):
            batch = first.write_batch(
                [
                    (memory.to_view(0, 16), storage_view.slice(0, 16)),
                    (memory.to_view(16, 16), storage_view.slice(32, 16)),
                ],
                async_op=True,
            )
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                first.unregister_storage(storage)
        add_remote_agent.assert_not_called()
        self.assertEqual(init.call_count, 1)
        self.assertEqual(
            init.call_args.args[2], _Descriptors("BLOCK", [(0, 16, 7), (32, 16, 7)])
        )
        batch.wait()

        with patch.object(agent, "deregister_memory") as deregister:
            first.unregister_storage(storage)
        deregister.assert_called_once_with("descs", backends=["UCX"])
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            storage.to_view()
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            storage_view.slice(1)
        with patch.object(agent, "register_memory", return_value="descs"):
            renewed = first.register_storage("BLOCK", 7, 64)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            first.write(memory.to_view(), storage_view)
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            second.unregister_storage(renewed)
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            first.unregister_memory(renewed)
        with self.assertRaisesRegex(TypeError, "not registered by this transport"):
            first.unregister_storage(memory)
        with patch.object(agent, "deregister_memory") as deregister:
            first.close()
        deregister.assert_any_call("descs", backends=["UCX"])
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            renewed.to_view()

    @unittest.skipIf(IS_WINDOWS, "POSIX FILE fd semantics")
    def test_storage_path_and_object_key(self):
        first, *_ = self.registered_pair()
        agent = first._agent
        with (
            tempfile.NamedTemporaryFile() as file,
            patch.object(agent, "register_memory", return_value="descs") as register,
            patch.object(agent, "deregister_memory"),
        ):
            by_path = first.register_storage("FILE", pathlib.Path(file.name), 64)
            fd = by_path._registration.device_id
            os.fstat(fd)
            by_fd = first.register_storage("FILE", file.fileno(), 64)
            dup = by_fd._registration.device_id
            self.assertNotEqual(dup, file.fileno())
            self.assertEqual(os.fstat(dup).st_ino, os.fstat(file.fileno()).st_ino)
            first.unregister_storage(by_fd)
            with self.assertRaisesRegex(OSError, "Bad file descriptor"):
                os.fstat(dup)
            os.fstat(file.fileno())
            objects = [first.register_storage("OBJ", k, 64) for k in ("a", "b")]
            with self.assertRaisesRegex(ValueError, "empty"):
                first.register_storage("FILE", "", 64)
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                first.register_storage("FILE", file.name + ".missing", 64)
            for storage in (by_path, *objects):
                first.unregister_storage(storage)
            with self.assertRaisesRegex(OSError, "Bad file descriptor"):
                os.fstat(fd)
        self.assertEqual(register.call_args_list[0].args[0], [(0, 64, fd, "")])
        self.assertEqual(register.call_args_list[1].args[0], [(0, 64, dup, "")])
        objects = [call.args[0][0] for call in register.call_args_list[2:]]
        self.assertEqual([o[3] for o in objects], ["a", "b"])
        self.assertNotEqual(objects[0][2], objects[1][2])

    def test_unregister_failure_can_be_retried(self):
        first, second, memory, remote = self.registered_pair()
        with patch.object(
            first._agent,
            "deregister_memory",
            side_effect=RuntimeError("deregister failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "deregister failed"):
                first.unregister_memory(memory)
        self.assertTrue(memory._registration.active)
        self.assertEqual(len(first._registrations), 1)
        self.assertEqual(first.write(memory.to_view(), remote), 0)
        first.unregister_memory(memory)
        self.assertFalse(first._registrations)

    def test_unregister_validates_owner(self):
        first, second, memory, remote = self.registered_pair()
        for invalid in (None, remote):
            with self.assertRaisesRegex(TypeError, "not registered"):
                first.unregister_memory(invalid)
        with self.assertRaisesRegex(TypeError, "not registered"):
            second.unregister_memory(memory)
        with self.assertRaises(ValueError):
            first.unregister_memory(memory, timeout=-1)
        first.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.unregister_memory(memory)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            memory.to_view()

    def test_unregister_lock_timeout(self):
        first, second, memory, remote = self.registered_pair()
        acquired, release = threading.Event(), threading.Event()

        def hold_lock():
            with first._operation_lock:
                acquired.set()
                release.wait(5)

        thread = threading.Thread(target=hold_lock)
        thread.start()
        try:
            self.assertTrue(acquired.wait(5))
            with self.assertRaises(TimeoutError):
                first.unregister_memory(memory, timeout=0.001)
            self.assertTrue(memory._registration.active)
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        first.unregister_memory(memory)

    def test_raw_tensors_are_not_implicitly_registered(self):
        first, second, source, remote = self.registered_pair()
        registered = len(first._agent.registrations)
        for operation in (first.write, first.read):
            with self.assertRaisesRegex(TypeError, "not registered"):
                operation(torch.ones(8), remote)
        self.assertEqual(len(first._agent.registrations), registered)

    def test_registrations_outlive_last_outgoing_work(self):
        with patch.object(_nixl, "_load_backend", return_value=self.backend()):
            first = new_transport("nixl", agent_name="retained")
            second = new_transport("nixl", agent_name="peer")
        ref = weakref.ref(first)
        try:
            first.connect(second.bind())
            second.connect(first.bind())
            source = first.register_memory(torch.ones(8))
            target = second.register_memory(torch.zeros(8))
            work = first.write(
                source.to_view(), target.to_remote_buffer(), async_op=True
            )
            work.wait()
            del work, source, first
            gc.collect()
            self.assertIsNotNone(ref())
            self.assertIn(ref(), _nixl._live_transports)
            ref().close()
            gc.collect()
            self.assertIsNone(ref())
        finally:
            if ref() is not None:
                ref().close()
            second.close()

    def test_mismatched_peer_cleanup_failure_is_retryable(self):
        first, second, source, remote = self.registered_pair()
        wrong = replace(remote, metadata=json.dumps(("unexpected", [])).encode())
        with patch.object(
            first._agent,
            "remove_remote_agent",
            side_effect=RuntimeError("cleanup failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                first.write(source.to_view(), wrong)
        self.assertIn("unexpected", first._remote_agents)
        self.assertIn(first, _nixl._live_transports)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.bind()
        agent = first._agent
        first.close()
        self.assertFalse(agent.remote_metadata)
        self.assertNotIn(first, _nixl._live_transports)

    def test_supported(self):
        with patch.object(_nixl, "_load_backend", return_value=self.backend()):
            self.assertTrue(_nixl.NIXLTransport.supported())

    @parametrize("plugin", ["LIBFABRIC", "UCCL"])
    def test_plugin_without_ucx(self, plugin):
        with (
            patch.object(_Agent, "plugins", (plugin,)),
            patch.object(self, "plugin", plugin.lower()),
        ):
            self.test_transport_asyncio_put_get()
            first, second = self.make_transport_pair()
            first.send_notification(second.peer_id, b"x").wait()
            self.assertEqual(self._receive(second), [(first.peer_id, b"x")])
        for agent in _Agent.agents.values():
            self.assertEqual(list(agent.backends), [plugin])
            self.assertEqual(agent.registrations, [])

    def test_unavailable_plugin(self):
        with (
            patch.object(_nixl, "_load_backend", return_value=self.backend()),
            self.assertRaisesRegex(RuntimeError, "failed to create transport") as error,
        ):
            new_transport("nixl", plugin="missing")
        self.assertRegex(
            str(error.exception.__cause__), "plugin 'MISSING' is unavailable"
        )

    def test_refreshes_metadata_after_connect(self):
        first, second = self.make_transport_pair()
        first_agent = first._agent
        try:
            source = first.register_memory(torch.arange(8, dtype=torch.uint8))
            target_tensor = torch.zeros(8, dtype=torch.uint8)
            target = second.register_memory(target_tensor)
            descriptor = target.to_remote_buffer()
            remote = type(descriptor).deserialize(descriptor.serialize())

            self.assertEqual(first.write(source.to_view(2, 4), remote), 0)
            self.assertEqual(first.write(source.to_view(2, 4), remote), 0)
            self.assertEqual(target_tensor[:4], torch.arange(2, 6, dtype=torch.uint8))
            self.assertEqual(first._agent.released, 2)
        finally:
            first.close()
            second.close()
        self.assertEqual(first_agent.released, 2)

    def test_rejects_invalid_inputs_and_cleans_up(self):
        first, second = self.make_transport_pair()
        source = first.register_memory(torch.arange(8, dtype=torch.uint8))
        target = second.register_memory(torch.zeros(4, dtype=torch.uint8))
        with self.assertRaisesRegex(ValueError, "does not fit"):
            first.write(source.to_view(), target.to_remote_buffer())
        with self.assertRaisesRegex(TypeError, "local_buffer"):
            first.write(target.to_view(), target.to_remote_buffer())
        with self.assertRaisesRegex(ValueError, "outside"):
            source.to_view(9)

        first_agent = first._agent
        first.close()
        second.close()
        self.assertFalse(first.connected())
        self.assertEqual(first_agent.registrations, [])

    def test_timeout_retains_pending_transfer(self):
        first, second, source, remote = self.registered_pair(
            torch.arange(8, dtype=torch.uint8)
        )
        agent = first._agent
        with patch.object(agent, "transfer_state", "PROC"):
            work = first.write(
                source.to_view(),
                remote,
                async_op=True,
                timeout=0.001,
            )
            with self.assertRaises(TimeoutError):
                work.wait()
            self.assertFalse(work.is_completed())
            self.assertEqual(agent.released, 0)
            with self.assertRaises(TimeoutError):
                first.close(timeout=0.001)
            self.assertTrue(agent.registrations)
            self.assertIn(first, _nixl._live_transports)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                first.bind()
        first.close(timeout=1)
        self.assertTrue(work.is_completed())
        self.assertEqual(agent.registrations, [])
        self.assertEqual(agent.released, 1)
        self.assertNotIn(first, _nixl._live_transports)

    @parametrize("operation", ["read", "write", "read_async", "write_async"])
    def test_operation_timeout(self, operation):
        first, second, source, remote = self.registered_pair(
            torch.arange(8, dtype=torch.uint8)
        )
        view = (
            source.to_mutable_view()
            if operation.startswith("read")
            else source.to_view()
        )
        with patch.object(first._agent, "transfer_state", "PROC"):
            with self.assertRaises(TimeoutError):
                result = getattr(first, operation)(view, remote, timeout=0.001)
                if operation.endswith("_async"):
                    asyncio.run(result)
            self.assertTrue(first._pending)
            self.assertEqual(first._agent.released, 0)
        first.close()

    def test_ordinary_transfers_do_not_use_cuda_streams(self):
        first, second, memory, remote = self.registered_pair()
        with patch.object(
            first, "_cuda_stream", side_effect=AssertionError("used a CUDA stream")
        ):
            self.assertEqual(first.write(memory.to_view(), remote), 0)
            first.read(memory.to_mutable_view(), remote, async_op=True).wait()
        self.assertFalse(first._cuda_streams)

    def test_stream_transfers_after_close_raise(self):
        first, second, memory, remote = self.registered_pair()
        view, mutable_view = memory.to_view(), memory.to_mutable_view()
        first.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.write_stream(view, remote, stream=MagicMock())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.read_stream(mutable_view, remote, stream=MagicMock())
        self.assertFalse(first._cuda_streams)

    def test_native_setup_runs_on_calling_thread(self):
        first, second = self.make_transport_pair()
        self.assertFalse(hasattr(first, "_work_queue"))
        caller = threading.get_ident()
        original = first._agent.register_memory

        def register(*args, **kwargs):
            self.assertEqual(threading.get_ident(), caller)
            return original(*args, **kwargs)

        with patch.object(first._agent, "register_memory", side_effect=register):
            first.register_memory(torch.ones(8))

    def test_distinct_handles_for_overlapping_requests(self):
        first, second, source, remote = self.registered_pair()
        with patch.object(first._agent, "transfer_state", "PROC"):
            one = first.write(source.to_view(), remote, async_op=True)
            two = first.write(source.to_view(), remote, async_op=True)
            self.assertIsNot(one._handle, two._handle)
            self.assertEqual(len(first._pending), 2)
            self.assertFalse(one.is_completed())
            self.assertFalse(two.is_completed())
        two.wait()
        one.wait()
        self.assertEqual(first._agent.released, 2)
        self.assertFalse(first._pending)

    def test_asyncio_polling_and_future(self):
        first, second, source, remote = self.registered_pair()

        async def run():
            first._agent.transfer_state = "PROC"
            work = first.write(source.to_view(), remote, async_op=True)
            future = work.get_future()
            ready = asyncio.Event()
            future.add_done_callback(lambda _: ready.set())

            async def finish():
                await asyncio.sleep(0.01)
                first._agent.transfer_state = "DONE"

            task = asyncio.create_task(finish())
            await asyncio.wait_for(ready.wait(), 1)
            await task
            self.assertEqual(future.wait(), [])
            await wait_all([work])

        asyncio.run(run())

    def test_async_close_timeout_and_retry(self):
        first, second, source, remote = self.registered_pair()
        agent = first._agent

        async def run():
            with patch.object(agent, "transfer_state", "PROC"):
                work = first.write(source.to_view(), remote, async_op=True)
                with self.assertRaises(TimeoutError):
                    await first.close_async(timeout=0.001)
                self.assertTrue(agent.registrations)
                self.assertFalse(work.is_completed())
            await first.close_async()
            self.assertTrue(work.is_completed())
            self.assertFalse(agent.registrations)

        asyncio.run(run())

    def test_cancellation_retains_buffers(self):
        tensor = torch.ones(8)
        ref = weakref.ref(tensor)
        first, second, source, remote = self.registered_pair(tensor)

        async def run(memory):
            with patch.object(first._agent, "transfer_state", "PROC"):
                task = asyncio.create_task(first.write_async(memory.to_view(), remote))
                await asyncio.sleep(0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(first._pending)
                self.assertEqual(first._agent.released, 0)

        asyncio.run(run(source))
        del source, tensor
        gc.collect()
        self.assertIsNotNone(ref())
        first.close()
        gc.collect()
        self.assertIsNone(ref())

    def test_dropped_work_and_transport_retained_until_dma_completion(self):
        first, second, source, remote = self.registered_pair()
        with patch.object(first._agent, "transfer_state", "PROC"):
            work = first.write(source.to_view(), remote, async_op=True)
            ref = weakref.ref(work)
            del work
            gc.collect()
            self.assertIsNotNone(ref())
            self.assertIn(first, _nixl._live_transports)
        first.close()
        gc.collect()
        self.assertIsNone(ref())

    def test_concurrent_waiters_release_handle_once(self):
        first, second, source, remote = self.registered_pair()
        work = first.write(source.to_view(), remote, async_op=True)
        errors = []

        def wait():
            try:
                work.wait()
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=wait) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(first._agent.released, 1)

    def test_native_terminal_failure_is_released(self):
        first, second, source, remote = self.registered_pair()
        with patch.object(first._agent, "transfer_state", "ERR"):
            work = first.write(source.to_view(), remote, async_op=True)
            with self.assertRaisesRegex(RuntimeError, "NIXL transfer failed"):
                work.wait()
        self.assertTrue(work.is_completed())
        self.assertFalse(work.is_success())
        self.assertEqual(first._agent.released, 1)

    def test_cancelled_async_close_can_be_retried(self):
        first, second, source, remote = self.registered_pair()

        async def run():
            with patch.object(first._agent, "transfer_state", "PROC"):
                work = first.write(source.to_view(), remote, async_op=True)
                task = asyncio.create_task(first.close_async())
                await asyncio.sleep(0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(first._agent.registrations)
                self.assertFalse(work.is_completed())
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    first.register_memory(torch.ones(8))
            await first.close_async()
            self.assertTrue(work.is_completed())

        asyncio.run(run())

    def test_handle_release_failure_rejects_new_work_until_close(self):
        first, second, source, remote = self.registered_pair()
        agent = first._agent
        work = first.write(source.to_view(), remote, async_op=True)
        with patch.object(
            agent, "release_xfer_handle", side_effect=RuntimeError("release failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "release failed"):
                work.wait()
            self.assertTrue(work.is_completed())
            self.assertFalse(first._pending)
            self.assertEqual(len(first._transfers), 1)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                first.write(source.to_view(), remote)
        first.close()
        self.assertEqual(agent.released, 1)
        self.assertFalse(first._transfers)

    def test_native_cleanup_failure_can_be_retried(self):
        first, second = self.make_transport_pair()
        first.register_memory(torch.ones(8))
        first.register_memory(torch.ones(16))
        agent = first._agent
        original = agent.deregister_memory
        calls = 0

        def deregister(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("cleanup failed")
            return original(*args, **kwargs)

        with patch.object(agent, "deregister_memory", side_effect=deregister):
            with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                first.close()
            self.assertEqual(len(agent.registrations), 1)
            first.close()
        self.assertEqual(agent.registrations, [])
        self.assertEqual(calls, 3)

    @parametrize("state,length", [("DONE", None), ("ERR", None), ("DONE", 0)])
    def test_completed_work_does_not_require_transport_lock(self, state, length):
        first, second, source, remote = self.registered_pair()
        with patch.object(first._agent, "transfer_state", state):
            work = first.write(source.to_view(length=length), remote, async_op=True)
            self.assertTrue(work.is_completed())
        future = work.get_future()
        error = work.exception()
        locked, release = threading.Event(), threading.Event()

        def hold_lock():
            with first._operation_lock:
                locked.set()
                release.wait(5)

        thread = threading.Thread(target=hold_lock)
        thread.start()
        try:
            self.assertTrue(locked.wait(5))
            self.assertTrue(work.is_completed())
            self.assertEqual(work.is_success(), state == "DONE")
            self.assertIs(work.exception(), error)
            self.assertIs(work.get_future(), future)
            self.assertTrue(future.done())
            if state == "DONE":
                self.assertTrue(work.wait(timedelta(milliseconds=1)))
                self.assertEqual(future.wait(), [])
            else:
                with self.assertRaisesRegex(RuntimeError, "NIXL transfer failed: ERR"):
                    work.wait(timedelta(milliseconds=1))
                with self.assertRaisesRegex(RuntimeError, "NIXL transfer failed: ERR"):
                    future.wait()
            self.assertEqual(first._pending, {})
            self.assertEqual(first._transfers, {})
            self.assertEqual(first._agent.released, int(length != 0))
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())

    @parametrize("state", ["DONE", "ERR"])
    def test_completion_publication_waits_for_pending_cleanup(self, state):
        first, second, source, remote = self.registered_pair()
        entered, release = threading.Event(), threading.Event()
        results, errors = [], []

        class PausedPending(dict):
            def pop(self, key):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("pending cleanup was not released")
                return super().pop(key)

        with patch.object(first, "_pending", PausedPending()):
            with patch.object(first._agent, "transfer_state", state):
                work = first.write(source.to_view(), remote, async_op=True)

            def complete():
                try:
                    results.append(work.is_completed())
                except BaseException as error:
                    errors.append(error)

            thread = threading.Thread(target=complete)
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                self.assertIn(id(work), first._pending)
                self.assertEqual(first._agent.released, 1)
                self.assertFalse(work.is_completed())
                self.assertFalse(work._future_completed)
                self.assertIsNone(work._future)
            finally:
                release.set()
                thread.join(5)
                self.assertFalse(thread.is_alive())

            self.assertEqual(errors, [])
            self.assertEqual(results, [True])
            self.assertTrue(work.is_completed())
            future = work.get_future()
            self.assertTrue(future.done())
            if state == "DONE":
                self.assertEqual(future.wait(), [])
            else:
                with self.assertRaisesRegex(RuntimeError, "NIXL transfer failed: ERR"):
                    future.wait()
            self.assertEqual(first._pending, {})
            self.assertEqual(first._transfers, {})
            self.assertEqual(first._agent.released, 1)

    def test_async_poll_does_not_block_on_native_lock(self):
        first, second, source, remote = self.registered_pair()
        work = first.write(source.to_view(), remote, async_op=True)
        locked, release = threading.Event(), threading.Event()

        def hold_lock():
            with first._operation_lock:
                locked.set()
                release.wait(5)

        thread = threading.Thread(target=hold_lock)
        thread.start()
        try:
            self.assertTrue(locked.wait(5))
            self.assertFalse(work.is_completed())

            async def run():
                with self.assertRaises(TimeoutError):
                    await wait_all([work], timeout=0.001)

            asyncio.run(run())
            self.assertEqual(first._agent.released, 0)
        finally:
            release.set()
            thread.join(5)
        work.wait()
        self.assertEqual(first._agent.released, 1)

    @parametrize("timeout", [-1, float("nan"), float("inf")])
    def test_invalid_timeout(self, timeout):
        with (
            patch.object(_nixl, "_load_backend", return_value=self.backend()),
            self.assertRaises(ValueError),
        ):
            _nixl.NIXLTransport(timeout=timeout)
        first, second = self.make_transport_pair()
        with self.assertRaises(ValueError):
            first.bind(timeout=timeout)
        with self.assertRaises(ValueError):
            first.close(timeout=timeout)

    def test_backend_options(self):
        options = {"NET_DEVICES": "all"}
        with patch.object(_nixl, "_load_backend", return_value=self.backend()):
            with _nixl.NIXLTransport(
                backend_options=options, capture_telemetry=True
            ) as transport:
                self.assertEqual(transport._agent.backends["UCX"], options)
                self.assertTrue(transport._agent.config.capture_telemetry)
                options.clear()
                self.assertEqual(
                    transport._agent.backends["UCX"], {"NET_DEVICES": "all"}
                )

    def test_empty_view_and_replaced_storage(self):
        tensor = torch.ones(8)
        first, second, source, remote = self.registered_pair(tensor)
        self.assertEqual(first.write(source.to_view(0, 0), remote), 0)
        self.assertEqual(first._transfers, {})
        with self.assertRaises(TypeError):
            source.to_view(0.5)
        tensor.set_(torch.zeros(8))
        with self.assertRaisesRegex(RuntimeError, "storage was replaced"):
            first.write(source.to_view(), remote)

    def test_changed_remote_metadata_rebuilds_handle(self):
        first, second, source, remote = self.registered_pair()
        first.write(source.to_view(), remote)
        name, entries = json.loads(remote.metadata)
        updated = replace(
            remote, metadata=json.dumps((name, entries + entries)).encode()
        )
        first.write(source.to_view(), updated)
        self.assertEqual(first._agent.released, 2)
        self.assertFalse(first._transfers)

    def test_remote_slice_ranges(self):
        _, _, _, remote = self.registered_pair()
        part = remote.slice(2, 4).slice(1, 2)
        self.assertEqual((part.address, part.length), (remote.address + 3, 2))
        self.assertEqual(part.metadata, remote.metadata)
        self.assertEqual(remote.slice(remote.length).length, 0)

    def test_slice_unregistered_view(self):
        first, _, source, _ = self.registered_pair()
        view = source.to_view()
        first.unregister_memory(source)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            view.slice(1)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            view[1:]

    def connect_peers(self):
        first, second = self.make_transport_pair()
        with patch.object(_nixl, "_load_backend", return_value=self.backend()):
            third, fourth = (
                new_transport("nixl", agent_name=name, plugin=self.plugin, timeout=5)
                for name in ("third", "fourth")
            )
        self.addCleanup(fourth.close)
        self.addCleanup(third.close)
        self.assertEqual(first.connect(third.bind()), 0)
        source = first.register_memory(torch.arange(8, dtype=torch.uint8))
        targets = [torch.zeros(8, dtype=torch.uint8) for _ in range(3)]
        remotes = [
            peer.register_memory(target).to_remote_buffer()
            for peer, target in zip((second, third, fourth), targets)
        ]
        return first, source, targets, remotes

    def test_connects_multiple_peers(self):
        first, source, targets, remotes = self.connect_peers()
        with patch.object(_Agent, "transfer_state", "PROC"):
            work = first.write(source.to_view(), remotes[0], async_op=True)
            other = first.write(source.to_view(), remotes[1], async_op=True)
        work.wait()
        other.wait()
        self.assertEqual(first._peers, {"second", "third"})
        self.assertTrue(first.connected())
        self.assertEqual(first.connect(json.dumps(["third", []]).encode()), 0)
        self.assertEqual(first._peers, {"second", "third"})
        for remote in remotes[:2]:
            first.write(source.to_view(), remote)
        self.assertEqual(targets[0], torch.arange(8, dtype=torch.uint8))
        self.assertEqual(targets[1], targets[0])
        with self.assertRaisesRegex(ValueError, "connected peer"):
            first.write(source.to_view(), remotes[2])
        agent = first._agent
        first.close()
        self.assertFalse(agent.remote_metadata)

    def test_connect_rank_multiple_peers(self):
        with patch.object(_nixl, "_load_backend", return_value=self.backend()):
            transports = [
                new_transport("nixl", agent_name=f"rank{rank}", plugin=self.plugin)
                for rank in range(3)
            ]
        for transport in transports:
            self.addCleanup(transport.close)
        store = dist.HashStore()
        calls = [(0, 1), (0, 2), (1, 0), (2, 0)]
        with ThreadPoolExecutor(len(calls)) as pool:
            futures = [
                pool.submit(
                    transports[rank].connect_rank,
                    peer,
                    store=store,
                    rank=rank,
                    tag="nixl",
                    timeout=5,
                )
                for rank, peer in calls
            ]
            for future in futures:
                future.result(timeout=10)
        self.assertEqual(transports[0]._peers, {"rank1", "rank2"})
        source = transports[0].register_memory(torch.arange(8, dtype=torch.uint8))
        for transport in transports[1:]:
            target = torch.zeros(8, dtype=torch.uint8)
            remote = transport.register_memory(target).to_remote_buffer()
            transports[0].write(source.to_view(), remote)
            self.assertEqual(target, torch.arange(8, dtype=torch.uint8))
            self.assertEqual(transport._peers, {"rank0"})

    def test_mismatched_metadata_keeps_other_peer(self):
        first, source, targets, remotes = self.connect_peers()
        with patch.object(_Agent, "transfer_state", "PROC"):
            work = first.write(source.to_view(), remotes[0], async_op=True)
            wrong = replace(remotes[1], metadata=remotes[0].metadata)
            with self.assertRaisesRegex(ValueError, "different agent"):
                first.write(source.to_view(), wrong)
            self.assertIn("second", first._agent.remote_metadata)
            self.assertIn("second", first._remote_agents)
        work.wait()
        first.write(source.to_view(), remotes[0])
        self.assertEqual(targets[0], torch.arange(8, dtype=torch.uint8))

    def test_batch_issues_one_request_per_group(self):
        first, second = self.make_transport_pair()
        with patch.object(_nixl, "_load_backend", return_value=self.backend()):
            third = new_transport("nixl", agent_name="third", plugin=self.plugin)
        self.addCleanup(third.close)
        first.connect(third.bind())
        sources = [torch.arange(8, dtype=torch.uint8) + 8 * i for i in range(2)]
        dram, vram = (first.register_memory(s).to_view() for s in sources)
        # Another local memory type needs a descriptor list, so a request, of its own.
        vram._memory._registration.memory_type = "VRAM"
        targets = [torch.zeros(8, dtype=torch.uint8) for _ in range(3)]
        peers = (second, second, third)
        memories = [p.register_memory(t) for p, t in zip(peers, targets)]
        remotes = [memory.to_remote_buffer() for memory in memories]
        agent = first._agent
        load = patch.object(agent, "add_remote_agent", wraps=agent.add_remote_agent)
        start = patch.object(agent, "initialize_xfer", wraps=agent.initialize_xfer)
        with load as loads, start as starts:
            # One request spans two registrations on second, each with its metadata.
            first.write_batch(
                [
                    (dram[:4], remotes[0][4:]),
                    (dram[4:], remotes[1][:4]),
                    (vram[:4], remotes[0][:4]),
                    (dram, remotes[2]),
                    (vram[:0], remotes[1]),
                ]
            )
        self.assertEqual(first._pending, {})
        self.assertEqual(loads.call_count, 3)
        requests = [
            (call.args[3], call.args[1].memory_type, len(call.args[1].entries))
            for call in starts.call_args_list
        ]
        expected = [("second", "DRAM", 2), ("second", "VRAM", 1), ("third", "DRAM", 1)]
        self.assertEqual(requests, expected)
        self.assertEqual(targets[0], torch.cat([sources[1][:4], sources[0][:4]]))
        self.assertEqual(targets[1][:4], sources[0][4:])
        self.assertEqual(targets[1][4:].count_nonzero(), 0)
        self.assertEqual(targets[2], sources[0])

    def test_pending_batch_retains_every_view(self):
        first, second = self.make_transport_pair()
        memories = [first.register_memory(torch.ones(8)) for _ in range(2)]
        remote = second.register_memory(torch.zeros(16)).to_remote_buffer()
        pairs = [(m.to_view(), remote[32 * i :]) for i, m in enumerate(memories)]
        with patch.object(_Agent, "transfer_state", "PROC"):
            work = first.write_batch(pairs, async_op=True)
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                first.unregister_memory(memories[1])
        work.wait()
        first.unregister_memory(memories[1])

    @parametrize("rejected", ["second", "third"])
    def test_batch_rejected_request(self, rejected):
        first, source, targets, remotes = self.connect_peers()
        pairs = [(source.to_view(), remotes[0]), (source.to_view(), remotes[1])]
        initialize = first._agent.initialize_xfer

        def reject(operation, local, remote, remote_agent, **kwargs):
            if remote_agent == rejected:
                raise RuntimeError("initialize failed")
            return initialize(operation, local, remote, remote_agent, **kwargs)

        start = patch.object(first._agent, "initialize_xfer", side_effect=reject)
        with start as starts:
            if rejected == "second":
                # Nothing started, so the batch raises at submission.
                with self.assertRaisesRegex(RuntimeError, "initialize failed"):
                    first.write_batch(pairs, async_op=True)
            else:
                # The started request finishes before the batch reports the error.
                work = first.write_batch(pairs, async_op=True)
                with self.assertRaisesRegex(RuntimeError, "initialize failed"):
                    work.wait()
                self.assertTrue(work.is_completed())
        # Dispatch stops at the rejected request.
        self.assertEqual(starts.call_count, 1 if rejected == "second" else 2)
        written = torch.arange(8, dtype=torch.uint8) * (rejected == "third")
        self.assertEqual(targets[0], written)
        self.assertEqual(targets[1].count_nonzero(), 0)
        self.assertEqual((first._transfers, first._pending), ({}, {}))

    @parametrize("mode", ["raises", "error_state"])
    def test_batch_transfer_error_stops_dispatch(self, mode):
        first, source, targets, remotes = self.connect_peers()
        pairs = [(source.to_view(), remotes[0]), (source.to_view(), remotes[1])]
        agent = first._agent

        def fail_transfer(handle, notif_msg=b""):
            if mode == "raises":
                raise RuntimeError("transfer failed")
            return "ERR"

        with (
            patch.object(
                agent, "initialize_xfer", wraps=agent.initialize_xfer
            ) as starts,
            patch.object(agent, "transfer", side_effect=fail_transfer) as transfers,
            patch.object(
                agent, "check_xfer_state", side_effect=["PROC", "DONE"]
            ) as checks,
        ):
            work = first.write_batch(pairs, async_op=True)
            # Group 0 was posted; group 1 must not be prepared or posted.
            self.assertEqual(starts.call_count, 1)
            self.assertEqual(transfers.call_count, 1)
            expected = (
                "transfer failed" if mode == "raises" else "NIXL transfer failed: ERR"
            )
            with self.assertRaisesRegex(RuntimeError, expected):
                work.wait()
        self.assertTrue(work.is_completed())
        self.assertEqual(checks.call_count, 2 if mode == "raises" else 0)
        self.assertEqual(agent.released, 1)
        self.assertEqual(targets[1].count_nonzero(), 0)
        self.assertEqual((first._transfers, first._pending), ({}, {}))

    def test_batch_lock_wait_past_deadline_starts_nothing(self):
        first, source, targets, remotes = self.connect_peers()
        clock = SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now
        locked = first._locked

        @contextmanager
        def slow_lock(timeout):
            # The lock is acquired only after the batch's deadline has passed.
            clock.now = 1.0
            with locked(timeout):
                yield

        agent = first._agent
        start = patch.object(agent, "initialize_xfer", wraps=agent.initialize_xfer)
        with (
            patch.object(_api, "time", clock),
            patch.object(first, "_locked", slow_lock),
            start as starts,
        ):
            with self.assertRaisesRegex(TimeoutError, "before dispatch"):
                first.write_batch([(source.to_view(), remotes[0])], timeout=0.5)
        self.assertEqual(starts.call_count, 0)
        self.assertEqual(targets[0].count_nonzero(), 0)
        self.assertEqual((first._transfers, first._pending), ({}, {}))

    def test_batch_deadline_checked_before_each_group(self):
        first, source, targets, remotes = self.connect_peers()
        pairs = [(source.to_view(), remotes[0]), (source.to_view(), remotes[1])]
        clock = SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now
        agent = first._agent
        initialize = agent.initialize_xfer

        def expire_after_first(*args, **kwargs):
            handle = initialize(*args, **kwargs)
            clock.now = 1.0
            return handle

        with (
            patch.object(_api, "time", clock),
            patch.object(
                agent, "initialize_xfer", side_effect=expire_after_first
            ) as starts,
            patch.object(agent, "transfer_state", "PROC"),
        ):
            work = first.write_batch(pairs, async_op=True, timeout=0.5)
            self.assertEqual(starts.call_count, 1)
            self.assertFalse(work.is_completed())
        with self.assertRaisesRegex(TimeoutError, "before dispatch"):
            work.wait()
        self.assertTrue(work.is_completed())
        self.assertEqual(targets[1].count_nonzero(), 0)
        self.assertEqual((first._transfers, first._pending), ({}, {}))

        # Each group gets the remaining time rather than the initial timeout.
        clock.now = 0.0

        def advance_per_group(*args, **kwargs):
            clock.now += 0.3
            return initialize(*args, **kwargs)

        with (
            patch.object(_api, "time", clock),
            patch.object(agent, "initialize_xfer", side_effect=advance_per_group),
        ):
            work = first.write_batch(pairs, async_op=True, timeout=1.0)
        self.assertAlmostEqual(work._works[0]._timeout, 1.0)
        self.assertAlmostEqual(work._works[1]._timeout, 0.7)
        work.wait()

        # Expiring during remote metadata loading stops before starting anything.
        clock.now = 0.0
        add_remote = agent.add_remote_agent

        def expire_on_load(*args, **kwargs):
            result = add_remote(*args, **kwargs)
            clock.now = 1.0
            return result

        with (
            patch.object(_api, "time", clock),
            patch.object(
                agent, "add_remote_agent", side_effect=expire_on_load
            ) as loads,
            patch.object(agent, "initialize_xfer", wraps=initialize) as starts,
        ):
            with self.assertRaisesRegex(TimeoutError, "before dispatch"):
                first.write_batch(pairs, timeout=0.5)
        self.assertEqual(loads.call_count, 1)
        self.assertEqual(starts.call_count, 0)

    def test_prepared_batch_reuses_handles(self):
        first, second = self.make_transport_pair()
        with patch.object(_nixl, "_load_backend", return_value=self.backend()):
            third = new_transport("nixl", agent_name="third", plugin=self.plugin)
        self.addCleanup(third.close)
        first.connect(third.bind())
        sources = [torch.arange(8, dtype=torch.uint8) + 8 * i for i in range(2)]
        dram_mem = first.register_memory(sources[0])
        vram_mem = first.register_memory(sources[1])
        dram, vram = dram_mem.to_view(), vram_mem.to_view()
        vram._memory._registration.memory_type = "VRAM"
        targets = [torch.zeros(8, dtype=torch.uint8) for _ in range(3)]
        remotes = [
            peer.register_memory(t).to_remote_buffer()
            for peer, t in zip((second, second, third), targets)
        ]
        pairs = [
            (dram[:4], remotes[0][4:]),
            (dram[4:], remotes[1][:4]),
            (vram[:4], remotes[0][:4]),
            (dram, remotes[2]),
            (vram[:0], remotes[1]),
        ]

        def check_targets():
            self.assertEqual(targets[0], torch.cat([sources[1][:4], sources[0][:4]]))
            self.assertEqual(targets[1][:4], sources[0][4:])
            self.assertEqual(targets[1][4:].count_nonzero(), 0)
            self.assertEqual(targets[2], sources[0])

        agent = first._agent
        with (
            patch.object(
                agent, "add_remote_agent", wraps=agent.add_remote_agent
            ) as loads,
            patch.object(
                agent, "initialize_xfer", wraps=agent.initialize_xfer
            ) as starts,
            patch.object(agent, "transfer", wraps=agent.transfer) as posts,
        ):
            batch = first.prepare_write_batch(pairs)
            batch_ref = weakref.ref(batch)
            self.assertFalse(batch._state._finalizer.atexit)
            self.assertEqual(loads.call_count, 3)
            self.assertEqual(starts.call_count, 3)
            self.assertEqual(posts.call_count, 0)
            self.assertEqual(agent.released, 0)
            with self.assertRaisesRegex(TypeError, "read batch"):
                first.read_batch(batch)
            with self.assertRaisesRegex(TypeError, "does not belong"):
                second.write_batch(batch)

            # Submit 3 times (sync, async_op, asyncio) without rebuilding handles.
            self.assertEqual(first.write_batch(batch), 0)
            check_targets()

            for src in sources:
                src.add_(1)
            for tgt in targets:
                tgt.zero_()
            work = first.write_batch(batch, async_op=True)
            self.assertTrue(work.wait())
            check_targets()

            for src in sources:
                src.add_(1)
            for tgt in targets:
                tgt.zero_()
            asyncio.run(first.write_batch_async(batch))
            check_targets()

            self.assertEqual(loads.call_count, 3)
            self.assertEqual(starts.call_count, 3)
            self.assertEqual(posts.call_count, 9)
            self.assertEqual(agent.released, 0)
            self.assertEqual(len(first._transfers), 3)

            del batch
            gc.collect()
            self.assertIsNone(batch_ref())
            self.assertEqual(agent.released, 3)
            self.assertEqual((first._transfers, first._pending), ({}, {}))
            self.assertEqual(first._prepared_batches, set())
        first.unregister_memory(dram_mem)
        first.unregister_memory(vram_mem)

        read_target = torch.zeros(8, dtype=torch.uint8)
        read_mem = first.register_memory(read_target)
        rb = first.prepare_read_batch([(read_mem.to_mutable_view(), remotes[2])])
        with self.assertRaisesRegex(TypeError, "write batch"):
            first.write_batch(rb)
        self.assertEqual(first.read_batch(rb), 0)
        self.assertEqual(read_target, sources[0])
        read_target.zero_()
        asyncio.run(first.read_batch_async(rb))
        self.assertEqual(read_target, sources[0])
        # Unregistering any registration referenced by an idle batch (even when
        # multiple registrations are in the batch) releases and invalidates it.
        read_target2 = torch.zeros(8, dtype=torch.uint8)
        read_mem2 = first.register_memory(read_target2)
        rb_multi = first.prepare_read_batch(
            [
                (read_mem.to_mutable_view(), remotes[2]),
                (read_mem2.to_mutable_view(), remotes[2]),
            ]
        )
        first.unregister_memory(read_mem2)
        self.assertEqual(agent.released, 4)
        self.assertEqual(len(first._prepared_batches), 1)
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            first.read_batch(rb_multi)
        del rb_multi

        # Unregistering referenced memory releases idle prepared batches and invalidates them.
        first.unregister_memory(read_mem)
        self.assertEqual(agent.released, 5)
        self.assertEqual(first._prepared_batches, set())
        with self.assertRaisesRegex(RuntimeError, "unregistered"):
            first.read_batch(rb)
        del rb

        empty = first.prepare_write_batch([])
        empty_ref = weakref.ref(empty)
        self.assertEqual(len(first._prepared_batches), 1)
        self.assertEqual(first.write_batch(empty), 0)
        self.assertTrue(first.write_batch(empty, async_op=True).is_completed())
        asyncio.run(first.write_batch_async(empty))
        del empty
        gc.collect()
        self.assertIsNone(empty_ref())
        self.assertEqual(first._prepared_batches, set())

    def test_prepared_batch_resize_after_prepare_rejected(self):
        first, second = self.make_transport_pair()
        src = torch.arange(8, dtype=torch.uint8)
        dst = torch.zeros(8, dtype=torch.uint8)
        src_mem = first.register_memory(src)
        remote = second.register_memory(dst).to_remote_buffer()
        batch = first.prepare_write_batch([(src_mem.to_view(), remote)])
        src.resize_(16)
        with patch.object(
            first._agent, "transfer", wraps=first._agent.transfer
        ) as posts:
            with self.assertRaisesRegex(RuntimeError, "resized"):
                first.write_batch(batch)
            self.assertEqual(posts.call_count, 0)

    def test_prepared_batch_failed_post_not_posted_does_not_hang(self):
        first, source, targets, remotes = self.connect_peers()
        pairs = [(source.to_view(), remotes[0]), (source.to_view(), remotes[1])]
        agent = first._agent

        class nixlNotPostedError(Exception):
            pass

        batch = first.prepare_write_batch(pairs)
        batch_ref = weakref.ref(batch)
        with (
            patch.object(agent, "transfer", side_effect=RuntimeError("stale metadata")),
            patch.object(agent, "check_xfer_state", side_effect=nixlNotPostedError),
        ):
            work = first.write_batch(batch, async_op=True)
            with self.assertRaisesRegex(RuntimeError, "stale metadata"):
                work.wait(timedelta(seconds=1))
        self.assertTrue(work.is_completed())
        with self.assertRaisesRegex(RuntimeError, "batch failed"):
            first.write_batch(batch)
        del batch
        gc.collect()
        self.assertIsNone(batch_ref())
        self.assertEqual(agent.released, 2)
        self.assertEqual((first._transfers, first._pending), ({}, {}))

        # Failing inside a helper frame must not pin the batch via stored tracebacks
        # even while the failed Work remains alive.
        batch2 = first.prepare_write_batch(pairs)
        batch2_ref = weakref.ref(batch2)

        def submit_and_fail(prepared):
            return first.write_batch(prepared, async_op=True)

        caught: str | None = None
        with (
            patch.object(agent, "transfer", side_effect=RuntimeError("stale metadata")),
            patch.object(agent, "check_xfer_state", side_effect=nixlNotPostedError),
        ):
            work2 = submit_and_fail(batch2)
            try:
                work2.wait(timedelta(seconds=1))
            except RuntimeError as exc:
                caught = str(exc)
        self.assertEqual(caught, "stale metadata")
        del batch2
        gc.collect()
        self.assertIsNone(batch2_ref())
        self.assertEqual(agent.released, 4)
        self.assertEqual((first._transfers, first._pending), ({}, {}))
        self.assertTrue(work2.is_completed())

    def test_prepared_batch_in_flight_finalize_and_transport_close(self):
        first, source, targets, remotes = self.connect_peers()
        extra = first.register_memory(torch.arange(8, dtype=torch.uint8))
        pairs = [
            (source.to_view(), remotes[0]),
            (source.to_view(), remotes[1]),
            (extra.to_view()[:0], remotes[0]),
        ]
        batch = first.prepare_write_batch(pairs)
        batch_ref = weakref.ref(batch)
        agent = first._agent
        with (
            patch.object(agent, "transfer_state", "PROC"),
            patch.object(
                agent, "check_xfer_state", wraps=agent.check_xfer_state
            ) as checks,
        ):
            work = first.write_batch(batch, async_op=True)
            with self.assertRaisesRegex(RuntimeError, "in flight"):
                first.write_batch(batch)
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                first.unregister_memory(source)
            # Zero-length view is not in _pending, exercising the active-batch guard.
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                first.unregister_memory(extra)
            # Dropping the batch while in flight defers handle release until completion.
            del batch
            gc.collect()
            self.assertIsNone(batch_ref())
            self.assertEqual(agent.released, 0)
            self.assertEqual(len(first._transfers), 2)
            # Unrelated transport calls must not re-poll abandoned in-flight batches.
            checks_after_finalize = checks.call_count
            first.bind()
            self.assertEqual(checks.call_count, checks_after_finalize)
            # Polling work once does not double-poll through abandoned drain
            # (_BatchWork.is_completed short-circuits on the first pending work).
            self.assertFalse(work.is_completed())
            self.assertEqual(checks.call_count, checks_after_finalize + 1)
            with self.assertRaisesRegex(RuntimeError, "pending transfers"):
                first.unregister_memory(source)
        self.assertTrue(work.wait())
        self.assertEqual(agent.released, 2)
        self.assertEqual((first._transfers, first._pending), ({}, {}))
        self.assertEqual(first._prepared_batches, set())
        first.unregister_memory(extra)

        # Dropping a batch while the transport lock is held defers until lock exit.
        batch_locked = first.prepare_write_batch(pairs[:2])
        batch_locked_ref = weakref.ref(batch_locked)
        with first._locked(1):
            del batch_locked
            gc.collect()
            self.assertIsNone(batch_locked_ref())
            self.assertEqual(agent.released, 2)
        self.assertEqual(agent.released, 4)
        self.assertEqual(first._prepared_batches, set())

        # Transport close drains in-flight submits and releases live prepared batches.
        batch2 = first.prepare_write_batch(pairs[:2])
        with patch.object(agent, "transfer_state", "PROC"):
            work2 = first.write_batch(batch2, async_op=True)
        first.close()
        self.assertTrue(work2.is_completed())
        self.assertTrue(batch2._state._released)
        self.assertEqual(first._prepared_batches, set())
        self.assertEqual(agent.released, 6)
        self.assertEqual((first._transfers, first._pending), ({}, {}))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            first.write_batch(batch2)

    def test_prepared_batch_failures_and_timeout_zero(self):
        first, source, targets, remotes = self.connect_peers()
        pairs = [(source.to_view(), remotes[0]), (source.to_view(), remotes[1])]
        agent = first._agent
        initialize = agent.initialize_xfer

        def fail_second(operation, local, remote, remote_agent, **kwargs):
            if remote_agent == "third":
                raise RuntimeError("init failed")
            return initialize(operation, local, remote, remote_agent, **kwargs)

        with patch.object(agent, "initialize_xfer", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "init failed"):
                first.prepare_write_batch(pairs)
        self.assertEqual(agent.released, 1)
        self.assertEqual(first._transfers, {})
        self.assertEqual(first._prepared_batches, set())

        # timeout=0 on prepare raises cleanly without leaking handles.
        with self.assertRaisesRegex(TimeoutError, "during prepare"):
            first.prepare_write_batch(pairs, timeout=0)
        self.assertEqual(first._transfers, {})
        self.assertEqual(first._prepared_batches, set())

        # Pre-dispatch timeout=0 raises without breaking the prepared batch.
        batch = first.prepare_write_batch(pairs)
        batch_ref = weakref.ref(batch)
        with self.assertRaisesRegex(TimeoutError, "before dispatch"):
            first.write_batch(batch, timeout=0)
        self.assertEqual(first.write_batch(batch), 0)
        del batch
        gc.collect()
        self.assertIsNone(batch_ref())
        self.assertEqual(agent.released, 3)

        # Release failure during finalization warns, latches closing, and retries on close().
        batch2 = first.prepare_write_batch(pairs)
        batch2_ref = weakref.ref(batch2)
        orig_release = agent.release_xfer_handle
        calls = 0

        def fail_second_release(handle):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("release failed")
            return orig_release(handle)

        with (
            patch.object(agent, "release_xfer_handle", side_effect=fail_second_release),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            del batch2
            gc.collect()
        self.assertIsNone(batch2_ref())
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, RuntimeWarning)
        self.assertIn("closing", str(caught[0].message))
        self.assertIn("close()", str(caught[0].message))
        self.assertTrue(first._closing)
        self.assertIn(first, _nixl._live_transports)
        self.assertEqual(agent.released, 4)
        first.close()
        self.assertTrue(first._closed)
        self.assertEqual(agent.released, 5)
        self.assertNotIn(first, _nixl._live_transports)

    def test_batch_checks_metadata_before_dispatch(self):
        first, source, targets, remotes = self.connect_peers()
        view = source.to_view()
        wrong = replace(remotes[1], metadata=remotes[0].metadata)
        with self.assertRaisesRegex(ValueError, "different agent"):
            first.write_batch([(view, remotes[0]), (view, wrong)])
        self.assertEqual(targets[0].count_nonzero(), 0)

    def test_peer_validation(self):
        first, second, source, remote = self.registered_pair()
        with self.assertRaisesRegex(ValueError, "connected peer"):
            first.write(source.to_view(), replace(remote, agent_name="other"))
        with self.assertRaisesRegex(ValueError, "different agent"):
            first.write(
                source.to_view(),
                replace(remote, metadata=json.dumps(("other", [])).encode()),
            )
        self.assertEqual(first._transfers, {})

        self.assertNotIn("other", first._agent.remote_metadata)

    @parametrize("failure", ["dispatch", "query"])
    def test_error_drains_before_releasing_transfer(self, failure):
        first, second, source, remote = self.registered_pair(
            torch.arange(8, dtype=torch.uint8)
        )
        error = RuntimeError(f"{failure} failed")
        states = ["PROC", "DONE"] if failure == "dispatch" else [error, "PROC", "DONE"]
        with (
            patch.object(
                first._agent,
                "transfer",
                side_effect=error if failure == "dispatch" else None,
                return_value="PROC",
            ),
            patch.object(first._agent, "check_xfer_state", side_effect=states) as check,
            self.assertRaisesRegex(RuntimeError, f"{failure} failed"),
        ):
            first.write(source.to_view(), remote, async_op=True).wait()
        self.assertEqual(check.call_count, len(states))
        self.assertEqual(first._agent.released, 1)
        self.assertEqual(first._transfers, {})

    def test_transfer_notification_sent_without_waiting(self):
        first, second, source, remote = self.registered_pair()
        with patch.object(_Agent, "transfer_state", "PROC"):
            work = first.write(
                source.to_view(), remote, async_op=True, notification=b"x"
            )
            self.assertEqual(second.wait_notifications(timeout=0), [])
        # Nobody waits on the write: the transport's progress thread must check
        # it so that the notification is sent.
        self.assertEqual(self._receive(second), [(first.peer_id, b"x")])
        self.assertTrue(work.wait(timedelta(seconds=30)))

    def test_cancel_notification_wait_while_transport_is_busy(self):
        first, second = self.make_transport_pair()
        first.send_notification(second.peer_id, b"kept").wait()
        started, release, drained = (threading.Event() for _ in range(3))
        poll = second._agent.get_new_notifs

        def bind():
            started.set()
            release.wait(5)
            return b"metadata"

        def drain(**kwargs):
            batch = poll(**kwargs)
            self.assertEqual(batch, {first.peer_id: [b"kept"]})
            drained.set()
            return batch

        async def run():
            waiter = asyncio.create_task(second.wait_notifications_async(timeout=30))
            await asyncio.sleep(0)  # Start the wait while bind owns the lock.
            self.assertEqual(await second.wait_notifications_async(timeout=0), [])
            release.set()
            # Cancel after the native poll and before the asyncio waiter resumes.
            self.assertTrue(drained.wait(5))
            waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch.object(second._agent, "get_agent_metadata", side_effect=bind),
            patch.object(second._agent, "get_new_notifs", side_effect=drain),
        ):
            owner = executor.submit(second.bind)
            try:
                self.assertTrue(started.wait(5))
                asyncio.run(run())
            finally:
                release.set()
            self.assertEqual(owner.result(), b"metadata")
        # A later native failure cannot hide the already-staged message.
        with patch.object(
            second._agent, "get_new_notifs", side_effect=RuntimeError("poll failed")
        ) as failed_poll:
            self.assertEqual(
                second.wait_notifications(timeout=0), [(first.peer_id, b"kept")]
            )
            failed_poll.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "poll failed"):
                second.wait_notifications(timeout=0)
        self.assertEqual(second.wait_notifications(timeout=0), [])

    def test_sync_wait_claims_batch_staged_during_backoff(self):
        sender, receiver = self.make_transport_pair()

        def stage_on_wake(timeout):
            sender.send_notification(receiver.peer_id, b"staged").wait()
            receiver._stage_notifications()

        with (
            patch.object(receiver._progress_cv, "wait", side_effect=stage_on_wake),
            patch.object(
                receiver._agent,
                "get_new_notifs",
                wraps=receiver._agent.get_new_notifs,
            ) as poll,
        ):
            self.assertEqual(
                receiver.wait_notifications(timeout=5), [(sender.peer_id, b"staged")]
            )
        self.assertEqual(poll.call_count, 2)  # Initial empty poll and staging.

    def test_staged_poll_error_lifetime(self):
        _, receiver = self.make_transport_pair()

        def fail_poll(agent, **kwargs):
            raise RuntimeError("native poll failed")

        agent_ref = weakref.ref(_Agent.agents.pop(receiver.peer_id))
        with patch.object(_Agent, "get_new_notifs", fail_poll):
            receiver._async_poll_requested = True
            receiver.bind()  # The polling error belongs to the receiver.
            with self.assertRaisesRegex(RuntimeError, "native poll failed"):
                asyncio.run(receiver.wait_notifications_async(timeout=0))
            receiver._async_poll_requested = True
            receiver.bind()  # Nobody consumes this error before close.
        receiver.close()
        gc.collect()
        self.assertIsNone(agent_ref())

    def test_work_poll_services_a_contended_notification_wait(self):
        receiver, sender, memory, remote = self.registered_pair()
        with patch.object(receiver._agent, "transfer_state", "PROC"):
            work = receiver.write(memory.to_view(), remote, async_op=True)
        sender.send_notification(receiver.peer_id, b"work").wait()
        entered, release = threading.Event(), threading.Event()

        def check(handle):
            entered.set()
            self.assertTrue(release.wait(5))
            return "DONE"

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch.object(receiver._agent, "check_xfer_state", side_effect=check),
        ):
            owner = executor.submit(work._poll)
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(
                    asyncio.run(receiver.wait_notifications_async(timeout=0.01)), []
                )
                self.assertFalse(owner.done())
            finally:
                release.set()
            self.assertTrue(owner.result(timeout=5))
        with patch.object(receiver._agent, "get_new_notifs") as poll:
            self.assertEqual(
                receiver.wait_notifications(timeout=0), [(sender.peer_id, b"work")]
            )
            poll.assert_not_called()

    def test_cancelled_notification_waiter_releases_wakeup_slot(self):
        sender, receiver = self.make_transport_pair()
        sender.send_notification(receiver.peer_id, b"kept").wait()

        entered, release = threading.Event(), threading.Event()

        def metadata():
            entered.set()
            self.assertTrue(release.wait(10))
            return b"metadata"

        async def run(owner):
            def wait():
                return asyncio.create_task(
                    receiver.wait_notifications_async(timeout=30)
                )

            first = wait()
            await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first

            loop = asyncio.get_running_loop()
            # Suppress the followers' polling timers. Only the owner's callback
            # can now make the designated waiter runnable.
            with patch.object(loop, "call_later"):
                followers = [wait(), wait()]
                await asyncio.sleep(0)
                with patch.object(
                    loop, "call_soon_threadsafe", wraps=loop.call_soon_threadsafe
                ) as wake:
                    release.set()
                    self.assertEqual(owner.result(timeout=5), b"metadata")
                    self.assertEqual(wake.call_count, 1)
            done, pending = await asyncio.wait(
                followers, timeout=1, return_when=asyncio.FIRST_COMPLETED
            )
            self.assertEqual(done, {followers[0]})
            self.assertEqual(followers[0].result(), [(sender.peer_id, b"kept")])
            follower = pending.pop()
            follower.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await follower
            self.assertEqual(await receiver.wait_notifications_async(timeout=0), [])

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch.object(receiver._agent, "get_agent_metadata", side_effect=metadata),
        ):
            owner = executor.submit(receiver.bind)
            try:
                self.assertTrue(entered.wait(5))
                asyncio.run(run(owner))
            finally:
                release.set()

    def test_close_fails_pending_async_notification_wait(self):
        _, receiver = self.make_transport_pair()

        async def run():
            waiter = asyncio.create_task(
                receiver.wait_notifications_async(timeout=0.05)
            )
            await asyncio.sleep(0)
            # A timed-out close still rejects pending waits.
            with self.assertRaises(TimeoutError):
                await receiver.close_async(timeout=0)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                await waiter

        with ThreadPoolExecutor(max_workers=1) as owner:
            owner.submit(receiver._operation_lock.acquire).result()
            try:
                asyncio.run(run())
            finally:
                owner.submit(receiver._operation_lock.release).result()

    def test_one_blocked_waiter_polls_and_close_fails_all(self):
        first, second = self.make_transport_pair()
        drain = second._drain_notifications
        drains = []
        entered = threading.Event()
        polled = threading.Event()
        start = 0

        def record():
            nonlocal start
            drain()
            drains.append(threading.current_thread())
            if not entered.is_set() and len(set(drains)) == 4:
                start = len(drains)
                entered.set()
            if entered.is_set() and len(drains) >= start + 40:
                polled.set()

        errors = []

        def blocked():
            try:
                second.wait_notifications(timeout=30)
            except RuntimeError as error:
                errors.append(error)

        with patch.object(second, "_drain_notifications", record):
            waiters = [threading.Thread(target=blocked) for _ in range(4)]
            for waiter in waiters:
                waiter.start()
            self.assertTrue(entered.wait(30))
            self.assertTrue(polled.wait(30))
            self.assertEqual(len(set(drains[start:])), 1)
            second.close()
            for waiter in waiters:
                waiter.join(30)
                self.assertFalse(waiter.is_alive())
        self.assertEqual([str(error) for error in errors], ["transport is closed"] * 4)


if __name__ == "__main__":
    run_tests()
