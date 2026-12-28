# Owner(s): ["oncall: distributed"]

from unittest import mock

import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import TEST_SKIPS
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.testing._internal.distributed._shard.sharded_tensor import (
    ShardedTensorTestBase,
    with_comms,
)


class _FakeDeviceModule:
    def __init__(self, device_count, available=True):
        self._device_count = device_count
        self._available = available
        self.set_device = mock.Mock()

    def is_available(self):
        return self._available

    def device_count(self):
        return self._device_count


class _FakeShardedTensorTest:
    """Minimal stand-in for ShardedTensorTestBase, enough for with_comms."""

    world_size = 4
    device_type = "cuda"

    def __init__(self, backend):
        self._backend = backend
        self.init_comms = mock.Mock()
        self.destroy_comms = mock.Mock()
        self.body_calls = 0

    def backend(self, device_type):
        if isinstance(self._backend, Exception):
            raise self._backend
        return self._backend

    def body(self):
        self.body_calls += 1


class _FakeInitPgCase:
    """Minimal stand-in for ShardedTensorTestBase, enough for init_pg."""

    world_size = 4
    rank = 2
    file_name = "/tmp/rendezvous"
    device_type = "cuda"

    def __init__(self, backend):
        self._backend = backend
        self.init_rpc = mock.Mock()

    def backend(self, device_type):
        if isinstance(self._backend, Exception):
            raise self._backend
        return self._backend

    def init_pg(self, backend=None):
        return ShardedTensorTestBase.init_pg(self, backend=backend)

    def init_comms(self, init_rpc=True, backend=None):
        return ShardedTensorTestBase.init_comms(
            self, init_rpc=init_rpc, backend=backend
        )


class _FakeLegacyInitPgCase:
    """Stand-in for a non-instantiated ShardedTensorTestBase subclass.

    Legacy subclasses that do not call ``instantiate_device_type_tests``
    (e.g. ``TestDistributedCheckpointing`` in
    ``test/distributed/checkpoint/test_checkpoint.py`` and
    ``TestShardedTensorBinaryOps`` in
    ``test/distributed/_shard/sharded_tensor/ops/test_binary_cmp.py``) have no
    ``device_type`` attribute, so ``getattr(self, "device_type", None)`` is None.
    """

    world_size = 4
    rank = 2
    file_name = "/tmp/rendezvous"

    def backend(self, device_type):
        raise AssertionError("legacy callers must not resolve a backend")


def _call_comms(fake, **decorator_kwargs):
    with_comms(**decorator_kwargs)(lambda self: self.body())(fake)


class TestWithCommsContract(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_resolves_backend_from_device_type(self):
        fake = _FakeShardedTensorTest("nccl")
        device_module = _FakeDeviceModule(fake.world_size)
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=True
            ) as m_avail,
            mock.patch("torch.get_device_module", return_value=device_module) as m_dev,
        ):
            _call_comms(fake, init_rpc=False)
        m_avail.assert_called_once_with("nccl")
        m_dev.assert_called_once_with(fake.device_type)
        fake.init_comms.assert_called_once_with(init_rpc=False, backend="nccl")
        fake.destroy_comms.assert_called_once_with(destroy_rpc=False)
        self.assertEqual(fake.body_calls, 1)

    def test_explicit_backend_is_ignored_without_override(self):
        fake = _FakeShardedTensorTest("nccl")
        device_module = _FakeDeviceModule(fake.world_size)
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=True
            ) as m_avail,
            mock.patch("torch.get_device_module", return_value=device_module) as m_dev,
        ):
            _call_comms(fake, init_rpc=False, backend="custom_backend")
        m_avail.assert_called_once_with("nccl")
        m_dev.assert_called_once_with(fake.device_type)
        fake.init_comms.assert_called_once_with(init_rpc=False, backend="nccl")

    def test_explicit_backend_override_opt_in(self):
        fake = _FakeShardedTensorTest("nccl")
        device_module = _FakeDeviceModule(fake.world_size)
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=True
            ) as m_avail,
            mock.patch("torch.get_device_module", return_value=device_module) as m_dev,
        ):
            _call_comms(
                fake, init_rpc=False, backend="custom_backend", backend_override=True
            )
        m_avail.assert_called_once_with("custom_backend")
        m_dev.assert_called_once_with(fake.device_type)
        fake.init_comms.assert_called_once_with(
            init_rpc=False, backend="custom_backend"
        )

    def test_backend_override_requires_backend(self):
        with self.assertRaisesRegex(ValueError, "requires an explicit backend"):
            with_comms(init_rpc=False, backend_override=True)

    def test_missing_default_backend_skips(self):
        fake = _FakeShardedTensorTest(ValueError("no default backend"))
        code = TEST_SKIPS["backend_unavailable"].exit_code
        with (
            mock.patch.object(dist, "is_backend_available") as m_avail,
            mock.patch("torch.get_device_module") as m_dev,
            self.assertRaisesRegex(SystemExit, f"^{code}$"),
        ):
            _call_comms(fake, init_rpc=False)
        m_avail.assert_not_called()
        m_dev.assert_not_called()
        fake.init_comms.assert_not_called()
        self.assertEqual(fake.body_calls, 0)

    def test_unavailable_backend_skips(self):
        fake = _FakeShardedTensorTest("nccl")
        code = TEST_SKIPS["backend_unavailable"].exit_code
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=False
            ) as m_avail,
            mock.patch("torch.get_device_module") as m_dev,
            self.assertRaisesRegex(SystemExit, f"^{code}$"),
        ):
            _call_comms(fake, init_rpc=False)
        m_avail.assert_called_once_with("nccl")
        m_dev.assert_not_called()
        fake.init_comms.assert_not_called()

    def test_counts_the_variants_devices(self):
        fake = _FakeShardedTensorTest("nccl")
        device_module = _FakeDeviceModule(fake.world_size - 1)
        code = TEST_SKIPS[f"multi-device-{fake.world_size}"].exit_code
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=True
            ) as m_avail,
            mock.patch("torch.get_device_module", return_value=device_module) as m_dev,
            self.assertRaisesRegex(SystemExit, f"^{code}$"),
        ):
            _call_comms(fake, init_rpc=False)
        m_avail.assert_called_once_with("nccl")
        m_dev.assert_called_once_with(fake.device_type)
        fake.init_comms.assert_not_called()


class TestInitPgContract(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_resolves_backend_and_binds_rank(self):
        fake = _FakeInitPgCase("nccl")
        device_module = _FakeDeviceModule(fake.world_size)
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=True
            ) as m_avail,
            mock.patch.object(dist, "init_process_group") as m_init,
            mock.patch("torch.get_device_module", return_value=device_module) as m_dev,
        ):
            ShardedTensorTestBase.init_pg(fake)
        m_avail.assert_called_once_with("nccl")
        m_dev.assert_called_once_with(fake.device_type)
        device_module.set_device.assert_called_once_with(fake.rank)
        self.assertEqual(m_init.call_args.kwargs["backend"], "nccl")
        self.assertEqual(m_init.call_args.kwargs["world_size"], fake.world_size)
        self.assertEqual(m_init.call_args.kwargs["rank"], fake.rank)
        self.assertEqual(
            m_init.call_args.kwargs["init_method"], f"file://{fake.file_name}"
        )

    def test_explicit_gloo_backend_skips_device_binding(self):
        fake = _FakeInitPgCase("nccl")
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=True
            ) as m_avail,
            mock.patch.object(dist, "init_process_group") as m_init,
            mock.patch("torch.get_device_module") as m_dev,
        ):
            ShardedTensorTestBase.init_pg(fake, backend="gloo")
        m_avail.assert_called_once_with("gloo")
        m_dev.assert_not_called()
        self.assertEqual(m_init.call_args.kwargs["backend"], "gloo")

    def test_unavailable_backend_raises(self):
        fake = _FakeInitPgCase("nccl")
        with (
            mock.patch.object(dist, "is_backend_available", return_value=False),
            mock.patch.object(dist, "init_process_group") as m_init,
            self.assertRaisesRegex(RuntimeError, "Backend nccl not supported"),
        ):
            ShardedTensorTestBase.init_pg(fake)
        m_init.assert_not_called()

    def test_legacy_caller_defaults_to_nccl(self):
        fake = _FakeLegacyInitPgCase()
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=True
            ) as m_avail,
            mock.patch.object(dist, "init_process_group") as m_init,
            mock.patch("torch.get_device_module") as m_dev,
            mock.patch.object(torch.accelerator, "is_available", return_value=True),
            mock.patch.object(torch.accelerator, "set_device_index") as m_set,
        ):
            ShardedTensorTestBase.init_pg(fake)
        m_avail.assert_called_once_with("nccl")
        m_dev.assert_not_called()
        m_set.assert_called_once_with(fake.rank)
        self.assertEqual(m_init.call_args.kwargs["backend"], "nccl")

    def test_missing_default_backend_raises_runtime_error(self):
        fake = _FakeInitPgCase(ValueError("no default backend"))
        with (
            mock.patch.object(dist, "is_backend_available") as m_avail,
            mock.patch.object(dist, "init_process_group") as m_init,
            self.assertRaisesRegex(RuntimeError, "No default backend for device cuda!"),
        ):
            ShardedTensorTestBase.init_pg(fake)
        m_avail.assert_not_called()
        m_init.assert_not_called()

    def test_init_comms_resolves_backend_from_device_type(self):
        fake = _FakeInitPgCase("nccl")
        device_module = _FakeDeviceModule(fake.world_size)
        with (
            mock.patch.object(
                dist, "is_backend_available", return_value=True
            ) as m_avail,
            mock.patch.object(dist, "init_process_group") as m_init,
            mock.patch("torch.get_device_module", return_value=device_module) as m_dev,
        ):
            fake.init_comms(init_rpc=False)
        fake.init_rpc.assert_not_called()
        m_avail.assert_called_once_with("nccl")
        m_dev.assert_called_once_with(fake.device_type)
        device_module.set_device.assert_called_once_with(fake.rank)
        self.assertEqual(m_init.call_args.kwargs["backend"], "nccl")


if __name__ == "__main__":
    run_tests()
