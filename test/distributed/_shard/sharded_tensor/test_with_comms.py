# Owner(s): ["oncall: distributed"]

from unittest import mock

import torch.distributed as dist

from torch.testing._internal.common_distributed import TEST_SKIPS
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.testing._internal.distributed._shard.sharded_tensor import with_comms


class _FakeDeviceModule:
    def __init__(self, device_count, available=True):
        self._device_count = device_count
        self._available = available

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


def _run(fake, backend_available=True, device_count=4, **decorator_kwargs):
    wrapper = with_comms(**decorator_kwargs)(lambda self: self.body())
    with (
        mock.patch.object(dist, "is_backend_available", return_value=backend_available),
        mock.patch(
            "torch.get_device_module",
            return_value=_FakeDeviceModule(device_count),
        ),
    ):
        wrapper(fake)


class TestWithCommsContract(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_resolves_backend_from_device_type(self):
        fake = _FakeShardedTensorTest("gloo")
        _run(fake, init_rpc=False)
        fake.init_comms.assert_called_once_with(init_rpc=False, backend="gloo")
        fake.destroy_comms.assert_called_once_with(destroy_rpc=False)
        self.assertEqual(fake.body_calls, 1)

    def test_explicit_backend_overrides_device_default(self):
        fake = _FakeShardedTensorTest("gloo")
        _run(fake, init_rpc=False, backend="custom_backend")
        fake.init_comms.assert_called_once_with(
            init_rpc=False, backend="custom_backend"
        )

    def test_missing_default_backend_skips(self):
        fake = _FakeShardedTensorTest(ValueError("no default backend"))
        with self.assertRaises(SystemExit) as ctx:
            _run(fake, init_rpc=False)
        self.assertEqual(
            ctx.exception.code, TEST_SKIPS["backend_unavailable"].exit_code
        )
        fake.init_comms.assert_not_called()
        self.assertEqual(fake.body_calls, 0)

    def test_unavailable_backend_skips(self):
        fake = _FakeShardedTensorTest("nccl")
        with self.assertRaises(SystemExit) as ctx:
            _run(fake, init_rpc=False, backend_available=False)
        self.assertEqual(
            ctx.exception.code, TEST_SKIPS["backend_unavailable"].exit_code
        )
        fake.init_comms.assert_not_called()

    def test_counts_the_variants_devices(self):
        fake = _FakeShardedTensorTest("nccl")
        with self.assertRaises(SystemExit) as ctx:
            _run(fake, init_rpc=False, device_count=fake.world_size - 1)
        self.assertEqual(
            ctx.exception.code,
            TEST_SKIPS[f"multi-device-{fake.world_size}"].exit_code,
        )
        fake.init_comms.assert_not_called()

    def test_enough_devices_run_the_body(self):
        fake = _FakeShardedTensorTest("nccl")
        _run(fake, init_rpc=False, device_count=fake.world_size)
        fake.init_comms.assert_called_once_with(init_rpc=False, backend="nccl")
        self.assertEqual(fake.body_calls, 1)


if __name__ == "__main__":
    run_tests()
