# Owner(s): ["oncall: distributed"]

from unittest import mock

import torch
import torch.distributed as dist
from torch.distributed._backends.fake import _register_fake_backend
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestFakeBackendDevices(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _registered_devices(self, privateuse1_name):
        with (
            mock.patch.dict(dist.Backend.backend_capability),
            mock.patch.dict(dist.Backend.default_device_backend_map),
            mock.patch.dict(dist.Backend._plugins),
            mock.patch.object(
                torch._C, "_get_privateuse1_backend_name", return_value=privateuse1_name
            ),
        ):
            _register_fake_backend()
            return list(dist.Backend.backend_capability[dist.Backend.FAKE])

    def test_renamed_privateuse1_backend_is_registered(self):
        self.assertIn("foo", self._registered_devices("foo"))

    def test_default_privateuse1_name_is_not_registered(self):
        self.assertEqual(
            self._registered_devices("privateuseone"), ["cpu", "cuda", "hpu", "xpu"]
        )


if __name__ == "__main__":
    run_tests()
