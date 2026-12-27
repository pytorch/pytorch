# Owner(s): ["module: accelerator"]

import unittest
from unittest.mock import MagicMock, patch

import torch
from torch.testing._internal.common_utils import run_tests


class TestAcceleratorSynchronizeLazyInit(unittest.TestCase):
    def _lazy_backend(self, initialized):
        module = MagicMock()
        module.is_initialized.return_value = initialized
        return module

    def test_synchronize_does_not_initialize_uninitialized_lazy_backend(self):
        fake_module = self._lazy_backend(False)
        with (
            patch.object(
                torch._C,
                "_accelerator_getAccelerator",
                return_value=torch.device("cuda"),
            ),
            patch.object(torch, "get_device_module", return_value=fake_module),
            patch.object(
                torch._C,
                "_accelerator_getDeviceIndex",
                side_effect=AssertionError(
                    "current_device_index initialized the backend"
                ),
            ) as get_index,
            patch.object(torch._C, "_accelerator_synchronizeDevice") as sync_device,
        ):
            for device in (
                None,
                "cuda",
                torch.device("cuda"),
                torch.accelerator.current_accelerator(),
            ):
                torch.accelerator.synchronize(device)
            get_index.assert_not_called()
            sync_device.assert_not_called()
            fake_module.is_initialized.assert_called()

    def test_synchronize_uses_current_index_once_initialized(self):
        fake_module = self._lazy_backend(True)
        with (
            patch.object(
                torch._C,
                "_accelerator_getAccelerator",
                return_value=torch.device("cuda"),
            ),
            patch.object(torch, "get_device_module", return_value=fake_module),
            patch.object(
                torch._C, "_accelerator_getDeviceIndex", return_value=0
            ) as get_index,
            patch.object(torch._C, "_accelerator_synchronizeDevice") as sync_device,
        ):
            torch.accelerator.synchronize()
            get_index.assert_called_once_with()
            sync_device.assert_called_once_with(0)

    def test_synchronize_with_explicit_index_skips_current_index(self):
        with (
            patch.object(
                torch._C,
                "_accelerator_getDeviceIndex",
                side_effect=AssertionError("should not query current index"),
            ) as get_index,
            patch.object(torch._C, "_accelerator_synchronizeDevice") as sync_device,
        ):
            torch.accelerator.synchronize(0)
            torch.accelerator.synchronize("cuda:0")
            get_index.assert_not_called()
            self.assertEqual(sync_device.call_count, 2)
            sync_device.assert_called_with(0)

    def test_synchronize_still_rejects_mismatched_device_type(self):
        fake_module = self._lazy_backend(False)
        with (
            patch.object(
                torch._C,
                "_accelerator_getAccelerator",
                return_value=torch.device("cuda"),
            ),
            patch.object(torch, "get_device_module", return_value=fake_module),
            patch.object(torch._C, "_accelerator_synchronizeDevice") as sync_device,
        ):
            with self.assertRaisesRegex(
                ValueError, "doesn't match the current accelerator"
            ):
                torch.accelerator.synchronize("cpu")
            sync_device.assert_not_called()


if __name__ == "__main__":
    run_tests()
