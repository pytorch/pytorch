# Owner(s): ["module: functorch"]

import os
import tempfile
from unittest.mock import MagicMock, patch

import torch
from torch._functorch import benchmark_utils
from torch.profiler import ProfilerActivity
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class _FakeProf:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def export_chrome_trace(self, filename: str) -> None:
        with open(filename, "w") as handle:
            handle.write('{"traceEvents":[]}')


def _expected_sync_count(num_runs: int = 1) -> int:
    # dump_chrome_trace: 5 warmup + num_runs timed + 1 pre-profile + num_runs profiled
    return 5 + num_runs + 1 + num_runs


def _other_accelerator_type(device_type: str) -> str:
    return "xpu" if device_type == "cuda" else "cuda"


class TestFunctorchBenchmarkUtils(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _mock_accelerator(self, acc_type: str):
        return patch.object(
            torch.accelerator,
            "current_accelerator",
            return_value=type("Acc", (), {"type": acc_type})(),
        )

    def _dump(self, device, devices=None, num_runs=1, acc_type=None):
        device_type = torch.device(device).type
        if acc_type is None:
            acc_type = device_type
        calls: list[object] = []

        def fake_sync(sync_device=None, /):
            calls.append(sync_device)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(benchmark_utils, "profile", return_value=_FakeProf()),
            patch.object(torch.accelerator, "is_available", return_value=True),
            self._mock_accelerator(acc_type),
            patch.object(torch.accelerator, "synchronize", side_effect=fake_sync),
        ):
            kwargs = {}
            if devices is not None:
                kwargs["devices"] = devices
            benchmark_utils.dump_chrome_trace(
                lambda x: x,
                (0,),
                os.path.join(tmp, "t.json"),
                torch.enable_grad(),
                [],
                num_runs=num_runs,
                **kwargs,
            )
        return calls

    def test_devices_cpu_does_not_sync(self, device):
        before = benchmark_utils.synchronize
        calls = self._dump(device, devices=["cpu"])
        self.assertEqual(calls, [])
        self.assertIs(benchmark_utils.synchronize, before)

    def test_default_devices_syncs_current_accelerator(self, device):
        calls = self._dump(device)
        self.assertEqual(len(calls), _expected_sync_count())
        self.assertTrue(all(c is None for c in calls))

    def test_explicit_mismatch_does_not_act_as_sentinel(self, device):
        device_type = torch.device(device).type
        other = _other_accelerator_type(device_type)
        with self.assertRaisesRegex(ValueError, "do not match current accelerator"):
            self._dump(device, devices=[other], acc_type=device_type)

    def test_does_not_rebind_module_synchronize(self, device):
        before = benchmark_utils.synchronize
        self._dump(device, devices=[torch.device(device).type])
        self.assertIs(benchmark_utils.synchronize, before)

    def test_explicit_device_index_is_passed_through(self, device):
        device_type = torch.device(device).type
        indexed = torch.device(f"{device_type}:1")
        calls = self._dump(device, devices=[str(indexed)])
        self.assertEqual(len(calls), _expected_sync_count())
        self.assertTrue(all(c == indexed for c in calls))

    def test_explicit_wrong_device_type_raises(self, device):
        device_type = torch.device(device).type
        other = _other_accelerator_type(device_type)
        with self.assertRaisesRegex(ValueError, "do not match current accelerator"):
            self._dump(device, devices=[f"{other}:0"], acc_type=device_type)

    def test_cpu_then_accelerator_does_not_rebind_module_synchronize(self, device):
        before = benchmark_utils.synchronize
        device_type = torch.device(device).type
        cpu_calls = self._dump(device, devices=["cpu"])
        gpu_calls = self._dump(device, devices=[device_type])
        self.assertEqual(cpu_calls, [])
        self.assertEqual(len(gpu_calls), _expected_sync_count())
        self.assertIs(benchmark_utils.synchronize, before)

    def test_empty_devices_raises(self, device):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            self._dump(device, devices=[])

    def test_invalid_device_string_raises(self, device):
        with self.assertRaisesRegex(ValueError, "Invalid device entry"):
            self._dump(device, devices=["not-a-device"])

    def test_unavailable_accelerator_paths(self, device):
        sync = MagicMock()
        with (
            patch.object(torch.accelerator, "is_available", return_value=False),
            patch.object(torch.accelerator, "synchronize", sync),
        ):
            benchmark_utils._synchronize_for_devices(None)
            with self.assertRaisesRegex(ValueError, "Accelerator is not available"):
                benchmark_utils._synchronize_for_devices([device])
            with self.assertRaisesRegex(ValueError, "Accelerator is not available"):
                benchmark_utils._synchronize_for_devices([torch.device(device).type])
            with self.assertRaisesRegex(ValueError, "Invalid device entry"):
                benchmark_utils._synchronize_for_devices(["not-a-device"])
        sync.assert_not_called()

    def test_multiple_cpu_devices_does_not_sync(self, device):
        self.assertEqual(self._dump(device, devices=["cpu", "cpu"]), [])

    def test_cpu_with_index_does_not_sync(self, device):
        self.assertEqual(self._dump(device, devices=["cpu:0"]), [])
        self.assertEqual(self._dump(device, devices=["cpu", "cpu:0"]), [])

    def test_mixed_cpu_index_and_accelerator(self, device):
        device_type = torch.device(device).type
        indexed = torch.device(f"{device_type}:1")
        calls = self._dump(device, devices=["cpu:0", str(indexed)])
        self.assertEqual(len(calls), _expected_sync_count())
        self.assertTrue(all(c == indexed for c in calls))

    def test_mixed_cpu_and_accelerator_devices(self, device):
        device_type = torch.device(device).type
        indexed = torch.device(f"{device_type}:1")
        calls = self._dump(device, devices=["cpu", str(indexed)])
        self.assertEqual(len(calls), _expected_sync_count())
        self.assertTrue(all(c == indexed for c in calls))

    def test_is_device_process_label_accepts_current_accelerator(self, device):
        device_type = torch.device(device).type
        with self._mock_accelerator(device_type):
            self.assertTrue(
                benchmark_utils._is_device_process_label(f"{device_type.upper()} 0")
            )
        self.assertTrue(benchmark_utils._is_device_process_label("GPU 0"))

    def test_device_profiler_activity_for_current_accelerator(self, device):
        device_type = torch.device(device).type
        with (
            patch.object(torch.accelerator, "is_available", return_value=True),
            self._mock_accelerator(device_type),
        ):
            activity = benchmark_utils._device_profiler_activity()
        if device_type == "cuda":
            self.assertEqual(activity, ProfilerActivity.CUDA)
            return
        enum_member = getattr(ProfilerActivity, device_type.upper(), None)
        if enum_member is not None:
            self.assertEqual(activity, enum_member)
            return
        if device_type == torch._C._get_privateuse1_backend_name():
            self.assertEqual(activity, ProfilerActivity.PrivateUse1)
            return
        self.fail(f"no profiler activity mapping for {device_type!r}")

    def test_unsupported_accelerator_profiler_activity_raises(self, device):
        unsupported = f"unsupported_{torch.device(device).type}"
        if hasattr(ProfilerActivity, unsupported.upper()):
            self.skipTest(f"ProfilerActivity.{unsupported.upper()} exists")
        if unsupported == torch._C._get_privateuse1_backend_name():
            self.skipTest("privateuse1 backend name collides with unsupported fixture")
        with (
            patch.object(torch.accelerator, "is_available", return_value=True),
            self._mock_accelerator(unsupported),
        ):
            with self.assertRaisesRegex(
                RuntimeError, f"not supported for accelerator '{unsupported}'"
            ):
                benchmark_utils._device_profiler_activity()

    def test_privateuse1_fallback_for_registered_backend(self, device):
        # Keep the selected device as current; only the privateuse1 name is mocked.
        device_type = torch.device(device).type
        if hasattr(ProfilerActivity, device_type.upper()):
            self.skipTest(
                f"ProfilerActivity.{device_type.upper()} exists; enum path wins"
            )
        with (
            patch.object(torch.accelerator, "is_available", return_value=True),
            self._mock_accelerator(device_type),
            patch.object(
                torch._C, "_get_privateuse1_backend_name", return_value=device_type
            ),
        ):
            self.assertEqual(
                benchmark_utils._device_profiler_activity(),
                ProfilerActivity.PrivateUse1,
            )

    def test_privateuse1_enum_wins_over_fallback(self, device):
        device_type = torch.device(device).type
        enum_member = getattr(ProfilerActivity, device_type.upper(), None)
        if enum_member is None:
            self.skipTest(f"ProfilerActivity.{device_type.upper()} is absent")
        with (
            patch.object(torch.accelerator, "is_available", return_value=True),
            self._mock_accelerator(device_type),
            patch.object(
                torch._C, "_get_privateuse1_backend_name", return_value=device_type
            ),
        ):
            self.assertEqual(benchmark_utils._device_profiler_activity(), enum_member)


instantiate_device_type_tests(
    TestFunctorchBenchmarkUtils, globals(), except_for="cpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
