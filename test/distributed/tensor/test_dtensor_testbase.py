# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import os
import subprocess
import sys
import tempfile
import textwrap
from unittest.mock import patch

import numpy as np

import torch
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    requires_multigpu,
    run_tests,
    TestCase,
)
from torch.testing._internal.distributed._tensor import common_dtensor
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorContinuousTestBase,
    DTensorTestBase,
    with_comms,
)


class DTensorContinuousTestBaseTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_overridden_device_type_does_not_bind_accelerator(self):
        class CPUTest(DTensorContinuousTestBase):
            world_size = 4

            @property
            def device_type(self):
                return "cpu"

        with (
            patch.object(common_dtensor, "DEVICE_TYPE", "cuda"),
            patch.object(common_dtensor, "DEVICE_COUNT", 8, create=True),
            patch.object(torch.accelerator, "is_available", return_value=True),
            patch.object(torch.accelerator, "set_device_index") as set_device,
            patch.object(MultiProcContinuousTest, "_init_pg") as init_pg,
        ):
            CPUTest._init_pg(3, 4, "unused")
        init_pg.assert_called_once_with(3, 4, "unused")
        set_device.assert_not_called()

    def test_explicit_accelerator_requires_enough_devices(self):
        class AcceleratorTest(DTensorContinuousTestBase):
            device_type = "cuda"
            world_size = 4

        with (
            patch.object(torch.accelerator, "is_available", return_value=True),
            patch.object(torch.accelerator, "device_count", return_value=1),
            patch.object(torch.accelerator, "set_device_index") as set_device,
            patch.object(MultiProcContinuousTest, "_init_pg") as init_pg,
            self.assertRaisesRegex(
                SystemExit,
                str(common_dtensor.TEST_SKIPS["multi-device-4"].exit_code),
            ),
        ):
            AcceleratorTest._init_pg(0, 4, "unused")
        set_device.assert_not_called()
        init_pg.assert_not_called()

    def test_explicit_cpu_does_not_bind_accelerator(self):
        class CPUTest(DTensorContinuousTestBase):
            device_type = "cpu"
            world_size = 4

        with (
            patch.object(common_dtensor, "TEST_CUDA", True),
            patch.object(common_dtensor, "DEVICE_TYPE", "cuda"),
            patch.object(common_dtensor, "DEVICE_COUNT", 8, create=True),
            patch.object(torch.accelerator, "is_available", return_value=True),
            patch.object(torch.accelerator, "set_device_index") as set_device,
            patch.object(MultiProcContinuousTest, "_init_pg") as init_pg,
        ):
            CPUTest._init_pg(3, 4, "unused")
        init_pg.assert_called_once_with(3, 4, "unused")
        set_device.assert_not_called()

    def test_device_selection_matches_instance_property(self):
        class Fixture(DTensorContinuousTestBase):
            world_size = 4

        with (
            patch.object(common_dtensor, "TEST_CUDA", True),
            patch.object(common_dtensor, "DEVICE_TYPE", "cuda"),
        ):
            for count in (0, 1, 4, 8):
                with (
                    self.subTest(device_count=count),
                    patch.object(common_dtensor, "DEVICE_COUNT", count, create=True),
                ):
                    expected = "cpu" if count < Fixture.world_size else "cuda"
                    self.assertEqual(Fixture().device_type, expected)
                    self.assertEqual(
                        Fixture.backend_str(Fixture().device_type),
                        "gloo" if expected == "cpu" else "nccl",
                    )

    def test_cpu_fallback_backend(self):
        class FallbackTest(DTensorContinuousTestBase):
            world_size = 4

        with patch.object(common_dtensor, "DEVICE_COUNT", 1, create=True):
            device = FallbackTest().device_type
            self.assertEqual(FallbackTest.backend_str(device), "gloo")

    def test_cpu_fallback_does_not_bind_accelerator(self):
        class FallbackTest(DTensorContinuousTestBase):
            world_size = 4

        with (
            patch.object(common_dtensor, "DEVICE_COUNT", 1, create=True),
            patch.object(torch.accelerator, "is_available", return_value=True),
            patch.object(torch.accelerator, "device_count", return_value=1),
            patch.object(torch.accelerator, "set_device_index") as set_device,
            patch.object(MultiProcContinuousTest, "_init_pg") as init_pg,
        ):
            FallbackTest._init_pg(3, 4, "unused")
            init_pg.assert_called_once_with(3, 4, "unused")
            set_device.assert_not_called()


class DTensorTestBaseUtilCPUTest(DTensorTestBase):
    """
    This class tests if the basic functionalities of DTensorTestBase are
    working as expected on CPU, regardless of the presence of CUDA devices.
    """

    hw_classification = HardwareClassification.CPU

    @classmethod
    def backend_str(cls, device) -> str:
        return "gloo"

    @property
    def device_type(self) -> str:
        return "cpu"

    @property
    def world_size(self):
        return np.prod(list(self.mesh_dim_sizes.values())).item()

    @property
    def mesh_dim_sizes(self) -> dict[str, int]:
        """Mapping from mesh dimension names to sizes."""
        return {"data": 2, "fsdp": 3, "tensor": 5}

    def build_device_mesh(self) -> DeviceMesh:
        return init_device_mesh(
            self.device_type,
            mesh_shape=tuple(self.mesh_dim_sizes.values()),
            mesh_dim_names=tuple(self.mesh_dim_sizes.keys()),
        )

    @with_comms
    def test_dtensor_testbase_destroy_pg(self):
        # This tests destroy_pg() correctly finishes.
        device_mesh = self.build_device_mesh()  # noqa: F841


class DTensorTestBaseWithCommsTest(TestCase):
    """
    A failing rank under with_comms must fail the run promptly, not hang
    peers in a collective until the distributed test timeout. The failing
    test must also keep its error message in the output. A second test in
    the same run must still execute and pass after the first one fails, and
    a skipped test must still be reported as skipped.
    """

    hw_classification = HardwareClassification.ACCELERATOR

    @requires_multigpu
    @skip_if_lt_x_gpu(2)
    def test_with_comms_rank0_failure_fails_fast(self, device):
        script = textwrap.dedent(
            """
            import os
            import unittest

            import torch.distributed as dist
            from torch.testing._internal.common_utils import run_tests
            from torch.testing._internal.distributed._tensor.common_dtensor import (
                DTensorTestBase,
                with_comms,
            )

            class _TestFailFast(DTensorTestBase):
                device_type = os.environ["DTENSOR_TEST_DEVICE_TYPE"]

                @property
                def world_size(self) -> int:
                    return 2

                @with_comms
                def test_1_rank0_fails(self) -> None:
                    if self.rank == 0:
                        raise AssertionError("rank 0 failed")
                    dist.barrier()

                @with_comms
                def test_2_runs_after_failure(self) -> None:
                    dist.barrier()

                @with_comms
                def test_3_skipped(self) -> None:
                    raise unittest.SkipTest("skipped on purpose")

            if __name__ == "__main__":
                run_tests()
            """
        )
        env = os.environ.copy()
        env["DTENSOR_TEST_DEVICE_TYPE"] = torch.device(device).type
        env["DISTRIBUTED_TESTS_DEFAULT_TIMEOUT"] = "60"
        with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
            f.write(script)
            f.flush()
            proc = subprocess.run(
                [sys.executable, f.name],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        output = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("AssertionError: rank 0 failed", output)
        self.assertNotIn("terminated or timed out", output)
        self.assertIn("Ran 3 tests", output)
        self.assertIn("FAILED (errors=1, skipped=1)", output)


instantiate_device_type_tests(
    DTensorTestBaseWithCommsTest, globals(), except_for=["cpu"], allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
