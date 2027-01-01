# Owner(s): ["module: inductor"]
"""CPU-runnable tests for device-agnostic device count in fx_passes/fsdp.py."""

from unittest.mock import MagicMock, patch

import torch
from torch._inductor import config as inductor_config
from torch._inductor.fx_passes import fsdp as fsdp_pass
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.utils._ordered_set import OrderedSet


class TestFSDPDeviceAgnostic(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _run_and_capture_nnodes(
        self,
        *,
        group_size: int,
        accel_available: bool,
        accel_count: int,
        cuda_available: bool = False,
        cuda_count: int = 0,
    ) -> int:
        gm = MagicMock()
        gm.graph = MagicMock()
        captured: list[tuple[object, ...]] = []

        def _capture_info(msg: str, *args: object) -> None:
            if "nNodes=%d" in msg:
                captured.append(args)

        with (
            patch.object(
                inductor_config.aten_distributed_optimizations,
                "pre_bucketing_fsdp_collectives_verbose",
                False,
            ),
            patch.object(fsdp_pass, "_find_all_gathers", return_value=[]),
            patch.object(fsdp_pass, "_find_reduce_scatters", return_value=[]),
            patch.object(fsdp_pass, "_find_all_reduces", return_value=[]),
            patch.object(
                fsdp_pass,
                "identify_fsdp_groups",
                return_value=(OrderedSet(["g0"]), group_size),
            ),
            patch.object(fsdp_pass, "bucket_fsdp_all_gather"),
            patch.object(fsdp_pass, "bucket_fsdp_reduce_scatter"),
            patch.object(fsdp_pass, "bucket_fsdp_all_reduce"),
            patch.object(fsdp_pass, "trace_structured"),
            patch.object(fsdp_pass.logger, "info", side_effect=_capture_info),
            patch.object(torch.cuda, "is_available", return_value=cuda_available),
            patch.object(torch.cuda, "device_count", return_value=cuda_count),
            patch.object(
                torch.accelerator, "is_available", return_value=accel_available
            ),
            patch.object(torch.accelerator, "device_count", return_value=accel_count),
        ):
            fsdp_pass.pre_bucket_fsdp_collectives(gm, bucket_cap_mb=128.0)

        self.assertEqual(len(captured), 1)
        # args = (list(fsdp_groups), group_size, nNodes, cap_mb, ...)
        nnodes = captured[0][2]
        self.assertIsInstance(nnodes, int)
        return nnodes

    def test_cuda_like_accelerator(self) -> None:
        self.assertEqual(
            self._run_and_capture_nnodes(
                group_size=16,
                accel_available=True,
                accel_count=4,
                cuda_available=True,
                cuda_count=4,
            ),
            4,
        )

    def test_non_cuda_privateuse1_accelerator(self) -> None:
        self.assertEqual(
            self._run_and_capture_nnodes(
                group_size=32,
                accel_available=True,
                accel_count=16,
                cuda_available=False,
                cuda_count=0,
            ),
            2,
        )

    def test_zero_device_count_falls_back_to_eight(self) -> None:
        self.assertEqual(
            self._run_and_capture_nnodes(
                group_size=16,
                accel_available=True,
                accel_count=0,
                cuda_available=False,
                cuda_count=0,
            ),
            2,
        )

    def test_cpu_only_falls_back_to_eight(self) -> None:
        self.assertEqual(
            self._run_and_capture_nnodes(
                group_size=24,
                accel_available=False,
                accel_count=0,
                cuda_available=False,
                cuda_count=0,
            ),
            3,
        )


if __name__ == "__main__":
    run_tests()
