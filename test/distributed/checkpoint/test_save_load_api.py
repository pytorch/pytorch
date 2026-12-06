# Owner(s): ["oncall: distributed"]
import os
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    MultiThreadedTestCase,
)
from torch.testing._internal.common_utils import HardwareClassification, run_tests
from torch.testing._internal.distributed.checkpoint_utils import with_temp_dir


class MyTestModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net1 = nn.Sequential(nn.Linear(8, 16), nn.ReLU())
        self.net2 = nn.Sequential(nn.Linear(16, 32), nn.ReLU())
        self.net3 = nn.Linear(32, 64)
        self.net4 = nn.Sequential(nn.ReLU(), nn.Linear(64, 8))

    def forward(self, x):
        return self.net4(self.net3(self.net2(self.net1(x))))


class TestSaveAndLoadAPIAccelerator(MultiProcContinuousTest):
    hw_classification = HardwareClassification.ACCELERATOR
    min_devices = 4

    @classmethod
    def _get_world_size(cls, device_type):
        if torch.get_device_module(device_type).device_count() < cls.min_devices:
            raise unittest.SkipTest(f"requires {cls.min_devices} {device_type} devices")
        return 2

    @classmethod
    def backend_str(cls, device):
        return dist.get_default_backend_for_device(device)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        torch.get_device_module(cls.device_type).set_device(rank)
        super()._init_pg(rank, world_size, rdvz_file)

    @with_temp_dir
    def test_auto_detect(self, device):
        device_type = torch.device(device).type
        model = FSDP(MyTestModule().to(device_type))
        device_mesh = init_device_mesh(device_type, (self.world_size,))
        model = FSDP(model, device_mesh=device_mesh)
        dcp.save(model.state_dict(), checkpoint_id=os.path.join(self.temp_dir, "first"))
        dcp.load(model.state_dict(), checkpoint_id=os.path.join(self.temp_dir, "first"))

        with patch.object(
            dcp.FileSystemReader, "validate_checkpoint_id", return_value=False
        ):
            with patch.object(
                dcp.FileSystemWriter, "validate_checkpoint_id", return_value=False
            ):
                dcp.save(
                    model.state_dict(),
                    checkpoint_id=os.path.join(self.temp_dir, "second"),
                )
                dcp.load(
                    model.state_dict(),
                    checkpoint_id=os.path.join(self.temp_dir, "second"),
                )

        with self.assertRaisesRegex(RuntimeError, "Cannot detect"):
            dcp.save(model.state_dict(), checkpoint_id="abc://abc.abc")
        with self.assertRaisesRegex(RuntimeError, "Cannot detect"):
            dcp.load(model.state_dict(), checkpoint_id="abc://abc.abc")

    # Keep the four-device CI shard requirement separate from the two test ranks.
    test_auto_detect._min_gpus_required = min_devices


class TestAssertSameKeys(MultiThreadedTestCase):
    hw_classification = HardwareClassification.GENERIC

    @property
    def world_size(self) -> int:
        return 2

    def setUp(self) -> None:
        super().setUp()
        self._spawn_threads()

    def test_assert_same_keys(self):
        """Test the `_assert_same_keys` function."""
        model = MyTestModule()
        state_dict = model.state_dict()
        # Check across ranks; expect true
        dcp.utils._assert_same_keys(state_dict)

        # Introduces difference; expect false
        if self.rank == 0:
            state_dict["abc"] = torch.rand(1)
        else:
            state_dict["def"] = torch.rand(1)

        with self.assertRaises(AssertionError):
            dcp.utils._assert_same_keys(state_dict)


instantiate_device_type_tests(
    TestSaveAndLoadAPIAccelerator,
    globals(),
    except_for=("cpu",),
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
