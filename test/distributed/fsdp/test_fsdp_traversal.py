# Owner(s): ["oncall: distributed"]
import os
import sys
import unittest

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_fsdp import (
    DEVICEInitMode,
    FSDPInitMode,
    FSDPTestContinuous,
    NestedWrappedModule,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
)


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)
if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


class TestTraversal(FSDPTestContinuous):
    hw_classification = HardwareClassification.ACCELERATOR

    world_size = 2

    @classmethod
    def backend_str(cls, device=None):
        try:
            return dist.get_default_backend_for_device(device or cls.device_type)
        except ValueError as error:
            raise unittest.SkipTest(str(error)) from error

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        os.environ["TORCH_NCCL_DESYNC_DEBUG"] = "0"
        torch.get_device_module(cls.device_type).set_device(rank)
        # FSDPTestContinuous would bind the default accelerator again.
        super(FSDPTestContinuous, cls)._init_pg(rank, world_size, rdvz_file)

    def setUp(self):
        if torch.get_device_module(self.device_type).device_count() < self.world_size:
            self.skipTest(f"requires {self.world_size} {self.device_type} devices")
        super().setUp()

    @skip_if_lt_x_gpu(2)
    def test_fsdp_modules(self, device):
        device = torch.device(torch.device(device).type, self.rank)
        nested_wrapped_module = NestedWrappedModule.init(
            self.process_group,
            FSDPInitMode.RECURSIVE,
            DEVICEInitMode.DEVICE_NEVER,
            fsdp_kwargs={"device_id": device},
        ).to(device)
        modules = FSDP.fsdp_modules(nested_wrapped_module)
        self.assertEqual(
            modules,
            [
                nested_wrapped_module.module.get_submodule("1"),
                nested_wrapped_module.module.get_submodule("1").get_submodule("0"),
                nested_wrapped_module.module.get_submodule("2"),
            ],
        )
        modules = FSDP.fsdp_modules(nested_wrapped_module, root_only=True)
        self.assertEqual(
            modules,
            [
                nested_wrapped_module.module.get_submodule("1"),
                nested_wrapped_module.module.get_submodule("2"),
            ],
        )


instantiate_device_type_tests(
    TestTraversal,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)
if __name__ == "__main__":
    run_tests()
