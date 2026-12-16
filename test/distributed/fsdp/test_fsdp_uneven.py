# Owner(s): ["oncall: distributed"]

import os
import sys
import unittest

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.nn import Linear
from torch.optim import SGD
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_fsdp import FSDPTestContinuous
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


class TestUnevenParamShard(FSDPTestContinuous):
    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def _get_world_size(cls, device_type):
        count = torch.get_device_module(device_type).device_count()
        if count < 2:
            raise unittest.SkipTest(f"requires at least two {device_type} devices")
        return count

    @classmethod
    def backend_str(cls, device=None):
        return dist.get_default_backend_for_device(device or cls.device_type)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        os.environ["TORCH_NCCL_DESYNC_DEBUG"] = "0"
        torch.get_device_module(cls.device_type).set_device(rank)
        # FSDPTestContinuous would bind the process-wide default accelerator again.
        super(FSDPTestContinuous, cls)._init_pg(rank, world_size, rdvz_file)

    def _get_ref_results(self, device, model, input, my_lr):
        device_type = torch.device(device).type
        with torch.no_grad():
            # Compute one iteration local output.
            weight = model.weight.T.clone().to(device_type)
            v = torch.Tensor(input[self.rank]).to(device_type)
            ref_forward_output_my_rank = torch.matmul(v, weight)
            # Compute one iteration global weight update.
            v = torch.Tensor(input[: self.world_size]).to(device_type)
            grad = v.float().sum(0).repeat(weight.shape[0], 1).div(self.world_size)
            ref_weight_out = weight - grad.T * my_lr

        return ref_forward_output_my_rank, ref_weight_out

    @deviceCountAtLeast(2)
    def test_one_iteration(self, devices):
        """Test FSDP with uneven divide of parameter shards."""
        device = devices[self.rank]
        device_type = torch.device(device).type
        model = Linear(3, 3, bias=False)
        input = torch.rand(self.world_size, 3)
        my_lr = 0.1

        ref_forward_output_my_rank, ref_weight_out = self._get_ref_results(
            device, model, input, my_lr
        )

        model.to(device_type)
        model = FSDP(model)
        optim = SGD(model.parameters(), lr=my_lr)
        self.assertTrue(len(input) >= self.world_size)
        in_data = torch.Tensor(input[self.rank]).to(device_type)
        out = model(in_data)
        out.float().sum().backward()
        optim.step()
        optim.zero_grad()

        with model.summon_full_params(model):
            weight_out = model.module.weight.T.clone()
            self.assertEqual(ref_forward_output_my_rank, out)
            self.assertEqual(ref_weight_out, weight_out)


instantiate_device_type_tests(
    TestUnevenParamShard,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)
if __name__ == "__main__":
    run_tests()
