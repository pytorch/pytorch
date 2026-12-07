# Owner(s): ["oncall: distributed"]
import sys
import unittest

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.nn import Linear, Module
from torch.nn.parallel import DistributedDataParallel
from torch.optim import SGD
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_fsdp import FSDPTestContinuous, get_full_params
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


class Model(Module):
    def __init__(self, wrap_fsdp, device):
        super().__init__()
        # keep everything deterministic for model initialization
        torch.manual_seed(0)
        self.inner = Linear(4, 4)
        if wrap_fsdp:
            self.inner = FSDP(self.inner, device_id=device)
        self.outer = Linear(4, 5)

    def forward(self, x):
        # Forward twice.
        i = self.inner(x)
        j = self.inner(x)
        return self.outer(i + j)


class TestMultiForward(FSDPTestContinuous):
    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        accelerator = torch.accelerator.current_accelerator()
        if torch.device(cls.device_type) != accelerator:
            raise unittest.SkipTest(
                f"FSDP workers use the current accelerator ({accelerator}), "
                f"but this test targets {cls.device_type}"
            )
        super().setUpClass()

    def _dist_train(self, device, wrap_fsdp):
        # keep everything deterministic for input data
        torch.manual_seed(0)
        model = Model(wrap_fsdp, device).to(device)
        if wrap_fsdp:
            model = FSDP(model, device_id=device)
        else:
            model = DistributedDataParallel(model, device_ids=[device.index])
        optim = SGD(model.parameters(), lr=0.1)
        in_data = torch.rand(64, 4).to(device)
        in_data.requires_grad = True
        for _ in range(3):
            out = model(in_data)
            out.sum().backward()
            optim.step()
            optim.zero_grad()
        if wrap_fsdp:
            return get_full_params(model)
        return list(model.parameters())

    @skip_if_lt_x_gpu(2)
    def test_multi_forward(self, device):
        device = torch.device(torch.device(device).type, self.rank)
        # DDP
        ddp_state = self._dist_train(device, wrap_fsdp=False)
        # FSDP
        fsdp_state = self._dist_train(device, wrap_fsdp=True)
        self.assertEqual(ddp_state, fsdp_state)


instantiate_device_type_tests(
    TestMultiForward, globals(), except_for=("cpu",), allow_xpu=True
)
if __name__ == "__main__":
    run_tests()
