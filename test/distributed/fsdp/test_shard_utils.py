# Owner(s): ["oncall: distributed"]

import torch
from torch.distributed.distributed_c10d import _get_default_group
from torch.distributed.fsdp._shard_utils import (
    _create_chunk_dtensor,
    _create_chunk_sharded_tensor,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_fsdp import FSDPTest
from torch.testing._internal.common_utils import HardwareClassification, run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    skip_if_lt_x_gpu,
    with_comms,
)


class TestShardUtilsDistributed(FSDPTest):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        if self.device_type == "cpu":
            self.skipTest("requires an accelerator")
        super().setUp()

    @property
    def world_size(self):
        return 2

    def _create_tensor(self, device_type, *size):
        # Keep everything deterministic.
        torch.manual_seed(0)
        return torch.rand(*size).to(device=device_type)

    @skip_if_lt_x_gpu(2)
    def test_create_chunk_sharded_tensor(self, device):
        device_type = torch.device(device).type
        for size in ((1,), (1, 6), (12,), (12, 6), (25,), (25, 6)):
            tensor = self._create_tensor(device_type, *size)

            sharded_tensor = _create_chunk_sharded_tensor(
                tensor,
                self.rank,
                self.world_size,
                torch.get_device_module(device_type).device_count(),
                _get_default_group(),
            )
            output = (
                torch.empty(*size).to(device=device_type) if self.rank == 0 else None
            )
            sharded_tensor.gather(0, output)
            if self.rank == 0:
                self.assertEqual(tensor, output)


class TestShardUtilsDistributedDTensor(DTensorTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        if self.device_type == "cpu":
            self.skipTest("requires an accelerator")
        super().setUp()

    @property
    def world_size(self):
        return 2

    def _create_tensor(self, device_type, *size):
        # Keep everything deterministic.
        torch.manual_seed(0)
        return torch.rand(*size).to(device=device_type)

    @with_comms
    @skip_if_lt_x_gpu(2)
    def test_create_chunk_dtensor(self, device):
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()

        for size in ((1,), (1, 6), (12,), (12, 6), (25,), (25, 6)):
            tensor = self._create_tensor(device_type, *size)
            tensor_chunks = torch.chunk(tensor, self.world_size, dim=0)

            dtensor = _create_chunk_dtensor(tensor, self.rank, device_mesh)
            local_tensor = dtensor.to_local()

            if local_tensor.numel() != 0:
                self.assertEqual(local_tensor, tensor_chunks[self.rank])
            else:
                self.assertEqual(self.rank >= len(tensor_chunks), True)


instantiate_device_type_tests(
    TestShardUtilsDistributed,
    globals(),
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestShardUtilsDistributedDTensor,
    globals(),
    allow_xpu=True,
)
if __name__ == "__main__":
    run_tests()
