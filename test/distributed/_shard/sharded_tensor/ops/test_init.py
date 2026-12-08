# Owner(s): ["oncall: distributed"]

import sys

import torch
from torch.distributed._shard import sharded_tensor
from torch.distributed._shard.sharding_spec import ChunkShardingSpec
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu, TEST_SKIPS
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
)
from torch.testing._internal.distributed._shard.sharded_tensor import TEST_GPU_NUM
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorContinuousTestBase,
    with_comms,
)


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


class _DeviceAwareDTensorContinuousTestBase(DTensorContinuousTestBase):
    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        device_type = cls.device_type
        if isinstance(device_type, property):
            device_type = device_type.fget(cls)
        device_mod = torch.get_device_module(device_type)
        if world_size > device_mod.device_count():
            sys.exit(TEST_SKIPS[f"multi-device-{world_size}"].exit_code)
        device_mod.set_device(rank)
        # Bypass DTensorContinuousTestBase._init_pg, which rebinds ranks to the
        # process-wide current accelerator instead of the tested backend.
        super(DTensorContinuousTestBase, cls)._init_pg(rank, world_size, rdvz_file)


class TestShardedTensorNNInit(_DeviceAwareDTensorContinuousTestBase):
    """Testing torch.nn.init functions for ShardedTensor"""

    world_size = TEST_GPU_NUM
    hw_classification = HardwareClassification.ACCELERATOR

    @skip_if_lt_x_gpu(TEST_GPU_NUM)
    @with_comms
    def test_init_sharded_tensor_with_uniform(self, device):
        """Test torch.nn.init.uniform_(ShardedTensor, a, b)"""
        device_type = torch.device(device).type

        spec = ChunkShardingSpec(
            dim=0,
            placements=[f"rank:{i}/{device_type}:{i}" for i in range(TEST_GPU_NUM)],
        )
        h, w = 8, 2
        a, b = 10, 20

        seed = 1234
        dtype = torch.double

        st = sharded_tensor.empty(spec, h, w, dtype=dtype)
        self.assertEqual(1, len(st.local_shards()))

        # Clone local tensor to ensure torch.nn.init starts from the same input
        local_tensor_clone = torch.clone(st.local_shards()[0].tensor)
        torch.manual_seed(seed)
        torch.nn.init.uniform_(st, a=a, b=b)

        torch.manual_seed(seed)
        torch.nn.init.uniform_(local_tensor_clone, a=a, b=b)
        self.assertEqual(local_tensor_clone, st.local_shards()[0].tensor)

    @skip_if_lt_x_gpu(TEST_GPU_NUM)
    @with_comms
    def test_init_sharded_tensor_with_normal(self, device):
        """Test torch.nn.init.normal_(ShardedTensor, mean, std)"""
        device_type = torch.device(device).type

        spec = ChunkShardingSpec(
            dim=0,
            placements=[f"rank:{i}/{device_type}:{i}" for i in range(TEST_GPU_NUM)],
        )
        h, w = 8, 2
        mean, std = 10, 5

        seed = 1234
        dtype = torch.double

        st = sharded_tensor.empty(spec, h, w, dtype=dtype)
        self.assertEqual(1, len(st.local_shards()))

        # Clone local tensor to ensure torch.nn.init starts from the same input
        local_tensor_clone = torch.clone(st.local_shards()[0].tensor)
        torch.manual_seed(seed)
        torch.nn.init.normal_(st, mean=mean, std=std)

        torch.manual_seed(seed)
        torch.nn.init.normal_(local_tensor_clone, mean=mean, std=std)
        self.assertEqual(local_tensor_clone, st.local_shards()[0].tensor)

    @skip_if_lt_x_gpu(TEST_GPU_NUM)
    @with_comms
    def test_init_sharded_tensor_with_kaiming_uniform(self, device):
        """Test torch.nn.init.kaiming_uniform_(ShardedTensor, a, mode, nonlinearity)"""
        device_type = torch.device(device).type

        spec = ChunkShardingSpec(
            dim=0,
            placements=[f"rank:{i}/{device_type}:{i}" for i in range(TEST_GPU_NUM)],
        )
        h, w = 8, 2
        a, mode, nonlinearity = 0, "fan_in", "leaky_relu"

        seed = 1234
        dtype = torch.double

        st = sharded_tensor.empty(spec, h, w, dtype=dtype)
        self.assertEqual(1, len(st.local_shards()))

        # Clone local tensor to ensure torch.nn.init starts from the same input
        local_tensor_clone = torch.clone(st.local_shards()[0].tensor)
        torch.manual_seed(seed)
        torch.nn.init.kaiming_uniform_(st, a=a, mode=mode, nonlinearity=nonlinearity)

        torch.manual_seed(seed)
        torch.nn.init.kaiming_uniform_(
            local_tensor_clone, a=a, mode=mode, nonlinearity=nonlinearity
        )
        self.assertEqual(local_tensor_clone, st.local_shards()[0].tensor)


instantiate_device_type_tests(
    TestShardedTensorNNInit,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
