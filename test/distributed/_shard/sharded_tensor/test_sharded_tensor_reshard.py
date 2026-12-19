# Owner(s): ["oncall: distributed"]

import sys
from itertools import product

import torch
from torch.distributed._shard import _shard_tensor, sharded_tensor
from torch.distributed._shard.sharding_spec import EnumerableShardingSpec, ShardMetadata
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
)
from torch.testing._internal.distributed._shard.sharded_tensor import (
    ShardedTensorTestBase,
    with_comms,
)
from torch.testing._internal.distributed._shard.sharded_tensor._test_st_common import (
    _chunk_sharding_specs_list_for_test,
)


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


class TestReshard(ShardedTensorTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        # Each rank needs its own accelerator device. Keep the CPU variant in
        # discovery and skip it before the workers spawn.
        if getattr(self, "device_type", None) == "cpu":
            self.skipTest("reshard tests need per-rank accelerator devices")
        super().setUp()

    def _run_sharded_tensor_reshard(
        self, sharding_spec, reshard_spec, input_size, device_type
    ):
        torch.manual_seed(0)
        local_tensor = torch.rand(
            *input_size, device=torch.device(device_type, self.rank)
        )
        st = _shard_tensor(local_tensor, sharding_spec)
        st_compare = _shard_tensor(local_tensor, reshard_spec)
        st.reshard(reshard_spec)
        self.assertEqual(1, len(st.local_shards()))
        self.assertEqual(1, len(st_compare.local_shards()))
        st_compare._metadata.shards_metadata.sort(
            key=lambda metadata: metadata.placement.rank()
        )
        self.assertEqual(st._metadata, st_compare._metadata)
        self.assertEqual(st.local_tensor(), st_compare.local_tensor())
        self.assertEqual(
            st.local_shards()[0].metadata, st_compare.local_shards()[0].metadata
        )

    @with_comms(init_rpc=False)
    @skip_if_lt_x_gpu(4)
    def test_sharded_tensor_reshard(self, device):
        device_type = torch.device(device).type
        dims = [0, 1]
        for sharding_dim, reshard_dim in product(dims, dims):
            specs = _chunk_sharding_specs_list_for_test(
                [sharding_dim, reshard_dim], seed=5, device_type=device_type
            )
            spec, reshard_spec = specs[0], specs[1]
            self._run_sharded_tensor_reshard(spec, reshard_spec, [13, 21], device_type)
            self._run_sharded_tensor_reshard(spec, reshard_spec, [14, 23], device_type)
            self._run_sharded_tensor_reshard(spec, reshard_spec, [15, 26], device_type)
            self._run_sharded_tensor_reshard(spec, reshard_spec, [12, 24], device_type)

    @with_comms(init_rpc=False)
    @skip_if_lt_x_gpu(4)
    def test_sharded_tensor_reshard_errors(self, device):
        device_type = torch.device(device).type
        specs = _chunk_sharding_specs_list_for_test(
            [0, 1], seed=6, device_type=device_type
        )
        spec, reshard_spec = specs[0], specs[1]
        enumerable_sharding_spec = EnumerableShardingSpec(
            [
                ShardMetadata(
                    shard_offsets=[0, 0],
                    shard_sizes=[5, 5],
                    placement=f"rank:0/{device_type}:0",
                ),
                ShardMetadata(
                    shard_offsets=[5, 0],
                    shard_sizes=[5, 5],
                    placement=f"rank:1/{device_type}:1",
                ),
            ]
        )
        st = sharded_tensor.rand(spec, 24, 12)
        with self.assertRaisesRegex(
            NotImplementedError, "Only ChunkShardingSpec supported for reshard."
        ):
            st.reshard(enumerable_sharding_spec)
        st._local_shards = [st.local_shards()[0], st.local_shards()[0]]
        with self.assertRaisesRegex(
            NotImplementedError, "Only single local shard supported for reshard."
        ):
            st.reshard(reshard_spec)


instantiate_device_type_tests(TestReshard, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
