# Owner(s): ["oncall: distributed"]

import sys
import unittest

import torch
import torch.distributed as dist
from torch.distributed._shard import shard_parameter
from torch.distributed._shard.sharding_spec import ChunkShardingSpec
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu, TEST_SKIPS
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
)
from torch.testing._internal.distributed._shard.sharded_tensor import TEST_GPU_NUM
from torch.testing._internal.distributed._shard.sharded_tensor._test_ops_common import (
    clone_module_parameter,
    generate_local_weight_sharding_params_for_test,
)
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


def _chunk_sharding_specs(sharding_dim, device_type):
    # Same orderings as generate_chunk_sharding_specs_for_test(), but the
    # placements are bound to the device type of the instantiated variant. The
    # shared helper resolves the device type once at import time, and
    # torch.accelerator prefers PrivateUse1 whenever it is registered, so a CUDA
    # variant would otherwise build PrivateUse1 placements.
    orderings = ([0, 1, 2, 3], [2, 3, 0, 1], [3, 0, 1, 2])
    return [
        ChunkShardingSpec(
            dim=sharding_dim,
            placements=[f"rank:{rank}/{device_type}:{rank}" for rank in ordering],
        )
        for ordering in orderings
    ]


class _DeviceAwareDTensorContinuousTestBase(DTensorContinuousTestBase):
    @classmethod
    def _ensure_processes_spawned(cls):
        device_type = cls.device_type
        if isinstance(device_type, property):
            device_type = device_type.fget(cls)
        try:
            dist.get_default_backend_for_device(device_type)
        except ValueError:
            # An accelerator can be registered without a default process-group
            # backend. Skip before spawning workers instead of failing setUp.
            raise unittest.SkipTest(
                f"No default process group backend for device '{device_type}'"
            ) from None
        super()._ensure_processes_spawned()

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


class TestShardedEmbedding(_DeviceAwareDTensorContinuousTestBase):
    world_size = TEST_GPU_NUM
    hw_classification = HardwareClassification.ACCELERATOR

    def _run_sharded_embedding(
        self,
        spec,
        input_size,
        num_embeddings,
        embedding_dim,
        device,
        max_norm=None,
        norm_type=2.0,
        padding_idx=None,
    ):
        device_type = torch.device(device).type

        # Use same seed.
        torch.manual_seed(0)
        local_embedding = torch.nn.Embedding(
            num_embeddings,
            embedding_dim,
            max_norm=max_norm,
            norm_type=norm_type,
            padding_idx=padding_idx,
        ).to(torch.device(device_type, self.rank))

        sharded_embedding = torch.nn.Embedding(
            num_embeddings,
            embedding_dim,
            max_norm=max_norm,
            norm_type=norm_type,
            padding_idx=padding_idx,
        )

        # Copy the weights from local embedding
        sharded_embedding.weight = clone_module_parameter(local_embedding, "weight")

        # Shard the parameter.
        shard_parameter(sharded_embedding, "weight", spec)

        # Run sharded computation
        torch.manual_seed(self.rank)  # inputs different on each rank
        inp = torch.randint(0, num_embeddings, tuple(input_size)).to(
            torch.device(device_type, self.rank)
        )
        sharded_output = sharded_embedding(inp)

        # If max_norm is set, we need to ensure that the renorm has been applied across
        # inputs from all ranks.
        if max_norm is not None:
            gathered_inputs = [torch.zeros_like(inp) for _ in range(TEST_GPU_NUM)]
            dist.all_gather(gathered_inputs, inp)
            unique_inp = torch.unique(torch.cat(gathered_inputs))
            local_embedding(unique_inp)

        # Run local computation
        local_output = local_embedding(inp)

        # Compare local weight and shared one to ensure the renorm
        # as expected.
        if max_norm is not None:
            sharded_dim = spec.dim
            sharded_weight = sharded_embedding.weight.local_shards()[0].tensor
            (start_pos, chunk_size) = generate_local_weight_sharding_params_for_test(
                local_embedding.weight, sharded_dim, TEST_GPU_NUM, spec, self.rank
            )
            local_weight_narrowed = local_embedding.weight.narrow(
                sharded_dim, start_pos, chunk_size
            )
            self.assertEqual(local_weight_narrowed, sharded_weight)

        # Verify
        self.assertEqual(local_output, sharded_output)

        # Validate for torch.nn.functional.embedding version.
        local_output = torch.nn.functional.embedding(
            inp,
            local_embedding.weight,
            max_norm=max_norm,
            norm_type=norm_type,
            padding_idx=padding_idx,
        )
        sharded_output = torch.nn.functional.embedding(
            inp,
            sharded_embedding.weight,
            max_norm=max_norm,
            norm_type=norm_type,
            padding_idx=padding_idx,
        )

        self.assertEqual(local_output, sharded_output)

    @with_comms
    @skip_if_lt_x_gpu(TEST_GPU_NUM)
    def test_sharded_embedding_colwise(self, device):
        device_type = torch.device(device).type
        for spec in _chunk_sharding_specs(1, device_type):
            self._run_sharded_embedding(spec, [5, 4], 17, 12, device)
            self._run_sharded_embedding(spec, [6, 7, 6], 21, 11, device)
            self._run_sharded_embedding(spec, [8, 6, 5, 4], 23, 13, device)
            self._run_sharded_embedding(spec, [8, 6, 5, 4, 7], 23, 16, device)
            self._run_sharded_embedding(spec, [4], 15, 14, device)
            self._run_sharded_embedding(spec, [34], 15, 14, device, padding_idx=10)
            self._run_sharded_embedding(
                spec, [8, 6, 5, 4], 23, 13, device, padding_idx=12
            )
            self._run_sharded_embedding(
                spec,
                [4, 5, 6],
                23,
                13,
                device,
                max_norm=2.5,
            )
            self._run_sharded_embedding(
                spec,
                [12, 7, 16],
                23,
                13,
                device,
                max_norm=2.5,
            )
            self._run_sharded_embedding(
                spec,
                [8, 16, 20],
                12,
                12,
                device,
                max_norm=1.25,
                norm_type=1.0,
            )
            self._run_sharded_embedding(spec, [30], 15, 14, device, max_norm=2.0)

    @with_comms
    @skip_if_lt_x_gpu(TEST_GPU_NUM)
    def test_sharded_embedding_rowwise(self, device):
        device_type = torch.device(device).type
        for spec in _chunk_sharding_specs(0, device_type):
            # Test even split.
            self._run_sharded_embedding(spec, [5, 12], 16, 22, device)
            self._run_sharded_embedding(spec, [5, 4], 32, 12, device)
            self._run_sharded_embedding(spec, [6, 7, 6], 64, 11, device)
            self._run_sharded_embedding(
                spec,
                [5, 12],
                16,
                22,
                device,
                max_norm=2.5,
            )
            self._run_sharded_embedding(spec, [6, 7, 6], 64, 11, device, padding_idx=30)
            self._run_sharded_embedding(
                spec,
                [6, 5, 3],
                26,
                11,
                device,
                max_norm=2.0,
            )

            # Test uneven split.
            self._run_sharded_embedding(spec, [8, 6, 5, 4], 19, 11, device)
            self._run_sharded_embedding(spec, [6, 7, 6], 21, 11, device)
            self._run_sharded_embedding(spec, [4], 21, 11, device)
            self._run_sharded_embedding(
                spec, [8, 6, 5, 4], 21, 11, device, padding_idx=10
            )
            self._run_sharded_embedding(
                spec,
                [6, 5, 8],
                28,
                5,
                device,
                max_norm=2.0,
            )
            self._run_sharded_embedding(spec, [4], 14, 11, device, max_norm=2.5)


instantiate_device_type_tests(
    TestShardedEmbedding,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
