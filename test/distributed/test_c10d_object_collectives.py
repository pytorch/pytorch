# Owner(s): ["oncall: distributed"]

import sys

import torch.distributed as dist


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipHPU,
)
from torch.testing._internal.common_distributed import DistributedTestBase, with_comms
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TEST_WITH_DEV_DBG_ASAN,
)


if TEST_WITH_DEV_DBG_ASAN:
    print(
        "Skip dev-asan as torch + multiprocessing spawn have known issues",
        file=sys.stderr,
    )
    sys.exit(0)


class TestObjectCollectives(DistributedTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        if self.device_type == "cpu" and not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable for CPU object collectives")
        super().setUp()

    @parametrize("weights_only", [True, False])
    @with_comms()
    def test_all_gather_object(self, device, weights_only):
        output = [None] * dist.get_world_size()
        dist.all_gather_object(
            object_list=output, obj=self.rank, weights_only=weights_only
        )

        for i, v in enumerate(output):
            self.assertEqual(i, v, lambda msg: f"{msg}\nrank: {self.rank}")

    @parametrize("weights_only", [True, False])
    @with_comms()
    def test_gather_object(self, device, weights_only):
        output = [None] * dist.get_world_size() if self.rank == 0 else None
        dist.gather_object(
            obj=self.rank, object_gather_list=output, weights_only=weights_only
        )

        if self.rank == 0:
            for i, v in enumerate(output):
                self.assertEqual(i, v, lambda msg: f"{msg}\nrank: {self.rank}")

    @skipHPU
    @parametrize("weights_only", [True, False])
    @with_comms()
    def test_send_recv_object_list(self, device, weights_only):
        val = 99 if self.rank == 0 else None
        object_list = [val] * dist.get_world_size()
        if self.rank == 0:
            dist.send_object_list(object_list, 1, weights_only=weights_only)
        if self.rank == 1:
            dist.recv_object_list(object_list, 0, weights_only=weights_only)

        if self.rank < 2:
            self.assertEqual(99, object_list[0])
        else:
            self.assertEqual(None, object_list[0])

    @with_comms()
    def test_send_recv_object_list_empty(self, device):
        # Previously the sender raised while the receiver hung waiting for sizes.
        if self.rank == 0:
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                dist.send_object_list([], 1)
        if self.rank == 1:
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                dist.recv_object_list([], 0)

    @parametrize("weights_only", [True, False])
    @with_comms()
    def test_broadcast_object_list(self, device, weights_only):
        val = 99 if self.rank == 0 else None
        object_list = [val] * dist.get_world_size()
        # TODO test with broadcast_object_list's device argument
        dist.broadcast_object_list(object_list=object_list, weights_only=weights_only)

        self.assertEqual(99, object_list[0])

    @parametrize("weights_only", [True, False])
    @with_comms()
    def test_scatter_object_list(self, device, weights_only):
        input_list = list(range(dist.get_world_size())) if self.rank == 0 else None
        output_list = [None]
        dist.scatter_object_list(
            scatter_object_output_list=output_list,
            scatter_object_input_list=input_list,
            weights_only=weights_only,
        )

        self.assertEqual(self.rank, output_list[0])

    @with_comms()
    def test_weights_only_rejects_unsafe_object(self, device):
        # An arbitrary function is not deserializable under weights_only=True
        output = [None] * dist.get_world_size()
        with self.assertRaises(Exception):
            dist.all_gather_object(
                object_list=output, obj=with_comms, weights_only=True
            )

    # Test Object Collectives With Sub Pg

    def setup_sub_pg(self):
        rank = dist.get_rank()
        base_rank = rank - (rank % 2)
        ranks = list(range(base_rank, min(base_rank + 2, dist.get_world_size())))
        my_pg = dist.new_group(ranks, use_local_synchronization=True)
        return rank, ranks, my_pg

    @with_comms()
    def test_subpg_scatter_object(self, device):
        rank, ranks, my_pg = self.setup_sub_pg()
        out_list = [None]
        dist.scatter_object_list(out_list, ranks, src=ranks[0], group=my_pg)
        self.assertEqual(rank, out_list[0])

    @with_comms()
    def test_subpg_all_gather_object(self, device):
        rank, ranks, my_pg = self.setup_sub_pg()
        out_list = [None] * len(ranks)
        dist.all_gather_object(out_list, rank, group=my_pg)
        self.assertEqual(ranks, out_list)

    @with_comms()
    def test_subpg_gather_object(self, device):
        rank, ranks, my_pg = self.setup_sub_pg()
        out_list = [None] * len(ranks) if rank == ranks[0] else None
        dist.gather_object(rank, out_list, dst=ranks[0], group=my_pg)
        if rank == ranks[0]:
            self.assertEqual(ranks, out_list)

    @with_comms()
    def test_subpg_broadcast_object(self, device):
        rank, ranks, my_pg = self.setup_sub_pg()
        out_list = [None]
        if rank == ranks[0]:
            out_list[0] = rank
        dist.broadcast_object_list(out_list, src=ranks[0], group=my_pg)
        self.assertEqual(ranks[0], out_list[0])


instantiate_device_type_tests(TestObjectCollectives, globals(), allow_xpu=True)


if __name__ == "__main__":
    run_tests()
