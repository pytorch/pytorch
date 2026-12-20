# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import contextlib
import itertools
import logging
import random
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed._local_tensor import (
    maybe_disable_local_tensor_mode,
    maybe_run_for_local_tensor,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import (
    DeviceMesh,
    distribute_tensor,
    DTensor,
    Partial,
    Replicate,
    Shard,
)
from torch.distributed.tensor._collective_utils import (
    redistribute_cost,
    shard_dim_alltoall,
)
from torch.distributed.tensor._dtensor_spec import (
    DTensorSpec,
    ShardOrderEntry,
    TensorMeta,
)
from torch.distributed.tensor._redistribute import (
    _FlattenedTransformInfo,
    _gen_transform_infos,
    _optimize_transform_infos,
    _redistribute_cost_sort_key,
    _TransformInfo,
    disable_redistribute_transform_optimization,
    DTensorRedistributePlanner,
    redistribute_local_tensor,
    use_min_cost_redistribution_plan,
)
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor.placement_types import _MaskPartial, _StridedShard
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorContinuousTestBase,
    generate_shard_orders,
    LocalDTensorContinuousTestBase,
    make_full_tensor,
    map_local_tensor_for_rank,
    patched_distribute_tensor as _distribute_tensor,
    redistribute,
)
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.utils._debug_mode import DebugMode


funcol = torch.ops.c10d_functional


class RedistributeTest(DTensorContinuousTestBase):
    world_size = 4

    @parametrize("dtype", [torch.float32, torch.cfloat])
    def test_shard_to_replicate_forward_backward(self, dtype):
        # 1) test shard -> replicate forward
        device_mesh = self.build_device_mesh()
        replica_spec = [Replicate()]

        input_sizes_and_shard_dim = [
            ((self.world_size * 3, 3), 0),
            ((self.world_size * 3 + 1, 3), 0),
            ((self.world_size * 3 + 2, 3), 0),
            ((3, self.world_size * 3), 1),
            ((3, self.world_size * 3 + 1), 1),
            ((3, self.world_size * 3 + 2), 1),
        ]

        comm_mode = CommDebugMode()
        for input_size, shard_dim in input_sizes_and_shard_dim:
            shard_spec = [Shard(shard_dim)]
            expected_tensor = torch.randn(
                input_size, device=self.device_type, requires_grad=True, dtype=dtype
            )
            dtensor = distribute_tensor(expected_tensor, device_mesh, shard_spec)
            with comm_mode:
                reshard_dtensor = dtensor.redistribute(device_mesh, replica_spec)
            self.assertEqual(reshard_dtensor.size(), torch.Size(input_size))
            self.assertEqual(expected_tensor, reshard_dtensor.to_local())
            self.assertEqual(
                comm_mode.get_comm_counts()[funcol.all_gather_into_tensor], 1
            )

            # 2) test shard -> replicate backward:
            # should give gradient as shard
            grad_output = torch.ones_like(reshard_dtensor)
            with comm_mode:
                reshard_dtensor.backward(grad_output)
            grad_input = dtensor.grad
            self.assertEqual(grad_input.placements, shard_spec)
            self.assertEqual(
                grad_input.to_local(),
                torch.ones(dtensor.to_local().size(), dtype=dtype),
            )
            self.assertEqual(comm_mode.get_total_counts(), 0)

    @parametrize("dtype", [torch.float32, torch.cfloat])
    def test_shard_to_partial_sum_forward_backward(self, dtype):
        device_mesh = self.build_device_mesh()
        partial_spec = [Partial("sum")]
        input_sizes = [
            (3, self.world_size - 1),
            (3, self.world_size * 3),
            (3, self.world_size * 3 + 1),
            (3, self.world_size * 3 + 2),
        ]

        for input_size in input_sizes:
            input_tensor = torch.randn(
                input_size, device=self.device_type, requires_grad=True, dtype=dtype
            )
            shard_spec = [Shard(1)]
            shard_dtensor = distribute_tensor(input_tensor, device_mesh, shard_spec)

            comm_mode = CommDebugMode()
            with comm_mode:
                partial_dtensor = shard_dtensor.redistribute(device_mesh, partial_spec)
            self.assertEqual(partial_dtensor.placements, partial_spec)
            self.assertEqual(partial_dtensor.to_local().shape, input_tensor.shape)
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(partial_dtensor.full_tensor(), input_tensor)

            grad_output = DTensor.from_local(
                torch.ones_like(input_tensor),
                device_mesh,
                [Replicate()],
                run_check=False,
            )
            with comm_mode:
                partial_dtensor.backward(grad_output)
            self.assertEqual(shard_dtensor.grad.placements, shard_spec)
            self.assertEqual(
                shard_dtensor.grad.to_local(),
                torch.ones_like(shard_dtensor.to_local()),
            )
            self.assertEqual(comm_mode.get_total_counts(), 0)

    def test_shard_to_partial_sum_graph_based(self):
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn(3, self.world_size * 3 + 1, device=self.device_type)
        shard_dtensor = distribute_tensor(input_tensor, device_mesh, [Shard(1)])

        with use_min_cost_redistribution_plan():
            partial_dtensor = shard_dtensor.redistribute(device_mesh, [Partial("sum")])

        self.assertEqual(partial_dtensor.full_tensor(), input_tensor)

    def test_shard_to_non_sum_partial_raises(self):
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn(3, 12, device=self.device_type)
        shard_dtensor = distribute_tensor(input_tensor, device_mesh, [Shard(1)])

        with self.assertRaisesRegex(
            RuntimeError, "only Shard to Partial\\(sum\\) redistribution"
        ):
            shard_dtensor.redistribute(device_mesh, [Partial("avg")])

    def test_replicate_to_replicate_forward_backward(self):
        device_mesh = self.build_device_mesh()
        replica_spec = [Replicate()]
        local_tensor = torch.randn(12, 3, device=self.device_type, requires_grad=True)

        comm_mode = CommDebugMode()

        # 1) test replicate -> replicate forward
        replica_tensor = distribute_tensor(local_tensor, device_mesh, replica_spec)
        with comm_mode:
            reshard_replica_tensor = replica_tensor.redistribute(
                device_mesh, replica_spec
            )
        self.assertEqual(replica_tensor.size(), local_tensor.size())
        self.assertEqual(replica_tensor, reshard_replica_tensor)
        self.assertEqual(comm_mode.get_total_counts(), 0)

        # 2) test replicate -> replicate backward:
        # should give gradient as replicate
        grad_output = torch.ones_like(reshard_replica_tensor)
        with comm_mode:
            reshard_replica_tensor.backward(grad_output)
        grad_input = replica_tensor.grad
        self.assertEqual(grad_input.placements, replica_spec)
        self.assertEqual(grad_input.to_local(), torch.ones(12, 3))
        self.assertEqual(comm_mode.get_total_counts(), 0)

    @parametrize("dtype", [torch.float32, torch.cfloat])
    def test_partial_to_partial_forward_backward(self, dtype):
        device_mesh = self.build_device_mesh()
        partial_spec = [Partial()]

        # Create a partial tensor - each rank has the same local tensor
        # When reduced, it would be multiplied by world_size
        partial_local = torch.ones(
            12, 3, device=self.device_type, requires_grad=True, dtype=dtype
        )

        comm_mode = CommDebugMode()

        # 1) test partial -> partial forward: should be no-op
        partial_tensor = distribute_tensor(partial_local, device_mesh, partial_spec)

        with comm_mode:
            reshard_partial_tensor = partial_tensor.redistribute(
                device_mesh, partial_spec
            )
        self.assertEqual(partial_tensor.size(), partial_local.size())
        self.assertEqual(partial_tensor, reshard_partial_tensor)
        self.assertEqual(partial_tensor.to_local(), reshard_partial_tensor.to_local())
        # Verify no communication in forward
        self.assertEqual(comm_mode.get_total_counts(), 0)

        # 2) test partial -> partial backward: should be no-op
        grad_output = DTensor.from_local(
            torch.ones(12, 3, device=self.device_type, dtype=dtype),
            device_mesh,
            partial_spec,  # ← Use Partial placement!
        )
        with comm_mode:
            reshard_partial_tensor.backward(grad_output)
        grad_input = partial_tensor.grad
        self.assertEqual(grad_input.placements, partial_spec)
        self.assertEqual(grad_input.to_local(), torch.ones(12, 3, dtype=dtype))
        # Verify no communication in backward
        self.assertEqual(comm_mode.get_total_counts(), 0)

    @parametrize("dtype", [torch.float32, torch.cfloat])
    def test_replicate_to_local_partial_grad(self, dtype):
        device_mesh = self.build_device_mesh()
        replica_spec = [Replicate()]
        local_tensor = torch.randn(
            12, 3, device=self.device_type, requires_grad=True, dtype=dtype
        )

        replica_tensor = distribute_tensor(local_tensor, device_mesh, replica_spec)

        comm_mode = CommDebugMode()

        with comm_mode:
            out = replica_tensor.redistribute(placements=[Replicate()]).to_local(
                grad_placements=[Partial()]
            )
            out.backward(torch.ones_like(out))

        self.assertEqual(comm_mode.get_total_counts(), 1)
        self.assertEqual(comm_mode.get_comm_counts()[funcol.all_reduce], 1)

    def test_replicate_to_shard_forward_backward(self):
        device_mesh = self.build_device_mesh()
        replica_spec = [Replicate()]

        input_sizes_and_shard_dim = [
            ((self.world_size * 3, 3), 0),
            ((self.world_size * 3 + 1, 3), 0),
            ((self.world_size * 3 + 2, 3), 0),
            ((3, self.world_size * 3), 1),
            ((3, self.world_size * 3 + 1), 1),
            ((3, self.world_size * 3 + 2), 1),
        ]

        comm_mode = CommDebugMode()
        for input_size, shard_dim in input_sizes_and_shard_dim:
            shard_spec = [Shard(shard_dim)]
            # 1) test replicate -> shard forward
            local_replica = torch.randn(
                input_size, device=self.device_type, requires_grad=True
            )
            splitted_list = list(
                torch.chunk(local_replica, self.world_size, dim=shard_dim)
            )

            # make local tensor as the element of the corresponding chunked list
            local_tensor = map_local_tensor_for_rank(
                splitted_list, self.rank, lambda tl, r: tl[r]
            )
            replica_tensor = distribute_tensor(local_replica, device_mesh, replica_spec)
            with comm_mode:
                reshard_tensor = replica_tensor.redistribute(device_mesh, shard_spec)
            self.assertEqual(reshard_tensor.size(), replica_tensor.size())
            self.assertEqual(reshard_tensor.placements, shard_spec)
            self.assertEqual(reshard_tensor.to_local(), local_tensor)
            self.assertEqual(comm_mode.get_total_counts(), 0)

            # 2) test replicate -> shard backward:
            # should give gradient as replicate
            grad_output = torch.ones_like(reshard_tensor)
            with comm_mode:
                reshard_tensor.backward(grad_output)
            grad_input = replica_tensor.grad
            self.assertEqual(grad_input.placements, replica_spec)
            self.assertEqual(grad_input.to_local(), torch.ones(input_size))
            self.assertEqual(comm_mode.get_total_counts(), 1)
            self.assertEqual(
                comm_mode.get_comm_counts()[funcol.all_gather_into_tensor], 1
            )

    @parametrize("dtype", [torch.float32, torch.cfloat])
    def test_partial_to_replicate_forward_backward(self, dtype):
        # Although we don't allow user to reshard to produce a partial
        # placement (i.e. user can't reshard to partial), we do allow
        # replicate to partial internally, and also partial to replicate
        # backward should work as expected
        device_mesh = self.build_device_mesh()
        partial_local = torch.ones(
            12, 3, device=self.device_type, requires_grad=True, dtype=dtype
        )
        partial_spec = [Partial()]
        replica_spec = [Replicate()]

        comm_mode = CommDebugMode()
        # test partial -> replicate, which trigger all_reduce
        partial_tensor = DTensor.from_local(partial_local, device_mesh, partial_spec)
        with comm_mode:
            global_partial_tensor = partial_tensor.redistribute(
                device_mesh, replica_spec
            )

        self.assertEqual(partial_tensor.size(), partial_local.size())
        self.assertEqual(
            partial_local * self.world_size, global_partial_tensor.to_local()
        )
        self.assertEqual(comm_mode.get_comm_counts()[funcol.all_reduce], 1)

        # test backward to have replicate grad on partial
        # for from_local backward, we want the replicate() -> partial() to be
        # pass through.
        with comm_mode:
            global_partial_tensor.backward(torch.ones_like(global_partial_tensor))
        self.assertIsNotNone(partial_local.grad)
        self.assertEqual(partial_local.grad.size(), partial_local.size())
        self.assertEqual(
            partial_local.grad, torch.ones_like(partial_local, dtype=dtype)
        )
        self.assertEqual(comm_mode.get_total_counts(), 0)

    def test_independent_mask_partials_to_replicate(self):
        """Reducing two _MaskPartial placements must apply both of their masks.

        Only rank (0, 0) of the 2x2 mesh keeps its value, ranks with a nonzero
        coordinate on mesh dim i are masked out by the i-th placement.
        """
        mesh = init_device_mesh(self.device_type, (2, 2), mesh_dim_names=("A", "B"))
        mesh["A", "B"]._flatten("A_B")
        expected = torch.tensor([1.0, 2.0], device=self.device_type)

        def coordinate(rank, mesh_dim):
            return (rank // 2, rank % 2)[mesh_dim]

        local = map_local_tensor_for_rank(
            expected,
            self.rank,
            lambda t, r: t + 10 * coordinate(r, 0) + 100 * coordinate(r, 1),
        )
        placements = []
        for mesh_dim in range(2):
            placement = _MaskPartial(offset_shape=expected.shape)
            placement.mask_buffer.materialize_mask(
                map_local_tensor_for_rank(
                    expected,
                    self.rank,
                    lambda t, r, d=mesh_dim: torch.full_like(
                        t, coordinate(r, d) != 0, dtype=torch.bool
                    ),
                )
            )
            placements.append(placement)
        spec = DTensorSpec(
            mesh,
            tuple(placements),
            TensorMeta(expected.shape, expected.stride(), expected.dtype),
        )
        src = DTensor(local, spec, requires_grad=False)

        dst = src.redistribute(placements=(Replicate(), Replicate()))

        self.assertEqual(
            dst.to_local(),
            map_local_tensor_for_rank(expected, self.rank, lambda t, r: t.clone()),
        )

    def test_shared_mask_partial_to_replicate(self):
        """One _MaskPartial on both mesh dims shares its mask, which is applied once."""
        mesh = init_device_mesh(self.device_type, (2, 2), mesh_dim_names=("A", "B"))
        mesh["A", "B"]._flatten("A_B")
        base = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device_type)

        def value(rank):
            return base + 10 * rank

        def mask(rank):
            return torch.tensor(
                [(p + rank) % 3 == 0 for p in range(4)], device=self.device_type
            )

        expected = sum(value(r).masked_fill(mask(r), 0) for r in range(self.world_size))
        placement = _MaskPartial(offset_shape=base.shape)
        for _ in range(2):  # one user of the shared mask buffer per mesh dim
            placement.mask_buffer.materialize_mask(
                map_local_tensor_for_rank(base, self.rank, lambda t, r: mask(r))
            )
        spec = DTensorSpec(
            mesh,
            (placement, placement),
            TensorMeta(base.shape, base.stride(), base.dtype),
        )
        local = map_local_tensor_for_rank(base, self.rank, lambda t, r: value(r))
        src = DTensor(local, spec, requires_grad=False)

        dst = src.redistribute(placements=(Replicate(), Replicate()))

        self.assertEqual(
            dst.to_local(),
            map_local_tensor_for_rank(base, self.rank, lambda t, r: expected.clone()),
        )

    def test_replicate_to_replicate_forward_backward_datatype_conversion(self):
        device_mesh = self.build_device_mesh()
        replica_spec = [Replicate()]

        forward_datatypes = [
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            torch.float32,
            torch.bfloat16,
            torch.float32,
            None,
            None,
        ]
        backward_datatypes = [
            torch.bfloat16,
            torch.float32,
            torch.bfloat16,
            torch.float32,
            None,
            None,
            torch.bfloat16,
            torch.float32,
        ]

        comm_mode = CommDebugMode()

        for forward_dtype, backward_dtype in zip(forward_datatypes, backward_datatypes):
            local_tensor = torch.randn(
                12, 3, device=self.device_type, requires_grad=True
            )
            # 1) test replicate -> replicate forward
            #    forward datatype cast to self.forward_dtype and backward datatype cast to self.backward_dtype
            replica_tensor = distribute_tensor(local_tensor, device_mesh, replica_spec)

            with comm_mode:
                reshard_replica_tensor = replica_tensor.redistribute(
                    device_mesh,
                    replica_spec,
                    forward_dtype=forward_dtype,
                    backward_dtype=backward_dtype,
                )
            self.assertEqual(replica_tensor.size(), local_tensor.size())
            self.assertEqual(replica_tensor.to(forward_dtype), reshard_replica_tensor)
            self.assertEqual(comm_mode.get_total_counts(), 0)

            # 2) test replicate -> replicate backward:
            # should give gradient as replicate
            grad_output = torch.ones_like(reshard_replica_tensor)
            with comm_mode:
                reshard_replica_tensor.backward(grad_output)
            grad_input = replica_tensor.grad
            self.assertEqual(grad_input.placements, replica_spec)
            self.assertEqual(grad_input.to_local(), torch.ones(12, 3))
            self.assertEqual(comm_mode.get_total_counts(), 0)

    def test_shard_to_replicate_forward_backward_datatype_conversion(self):
        device_mesh = self.build_device_mesh()
        replica_spec = [Replicate()]

        shard_dim_and_input_sizes = [
            (0, (self.world_size * 3, 3)),
            (0, (self.world_size * 3 + 1, 3)),
            (0, (self.world_size * 3 + 2, 3)),
            (1, (3, self.world_size * 3)),
            (1, (3, self.world_size * 3 + 1)),
            (1, (3, self.world_size * 3 + 2)),
        ]

        forward_datatypes = [
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            torch.float32,
            torch.bfloat16,
            torch.float32,
            None,
            None,
        ]
        backward_datatypes = [
            torch.bfloat16,
            torch.float32,
            torch.bfloat16,
            torch.float32,
            None,
            None,
            torch.bfloat16,
            torch.float32,
        ]

        comm_mode = CommDebugMode()

        for forward_dtype, backward_dtype in zip(forward_datatypes, backward_datatypes):
            for shard_dim, input_size in shard_dim_and_input_sizes:
                # 1) test shard -> replicate forward
                shard_spec = [Shard(shard_dim)]
                expected_tensor = torch.randn(
                    input_size, device=self.device_type, requires_grad=True
                )
                dtensor = distribute_tensor(expected_tensor, device_mesh, shard_spec)
                with comm_mode:
                    reshard_dtensor = dtensor.redistribute(
                        device_mesh,
                        replica_spec,
                        forward_dtype=forward_dtype,
                        backward_dtype=backward_dtype,
                    )
                self.assertEqual(reshard_dtensor.size(), torch.Size(input_size))
                self.assertEqual(
                    expected_tensor.to(forward_dtype), reshard_dtensor.to_local()
                )
                self.assertEqual(
                    comm_mode.get_comm_counts()[funcol.all_gather_into_tensor], 1
                )

                # 2) test shard -> replicate backward:
                # should give gradient as shard
                grad_output = torch.ones_like(reshard_dtensor)
                with comm_mode:
                    reshard_dtensor.backward(grad_output)
                grad_input = dtensor.grad
                self.assertEqual(grad_input.placements, shard_spec)
                self.assertEqual(
                    grad_input.to_local(), torch.ones(dtensor.to_local().size())
                )
                self.assertEqual(comm_mode.get_total_counts(), 0)

    def test_replicate_to_partial(self):
        device_mesh = self.build_device_mesh()
        local_tensor = torch.randn(12, 3, device=self.device_type, requires_grad=True)
        partial_spec = Partial()
        replica_spec = Replicate()
        # 1) test replicate -> partial forward
        replica_tensor = distribute_tensor(local_tensor, device_mesh, [replica_spec])
        with self.assertRaisesRegex(RuntimeError, "Can not redistribute"):
            partial_tensor = replica_tensor.redistribute(device_mesh, [partial_spec])

        from torch.distributed.tensor._redistribute import Redistribute

        comm_mode = CommDebugMode()

        dt = replica_tensor.dtype
        with comm_mode:
            partial_tensor = Redistribute.apply(
                replica_tensor,
                device_mesh,
                [partial_spec],
                False,
                {
                    "op_dtype": dt,
                    "out_dtype": dt,
                    "backward_options": {"op_dtype": dt, "out_dtype": dt},
                },
            )
        self.assertEqual(partial_tensor.size(), local_tensor.size())
        # test it successfully zero out the contents on other ranks
        self.assertEqual(
            replica_tensor.to_local() / self.world_size, partial_tensor.to_local()
        )
        self.assertEqual(comm_mode.get_total_counts(), 0)

        # replicate to partial on sub groups
        local_tensor = torch.randn(12, 3, device=self.device_type)
        device_mesh = DeviceMesh(
            self.device_type,
            torch.arange(self.world_size).reshape(self.world_size // 2, 2),
        )
        # 1) test replicate -> partial on 2d-mesh subgroups
        replica_tensor = distribute_tensor(
            local_tensor, device_mesh, [replica_spec, replica_spec]
        )
        dt = replica_tensor.dtype
        with comm_mode:
            partial_tensor = Redistribute.apply(
                replica_tensor,
                device_mesh,
                [partial_spec, partial_spec],
                False,
                {
                    "op_dtype": dt,
                    "out_dtype": dt,
                    "backward_options": {"op_dtype": dt, "out_dtype": dt},
                },
            )
        self.assertEqual(partial_tensor.size(), local_tensor.size())

        self.assertEqual(
            replica_tensor.to_local() / self.world_size,
            partial_tensor.to_local(),
        )
        self.assertEqual(comm_mode.get_total_counts(), 0)

    @parametrize("dtype", [torch.float32, torch.cfloat])
    def test_partial_to_shard(self, dtype):
        device_mesh = self.build_device_mesh()
        partial_spec = [Partial()]
        my_rank = self.rank

        input_sizes_and_shard_dim = [
            ((self.world_size * 3, 3), 0),
            ((self.world_size * 3 + 1, 3), 0),
            ((self.world_size * 3 + 2, 3), 0),
            ((self.world_size - 1, 3), 0),
            ((3, self.world_size * 3), 1),
            ((3, self.world_size * 3 + 1), 1),
            ((3, self.world_size * 3 + 2), 1),
            ((3, self.world_size - 1), 1),
        ]

        comm_mode = CommDebugMode()

        for input_size, shard_dim in input_sizes_and_shard_dim:
            shard_spec = [Shard(shard_dim)]

            partial_local = torch.ones(input_size, device=self.device_type, dtype=dtype)
            partial_tensor = DTensor.from_local(
                partial_local, device_mesh, partial_spec, run_check=False
            )

            full_chunk_size = (
                input_size[shard_dim] + self.world_size - 1
            ) // self.world_size
            chunk_sizes = [
                max(
                    min(input_size[shard_dim], full_chunk_size * (idx + 1))
                    - full_chunk_size * idx,
                    0,
                )
                for idx in range(self.world_size)
            ]

            @maybe_run_for_local_tensor
            def _compute_local_shape(rank) -> list[int]:
                local_shape = list(input_size)
                local_shape[shard_dim] = chunk_sizes[rank]
                return local_shape

            local_shape = _compute_local_shape(my_rank)

            # test partial to shard, trigger reduce_scatter
            with comm_mode:
                scatter_shard_tensor = partial_tensor.redistribute(
                    device_mesh, shard_spec
                )
            self.assertEqual(scatter_shard_tensor.size(), partial_tensor.size())
            self.assertEqual(scatter_shard_tensor.placements, shard_spec)
            self.assertEqual(
                scatter_shard_tensor.to_local(),
                torch.ones(local_shape, dtype=dtype) * self.world_size,
            )
            self.assertEqual(
                comm_mode.get_comm_counts()[funcol.reduce_scatter_tensor], 1
            )

    @parametrize("shard_dim", [0, 1])
    @parametrize("dim_size_offset", [-1, 1, 2])
    def test_partial_to_shard_uneven_matches_shard_placement(
        self, shard_dim, dim_size_offset
    ):
        device_mesh = self.build_device_mesh()
        input_size = [3, 3]
        input_size[shard_dim] = self.world_size + dim_size_offset
        partial_local = torch.arange(
            input_size[0] * input_size[1],
            dtype=torch.float32,
            device=self.device_type,
        ).reshape(input_size)
        partial_tensor = DTensor.from_local(
            partial_local,
            device_mesh,
            [Partial()],
            run_check=False,
        )

        actual = partial_tensor.redistribute(device_mesh, [Shard(shard_dim)])
        expected = distribute_tensor(
            partial_local * self.world_size,
            device_mesh,
            [Shard(shard_dim)],
        )

        self.assertEqual(actual.to_local(), expected.to_local())

    def test_partial_to_shard_uneven_ops(self):
        device_mesh = self.build_device_mesh()
        my_rank = device_mesh.get_local_rank()
        shard_dim = 0
        input_size = (self.world_size + 1, 2)

        @maybe_run_for_local_tensor
        def _make_tensors(rank):
            partial_local = torch.full(input_size, rank + 1.0, device=self.device_type)
            full_chunk_size = (
                input_size[shard_dim] + self.world_size - 1
            ) // self.world_size
            shard_start = full_chunk_size * rank
            logical_size = max(
                min(input_size[shard_dim] - shard_start, full_chunk_size), 0
            )
            expected_shape = list(input_size)
            expected_shape[shard_dim] = logical_size
            expected = torch.full(
                expected_shape,
                self.world_size * (self.world_size + 1) / 2,
                device=self.device_type,
            )
            return partial_local, expected

        partial_local, expected = _make_tensors(my_rank)

        with DebugMode(record_torchfunction=False) as debug_mode:
            output = Shard(shard_dim)._reduce_shard_tensor(
                partial_local, device_mesh, "sum", mesh_dim=0
            )

        self.assertEqual(output, expected)

        debug_str = debug_mode.debug_string()
        self.assertNotIn("aten::split", debug_str)
        self.assertNotIn("aten::cat", debug_str)

    def _test_all_gather_optimization(
        self,
        global_shape: tuple[int, ...],
        placements_src: list,
        placements_dst: list,
        should_use_view: bool,
    ):
        """
        Helper method to test all_gather optimization behavior.

        Args:
            global_shape: Shape of the global tensor
            placements_src: Source placements for distribution
            placements_dst: Destination placements for redistribution
            should_use_view: Whether the optimization should use view (True) or split+cat (False)
        """
        device_mesh = DeviceMesh(
            self.device_type, torch.arange(self.world_size).reshape(2, 2)
        )

        global_tensor = torch.randn(*global_shape, device=self.device_type)
        dt = distribute_tensor(global_tensor, device_mesh, placements_src)

        # Capture the operations
        with DebugMode(record_torchfunction=False) as debug_mode:
            result = dt.redistribute(device_mesh, placements_dst)

        debug_str = debug_mode.debug_string()

        # Verify optimization behavior
        if should_use_view:
            # Should see 'view' but not 'split' or 'cat'
            self.assertIn("aten::view", debug_str)
            self.assertNotIn("aten::split", debug_str)
            self.assertNotIn("aten::cat", debug_str)
        else:
            # Should see 'split' and 'cat'
            self.assertIn("aten::split", debug_str)
            self.assertIn("aten::cat", debug_str)

        # Verify correctness: result should have the right placements
        self.assertEqual(result.placements, placements_dst)

        # Verify correctness: local tensor contents should match expected
        expected_dt = distribute_tensor(global_tensor, device_mesh, placements_dst)
        self.assertEqual(result.to_local(), expected_dt.to_local())

    def test_all_gather_view_optimization_batch1(self):
        """
        Test that all_gather with gather_dim=1 and batch=1 uses a pure view
        instead of split+cat. This optimization avoids unnecessary copies.
        """
        # Test case: Shard on dim 1 on both mesh dimensions, then redistribute
        # to unshard on the last mesh dim. With batch=1 on the first dimension,
        # the all_gather should use a pure view operation.
        self._test_all_gather_optimization(
            global_shape=(1, 32, 24),
            placements_src=[Shard(1), Shard(1)],
            placements_dst=[Shard(1), Replicate()],
            should_use_view=True,
        )

    def test_all_gather_no_optimization_gather_dim_not_1(self):
        """
        Test that all_gather with batch=1 but gather_dim != 1 still falls back
        to split+cat, since the view optimization only applies to gather_dim=1.
        """
        # Test case: Shard on dim 2, then redistribute to unshard on last mesh dim.
        # Even though batch=1 on first dimension, gather_dim will be 2 (not 1),
        # so we can't use the view optimization.
        self._test_all_gather_optimization(
            global_shape=(1, 32, 24),
            placements_src=[Shard(2), Shard(2)],
            placements_dst=[Shard(2), Replicate()],
            should_use_view=False,
        )

    def test_all_gather_split_cat_fallback_batch_gt_1(self):
        """
        Test that all_gather with gather_dim=1 and batch>1 falls back to
        split+cat (not optimized to view since that would require a copy).
        """
        # Test case: Similar to batch=1 test, but with batch=4 on first dimension.
        # This should fall back to split+cat since the view optimization
        # doesn't apply when batch > 1.
        self._test_all_gather_optimization(
            global_shape=(4, 32, 24),
            placements_src=[Shard(1), Shard(1)],
            placements_dst=[Shard(1), Replicate()],
            should_use_view=False,
        )

    def test_redistribute_negative_shard_dim(self):
        device_mesh = self.build_device_mesh()
        local_tensor = torch.randn(12, 3, device=self.device_type, requires_grad=True)
        shard_spec = [Shard(1)]
        shard_minus_spec = [Shard(-1)]

        shard_tensor = distribute_tensor(local_tensor, device_mesh, shard_spec)
        self.assertEqual(shard_tensor.placements[0].dim, 1)
        reshard_tensor = shard_tensor.redistribute(device_mesh, shard_minus_spec)
        self.assertEqual(reshard_tensor.placements[0].dim, 1)

    def test_shard_to_replicate_local_tensor_contiguous(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/173041.
        # When the sharded dim is not evenly divisible by world_size the unpad
        # step in Shard._to_replicate_tensor uses narrow(), which on a non-leading
        # dim produces a non-contiguous view. The resulting local tensor then
        # breaks downstream view ops (e.g. inside parallelized nn.Linear).
        device_mesh = self.build_device_mesh()

        # world_size=4 here, so sizes like 13/14/15/31 are uneven on the sharded dim.
        test_cases = [
            # (shape, shard_dim)
            ((4, 13, 8), 1),
            ((4, 14, 8), 1),
            ((4, 15, 8), 1),
            ((3, 31, 10), 1),  # shape from the original issue repro
            ((4, 8, 13), 2),
            ((13, 8), 0),
            ((8, 13), 1),
        ]

        for shape, shard_dim in test_cases:
            full_tensor = torch.randn(shape, device=self.device_type)
            dt_rep = distribute_tensor(full_tensor, device_mesh, [Replicate()])
            dt_shard = dt_rep.redistribute(device_mesh, [Shard(shard_dim)])
            dt_back_rep = dt_shard.redistribute(device_mesh, [Replicate()])

            self.assertTrue(
                dt_back_rep._local_tensor.is_contiguous(),
                lambda msg: f"{msg}\nLocal tensor should be contiguous after Shard({shard_dim})->Replicate "
                f"for shape {shape}. Got stride {dt_back_rep._local_tensor.stride()}",
            )
            self.assertTrue(dt_back_rep.is_contiguous())
            self.assertEqual(dt_back_rep.to_local(), full_tensor)

    def test_redistribute_uneven_sharding(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size).reshape(2, 2))
        data_to_test = [
            # uneven on last mesh dim
            torch.randn((10, 5), device=self.device_type),
            # uneven on both mesh dims
            torch.randn((9, 5), device=self.device_type),
            # smaller than mesh dim shape
            torch.randn((3, 5), device=self.device_type),
            torch.randn((1, 3), device=self.device_type),
        ]

        sharding_to_tests = [
            [Shard(0), Shard(0)],
            [Shard(0), Shard(1)],
        ]

        for input_tensor in data_to_test:
            for placements in sharding_to_tests:
                dt = distribute_tensor(input_tensor, mesh, placements)
                dt_full_tensor = dt.full_tensor()
                self.assertEqual(dt_full_tensor, input_tensor)

    @skip_if_lt_x_gpu(4)
    @parametrize("dtype", [torch.float32, torch.cfloat])
    def test_redistribute_shard_dim_change(self, dtype):
        # test 1d device mesh
        mesh_1d = self.build_device_mesh()
        data_to_test = [
            # evenly sharded case
            torch.randn((8, 8), device=self.device_type, dtype=dtype),
            # 3d or more dims
            torch.randn((8, 8, 8), device=self.device_type, dtype=dtype),
            # uneven case 1
            torch.randn((8, 5), device=self.device_type, dtype=dtype),
            # uneven case 2
            torch.randn((5, 8), device=self.device_type, dtype=dtype),
            # uneven case 3
            torch.randn((5, 5), device=self.device_type, dtype=dtype),
        ]

        sharding_src_dst_pairs = [([Shard(0)], [Shard(1)]), ([Shard(1)], [Shard(0)])]

        comm_mode = CommDebugMode()

        for input_data in data_to_test:
            for src, dst in sharding_src_dst_pairs:
                expected_dt = distribute_tensor(input_data.clone(), mesh_1d, dst)
                sharded_dt = distribute_tensor(input_data, mesh_1d, src)
                with comm_mode:
                    out_dt = sharded_dt.redistribute(mesh_1d, dst)
                self.assertEqual(out_dt.placements, expected_dt.placements)
                local_out_dt = out_dt.to_local()
                local_expected_dt = expected_dt.to_local()
                self.assertEqual(out_dt.to_local(), expected_dt.to_local())
                if torch.accelerator.is_available():
                    self.assertEqual(
                        comm_mode.get_comm_counts()[
                            torch.ops._dtensor.shard_dim_alltoall
                        ],
                        1,
                    )
                else:
                    # TODO: Integrate local tensor with CommDebugMode
                    if not self.is_local_tensor_enabled:
                        self.assertEqual(
                            comm_mode.get_comm_counts()[funcol.all_gather_into_tensor],
                            1,
                        )

        # test 2d device mesh
        mesh_2d = DeviceMesh(
            self.device_type, torch.arange(self.world_size).reshape(2, 2)
        )
        data_to_test_2d = [
            # evenly sharded case
            torch.randn((8, 8), device=self.device_type, dtype=dtype),
            # 3d or more dims
            torch.randn((8, 8, 8), device=self.device_type, dtype=dtype),
            # uneven case 1
            torch.randn((8, 5), device=self.device_type, dtype=dtype),
            # uneven case 2
            torch.randn((5, 8), device=self.device_type, dtype=dtype),
            # uneven case 3
            torch.randn((5, 5), device=self.device_type, dtype=dtype),
        ]
        sharding_src_dst_pairs_2d = [
            ([Shard(0), Shard(1)], [Shard(0), Shard(0)]),
            ([Shard(0), Shard(1)], [Shard(1), Shard(0)]),
            ([Shard(0), Shard(0)], [Shard(1), Shard(1)]),
        ]
        comm_counts_2d = [
            1,  # 1: S1 -> S0
            2,  # 1: S1 -> R, 0: S0 -> S1, 1: R -> S0
            2,  # 1: S0 -> R, 0: S0 -> S1, 1: R -> S1
        ]

        for input_data in data_to_test_2d:
            if input_data.ndim > 2:
                sharding_spec_combs = sharding_src_dst_pairs_2d + [
                    ([Shard(0), Shard(2)], [Shard(1), Shard(0)]),
                    ([Shard(1), Shard(1)], [Shard(1), Shard(2)]),
                ]
                comm_counts_2d = comm_counts_2d + [
                    2,  # 1. S2 -> R, 0: S0 -> S1, 1: R -> S0
                    1,  # 1: S1 -> S2
                ]
            else:
                sharding_spec_combs = sharding_src_dst_pairs_2d

            for idx, (src, dst) in enumerate(sharding_spec_combs):
                expected_dt = distribute_tensor(input_data.clone(), mesh_2d, dst)
                sharded_dt = distribute_tensor(input_data, mesh_2d, src)
                with comm_mode:
                    out_dt = sharded_dt.redistribute(mesh_2d, dst)

                self.assertEqual(out_dt.placements, expected_dt.placements)
                if not self.is_local_tensor_enabled:
                    self.assertEqual(comm_mode.get_total_counts(), comm_counts_2d[idx])

                local_out_dt = out_dt.to_local()
                local_expected_dt = expected_dt.to_local()
                self.assertEqual(local_out_dt, local_expected_dt)

    @parametrize("dtype", [torch.float32, torch.cfloat])
    def test_shard_dim_alltoall(self, dtype):
        # init 2d mesh here so we can test when group_rank != global_rank
        mesh = init_device_mesh(self.device_type, (2, 2))
        tensor = torch.randn(12, self.world_size, device=self.device_type, dtype=dtype)
        new_tensor = shard_dim_alltoall(tensor, 0, 1, mesh, 0)

        meta_tensor = torch.randn(12, self.world_size, device="meta")
        new_meta_tensor = shard_dim_alltoall(meta_tensor, 0, 1, mesh, 0)

        self.assertEqual(new_tensor.shape, new_meta_tensor.shape)
        self.assertEqual(new_tensor.stride(), new_meta_tensor.stride())

    def test_one_chunk_mesh(self):
        # mesh size is 1 on second dim
        mesh = init_device_mesh(self.device_type, (4, 1))

        srcs = [Shard(1), Replicate(), Partial()]
        dsts = [Shard(0), Shard(1), Replicate()]

        comm_mode = CommDebugMode()

        for src, dst in itertools.product(srcs, dsts):
            tensor = torch.randn(16, 8, device=self.device_type)
            dt = DTensor.from_local(tensor, mesh, [Shard(0), src])

            with comm_mode:
                out = dt.redistribute(mesh, [Shard(0), dst])

            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(out.placements, [Shard(0), dst])

    def test_redistribute_to_partial(self):
        mesh = init_device_mesh(self.device_type, (2, 2))

        tensor = torch.randn(12, 8, device=self.device_type)

        test_cases = [
            # Partial to Partial is allowed
            ([Partial(), Shard(0)], [Partial(), Shard(0)], True),
            ([Partial(), Shard(0)], [Partial(), Shard(1)], True),
            ([Shard(0), Partial()], [Replicate(), Partial()], True),
            ([Shard(0), Partial("prod")], [Replicate(), Partial("prod")], True),
            # Non-Partial to Partial is NOT allowed
            ([Shard(0), Replicate()], [Shard(0), Partial()], False),
            ([Shard(0), Replicate()], [Replicate(), Partial()], False),
            ([Shard(0), Shard(1)], [Replicate(), Partial()], True),
            # Partial to partial is allowed, if only the reduction ops is the same
            ([Shard(0), Partial("prod")], [Replicate(), Partial("sum")], False),
        ]

        for src, dst, allow in test_cases:
            dt = DTensor.from_local(tensor, mesh, src)
            raise_context = (
                self.assertRaisesRegex(RuntimeError, "Can not redistribute")
                if not allow
                else contextlib.nullcontext()
            )

            with raise_context:
                out = dt.redistribute(mesh, dst)
                self.assertEqual(out.placements, dst)

    def test_replicate_to_partial_different_reduce_ops(self):
        """
        Test that Replicate -> Partial transitions work for all reduce op types.

        This test verifies that the redistribution planner dynamically considers
        only the reduce ops present in src/dst placements, rather than hardcoding
        specific reduce ops like "sum" and "avg".
        """
        device_mesh = self.build_device_mesh()
        local_tensor = torch.randn(12, 3, device=self.device_type)

        from torch.distributed.tensor._redistribute import Redistribute

        comm_mode = CommDebugMode()

        # Test each reduce op type for R->P transitions
        for reduce_op in ("sum", "avg", "min", "max"):
            # Create replicated tensor
            replica_tensor = distribute_tensor(local_tensor, device_mesh, [Replicate()])

            # Apply R->P transition with the specified reduce_op
            partial_spec = Partial(reduce_op)
            dt = replica_tensor.dtype
            with comm_mode:
                partial_tensor = Redistribute.apply(
                    replica_tensor,
                    device_mesh,
                    [partial_spec],
                    False,
                    {
                        "op_dtype": dt,
                        "out_dtype": dt,
                        "backward_options": {"op_dtype": dt, "out_dtype": dt},
                    },
                )

            self.assertEqual(partial_tensor.size(), local_tensor.size())
            self.assertEqual(partial_tensor.placements, (partial_spec,))
            # R->P should be a local operation (no communication)
            self.assertEqual(comm_mode.get_total_counts(), 0)

            # Verify the local tensor content is correct based on the reduce_op
            if reduce_op == "sum":
                # For sum, the local tensor should be divided by world_size
                self.assertEqual(
                    replica_tensor.to_local() / self.world_size,
                    partial_tensor.to_local(),
                )
            elif reduce_op in ("avg", "min", "max"):
                # For avg/min/max, the R->P transition is a no-op (identity)
                self.assertEqual(
                    replica_tensor.to_local(),
                    partial_tensor.to_local(),
                )

    def test_planner_search_does_not_depend_on_earlier_searches(self):
        # The planner is cached per (mesh, tensor meta). Its search must only
        # use the _StridedShard targets and Partial reduce ops of the current
        # (src, dst), not ones collected by earlier searches.
        from torch.distributed.tensor._redistribute import (
            _gen_transform_infos_non_cached,
            clear_redistribute_planner_cache,
        )

        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size).reshape(2, 2))
        x = torch.empty(6, 4, 6)
        meta = TensorMeta(x.shape, x.stride(), x.dtype)

        def plan(src, dst):
            infos = _gen_transform_infos_non_cached(
                DTensorSpec(mesh, src, meta, use_strided_shard_as_shard_order=False),
                DTensorSpec(mesh, dst, meta, use_strided_shard_as_shard_order=False),
                use_graph_based_transform=True,
            )
            return [(t.mesh_dim, t.src_dst_placements) for t in infos]

        src, dst = (Replicate(), Shard(0)), (Replicate(), Shard(2))
        clear_redistribute_planner_cache()
        cold = plan(src, dst)
        self.assertEqual(
            cold,
            [
                (1, (Shard(0), Replicate())),
                (1, (Replicate(), Shard(2))),
            ],
        )
        clear_redistribute_planner_cache()
        # Searches whose targets hold a _StridedShard or a Partial("max").
        plan(
            (Replicate(), Replicate()), (Replicate(), _StridedShard(2, split_factor=3))
        )
        plan((Replicate(), Replicate()), (Partial("max"), Replicate()))
        self.assertEqual(plan(src, dst), cold)

    @parametrize("dtype", [torch.int64, torch.int32, torch.bool])
    def test_replicate_to_partial_sum_integer(self, dtype):
        # Partitioning by true division would turn integer locals into float,
        # changing the dtype and losing precision for large int64 values.
        device_mesh = self.build_device_mesh()
        from torch.distributed.tensor._redistribute import Redistribute

        if dtype == torch.bool:
            full = torch.tensor([True, False, True], device=self.device_type)
        else:
            value = 2**40 + 1 if dtype == torch.int64 else 7
            full = torch.tensor([value, -3, 0], dtype=dtype, device=self.device_type)

        def assert_split_on_first_rank(dt):
            # Mesh coordinate 0 keeps the value and the other ranks hold zeros
            # (for bool, a split leaving True everywhere would sum the same).
            self.assertEqual(dt.placements, (Partial("sum"),))
            local = dt.to_local()
            if self.is_local_tensor_enabled:
                local_by_rank = dict(local._local_tensors)
            else:
                local_by_rank = {self.rank: local}
            for rank, t in local_by_rank.items():
                expected = full if rank == 0 else torch.zeros_like(full)
                self.assertEqual(t, expected, exact_dtype=True)
            self.assertEqual(dt.full_tensor(), full, exact_dtype=True)

        replica = distribute_tensor(full, device_mesh, [Replicate()])
        with CommDebugMode() as comm_mode:
            partial = Redistribute.apply(
                replica,
                device_mesh,
                [Partial("sum")],
                False,
                {
                    "op_dtype": dtype,
                    "out_dtype": dtype,
                    "backward_options": {"op_dtype": dtype, "out_dtype": dtype},
                },
            )
        self.assertEqual(comm_mode.get_total_counts(), 0)
        assert_split_on_first_rank(partial)

        # distribute_tensor to Partial("sum") uses the same partition.
        assert_split_on_first_rank(
            distribute_tensor(full, device_mesh, [Partial("sum")])
        )

    def test_replicate_partial_sum_bool_round_trip(self):
        # Bool sum reduces as logical OR, so Replicate -> Partial("sum") keeps
        # the value on mesh coordinate 0 and False elsewhere, and reducing back
        # to Replicate restores it exactly, as bool.
        device_mesh = self.build_device_mesh()
        full = torch.tensor(
            [[True, False, True], [False, False, True]], device=self.device_type
        )

        def check_split(partial):
            self.assertEqual(partial.placements, (Partial("sum"),))
            local = partial.to_local()
            if self.is_local_tensor_enabled:
                local_by_rank = dict(local._local_tensors)
            else:
                local_by_rank = {self.rank: local}
            for rank, t in local_by_rank.items():
                expected = full if rank == 0 else torch.zeros_like(full)
                self.assertEqual(t, expected, exact_dtype=True)

        # Explicit distribute, and the implicit partition add(R, P(sum)) does.
        partial = distribute_tensor(full, device_mesh, [Partial("sum")])
        check_split(partial)
        replica = distribute_tensor(full, device_mesh, [Replicate()])
        no_op = distribute_tensor(torch.zeros_like(full), device_mesh, [Partial("sum")])
        with CommDebugMode() as comm_mode:
            added = torch.add(replica, no_op)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        check_split(added)

        for p in (partial, added):
            back = p.redistribute(device_mesh, [Replicate()])
            self.assertEqual(back.placements, (Replicate(),))
            self.assertEqual(back.to_local(), full, exact_dtype=True)
            self.assertEqual(p.full_tensor(), full, exact_dtype=True)

    def test_add_replicate_partial_sum_integer(self):
        # add(R, P(sum)) partitions the Replicate operand instead of reducing
        # the partial one; the result must stay int64 and exact.
        device_mesh = self.build_device_mesh()
        big = 2**40 + 1
        r = distribute_tensor(
            torch.tensor([big], device=self.device_type), device_mesh, [Replicate()]
        )
        p = distribute_tensor(
            torch.tensor([1], device=self.device_type), device_mesh, [Partial("sum")]
        )
        with CommDebugMode() as comm_mode:
            out = torch.add(r, p)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(out.placements, (Partial("sum"),))
        self.assertEqual(out.dtype, torch.int64)
        self.assertEqual(out.to_local().dtype, torch.int64)
        self.assertEqual(
            out.full_tensor(), torch.tensor([big + 1], device=self.device_type)
        )

    def test_replicate_to_partial_planner_reduce_op_collection(self):
        """
        Test that the redistribution planner correctly collects reduce ops from
        src/dst placements and only considers those in graph exploration.

        This verifies the optimization that avoids naively expanding the graph
        to include all possible reduce op types.
        """
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
        from torch.distributed.tensor._redistribute import get_redistribute_planner

        device_mesh = self.build_device_mesh()
        local_tensor = torch.randn(12, 3, device=self.device_type)
        tensor_meta = TensorMeta(
            shape=local_tensor.size(),
            stride=local_tensor.stride(),
            dtype=local_tensor.dtype,
        )

        # Test case 1: Replicate -> Partial("min") should only consider "min"
        src_spec = DTensorSpec(
            device_mesh,
            (Replicate(),),
            tensor_meta=tensor_meta,
        )
        dst_spec = DTensorSpec(
            device_mesh,
            (Partial("min"),),
            tensor_meta=tensor_meta,
        )

        planner = get_redistribute_planner(device_mesh, tensor_meta)
        # Clear any cached state from previous tests
        planner.partial_reduce_ops_in_target.clear()
        planner.generate_graph_based_transform_infos(
            src_spec, dst_spec, tuple(local_tensor.size())
        )

        # The planner should have collected "min" as the only reduce op
        self.assertEqual(
            planner.partial_reduce_ops_in_target,
            {"min"},
            "Planner should only consider reduce ops from src/dst placements",
        )

        # Test case 2: Partial("max") -> Replicate should only consider "max"
        src_spec2 = DTensorSpec(
            device_mesh,
            (Partial("max"),),
            tensor_meta=tensor_meta,
        )
        dst_spec2 = DTensorSpec(
            device_mesh,
            (Replicate(),),
            tensor_meta=tensor_meta,
        )

        planner2 = get_redistribute_planner(device_mesh, tensor_meta)
        planner2.partial_reduce_ops_in_target.clear()
        planner2.generate_graph_based_transform_infos(
            src_spec2, dst_spec2, tuple(local_tensor.size())
        )

        self.assertEqual(
            planner2.partial_reduce_ops_in_target,
            {"max"},
            "Planner should collect reduce ops from source placements too",
        )

        # Test case 3: Multiple Partial types in 2D mesh
        mesh_2d = DeviceMesh(
            self.device_type,
            torch.arange(self.world_size).reshape(2, 2),
        )
        tensor_meta_2d = TensorMeta(
            shape=local_tensor.size(),
            stride=local_tensor.stride(),
            dtype=local_tensor.dtype,
        )

        src_spec3 = DTensorSpec(
            mesh_2d,
            (Partial("sum"), Replicate()),
            tensor_meta=tensor_meta_2d,
        )
        dst_spec3 = DTensorSpec(
            mesh_2d,
            (Replicate(), Partial("avg")),
            tensor_meta=tensor_meta_2d,
        )

        planner3 = get_redistribute_planner(mesh_2d, tensor_meta_2d)
        planner3.partial_reduce_ops_in_target.clear()
        planner3.generate_graph_based_transform_infos(
            src_spec3, dst_spec3, tuple(local_tensor.size())
        )

        self.assertEqual(
            planner3.partial_reduce_ops_in_target,
            {"sum", "avg"},
            "Planner should collect all reduce ops from both src and dst",
        )

    def test_redistribute_zero_size_shards(self):
        # Adding this test to ensure sharding works when tensor size < mesh size.
        # Tests correct redistribution with world size = 4, tensor dim size = 2,
        # ranks 2 & 3 have empty local shards.
        mesh = self.build_device_mesh()

        full_tensor = torch.randn(2, 8, device=self.device_type)
        dt = distribute_tensor(full_tensor, mesh, [Shard(0)])

        # Verify some ranks have zero-size local tensors
        if not self.is_local_tensor_enabled:
            if self.rank < 2:
                self.assertEqual(dt._local_tensor.shape, (1, 8))
            else:
                self.assertEqual(dt._local_tensor.shape, (0, 8))

        # Test Shard(0) -> Replicate()
        dt_rep = dt.redistribute(mesh, [Replicate()])
        self.assertEqual(dt_rep._local_tensor.shape, (2, 8))
        self.assertEqual(dt_rep.full_tensor(), dt.full_tensor())

        # Test Shard(0) -> Shard(1)
        dt_shard1 = dt.redistribute(mesh, [Shard(1)])
        # With mesh=4 and dim 1 size=8, each rank has local shape (2, 2)
        self.assertEqual(dt_shard1._local_tensor.shape, (2, 2))
        self.assertEqual(dt_shard1.full_tensor(), dt.full_tensor())

    @parametrize("dtype", [torch.float32])
    def test_shard_to_replicate_forward_backward_backward(self, dtype):
        # 1) test shard -> replicate forward
        device_mesh = self.build_device_mesh()
        replica_spec = [Replicate()]

        input_sizes_and_shard_dim = [
            ((self.world_size * 3, 3), 0),
            ((self.world_size * 3 + 1, 3), 0),
            ((self.world_size * 3 + 2, 3), 0),
            ((3, self.world_size * 3), 1),
            ((3, self.world_size * 3 + 1), 1),
            ((3, self.world_size * 3 + 2), 1),
        ]

        activation = torch.nn.ReLU()

        comm_mode = CommDebugMode()
        for input_size, shard_dim in input_sizes_and_shard_dim:
            shard_spec = [Shard(shard_dim)]
            weight_ref = torch.nn.Parameter(torch.randn([]))
            weight = distribute_tensor(weight_ref, device_mesh, replica_spec)
            expected_tensor = torch.randn(
                input_size, device=self.device_type, requires_grad=True, dtype=dtype
            )
            dtensor = distribute_tensor(expected_tensor, device_mesh, shard_spec)
            dtensor_act = activation(dtensor * weight)
            expected_tensor_act = torch.square(activation(expected_tensor * weight_ref))
            with comm_mode:
                reshard_dtensor_act = torch.square(dtensor_act.full_tensor())
            self.assertEqual(reshard_dtensor_act.size(), torch.Size(input_size))
            self.assertEqual(expected_tensor_act, reshard_dtensor_act)
            self.assertEqual(
                comm_mode.get_comm_counts()[funcol.all_gather_into_tensor], 1
            )

            # 2) test shard -> replicate backward:
            output_dist = reshard_dtensor_act.mean()
            output_ref = expected_tensor_act.mean()
            self.assertEqual(output_ref, output_dist)
            grad_input_ref = torch.autograd.grad(
                outputs=output_ref, inputs=expected_tensor, create_graph=True
            )[0]
            with comm_mode:
                grad_input = torch.autograd.grad(
                    outputs=output_dist, inputs=dtensor, create_graph=True
                )[0].full_tensor()
            self.assertEqual(
                comm_mode.get_comm_counts()[funcol.all_gather_into_tensor], 1
            )
            self.assertEqual(grad_input, grad_input_ref)

            # 3) test grad weight for shard -> replicate double-backward:
            grad_input_ref.mean().backward()
            with comm_mode:
                grad_input.mean().backward()
            self.assertEqual(
                comm_mode.get_comm_counts()[funcol.all_gather_into_tensor], 1
            )
            self.assertEqual(weight_ref.grad, weight.grad.full_tensor())


instantiate_parametrized_tests(RedistributeTest)


class MultiDimRedistributeTest(DTensorContinuousTestBase):
    world_size = 8

    def test_multi_dim_mesh(self):
        devices = torch.arange(self.world_size)
        for mesh_shape in [devices, devices.view(4, 2), devices.view(2, 2, 2)]:
            mesh_shape = torch.arange(self.world_size).view(-1, 2)
            device_mesh = DeviceMesh(self.device_type, mesh_shape)
            tensor_shape = (16, 24)

            if torch.distributed.get_rank() == 0:
                full_tensor = torch.randn(*tensor_shape)
            else:
                # these should be entirely ignored
                # because distribute_tensor is expected to override shards in ranks != 0
                full_tensor = torch.ones(*tensor_shape)

            possibilities = [Replicate()] + [Shard(i) for i in range(full_tensor.ndim)]
            all_outputs = list(itertools.product(*(mesh_shape.ndim * [possibilities])))
            all_inputs = list(
                itertools.product(*(mesh_shape.ndim * [possibilities + [Partial()]]))
            )

            for inputs in all_inputs:
                # if partial, temporarily make it Replicated, then replace replicated with partial afterwards
                repl_inputs = [Replicate() if s.is_partial() else s for s in inputs]
                dt = distribute_tensor(full_tensor, device_mesh, repl_inputs)

                if repl_inputs != inputs:
                    # create a new DTensor reinterpreting some of the replicated entries as "Partial"
                    dt = DTensor.from_local(
                        dt.to_local(), device_mesh, inputs, run_check=False
                    )

                for outputs in all_outputs:
                    # redistribute on target outputs
                    dt2 = dt.redistribute(device_mesh, outputs)

                    # replicate and then get first shard
                    local_full = dt2.full_tensor()

                    if torch.distributed.get_rank() == 0:
                        self.assertEqual(local_full.shape, full_tensor.shape)

                        num_sums = 1
                        for idx, input in enumerate(inputs):
                            if input.is_partial():
                                num_sums *= mesh_shape.size(idx)
                        expected = num_sums * full_tensor
                        self.assertEqual(local_full, expected)

    def test_redistribute_shard_dim_multi_dim_mesh(self):
        mesh = init_device_mesh(self.device_type, (2, 2, 2))
        input_data = torch.randn((8, 8, 8), device=self.device_type)

        sharding_src_dst_pairs_3d = [
            ([Shard(0), Shard(0), Shard(0)], [Shard(1), Shard(1), Shard(1)]),
            ([Shard(0), Shard(1), Shard(0)], [Shard(1), Shard(0), Shard(0)]),
            ([Shard(0), Shard(1), Shard(2)], [Shard(2), Shard(1), Shard(0)]),
            ([Shard(1), Shard(0), Shard(0)], [Replicate(), Shard(0), Shard(0)]),
            ([Shard(1), Replicate(), Shard(0)], [Replicate(), Shard(0), Shard(0)]),
            ([Shard(0), Shard(0), Shard(1)], [Shard(0), Shard(1), Shard(2)]),
        ]
        comm_counts_3d = [
            3,  # 2: S0 - R, 1: S1 -> R, 0: S0 -> S1
            3,  # 2: S0 -> R, 1: S1 -> R, 0: S0 -> S1, 1: R -> S0, 2: R -> S0
            2,  # 2: S2 -> R, 0: S1 -> S2
            1,  # 0: S1 -> R
            2,  # 2: S0 -> R, 1: R -> S0, 2: R -> S0, 0: S1 -> R
            2,  # 2: S1 -> S2, 1: S0 -> S1
        ]

        comm_mode = CommDebugMode()
        for idx, (src_placement, dst_placement) in enumerate(sharding_src_dst_pairs_3d):
            expected_dt = distribute_tensor(input_data.clone(), mesh, dst_placement)
            sharded_dt = distribute_tensor(input_data, mesh, src_placement)

            with comm_mode:
                out_dt = sharded_dt.redistribute(mesh, dst_placement)

            self.assertEqual(out_dt.placements, expected_dt.placements)
            self.assertEqual(comm_mode.get_total_counts(), comm_counts_3d[idx])

            local_out_dt = out_dt.to_local()
            local_expected_dt = expected_dt.to_local()
            self.assertEqual(local_out_dt, local_expected_dt)


class DistributeWithDeviceOrderTest(DTensorContinuousTestBase):
    world_size = 8

    def _extract_redistribute_trace_from_debug_mode(self, s: str) -> str:
        import re

        match = re.search(r"trace:\s*(.*)\)", s)
        if match:
            trace_str = match.group(1)
            return trace_str
        else:
            return ""

    def test_ordered_redistribute(self):
        """Test ordered redistribution with various sharding syntaxes"""
        torch.manual_seed(21)
        mesh = init_device_mesh(self.device_type, (2, 2, 2))
        input_data = torch.randn((8, 8, 8), device=self.device_type)
        sharding_src_dst_pairs_with_expected_trace = [
            (
                (
                    [Shard(0), Shard(0), Shard(0)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1, 2)),),
                ),
                (
                    [Replicate(), Shard(0), Shard(0)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 2)),),
                ),
            ),
            (
                (
                    [Shard(0), Shard(0), Shard(0)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 0, 2)),),
                ),
                (
                    [Replicate(), Shard(0), Shard(0)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 2)),),
                ),
            ),
            (
                (
                    [Shard(0), Shard(0), Shard(0)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 0, 2)),),
                ),
                (
                    [Shard(0), Shard(0), Replicate()],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1)),),
                ),
            ),
            (
                (
                    [Shard(0), Shard(0), Replicate()],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1)),),
                ),
                (
                    [Replicate(), Shard(1), Shard(0)],
                    (
                        ShardOrderEntry(tensor_dim=0, mesh_dims=(2,)),
                        ShardOrderEntry(tensor_dim=1, mesh_dims=(1,)),
                    ),
                ),
            ),
        ]
        for idx, ((src_placement, src_order), (dst_placement, dst_order)) in enumerate(
            sharding_src_dst_pairs_with_expected_trace
        ):
            sharded_dt = _distribute_tensor(
                input_data.clone(), mesh, src_placement, shard_order=src_order
            )
            with DebugMode(record_torchfunction=False) as debug_mode:
                sharded_dt = redistribute(sharded_dt, mesh, dst_placement, dst_order)
            trace_str = self._extract_redistribute_trace_from_debug_mode(
                debug_mode.debug_string()
            )
            if idx == 0:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[0]S(0)[1]S(0)[2]->S(0)[0]S(0)[1]R->S(0)RR->RRR->RS(0)R->RS(0)[0]S(0)[1]""",
                )
            elif idx == 1:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[1]S(0)[0]S(0)[2]->S(0)[1]S(0)[0]R->RS(0)R->RS(0)[0]S(0)[1]""",
                )
            elif idx == 2:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[1]S(0)[0]S(0)[2]->S(0)[1]S(0)[0]R->RS(0)R->RRR->S(0)RR->S(0)[0]S(0)[1]R""",
                )
            elif idx == 3:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[0]S(0)[1]R->S(0)RR->S(0)S(1)R->RS(1)R->RS(1)S(0)""",
                )
            expected_dt = _distribute_tensor(
                input_data.clone(), mesh, dst_placement, shard_order=dst_order
            )
            self.assertEqual(sharded_dt.to_local(), expected_dt.to_local())

    def test_force_min_cost_redistribution_plan(self):
        """
        Test that the disable_graph_based_transform context manager correctly controls
        the redistribution algorithm selection (graph-based vs greedy).
        """
        # Set deterministic seed for reproducible tensor generation
        torch.manual_seed(21)
        mesh = init_device_mesh(self.device_type, (2, 2, 2))
        input_data = torch.randn((8, 8, 8), device=self.device_type)

        # the redistribution path differs if we use graph-based or greedy search solution
        src_placement, src_order = (
            [Shard(0), Shard(0), Shard(0)],  # All mesh dims shard tensor dim 0
            (
                ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1, 2)),
            ),  # Device order: 0→1→2
        )
        dst_placement, dst_order = (
            [Shard(1), Shard(1), Shard(1)],  # All mesh dims shard tensor dim 1
            (
                ShardOrderEntry(tensor_dim=1, mesh_dims=(0, 1, 2)),
            ),  # Device order: 0→1→2
        )

        # Test both graph-based (enable_graph=True) and greedy (enable_graph=False) algorithms
        for idx, enable_graph in enumerate([True, False]):
            sharded_dt = _distribute_tensor(
                input_data.clone(), mesh, src_placement, shard_order=src_order
            )

            with (
                use_min_cost_redistribution_plan(enabled=enable_graph),
                DebugMode(record_torchfunction=False) as debug_mode,
            ):
                sharded_dt = redistribute(sharded_dt, mesh, dst_placement, dst_order)
            trace_str = self._extract_redistribute_trace_from_debug_mode(
                debug_mode.debug_string()
            )

            # Validate graph-based algorithm trace (idx=0, disable_graph=False)
            # Graph-based uses optimal path search (Dijkstra's algorithm)
            # Expected path has 6 transformations with strategic intermediate states
            # Path: S(0)[0,1,2] → S(0)[0,1]S(2) → S(0)S(2)[1,0] →
            #       S(1)S(2)[1,0] → S(1)[0,1]S(2) → S(1)[0,1,2]
            if idx == 0:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[0]S(0)[1]S(0)[2]->S(0)[0]S(0)[1]R->S(0)RR->RRR->S(1)RR->S(1)[0]S(1)[1]R->S(1)[0]S(1)[1]S(1)[2]""",
                )
            # Validate greedy algorithm trace (idx=1, disable_graph=True)
            # Greedy uses simple heuristic approach (processes mesh dims sequentially)
            # Expected path has 6 transformations but with different intermediate states
            # Path: S(0)[0,1,2] → S(0)[0,1]R → S(0)RR →
            #       S(1)RR → S(1)[0,1]R → S(1)[0,1,2]
            elif idx == 1:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[0]S(0)[1]S(0)[2]->S(0)[0]S(0)[1]R->S(0)RR->S(1)RR->S(1)[0]S(1)[1]R->S(1)[0]S(1)[1]S(1)[2]""",
                )
            expected_dt = _distribute_tensor(
                input_data.clone(), mesh, dst_placement, shard_order=dst_order
            )
            self.assertEqual(sharded_dt.to_local(), expected_dt.to_local())

            # Clear the transformation cache between iterations. Without this,
            # the second iteration would use cached paths from the first
            _gen_transform_infos.cache_clear()

    def test_generate_shard_orders(self):
        """Check if `generate_shard_orders` generates unique sharding combinations"""
        import math

        test_inputs = [
            {"mesh": init_device_mesh(self.device_type, (2, 2, 2)), "tensor_rank": 2},
            {"mesh": init_device_mesh(self.device_type, (2, 2, 2)), "tensor_rank": 3},
            {"mesh": init_device_mesh(self.device_type, (2, 2, 2)), "tensor_rank": 4},
        ]
        for test_input in test_inputs:
            all_combinations = []
            for shard_order in generate_shard_orders(
                test_input["mesh"], test_input["tensor_rank"]
            ):
                all_combinations.append(shard_order)  # noqa: PERF402
            for i in range(len(all_combinations)):
                for j in range(i + 1, len(all_combinations)):
                    if all_combinations[i] == all_combinations[j]:
                        raise AssertionError(
                            f"Duplicate elements found in all_combinations {all_combinations[i]}, {all_combinations[j]}"
                        )
            expected_total_combination = 0
            N = test_input["mesh"].ndim
            M = test_input["tensor_rank"]
            for i in range(1, N + 1):
                # assign total i split of device to tensor dims
                if M < i:
                    continue
                device_combination_count = math.comb(
                    N - 1, i - 1
                )  # choose i-1 non-empty segments from a list of size N
                tensor_dim_order_permutation = math.comb(M, i)  # choose i tensor dims
                expected_total_combination += (
                    device_combination_count * tensor_dim_order_permutation
                )
            # multiply by total possible permutation of device order
            expected_total_combination *= math.factorial(N)
            self.assertEqual(len(all_combinations), expected_total_combination)

    def test_ordered_distribute_all_combination(self):
        """Exhaustively test all possible sharding combinations and verify correctness"""
        torch.manual_seed(21)

        with maybe_disable_local_tensor_mode():
            mesh = init_device_mesh(self.device_type, (2, 2, 2))
            input_tensor_shape = [
                # even sharding
                (16, 8),
                (8, 16, 32),
                # uneven sharding with padding
                (17, 5),
                (33, 16, 8, 1),
            ]

        # 1. Verify correctness of distribute_tensor from Tensor to DTensor.
        for tensor_shape in input_tensor_shape:
            input_data = torch.randn(tensor_shape, device=self.device_type)
            tensor_rank = input_data.ndim
            with maybe_disable_local_tensor_mode():
                shard_orders = generate_shard_orders(mesh, tensor_rank)
            for shard_order in shard_orders:
                sharded_dt = _distribute_tensor(
                    input_data.clone(), mesh, placements=None, shard_order=shard_order
                )
                self.assertEqual(make_full_tensor(sharded_dt), input_data)

        # 2. Verify the correctness of redistribution from DTensor to DTensor.
        # This test repeatedly redistributes a DTensor to various ordered
        # placements and checks that the resulting tensor matches the original
        # full tensor.
        for tensor_shape in input_tensor_shape:
            input_data = torch.randn(tensor_shape, device=self.device_type)
            tensor_rank = input_data.ndim
            prev_sharded_dt = None
            with maybe_disable_local_tensor_mode():
                shard_orders = generate_shard_orders(mesh, tensor_rank)
            for shard_order in shard_orders:
                if prev_sharded_dt is None:
                    prev_sharded_dt = _distribute_tensor(
                        input_data.clone(),
                        mesh,
                        placements=None,
                        shard_order=shard_order,
                    )
                else:
                    sharded_dt = redistribute(
                        prev_sharded_dt, mesh, placements=None, shard_order=shard_order
                    )
                    self.assertEqual(make_full_tensor(sharded_dt), input_data)
                    prev_sharded_dt = sharded_dt

    def test_graph_based_redistribute_cost(self):
        """
        This test verifies the correctness of
            1. redistribute_cost, and
            2. min-cost redistribution algorithm

        Give src placements `SRC` and target placements `DST`, below formula
        should always hold based on the min cost graph algorithm:
        redistribute_cost(SRC, DST) <= redistribute_cost(SRC, INT) + redistribute_cost(INT, DST) for all INT
        """
        torch.manual_seed(21)

        with maybe_disable_local_tensor_mode():
            mesh = init_device_mesh(self.device_type, (2, 2, 2))
            input_tensor_shape = [
                # even sharding
                (16, 8),
                # uneven sharding with padding
                (13, 2, 13),
            ]

        for tensor_shape in input_tensor_shape:
            input_data = torch.randn(tensor_shape, device=self.device_type)
            tensor_rank = input_data.ndim
            with maybe_disable_local_tensor_mode():
                shard_orders = generate_shard_orders(mesh, tensor_rank)

            shard_orders = list(shard_orders)
            rng = random.Random(42)
            rng.shuffle(shard_orders)
            with use_min_cost_redistribution_plan(enabled=True):
                for i in range(0, len(shard_orders), 2):
                    src_order, dst_order = shard_orders[i : i + 2]
                    # prepare SRC DTensorSpec
                    src_dtensor = _distribute_tensor(
                        input_data.clone(),
                        mesh,
                        placements=None,
                        shard_order=src_order,
                    )
                    # prepare DST DTensorSpec
                    dst_dtensor = _distribute_tensor(
                        input_data.clone(),
                        mesh,
                        placements=None,
                        shard_order=dst_order,
                    )
                    src_to_dst_cost = redistribute_cost(
                        src_dtensor._spec, dst_dtensor._spec
                    )
                    # chose every two to reduce the number of tests
                    for intermediate_order in shard_orders[::2]:
                        # prepare INT DTensorSpec
                        intermediate_dtensor = _distribute_tensor(
                            input_data.clone(),
                            mesh,
                            placements=None,
                            shard_order=intermediate_order,
                        )
                        src_to_int_cost = redistribute_cost(
                            src_dtensor._spec, intermediate_dtensor._spec
                        )
                        int_to_dst_cost = redistribute_cost(
                            intermediate_dtensor._spec, dst_dtensor._spec
                        )
                        self.assertTrue(
                            src_to_dst_cost <= src_to_int_cost + int_to_dst_cost,
                            lambda msg: f"{msg}\n{tensor_shape=}, {src_order=}, {dst_order=}, {intermediate_order=}",
                        )

    def test_redistribute_cost_sort_key_uses_unbacked_hint(self):
        shape_env = ShapeEnv()
        unbacked = shape_env.create_unbacked_symint()
        shape_env.var_to_hint_override[unbacked.node.expr] = 8

        lower_cost = 1000000.0 * (unbacked / 87.7) + 7.2
        higher_cost = 1000000.0 * (2 * unbacked / 87.7) + 7.8

        self.assertLess(
            _redistribute_cost_sort_key(lower_cost),
            _redistribute_cost_sort_key(higher_cost),
        )

    def test_redistribute_partial_to_different_partial_not_supported(self):
        # Test that redistributing from one Partial type to another raises an error
        device_mesh = self.build_device_mesh()
        local_tensor = torch.randn(4, 4, device=self.device_type)

        src_spec = DTensorSpec(
            device_mesh,
            (Partial("sum"),),
            tensor_meta=TensorMeta(
                local_tensor.size(),
                local_tensor.stride(),
                local_tensor.dtype,
            ),
        )
        tgt_spec = DTensorSpec(
            device_mesh,
            (Partial("avg"),),
            tensor_meta=TensorMeta(
                local_tensor.size(),
                local_tensor.stride(),
                local_tensor.dtype,
            ),
        )

        # Attempting to redistribute to Partial("max") should raise an error
        with self.assertRaisesRegex(
            AssertionError,
            r"Redistribution from one partial type.*to another.*is unsupported",
        ):
            redistribute_local_tensor(
                local_tensor,
                src_spec,
                tgt_spec,
            )

    @unittest.skip(
        "Temporarily skipping until we support special placement types in "
        "graph based redistribution"
    )
    def test_ordered_redistribute_for_special_placement(self):
        """Test ordered redistribution with special placement"""
        torch.manual_seed(21)
        mesh = init_device_mesh(self.device_type, (8,))
        input_data = torch.randn((8, 8), device=self.device_type)
        src_placement = [Shard(1)]
        tgt_placement = [
            (_MaskPartial(offset_shape=torch.Size([10, 20]), offset_dim=0),)
        ]
        sharded_dt = _distribute_tensor(
            input_data.clone(),
            mesh,
            src_placement,
            shard_order=(ShardOrderEntry(tensor_dim=1, mesh_dims=(0,)),),
        )
        sharded_dt = redistribute(sharded_dt, mesh, tgt_placement, shard_order=None)

    def test_shard_order_same_data_as_strided_shard(self):
        device_mesh = init_device_mesh(self.device_type, (4, 2))
        x = torch.randn(8, 4, device=self.device_type)
        # specify right-to-left order use _StridedShard
        strided_placement = [_StridedShard(-2, split_factor=2), Shard(-2)]
        x_strided_dt = distribute_tensor(x, device_mesh, strided_placement)
        # specify right-to-left order use ordered shard
        x_ordered_dt = _distribute_tensor(
            x,
            device_mesh,
            placements=[Shard(0), Shard(0)],
            shard_order=(ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 0)),),
        )
        self.assertEqual(x_ordered_dt.to_local(), x_strided_dt.to_local())

    def test_ordered_all_gather_with_flattening(self):
        """Test that flattened all_gather produces correct results with non-ascending shard order.

        This test verifies that when we have a tensor sharded with non-ascending order
        and redistribute to fully replicated, the flattened all_gather optimization
        correctly avoids flattening (which would produce wrong results).
        """
        torch.manual_seed(42)

        # Create a 3D mesh with all flattened submeshes
        mesh = init_device_mesh(
            self.device_type, (2, 2, 2), mesh_dim_names=("A", "B", "C")
        )
        mesh["A", "B"]._flatten("A_B")
        mesh["A", "C"]._flatten("A_C")
        mesh["B", "C"]._flatten("B_C")
        mesh["A", "B", "C"]._flatten("A_B_C")

        input_data = torch.randn((8, 8, 8), device=self.device_type)

        comm_mode = CommDebugMode()

        # Test case 1: ascending order (baseline - can use flattened all_gather)
        # With ascending shard order, flattening should occur, resulting in fewer all_gathers
        ascending_src = _distribute_tensor(
            input_data.clone(),
            mesh,
            [Shard(0), Shard(0), Shard(0)],
            shard_order=(ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1, 2)),),
        )
        with comm_mode:
            ascending_result = redistribute(
                ascending_src,
                mesh,
                [Replicate(), Replicate(), Replicate()],
                shard_order=(),
            )
        ascending_all_gather_count = comm_mode.get_comm_counts()[
            funcol.all_gather_into_tensor
        ]
        # With flattening: all 3 mesh dims are flattened into 1 all_gather
        # (A_B_C flattened mesh enables single operation)
        self.assertEqual(
            ascending_all_gather_count,
            1,
            lambda msg: f"{msg}\nascending order: expected 1 all_gather (with full flattening), got {ascending_all_gather_count}",
        )

        # Test case 2: non-ascending order (1, 0, 2) - should NOT use flattened all_gather
        # Individual all_gathers should be used for correctness
        non_ascending_src = _distribute_tensor(
            input_data.clone(),
            mesh,
            [Shard(0), Shard(0), Shard(0)],
            shard_order=(ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 0, 2)),),
        )
        with comm_mode:
            non_ascending_result = redistribute(
                non_ascending_src,
                mesh,
                [Replicate(), Replicate(), Replicate()],
                shard_order=(),
            )
        non_ascending_all_gather_count = comm_mode.get_comm_counts()[
            funcol.all_gather_into_tensor
        ]
        # Without flattening: 3 individual all_gathers (one per mesh dim)
        self.assertEqual(
            non_ascending_all_gather_count,
            3,
            lambda msg: f"{msg}\nnon-ascending order: expected 3 all_gathers (no flattening), got {non_ascending_all_gather_count}",
        )

        # Both should produce the same fully replicated tensor
        self.assertEqual(ascending_result.to_local(), non_ascending_result.to_local())

        # Verify the results are correct by comparing with the original input
        self.assertEqual(ascending_result.to_local(), input_data)
        self.assertEqual(non_ascending_result.to_local(), input_data)

    def test_debug_mode_shows_optimized_trace(self):
        """Test that DebugMode captures the optimized (flattened) redistribution trace.

        This verifies that debug_mode.record_redistribute_calls receives the
        optimized transform_infos, not the unoptimized ones.
        """
        torch.manual_seed(42)

        # Create a 2D mesh with flattened submesh
        mesh = init_device_mesh(self.device_type, (4, 2), mesh_dim_names=("A", "B"))
        mesh["A", "B"]._flatten("A_B")

        input_data = torch.randn((8, 8), device=self.device_type)

        # Create a tensor sharded on both mesh dims with ascending order
        sharded_src = _distribute_tensor(
            input_data.clone(),
            mesh,
            [Shard(0), Shard(0)],
            shard_order=(ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1)),),
        )

        # Capture the debug trace during redistribution to fully replicated
        with DebugMode(record_torchfunction=False) as debug_mode:
            result = redistribute(
                sharded_src,
                mesh,
                [Replicate(), Replicate()],
                shard_order=(),
            )

        trace_str = self._extract_redistribute_trace_from_debug_mode(
            debug_mode.debug_string()
        )

        import torch.distributed as dist

        if dist.get_rank() == 0:
            print(f"\nDebug trace: {trace_str}")

        # The trace should show the OPTIMIZED redistribution:
        # S(0)[0]S(0)[1]-->RR (single flattened all_gather, note double arrow)
        # Not: S(0)[0]S(0)[1]->S(0)R->RR (two separate all_gathers)

        # Verify '-->' is used for the flattened transform
        self.assertIn(
            "-->",
            trace_str,
            "Debug trace should use '-->' to indicate flattened/optimized transform",
        )

        # The optimized trace should NOT contain an intermediate S(0)R state
        self.assertNotIn(
            "S(0)R",
            trace_str,
            "Debug trace should show optimized (flattened) redistribution, "
            "not unoptimized individual all_gathers",
        )

        # Verify the expected optimized trace format: S(0)[0]S(0)[1]-->RR
        self.assertIn("S(0)[0]S(0)[1]", trace_str)
        self.assertIn("RR", trace_str)

        # Verify correctness
        self.assertEqual(result.to_local(), input_data)


class DistributeWithStridedShardTest(DTensorContinuousTestBase):
    world_size = 8

    def _extract_redistribute_trace_from_debug_mode(self, s: str) -> str:
        import re

        match = re.search(r"trace:\s*(.*)\)", s)
        if match:
            trace_str = match.group(1)
            return trace_str
        else:
            return ""

    def test_debug_mode_trace_non_shard_order_source(self):
        # DebugMode stringifies the redistribute plan. For a source whose
        # _StridedShard is not a shard order (or a greedy plan that undoes mesh
        # dims in another order) the trace builder used to raise, although the
        # redistribution itself runs; it now shows the raw placements.
        mesh = init_device_mesh(self.device_type, (4, 2))
        x = torch.randn(16, 4, device=self.device_type)
        sf2 = _StridedShard(0, split_factor=2)
        for src, dst, expected_trace in (
            ((Replicate(), sf2), (Replicate(), Replicate()), "R_S(0, 2)->RR"),
            ((Replicate(), sf2), (Shard(1), Replicate()), "R_S(0, 2)->RR->S(1)R"),
            (
                (Shard(0), sf2),
                (Replicate(), Replicate()),
                "S(0)[0]_S(0, 2)[1]->S(0)R->RR",
            ),
        ):
            dt = distribute_tensor(x, mesh, src)
            with DebugMode(record_torchfunction=False) as debug_mode:
                out = dt.redistribute(mesh, dst)
            self.assertEqual(out.placements, dst)
            self.assertEqual(out.full_tensor(), x)
            trace = self._extract_redistribute_trace_from_debug_mode(
                debug_mode.debug_string()
            )
            self.assertEqual(trace, expected_trace)

        # Only sources/targets that are not shard orders get the raw trace; a
        # plan that does not match its source (a planner bug) still raises.
        bad_plan = [_TransformInfo(0, (Shard(0), Replicate()), [16, 4])]
        with self.assertRaisesRegex(ValueError, "Invalid shard_order update"):
            DTensorRedistributePlanner.stringify_transform_infos(
                mesh,
                bad_plan,
                (Replicate(), Replicate()),
                use_strided_shard_as_shard_order=True,
            )

    def test_strided_shard_redistribution(self):
        torch.manual_seed(21)
        # 1D mesh: _StridedShard -> Replicate uses the greedy path's 1D shortcut
        mesh_1d = init_device_mesh(self.device_type, (self.world_size,))
        input_1d = torch.randn((16, 13), device=self.device_type)
        src_dt = distribute_tensor(
            input_1d, mesh_1d, [_StridedShard(0, split_factor=2)]
        )
        # _StridedShard -> Replicate via redistribute
        result_dt = src_dt.redistribute(mesh_1d, [Replicate()])
        self.assertEqual(result_dt.to_local(), input_1d)
        # Same code path as above, but exercises the user-facing API
        self.assertEqual(src_dt.full_tensor(), input_1d)

        # 2D mesh: _StridedShard with undecodable split_factor falls back to greedy
        mesh_2d = init_device_mesh(self.device_type, (4, 2))
        input_2d = torch.randn((24, 8), device=self.device_type)
        src_dt = distribute_tensor(
            input_2d, mesh_2d, [_StridedShard(0, split_factor=3), Replicate()]
        )
        result_dt = src_dt.redistribute(mesh_2d, [Replicate(), Replicate()])
        self.assertEqual(result_dt.to_local(), input_2d)

        # 3D mesh cases
        mesh = init_device_mesh(self.device_type, (2, 2, 2))
        input_data = torch.randn((31, 13, 11), device=self.device_type)
        sharding_src_dst_pairs_with_expected_trace = [
            (
                (
                    [Shard(0), Shard(0), _StridedShard(0, split_factor=3)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1, 2)),),
                ),
                (
                    [Replicate(), Shard(0), Shard(0)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 2)),),
                ),
            ),
            (
                (
                    [Shard(0), Shard(0), Shard(0)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 0, 2)),),
                ),
                (
                    [Replicate(), Shard(0), _StridedShard(0, split_factor=3)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 2)),),
                ),
            ),
            (
                (
                    [Shard(0), _StridedShard(0, split_factor=3), Shard(0)],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(1, 0, 2)),),
                ),
                (
                    [_StridedShard(0, split_factor=3), Shard(0), Replicate()],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1)),),
                ),
            ),
            (
                (
                    [Shard(0), Shard(0), Replicate()],
                    (ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1)),),
                ),
                (
                    [Replicate(), _StridedShard(1, split_factor=5), Shard(0)],
                    (
                        ShardOrderEntry(tensor_dim=0, mesh_dims=(2,)),
                        ShardOrderEntry(tensor_dim=1, mesh_dims=(1,)),
                    ),
                ),
            ),
        ]
        for idx, ((src_placement, src_order), (dst_placement, dst_order)) in enumerate(
            sharding_src_dst_pairs_with_expected_trace
        ):
            sharded_dt = _distribute_tensor(
                input_data.clone(),
                mesh,
                src_placement,
                shard_order=src_order,
                src_data_rank=None,
            )
            with DebugMode(record_torchfunction=False) as debug_mode:
                sharded_dt = redistribute(sharded_dt, mesh, dst_placement, dst_order)
            trace_str = self._extract_redistribute_trace_from_debug_mode(
                debug_mode.debug_string()
            )
            if idx == 0:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[0]S(0)[1]_S(0, 3)[2]->S(0)[0]S(0)[1]R->S(0)RR->RRR->RS(0)R->RS(0)[0]S(0)[1]""",
                )
            elif idx == 1:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[1]S(0)[0]S(0)[2]->S(0)[1]S(0)[0]R->RS(0)R->RS(0)[0]_S(0, 3)[1]""",
                )
            elif idx == 2:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[1]_S(0, 3)[0]S(0)[2]->S(0)[1]_S(0, 3)[0]R->R_S(0, 3)R->RRR->_S(0, 3)RR->_S(0, 3)[0]S(0)[1]R""",
                )
            elif idx == 3:
                self.assertExpectedInline(
                    trace_str,
                    """S(0)[0]S(0)[1]R->S(0)[0]S(0)[1]_S(1, 5)->S(0)R_S(1, 5)->S(0)RR->S(0)_S(1, 5)R->S(0)_S(1, 5)[0]_S(1, 5)[1]->R_S(1, 5)[0]_S(1, 5)[1]->R_S(1, 5)R->R_S(1, 5)S(0)""",
                )
            expected_dt = _distribute_tensor(
                input_data.clone(),
                mesh,
                dst_placement,
                shard_order=dst_order,
                src_data_rank=None,
            )
            self.assertEqual(sharded_dt.to_local(), expected_dt.to_local())

    def test_strided_shard_to_shard_redistribution(self):
        torch.manual_seed(42)
        mesh_1d = init_device_mesh(self.device_type, (self.world_size,))
        mesh_2d = init_device_mesh(self.device_type, (4, 2))
        mesh_3d = init_device_mesh(self.device_type, (2, 2, 2))
        input_1d = torch.randn((16, 13), device=self.device_type)
        input_2d = torch.randn((24, 8), device=self.device_type)
        input_3d = torch.randn((31, 13, 11), device=self.device_type)

        # _StridedShard <-> Shard on 1D, 2D, and 3D meshes
        redistribute_pairs = [
            # (mesh, input, src_placements, dst_placements)
            # 1D: _StridedShard(0) -> Shard(0)
            (mesh_1d, input_1d, [_StridedShard(0, split_factor=2)], [Shard(0)]),
            # 1D: _StridedShard(0) -> Shard(1) (cross-dim)
            (mesh_1d, input_1d, [_StridedShard(0, split_factor=2)], [Shard(1)]),
            # 1D: Shard(0) -> _StridedShard(0)
            (mesh_1d, input_1d, [Shard(0)], [_StridedShard(0, split_factor=2)]),
            # 2D: [_StridedShard(0), Replicate()] -> [Shard(0), Replicate()]
            (
                mesh_2d,
                input_2d,
                [_StridedShard(0, split_factor=3), Replicate()],
                [Shard(0), Replicate()],
            ),
            # 2D: [_StridedShard(0), Shard(1)] -> [Shard(0), Shard(1)]
            (
                mesh_2d,
                input_2d,
                [_StridedShard(0, split_factor=2), Shard(1)],
                [Shard(0), Shard(1)],
            ),
            # 2D: [Shard(0), Replicate()] -> [_StridedShard(0), Replicate()]
            (
                mesh_2d,
                input_2d,
                [Shard(0), Replicate()],
                [_StridedShard(0, split_factor=3), Replicate()],
            ),
            # 2D: [Shard(0), Shard(1)] -> [_StridedShard(0), Shard(1)]
            (
                mesh_2d,
                input_2d,
                [Shard(0), Shard(1)],
                [_StridedShard(0, split_factor=2), Shard(1)],
            ),
        ]
        for mesh, inp, src, dst in redistribute_pairs:
            src_dt = distribute_tensor(inp, mesh, src)
            result_dt = src_dt.redistribute(mesh, dst)
            expected_dt = distribute_tensor(inp, mesh, dst)
            self.assertEqual(result_dt.to_local(), expected_dt.to_local())
            self.assertEqual(result_dt.full_tensor(), inp)

        # 3D: _StridedShard on one dim -> Shard, others unchanged
        src_dt = _distribute_tensor(
            input_3d.clone(),
            mesh_3d,
            [Shard(0), Shard(0), _StridedShard(0, split_factor=3)],
            shard_order=(ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1, 2)),),
            src_data_rank=None,
        )
        result_dt = redistribute(
            src_dt,
            mesh_3d,
            [Shard(0), Shard(0), Shard(0)],
            shard_order=(ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1, 2)),),
        )
        expected_dt = _distribute_tensor(
            input_3d.clone(),
            mesh_3d,
            [Shard(0), Shard(0), Shard(0)],
            shard_order=(ShardOrderEntry(tensor_dim=0, mesh_dims=(0, 1, 2)),),
            src_data_rank=None,
        )
        self.assertEqual(result_dt.to_local(), expected_dt.to_local())

    def test_partial_to_strided_shard_redistribution(self):
        torch.manual_seed(42)

        # 1D mesh, Partial -> _StridedShard(0)
        mesh_1d = init_device_mesh(self.device_type, (self.world_size,))
        input_1d = torch.randn((16, 13), device=self.device_type)
        src_dt = DTensor.from_local(
            input_1d.clone(), mesh_1d, [Partial("sum")], run_check=False
        )
        result_dt = src_dt.redistribute(mesh_1d, [_StridedShard(0, split_factor=2)])
        reduced = input_1d * self.world_size
        expected_dt = distribute_tensor(
            reduced, mesh_1d, [_StridedShard(0, split_factor=2)]
        )
        self.assertEqual(result_dt.to_local(), expected_dt.to_local())
        self.assertEqual(result_dt.full_tensor(), reduced)

        # 2D mesh (4x2), [Partial, Replicate()] -> [_StridedShard(0), Replicate()]
        mesh_2d = init_device_mesh(self.device_type, (4, 2))
        input_2d = torch.randn((24, 8), device=self.device_type)
        src_dt = DTensor.from_local(
            input_2d.clone(), mesh_2d, [Partial("sum"), Replicate()], run_check=False
        )
        result_dt = src_dt.redistribute(
            mesh_2d, [_StridedShard(0, split_factor=3), Replicate()]
        )
        reduced_2d = input_2d * 4
        expected_dt = distribute_tensor(
            reduced_2d, mesh_2d, [_StridedShard(0, split_factor=3), Replicate()]
        )
        self.assertEqual(result_dt.to_local(), expected_dt.to_local())
        self.assertEqual(result_dt.full_tensor(), reduced_2d)

    def test_strided_shard_to_partial_raises(self):
        torch.manual_seed(42)

        # 1D mesh
        mesh_1d = init_device_mesh(self.device_type, (self.world_size,))
        input_1d = torch.randn((16, 13), device=self.device_type)
        src_dt = distribute_tensor(
            input_1d, mesh_1d, [_StridedShard(0, split_factor=2)]
        )
        with self.assertRaises(RuntimeError):
            src_dt.redistribute(mesh_1d, [Partial("sum")])

        # 2D mesh
        mesh_2d = init_device_mesh(self.device_type, (4, 2))
        input_2d = torch.randn((24, 8), device=self.device_type)
        src_dt = distribute_tensor(
            input_2d, mesh_2d, [_StridedShard(0, split_factor=3), Replicate()]
        )
        with self.assertRaises(RuntimeError):
            src_dt.redistribute(mesh_2d, [Partial("sum"), Replicate()])

        # Retaining _StridedShard after replacing its inner shard makes the
        # greedy planner's logical shape inconsistent with the local shard.
        src_dt = distribute_tensor(
            input_2d,
            mesh_2d,
            [_StridedShard(0, split_factor=2), Shard(0)],
        )
        with self.assertRaises(RuntimeError):
            src_dt.redistribute(
                mesh_2d,
                [_StridedShard(0, split_factor=2), Partial("sum")],
            )


class TransformInfoTest(TestCase):
    """Tests for _TransformInfo._comm_type_key method."""

    def test_comm_type_key(self):
        """Test _comm_type_key returns correct keys for different placement transforms."""
        # Comm ops: return comm type string
        test_cases = [
            ((Partial("sum"), Replicate()), "all_reduce"),
            ((Partial("max"), Replicate()), "all_reduce"),
            ((Partial("sum"), Shard(0)), "reduce_scatter"),
            ((Shard(0), Replicate()), "all_gather"),
            ((Shard(0), Shard(1)), "all_to_all"),
        ]
        for placements, expected_key in test_cases:
            info = _TransformInfo(0, placements, [8, 8])
            self.assertEqual(info._comm_type_key(), expected_key)

        # Local ops: return None
        local_cases = [
            (Replicate(), Shard(0)),  # local split
            (Replicate(), Partial("sum")),  # local partition
            # Note: (Replicate(), Replicate()) is a no-op and _TransformInfo
            # rejects no-ops in __post_init__, so we don't test it here
        ]
        for placements in local_cases:
            info = _TransformInfo(0, placements, [8, 8])
            self.assertIsNone(info._comm_type_key())

    def test_comm_type_key_strided_shard(self):
        """_StridedShard must produce the same comm type keys as Shard."""
        ss = _StridedShard(0, split_factor=2)
        test_cases = [
            ((Partial("sum"), ss), "reduce_scatter"),
            ((ss, Replicate()), "all_gather"),
            ((ss, Shard(1)), "all_to_all"),
            ((ss, _StridedShard(1, split_factor=2)), "all_to_all"),
        ]
        for placements, expected_key in test_cases:
            info = _TransformInfo(0, placements, [8, 8])
            self.assertEqual(
                info._comm_type_key(),
                expected_key,
                lambda msg: f"{msg}\n_StridedShard transform {placements} should map to '{expected_key}'",
            )


class OptimizeFlattenedReductionsTest(TestCase):
    """Tests for _optimize_transform_infos helper.

    Uses fake process group since these tests don't perform actual communications.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        fake_store = FakeStore()
        dist.init_process_group("fake", store=fake_store, rank=0, world_size=8)

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()
        super().tearDownClass()

    def test_no_flattened_mesh_returns_original(self):
        """When no flattened mesh exists, original transforms are returned with a warning."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))

        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=2,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
        ]

        # Use a fresh warning cache to avoid global side effects
        with patch(
            "torch.distributed.tensor._redistribute._warned_flatten_issues",
            new=set(),
        ):
            with self.assertLogs(
                "torch.distributed.tensor._redistribute", level=logging.WARNING
            ) as log_context:
                src_placements = (Partial("sum"), Replicate(), Partial("sum"))
                dst_placements = (Replicate(), Replicate(), Replicate())
                result = _optimize_transform_infos(
                    transform_infos, mesh, src_placements, dst_placements
                )

            self.assertEqual(len(result), 2)
            self.assertTrue(all(isinstance(r, _TransformInfo) for r in result))

            # Verify warning message content
            self.assertEqual(len(log_context.output), 1)
            warning_msg = log_context.output[0]
            self.assertIn("While redistributing from", warning_msg)
            self.assertIn("Partial(sum)", warning_msg)  # src placement
            self.assertIn("Replicate()", warning_msg)  # dst placement
            self.assertIn("2 sequential", warning_msg)  # number of ops
            self.assertIn("all_reduce", warning_msg)  # comm type
            self.assertIn('"A"', warning_msg)  # mesh dim name
            self.assertIn('"C"', warning_msg)  # mesh dim name
            self.assertIn("suboptimal", warning_msg)

            # Verify warning is only issued once for same mesh dims
            with self.assertNoLogs(
                "torch.distributed.tensor._redistribute", level=logging.WARNING
            ):
                _optimize_transform_infos(
                    transform_infos, mesh, src_placements, dst_placements
                )

    def test_consecutive_reductions_flattened(self):
        """Consecutive same-type reductions on consecutive mesh dims are flattened."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))
        mesh["A", "B"]._flatten("A_B")

        # Dims 0 and 1 are consecutive
        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
        ]

        result = _optimize_transform_infos(
            transform_infos,
            mesh,
            (Partial("sum"), Partial("sum"), Replicate()),
            (Replicate(), Replicate(), Replicate()),
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)
        self.assertEqual(result[0].original_mesh_dims, (0, 1))

    def test_non_consecutive_dims_not_merged(self):
        """Reductions on dims 0 and 2 with different op on dim 1 are NOT merged.

        Only consecutive same-type operations are merged to preserve correctness.
        Reordering operations can produce wrong results.
        """
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))
        mesh["A", "C"]._flatten("A_C")

        # Shard on dim 1 is being transformed to Replicate
        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Shard(0), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=2,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
        ]

        result = _optimize_transform_infos(
            transform_infos,
            mesh,
            (Partial("sum"), Shard(0), Partial("sum")),
            (Replicate(), Replicate(), Replicate()),
        )

        # Non-consecutive allreduces should NOT be merged (would change order)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(isinstance(r, _TransformInfo) for r in result))

    def test_all_dims_flattened(self):
        """All dims with same reduce_op are flattened when full mesh exists."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))
        mesh["A", "B", "C"]._flatten("A_B_C")

        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=2,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
        ]

        result = _optimize_transform_infos(
            transform_infos,
            mesh,
            (Partial("sum"), Partial("sum"), Partial("sum")),
            (Replicate(), Replicate(), Replicate()),
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)
        self.assertEqual(result[0].original_mesh_dims, (0, 1, 2))

    def test_single_reduction_not_flattened(self):
        """A single reduction is not flattened even if mesh exists."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))
        mesh["A", "C"]._flatten("A_C")

        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
        ]

        result = _optimize_transform_infos(
            transform_infos,
            mesh,
            (Partial("sum"), Replicate(), Replicate()),
            (Replicate(), Replicate(), Replicate()),
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _TransformInfo)

    def test_redistribute_with_submesh_flattened(self):
        """Test that redistribute works correctly with a flattened submesh.

        This exercises _get_flattened_mesh_by_layout through the public
        DTensor.redistribute() API, ensuring mesh_dims are correctly
        interpreted relative to the submesh, not the root mesh.
        """
        root_mesh = init_device_mesh(
            "cpu", (2, 2, 1, 2), mesh_dim_names=("dp", "fsdp", "cp", "ep")
        )

        submesh = root_mesh["cp", "ep"]
        submesh._flatten("cp_ep")

        local_tensor = torch.randn(8)
        dtensor = DTensor.from_local(
            local_tensor, submesh, [Partial("sum"), Partial("sum")]
        )

        result = dtensor.redistribute(submesh, [Replicate(), Replicate()])

        self.assertEqual(result.placements, (Replicate(), Replicate()))

    def test_reduce_scatter_with_intervening_shard_flattened(self):
        """Reduce-scatter SHOULD be flattened when intervening shard still allows even division.

        Scenario:
        - Tensor shape: (8,)
        - Mesh: (2, 4, 1) with dims A, B, C
        - src_placements: (Partial, S(0), Partial)
        - dst_placements: (S(0), S(0), S(0))

        Transforms: dims 0 and 2 are Partial->S(0), dim 1 is S(0)->S(0) (no-op)

        The intervening shard on dim 1 (size 4) means logical_shape = 8/4 = 2.
        Flattened mesh for dims 0 and 2 has size 2*1 = 2.
        2 % 2 == 0, so flattening SHOULD be allowed.

        This catches a bug where effective_shard_mesh_size incorrectly includes
        the intervening shard (dim 1), computing 2*4*1=8 instead of 2, and
        incorrectly rejecting flattening because 2 % 8 != 0.

        The intervening shard is already accounted for in logical_shape, so it
        should NOT be double-counted in effective_shard_mesh_size.
        """
        mesh = init_device_mesh("cpu", (2, 4, 1), mesh_dim_names=("A", "B", "C"))
        mesh["A", "C"]._flatten("A_C")

        # Transforms only for dims where src != dst (dim 1 is S(0)->S(0), no transform)
        # logical_shape = [2] because tensor is already sharded on dim 1 (8/4=2)
        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[2],
            ),
            _TransformInfo(
                mesh_dim=2,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[2],
            ),
        ]

        src_placements = (Partial("sum"), Shard(0), Partial("sum"))
        dst_placements = (Shard(0), Shard(0), Shard(0))

        result = _optimize_transform_infos(
            transform_infos, mesh, src_placements, dst_placements
        )

        # effective_shard_mesh_size should only count dims being transformed (0 and 2),
        # giving 2*1=2. Since 2 % 2 == 0, flattening should succeed.
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)

    def test_reduce_scatter_with_prior_shard_flattened(self):
        """Reduce-scatter should be flattened when prior shard is already in logical_shape.

        Scenario:
        - Tensor shape: (24,)
        - Mesh: (2, 2, 2) with dims A, B, C
        - src_placements: (Shard(0), Partial, Partial)
        - dst_placements: (Shard(0), Shard(0), Shard(0))

        Transforms: dims 1 and 2 are Partial->S(0), dim 0 is S(0)->S(0) (no-op)

        The outermost transform is on mesh_dim=1, with logical_shape=[12]
        (already reduced from global 24 by dim 0's shard).

        effective_shard_mesh_size should only include dims >= 1, so = 2*2 = 4.
        12 % 4 == 0, so flattening should be ALLOWED.
        """
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))
        mesh["B", "C"]._flatten("B_C")

        # Transforms only for dims where src != dst (dim 0 is S(0)->S(0), no transform)
        transform_infos = [
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[12],  # after dim 0's shard (24/2=12)
            ),
            _TransformInfo(
                mesh_dim=2,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[12],  # same, since dim 1 is Partial
            ),
        ]

        src_placements = (Shard(0), Partial("sum"), Partial("sum"))
        dst_placements = (Shard(0), Shard(0), Shard(0))

        result = _optimize_transform_infos(
            transform_infos, mesh, src_placements, dst_placements
        )

        # Should be flattened: 12 % 4 == 0
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)
        self.assertEqual(result[0].original_mesh_dims, (1, 2))

    def test_uneven_tensor_shape_returns_original_with_warning(self):
        """When tensor dim is not evenly divisible by flattened mesh, originals returned with warning.

        Scenario:
        - Tensor shape: (10,) on dim 0
        - Mesh: (2, 3) with dims A, B - flattened size = 6
        - src_placements: (Partial, Partial)
        - dst_placements: (Shard(0), Shard(0))

        This is a reduce_scatter where tensor_dim_size (10) % effective_shard_mesh_size (6) != 0.
        Flattening would produce incorrect results, so it should be rejected with a warning.
        """
        mesh = init_device_mesh("cpu", (2, 3), mesh_dim_names=("A", "B"))
        mesh["A", "B"]._flatten("A_B")

        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[10],  # Not evenly divisible by 6
            ),
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[10],
            ),
        ]

        src_placements = (Partial("sum"), Partial("sum"))
        dst_placements = (Shard(0), Shard(0))

        # Use a fresh warning cache to avoid global side effects
        with patch(
            "torch.distributed.tensor._redistribute._warned_flatten_issues",
            new=set(),
        ):
            with self.assertLogs(
                "torch.distributed.tensor._redistribute", level=logging.WARNING
            ) as log_context:
                result = _optimize_transform_infos(
                    transform_infos, mesh, src_placements, dst_placements
                )

            # Should NOT be flattened: 10 % 6 != 0
            self.assertEqual(len(result), 2)
            self.assertTrue(all(isinstance(r, _TransformInfo) for r in result))

            # Verify warning message content - specific to uneven tensor shape
            self.assertEqual(len(log_context.output), 1)
            warning_msg = log_context.output[0]
            self.assertIn("While redistributing from", warning_msg)
            self.assertIn("reduce_scatter", warning_msg)
            self.assertIn("not evenly divisible", warning_msg)

    def test_empty_input(self):
        """Empty input returns empty output."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))

        result = _optimize_transform_infos(
            [],
            mesh,
            (Replicate(), Replicate(), Replicate()),
            (Replicate(), Replicate(), Replicate()),
        )

        self.assertEqual(result, [])

    def test_all_gathers_grouped(self):
        """Multiple all-gather operations are grouped and flattened."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))
        mesh["A", "B"]._flatten("A_B")

        # we simulate all-gather applied to a DTensor with S0S0 placement in default
        # left-to-right order.
        # This means we all-gather in reverse (right-to-left) order.
        transform_infos = [
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Shard(0), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Shard(0), Replicate()),
                logical_shape=[8, 8],
            ),
        ]

        result = _optimize_transform_infos(
            transform_infos,
            mesh,
            (Shard(0), Shard(0), Replicate()),
            (Replicate(), Replicate(), Replicate()),
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)
        self.assertEqual(result[0].original_mesh_dims, (0, 1))

    def test_mixed_collective_types_not_grouped(self):
        """Different collective types (allreduce vs all-gather) are not grouped."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))
        mesh["A", "B"]._flatten("A_B")

        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Replicate()),  # allreduce
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Shard(0), Replicate()),  # all-gather
                logical_shape=[8, 8],
            ),
        ]

        result = _optimize_transform_infos(
            transform_infos,
            mesh,
            (Partial("sum"), Shard(0), Replicate()),
            (Replicate(), Replicate(), Replicate()),
        )

        # Should remain as 2 separate transforms since collective types differ
        self.assertEqual(len(result), 2)
        self.assertTrue(all(isinstance(r, _TransformInfo) for r in result))

    def test_mixed_sum_avg_partial_types_merged_allreduce(self):
        """Mixed Partial types (sum vs avg) SHOULD be grouped for allreduce.

        When redistributing (Partial("sum"), Partial("avg")) -> (Replicate, Replicate),
        the all-reduce operations can be merged since both use sum reduction internally
        (avg applies scaling after the sum).
        """
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("A", "B"))
        mesh["A", "B"]._flatten("A_B")

        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Partial("avg"), Replicate()),
                logical_shape=[8, 8],
            ),
        ]

        result = _optimize_transform_infos(
            transform_infos,
            mesh,
            (Partial("sum"), Partial("avg")),
            (Replicate(), Replicate()),
        )

        # Should be merged into 1 flattened transform since sum/avg can be combined
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)

    def test_mixed_sum_avg_partial_types_merged_reduce_scatter(self):
        """Mixed Partial types (sum vs avg) SHOULD be grouped for reduce_scatter.

        When redistributing (Partial("sum"), Partial("avg")) -> (Shard(0), Shard(0)),
        the reduce-scatter operations can be merged since both use sum reduction internally
        (avg applies scaling after the sum).
        """
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("A", "B"))
        mesh["A", "B"]._flatten("A_B")

        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Partial("avg"), Shard(0)),
                logical_shape=[8, 8],
            ),
        ]

        result = _optimize_transform_infos(
            transform_infos,
            mesh,
            (Partial("sum"), Partial("avg")),
            (Shard(0), Shard(0)),
        )

        # Should be merged into 1 flattened transform since sum/avg can be combined
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)

    def test_reduce_scatter_ordering_uses_transform_order(self):
        """Flattened mesh order must match transform_infos order for reduce_scatter.

        When transform_infos are in order (1, 0) - i.e., mesh_dim=1 first, then
        mesh_dim=0 - the flattened mesh must use the same ordering. Otherwise,
        elements end up on wrong ranks.

        With mesh (2, 4):
        - Transforms in order (0, 1): Row-major distribution
        - Transforms in order (1, 0): Column-major distribution

        Currently, the code SORTS mesh dims, so (1, 0) transforms get flattened
        using (0, 1) mesh - which is INCORRECT. This test exposes the bug.
        """
        mesh = init_device_mesh("cpu", (2, 4), mesh_dim_names=("A", "B"))
        mesh["A", "B"]._flatten("A_B")  # Only (0, 1) order available

        # Transform infos in REVERSED order: mesh_dim=1 first, then mesh_dim=0
        transform_infos_reversed = [
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[16],
            ),
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Shard(0)),
                logical_shape=[4],  # After first reduce_scatter: 16/4=4
            ),
        ]

        # Use a fresh warning cache to avoid global side effects
        with patch(
            "torch.distributed.tensor._redistribute._warned_flatten_issues",
            new=set(),
        ):
            with self.assertLogs(
                "torch.distributed.tensor._redistribute", level=logging.WARNING
            ) as log_context:
                result = _optimize_transform_infos(
                    transform_infos_reversed,
                    mesh,
                    (Partial("sum"), Partial("sum")),
                    (Shard(0), Shard(0)),
                )

            # we do not flatten due to non-ascending order
            self.assertEqual(len(result), 2)

            # Verify warning message content
            self.assertEqual(len(log_context.output), 1)
            warning_msg = log_context.output[0]
            self.assertIn("non-ascending order", warning_msg)
            self.assertIn("reduce_scatter", warning_msg)

    def test_mask_partials_merge_only_when_equal(self):
        """A flattened transform applies the mask of one source: only equal _MaskPartials merge.

        Equal placements share one mask buffer. Independent masks, and a mix with a
        plain Partial, stay separate.
        """
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("A", "B"))
        mesh["A", "B"]._flatten("A_B")
        mask_a, mask_b = (
            _MaskPartial(offset_shape=torch.Size([8, 8])) for _ in range(2)
        )

        def optimize(src_placements):
            transform_infos = [
                _TransformInfo(
                    mesh_dim=mesh_dim,
                    src_dst_placements=(src, Replicate()),
                    logical_shape=[8, 8],
                )
                for mesh_dim, src in enumerate(src_placements)
            ]
            return transform_infos, _optimize_transform_infos(
                transform_infos, mesh, src_placements, (Replicate(), Replicate())
            )

        _, result = optimize((mask_a, mask_a))
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)

        for src_placements in [
            (mask_a, mask_b),
            (Partial("sum"), mask_b),
            (mask_a, Partial("sum")),
        ]:
            transform_infos, result = optimize(src_placements)
            self.assertEqual(result, transform_infos)

    def test_disable_optimization_context_manager(self):
        """The disable_redistribute_transform_optimization context manager prevents merging."""
        mesh = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("A", "B", "C"))
        mesh["A", "B"]._flatten("A_B")

        transform_infos = [
            _TransformInfo(
                mesh_dim=0,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
            _TransformInfo(
                mesh_dim=1,
                src_dst_placements=(Partial("sum"), Replicate()),
                logical_shape=[8, 8],
            ),
        ]

        src_placements = (Partial("sum"), Partial("sum"), Replicate())
        dst_placements = (Replicate(), Replicate(), Replicate())

        # Without the kill switch, transforms should be merged into one flattened op.
        result = _optimize_transform_infos(
            transform_infos, mesh, src_placements, dst_placements
        )
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)

        # With the kill switch, the original transforms should be returned as-is.
        with disable_redistribute_transform_optimization():
            result = _optimize_transform_infos(
                transform_infos, mesh, src_placements, dst_placements
            )
        self.assertEqual(len(result), 2)
        self.assertTrue(all(isinstance(r, _TransformInfo) for r in result))
        self.assertIs(result[0], transform_infos[0])
        self.assertIs(result[1], transform_infos[1])

        # After exiting the context manager, optimization should be restored.
        result = _optimize_transform_infos(
            transform_infos, mesh, src_placements, dst_placements
        )
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], _FlattenedTransformInfo)


class MultiDimRedistributeOptimizationTest(DTensorContinuousTestBase):
    """Integration tests for multi-dimensional redistribute correctness and optimization.

    These tests verify numerical correctness of various redistribute patterns
    on multi-dimensional meshes, including the flattened mesh optimization.
    """

    world_size = 8

    def test_multi_dim_redistribute(self):
        """Test various redistribute patterns for correctness and comm count optimization.

        Each test case is: (mesh_shape, flattened_dims, src_placements, dst_placements, expected_comm_counts)
        - mesh_shape: tuple of mesh dimensions
        - flattened_dims: list of tuples of dims to flatten, e.g., [("A", "B")] or None
        - src_placements: source placements
        - dst_placements: target placements
        - expected_comm_counts: dict of {collective_op: count} for verification
        """
        # Pre-create meshes to avoid repeated init_device_mesh overhead
        mesh_2d = init_device_mesh(self.device_type, (4, 2), mesh_dim_names=("A", "B"))
        mesh_2d["A", "B"]._flatten("A_B")

        mesh_3d = init_device_mesh(
            self.device_type, (2, 2, 2), mesh_dim_names=("A", "B", "C")
        )
        mesh_3d["A", "B"]._flatten("A_B")
        mesh_3d["A", "C"]._flatten("A_C")
        mesh_3d["A", "B", "C"]._flatten("A_B_C")

        # Define test cases: (mesh, src_placements, dst_placements, expected_comm_counts, desc)
        test_cases = [
            # ===== 2D mesh cases =====
            (
                mesh_2d,
                (Partial("sum"), Partial("sum")),
                (Replicate(), Replicate()),
                {funcol.all_reduce: 1},
                "2 allreduces merged to 1",
            ),
            (
                mesh_2d,
                (Partial("sum"), Partial("sum")),
                (Shard(0), Shard(0)),
                {funcol.reduce_scatter_tensor: 1},
                "nested reduce_scatter",
            ),
            (
                mesh_2d,
                (Partial("sum"), Partial("sum")),
                (Shard(0), Shard(1)),
                {funcol.reduce_scatter_tensor: 2},
                "reduce_scatter to different dims",
            ),
            (
                mesh_2d,
                (Shard(0), Shard(0)),
                (Replicate(), Replicate()),
                {funcol.all_gather_into_tensor: 1},
                "2 allgathers nested",
            ),
            (
                mesh_2d,
                (Shard(0), Shard(1)),
                (Replicate(), Replicate()),
                {funcol.all_gather_into_tensor: 2},
                "2 separate allgathers",
            ),
            # ===== 3D mesh cases =====
            (
                mesh_3d,
                (Partial("sum"), Partial("sum"), Shard(0)),
                (Shard(0), Shard(0), Shard(0)),
                {
                    funcol.reduce_scatter_tensor: 1,
                    funcol.all_reduce: 1,
                    funcol.all_gather_into_tensor: 1,
                },
                "Partial,Partial,Shard -> Shard,Shard,Shard",
            ),
            (
                mesh_3d,
                (Partial("sum"), Partial("sum"), Partial("sum")),
                (Replicate(), Replicate(), Replicate()),
                {funcol.all_reduce: 1},
                "3 allreduces merged to 1",
            ),
            (
                mesh_3d,
                (Partial("sum"), Shard(0), Partial("sum")),
                (Replicate(), Replicate(), Replicate()),
                {funcol.all_reduce: 2, funcol.all_gather_into_tensor: 1},
                "non-consecutive allreduces with shard in between",
            ),
            (
                mesh_3d,
                (Partial("sum"), Replicate(), Partial("sum")),
                (Replicate(), Replicate(), Replicate()),
                {funcol.all_reduce: 1},
                "non-consecutive allreduces with replica in between",
            ),
            (
                mesh_3d,
                (Partial("sum"), Partial("sum"), Replicate()),
                (Shard(0), Shard(1), Replicate()),
                {funcol.reduce_scatter_tensor: 2},
                "reduce_scatter with Replicate unchanged",
            ),
            (
                mesh_3d,
                (Partial("sum"), Partial("sum"), Partial("sum")),
                (Shard(0), Shard(0), Shard(1)),
                {funcol.reduce_scatter_tensor: 2},
                "3 partials: 2 merged reduce_scatter + 1 separate",
            ),
        ]

        for mesh, src_placements, dst_placements, expected_counts, desc in test_cases:
            with self.subTest(desc=desc):
                # Create global tensor - size must be divisible by mesh for sharding
                global_shape = tuple(16 for _ in range(max(3, mesh.ndim)))
                global_tensor = torch.randn(global_shape, device=self.device_type)

                # Create source DTensor
                # For Partial dims, use Replicate then reinterpret as Partial
                src_for_distribute = [
                    Replicate() if p.is_partial() else p for p in src_placements
                ]
                base_dt = distribute_tensor(
                    global_tensor, mesh, list(src_for_distribute)
                )
                local = base_dt.to_local()
                dt = DTensor.from_local(local, mesh, src_placements, run_check=False)

                # Redistribute with comm tracking
                comm_mode = CommDebugMode()
                with comm_mode:
                    result = dt.redistribute(mesh, list(dst_placements))

                # Check comm counts
                for op, expected_count in expected_counts.items():
                    actual_count = comm_mode.get_comm_counts().get(op, 0)
                    self.assertEqual(
                        actual_count,
                        expected_count,
                        lambda msg: f"{msg}\n{desc}: expected {expected_count} {op}, got {actual_count}",
                    )

                # Verify placements
                self.assertEqual(tuple(result.placements), tuple(dst_placements))

                # Verify numerical correctness via full_tensor
                # The full tensor should equal global_tensor * (product of partial mesh dim sizes)
                num_partial_sums = 1
                for i, p in enumerate(src_placements):
                    if p.is_partial():
                        num_partial_sums *= mesh.size(i)

                result_full = result.full_tensor()
                expected_full = global_tensor * num_partial_sums
                self.assertEqual(result_full, expected_full)

    def test_mixed_sum_avg_partial_numerics(self):
        """Test numerical correctness for mixed Partial("sum") and Partial("avg").

        This test verifies that when merging mixed sum/avg partials:
        1. The merged collective uses 1 comm op (not separate ops per partial)
        2. The scaling is correct: only avg dims contribute to the divisor

        Example: (Partial("avg"), Partial("avg"), Partial("sum")) on mesh (2, 2, 2)
        - All 8 ranks have the same local tensor value V
        - After all-reduce sum: V * 8 (sum across all 8 ranks)
        - Avg scaling: divide by 4 (product of avg mesh dims: 2 * 2)
        - Final result: V * 8 / 4 = V * 2

        The scaling should be 4 (only avg dims), NOT 8 (total mesh size).
        """
        mesh = init_device_mesh(
            self.device_type, (2, 2, 2), mesh_dim_names=("A", "B", "C")
        )
        mesh["A", "B", "C"]._flatten("A_B_C")

        # Global tensor
        global_tensor = torch.arange(16, dtype=torch.float32, device=self.device_type)

        # src: (Partial("avg"), Partial("avg"), Partial("sum"))
        # dst: (Replicate, Replicate, Replicate) for allreduce
        src_placements_allreduce = (Partial("avg"), Partial("avg"), Partial("sum"))
        dst_placements_allreduce = (Replicate(), Replicate(), Replicate())

        # Create source DTensor - replicate first then reinterpret as Partial
        base_dt = distribute_tensor(
            global_tensor, mesh, [Replicate(), Replicate(), Replicate()]
        )
        local = base_dt.to_local()

        # Test allreduce case
        dt_allreduce = DTensor.from_local(
            local.clone(), mesh, list(src_placements_allreduce), run_check=False
        )
        comm_mode = CommDebugMode()
        with comm_mode:
            result_allreduce = dt_allreduce.redistribute(
                mesh, list(dst_placements_allreduce)
            )

        # Should be 1 merged allreduce
        self.assertEqual(
            comm_mode.get_comm_counts().get(funcol.all_reduce, 0),
            1,
            "mixed sum/avg allreduce should merge to 1 collective",
        )

        # Numerical correctness:
        # All 8 ranks contribute value V via sum -> V * 8
        # Then scale by product of avg dims only: 2 * 2 = 4
        # Final = V * 8 / 4 = V * 2
        total_mesh_size = mesh.size(0) * mesh.size(1) * mesh.size(2)  # 8
        avg_scale_factor = mesh.size(0) * mesh.size(1)  # 4 (avg dims only)
        expected_allreduce = global_tensor * total_mesh_size / avg_scale_factor
        self.assertEqual(make_full_tensor(result_allreduce), expected_allreduce)

        # Test reduce_scatter case
        # src: (Partial("avg"), Partial("avg"), Partial("sum"))
        # dst: (Shard(0), Shard(0), Shard(0))
        dst_placements_reduce_scatter = (Shard(0), Shard(0), Shard(0))

        dt_reduce_scatter = DTensor.from_local(
            local.clone(), mesh, list(src_placements_allreduce), run_check=False
        )
        comm_mode = CommDebugMode()
        with comm_mode:
            result_reduce_scatter = dt_reduce_scatter.redistribute(
                mesh, list(dst_placements_reduce_scatter)
            )

        # Should be 1 merged reduce_scatter
        self.assertEqual(
            comm_mode.get_comm_counts().get(funcol.reduce_scatter_tensor, 0),
            1,
            "mixed sum/avg reduce_scatter should merge to 1 collective",
        )

        # Numerical correctness: same scaling logic
        expected_reduce_scatter = global_tensor * total_mesh_size / avg_scale_factor
        self.assertEqual(
            make_full_tensor(result_reduce_scatter), expected_reduce_scatter
        )


class FlattenedReductionIntegrationTest(DTensorContinuousTestBase):
    """Integration tests for flattened reduction optimization.

    These tests verify that redistribute actually performs fewer communications
    when flattened meshes are available.
    """

    world_size = 8

    def test_merging_reductions(self):
        """Tests various combinations in the same test function to avoid setup time"""
        mesh = init_device_mesh(
            self.device_type, (2, 2, 2), mesh_dim_names=("A", "B", "C")
        )

        # Test: All three consecutive dims with same reduce op CAN be merged
        mesh["A", "B", "C"]._flatten("A_B_C")

        local_tensor = torch.ones(8, 8, device=self.device_type)
        dt = DTensor.from_local(
            local_tensor,
            mesh,
            (Partial("sum"), Partial("sum"), Partial("sum")),
            run_check=False,
        )

        comm_mode = CommDebugMode()
        with comm_mode:
            result = dt.redistribute(mesh, (Replicate(), Replicate(), Replicate()))

        # With full flattened mesh, should have 1 allreduce instead of 3
        self.assertEqual(comm_mode.get_total_counts(), 1)

        # Verify correctness: result should be 8x (reduced across all 8 ranks)
        expected = local_tensor * 8
        self.assertEqual(result.to_local(), expected)

        # Test: Two consecutive dims (A,B) with same reduce op CAN be merged
        mesh["A", "B"]._flatten("A_B")

        local_tensor = torch.ones(8, 8, device=self.device_type)
        dt = DTensor.from_local(
            local_tensor,
            mesh,
            (Partial("sum"), Partial("sum"), Replicate()),
            run_check=False,
        )

        comm_mode = CommDebugMode()
        with comm_mode:
            result = dt.redistribute(mesh, (Replicate(), Replicate(), Replicate()))

        # Dims 0 and 1 are consecutive, should merge to 1 allreduce
        self.assertEqual(comm_mode.get_total_counts(), 1)

        # Verify correctness: sum across A (2) and B (2) = 4x
        expected = local_tensor * 4
        self.assertEqual(result.to_local(), expected)

        # Test: Non-consecutive dims (A,C) with Replicate on B - CAN merge now
        mesh["A", "C"]._flatten("A_C")

        local_tensor = torch.ones(8, 8, device=self.device_type)
        dt = DTensor.from_local(
            local_tensor,
            mesh,
            (Partial("sum"), Replicate(), Partial("sum")),
            run_check=False,
        )

        comm_mode = CommDebugMode()
        with comm_mode:
            result = dt.redistribute(mesh, (Replicate(), Replicate(), Replicate()))

        # Replicate on dim B (not Partial) - CAN merge dims 0 and 2
        self.assertEqual(comm_mode.get_total_counts(), 1)

        # Verify correctness: sum across A (2) and C (2) = 4x
        expected = local_tensor * 4
        self.assertEqual(result.to_local(), expected)

        # Test: Non-consecutive dims (A,C) with Shard on B - CAN merge
        local_tensor = torch.ones(8, 8, device=self.device_type)
        dt = DTensor.from_local(
            local_tensor,
            mesh,
            (Partial("sum"), Shard(0), Partial("sum")),
            run_check=False,
        )

        comm_mode = CommDebugMode()
        with comm_mode:
            result = dt.redistribute(mesh, (Replicate(), Replicate(), Replicate()))

        # Shard on dim B breaks the consecutive allreduce sequence
        # So we have 3 ops: allreduce on A, allgather on B, allreduce on C
        # (non-consecutive allreduces are not merged to preserve correctness)
        self.assertEqual(comm_mode.get_total_counts(), 3)

        # Verify correctness: sum across A (2) and C (2) = 4x, gather on B
        expected = torch.ones(8 * 2, 8, device=self.device_type) * 4
        self.assertEqual(result.to_local(), expected)


class UnevenFlattenedReduceScatterTest(DTensorContinuousTestBase):
    """Test for correctness of flattened reduce_scatter with uneven tensor dimensions.

    When redistributing Partial,Partial → Shard(dim),Shard(dim) on a 2D mesh,
    uneven tensor dimensions can cause incorrect results if the flattened
    optimization doesn't properly handle padding/unpadding.
    """

    world_size = 6  # 2 x 3 mesh

    def test_partial_partial_to_shard_shard_uneven(self):
        """Test that Partial,Partial -> Shard(0),Shard(0) produces correct results with uneven dims.

        With mesh [2, 3] and tensor dim 0 size = 4:
        - Two-step approach: elements end up on ranks [0,1,_,3,4,_] (2 and 5 empty)
        - Flattened approach: elements end up on ranks [0,1,2,3,_,_] (4 and 5 empty)

        The flattened optimization should NOT be applied when it would change
        which elements go to which ranks.
        """
        mesh = init_device_mesh(self.device_type, (2, 3), mesh_dim_names=("A", "B"))
        # Create flattened mesh for the optimization
        mesh["A", "B"]._flatten("A_B")

        # Tensor size 4 on dim 0, mesh total size 6
        # This creates an uneven sharding scenario
        tensor_size = 4
        local_tensor = torch.arange(
            tensor_size, dtype=torch.float32, device=self.device_type
        ).unsqueeze(1)  # Shape: [4, 1]

        # Create a Partial,Partial DTensor (each rank has the same values)
        dt = DTensor.from_local(
            local_tensor.clone(),
            mesh,
            (Partial("sum"), Partial("sum")),
            run_check=False,
        )

        # Redistribute to Shard(0),Shard(0)
        result = dt.redistribute(mesh, (Shard(0), Shard(0)))

        # Compute what the two-step approach should produce
        # Step 1: reduce_scatter on mesh dim 0 (size 2)
        #   Tensor size 4, 2 chunks -> [2, 2], no padding
        #   Row 0 (ranks 0,1,2): elements [0,1]
        #   Row 1 (ranks 3,4,5): elements [2,3]
        # Step 2: reduce_scatter on mesh dim 1 (size 3)
        #   Row 0: size 2, 3 chunks -> [1,1,0], padded to [1,1,1]
        #     Rank 0: element 0, Rank 1: element 1, Rank 2: empty
        #   Row 1: size 2, 3 chunks -> [1,1,0], padded to [1,1,1]
        #     Rank 3: element 2, Rank 4: element 3, Rank 5: empty

        # Expected local tensor sizes per rank (two-step):
        # Ranks 0,1,3,4: size 1
        # Ranks 2,5: size 0 (empty)
        expected_sizes = {0: 1, 1: 1, 2: 0, 3: 1, 4: 1, 5: 0}

        # Expected values per rank (after reduction = 6x original since 6 ranks)
        # Two-step: rank 0 -> 0*6, rank 1 -> 1*6, rank 3 -> 2*6, rank 4 -> 3*6
        expected_values = {0: 0.0, 1: 1.0, 3: 2.0, 4: 3.0}

        rank = dist.get_rank()
        local_result = result.to_local()

        # Check size
        expected_size = expected_sizes[rank]
        self.assertEqual(
            local_result.size(0),
            expected_size,
            lambda msg: f"{msg}\nRank {rank}: expected size {expected_size}, got {local_result.size(0)}",
        )

        # Check value for non-empty ranks
        if expected_size > 0:
            expected_val = expected_values[rank] * 6  # 6 ranks contributing
            self.assertEqual(
                local_result[0, 0].item(),
                expected_val,
                lambda msg: f"{msg}\nRank {rank}: expected value {expected_val}, got {local_result[0, 0].item()}",
            )


class UnevenFlattenedAllGatherTest(DTensorContinuousTestBase):
    """Test for correctness of flattened all_gather with uneven tensor dimensions.

    When redistributing Shard(dim),Shard(dim) -> Replicate,Replicate on a 2D
    mesh, uneven tensor dimensions produce nested chunk boundaries that do not
    coincide with the chunk boundaries of a single flattened all_gather, so
    the flattened optimization must not be applied (same rule reduce_scatter
    already enforces).
    """

    world_size = 4  # 2 x 2 mesh

    @parametrize("tensor_size, expected_all_gathers", [(5, 2), (8, 1)])
    def test_shard_shard_to_replicate_replicate(
        self, tensor_size, expected_all_gathers
    ):
        """Check correctness and collective counts for uneven and even dims.

        With mesh [2, 2] and tensor dim 0 size = 5:
        - Nested chunking: dim split [3, 2] across mesh dim 0, then [2, 1] and
          [1, 1] across mesh dim 1 -> local sizes (2, 1, 1, 1).
        - A single flattened all_gather over 4 ranks assumes flat chunk sizes
          (2, 2, 1, 0), so gathering the nested shards with it reassembles the
          tensor with rows misplaced and zero padding injected.
        """
        mesh = init_device_mesh(self.device_type, (2, 2), mesh_dim_names=("A", "B"))
        # Create flattened mesh so the flattened optimization is eligible
        mesh["A", "B"]._flatten("A_B")

        full_tensor = torch.arange(
            tensor_size * 3, dtype=torch.float32, device=self.device_type
        ).reshape(tensor_size, 3)
        dt = distribute_tensor(full_tensor, mesh, (Shard(0), Shard(0)))

        comm_mode = CommDebugMode()
        with comm_mode:
            result = dt.redistribute(mesh, (Replicate(), Replicate()))

        self.assertEqual(result.to_local(), full_tensor)
        self.assertEqual(
            comm_mode.get_comm_counts()[funcol.all_gather_into_tensor],
            expected_all_gathers,
        )
        self.assertEqual(comm_mode.get_total_counts(), expected_all_gathers)


instantiate_parametrized_tests(UnevenFlattenedAllGatherTest)


RedistributeTestWithLocalTensor = create_local_tensor_test_class(
    RedistributeTest,
    base_class=LocalDTensorContinuousTestBase,
)

MultiDimRedistributeTestWithLocalTensor = create_local_tensor_test_class(
    MultiDimRedistributeTest,
    skipped_tests=["test_multi_dim_mesh"],
    base_class=LocalDTensorContinuousTestBase,
)

MultiDimRedistributeOptimizationTestWithLocalTensor = create_local_tensor_test_class(
    MultiDimRedistributeOptimizationTest,
    base_class=LocalDTensorContinuousTestBase,
)

DistributeWithDeviceOrderTestWithLocalTensor = create_local_tensor_test_class(
    DistributeWithDeviceOrderTest,
    base_class=LocalDTensorContinuousTestBase,
)


class _CollectiveDtypeTracer(torch.utils._python_dispatch.TorchDispatchMode):
    """Records the dtype of the first tensor argument for each _c10d_functional op."""

    def __init__(self):
        super().__init__()
        self.events: list[tuple[str, torch.dtype]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        if "_c10d_functional" in name and args and isinstance(args[0], torch.Tensor):
            self.events.append((name, args[0].dtype))
        return func(*args, **kwargs)

    def dtypes_for(self, op_substr: str) -> list[torch.dtype]:
        return [dt for name, dt in self.events if op_substr in name]


class RedistributeBackwardDtypeTest(TestCase):
    """Verify ``DTensor.redistribute(..., backward_dtype=...)`` actually runs the
    backward collective at the requested dtype.

    A fake process group lets us run this single-process; a TorchDispatchMode
    tracer captures the dtype of each ``_c10d_functional`` collective.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()
        super().tearDownClass()

    def test_backward_dtype_runs_backward_collective_at_that_dtype(self):
        mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp",))
        local = torch.randn(16, 8, dtype=torch.float32, requires_grad=True)
        dt = DTensor.from_local(local, mesh, [Shard(0)])

        tracer = _CollectiveDtypeTracer()
        with tracer:
            out = dt.redistribute(
                mesh,
                [Replicate()],
                forward_dtype=torch.bfloat16,
                backward_dtype=torch.bfloat16,
            )
            grad_d = DTensor.from_local(
                torch.ones(64, 8, dtype=out.dtype), mesh, [Partial()]
            )
            out.backward(grad_d)

        self.assertEqual(tracer.dtypes_for("all_gather_into_tensor"), [torch.bfloat16])
        self.assertEqual(tracer.dtypes_for("reduce_scatter_tensor"), [torch.bfloat16])
        self.assertEqual(local.grad.dtype, torch.float32)

    def test_forward_and_backward_dtype_differ(self):
        mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp",))
        local = torch.randn(16, 8, dtype=torch.float32, requires_grad=True)
        dt = DTensor.from_local(local, mesh, [Shard(0)])

        tracer = _CollectiveDtypeTracer()
        with tracer:
            out = dt.redistribute(
                mesh,
                [Replicate()],
                forward_dtype=torch.bfloat16,
                backward_dtype=torch.float32,
            )
            grad_d = DTensor.from_local(
                torch.ones(64, 8, dtype=out.dtype), mesh, [Partial()]
            )
            out.backward(grad_d)

        self.assertEqual(tracer.dtypes_for("all_gather_into_tensor"), [torch.bfloat16])
        self.assertEqual(tracer.dtypes_for("reduce_scatter_tensor"), [torch.float32])
        self.assertEqual(local.grad.dtype, torch.float32)


if __name__ == "__main__":
    run_tests()
