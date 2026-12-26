# Owner(s): ["oncall: distributed"]

import itertools
import random
from itertools import chain
from unittest.mock import patch

import numpy as np

import torch
from torch.distributed.tensor import (
    DeviceMesh,
    distribute_tensor,
    DTensor,
    init_device_mesh,
    Partial,
    Replicate,
    Shard,
)
from torch.distributed.tensor._collective_utils import redistribute_cost
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._op_schema import (
    OpSchema,
    OpSpec,
    OpStrategy,
    RuntimeSchemaInfo,
    TupleStrategy,
)
from torch.distributed.tensor._ops._einsum_strategy import (
    EinsumDims,
    gen_einsum_strategies,
)
from torch.distributed.tensor._ops._math_ops import common_reduction_strategy
from torch.distributed.tensor._ops.utils import replicate_op_strategy
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor.experimental import register_sharding
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorContinuousTestBase,
    DTensorOpTestBase,
    DTensorTestBase,
    LocalDTensorContinuousTestBase,
    NUM_DEVICES,
    op_strategy_context,
    with_comms,
)
from torch.testing._internal.distributed.fake_pg import FakeStore


try:
    from torch.utils._cxx_pytree import tree_leaves
except ImportError:
    from torch.utils._pytree import tree_leaves  # type: ignore[no-redef]


aten = torch.ops.aten


def extract_tensor_meta(t) -> TensorMeta:
    return TensorMeta(t.shape, t.stride(), t.dtype)


class TestEinsumDims(TestCase):
    def test_batch_dims(self):
        equation = "abc,abc->abc"
        input_dims, output_dim = EinsumDims.parse_equation(equation)
        edims = EinsumDims.parse_dims(input_dims, output_dim)

        self.assertEqual(edims.batch_dims, ["a", "b", "c"])
        self.assertEqual(edims.contracting_dims, [])
        self.assertEqual(edims.lhs_out_only_dims, [])
        self.assertEqual(edims.rhs_out_only_dims, [])

    def test_mm_dims(self):
        equation = "mk,kn->mn"
        input_dims, output_dim = EinsumDims.parse_equation(equation)
        edims = EinsumDims.parse_dims(input_dims, output_dim)

        self.assertEqual(edims.batch_dims, [])
        self.assertEqual(edims.contracting_dims, ["k"])
        self.assertEqual(edims.lhs_out_only_dims, ["m"])
        self.assertEqual(edims.rhs_out_only_dims, ["n"])

    def test_bmm_dims(self):
        equation = "bmk,bkn->bmn"
        input_dims, output_dim = EinsumDims.parse_equation(equation)
        edims = EinsumDims.parse_dims(input_dims, output_dim)

        self.assertEqual(edims.batch_dims, ["b"])
        self.assertEqual(edims.contracting_dims, ["k"])
        self.assertEqual(edims.lhs_out_only_dims, ["m"])
        self.assertEqual(edims.rhs_out_only_dims, ["n"])

        equation = "bcmk,bckn->bcmn"
        input_dims, output_dim = EinsumDims.parse_equation(equation)
        edims = EinsumDims.parse_dims(input_dims, output_dim)

        self.assertEqual(edims.batch_dims, ["b", "c"])
        self.assertEqual(edims.contracting_dims, ["k"])
        self.assertEqual(edims.lhs_out_only_dims, ["m"])
        self.assertEqual(edims.rhs_out_only_dims, ["n"])

    def test_free_dims(self):
        equation = "abc,ab->abc"
        input_dims, output_dim = EinsumDims.parse_equation(equation)
        edims = EinsumDims.parse_dims(input_dims, output_dim)

        self.assertEqual(edims.batch_dims, ["a", "b"])
        self.assertEqual(edims.contracting_dims, [])
        self.assertEqual(edims.lhs_out_only_dims, ["c"])
        self.assertEqual(edims.rhs_out_only_dims, [])

        equation = "abd,bf->abfd"  # codespell:ignore
        input_dims, output_dim = EinsumDims.parse_equation(equation)
        edims = EinsumDims.parse_dims(input_dims, output_dim)

        self.assertEqual(edims.batch_dims, ["b"])
        self.assertEqual(edims.contracting_dims, [])
        self.assertEqual(edims.lhs_out_only_dims, ["a", "d"])
        self.assertEqual(edims.rhs_out_only_dims, ["f"])


class TestEinsumStrategies(DTensorOpTestBase):
    @property
    def world_size(self) -> int:
        return 4

    def test_mm_1d_mesh(self):
        mesh = self.build_device_mesh()

        all_strats = gen_einsum_strategies("mk,kn->mn", mesh)
        self.assertEqual(len(all_strats.strategies), 4)

    def test_mm_2d_mesh(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size).reshape(2, 2))

        all_strats = gen_einsum_strategies("mk,kn->mn", mesh)
        self.assertEqual(len(all_strats.strategies), 16)

    def test_bmm_1d_mesh(self):
        mesh = self.build_device_mesh()

        all_strats = gen_einsum_strategies("bmk,bkn->bmn", mesh)
        self.assertEqual(len(all_strats.strategies), 5)

    def test_bmm_diffinndim_2d_mesh(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size).reshape(2, 2))
        all_strats = gen_einsum_strategies("bmk,kn->bmn", mesh)
        self.assertEqual(len(all_strats.strategies), 25)

    def test_bmm_diffoutndim_2d_mesh(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size).reshape(2, 2))
        all_strats = gen_einsum_strategies("bmk,k->bm", mesh)
        self.assertEqual(len(all_strats.strategies), 16)

    def test_bmm_2d_mesh(self):
        mesh = DeviceMesh(self.device_type, torch.arange(self.world_size).reshape(2, 2))

        all_strats = gen_einsum_strategies("bmk,bkn->bmn", mesh)
        self.assertEqual(len(all_strats.strategies), 25)

    def test_pointwise_1d_mesh(self):
        mesh = self.build_device_mesh()

        simple_strats = gen_einsum_strategies("abcd,abcd->abcd", mesh)
        self.assertEqual(len(simple_strats.strategies), 5)

        broadcast_strats = gen_einsum_strategies("bcd,abcd->abcd", mesh)
        self.assertEqual(len(broadcast_strats.strategies), 5)

    def test_linearity_1d_mesh(self):
        mesh = self.build_device_mesh()

        all_strats = gen_einsum_strategies("abcd,abcd->abcd", mesh, linearity=True)
        self.assertEqual(len(all_strats.strategies), 6)


class TestCostModel(DTensorOpTestBase):
    @property
    def world_size(self) -> int:
        return 4

    def test_redistribute_cost_mesh_1d(self):
        mesh_1d = self.build_device_mesh()
        shard_placement = (Shard(0),)
        replica_placement = (Replicate(),)
        partial_placement = (Partial(),)

        global_tensor = torch.randn(10, 10)
        global_tensor_meta = extract_tensor_meta(global_tensor)

        # shard spec
        shard_spec = DTensorSpec(mesh_1d, shard_placement, global_tensor_meta)
        # replica spec
        replica_spec = DTensorSpec(mesh_1d, replica_placement, global_tensor_meta)
        # partial spec
        partial_spec = DTensorSpec(mesh_1d, partial_placement, global_tensor_meta)

        # make sure reshard cost is 0 for the same spec redistribute
        for spec in [shard_spec, replica_spec, partial_spec]:
            cost = redistribute_cost(spec, spec)
            self.assertEqual(cost, 0)

        # shard -> replicate
        allgather_cost = redistribute_cost(shard_spec, replica_spec)
        # partial -> shard
        reduce_scatter_cost = redistribute_cost(partial_spec, shard_spec)
        # partial -> replicate
        allreduce_cost = redistribute_cost(partial_spec, replica_spec)
        self.assertEqual(allgather_cost, reduce_scatter_cost)
        self.assertTrue(allreduce_cost + 1 < allgather_cost + reduce_scatter_cost)
        # shard to partial
        cost = redistribute_cost(shard_spec, partial_spec)
        self.assertEqual(cost, float("inf"))

    def test_redistribute_cost_strided_shard(self):
        """_StridedShard specs get inf cost (shard_order is None bail-out)."""
        mesh_1d = self.build_device_mesh()

        global_tensor_meta = extract_tensor_meta(torch.randn(10, 10))

        strided_shard_spec = DTensorSpec(
            mesh_1d, (_StridedShard(0, split_factor=2),), global_tensor_meta
        )
        replica_spec = DTensorSpec(mesh_1d, (Replicate(),), global_tensor_meta)

        # _StridedShard as source: shard_order is None → inf
        self.assertEqual(
            redistribute_cost(strided_shard_spec, replica_spec), float("inf")
        )
        # Replicate as source: is_replicated() short-circuits to 0 before
        # reaching the shard_order check
        self.assertEqual(redistribute_cost(replica_spec, strided_shard_spec), 0.0)

    def test_addmm_partial_redistribute(self):
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))
        # bias/mat1/mat2 are the GLOBAL (unsharded) tensors, distributed below;
        # the final assert checks full_tensor() against the global addmm. Every
        # rank must therefore draw identical values: distribute_tensor broadcasts
        # from rank 0, and the Partial() mat1 reconstruction sums mat1/world_size
        # across ranks, which only recovers the global mat1 if all ranks match.
        # This class is a MultiThreadedTestCase, so ranks are threads sharing the
        # process-global default generator; a per-thread local Generator gives
        # each rank its own state seeded identically, avoiding interleaved draws.
        gen = torch.Generator().manual_seed(0)
        bias = torch.randn(8, generator=gen)
        mat1 = torch.randn(50, 6, generator=gen)
        mat2 = torch.randn(6, 8, generator=gen)

        dist_bias = distribute_tensor(bias, mesh, [Shard(0)])
        dist_mat1 = DTensor.from_local(
            mat1 / self.world_size,
            mesh,
            [Partial()],
            run_check=False,
        )
        dist_mat2 = distribute_tensor(mat2, mesh, [Shard(1)])

        dist_out = torch.addmm(dist_bias, dist_mat1, dist_mat2)

        self.assertEqual(dist_out.placements, (Shard(1),))
        self.assertEqual(dist_out.full_tensor(), torch.addmm(bias, mat1, mat2))

    def test_redistribute_cost_mesh_2d(self):
        mesh_2d = DeviceMesh(
            self.device_type, torch.arange(self.world_size).reshape(2, 2)
        )
        shard_placement = (Shard(0), Shard(0))
        replica_placement = (Replicate(), Replicate())
        partial_placement = (Partial(), Partial())

        global_tensor = torch.randn(8, 8)
        global_tensor_meta = extract_tensor_meta(global_tensor)

        # shard spec
        shard_spec = DTensorSpec(mesh_2d, shard_placement, global_tensor_meta)
        # replica spec
        replica_spec = DTensorSpec(mesh_2d, replica_placement, global_tensor_meta)
        # partial spec
        partial_spec = DTensorSpec(mesh_2d, partial_placement, global_tensor_meta)

        # make sure reshard cost is 0 for the same spec redistribute
        for spec in [shard_spec, replica_spec, partial_spec]:
            cost = redistribute_cost(spec, spec)
            self.assertEqual(cost, 0)

        # shard -> replicate
        allgather_cost = redistribute_cost(shard_spec, replica_spec)
        # partial -> replicate
        allreduce_cost = redistribute_cost(partial_spec, replica_spec)
        # partial -> shard
        reduce_scatter_cost = redistribute_cost(partial_spec, shard_spec)
        self.assertTrue(allreduce_cost > allgather_cost)
        self.assertTrue(allreduce_cost > reduce_scatter_cost)

    def test_mm_strategies(self):
        mesh = self.build_device_mesh()
        lhs_tensor = torch.randn(6, 8)
        rhs_tensor = torch.randn(8, 12)
        lhs_tensor_meta = extract_tensor_meta(lhs_tensor)
        rhs_tensor_meta = extract_tensor_meta(rhs_tensor)

        mm_combs = (
            (Shard(0), Replicate()),
            (Replicate(), Shard(1)),
            (Shard(1), Shard(0)),
            (Replicate(), Replicate()),
        )
        for lhs, rhs in mm_combs:
            lhs_spec = DTensorSpec(mesh, (lhs,), lhs_tensor_meta)
            rhs_spec = DTensorSpec(mesh, (rhs,), rhs_tensor_meta)

            op_schema = OpSchema(
                torch.ops.aten.mm.default,
                (lhs_spec, rhs_spec),
                {},
            )
            # test sharding prop
            output_sharding = DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding_non_cached(
                op_schema
            )
            self.assertFalse(output_sharding.needs_redistribute)

    def test_t_prunes_unproven_unbacked_strided_shard_candidates(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.distributed.tensor._ops.utils import is_tensor_shardable
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        mesh = DeviceMesh("cpu", torch.arange(2), _init_backend=False, _rank=0)
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv())
        strategy_info = (
            DTensor._op_dispatcher.sharding_propagator.op_single_dim_strategy_funcs[
                torch.ops.aten.t.default
            ]
        )
        self.assertFalse(strategy_info.allow_unbacked_sharding)

        with fake_mode:
            split_factor = fake_mode.shape_env.create_unbacked_symint()
            torch._dynamo.override_optimization_hint(split_factor, 8)
            input_meta = TensorMeta(
                torch.Size([2048 * split_factor, 8]),
                (8, 1),
                torch.float32,
            )

            unproven_input_spec = DTensorSpec(
                mesh,
                (_StridedShard(1, split_factor=split_factor),),
                input_meta,
            )
            self.assertFalse(
                is_tensor_shardable(
                    input_meta.shape,
                    unproven_input_spec,
                    allow_unbacked_sharding=strategy_info.allow_unbacked_sharding,
                )
            )

            input_spec = DTensorSpec(
                mesh,
                (_StridedShard(0, split_factor=split_factor),),
                input_meta,
            )
            op_schema = OpSchema(torch.ops.aten.t.default, (input_spec,), {})
            output_sharding = DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding_non_cached(
                op_schema
            )

        self.assertFalse(output_sharding.needs_redistribute)
        self.assertEqual(
            output_sharding.output_spec.placements,
            (_StridedShard(1, split_factor=split_factor),),
        )

    def test_bmm_strategies(self):
        mesh = self.build_device_mesh()
        lhs_tensor = torch.randn(8, 6, 8)
        rhs_tensor = torch.randn(8, 8, 12)
        lhs_tensor_meta = extract_tensor_meta(lhs_tensor)
        rhs_tensor_meta = extract_tensor_meta(rhs_tensor)

        bmm_combs = (
            (Shard(0), Shard(0)),
            (Shard(1), Replicate()),
            (Replicate(), Shard(2)),
            (Shard(2), Shard(1)),
            (Replicate(), Replicate()),
        )
        for lhs, rhs in bmm_combs:
            lhs_spec = DTensorSpec(mesh, (lhs,), lhs_tensor_meta)
            rhs_spec = DTensorSpec(mesh, (rhs,), rhs_tensor_meta)

            op_schema = OpSchema(
                torch.ops.aten.bmm.default,
                (lhs_spec, rhs_spec),
                {},
            )
            # test sharding prop
            output_sharding = DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding_non_cached(
                op_schema
            )
            self.assertFalse(output_sharding.needs_redistribute)

    def test_redistribute_cost_partial_to_different_partial_is_infinite(self):
        """Test that redistributing from Partial("sum") to Partial("avg") has infinite cost.

        Converting between different Partial types (e.g., sum -> avg) is not supported,
        so the redistribute cost should be infinite to prevent this strategy from being chosen.
        """
        mesh_1d = self.build_device_mesh()
        global_tensor = torch.randn(10, 10)
        global_tensor_meta = extract_tensor_meta(global_tensor)

        partial_sum_spec = DTensorSpec(mesh_1d, (Partial("sum"),), global_tensor_meta)
        partial_avg_spec = DTensorSpec(mesh_1d, (Partial("avg"),), global_tensor_meta)

        # Cost should be infinite since converting between different Partial types is unsupported
        cost = redistribute_cost(partial_sum_spec, partial_avg_spec)
        self.assertEqual(cost, float("inf"))

    def test_redistribute_cost_with_order(self):
        mesh_2d = DeviceMesh(
            self.device_type, torch.arange(self.world_size).reshape(2, 2)
        )

        # Source: Shard on dim 0 across all three mesh dimensions
        source_placement = (Shard(0), Shard(0))

        # Target: Replicate on first mesh dimension, shard on others
        # This requires 2 allgathers, one on dim=0 and one on dim=1
        replicate_mesh_dim0 = (Replicate(), Shard(0))

        # Target: Replicate on second mesh dimension, shard on others
        # This requires 1 allgather on dim=1
        replicate_mesh_dim1 = (Shard(0), Replicate())

        global_tensor = torch.randn(4, 4)
        global_tensor_meta = extract_tensor_meta(global_tensor)

        source_spec = DTensorSpec(mesh_2d, source_placement, global_tensor_meta)
        target_spec_dim0 = DTensorSpec(mesh_2d, replicate_mesh_dim0, global_tensor_meta)
        target_spec_dim1 = DTensorSpec(mesh_2d, replicate_mesh_dim1, global_tensor_meta)

        # Calculate costs for allgather on each mesh dimension
        cost_mesh_dim0 = redistribute_cost(source_spec, target_spec_dim0)
        cost_mesh_dim1 = redistribute_cost(source_spec, target_spec_dim1)

        # Cost increases with earlier mesh dimensions due to the way
        # mesh dimensions are ordered (outer to inner in device hierarchy)
        self.assertGreater(cost_mesh_dim0, cost_mesh_dim1)


class TestReductionStrategy(TestCase):
    def setUp(self):
        super().setUp()
        self.world_size = 4
        store = FakeStore()
        torch.distributed.init_process_group(
            backend="fake", rank=0, world_size=self.world_size, store=store
        )

    def tearDown(self):
        super().tearDown()
        torch.distributed.destroy_process_group()

    def _make_spec(self, mesh: DeviceMesh, placements):
        tensor_meta = TensorMeta(
            shape=torch.Size([8, 8]), stride=(8, 1), dtype=torch.float32
        )
        return DTensorSpec(mesh, tuple(placements), tensor_meta)

    def test_common_reduction_strategy_uses_per_strategy_linearity(self):
        mesh = DeviceMesh("cpu", torch.arange(self.world_size).reshape(2, 2))
        partial_avg_spec = self._make_spec(mesh, (Partial("avg"), Replicate()))
        sharded_spec = self._make_spec(mesh, (Shard(0), Shard(1)))

        reduction_strategy = common_reduction_strategy(
            OpStrategy([OpSpec(partial_avg_spec), OpSpec(sharded_spec)]),
            [0],
            reduction_op="sum",
        )

        sharded_reduction_spec = reduction_strategy.strategies[1]
        self.assertEqual(
            sharded_reduction_spec.input_specs[0].placements, (Shard(0), Shard(1))
        )
        self.assertEqual(
            sharded_reduction_spec.output_spec.placements,
            (Partial("sum"), Shard(0)),
        )


class TestEmptyChannelShardStrategy(TestCase):
    def setUp(self):
        super().setUp()
        torch.distributed.init_process_group(
            backend="fake", rank=0, world_size=3, store=FakeStore()
        )

    def tearDown(self):
        super().tearDown()
        torch.distributed.destroy_process_group()

    def test_pooling_and_upsampling_ops_share_one_filter(self):
        # Every pooling, max_unpool and upsampling op with a single-dim strategy,
        # forward and backward, checks its inputs for empty non-batch shards.
        from torch.distributed.tensor._ops._math_ops import (
            _pool_full_mesh_strategy_filter,
        )

        propagator = DTensor._op_dispatcher.sharding_propagator
        ops = [
            op
            for op in propagator.op_single_dim_strategy_funcs
            if op._overloadname == "default"
            and ("pool" in op._opname or "upsample" in op._opname)
        ]
        self.assertIn(torch.ops.aten._adaptive_avg_pool2d.default, ops)
        self.assertIn(torch.ops.aten.upsample_nearest2d_backward.default, ops)
        for op in ops:
            info = propagator.op_single_dim_strategy_funcs[op]
            self.assertIs(
                info.full_mesh_strategy_filter,
                _pool_full_mesh_strategy_filter,
                msg=str(op),
            )

    def test_adaptive_avg_pool2d_backward(self):
        # The filter does not depend on the device: on CPU and CUDA meshes
        # alike, the 4 channels of 3 ranks, which leave the last rank none, are
        # gathered, even though the CUDA kernel accepts an empty grad_input.
        op = torch.ops.aten._adaptive_avg_pool2d_backward.default
        propagator = DTensor._op_dispatcher.sharding_propagator
        for device_type in ("cpu", "cuda"):
            mesh = DeviceMesh(device_type, torch.arange(3), _init_backend=False)
            specs = []
            for shape in [(2, 4, 2, 2), (2, 4, 8, 8)]:
                t = torch.empty(shape, device="meta")
                meta = TensorMeta(t.shape, t.stride(), t.dtype)
                specs.append(DTensorSpec(mesh, (Shard(1),), tensor_meta=meta))
            schema = OpSchema(op, tuple(specs), {})
            out = propagator.propagate_op_sharding_non_cached(schema)
            self.assertEqual(out.output_spec.placements, (Replicate(),))
            self.assertTrue(out.needs_redistribute)

    def _propagate_batch_norm(
        self, device_type, op, channels, stats, *scalars, x_placement=Shard(1), out=None
    ):
        # Propagates a batch_norm op on a mesh of 3 ranks and returns the
        # placements of its first output. stats=None leaves out the optional
        # running stats, which keeps the decomposition path cheap, and a pair
        # places running_mean and running_var differently.
        mesh = DeviceMesh(device_type, torch.arange(3), _init_backend=False)

        def spec(shape, placement, dtype=torch.float32):
            t = torch.empty(shape, device="meta", dtype=dtype)
            meta = TensorMeta(t.shape, t.stride(), t.dtype)
            return DTensorSpec(mesh, (placement,), tensor_meta=meta)

        activation = (2, channels, 3, 3)
        x, grad_out = spec(activation, x_placement), spec(activation, Shard(1))
        weight, bias, save_mean, save_var = (
            spec((channels,), Shard(0)) for _ in range(4)
        )
        running = [None, None]
        if stats is not None:
            pair = stats if isinstance(stats, tuple) else (stats, stats)
            running = [spec((channels,), placement) for placement in pair]
        backward = (grad_out, x, weight, *running, save_mean, save_var)
        args = {
            aten._native_batch_norm_legit.no_stats: (x, weight, bias, *scalars),
            aten.native_batch_norm_backward.default: (*backward, *scalars),
            aten.native_batch_norm_backward.out: (*backward, *scalars),
            aten.batch_norm_backward.default: (
                *backward,
                *scalars,
                spec((0,), Replicate(), torch.uint8),
            ),
            aten.miopen_batch_norm_backward.default: (
                x,
                grad_out,
                *backward[2:],
                *scalars,
            ),
            aten.cudnn_batch_norm_backward.default: (
                x,
                grad_out,
                *backward[2:],
                *scalars,
                spec((0,), Replicate(), torch.uint8),
            ),
        }.get(op, (x, weight, bias, *running, *scalars))
        kwargs = {}
        if out is not None:
            save = Shard(0) if out.is_shard() else Replicate()
            first, *rest = (arg.name for arg in op._schema.arguments if arg.is_out)
            kwargs[first] = spec(activation, out)
            kwargs.update((name, spec((channels,), save)) for name in rest)
        schema = OpSchema(op, args, kwargs)
        propagator = DTensor._op_dispatcher.sharding_propagator
        output_spec = propagator.propagate_op_sharding_non_cached(schema).output_spec
        return output_spec[0].placements

    def test_batch_norm_check_needs_training_in_cache_key(self):
        # When an op's schema_info omits training from the sharding cache key
        # (static_argnum > training's arg index), an eval-mode gather would be
        # reused in training, so the selection is kept unchecked. Conversely,
        # register_sharding hashes non-tensor args including training, so its
        # selections are checked.
        op = aten.native_batch_norm.default
        cudnn_op = aten.cudnn_batch_norm.default
        propagator = DTensor._op_dispatcher.sharding_propagator
        with (
            patch.dict(propagator.op_strategy_funcs),
            patch.dict(propagator.op_to_schema_info),
        ):
            propagator.op_to_schema_info[op] = RuntimeSchemaInfo(needs_pytree=True)
            out = self._propagate_batch_norm("cpu", op, 4, Shard(0), True, 0.1, 1e-5)
            self.assertEqual(out, (Shard(1),))

            s1, s0, r = Shard(1), Shard(0), Replicate()
            register_sharding(cudnn_op)(
                lambda *args: [
                    ([s1, s0, s0, r], [s1, s0, s0, s0, s0, None, None, None]),
                    ([r, r, r, r], [r, r, r, r, r, None, None, None]),
                ]
            )
            with self.assertRaisesRegex(RuntimeError, "writes in place"):
                self._propagate_batch_norm("cpu", cudnn_op, 4, s0, True, 0.1, 1e-5)
            out = self._propagate_batch_norm("cpu", cudnn_op, 4, s0, False, 0.1, 1e-5)
            self.assertEqual(out, (r,))

    def test_batch_norm_decomposition_path(self):
        # The cudnn and miopen batch_norm ops get their strategies from their
        # decompositions, and their selection is checked all the same: the 4
        # channels of 3 ranks are gathered, while 6 channels sharded like their
        # running stats stay sharded.
        for op in (aten.cudnn_batch_norm.default, aten.miopen_batch_norm.default):
            out = self._propagate_batch_norm("cpu", op, 4, Replicate(), True, 0.1, 1e-5)
            self.assertEqual(out, (Replicate(),), msg=str(op))
            out = self._propagate_batch_norm("cpu", op, 6, Shard(0), True, 0.1, 1e-5)
            self.assertEqual(out, (Shard(1),), msg=str(op))
        for op in (
            aten.cudnn_batch_norm_backward.default,
            aten.miopen_batch_norm_backward.default,
        ):
            out = self._propagate_batch_norm("cpu", op, 4, None, 1e-5)
            self.assertEqual(out, (Replicate(),), msg=str(op))

    def test_batch_norm_training_ops(self):
        # Ops without a training argument (_batch_norm_with_update and its
        # functional variant, and _batch_norm_no_update, which never trains),
        # functional variants, whose stats may move, the overload without
        # running stats, and batch_norm_backward, which has no strategy of its
        # own, gather the 4 channels too.
        cases = [
            (aten._batch_norm_with_update.default, Replicate(), (0.1, 1e-5)),
            (aten._batch_norm_with_update_functional.default, Shard(0), (0.1, 1e-5)),
            (aten._batch_norm_no_update.default, Shard(0), (0.1, 1e-5)),
            (
                aten._native_batch_norm_legit_functional.default,
                Shard(0),
                (True, 0.1, 1e-5),
            ),
            (aten._native_batch_norm_legit.no_stats, None, (True, 0.1, 1e-5)),
            (aten.batch_norm_backward.default, None, (True, 1e-5, [True] * 3)),
        ]
        for op, stats, scalars in cases:
            out = self._propagate_batch_norm("cpu", op, 4, stats, *scalars)
            self.assertEqual(out, (Replicate(),), msg=str(op))

    def test_batch_norm_running_stats_stay(self):
        # In training, running stats sharded like the input channels cannot move
        # without losing their in-place update, and keeping them leaves the last
        # of 3 ranks none of the 4 channels, so propagation raises. The error
        # suggests giving every rank a channel only if the input is sharded so.
        msg = "Replicate running_mean and running_var, or give every rank"
        for op in (
            aten.cudnn_batch_norm.default,
            aten.miopen_batch_norm.default,
            aten._native_batch_norm_legit.default,
        ):
            with self.assertRaisesRegex(RuntimeError, msg):
                self._propagate_batch_norm("cpu", op, 4, Shard(0), True, 0.1, 1e-5)
        op = aten.native_batch_norm.default
        msg = r"Replicate running_mean and running_var\.$"
        with self.assertRaisesRegex(RuntimeError, msg):
            self._propagate_batch_norm(
                "cpu", op, 4, Shard(0), True, 0.1, 1e-5, x_placement=Replicate()
            )
        # _batch_norm_with_update has no training argument and always trains.
        # Its running stats are updated in place, so sharded ones stay put just
        # the same, and with them the empty channel shard: that raises.
        # Replicated stats may stay where they are, so a gather is selected.
        op = aten._batch_norm_with_update.default
        with self.assertRaisesRegex(RuntimeError, "which this call writes in place"):
            self._propagate_batch_norm("cpu", op, 4, Shard(0), 0.1, 1e-5)
        op = aten._native_batch_norm_legit.default
        out = self._propagate_batch_norm("cpu", op, 4, Replicate(), True, 0.1, 1e-5)
        self.assertEqual(out, (Replicate(),))
        # With running_var replicated, only running_mean is in the way: the
        # error names it alone, as replicating it makes the gather that keeps
        # both stats eligible. No candidate keeps S(0) and R stats together, so
        # more channels would not help, and the error does not suggest them.
        op = aten.native_batch_norm.default
        stats = (Shard(0), Replicate())
        msg = (
            r"without moving running_mean, which this call writes in place\. "
            r"Replicate running_mean\.$"
        )
        with self.assertRaisesRegex(RuntimeError, msg):
            self._propagate_batch_norm("cpu", op, 4, stats, True, 0.1, 1e-5)

    def test_batch_norm_out_overload(self):
        # out= overloads have the strategies of their default overloads, kept to
        # the placements of the out tensors, and are checked the same way: in
        # training and in eval, channel-sharded out tensors leave no strategy
        # that gives every rank channels, so propagation raises. The error
        # names only the sharded tensors that must stay where they are, so
        # replicated running stats are not named.
        cases = [
            (aten.native_batch_norm.out, (0.1, 1e-5), "out, save_mean and save_invstd"),
            (aten._native_batch_norm_legit.out, (0.1, 1e-5), "out, save_mean and"),
            (aten.native_batch_norm_backward.out, (1e-5, [True] * 3), "out0, out1 and"),
        ]
        for op, scalars, tensors in cases:
            for training in (True, False):
                msg = rf"\(3,\) without moving {tensors}"
                with self.assertRaisesRegex(RuntimeError, msg):
                    self._propagate_batch_norm(
                        "cpu", op, 4, Replicate(), training, *scalars, out=Shard(1)
                    )
        op = aten._native_batch_norm_legit_no_training.out
        msg = (
            r"\(3,\) without moving out0, out1 and out2, which this call writes in "
            r"place\. Replicate out0, out1 and out2, or give every rank at least one "
            r"channel\.$"
        )
        with self.assertRaisesRegex(RuntimeError, msg):
            self._propagate_batch_norm(
                "cpu", op, 4, Replicate(), 0.1, 1e-5, out=Shard(1)
            )
        # In training, channel-sharded running stats stay with the out tensors,
        # which the channel strategy keeps, so more channels would help. With
        # replicated running stats it would move them, so the error does not
        # suggest more channels.
        op = aten.native_batch_norm.out
        msg = r"writes in place\. Replicate running_mean, .*, or give every rank"
        with self.assertRaisesRegex(RuntimeError, msg):
            self._propagate_batch_norm(
                "cpu", op, 4, Shard(0), True, 0.1, 1e-5, out=Shard(1)
            )
        msg = r"writes in place\. Replicate out, save_mean and save_invstd\.$"
        with self.assertRaisesRegex(RuntimeError, msg):
            self._propagate_batch_norm(
                "cpu", op, 4, Replicate(), True, 0.1, 1e-5, out=Shard(1)
            )

    def test_batch_norm_every_device_and_mode(self):
        # The check does not depend on the device: the 4 channels of 3 ranks are
        # gathered in eval, including the eval-only overload, and in the eval
        # backward on every device, also where the kernel would accept 0 channels
        # (CPU eval forward, CUDA eval backward of grad_input alone, MPS).
        mask = [True, False, False]
        for device_type in ("cpu", "cuda", "mps"):
            op = aten.native_batch_norm.default
            out = self._propagate_batch_norm(
                device_type, op, 4, Shard(0), False, 0.1, 1e-5
            )
            self.assertEqual(out, (Replicate(),), msg=device_type)
            op = aten._native_batch_norm_legit_no_training.default
            out = self._propagate_batch_norm(device_type, op, 4, Shard(0), 0.1, 1e-5)
            self.assertEqual(out, (Replicate(),), msg=device_type)
            op = aten.native_batch_norm_backward.default
            out = self._propagate_batch_norm(
                device_type, op, 4, Shard(0), False, 1e-5, mask
            )
            self.assertEqual(out, (Replicate(),), msg=device_type)


# -------------Test op strategy registration-------------
# custom op without List[Tensor] as input
# reference: https://docs.pytorch.org/docs/stable/library.html#torch.library.register_autograd
@torch.library.custom_op("mylib::numpy_sin", mutates_args=())
def numpy_sin(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x_np = x.cpu().numpy()
    y_np = y.cpu().numpy()
    out_np = np.sin(x_np) + np.sin(y_np)
    return torch.from_numpy(out_np).to(device=x.device)


def setup_context(ctx, inputs, output):
    (x, y) = inputs
    ctx.save_for_backward(x, y)


def backward(ctx, grad):
    (x, y) = ctx.saved_tensors
    return grad * x.cos(), grad * y.cos()


@numpy_sin.register_fake
def _fw(x, y):
    return torch.empty_like(x)


torch.library.register_autograd(
    "mylib::numpy_sin", backward, setup_context=setup_context
)


# custom op with List[Tensor] as input
@torch.library.custom_op("mylib::numpy_tuple_sin", mutates_args=())
def numpy_tuple_sin(
    x: torch.Tensor, y: list[torch.Tensor], z: torch.Tensor
) -> torch.Tensor:
    x_np = x.cpu().numpy()
    y_np = [i.cpu().numpy() for i in y]
    z_np = z.cpu().numpy()

    out_np = np.sin(x_np) + np.sin(z_np) + sum(np.sin(i) for i in y_np)
    return torch.from_numpy(out_np).to(device=x.device)


def setup_tuple_context(ctx, inputs, output):
    (x, y, z) = inputs
    ctx.save_for_backward(x, y, z)


def tuple_backward(ctx, grad):
    (x, y, z) = ctx.saved_tensors
    return grad * x.cos(), [grad * i.cos() for i in y], grad * z.cos()


@numpy_tuple_sin.register_fake
def _fw_tuple(x, y, z):
    return torch.empty_like(x)


torch.library.register_autograd(
    "mylib::numpy_tuple_sin", tuple_backward, setup_context=setup_tuple_context
)


def detect_exists_identical_opspec(*args, op, mesh, strategy_function) -> bool:
    """
    Given sample input args, detect if identical OpSpecs exists under the same
    OpStrategy.

    """
    tree_args = tree_leaves(args)
    # metadata for each argument
    arg_tensor_metadata = [extract_tensor_meta(i) for i in args]
    # possible combination of placements for each arg
    arg_placement_comb = []
    for i in tree_args:
        if isinstance(i, torch.Tensor):
            # possible placement choice for argument i
            placement_choices = (Replicate(), *[Shard(i) for i in range(i.ndim)])
            # expand placement choice into full Placements for argument i
            arg_placement_comb.append(
                list(itertools.product(placement_choices, repeat=mesh.ndim))
            )
            random.shuffle(arg_placement_comb[-1])

    arg_opspec_list = []
    for idx, arg_placement in enumerate(arg_placement_comb):
        arg_opspec_list.append([])
        for placement in arg_placement:
            arg_opspec_list[idx].append(
                OpSpec(
                    output_specs=DTensorSpec(
                        mesh, placement, tensor_meta=arg_tensor_metadata[idx]
                    )
                )
            )

    op_schema = OpSchema(
        op,
        args_schema=(tuple(OpStrategy(i) for i in arg_opspec_list)),
        kwargs_schema={},
    )
    with op_strategy_context(op, strategy_function):
        output_strategy = strategy_function(op_schema)
        # OpSpec doesn't have hashing, convert to str to compare
        output_strategy_str_list = [
            str(j) for i in tree_leaves(output_strategy) for j in i.strategies
        ]
        return len(output_strategy_str_list) == len(set(output_strategy_str_list))


class DistTensorReplicateStrategyRegistrationTest(DTensorContinuousTestBase):
    world_size = NUM_DEVICES

    @with_comms
    @patch("torch.distributed.tensor._sharding_prop._select_min_cost_strategy")
    def test_replicate_strategy_placement(self, mock_select_strategy):
        costs_from__select_strategy = []

        def mock_select_func(strategy, op_schema=None):
            """function copied from _select_strategy but with cost capturing"""
            nonlocal costs_from__select_strategy
            if len(strategy.strategies) == 1:
                costs_from__select_strategy = strategy.strategies[0].redistribute_cost
                return strategy.strategies[0]

            op_spec_costs: list[float] = []
            for op_spec in strategy.strategies:
                if op_spec.redistribute_cost is None:
                    raise AssertionError("must set redistribute cost each OpSpec!")
                costs_from__select_strategy.append(op_spec.redistribute_cost)
                redistribute_cost = sum(chain.from_iterable(op_spec.redistribute_cost))
                op_spec_costs.append(redistribute_cost)
            return strategy.strategies[op_spec_costs.index(min(op_spec_costs))]

        mock_select_strategy.side_effect = mock_select_func
        mesh = init_device_mesh(self.device_type, (2, self.world_size // 2))
        comm_mode = CommDebugMode()
        test_op = torch.ops.mylib.numpy_sin
        input_x = torch.randn([8, 16, 32], device=self.device_type)
        input_y = torch.randn([8, 16, 32], device=self.device_type)
        output = test_op(input_x, input_y)
        input_x_dt = distribute_tensor(input_x, mesh, [Shard(0), Shard(1)])
        input_y_dt = distribute_tensor(input_y, mesh, [Shard(0), Shard(1)])
        x_spec = DTensorSpec(mesh, input_x_dt.placements, extract_tensor_meta(input_x))
        new_x_spec = DTensorSpec(
            mesh, (Replicate(), Replicate()), extract_tensor_meta(input_x)
        )
        y_spec = DTensorSpec(mesh, input_y_dt.placements, extract_tensor_meta(input_y))
        new_y_spec = DTensorSpec(
            mesh, (Replicate(), Replicate()), extract_tensor_meta(input_y)
        )
        with comm_mode:
            with op_strategy_context(test_op.default, replicate_op_strategy):
                output_dt = test_op(input_x_dt, input_y_dt)
                self.assertEqual(
                    comm_mode.get_comm_counts(),
                    {
                        torch.ops.c10d_functional.all_gather_into_tensor: self.world_size,
                    },
                )
                expected_cost = [
                    [redistribute_cost(x_spec, new_x_spec)],
                    [redistribute_cost(y_spec, new_y_spec)],
                ]
                self.assertEqual(expected_cost, costs_from__select_strategy)
                self.assertEqual(output_dt.full_tensor(), output)
                self.assertEqual(output_dt.placements, [Replicate(), Replicate()])
                self.assertTrue(
                    detect_exists_identical_opspec(
                        input_x,
                        input_y,
                        op=test_op.default,
                        mesh=mesh,
                        strategy_function=replicate_op_strategy,
                    )
                )

    @with_comms
    def test_tuple_replicate_strategy_placement(self):
        mesh = init_device_mesh(self.device_type, (2, self.world_size // 2))
        test_op = torch.ops.mylib.numpy_tuple_sin
        with op_strategy_context(
            test_op.default,
            replicate_op_strategy,
            schema_info=RuntimeSchemaInfo(needs_pytree=True),
        ):
            input_x = torch.randn([8, 16, 8], device=self.device_type)
            input_y = [
                torch.randn([8, 16, 8], device=self.device_type) for _ in range(3)
            ]
            input_z = torch.randn([8, 16, 8], device=self.device_type)
            output = test_op(input_x, input_y, input_z)
            input_x_dt = distribute_tensor(input_x, mesh, [Shard(0), Shard(1)])
            input_y_dt = [
                distribute_tensor(i, mesh, [Shard(1), Shard(1)]) for i in input_y
            ]
            input_z_dt = distribute_tensor(input_z, mesh, [Shard(1), Shard(0)])
            output_dt = test_op(input_x_dt, input_y_dt, input_z_dt)
            self.assertEqual(output_dt.full_tensor(), output)
            self.assertEqual(output_dt.placements, [Replicate(), Replicate()])


class TestStrategyHashing(DTensorTestBase):
    @with_comms
    def test_call_with_different_nontensor_args(self):
        mesh = self.build_device_mesh()
        global_tensor = torch.tensor(
            [
                [29.0, 45.0, 3.0, 61.0],
                [25.0, 6.0, 21.0, 0.0],
                [1.0, 63.0, 49.0, 38.0],
                [48.0, 9.0, 55.0, 18.0],
            ]
        )
        shard_spec = [Shard(1)]
        sharded_dtensor = distribute_tensor(global_tensor, mesh, shard_spec)
        with op_strategy_context(torch.ops.aten.sort.default, replicate_op_strategy):
            # intentionally do not supply `schema_info=RuntimeSchemaInfo(1)`
            torch.sort(sharded_dtensor, dim=0)  # sort each column
            out1, _ = torch.sort(sharded_dtensor, dim=1)  # sort each row
        with op_strategy_context(torch.ops.aten.sort.default, replicate_op_strategy):
            out2, _ = torch.sort(sharded_dtensor, dim=1)
        self.assertEqual(out1.full_tensor(), out2.full_tensor())


class TestStrategyOperation(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @with_comms
    def test_cache_clean(self):
        mesh = self.build_device_mesh()
        test_op = torch.ops.mylib.numpy_sin
        x = torch.randn(2, device=self.device_type)
        y = torch.randn(2, device=self.device_type)
        x_dt = distribute_tensor(x, mesh, [Shard(0)])
        y_dt = distribute_tensor(y, mesh, [Shard(0)])
        with op_strategy_context(test_op.default, replicate_op_strategy):
            self._test_op_on_dtensor(test_op, x_dt, y_dt)
        with self.assertRaisesRegex(
            NotImplementedError,
            f"Operator {test_op.default} does not have a sharding strategy registered",
        ):
            self._test_op_on_dtensor(test_op, x_dt, y_dt)


DistTensorReplicateStrategyRegistrationTestWithLocalTensor = (
    create_local_tensor_test_class(
        DistTensorReplicateStrategyRegistrationTest,
        base_class=LocalDTensorContinuousTestBase,
    )
)

TestStrategyHashingWithLocalTensor = create_local_tensor_test_class(
    TestStrategyHashing,
)


class TestOpSchemaMetaProperties(TestCase):
    def setUp(self):
        super().setUp()
        self.world_size = 8
        store = FakeStore()
        torch.distributed.init_process_group(
            backend="fake", rank=0, world_size=self.world_size, store=store
        )

    def tearDown(self):
        super().tearDown()
        torch.distributed.destroy_process_group()

    def test_args_meta_mixed_opstrategy_and_tuplestrategy(self):
        """Test args_meta with both OpStrategy and TupleStrategy"""
        # Create a simple mesh
        mesh = DeviceMesh("cpu", torch.arange(4))

        # Create tensor metadata
        tensor_meta1 = TensorMeta(
            shape=torch.Size([10, 20]),
            stride=(20, 1),
            dtype=torch.float32,
        )
        tensor_meta2 = TensorMeta(
            shape=torch.Size([5, 10]),
            stride=(10, 1),
            dtype=torch.float32,
        )
        tensor_meta3 = TensorMeta(
            shape=torch.Size([5, 10]),
            stride=(10, 1),
            dtype=torch.float32,
        )
        tensor_meta4 = TensorMeta(
            shape=torch.Size([20, 30]),
            stride=(30, 1),
            dtype=torch.float32,
        )

        # Create OpStrategies
        op_strategy1 = OpStrategy(
            [OpSpec(DTensorSpec(mesh, (Shard(0),), tensor_meta1))]
        )
        op_strategy2 = OpStrategy(
            [OpSpec(DTensorSpec(mesh, (Shard(1),), tensor_meta2))]
        )
        op_strategy3 = OpStrategy(
            [OpSpec(DTensorSpec(mesh, (Replicate(),), tensor_meta3))]
        )
        op_strategy4 = OpStrategy(
            [OpSpec(DTensorSpec(mesh, (Shard(1),), tensor_meta4))]
        )

        # Create TupleStrategy
        tuple_strategy = TupleStrategy([op_strategy2, op_strategy3])

        # Create OpSchema: (OpStrategy, TupleStrategy, OpStrategy)
        op_schema = OpSchema(
            torch.ops.aten.add.Tensor,
            args_schema=(op_strategy1, tuple_strategy, op_strategy4),
            kwargs_schema={},
        )

        # Test args_meta
        args_meta = op_schema.args_meta
        self.assertEqual(len(args_meta), 3)
        # First arg should be TensorMeta
        self.assertIsInstance(args_meta[0], TensorMeta)
        self.assertEqual(args_meta[0].shape, torch.Size([10, 20]))
        # Second arg should be tuple of TensorMeta
        self.assertIsInstance(args_meta[1], tuple)
        self.assertEqual(len(args_meta[1]), 2)
        self.assertIsInstance(args_meta[1][0], TensorMeta)
        self.assertIsInstance(args_meta[1][1], TensorMeta)
        self.assertEqual(args_meta[1][0].shape, torch.Size([5, 10]))
        self.assertEqual(args_meta[1][1].shape, torch.Size([5, 10]))
        # Third arg should be TensorMeta
        self.assertIsInstance(args_meta[2], TensorMeta)
        self.assertEqual(args_meta[2].shape, torch.Size([20, 30]))

    def test_kwargs_meta_mixed(self):
        """Test kwargs_meta with mixed types"""
        # Create a simple mesh
        mesh = DeviceMesh("cpu", torch.arange(4))

        # Create tensor metadata
        tensor_meta1 = TensorMeta(
            shape=torch.Size([10, 20]),
            stride=(20, 1),
            dtype=torch.float32,
        )
        tensor_meta2 = TensorMeta(
            shape=torch.Size([5, 10]),
            stride=(10, 1),
            dtype=torch.float32,
        )
        tensor_meta3 = TensorMeta(
            shape=torch.Size([5, 10]),
            stride=(10, 1),
            dtype=torch.float32,
        )

        # Create OpStrategies
        op_strategy1 = OpStrategy(
            [OpSpec(DTensorSpec(mesh, (Shard(0),), tensor_meta1))]
        )
        op_strategy2 = OpStrategy(
            [OpSpec(DTensorSpec(mesh, (Shard(1),), tensor_meta2))]
        )
        op_strategy3 = OpStrategy(
            [OpSpec(DTensorSpec(mesh, (Replicate(),), tensor_meta3))]
        )

        # Create TupleStrategy
        tuple_strategy = TupleStrategy([op_strategy2, op_strategy3])

        # Create OpSchema with mixed kwargs
        op_schema = OpSchema(
            torch.ops.aten.add.Tensor,
            args_schema=(),
            kwargs_schema={
                "input": op_strategy1,
                "tensors": tuple_strategy,
                "dim": 0,
                "alpha": 1.0,
            },
        )

        # Test kwargs_meta
        kwargs_meta = op_schema.kwargs_meta
        self.assertEqual(len(kwargs_meta), 4)
        self.assertIsInstance(kwargs_meta["input"], TensorMeta)
        self.assertIsInstance(kwargs_meta["tensors"], tuple)
        self.assertEqual(len(kwargs_meta["tensors"]), 2)
        self.assertEqual(kwargs_meta["dim"], 0)
        self.assertEqual(kwargs_meta["alpha"], 1.0)

    def test_max_min_dim_single_dim_strategy(self):
        """max.dim/min.dim only allow sharding on non-reduction dims."""
        from torch.distributed.tensor._ops._math_ops import (
            max_min_dim_single_dim_strategy,
        )

        input_meta = TensorMeta(
            shape=torch.Size([8, 4]), stride=(4, 1), dtype=torch.float32
        )
        # reduce along dim=1: only dim 0 should be shardable
        strategies = max_min_dim_single_dim_strategy(
            torch.ops.aten.max.dim, (input_meta, 1), {}
        )
        # Should have exactly 1 strategy: shard on dim 0
        self.assertEqual(len(strategies), 1)
        values_plc, indices_plc, input_plc = strategies[0]
        self.assertEqual(values_plc.dim, 0)
        self.assertEqual(indices_plc.dim, 0)
        self.assertEqual(input_plc.dim, 0)

        # reduce along dim=0: only dim 1 should be shardable,
        # output dim maps to 0 (since reduction collapses dim 0)
        strategies = max_min_dim_single_dim_strategy(
            torch.ops.aten.min.dim, (input_meta, 0), {}
        )
        self.assertEqual(len(strategies), 1)
        values_plc, indices_plc, input_plc = strategies[0]
        self.assertEqual(values_plc.dim, 0)
        self.assertEqual(indices_plc.dim, 0)
        self.assertEqual(input_plc.dim, 1)

    def test_reduction_strategy_ops_are_unary_reductions(self):
        # The reduction strategies read args_schema[1] as dims, so every op in these
        # lists must take exactly one input tensor and must not also be registered
        # as a pointwise op (registration order would pick the winner).
        from torch.distributed.tensor._ops._math_ops import (
            LINEAR_REDUCTION_OP_MAP,
            MEAN_REDUCTION_OPS,
        )

        def num_input_tensors(op):
            return sum(
                not a.is_out and isinstance(a.type, torch.TensorType)
                for a in op._schema.arguments
            )

        bad = [
            str(op)
            for op in [*LINEAR_REDUCTION_OP_MAP, *MEAN_REDUCTION_OPS]
            if num_input_tensors(op) != 1 or torch.Tag.pointwise in op.tags
        ]
        self.assertFalse(
            bad, f"reduction strategy on non-unary or pointwise ops: {bad}"
        )

    def test_foreach_max_single_dim_strategy(self):
        from torch.distributed.tensor._ops._math_ops import (
            linear_reduction_single_dim_strategy,
        )

        input_meta = TensorMeta(
            shape=torch.Size([8, 4]), stride=(4, 1), dtype=torch.float32
        )

        strategies = linear_reduction_single_dim_strategy(
            torch.ops.aten._foreach_max.default, (input_meta,), {}
        )

        # No P(max) -> P(max) pass-through: NCCL's all_reduce MAX ignores NaN,
        # so a NaN in one rank's local values would hide its other values.
        self.assertEqual(len(strategies), 2)
        self.assertEqual(strategies[0][0], Partial("max"))
        self.assertEqual(strategies[0][1].dim, 0)
        self.assertEqual(strategies[1][0], Partial("max"))
        self.assertEqual(strategies[1][1].dim, 1)

    def test_empty_dim_single_dim_strategy(self):
        from torch.distributed.tensor._ops._math_ops import (
            bool_reduction_single_dim_strategy,
            linear_reduction_single_dim_strategy,
            std_var_single_dim_strategy,
        )
        from torch.distributed.tensor._ops.single_dim_strategy import (
            _ShardingPlaceholder,
        )

        def normalize(strategies):
            return [
                [p.dim if isinstance(p, _ShardingPlaceholder) else p for p in s]
                for s in strategies
            ]

        meta = TensorMeta(shape=torch.Size([8, 4]), stride=(4, 1), dtype=torch.float32)
        bool_meta = TensorMeta(
            shape=torch.Size([8, 4]), stride=(4, 1), dtype=torch.bool
        )
        # ATen and prims.sum/var read dim=[] as every dim; any/all keep every dim.
        cases = [
            (
                linear_reduction_single_dim_strategy,
                torch.ops.aten.sum.dim_IntList,
                (meta, []),
                [[Partial("sum"), 0], [Partial("sum"), 1], [Partial("sum")] * 2],
            ),
            (
                linear_reduction_single_dim_strategy,
                torch.ops.prims.sum.default,
                (meta, []),
                [[Partial("sum"), 0], [Partial("sum"), 1], [Partial("sum")] * 2],
            ),
            (
                linear_reduction_single_dim_strategy,
                torch.ops.prims.prod.default,
                (meta, []),
                [[0, 0], [1, 1], [Partial("product")] * 2],
            ),
            (
                std_var_single_dim_strategy,
                torch.ops.aten.var.correction,
                (meta, []),
                [],
            ),
            (
                std_var_single_dim_strategy,
                torch.ops.prims.var.default,
                (meta, [], 1.0),
                [],
            ),
            (
                bool_reduction_single_dim_strategy,
                torch.ops.aten.any.dims,
                (bool_meta, []),
                [[0, 0], [1, 1]],
            ),
        ]
        for strategy_fn, op, args, expected in cases:
            self.assertEqual(
                normalize(strategy_fn(op, args, {})), expected, msg=str(op)
            )

    def test_var_mean_single_dim_strategy(self):
        from torch.distributed.tensor._ops._math_ops import std_var_single_dim_strategy

        input_meta = TensorMeta(
            shape=torch.Size([8, 4]), stride=(4, 1), dtype=torch.float32
        )
        output_meta = TensorMeta(
            shape=torch.Size([8]), stride=(1,), dtype=torch.float32
        )

        strategies = std_var_single_dim_strategy(
            torch.ops.aten.var_mean.correction,
            (input_meta, [1]),
            {},
        )
        self.assertEqual(len(strategies), 1)
        self.assertEqual(len(strategies[0]), 3)
        var_out, mean_out, inp = strategies[0]
        self.assertEqual(var_out.dim, 0)
        self.assertEqual(mean_out.dim, 0)
        self.assertEqual(inp.dim, 0)

        strategies = std_var_single_dim_strategy(
            torch.ops.aten.var_mean.correction_out,
            (input_meta, [1]),
            {"out0": output_meta, "out1": output_meta},
        )
        self.assertEqual(len(strategies), 1)
        self.assertEqual(len(strategies[0]), 5)
        var_out, mean_out, inp, out0, out1 = strategies[0]
        self.assertEqual(var_out.dim, 0)
        self.assertEqual(mean_out.dim, 0)
        self.assertEqual(inp.dim, 0)
        self.assertEqual(out0.dim, 0)
        self.assertEqual(out1.dim, 0)

    def test_nll_loss_forward_single_dim_strategy(self):
        from torch.distributed.tensor._ops._math_ops import (
            nll_loss_forward_single_dim_strategy,
            Reduction,
        )
        from torch.distributed.tensor._ops.single_dim_strategy import (
            _ShardingPlaceholder,
        )

        input_meta = TensorMeta(
            shape=torch.Size([8, 16, 12]), stride=(192, 12, 1), dtype=torch.float32
        )
        target_meta = TensorMeta(
            shape=torch.Size([8, 12]), stride=(12, 1), dtype=torch.int64
        )
        weight_meta = TensorMeta(
            shape=torch.Size([16]), stride=(1,), dtype=torch.float32
        )

        strategies = nll_loss_forward_single_dim_strategy(
            torch.ops.aten.nll_loss2d_forward.default,
            (input_meta, target_meta, weight_meta, Reduction.NONE.value, -100),
            {},
        )
        self.assertEqual(len(strategies), 2)
        self.assertEqual(len(strategies[0]), 5)
        out, total_weight, inp, target, weight = strategies[0]
        self.assertIsInstance(out, _ShardingPlaceholder)
        self.assertEqual(out.dim, 0)
        self.assertIsInstance(total_weight, Replicate)
        self.assertEqual(inp.dim, 0)
        self.assertEqual(target.dim, 0)
        self.assertIsInstance(weight, Replicate)

        out, total_weight, inp, target, weight = strategies[1]
        self.assertEqual(out.dim, 1)
        self.assertIsInstance(total_weight, Replicate)
        self.assertEqual(inp.dim, 2)
        self.assertEqual(target.dim, 1)
        self.assertIsInstance(weight, Replicate)

        strategies = nll_loss_forward_single_dim_strategy(
            torch.ops.aten.nll_loss2d_forward.default,
            (input_meta, target_meta, None, Reduction.SUM.value, -100),
            {},
        )
        self.assertEqual(len(strategies), 2)
        self.assertEqual(len(strategies[0]), 4)
        out, total_weight, inp, target = strategies[0]
        self.assertEqual(out, Partial("sum"))
        self.assertEqual(total_weight, Partial("sum"))
        self.assertEqual(inp.dim, 0)
        self.assertEqual(target.dim, 0)

        strategies = nll_loss_forward_single_dim_strategy(
            torch.ops.aten.nll_loss2d_forward.default,
            (input_meta, target_meta, None, Reduction.MEAN.value, -100),
            {},
        )
        self.assertEqual(strategies, [])

    def test_nll_loss_backward_single_dim_strategy(self):
        from torch.distributed.tensor._ops._math_ops import (
            nll_loss_backward_single_dim_strategy,
            Reduction,
        )
        from torch.distributed.tensor._ops.single_dim_strategy import (
            _ShardingPlaceholder,
        )

        grad_out_none_meta = TensorMeta(
            shape=torch.Size([8, 12]), stride=(12, 1), dtype=torch.float32
        )
        grad_out_scalar_meta = TensorMeta(
            shape=torch.Size([]), stride=(), dtype=torch.float32
        )
        input_meta = TensorMeta(
            shape=torch.Size([8, 16, 12]), stride=(192, 12, 1), dtype=torch.float32
        )
        target_meta = TensorMeta(
            shape=torch.Size([8, 12]), stride=(12, 1), dtype=torch.int64
        )
        weight_meta = TensorMeta(
            shape=torch.Size([16]), stride=(1,), dtype=torch.float32
        )
        total_weight_meta = TensorMeta(
            shape=torch.Size([]), stride=(), dtype=torch.float32
        )

        strategies = nll_loss_backward_single_dim_strategy(
            torch.ops.aten.nll_loss2d_backward.default,
            (
                grad_out_none_meta,
                input_meta,
                target_meta,
                weight_meta,
                Reduction.NONE.value,
                -100,
                total_weight_meta,
            ),
            {},
        )
        self.assertEqual(len(strategies), 3)
        self.assertEqual(len(strategies[0]), 6)
        out, grad_out, inp, target, weight, total_weight = strategies[0]
        self.assertIsInstance(out, _ShardingPlaceholder)
        self.assertEqual(out.dim, 0)
        self.assertEqual(grad_out.dim, 0)
        self.assertEqual(inp.dim, 0)
        self.assertEqual(target.dim, 0)
        self.assertIsInstance(weight, Replicate)
        self.assertIsInstance(total_weight, Replicate)

        out, grad_out, inp, target, weight, total_weight = strategies[1]
        self.assertEqual(out.dim, 2)
        self.assertEqual(grad_out.dim, 1)
        self.assertEqual(inp.dim, 2)
        self.assertEqual(target.dim, 1)
        self.assertIsInstance(weight, Replicate)
        self.assertIsInstance(total_weight, Replicate)

        strategies = nll_loss_backward_single_dim_strategy(
            torch.ops.aten.nll_loss2d_backward.default,
            (
                grad_out_scalar_meta,
                input_meta,
                target_meta,
                None,
                Reduction.SUM.value,
                -100,
                total_weight_meta,
            ),
            {},
        )
        self.assertEqual(len(strategies), 5)
        self.assertEqual(len(strategies[0]), 5)
        out, grad_out, inp, target, total_weight = strategies[0]
        self.assertEqual(out.dim, 0)
        self.assertIsInstance(grad_out, Replicate)
        self.assertEqual(inp.dim, 0)
        self.assertEqual(target.dim, 0)
        self.assertIsInstance(total_weight, Replicate)

        out, grad_out, inp, target, total_weight = strategies[1]
        self.assertEqual(out.dim, 0)
        self.assertIsInstance(grad_out, Replicate)
        self.assertEqual(inp.dim, 0)
        self.assertEqual(target.dim, 0)
        self.assertEqual(total_weight, Partial("sum"))

    def test_layer_norm_fwd_single_dim_strategy(self):
        """layer_norm produces sharding rules for each outer dim."""
        from torch.distributed.tensor._ops._math_ops import (
            layer_norm_single_dim_strategy,
        )

        input_meta = TensorMeta(
            shape=torch.Size([4, 8]), stride=(8, 1), dtype=torch.float32
        )
        weight_meta = TensorMeta(
            shape=torch.Size([8]), stride=(1,), dtype=torch.float32
        )
        bias_meta = TensorMeta(shape=torch.Size([8]), stride=(1,), dtype=torch.float32)

        # normalized_shape=[8] => axis=1, only dim 0 is shardable
        strategies = layer_norm_single_dim_strategy(
            torch.ops.aten.native_layer_norm.default,
            (input_meta, [8], weight_meta, bias_meta, 1e-5),
            {},
        )
        self.assertEqual(len(strategies), 1)
        # [out, mean, rstd, input, weight, bias]
        out, mean, rstd, inp, w, b = strategies[0]
        self.assertEqual(out.dim, 0)
        self.assertEqual(inp.dim, 0)
        self.assertIsInstance(w, Replicate)
        self.assertIsInstance(b, Replicate)

        # Without bias: 5 elements per rule
        strategies = layer_norm_single_dim_strategy(
            torch.ops.aten.native_layer_norm.default,
            (input_meta, [8], weight_meta, None, 1e-5),
            {},
        )
        self.assertEqual(len(strategies), 1)
        self.assertEqual(len(strategies[0]), 5)

        # normalized_shape=[4, 8] => axis=0, no shardable dims
        strategies = layer_norm_single_dim_strategy(
            torch.ops.aten.native_layer_norm.default,
            (input_meta, [4, 8], weight_meta, bias_meta, 1e-5),
            {},
        )
        self.assertEqual(len(strategies), 0)

    def test_rms_norm_fwd_single_dim_strategy(self):
        """rms_norm produces sharding rules for each outer dim."""
        from torch.distributed.tensor._ops._math_ops import rms_norm_single_dim_strategy

        input_meta = TensorMeta(
            shape=torch.Size([4, 8]), stride=(8, 1), dtype=torch.float32
        )
        weight_meta = TensorMeta(
            shape=torch.Size([8]), stride=(1,), dtype=torch.float32
        )

        strategies = rms_norm_single_dim_strategy(
            torch.ops.aten._fused_rms_norm.default,
            (input_meta, [8], weight_meta, 1e-5),
            {},
        )
        self.assertEqual(len(strategies), 1)
        # [out, rrms, input, weight]
        out, rrms, inp, w = strategies[0]
        self.assertEqual(out.dim, 0)
        self.assertEqual(rrms.dim, 0)
        self.assertEqual(inp.dim, 0)
        self.assertIsInstance(w, Replicate)

        # Without weight: 3 elements per rule
        strategies = rms_norm_single_dim_strategy(
            torch.ops.aten._fused_rms_norm.default,
            (input_meta, [8], None, 1e-5),
            {},
        )
        self.assertEqual(len(strategies), 1)
        self.assertEqual(len(strategies[0]), 3)

    def test_layer_norm_bwd_single_dim_strategy(self):
        """layer_norm backward produces correct output/input placements."""
        from torch.distributed.tensor._ops._math_ops import (
            layer_norm_bwd_single_dim_strategy,
        )

        input_meta = TensorMeta(
            shape=torch.Size([4, 8]), stride=(8, 1), dtype=torch.float32
        )
        stat_meta = TensorMeta(shape=torch.Size([4]), stride=(1,), dtype=torch.float32)
        weight_meta = TensorMeta(
            shape=torch.Size([8]), stride=(1,), dtype=torch.float32
        )

        # With weight and bias
        strategies = layer_norm_bwd_single_dim_strategy(
            torch.ops.aten.native_layer_norm_backward.default,
            (
                input_meta,
                input_meta,
                [8],
                stat_meta,
                stat_meta,
                weight_meta,
                weight_meta,
                [True, True, True],
            ),
            {},
        )
        self.assertEqual(len(strategies), 1)
        rule = strategies[0]
        # outputs: [d_input, d_weight, d_bias] + inputs: [grad_out, input, mean, rstd, weight, bias]
        self.assertEqual(len(rule), 9)
        d_input, d_weight, d_bias = rule[0], rule[1], rule[2]
        self.assertEqual(d_input.dim, 0)  # sharded
        self.assertIsInstance(d_weight, Partial)  # reduced
        self.assertIsInstance(d_bias, Partial)  # reduced

        # Without weight/bias: d_weight=None, d_bias=None
        strategies = layer_norm_bwd_single_dim_strategy(
            torch.ops.aten.native_layer_norm_backward.default,
            (
                input_meta,
                input_meta,
                [8],
                stat_meta,
                stat_meta,
                None,
                None,
                [True, False, False],
            ),
            {},
        )
        self.assertEqual(len(strategies), 1)
        rule = strategies[0]
        # outputs: [d_input, None, None] + inputs: [grad_out, input, mean, rstd]
        self.assertEqual(len(rule), 7)
        self.assertIsNone(rule[1])  # d_weight
        self.assertIsNone(rule[2])  # d_bias

        # With weight/bias inputs but masked-off weight/bias outputs
        strategies = layer_norm_bwd_single_dim_strategy(
            torch.ops.aten.native_layer_norm_backward.default,
            (
                input_meta,
                input_meta,
                [8],
                stat_meta,
                stat_meta,
                weight_meta,
                weight_meta,
                [True, False, False],
            ),
            {},
        )
        self.assertEqual(len(strategies), 1)
        rule = strategies[0]
        self.assertEqual(len(rule), 9)
        self.assertEqual(rule[0].dim, 0)  # d_input sharded
        self.assertIsNone(rule[1])  # d_weight masked off
        self.assertIsNone(rule[2])  # d_bias masked off
        self.assertIsInstance(rule[7], Replicate)  # weight input still present
        self.assertIsInstance(rule[8], Replicate)  # bias input still present

        # d_input can also be masked independently of d_weight/d_bias
        strategies = layer_norm_bwd_single_dim_strategy(
            torch.ops.aten.native_layer_norm_backward.default,
            (
                input_meta,
                input_meta,
                [8],
                stat_meta,
                stat_meta,
                weight_meta,
                weight_meta,
                [False, True, False],
            ),
            {},
        )
        rule = strategies[0]
        self.assertIsNone(rule[0])  # d_input masked off
        self.assertIsInstance(rule[1], Partial)  # d_weight reduced
        self.assertIsNone(rule[2])  # d_bias masked off

    def test_rms_norm_bwd_single_dim_strategy(self):
        """rms_norm backward produces correct output/input placements."""
        from torch.distributed.tensor._ops._math_ops import (
            rms_norm_bwd_single_dim_strategy,
        )

        input_meta = TensorMeta(
            shape=torch.Size([4, 8]), stride=(8, 1), dtype=torch.float32
        )
        stat_meta = TensorMeta(shape=torch.Size([4]), stride=(1,), dtype=torch.float32)
        weight_meta = TensorMeta(
            shape=torch.Size([8]), stride=(1,), dtype=torch.float32
        )

        # With weight
        strategies = rms_norm_bwd_single_dim_strategy(
            torch.ops.aten._fused_rms_norm_backward.default,
            (
                input_meta,  # grad_out
                input_meta,  # input
                [8],  # normalized_shape
                stat_meta,  # rstd
                weight_meta,  # weight
                [True, True],  # output_mask
            ),
            {},
        )
        self.assertEqual(len(strategies), 1)
        rule = strategies[0]
        # outputs: [d_input, d_weight] + inputs: [grad_out, input, rstd, weight]
        self.assertEqual(len(rule), 6)
        self.assertEqual(rule[0].dim, 0)  # d_input sharded
        self.assertIsInstance(rule[1], Partial)  # d_weight reduced
        self.assertIsInstance(rule[5], Replicate)  # weight replicated

        # Without weight: d_weight=None
        strategies = rms_norm_bwd_single_dim_strategy(
            torch.ops.aten._fused_rms_norm_backward.default,
            (input_meta, input_meta, [8], stat_meta, None, [True, False]),
            {},
        )
        self.assertEqual(len(strategies), 1)
        rule = strategies[0]
        # outputs: [d_input, None] + inputs: [grad_out, input, rstd]
        self.assertEqual(len(rule), 5)
        self.assertIsNone(rule[1])  # d_weight

        # With weight input but masked-off d_weight output
        strategies = rms_norm_bwd_single_dim_strategy(
            torch.ops.aten._fused_rms_norm_backward.default,
            (
                input_meta,  # grad_out
                input_meta,  # input
                [8],  # normalized_shape
                stat_meta,  # rstd
                weight_meta,  # weight
                [True, False],  # output_mask
            ),
            {},
        )
        self.assertEqual(len(strategies), 1)
        rule = strategies[0]
        self.assertEqual(len(rule), 6)
        self.assertEqual(rule[0].dim, 0)  # d_input sharded
        self.assertIsNone(rule[1])  # d_weight masked off
        self.assertIsInstance(rule[5], Replicate)  # weight input still present

        # d_input can be masked independently of d_weight
        strategies = rms_norm_bwd_single_dim_strategy(
            torch.ops.aten._fused_rms_norm_backward.default,
            (
                input_meta,
                input_meta,
                [8],
                stat_meta,
                weight_meta,
                [False, True],
            ),
            {},
        )
        rule = strategies[0]
        self.assertIsNone(rule[0])  # d_input masked off
        self.assertIsInstance(rule[1], Partial)  # d_weight reduced

    def test_grid_sampler_bwd_single_dim_strategy(self):
        """grid_sampler backward respects the native output_mask contract."""
        from torch.distributed.tensor._ops._math_ops import (
            grid_sampler_backward_strategy,
        )

        grad_output_meta = TensorMeta(
            shape=torch.Size([2, 3, 4, 4]), stride=(48, 16, 4, 1), dtype=torch.float32
        )
        input_meta = TensorMeta(
            shape=torch.Size([2, 3, 8, 8]), stride=(192, 64, 8, 1), dtype=torch.float32
        )
        grid_meta = TensorMeta(
            shape=torch.Size([2, 4, 4, 2]), stride=(32, 8, 2, 1), dtype=torch.float32
        )

        strategies = grid_sampler_backward_strategy(
            torch.ops.aten.grid_sampler_2d_backward.default,
            (grad_output_meta, input_meta, grid_meta, 0, 0, False, [True, False]),
            {},
        )
        self.assertEqual(len(strategies), 1)
        rule = strategies[0]
        self.assertEqual(len(rule), 5)
        self.assertEqual(rule[0].dim, 0)  # grad_input sharded
        self.assertEqual(rule[1].dim, 0)  # grad_grid is always computed
        self.assertEqual(rule[2].dim, 0)  # grad_output sharded
        self.assertEqual(rule[3].dim, 0)  # input sharded
        self.assertEqual(rule[4].dim, 0)  # grid sharded

        strategies = grid_sampler_backward_strategy(
            torch.ops.aten.grid_sampler_2d_backward.default,
            (grad_output_meta, input_meta, grid_meta, 0, 0, False, [False, True]),
            {},
        )
        rule = strategies[0]
        self.assertIsNone(rule[0])  # grad_input masked off
        self.assertEqual(rule[1].dim, 0)  # grad_grid sharded

        strategies = grid_sampler_backward_strategy(
            torch.ops.aten.grid_sampler_2d_backward.default,
            (grad_output_meta, input_meta, grid_meta, 0, 0, False, [False, False]),
            {},
        )
        rule = strategies[0]
        self.assertIsNone(rule[0])  # grad_input masked off
        self.assertEqual(rule[1].dim, 0)  # grad_grid ignores output_mask[1]

    def test_batch_norm_bwd_single_dim_strategy(self):
        """batch_norm backward respects output_mask."""
        from torch.distributed.tensor._ops._math_ops import batch_norm_backward_strategy

        input_meta = TensorMeta(
            shape=torch.Size([4, 8, 16, 16]),
            stride=(2048, 256, 16, 1),
            dtype=torch.float32,
        )
        channel_meta = TensorMeta(
            shape=torch.Size([8]), stride=(1,), dtype=torch.float32
        )

        strategies = batch_norm_backward_strategy(
            torch.ops.aten.native_batch_norm_backward.default,
            (
                input_meta,  # grad_out
                input_meta,  # input
                channel_meta,  # weight
                channel_meta,  # running_mean
                channel_meta,  # running_var
                channel_meta,  # save_mean
                channel_meta,  # save_invstd
                True,  # train
                1e-5,  # eps
                [True, False, True],  # output_mask
            ),
            {},
        )
        self.assertEqual(len(strategies), 1)
        rule = strategies[0]
        self.assertEqual(len(rule), 10)
        self.assertEqual(rule[0].dim, 1)  # grad_input sharded on channel
        self.assertIsNone(rule[1])  # grad_weight masked off
        self.assertEqual(rule[2].dim, 0)  # grad_bias sharded
        self.assertEqual(rule[3].dim, 1)  # grad_out sharded on channel
        self.assertEqual(rule[4].dim, 1)  # input sharded on channel

        strategies = batch_norm_backward_strategy(
            torch.ops.aten.native_batch_norm_backward.default,
            (
                input_meta,
                input_meta,
                channel_meta,
                channel_meta,
                channel_meta,
                channel_meta,
                channel_meta,
                True,
                1e-5,
                [False, True, False],
            ),
            {},
        )
        rule = strategies[0]
        self.assertIsNone(rule[0])  # grad_input masked off
        self.assertEqual(rule[1].dim, 0)  # grad_weight sharded
        self.assertIsNone(rule[2])  # grad_bias masked off

    def test_constant_pad_nd_allows_shard_on_non_padded_dim(self):
        """constant_pad_nd should allow sharding on non-padded dims."""
        from torch.distributed.tensor._ops._matrix_ops import (
            constant_pad_nd_single_dim_strategy,
        )

        input_meta = TensorMeta(
            shape=torch.Size([8, 4]), stride=(4, 1), dtype=torch.float32
        )
        # Pad only dim 1: [1, 1] means pad last dim by 1 on each side
        strategies = constant_pad_nd_single_dim_strategy(
            torch.ops.aten.constant_pad_nd.default,
            (input_meta, [1, 1], 0.0),
            {},
        )
        # Should include a strategy that shards on dim 0
        shard_dims = {s[0].dim for s in strategies if hasattr(s[0], "dim")}
        self.assertIn(0, shard_dims)

    def test_constant_pad_nd_bans_shard_on_padded_dim(self):
        """constant_pad_nd should ban sharding on padded dims."""
        from torch.distributed.tensor._ops._matrix_ops import (
            constant_pad_nd_single_dim_strategy,
        )

        input_meta = TensorMeta(
            shape=torch.Size([8, 4]), stride=(4, 1), dtype=torch.float32
        )
        # Pad only dim 1
        strategies = constant_pad_nd_single_dim_strategy(
            torch.ops.aten.constant_pad_nd.default,
            (input_meta, [1, 1], 0.0),
            {},
        )
        shard_dims = {s[0].dim for s in strategies if hasattr(s[0], "dim")}
        self.assertNotIn(1, shard_dims, "Should not shard on padded dim")

    def test_fft_single_dim_strategy_partials(self):
        """The DFT is linear, so only Partial("sum"/"avg") pass through FFTs.

        roll and flip, which share the same helpers, only move elements and
        keep all four reductions.
        """
        from torch.distributed.tensor._ops._tensor_ops import (
            fft_single_dim_strategy,
            flip_single_dim_strategy,
            roll_single_dim_strategy,
        )

        aten = torch.ops.aten
        shape, stride = torch.Size([8, 4]), (4, 1)
        real = TensorMeta(shape, stride, torch.float32)
        cplx = TensorMeta(shape, stride, torch.complex64)

        def partial_rows(strategies):
            return {tuple(s) for s in strategies if isinstance(s[0], Partial)}

        linear = {(Partial(r), Partial(r)) for r in ("sum", "avg")}
        for op, args in [
            (aten._fft_r2c.default, (real, [1], 0, True)),
            (aten._fft_c2c.default, (cplx, [1], 0, True)),
            (aten._fft_c2r.default, (cplx, [1], 0, 6)),
        ]:
            strategies = fft_single_dim_strategy(op, args, {})
            self.assertEqual(partial_rows(strategies), linear)

        every = {(Partial(r), Partial(r)) for r in ("sum", "avg", "max", "min")}
        roll = roll_single_dim_strategy(aten.roll.default, (real, [1], [1]), {})
        flip = flip_single_dim_strategy(aten.flip.default, (real, [1]), {})
        self.assertEqual(partial_rows(roll), every)
        self.assertEqual(partial_rows(flip), every)


class TestOpSpecMesh(TestCase):
    """Tests for OpSpec.mesh property handling of None specs."""

    def setUp(self):
        super().setUp()
        store = FakeStore()
        torch.distributed.init_process_group(
            backend="fake", rank=0, world_size=4, store=store
        )

    def tearDown(self):
        super().tearDown()
        torch.distributed.destroy_process_group()

    def _make_spec(self, placements):
        mesh = DeviceMesh("cpu", torch.arange(4))
        tm = TensorMeta(
            shape=torch.Size([8, 16]),
            stride=(16, 1),
            dtype=torch.float32,
        )
        return DTensorSpec(mesh, placements, tm)

    def test_mesh_from_single_output_spec(self):
        spec = self._make_spec((Replicate(),))
        op_spec = OpSpec(output_specs=spec, input_specs=(spec,))
        self.assertEqual(op_spec.mesh.shape, (4,))

    def test_mesh_from_tuple_output_specs(self):
        spec = self._make_spec((Shard(0),))
        op_spec = OpSpec(output_specs=(spec, spec), input_specs=(spec,))
        self.assertEqual(op_spec.mesh.shape, (4,))

    def test_mesh_from_tuple_output_specs_with_leading_none(self):
        """When the first output spec is None, mesh should come from the
        next non-None entry."""
        spec = self._make_spec((Replicate(),))
        op_spec = OpSpec(output_specs=(None, spec), input_specs=(spec,))
        self.assertEqual(op_spec.mesh.shape, (4,))

    def test_mesh_from_input_specs_when_output_is_none(self):
        """When output_specs is None, mesh should come from input_specs."""
        spec = self._make_spec((Shard(0),))
        op_spec = OpSpec(output_specs=None, input_specs=(spec,))
        self.assertEqual(op_spec.mesh.shape, (4,))

    def test_mesh_from_input_specs_with_leading_none(self):
        """When output_specs is None and input_specs has leading None entries,
        mesh should come from the first non-None input spec."""
        spec = self._make_spec((Replicate(),))
        op_spec = OpSpec(output_specs=None, input_specs=(None, spec))
        self.assertEqual(op_spec.mesh.shape, (4,))

    def test_mesh_from_input_specs_when_tuple_output_all_none(self):
        """When output_specs is a tuple of all None, mesh should fall through
        to input_specs — same behavior as output_specs=None."""
        spec = self._make_spec((Shard(0),))
        op_spec = OpSpec(output_specs=(None, None), input_specs=(spec,))
        self.assertEqual(op_spec.mesh.shape, (4,))

    def test_mesh_raises_when_all_specs_none(self):
        """When both output_specs and all input_specs are None, mesh should
        raise AssertionError."""
        op_spec = OpSpec(output_specs=None, input_specs=(None, None))
        with self.assertRaisesRegex(AssertionError, "Cannot determine mesh"):
            _ = op_spec.mesh

    def test_op_strategy_str_handles_all_specs_none(self):
        """Regression test for https://github.com/pytorch/pytorch/issues/182370."""
        op_strategy = OpStrategy([OpSpec(output_specs=None, input_specs=(None,))])

        self.assertEqual(str(op_strategy), "OpStrategy[(None) -> None]")


class TestExpandToFullMeshOpStrategy(TestCase):
    """Tests for expand_to_full_mesh_op_strategy function.

    These tests verify that tensor_meta is correctly assigned to input/output specs,
    especially when the placement list contains None entries (e.g., optional outputs
    like grad_bias in SDPA backward when attn_bias is not used).
    """

    def setUp(self):
        from torch.testing._internal.distributed.fake_pg import FakeStore

        super().setUp()
        self.world_size = 4
        self.fake_store = FakeStore()
        torch.distributed.init_process_group(
            backend="fake", rank=0, world_size=self.world_size, store=self.fake_store
        )

    def tearDown(self):
        super().tearDown()
        torch.distributed.destroy_process_group()

    def _create_op_strategy_with_tensor_meta(
        self, mesh: DeviceMesh, shape: tuple, dtype: torch.dtype
    ) -> OpStrategy:
        """Create an OpStrategy with tensor_meta for testing."""
        placements = tuple(Replicate() for _ in range(mesh.ndim))
        strides = []
        stride = 1
        for s in reversed(shape):
            strides.append(stride)
            stride *= s
        strides = tuple(reversed(strides))

        tensor_meta = TensorMeta(shape=torch.Size(shape), stride=strides, dtype=dtype)
        spec = DTensorSpec(mesh=mesh, placements=placements, tensor_meta=tensor_meta)
        op_spec = OpSpec(
            output_specs=spec, input_specs=(spec,), redistribute_cost=[[0.0]]
        )
        return OpStrategy([op_spec])

    def test_expand_strategy_with_none_in_outputs(self):
        """Test that None entries in outputs don't shift input tensor_meta assignment.

        This test simulates SDPA backward where grad_bias output is None when
        attn_bias is not used. The bug was that the None entry caused subsequent
        input specs to get wrong tensor_meta (shifted by one position).
        """
        from torch.distributed.tensor._ops.utils import expand_to_full_mesh_op_strategy

        mesh = DeviceMesh("cpu", torch.arange(self.world_size))

        # Simulate MLA-style attention with different dimensions for q/k vs v
        batch, heads, seq_len = 2, 8, 64
        d_qk = 192  # query/key head dimension
        d_v = 128  # value head dimension (different!)

        # Create input OpStrategy objects with distinct shapes
        grad_out_strategy = self._create_op_strategy_with_tensor_meta(
            mesh, (batch, heads, seq_len, d_v), torch.float32
        )
        query_strategy = self._create_op_strategy_with_tensor_meta(
            mesh, (batch, heads, seq_len, d_qk), torch.float32
        )
        key_strategy = self._create_op_strategy_with_tensor_meta(
            mesh, (batch, heads, seq_len, d_qk), torch.float32
        )
        value_strategy = self._create_op_strategy_with_tensor_meta(
            mesh, (batch, heads, seq_len, d_v), torch.float32
        )

        # Build OpSchema (attn_bias is None at position 4)
        args_schema = (
            grad_out_strategy,
            query_strategy,
            key_strategy,
            value_strategy,
        )
        op_schema = OpSchema(
            torch.ops.aten.add.Tensor,  # dummy op for testing
            args_schema,
            {},
            RuntimeSchemaInfo(needs_pytree=False),
        )

        # Placement list with None at position 3 (simulating grad_bias = None)
        # Structure: [out0, out1, out2, None, in0, in1, in2, in3]
        single_mesh_dim_strategies = [
            [
                Replicate(),  # output 0
                Replicate(),  # output 1
                Replicate(),  # output 2
                None,  # output 3 (None, like grad_bias when attn_bias is None)
                Replicate(),  # input 0: grad_out
                Replicate(),  # input 1: query
                Replicate(),  # input 2: key
                Replicate(),  # input 3: value
            ]
        ]

        result = expand_to_full_mesh_op_strategy(
            mesh,
            op_schema,
            single_mesh_dim_strategies,
            input_index=4,  # 4 outputs (including the None)
        )

        # Verify the input specs have correct tensor_meta
        strategy = result.strategies[0]
        input_specs = strategy.input_specs

        self.assertEqual(len(input_specs), 4)

        # Check that each input got the correct tensor_meta shape
        # Before the fix, these would be shifted by one position
        self.assertEqual(input_specs[0].tensor_meta.shape[-1], d_v)  # grad_out
        self.assertEqual(input_specs[1].tensor_meta.shape[-1], d_qk)  # query
        self.assertEqual(input_specs[2].tensor_meta.shape[-1], d_qk)  # key
        self.assertEqual(input_specs[3].tensor_meta.shape[-1], d_v)  # value

    def test_expand_strategy_without_none_in_outputs(self):
        """Test that expand_to_full_mesh_op_strategy works correctly without None entries."""
        from torch.distributed.tensor._ops.utils import expand_to_full_mesh_op_strategy

        mesh = DeviceMesh("cpu", torch.arange(self.world_size))

        # Create input OpStrategy objects
        input1_strategy = self._create_op_strategy_with_tensor_meta(
            mesh, (10, 20), torch.float32
        )
        input2_strategy = self._create_op_strategy_with_tensor_meta(
            mesh, (10, 30), torch.float32
        )

        args_schema = (input1_strategy, input2_strategy)
        op_schema = OpSchema(
            torch.ops.aten.add.Tensor,
            args_schema,
            {},
            RuntimeSchemaInfo(needs_pytree=False),
        )

        # Placement list without any None entries
        single_mesh_dim_strategies = [
            [
                Replicate(),  # output
                Replicate(),  # input 0
                Replicate(),  # input 1
            ]
        ]

        result = expand_to_full_mesh_op_strategy(
            mesh,
            op_schema,
            single_mesh_dim_strategies,
            input_index=1,
        )

        strategy = result.strategies[0]
        input_specs = strategy.input_specs

        self.assertEqual(len(input_specs), 2)
        self.assertEqual(input_specs[0].tensor_meta.shape, torch.Size([10, 20]))
        self.assertEqual(input_specs[1].tensor_meta.shape, torch.Size([10, 30]))

    def test_expand_strategy_with_multiple_nones_in_outputs(self):
        """Test handling of multiple None entries in outputs."""
        from torch.distributed.tensor._ops.utils import expand_to_full_mesh_op_strategy

        mesh = DeviceMesh("cpu", torch.arange(self.world_size))

        input1_strategy = self._create_op_strategy_with_tensor_meta(
            mesh, (5, 10), torch.float32
        )
        input2_strategy = self._create_op_strategy_with_tensor_meta(
            mesh, (5, 20), torch.float32
        )

        args_schema = (input1_strategy, input2_strategy)
        op_schema = OpSchema(
            torch.ops.aten.add.Tensor,
            args_schema,
            {},
            RuntimeSchemaInfo(needs_pytree=False),
        )

        # Placement list with multiple None entries in outputs
        single_mesh_dim_strategies = [
            [
                Replicate(),  # output 0 (non-None)
                None,  # output 1 (None)
                Replicate(),  # output 2 (non-None)
                None,  # output 3 (None)
                Replicate(),  # input 0
                Replicate(),  # input 1
            ]
        ]

        result = expand_to_full_mesh_op_strategy(
            mesh,
            op_schema,
            single_mesh_dim_strategies,
            input_index=4,  # 4 outputs (2 None, 2 non-None)
        )

        strategy = result.strategies[0]
        input_specs = strategy.input_specs

        self.assertEqual(len(input_specs), 2)
        # Verify correct tensor_meta assignment despite multiple Nones
        self.assertEqual(input_specs[0].tensor_meta.shape, torch.Size([5, 10]))
        self.assertEqual(input_specs[1].tensor_meta.shape, torch.Size([5, 20]))


# Define a dummy op for testing unsupported DTensor ops
@torch.library.custom_op("testlib::unsupported_add", mutates_args=())
def unsupported_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A dummy op that has no DTensor sharding strategy registered."""
    return x + y


@unsupported_add.register_fake
def _unsupported_add_fake(x, y):
    return torch.empty_like(x)


# Define a dummy op similar to torch.cat that takes a list of tensors
@torch.library.custom_op("testlib::unsupported_cat", mutates_args=())
def unsupported_cat(tensors: list[torch.Tensor], dim: int = 0) -> torch.Tensor:
    """A dummy cat-like op that has no DTensor sharding strategy registered."""
    return torch.cat(tensors, dim=dim)


@unsupported_cat.register_fake
def _unsupported_cat_fake(tensors, dim=0):
    # Return a tensor with concatenated shape
    if len(tensors) == 0:
        raise ValueError("Expected at least one tensor")
    first = tensors[0]
    shape = list(first.shape)
    shape[dim] = sum(t.shape[dim] for t in tensors)
    return torch.empty(shape, dtype=first.dtype, device=first.device)


class TestUnsupportedDTensorOp(TestCase):
    def setUp(self):
        super().setUp()
        self.world_size = 4
        store = FakeStore()
        torch.distributed.init_process_group(
            backend="fake", rank=0, world_size=self.world_size, store=store
        )

    def tearDown(self):
        super().tearDown()
        torch.distributed.destroy_process_group()

    def test_unsupported_op_error(self):
        """Test that running an unsupported op on DTensor raises NotImplementedError with appropriate message."""
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))
        x = torch.randn(8, 16)
        y = torch.randn(8, 16)
        x_dt = distribute_tensor(x, mesh, [Shard(0)])
        y_dt = distribute_tensor(y, mesh, [Shard(0)])

        with self.assertRaisesRegex(
            NotImplementedError,
            r"Operator.*testlib\.unsupported_add.*does not have a sharding strategy registered",
        ):
            _ = torch.ops.testlib.unsupported_add(x_dt, y_dt)

        with self.assertRaisesRegex(
            NotImplementedError,
            r"Operator.*testlib\.unsupported_cat.*does not have a sharding strategy registered",
        ):
            _ = torch.ops.testlib.unsupported_cat([x_dt, y_dt], dim=0)


if __name__ == "__main__":
    run_tests()
