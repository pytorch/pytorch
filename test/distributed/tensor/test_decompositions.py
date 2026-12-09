# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import os
import subprocess
import sys
import textwrap
import unittest

import torch
import torch.distributed as dist
from torch._decomp import register_decomposition
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor
from torch.distributed.tensor._decompositions import DecompShardingStrategy
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._op_schema import OpSchema
from torch.distributed.tensor._ops._math_ops import _NormPartial
from torch.distributed.tensor.debug import _clear_sharding_prop_cache, CommDebugMode
from torch.distributed.tensor.placement_types import (
    _MaskPartial,
    _StridedShard,
    Partial,
    Replicate,
    Shard,
)
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorContinuousTestBase,
    NUM_DEVICES,
    with_comms,
)
from torch.testing._internal.distributed.fake_pg import FakeStore


class TestDecompSharding(TestCase):
    world_size = 4

    def setUp(self):
        super().setUp()
        fake_store = FakeStore()
        dist.init_process_group(
            "fake", store=fake_store, rank=0, world_size=self.world_size
        )

    def tearDown(self):
        super().tearDown()
        dist.destroy_process_group()

    def test_aminmax_decomp(self):
        """
        def decomp(x):
            amin = aten.amin.default(x)
            amax = aten.amax.default(x)
            return return_types_aminmax(amin, amax)
        """
        from torch.distributed.tensor import empty as d_empty

        # 1d mesh
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))

        x_local = torch.randn(16)
        x = DTensor.from_local(x_local, mesh, [Shard(0)], run_check=False)
        out = torch.aminmax(x)
        self.assertEqual(out.min.placements, (Partial("min"),))
        self.assertEqual(out.max.placements, (Partial("max"),))

        # 2d mesh
        mesh = DeviceMesh("cpu", torch.arange(self.world_size).reshape(-1, 2))

        x = d_empty(16, 16, device_mesh=mesh, placements=[Shard(1), Partial("min")])
        out = torch.aminmax(x)
        self.assertEqual(out.min.placements, (Partial("min"), Partial("min")))
        self.assertEqual(out.max.placements, (Partial("max"), Partial("max")))

    def test_custom_recursive_decomp(self):
        """
        op1 decomps -> op2, which decomps -> mm

        def op1(x, y):
            return op2(x, y) * 1.0

        def op2(x, y):
            return x @ y

        We also test that sharding prop caching kicks in for decompositions;
        1) calling op1 twice should cache hit
        2) since op1 runs op2's decomposition, calling op2 after should also cache hit
        """
        from torch.distributed.tensor import empty as d_empty
        from torch.distributed.tensor.debug import _get_python_sharding_prop_cache_info

        with torch.library._scoped_library("sharding_decomps", "FRAGMENT") as my_lib:
            my_lib.define("op1(Tensor x, Tensor y) -> Tensor")
            my_lib.define("op2(Tensor x, Tensor y) -> Tensor")

            @torch.library.impl(my_lib, "op1", "CPU")
            def op1_impl(x, y):
                return x @ y * 1.0

            @torch.library.impl(my_lib, "op2", "CPU")
            def op2_impl(x, y):
                return x @ y

            @register_decomposition(torch.ops.sharding_decomps.op1.default)
            def op1_decomp(x, y):
                return torch.ops.sharding_decomps.op2(x, y) * 1.0

            @register_decomposition(torch.ops.sharding_decomps.op2.default)
            def op2_decomp(x, y):
                return x @ y

            @torch.library.register_fake("sharding_decomps::op1")
            def op1_meta(x, y):
                return torch.empty_like(x) @ torch.empty_like(y)

            @torch.library.register_fake("sharding_decomps::op2")
            def op2_meta(x, y):
                return torch.empty_like(x) @ torch.empty_like(y)

            mesh = DeviceMesh("cpu", torch.arange(self.world_size).reshape(-1, 2))
            x = d_empty(16, 16, device_mesh=mesh, placements=[Shard(0), Shard(1)])
            y = d_empty(16, 16, device_mesh=mesh, placements=[Replicate(), Shard(0)])

            # op1 1st call
            out = torch.ops.sharding_decomps.op1(x, y)

            # expect matmul placements
            self.assertEqual(out.placements, (Shard(0), Partial("sum")))

            # starting cache size
            cache = _get_python_sharding_prop_cache_info()
            cache_size = cache.currsize

            # op1 2nd call
            torch.ops.sharding_decomps.op1(x, y)
            cache = _get_python_sharding_prop_cache_info()
            self.assertEqual(cache_size, cache.currsize)

            # op2 1st call, expect same placements + cache hit
            out = torch.ops.sharding_decomps.op2(x, y)
            self.assertEqual(out.placements, (Shard(0), Partial("sum")))
            cache = _get_python_sharding_prop_cache_info()
            self.assertEqual(cache_size, cache.currsize)

    def test_custom_decomp_ending_in_mean(self):
        """A decomposition that ends in mean propagates Partial("avg")."""
        from torch.distributed.tensor import empty as d_empty

        with torch.library._scoped_library("sharding_decomps", "FRAGMENT") as my_lib:
            my_lib.define("square_mean(Tensor x) -> Tensor")

            @torch.library.impl(my_lib, "square_mean", "CPU")
            def square_mean_impl(x):
                return (x * x).mean()

            @torch.library.register_fake("sharding_decomps::square_mean")
            def square_mean_meta(x):
                return x.new_empty(())

            @register_decomposition(torch.ops.sharding_decomps.square_mean.default)
            def square_mean_decomp(x):
                return (x * x).mean()

            square_mean = torch.ops.sharding_decomps.square_mean
            mesh = DeviceMesh("cpu", torch.arange(self.world_size))
            x = d_empty(16, device_mesh=mesh, placements=[Shard(0)])
            self.assertEqual(square_mean(x).placements, (Partial("avg"),))

            mesh_2d = DeviceMesh("cpu", torch.arange(self.world_size).reshape(-1, 2))
            strided = [_StridedShard(0, split_factor=2), Shard(0)]
            x = d_empty(16, device_mesh=mesh_2d, placements=strided)
            self.assertEqual(
                square_mean(x).placements, (Partial("avg"), Partial("avg"))
            )

    def test_misc_ops_with_no_sharding_rules(self):
        """miscellaneous aten ops"""
        from torch.distributed.tensor import empty as d_empty

        aten = torch.ops.aten
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))
        mesh_2d = DeviceMesh("cpu", torch.arange(self.world_size).reshape(-1, 2))

        def check_no_strategy(op):
            # if someone registers a rule for these ops, delete the test
            sharding_prop = DTensor._op_dispatcher.sharding_propagator
            self.assertTrue(op not in sharding_prop.op_strategy_funcs)
            self.assertTrue(op not in sharding_prop.op_single_dim_strategy_funcs)
            self.assertTrue(op not in sharding_prop.op_to_rules)

        # softplus_backward: pointwise, keeps the _StridedShard placement
        check_no_strategy(aten.softplus_backward.default)
        strided = [_StridedShard(0, split_factor=2), Shard(0)]
        grad = d_empty(16, device_mesh=mesh_2d, placements=strided)
        input = d_empty(16, device_mesh=mesh_2d, placements=strided)
        out = aten.softplus_backward.default(grad, input, 1.0, 20.0)
        self.assertEqual(out.placements, tuple(strided))

        # expand_copy: has a registered strategy (same as expand)
        input = d_empty(16, 1, device_mesh=mesh, placements=[Partial("min")])
        out = aten.expand_copy.default(input, [-1, 16])
        self.assertEqual(out.placements, (Partial("min"),))

        # glu: force replicate
        check_no_strategy(aten.glu.default)
        x = d_empty(16, device_mesh=mesh, placements=[Partial()])
        out = aten.glu.default(x)
        self.assertEqual(out.placements, (Replicate(),))

        # index_add: decomposes into index_put with accumulate=True
        check_no_strategy(aten.index_add.default)
        input = d_empty(4, 8, device_mesh=mesh, placements=[Shard(1)])
        index = distribute_tensor(torch.tensor([0, 2]), mesh, [Replicate()])
        source = d_empty(2, 8, device_mesh=mesh, placements=[Shard(1)])
        out = aten.index_add.default(input, 0, index, source)
        self.assertEqual(out.placements, (Shard(1),))

        # polar: decomposes to cos/sin, which replicate the angle, and a mul and
        # complex that are linear in the magnitude, so Partial survives.
        check_no_strategy(aten.polar.default)
        x = d_empty(16, device_mesh=mesh, placements=[Partial()])
        y = d_empty(16, device_mesh=mesh, placements=[Partial()])
        out = aten.polar.default(x, y)
        self.assertEqual(out.placements, (Partial(),))

    def test_assert_async(self):
        """assert ops have no output to propagate but must not raise either:
        they turn up inside other ops' decompositions, which we trace to derive
        a sharding strategy for the enclosing op."""
        aten = torch.ops.aten
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))
        x = distribute_tensor(torch.full((16,), 0.5), mesh, [Shard(0)])

        msg = "x must be non-negative"
        aten._assert_async.msg(torch.all(x >= 0), msg)
        with self.assertRaisesRegex(RuntimeError, msg):
            aten._assert_async.msg(torch.all(x < 0), msg)

    def test_roll_flip_strategies(self):
        """roll and flip unshard on active dims, keep sharding on others."""
        from torch.distributed.tensor import empty as d_empty

        aten = torch.ops.aten
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))

        # roll: sharded on non-roll dim stays sharded
        x = d_empty(16, 16, device_mesh=mesh, placements=[Shard(0)])
        out = aten.roll.default(x, [2], [1])
        self.assertEqual(out.placements, (Shard(0),))

        # roll with no dims (flattened): always replicates
        x = d_empty(16, 16, device_mesh=mesh, placements=[Shard(0)])
        out = aten.roll.default(x, [2], [])
        self.assertEqual(out.placements, (Replicate(),))

        # flip: sharded on non-flip dim stays sharded
        x = d_empty(16, 16, device_mesh=mesh, placements=[Shard(0)])
        out = aten.flip.default(x, [1])
        self.assertEqual(out.placements, (Shard(0),))

        # flip: sharded on flip dim gets replicated
        x = d_empty(16, 16, device_mesh=mesh, placements=[Shard(0)])
        out = aten.flip.default(x, [0])
        self.assertEqual(out.placements, (Replicate(),))

    def test_fft_strategies(self):
        """FFT primitives unshard on transform dims, keep sharding on others."""
        from torch.distributed.tensor import empty as d_empty

        aten = torch.ops.aten
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))

        # _fft_c2c: sharded on non-transform dim stays sharded
        x = d_empty(16, 16, device_mesh=mesh, placements=[Shard(0)], dtype=torch.cfloat)
        out = aten._fft_c2c.default(x, [1], 0, True)
        self.assertEqual(out.placements, (Shard(0),))

        # _fft_c2c: sharded on transform dim gets replicated
        x = d_empty(16, 16, device_mesh=mesh, placements=[Shard(1)], dtype=torch.cfloat)
        out = aten._fft_c2c.default(x, [1], 0, True)
        self.assertEqual(out.placements, (Replicate(),))

    def test_decomp_strategy_independent_of_hash_seed(self):
        """
        Partial hashes its reduce_op string, so its hash changes with
        PYTHONHASHSEED, which torchrun does not fix across ranks. Every case
        below ties several decomposition-derived strategies, so the candidate
        order breaks the tie: each process must pick the same strategy, and it
        must neither raise nor return wrong values (addmv raises if a Partial
        candidate comes before Replicate). The first two cases have no Partial
        with a seed-dependent hash (the second has a _NormPartial) and keep the
        plain set order. The expected lines pin each plan (placements,
        collectives, values), so they also catch a change to placement hashing
        that moves these tie-breaks.
        """
        script = textwrap.dedent(
            """
            import torch
            import torch.distributed as dist
            from torch.distributed._local_tensor import LocalTensorMode, rank_map
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.tensor import distribute_tensor, DTensor
            from torch.distributed.tensor.debug import CommDebugMode
            from torch.distributed.tensor.placement_types import (
                _StridedShard,
                Partial,
                Replicate,
                Shard,
            )
            from torch.testing._internal.distributed.fake_pg import FakeStore

            def check(op, args, expected):
                try:
                    with CommDebugMode() as comm_mode:
                        out = op(*args)
                    full = out.full_tensor()
                except RuntimeError as e:
                    print(e)
                    return
                ranks = full._local_tensors.values()
                ok = all(torch.allclose(t, expected) for t in ranks)
                print(out.placements, comm_mode.get_total_counts(), ok)

            torch.manual_seed(0)
            x, y, v = torch.randn(8, 8), torch.randn(5, 8), torch.randn(8)
            bias, mat, vec = torch.randn(1), torch.randn(5, 10), torch.randn(10)
            dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
            with LocalTensorMode(4):
                mesh = init_device_mesh("cpu", (4,))
                ss = [_StridedShard(0, split_factor=2)]
                strided = distribute_tensor(x, mesh, ss, src_data_rank=None)
                strided_bias = distribute_tensor(bias, mesh, ss, src_data_rank=None)
                sharded = distribute_tensor(x, mesh, [Shard(0)])
                sharded_vec = distribute_tensor(vec, mesh, [Shard(0)])
                replicated = distribute_tensor(x, mesh, [Replicate()])
                check(torch.polar, (strided, sharded), torch.polar(x, x))
                norm = torch.linalg.vector_norm(sharded, ord=1, dim=0)
                strided_v = distribute_tensor(v, mesh, ss, src_data_rank=None)
                dense_norm = torch.linalg.vector_norm(x, ord=1, dim=0)
                check(torch.vdot, (norm, strided_v), torch.vdot(dense_norm, v))
                for reduce_op, scale in (("sum", 10), ("avg", 2.5)):

                    def pending(t):
                        local = rank_map(lambda r: t * (r + 1) / scale)
                        return DTensor.from_local(
                            local, mesh, [Partial(reduce_op)], run_check=False
                        )

                    partial = pending(x)
                    check(torch.polar, (strided, partial), torch.polar(x, x))
                    check(torch.polar, (partial, strided), torch.polar(x, x))
                    check(torch.polar, (replicated, partial), torch.polar(x, x))
                    args = (strided_bias, pending(mat), sharded_vec)
                    check(torch.addmv, args, torch.addmv(bias, mat, vec))
                mesh = init_device_mesh("cpu", (2, 2))
                placements = [Shard(0), _StridedShard(1, split_factor=2)]
                dy = distribute_tensor(y, mesh, placements)
                for reduced, dense in ((dy.amax(0), y.amax(0)), (dy.sum(0), y.sum(0))):
                    check(torch.polar, (reduced, reduced), torch.polar(dense, dense))
            """
        )
        outputs = []
        for seed in (0, 1, 8):
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env={**os.environ, "PYTHONHASHSEED": str(seed)},
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            outputs.append(proc.stdout)
        expected = [
            "(Shard(dim=0),) 1 True",
            "(Replicate(),) 2 True",
            "(_StridedShard(dim=0, sf=2),) 1 True",
            "(_StridedShard(dim=0, sf=2),) 1 True",
            "(Replicate(),) 1 True",
            "(Replicate(),) 3 True",
            "(_StridedShard(dim=0, sf=2),) 1 True",
            "(_StridedShard(dim=0, sf=2),) 1 True",
            "(Replicate(),) 1 True",
            "(Replicate(),) 3 True",
            "(_StridedShard(dim=0, sf=2), _StridedShard(dim=0, sf=2)) 4 True",
            "(_StridedShard(dim=0, sf=2), _StridedShard(dim=0, sf=2)) 4 True",
        ]
        for output in outputs:
            self.assertEqual(output.splitlines(), expected)

    def test_decomp_candidates_try_seed_dependent_partials_last(self):
        """
        Partial and _MaskPartial hash differently in every process, so each
        input tries them after the hash-ordered set, in the order the inputs
        list them. _NormPartial hashes its norm type, the same in every process,
        so it stays in the set.
        """
        mesh = DeviceMesh("cpu", torch.arange(self.world_size))
        meta = TensorMeta(torch.Size([8]), (1,), torch.float32)
        orders = ([Partial("avg"), Partial("sum")], [Partial("sum"), Partial("avg")])
        for partials in orders:
            placements = [*partials, _NormPartial(2)]
            specs = tuple(DTensorSpec(mesh, (p,), tensor_meta=meta) for p in placements)
            schema = OpSchema(torch.ops.aten.addcmul.default, specs, {})
            candidates = DecompShardingStrategy._get_candidate_placements(schema)
            for i in range(len(specs)):
                options = list(dict.fromkeys(c[i] for c in candidates))
                self.assertEqual(options[-2:], partials)
                self.assertIn(_NormPartial(2), options[:-2])

    def test_decomp_strategy_independent_of_mask_partial_identity(self):
        """
        _MaskPartial hashes the identity of its mask buffer, and each rank builds
        its own. Reduce-scattering the (8, 8) output to Shard(0) or Shard(1)
        costs the same, so the candidate order breaks the tie and must not
        depend on the mask: every mask is kept alive to get a distinct id.
        """
        mesh = DeviceMesh("cpu", torch.arange(self.world_size).reshape(2, 2))
        meta = TensorMeta(torch.Size([8, 8, 1]), (8, 1, 1), torch.float32)
        propagator = DTensor._op_dispatcher.sharding_propagator
        masks = []
        choices = set()
        for _ in range(64):
            masks.append(_MaskPartial(offset_shape=meta.shape, offset_dim=0))
            spec = DTensorSpec(mesh, (Shard(1), masks[-1]), tensor_meta=meta)
            schema = OpSchema(torch.ops.aten.squeeze_copy.dim, (spec, 2), {})
            output_sharding = propagator.propagate_op_sharding_non_cached(schema)
            redistribute_schema = output_sharding.redistribute_schema
            self.assertIsNotNone(redistribute_schema)
            choices.add(
                (
                    str(output_sharding.output_spec.placements),
                    str(redistribute_schema.args_spec[0].placements),
                )
            )
        placements = "(Shard(dim=1), Shard(dim=0))"
        self.assertEqual(choices, {(placements, placements)})


class TestDecompShardingWithComms(DTensorContinuousTestBase):
    world_size = NUM_DEVICES

    @with_comms
    def test_decomp_schema_caches_static_args(self):
        """
        Test that decomposition ops use the correct cache key with static args.
        unsafe_chunk decomposes through split, and two unsafe_chunk calls with different dims
        could cache hit without correct dim/start/end handling.

        This checks the first call allows Shard(2) through, while the 2nd call forces Replicate.
        """
        device_mesh = self.build_device_mesh()
        t = torch.randn(8, 8, 8, requires_grad=False, device=self.device_type)
        dt = distribute_tensor(t, device_mesh, [Shard(2)])

        # chunk on non-sharding dim propagates through
        result_dim1 = torch.unsafe_chunk(dt, 2, dim=1)
        expected_dim1 = torch.unsafe_chunk(t, 2, dim=1)
        for r, e in zip(result_dim1, expected_dim1):
            self.assertEqual(r.placements, (Shard(2),))
            self.assertEqual(r.full_tensor(), e)

        # chunk on sharding dim forces replicate
        result_dim2 = torch.unsafe_chunk(dt, 2, dim=2)
        expected_dim2 = torch.unsafe_chunk(t, 2, dim=2)
        for r, e in zip(result_dim2, expected_dim2):
            self.assertEqual(r.placements, (Replicate(),))
            self.assertEqual(r.full_tensor(), e)

    @with_comms
    def test_decomp_schema_for_cache_aminmax(self):
        """Test that aminmax with different dim kwargs doesn't hit stale cache."""
        device_mesh = self.build_device_mesh()
        t = torch.randn(
            self.world_size, 4, 4, requires_grad=False, device=self.device_type
        )
        dt = distribute_tensor(t, device_mesh, [Shard(0)])

        # First call: full reduction (no dim kwarg)
        result_full = torch.aminmax(dt)
        expected_full = torch.aminmax(t)
        self.assertEqual(result_full.min.shape, expected_full.min.shape)
        self.assertEqual(result_full.min.full_tensor(), expected_full.min)

        # Second call: partial reduction with dim=1 kwarg
        # This should NOT reuse the cached result from the first call
        result_dim1 = torch.aminmax(dt, dim=1)
        expected_dim1 = torch.aminmax(t, dim=1)
        self.assertTrue(torch.equal(result_dim1.min.full_tensor(), expected_dim1.min))
        self.assertTrue(torch.equal(result_dim1.max.full_tensor(), expected_dim1.max))

    @unittest.skipIf(NUM_DEVICES != 4, "needs 4 ranks for a 2x2 mesh")
    @with_comms
    def test_decomp_strategy_same_on_all_ranks_for_mask_partial(self):
        """
        A gather from a dim sharded on the second mesh dim leaves a _MaskPartial
        that each rank builds itself (a new one after every cache clear, with a
        new id while the earlier ones stay alive). The squeeze_copy
        decomposition then ties a reduce-scatter to Shard(0) with one to
        Shard(1), and every rank must break the tie the same way.
        """
        mesh = init_device_mesh(self.device_type, (2, 2))
        x = torch.arange(256.0, device=self.device_type).reshape(8, 8, 4)
        index = (torch.arange(64, device=self.device_type) % 4).reshape(8, 8, 1)
        expected = x.gather(2, index).squeeze(2)
        dx = distribute_tensor(x, mesh, [Shard(1), Shard(2)])
        dindex = distribute_tensor(index, mesh, [Shard(1), Replicate()])
        placements, gathered = set(), []
        for _ in range(16):
            _clear_sharding_prop_cache()
            gathered.append(torch.gather(dx, 2, dindex))
            with CommDebugMode() as comm_mode:
                out = torch.ops.aten.squeeze_copy.dim(gathered[-1], 2)
            self.assertEqual(comm_mode.get_total_counts(), 1)
            self.assertEqual(out.full_tensor(), expected)
            placements.add(str(out.placements))
        all_placements = [None] * self.world_size
        dist.all_gather_object(all_placements, placements)
        self.assertEqual(set().union(*all_placements), placements)
        self.assertEqual(placements, {"(Shard(dim=1), Shard(dim=0))"})


if __name__ == "__main__":
    run_tests()
