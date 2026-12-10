# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import torch
import torch.distributed as dist
from torch._decomp import register_decomposition
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import distribute_tensor, DTensor
from torch.distributed.tensor.placement_types import (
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

    def test_batch_norm_backward_output_mask(self):
        # batch_norm_backward has no DTensor strategy, so its sharding comes
        # from the decomposition, which returns None for masked-out outputs.
        # Those must keep their positions (e.g. [False, True, True] has three
        # outputs, the first undefined).
        from torch.distributed._local_tensor import LocalTensorMode

        aten = torch.ops.aten
        with LocalTensorMode(frozenset(range(self.world_size))):
            mesh = DeviceMesh("cpu", torch.arange(self.world_size))
            grad_out, x = torch.randn(4, 3, 2, 2), torch.randn(4, 3, 2, 2)
            weight, rmean = torch.randn(3), torch.randn(3)
            rvar = torch.rand(3) + 0.5
            reserve = torch.empty(0, dtype=torch.uint8)
            for train, mask in [
                (True, [False, True, True]),
                (True, [False, False, False]),
                (True, [True, False, False]),
                (True, [True, True, True]),
                (False, [False, True, True]),
            ]:
                if train:
                    smean, sinvstd = torch.randn(3), torch.rand(3) + 0.5
                else:
                    smean = sinvstd = torch.empty(0)
                args = (grad_out, x, weight, rmean, rvar, smean, sinvstd)
                ref = aten.batch_norm_backward.default(
                    *args, train, 1e-5, mask, reserve
                )
                dargs = [
                    distribute_tensor(a, mesh, [Shard(0) if i < 2 else Replicate()])
                    for i, a in enumerate(args)
                ]
                out = aten.batch_norm_backward.default(
                    *dargs,
                    train,
                    1e-5,
                    mask,
                    distribute_tensor(reserve, mesh, [Replicate()]),
                )
                self.assertEqual(len(out), 3)
                for enabled, r, o in zip(mask, ref, out):
                    if enabled:
                        self.assertEqual(o.full_tensor(), r)
                    else:
                        self.assertIsNone(o)

    def test_candidate_placements_skip_missing_dims(self):
        # Candidates are the product over all inputs of the placements seen on
        # any input, with Shard expanded to every dim of each input. A Shard of
        # a dim an input does not have cannot be traced, and including e.g.
        # Shard(3) from a 4-D input on every 1-D input made the product (and the
        # cold propagation of batch_norm_backward) grow with the input rank.
        from torch.distributed.tensor._decompositions import DecompShardingStrategy
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
        from torch.distributed.tensor._op_schema import OpSchema

        mesh = DeviceMesh("cpu", torch.arange(self.world_size))

        def spec(shape, placement):
            t = torch.empty(shape)
            meta = TensorMeta(t.shape, t.stride(), t.dtype)
            return DTensorSpec(mesh, (placement,), tensor_meta=meta)

        specs = [
            spec((4, 8, 3, 3), Shard(1)),
            spec((8,), Shard(0)),
            spec((8,), Replicate()),
            spec((), Replicate()),
        ]
        op_schema = OpSchema(torch.ops.aten.add.Tensor, (*specs, 1e-5), {})
        candidates = DecompShardingStrategy._get_candidate_placements(op_schema)
        # Replicate or a Shard of one of its dims for each input, None for 1e-5.
        self.assertEqual(len(candidates), 5 * 2 * 2 * 1)
        for candidate in candidates:
            self.assertIsNone(candidate[-1])
            for s, p in zip(specs, candidate[:-1], strict=True):
                if isinstance(p, Shard):
                    self.assertLess(p.dim, s.ndim)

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

    def test_decomp_mean_uneven_shards(self):
        """
        The decomposition is traced on a size-1 mesh, where every shard is
        even. A Partial("avg") output must still be rejected when the real
        mesh shards an input unevenly (equal-weight averaging of per-rank
        means is biased, and an empty shard's mean is NaN).
        """
        from torch.distributed._local_tensor import LocalTensorMode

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

            with LocalTensorMode(self.world_size):
                mesh = DeviceMesh("cpu", torch.arange(self.world_size))
                # even, uneven, and with an empty shard
                for n, placement in (
                    (16, Partial("avg")),
                    (10, Replicate()),
                    (3, Replicate()),
                ):
                    x = torch.arange(n, dtype=torch.float32)
                    out = torch.ops.sharding_decomps.square_mean(
                        distribute_tensor(x, mesh, [Shard(0)])
                    )
                    self.assertEqual(out.placements, (placement,))
                    self.assertEqual(
                        out.full_tensor()._local_tensors[0], (x * x).mean()
                    )

    def test_decomp_mean_uneven_on_other_dim(self):
        """
        Partial("avg") is only rejected when a dim being reduced is uneven.
        On a 2-D mesh, an uneven Shard(0) on mesh dim 0 is the same along mesh
        dim 1, so averaging over an even Shard(1) still keeps Partial("avg").
        """
        from torch.distributed._local_tensor import LocalTensorMode

        with torch.library._scoped_library("sharding_decomps", "FRAGMENT") as my_lib:
            my_lib.define("row_mean(Tensor x) -> Tensor")

            @torch.library.impl(my_lib, "row_mean", "CPU")
            def row_mean_impl(x):
                return x.mean(dim=1)

            @torch.library.register_fake("sharding_decomps::row_mean")
            def row_mean_meta(x):
                return x.new_empty(x.shape[:1])

            @register_decomposition(torch.ops.sharding_decomps.row_mean.default)
            def row_mean_decomp(x):
                return x.mean(dim=1)

            with LocalTensorMode(self.world_size):
                mesh = DeviceMesh("cpu", torch.arange(self.world_size).view(2, -1))
                for shape, placements in (
                    # uneven dim 0 (3 rows on 2 ranks), even reduced dim 1
                    ((3, 4), (Shard(0), Partial("avg"))),
                    # even dim 0, uneven reduced dim 1
                    ((4, 3), (Shard(0), Replicate())),
                ):
                    x = torch.arange(shape[0] * shape[1], dtype=torch.float32).view(
                        shape
                    )
                    out = torch.ops.sharding_decomps.row_mean(
                        distribute_tensor(x, mesh, [Shard(0), Shard(1)])
                    )
                    self.assertEqual(out.placements, placements)
                    self.assertEqual(out.full_tensor()._local_tensors[0], x.mean(dim=1))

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


if __name__ == "__main__":
    run_tests()
