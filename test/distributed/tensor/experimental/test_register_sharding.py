# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]
import itertools
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch
from torch.distributed.tensor import distribute_tensor, DTensor, Replicate, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._sharding_prop import invalidate_sharding_prop_caches
from torch.distributed.tensor.experimental import register_sharding
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)


aten = torch.ops.aten


@contextmanager
def _restore_sharding_rules(*ops):
    """Undo register_sharding() for ``ops`` on exit."""
    propagator = DTensor._op_dispatcher.sharding_propagator
    saved_schema_info = {op: propagator.op_to_schema_info.get(op) for op in ops}
    try:
        yield propagator
    finally:
        for op, schema_info in saved_schema_info.items():
            propagator.op_custom_strategy_funcs.pop(op, None)
            if schema_info is None:
                propagator.op_to_schema_info.pop(op, None)
            else:
                propagator.op_to_schema_info[op] = schema_info
        invalidate_sharding_prop_caches()


class TestRegisterSharding(DTensorTestBase):
    def tearDown(self):
        super().tearDown()
        # Clean up any custom ops registered during tests to avoid test pollution
        # This addresses the concern about proper deregistration of custom ops
        import torch._custom_op

        keys = list(torch._custom_op.impl.global_registry.keys())
        for key in keys:
            if key.startswith("test_dtensor::"):
                torch._custom_op.impl.global_registry[key]._destroy()
        if hasattr(torch.ops, "test_dtensor"):
            delattr(torch.ops, "test_dtensor")

    @with_comms
    def test_softmax_fwd(self):
        @register_sharding(aten._softmax.default)
        def custom_softmax_sharding(
            x: DTensorSpec,
            dim: int,
            half_to_float: torch.dtype,
        ):
            softmax_dim = dim if dim >= 0 else dim + x.ndim

            acceptable_shardings = []

            all_replicate = ([Replicate()], [Replicate(), None, None])
            acceptable_shardings.append(all_replicate)

            for sharding_dim in range(x.ndim):
                if sharding_dim != softmax_dim:
                    all_sharded = (
                        [Shard(sharding_dim)],
                        [Shard(sharding_dim), None, None],
                    )
                    acceptable_shardings.append(all_sharded)

            return acceptable_shardings

        propagator = DTensor._op_dispatcher.sharding_propagator
        self.assertIn(aten._softmax.default, propagator.op_custom_strategy_funcs)
        # check if the RuntimeSchemaInfo is derived correctly
        schema_info = propagator.op_to_schema_info[aten._softmax.default]
        self.assertEqual(schema_info.static_argnum, 1)

        device_mesh = self.build_device_mesh()

        x = torch.rand(8, 12, 16, device=self.device_type)
        dims = range(3)  # used to convert -1 to the actual dim
        softmax_dims = [-1, 0, 1]
        shard_dims = [0, 1, 2]
        test_list = list(itertools.product(softmax_dims, shard_dims))

        for softmax_dim, shard_dim in test_list:
            local_y = torch.nn.functional.softmax(
                x, dim=softmax_dim, dtype=torch.float32
            )
            dist_x = distribute_tensor(x, device_mesh, [Shard(shard_dim)])
            dist_y = torch.nn.functional.softmax(
                dist_x, dim=softmax_dim, dtype=torch.float32
            )
            if dims[shard_dim] == dims[softmax_dim]:
                self.assertTrue(dist_y.placements[0].is_replicate())
                self.assertEqual(dist_y.to_local(), local_y)
            else:
                self.assertTrue(dist_y.placements[0].is_shard(dim=shard_dim))
                self.assertEqual(dist_y.full_tensor(), local_y)

    @with_comms
    def test_argmax(self):
        @register_sharding(aten.argmax.default)
        def custom_argmax_sharding(x, dim, keepdim):
            acceptable_shardings = []

            all_replicate = ([Replicate()], [Replicate(), None, None])
            acceptable_shardings.append(all_replicate)

            if keepdim:
                for sharding_dim in range(x.ndim):
                    if sharding_dim != dim:
                        all_sharded = (
                            [Shard(sharding_dim)],
                            [Shard(sharding_dim), None, None],
                        )
                        acceptable_shardings.append(all_sharded)

            return acceptable_shardings

        # check if the RuntimeSchemaInfo is derived correctly
        # when the first int arg is optional
        schema_info = DTensor._op_dispatcher.sharding_propagator.op_to_schema_info[
            aten.argmax.default
        ]
        self.assertEqual(schema_info.static_argnum, 1)

        device_mesh = self.build_device_mesh()

        x = torch.rand(8, 12, device=self.device_type)
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])

        local_y = torch.argmax(x, dim=1, keepdim=True)
        dist_y = torch.argmax(dist_x, dim=1, keepdim=True)

        self.assertTrue(dist_y.placements[0].is_shard(dim=0))
        self.assertEqual(dist_y.full_tensor(), local_y)

    def _assert_local_matches(self, dist_y, expected):
        """Check this rank's local shard against the matching slice of ``expected``."""
        mesh = dist_y.device_mesh
        self.assertEqual(mesh.ndim, 1)
        (placement,) = dist_y.placements
        if placement.is_replicate():
            local_expected = expected
        else:
            self.assertTrue(placement.is_shard())
            local_expected = expected.chunk(mesh.size(), dim=placement.dim)[
                mesh.get_local_rank()
            ]
        self.assertEqual(dist_y.to_local(), local_expected)

    @with_comms
    def test_override_single_dim_strategy(self):
        # neg has a built-in single-dim strategy that keeps Shard(0); the
        # user rule only allows Replicate, so it must win.
        op = aten.neg.default
        device_mesh = self.build_device_mesh()
        x = torch.arange(32, device=self.device_type).view(8, 4).float()
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])

        with _restore_sharding_rules(op) as propagator:
            self.assertIn(op, propagator.op_single_dim_strategy_funcs)
            self.assertEqual(torch.neg(dist_x).placements, (Shard(0),))

            @register_sharding(op)
            def replicate_only(x):
                return [([Replicate()], [Replicate()])]

            self.assertIn(op, propagator.op_custom_strategy_funcs)
            self.assertNotIn(op, propagator.op_strategy_funcs)
            self.assertTrue(propagator.has_strategy(op))
            dist_y = torch.neg(dist_x)
            self.assertEqual(dist_y.placements, (Replicate(),))
            self.assertEqual(dist_y.to_local(), -x)

            # Re-registering keeps the same cache key, so the cached
            # Replicate result must be dropped. Shard(1) is never picked by
            # the built-in strategy for a Shard(0) input.
            @register_sharding(op)
            def shard1_only(x):
                return [([Shard(1)], [Shard(1)])]

            dist_y = torch.neg(dist_x)
            self.assertEqual(dist_y.placements, (Shard(1),))
            self._assert_local_matches(dist_y, -x)

    @with_comms
    def test_override_argmax_handler(self):
        # argmax has a custom op handler that computes on the raw local
        # tensor. A user rule that requires Replicate input must make the
        # input get redistributed instead of each rank returning local
        # indices marked Replicate.
        op = aten.argmax.default
        device_mesh = self.build_device_mesh()
        x = torch.randn(4 * self.world_size, 3, device=self.device_type)
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])

        with _restore_sharding_rules(op):

            @register_sharding(op)
            def replicate_only(x, *args):
                # keepdim=False is dropped from the schema args.
                return [([Replicate()], [Replicate()] + [None] * len(args))]

            for dim, keepdim in itertools.product([0, 1], [False, True]):
                dist_y = torch.argmax(dist_x, dim=dim, keepdim=keepdim)
                self.assertEqual(dist_y.placements, (Replicate(),))
                self._assert_local_matches(
                    dist_y, torch.argmax(x, dim=dim, keepdim=keepdim)
                )

    @with_comms
    def test_override_convolution_handler(self):
        # convolution also has a custom op handler (tensor-parallel conv
        # with halo exchange); a Replicate-only user rule must win.
        op = aten.convolution.default
        device_mesh = self.build_device_mesh()
        x = torch.randn(2 * self.world_size, 2, 6, 6, device=self.device_type)
        weight = torch.randn(3, 2, 3, 3, device=self.device_type)
        bias = torch.randn(3, device=self.device_type)
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
        dist_weight = distribute_tensor(weight, device_mesh, [Replicate()])
        dist_bias = distribute_tensor(bias, device_mesh, [Replicate()])

        with _restore_sharding_rules(op):

            @register_sharding(op)
            def replicate_only(input, weight, bias, *args):
                return [
                    (
                        [Replicate()],
                        [Replicate(), Replicate(), Replicate()] + [None] * len(args),
                    )
                ]

            dist_y = torch.nn.functional.conv2d(
                dist_x, dist_weight, dist_bias, padding=1
            )
            self.assertEqual(dist_y.placements, (Replicate(),))
            self._assert_local_matches(
                dist_y, torch.nn.functional.conv2d(x, weight, bias, padding=1)
            )

    @with_comms
    def test_register_sharding_during_propagation(self):
        # Registering a rule from inside a sharding rule invalidates the
        # caches while the dispatcher is computing a result for them; the
        # in-flight result must not be cached.
        op = aten.neg.default
        device_mesh = self.build_device_mesh()
        x = torch.arange(32, device=self.device_type).view(8, 4).float()
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
        num_calls = 0

        with _restore_sharding_rules(op, aten.abs.default) as propagator:

            @register_sharding(op)
            def shard0_only(x):
                nonlocal num_calls
                num_calls += 1
                if num_calls == 1:

                    @register_sharding(aten.abs.default)
                    def abs_replicate_only(x):
                        return [([Replicate()], [Replicate()])]

                return [([Shard(0)], [Shard(0)])]

            for expected_calls in (1, 2, 2):
                dist_y = torch.neg(dist_x)
                self.assertEqual(num_calls, expected_calls)
                self.assertEqual(dist_y.placements, (Shard(0),))
                self._assert_local_matches(dist_y, -x)

            self.assertIn(aten.abs.default, propagator.op_custom_strategy_funcs)
            dist_y = torch.abs(dist_x)
            self.assertEqual(dist_y.placements, (Replicate(),))
            self.assertEqual(dist_y.to_local(), x.abs())

    @with_comms
    def test_register_sharding_invalidates_other_threads(self):
        # Sharding propagation caches are thread-local; registering on one
        # thread must invalidate the caches of the others.
        op = aten.neg.default
        device_mesh = self.build_device_mesh()
        x = torch.arange(32, device=self.device_type).view(8, 4).float()
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])

        with _restore_sharding_rules(op), ThreadPoolExecutor(1) as worker:

            def run_neg():
                return torch.neg(dist_x)

            dist_y = worker.submit(run_neg).result()
            self.assertEqual(dist_y.placements, (Shard(0),))

            @register_sharding(op)
            def shard1_only(x):
                return [([Shard(1)], [Shard(1)])]

            dist_y = worker.submit(run_neg).result()
            self.assertEqual(dist_y.placements, (Shard(1),))
            self._assert_local_matches(dist_y, -x)

    @with_comms
    def test_register_sharding_for_tensor_kwargs(self):
        mesh = self.build_device_mesh()
        x = torch.randn(4, 4, device=self.device_type)
        x_dt = distribute_tensor(x, mesh, [Replicate()])

        @register_sharding(aten.min.dim_min)
        def min_dim_strategy(x, dim, keepdim, min, min_indices):
            all_replicate = (
                [Replicate(), Replicate()],
                [Replicate(), None, None, Replicate(), Replicate()],
            )
            return [all_replicate]

        value = torch.randn(4, 1, device=self.device_type)
        indices = torch.randn(4, 1, device=self.device_type).long()
        value_dt = distribute_tensor(value, mesh, [Replicate()])
        indices_dt = distribute_tensor(indices, mesh, [Replicate()])

        result = torch.min(x_dt, dim=1, keepdim=True, out=(value_dt, indices_dt))

        self.assertIsInstance(result[0], DTensor)
        self.assertIsInstance(result[1], DTensor)

        expected_values, expected_indices = torch.min(x, dim=1, keepdim=True)
        self.assertEqual(result[0].full_tensor(), expected_values)
        self.assertEqual(result[1].full_tensor(), expected_indices)

    @with_comms
    def test_register_sharding_non_tensor_first_arg(self):
        # Test that get_mesh_from_args works when the first arg is not a DTensor
        # Regression test for https://github.com/pytorch/pytorch/issues/167915
        @torch.library.custom_op("test_dtensor::scalar_first_arg", mutates_args=())
        def scalar_first_arg(name: str, x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @scalar_first_arg.register_fake
        def _(name, x):
            return x.clone()

        @register_sharding(torch.ops.test_dtensor.scalar_first_arg.default)
        def scalar_first_arg_sharding(name, x):
            return [([Replicate()], [None, Replicate()])]

        mesh = self.build_device_mesh()
        x = torch.randn(4, 4, device=self.device_type)
        x_dt = distribute_tensor(x, mesh, [Replicate()])

        # This should not raise "Cannot find device mesh from args"
        result = torch.ops.test_dtensor.scalar_first_arg("test", x_dt)

        self.assertIsInstance(result, DTensor)
        self.assertEqual(result.full_tensor(), x)

    @with_comms
    def test_register_sharding_bool_float_args_in_cache_key(self):
        @torch.library.custom_op("test_dtensor::bool_float_args", mutates_args=())
        def bool_float_op(x: torch.Tensor, flag: bool, *, alpha: float) -> torch.Tensor:
            return x.clone()

        @bool_float_op.register_fake
        def _(x, flag, *, alpha):
            return x.clone()

        @register_sharding(torch.ops.test_dtensor.bool_float_args.default)
        def bool_float_args_sharding(x, flag, *, alpha):
            placement = Replicate() if flag or alpha > 0 else Shard(0)
            return [([placement], [placement, None])]

        mesh = self.build_device_mesh()
        x = torch.randn(4, 4, device=self.device_type)
        x_dt = distribute_tensor(x, mesh, [Shard(0)])

        # Each call differs from the previous one only in a bool or a float arg.
        for flag, alpha, expected in (
            (True, 0.0, Replicate()),
            (False, 0.0, Shard(0)),
            (False, 1.0, Replicate()),
        ):
            result = torch.ops.test_dtensor.bool_float_args(x_dt, flag, alpha=alpha)
            self.assertEqual(result.placements, (expected,))


if __name__ == "__main__":
    run_tests()
