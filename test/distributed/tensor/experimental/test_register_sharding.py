# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]
import itertools

import torch
from torch.distributed.tensor import distribute_tensor, DTensor, Replicate, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor.debug import _clear_sharding_prop_cache
from torch.distributed.tensor.experimental import register_sharding
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification, run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)


aten = torch.ops.aten


class TestRegisterSharding(DTensorTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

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
    def test_softmax_fwd(self, device):
        device_type = torch.device(device).type
        # After registering the custom softmax sharding strategy,
        # the original entry would have been replaced.
        # The following line is for showcasing purpose only.
        DTensor._op_dispatcher.sharding_propagator.op_strategy_funcs.pop(
            aten._softmax.default, None
        )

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

        # check if the RuntimeSchemaInfo is derived correctly
        schema_info = DTensor._op_dispatcher.sharding_propagator.op_to_schema_info[
            aten._softmax.default
        ]
        self.assertEqual(schema_info.static_argnum, 1)

        device_mesh = self.build_device_mesh()

        x = torch.rand(8, 12, 16, device=device_type)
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
    def test_argmax(self, device):
        device_type = torch.device(device).type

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

        x = torch.rand(8, 12, device=device_type)
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])

        local_y = torch.argmax(x, dim=1, keepdim=True)
        dist_y = torch.argmax(dist_x, dim=1, keepdim=True)

        self.assertTrue(dist_y.placements[0].is_shard(dim=0))
        self.assertEqual(dist_y.full_tensor(), local_y)

    @with_comms
    def test_register_sharding_for_tensor_kwargs(self, device):
        device_type = torch.device(device).type
        mesh = self.build_device_mesh()
        x = torch.randn(4, 4, device=device_type)
        x_dt = distribute_tensor(x, mesh, [Replicate()])

        @register_sharding(aten.min.dim_min)
        def min_dim_strategy(x, dim, keepdim, min, min_indices):
            all_replicate = (
                [Replicate(), Replicate()],
                [Replicate(), None, None, Replicate(), Replicate()],
            )
            return [all_replicate]

        value = torch.randn(4, 1, device=device_type)
        indices = torch.randn(4, 1, device=device_type).long()
        value_dt = distribute_tensor(value, mesh, [Replicate()])
        indices_dt = distribute_tensor(indices, mesh, [Replicate()])

        result = torch.min(x_dt, dim=1, keepdim=True, out=(value_dt, indices_dt))

        self.assertIsInstance(result[0], DTensor)
        self.assertIsInstance(result[1], DTensor)

        expected_values, expected_indices = torch.min(x, dim=1, keepdim=True)
        self.assertEqual(result[0].full_tensor(), expected_values)
        self.assertEqual(result[1].full_tensor(), expected_indices)

    @with_comms
    def test_register_sharding_non_tensor_first_arg(self, device):
        device_type = torch.device(device).type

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
        x = torch.randn(4, 4, device=device_type)
        x_dt = distribute_tensor(x, mesh, [Replicate()])

        # This should not raise "Cannot find device mesh from args"
        result = torch.ops.test_dtensor.scalar_first_arg("test", x_dt)

        self.assertIsInstance(result, DTensor)
        self.assertEqual(result.full_tensor(), x)

    @with_comms
    def test_inplace_custom_op_with_mutable_kwarg(self, device):
        device_type = torch.device(device).type

        def foo_(x, *, buf):
            x.add_(1)
            buf.fill_(3)
            return x

        def foo_sharding(x, *, buf):
            return [([Replicate()], [Replicate(), Replicate()])]

        mesh = self.build_device_mesh()
        x = torch.ones(4, device=device_type)
        buf = torch.zeros_like(x)
        x_dt = distribute_tensor(x, mesh, [Replicate()])
        buf_dt = distribute_tensor(buf, mesh, [Replicate()])
        propagator = DTensor._op_dispatcher.sharding_propagator

        with torch.library._scoped_library("test_dtensor", "FRAGMENT") as lib:
            lib.define("foo_(Tensor(a!) x, *, Tensor(b!) buf) -> Tensor(a!)")
            torch.library.impl(
                "test_dtensor::foo_", (device_type, "meta"), foo_, lib=lib
            )
            op = torch.ops.test_dtensor.foo_.default
            try:
                register_sharding(op)(foo_sharding)
                result = op(x_dt, buf=buf_dt)

                self.assertEqual(x_dt.to_local(), torch.full_like(x, 2))
                self.assertEqual(buf_dt.to_local(), torch.full_like(buf, 3))
                self.assertIs(result, x_dt)
            finally:
                propagator.op_strategy_funcs.pop(op, None)
                propagator.op_to_schema_info.pop(op, None)
                _clear_sharding_prop_cache()

    @with_comms
    def test_register_sharding_bool_float_args_in_cache_key(self, device):
        device_type = torch.device(device).type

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
        x = torch.randn(4, 4, device=device_type)
        x_dt = distribute_tensor(x, mesh, [Shard(0)])

        # Each call differs from the previous one only in a bool or a float arg.
        for flag, alpha, expected in (
            (True, 0.0, Replicate()),
            (False, 0.0, Shard(0)),
            (False, 1.0, Replicate()),
        ):
            result = torch.ops.test_dtensor.bool_float_args(x_dt, flag, alpha=alpha)
            self.assertEqual(result.placements, (expected,))


instantiate_device_type_tests(
    TestRegisterSharding,
    globals(),
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
