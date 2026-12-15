# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import unittest
from contextlib import nullcontext
from unittest import mock
from unittest.mock import patch

import torch
import torch.distributed._functional_collectives as funcol
from torch.distributed._local_tensor import LocalTensor, LocalTensorMode
from torch.distributed.tensor import (
    DeviceMesh,
    distribute_tensor,
    DTensor,
    init_device_mesh,
    Partial,
    Replicate,
    Shard,
)
from torch.distributed.tensor._dtensor_spec import (
    DTensorSpec,
    ShardOrderEntry,
    TensorMeta,
)
from torch.distributed.tensor._sharding_prop import ShardingPropagator
from torch.distributed.tensor._utils import ExplicitRedistributionContext
from torch.distributed.tensor.debug import _clear_sharding_prop_cache, CommDebugMode
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    serialTest,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorContinuousTestBase,
    DTensorConverter,
    LocalDTensorContinuousTestBase,
    LocalDTensorTestBase,
    NUM_DEVICES,
    op_strategy_context,
    with_comms,
)
from torch.utils._debug_mode import _RedistributeCall, DebugMode


class DistTensorOpsTest(DTensorContinuousTestBase):
    world_size = 4

    def test_aten_contiguous(self):
        # this op not covered by dtensor_ops
        mesh = self.build_device_mesh()
        self._test_op(
            mesh,
            lambda x: torch.ops.aten.contiguous(x),
            torch.randn(16, 32),
        )

    @with_comms
    def test_auto_registered_batch_norm_functional(self):
        self.assertIn(
            torch.ops.aten._native_batch_norm_legit_functional.default,
            DTensor._op_dispatcher.sharding_propagator.op_single_dim_strategy_funcs,
        )
        device_mesh = self.build_device_mesh()
        input = torch.arange(
            8 * 4 * 3 * 3, device=self.device_type, dtype=torch.float32
        ).reshape(8, 4, 3, 3)
        input = input / input.numel()
        weight = torch.linspace(0.5, 1.1, 4, device=self.device_type)
        bias = torch.linspace(-0.2, 0.2, 4, device=self.device_type)
        running_mean = torch.zeros(4, device=self.device_type)
        running_var = torch.ones(4, device=self.device_type)

        expected = torch.ops.aten._native_batch_norm_legit_functional(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            True,
            0.1,
            1e-5,
        )

        dinput = distribute_tensor(input, device_mesh, [Shard(1)])
        dweight = distribute_tensor(weight, device_mesh, [Shard(0)])
        dbias = distribute_tensor(bias, device_mesh, [Shard(0)])
        drunning_mean = distribute_tensor(running_mean, device_mesh, [Shard(0)])
        drunning_var = distribute_tensor(running_var, device_mesh, [Shard(0)])

        result = torch.ops.aten._native_batch_norm_legit_functional(
            dinput,
            dweight,
            dbias,
            drunning_mean,
            drunning_var,
            True,
            0.1,
            1e-5,
        )

        self.assertEqual(len(result), 5)
        expected_placements = (Shard(1), Shard(0), Shard(0), Shard(0), Shard(0))
        for output, placements in zip(result, expected_placements):
            self.assertEqual(output.placements, (placements,))
        for actual, expected_tensor in zip(result, expected):
            self.assertEqual(actual.full_tensor(), expected_tensor)

    @with_comms
    def test_batch_norm_no_update(self):
        # Eval-mode batch_norm of the training IR. It had no strategy, and its
        # decomposition calls aten.empty, so DecompShardingStrategy failed too.
        if self.device_type != "cpu":
            # The eager kernel (CompositeExplicitAutograd) always calls
            # batch_norm_cpu, so the op only runs on CPU tensors.
            self.skipTest("aten._batch_norm_no_update only has a CPU kernel")
        device_mesh = self.build_device_mesh()
        C = 2 * self.world_size
        input = torch.randn(3, C, 3, 3, device=self.device_type)
        weight = torch.rand(C, device=self.device_type) + 0.5
        bias = torch.randn(C, device=self.device_type)
        running_mean = torch.randn(C, device=self.device_type)
        running_var = torch.rand(C, device=self.device_type) + 0.5
        op = torch.ops.aten._batch_norm_no_update.default
        expected = op(input, weight, bias, running_mean, running_var, 0.1, 1e-5)

        for input_placement, channel_placement, expected_out in (
            (Shard(1), Shard(0), Shard(1)),
            (Shard(0), Replicate(), Replicate()),
        ):
            dinput = distribute_tensor(input, device_mesh, [input_placement])
            dchannel = [
                distribute_tensor(t, device_mesh, [channel_placement])
                for t in (weight, bias, running_mean, running_var)
            ]
            result = op(dinput, *dchannel, 0.1, 1e-5)
            self.assertEqual(len(result), 4)
            self.assertEqual(result[0].placements, (expected_out,))
            for actual, expected_tensor in zip(result, expected):
                self.assertEqual(actual.full_tensor(), expected_tensor)

    @with_comms
    def test_auto_registered_explicit_out_variant(self):
        self.assertNotIn("out", torch.ops.aten.max.dim_max._schema.overload_name)
        self.assertTrue(
            any(
                argument.is_out
                for argument in torch.ops.aten.max.dim_max._schema.arguments
            )
        )
        self.assertIn(
            torch.ops.aten.max.dim_max,
            DTensor._op_dispatcher.sharding_propagator.op_single_dim_strategy_funcs,
        )
        device_mesh = self.build_device_mesh()
        input = torch.arange(
            8 * 4, device=self.device_type, dtype=torch.float32
        ).reshape(8, 4)
        expected_values, expected_indices = torch.max(input, dim=1)

        dinput = distribute_tensor(input, device_mesh, [Shard(0)])
        dvalues = distribute_tensor(
            torch.empty_like(expected_values), device_mesh, [Shard(0)]
        )
        dindices = distribute_tensor(
            torch.empty_like(expected_indices), device_mesh, [Shard(0)]
        )

        result = torch.max(dinput, dim=1, out=(dvalues, dindices))

        self.assertIs(result[0], dvalues)
        self.assertIs(result[1], dindices)
        self.assertEqual(dvalues.placements, (Shard(0),))
        self.assertEqual(dindices.placements, (Shard(0),))
        self.assertEqual(dvalues.full_tensor(), expected_values)
        self.assertEqual(dindices.full_tensor(), expected_indices)

    def test_detach(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        tensor_to_detach = torch.randn(12, 8, requires_grad=True)
        mat = distribute_tensor(tensor_to_detach, device_mesh, shard_spec)
        detached_mat = mat.detach()
        self.assertFalse(detached_mat is mat)

    def test_detach_inplace_inference_mode(self):
        # Under inference_mode, autograd does not intercept detach_, so the
        # call falls through to DTensor's dispatcher. Ensure aten.detach_ has a
        # registered sharding strategy and propagates the input spec.
        device_mesh = self.build_device_mesh()
        for spec in ([Shard(0)], [Replicate()]):
            mat = distribute_tensor(torch.randn(12, 8), device_mesh, spec)
            with torch.inference_mode():
                out = torch.ops.aten.detach_(mat)
            self.assertTrue(out is mat)
            self.assertEqual(out.placements, tuple(spec))

    def test_clone(self):
        device_mesh = self.build_device_mesh()
        specs = [[Replicate()], [Shard(0)]]
        tensor_to_clone = torch.randn(12, 8, requires_grad=True)
        for spec in specs:
            mat = distribute_tensor(tensor_to_clone, device_mesh, spec)
            cloned_mat = mat.clone()
            self.assertFalse(cloned_mat is mat)
            self.assertEqual(cloned_mat.to_local(), mat.to_local())

    def test_copy_(self):
        device_mesh = DeviceMesh(self.device_type, list(range(self.world_size)))

        # basic test
        src_tensor = torch.randn((12, 12))
        dst_tensor = torch.zeros(12, 12)
        src_specs = [[Replicate()], [Shard(0)]]
        dst_specs = [[Replicate()], [Shard(0)]]
        for dst_spec, src_spec in zip(dst_specs, src_specs):
            src_dtensor = distribute_tensor(src_tensor, device_mesh, dst_spec)
            dst_dtensor = distribute_tensor(dst_tensor, device_mesh, src_spec)
            dst_dtensor.copy_(src_dtensor)
            dst_tensor.copy_(src_tensor)
            self.assertEqual(dst_dtensor.full_tensor(), dst_tensor)

        # simple broadcasting
        src_tensor = torch.randn((128,))
        dst_tensor = torch.zeros(128, 128)
        src_specs = [[Replicate()], [Shard(0)]]
        dst_specs = [[Replicate()], [Shard(1)]]
        for dst_spec, src_spec in zip(dst_specs, src_specs):
            src_dtensor = distribute_tensor(src_tensor, device_mesh, src_spec)
            dst_dtensor = distribute_tensor(dst_tensor, device_mesh, dst_spec)
            dst_dtensor.copy_(src_dtensor)
            dst_tensor.copy_(src_tensor)
            self.assertEqual(dst_dtensor.full_tensor(), dst_tensor)

        # The src specs in this case are designed to not be compatible with the dst_specs, redistribute should happen
        src_tensor = torch.randn((64, 1))
        dst_tensor = torch.zeros(16, 32, 64, 128)
        src_specs = [[Shard(1)], [Shard(1)], [Shard(1)], [Shard(1)]]
        dst_specs = [[Replicate()], [Shard(0)], [Shard(1)], [Shard(2)]]
        for dst_spec, src_spec in zip(dst_specs, src_specs):
            src_dtensor = distribute_tensor(src_tensor, device_mesh, src_spec)
            dst_dtensor = distribute_tensor(dst_tensor, device_mesh, dst_spec)
            dst_dtensor.copy_(src_dtensor)
            dst_tensor.copy_(src_tensor)
            self.assertEqual(dst_dtensor.full_tensor(), dst_tensor)

        # as a pointwise op, need to keep Partial placements without redistribute
        src_tensor = torch.randn((64, 1))
        dst_tensor = torch.zeros(16, 32, 64, 128)
        src_specs = [[Partial()]]
        dst_specs = [[Partial()]]
        for dst_spec, src_spec in zip(dst_specs, src_specs):
            src_dtensor = DTensor.from_local(src_tensor, device_mesh, src_spec)
            dst_dtensor = DTensor.from_local(dst_tensor, device_mesh, dst_spec)
            dst_dtensor.copy_(src_dtensor)
            dst_tensor.copy_(src_tensor)
            self.assertEqual(dst_dtensor.placements, (Partial(),))
            self.assertEqual(dst_dtensor._local_tensor, dst_tensor)

        # test that copy_ preserves any Partial type, not just sum/avg
        for reduce_op in ["max", "min"]:
            src_tensor = torch.randn((64, 1))
            dst_tensor = torch.zeros(16, 32, 64, 128)
            partial_placement = Partial(reduce_op)
            src_dtensor = DTensor.from_local(
                src_tensor, device_mesh, [partial_placement]
            )
            dst_dtensor = DTensor.from_local(
                dst_tensor, device_mesh, [partial_placement]
            )
            dst_dtensor.copy_(src_dtensor)
            dst_tensor.copy_(src_tensor)
            self.assertEqual(dst_dtensor.placements, (partial_placement,))
            self.assertEqual(dst_dtensor._local_tensor, dst_tensor)

    def test_contiguous(self):
        device_mesh = self.build_device_mesh()
        tensor = torch.rand(3, 5, 6, requires_grad=True)
        sharding = [Shard(0)]
        dist_tensor = DTensor.from_local(tensor, device_mesh, sharding)
        self.assertTrue(dist_tensor.is_contiguous())
        # shard on dim 0 should not change stride (30, 6, 1)
        self.assertEqual(dist_tensor.stride(), tensor.stride())

        new_dt = dist_tensor.transpose(0, 2)
        self.assertFalse(new_dt.is_contiguous())
        self.assertFalse(new_dt.to_local().is_contiguous())
        # check stride
        self.assertEqual(new_dt.stride(), (1, 6, 30))

        new_dt = new_dt.contiguous()
        self.assertTrue(new_dt.is_contiguous())
        self.assertTrue(new_dt.to_local().is_contiguous())
        # check stride
        self.assertEqual(dist_tensor.stride(), tensor.stride())

        # check backward
        new_dt.to_local().sum().backward()
        self.assertEqual(tensor.grad, torch.ones(3, 5, 6))

    def test_inplace_op(self):
        mesh = self.build_device_mesh()
        input_tensor = torch.randn((12, 3), device=self.device_type)
        dt_to_add = distribute_tensor(input_tensor, mesh, [Shard(0)])
        dt_to_mul = dt_to_add.clone()
        expected_add_dt = dt_to_add.clone() + 3
        add_res = dt_to_add.add_(3)
        expected_mul_dt = dt_to_mul.clone() * 3
        mul_res = dt_to_mul.mul_(3)
        # inplace op should be the same instance before and after
        self.assertTrue(add_res is dt_to_add)
        self.assertEqual(add_res.to_local(), expected_add_dt.to_local())

        self.assertTrue(mul_res is dt_to_mul)
        self.assertEqual(mul_res.to_local(), expected_mul_dt.to_local())

        # test inplace op self and other dtensor with other specs
        # and make sure out spec not change
        shard_spec = [Shard(0)]
        partial_spec = [Partial()]
        dt_to_inplace_add = distribute_tensor(input_tensor, mesh, shard_spec)
        partial_grad = DTensor.from_local(torch.randn(12, 3), mesh, partial_spec)
        res = dt_to_inplace_add.add_(partial_grad)
        self.assertTrue(res is dt_to_inplace_add)
        self.assertTrue(res.placements == tuple(shard_spec))

    def test_op_out_variant(self):
        mesh = self.build_device_mesh()
        input_tensor = torch.randn((12, 3), device=self.device_type)
        sharded_dt_input = distribute_tensor(input_tensor, mesh, [Shard(0)])
        expected_dt = sharded_dt_input.clone() + 3
        sharded_dt_out = sharded_dt_input.clone()
        res = torch.add(sharded_dt_input, 3, out=sharded_dt_out)
        # op out variant should be the same instance before and after
        self.assertTrue(res is sharded_dt_out)
        self.assertEqual(sharded_dt_out.to_local(), expected_dt.to_local())

        # test op out variant with other spec and make sure out spec not change
        replica_spec = [Replicate()]
        replicate_out = distribute_tensor(input_tensor, mesh, replica_spec)
        expected_dt = replicate_out.clone() + 3
        res = torch.add(sharded_dt_input, 3, out=replicate_out)
        self.assertTrue(res is replicate_out)
        self.assertTrue(res.placements == tuple(replica_spec))
        self.assertEqual(replicate_out.to_local(), expected_dt.to_local())

    def test_eye_out_sharded_rejected(self):
        mesh = self.build_device_mesh()
        input_size = (8, 8)

        for placement in (Shard(0), Shard(1)):
            local_size = list(input_size)
            local_size[placement.dim] //= self.world_size
            local_tensor = torch.empty(*local_size, device=self.device_type)
            dtensor = DTensor.from_local(
                local_tensor,
                mesh,
                [placement],
                shape=torch.Size(input_size),
                stride=(input_size[1], 1),
            )

            with self.assertRaisesRegex(RuntimeError, "no valid sharding strategy"):
                torch.eye(input_size[0], input_size[1], out=dtensor)

    def test_empty_like(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        input_tensor = torch.randn(4, 8, requires_grad=True)
        dist_tensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)
        empty_like_dt = torch.empty_like(dist_tensor)
        # empty is not deterministic, so we only check that the shard propagation worked
        self.assertEqual((4, 8), empty_like_dt.to_local().shape)

    def test_meta_init_partial(self):
        device_mesh = self.build_device_mesh()
        partial_spec = [Partial()]

        class ToyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "scalar_buffer", torch.tensor(0.0, dtype=torch.float32)
                )

        with torch.device("meta"):
            module = ToyModule()
            module._buffers["scalar_buffer"] = DTensor.from_local(
                module.scalar_buffer,
                device_mesh=device_mesh,
                placements=partial_spec,
            )
        module.to_empty(device=None)

        # check that to_empty preserves partial
        self.assertEqual(module.scalar_buffer.placements, (Partial(),))

    def test_fill_inplace(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        input_tensor = torch.randn(4, 8, requires_grad=True)
        dist_tensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)
        full_like_dt = torch.fill_(dist_tensor, 42.0)
        full_expected = torch.full((4, 8), 42.0)
        self.assertEqual(full_expected, full_like_dt.to_local())
        self.assertEqual(full_expected, dist_tensor.to_local())

    def test_full_like(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        input_tensor = torch.randn(4, 8, requires_grad=True)
        dist_tensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)
        full_like_dt = torch.full_like(dist_tensor, 42.0)
        full_expected = torch.full((4, 8), 42.0)
        self.assertEqual(full_expected, full_like_dt.to_local())

    def test_ones_like(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        input_tensor = torch.randn(4, 8, requires_grad=True)
        dist_tensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)
        ones_like_dt = torch.ones_like(dist_tensor)
        ones_expected = torch.ones(4, 8)
        self.assertEqual(ones_expected, ones_like_dt.to_local())

    def test_ones_like_partial_sum(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Partial()]

        input_tensor = torch.randn(4, 8, requires_grad=True)
        dist_tensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)
        if not (dist_tensor.shape == (4, 8)):
            raise AssertionError(f"Expected shape (4, 8), got {dist_tensor.shape}")

        comm_mode = CommDebugMode()
        with comm_mode:
            ones_like_dt = torch.ones_like(dist_tensor)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(ones_like_dt.placements, (Replicate(),))
        ones_expected = torch.ones(dist_tensor.shape)
        self.assertEqual(ones_expected, ones_like_dt.full_tensor())

    def test_fill_inplace_partial(self):
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn(4, 8, device=self.device_type)

        # Every rank writes the same value, so a pending sum would give the
        # value times the size of the Partial mesh dims. fill_ is in-place, so
        # it cannot reduce first.
        dist_tensor = DTensor.from_local(input_tensor.clone(), device_mesh, [Partial()])
        with self.assertRaisesRegex(RuntimeError, "nonzero value.*full_like"):
            torch.fill_(dist_tensor, 8)

        # A zero fill is exact under sum (like zero_).
        dist_tensor = DTensor.from_local(input_tensor.clone(), device_mesh, [Partial()])
        torch.fill_(dist_tensor, 0)
        self.assertEqual(dist_tensor.placements, (Partial(),))
        self.assertEqual(
            dist_tensor.full_tensor(),
            torch.zeros(dist_tensor.shape, device=self.device_type),
        )

        # A Partial("sum") over a size-1 mesh dim sums one value, so any fill
        # is exact.
        mesh_2d = init_device_mesh(self.device_type, (1, self.world_size))
        dist_tensor = DTensor.from_local(
            input_tensor.clone(), mesh_2d, [Partial(), Shard(0)]
        )
        torch.fill_(dist_tensor, 8)
        self.assertEqual(dist_tensor.placements, (Partial(), Shard(0)))
        self.assertEqual(
            dist_tensor.full_tensor(),
            torch.full(dist_tensor.shape, 8.0, device=self.device_type),
        )

        for reduce_op in ("avg", "max", "min"):
            dist_tensor = DTensor.from_local(
                input_tensor.clone(), device_mesh, [Partial(reduce_op)]
            )
            torch.fill_(dist_tensor, 8)
            self.assertEqual(dist_tensor.placements, (Partial(reduce_op),))
            self.assertEqual(
                dist_tensor.full_tensor(),
                torch.full(dist_tensor.shape, 8.0, device=self.device_type),
            )

        # Python complex fill values work (the value is not hashed into the
        # sharding cache key), including a zero fill of a pending sum.
        complex_tensor = torch.randn(
            4, 4, dtype=torch.complex64, device=self.device_type
        )
        dist_tensor = distribute_tensor(complex_tensor, device_mesh, [Shard(0)])
        dist_tensor.fill_(1 + 2j)
        self.assertEqual(dist_tensor.placements, (Shard(0),))
        self.assertEqual(
            dist_tensor.full_tensor(), torch.full_like(complex_tensor, 1 + 2j)
        )
        dist_tensor = DTensor.from_local(
            complex_tensor.clone(), device_mesh, [Partial()]
        )
        dist_tensor.fill_(0j)
        self.assertEqual(dist_tensor.placements, (Partial(),))
        self.assertEqual(dist_tensor.full_tensor(), torch.zeros_like(complex_tensor))
        with self.assertRaisesRegex(RuntimeError, "nonzero value"):
            dist_tensor.fill_(1 + 2j)

    def test_view_dtype_partial(self):
        device_mesh = self.build_device_mesh()
        # Each rank holds different negative values in the same column, so an
        # integer max/min over the reinterpreted bits would pick the wrong one.
        full = -torch.arange(
            1.0, 2 * self.world_size + 1, device=self.device_type
        ).reshape(2 * self.world_size, 1)
        full = torch.cat([full, -full], dim=1)
        dt = distribute_tensor(full, device_mesh, [Shard(0)])
        # Reinterpreting bits commutes with no reduction (negative floats
        # reverse the integer order, so not even max/min). view is a view, so
        # it cannot reduce first (the result would not alias the input): it
        # raises and asks for a redistribution instead.
        for partial, reduce_op, expected in (
            (dt.sum(0), "sum", full.sum(0)),
            (dt.amax(0), "max", full.amax(0)),
            (dt.amin(0), "min", full.amin(0)),
        ):
            self.assertEqual(partial.placements, (Partial(reduce_op),))
            # Same element size as float32, but still a different dtype.
            with self.assertRaisesRegex(
                RuntimeError, "Partial reduction.*require redistributing"
            ):
                partial.view(torch.int32)
            result = partial.redistribute(device_mesh, [Replicate()]).view(torch.int32)
            self.assertEqual(result.placements, (Replicate(),))
            self.assertEqual(result.full_tensor(), expected.view(torch.int32))
            # Same dtype is a plain view, so the pending reduction is kept.
            with CommDebugMode() as comm_mode:
                same = partial.view(torch.float32)
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(same.placements, (Partial(reduce_op),))
            self.assertEqual(same.full_tensor(), expected)

    def test_view_dtype_last_dim_shard(self):
        device_mesh = self.build_device_mesh()
        ws = self.world_size

        def make_input(shape, dtype):
            if dtype == torch.int8:
                return torch.randint(
                    -128, 128, shape, dtype=dtype, device=self.device_type
                )
            return torch.randn(shape, dtype=dtype, device=self.device_type)

        # A different element size rescales the last dim on each rank
        # separately, which matches the global chunking only when both the
        # input and the output last dim are evenly sharded.
        for shape, dtype, new_dtype in (
            ((4, 4 * ws), torch.float32, torch.int8),  # even, smaller dtype
            ((4 * ws,), torch.float32, torch.int8),  # 1-D, even
            ((4, 4 * ws), torch.int8, torch.float32),  # even, larger dtype
        ):
            x = make_input(shape, dtype)
            dt = distribute_tensor(x, device_mesh, [Shard(len(shape) - 1)])
            with CommDebugMode() as comm_mode:
                out = dt.view(new_dtype)
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(out.placements, (Shard(len(shape) - 1),))
            # Compare the bits: viewed back, the result must equal the input.
            self.assertEqual(out.full_tensor().view(dtype), x, atol=0, rtol=0)
            # The result aliases the input.
            out.zero_()
            self.assertEqual(dt.full_tensor(), torch.zeros_like(x), atol=0, rtol=0)

        # Otherwise the view would have to gather the last dim first, which
        # breaks aliasing, so it raises.
        for shape, dtype, new_dtype in (
            # uneven input: local int8 widths no longer match the chunking
            ((4, ws + 1), torch.float32, torch.int8),
            # uneven output: fewer int8 elements per rank than the ratio
            ((4, 4), torch.int8, torch.float32),
            ((4, 4 * ws - 4), torch.int8, torch.float32),
        ):
            x = make_input(shape, dtype)
            dt = distribute_tensor(x, device_mesh, [Shard(1)])
            with self.assertRaisesRegex(
                RuntimeError, "not evenly sharded.*require redistributing"
            ):
                dt.view(new_dtype)
            out = dt.redistribute(device_mesh, [Replicate()]).view(new_dtype)
            self.assertEqual(out.full_tensor().view(dtype), x, atol=0, rtol=0)

        # FSDP2 + TP layout: (_StridedShard(0, sf=tp), Shard(0)) has dp * tp
        # pieces, so a 1-D size-4 parameter on a 2x2 mesh is even and stays
        # sharded with no communication.
        if ws == 4:
            mesh_2d = init_device_mesh(self.device_type, (2, 2))
            placements = (_StridedShard(0, split_factor=2), Shard(0))
            x = torch.randn(4, device=self.device_type)
            dt = distribute_tensor(x, mesh_2d, placements)
            for new_dtype in (torch.uint8, torch.bfloat16):
                with CommDebugMode() as comm_mode:
                    out = dt.view(new_dtype)
                self.assertEqual(comm_mode.get_total_counts(), 0)
                self.assertEqual(out.placements, placements)
                self.assertEqual(
                    out.full_tensor().view(torch.float32), x, atol=0, rtol=0
                )

        # Other dims, and the last dim with the same element size, stay sharded.
        x = torch.randn(4, ws + 1, device=self.device_type)
        dt = distribute_tensor(x, device_mesh, [Shard(0)])
        self.assertEqual(dt.view(torch.int8).placements, (Shard(0),))
        self.assertEqual(dt.view(torch.int8).full_tensor(), x.view(torch.int8))
        dt = distribute_tensor(x, device_mesh, [Shard(1)])
        self.assertEqual(dt.view(torch.int32).placements, (Shard(1),))
        self.assertEqual(dt.view(torch.int32).full_tensor(), x.view(torch.int32))

    def test_zeros_like_partial_sum(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Partial()]

        input_tensor = torch.randn(4, 8, requires_grad=True)
        dist_tensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)
        if not (dist_tensor.shape == (4, 8)):
            raise AssertionError(f"Expected shape (4, 8), got {dist_tensor.shape}")

        comm_mode = CommDebugMode()
        with comm_mode:
            zeros_like_dt = torch.zeros_like(dist_tensor)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(zeros_like_dt.placements, (Replicate(),))
        zeros_expected = torch.zeros(dist_tensor.shape)
        self.assertEqual(zeros_expected, zeros_like_dt.full_tensor())

    def test_zero_inplace(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        input_tensor = torch.randn(4, 8, requires_grad=True)
        dist_tensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)
        zeros_like_dt = torch.zero_(dist_tensor)
        zeros_expected = torch.zeros(4, 8)
        self.assertEqual(zeros_expected, zeros_like_dt.to_local())
        self.assertEqual(zeros_expected, dist_tensor.to_local())

    def test_zeros_like(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        input_tensor = torch.randn(4, 8, requires_grad=True)
        dist_tensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)
        zeros_like_dt = torch.zeros_like(dist_tensor, dtype=torch.bfloat16)
        zeros_expected = torch.zeros(4, 8, dtype=torch.bfloat16)
        self.assertEqual(zeros_expected, zeros_like_dt.to_local())
        # make sure there is no side effect on the input tensor dtype
        self.assertEqual(dist_tensor.dtype, torch.float32)
        self.assertEqual(zeros_like_dt.dtype, torch.bfloat16)

    @skip_if_lt_x_gpu(4)
    def test_stack(self):
        mesh_2d = DeviceMesh(
            self.device_type, torch.arange(self.world_size).reshape(2, 2)
        )
        partial_replicate_placement = [Partial(), Replicate()]
        partial_placement = [Partial(), Partial()]

        partial_replicate_dt = DTensor.from_local(
            torch.randn(4, 8), mesh_2d, partial_replicate_placement
        )
        partial_dt = DTensor.from_local(torch.randn(4, 8), mesh_2d, partial_placement)

        stack_dt = torch.stack([partial_replicate_dt, partial_dt])
        self.assertEqual(stack_dt.placements, tuple(partial_placement))
        self.assertEqual(stack_dt.shape, (2, 4, 8))

        mesh_1d = DeviceMesh(self.device_type, torch.arange(self.world_size))
        # stack before/after shard dim
        global_input = torch.randn(8, 8)
        shard1_input = distribute_tensor(global_input, mesh_1d, [Shard(1)])
        cloned_shard1_input = shard1_input.clone()
        stack_shard1_dt = torch.stack([shard1_input, cloned_shard1_input])
        self.assertEqual(stack_shard1_dt.placements, (Shard(2),))
        self.assertEqual(stack_shard1_dt.shape, (2, 8, 8))
        self.assertEqual(
            stack_shard1_dt.full_tensor(), torch.stack([global_input, global_input])
        )

        stack_dim1_shard1_dt = torch.stack([shard1_input, cloned_shard1_input], dim=1)
        self.assertEqual(stack_dim1_shard1_dt.placements, (Shard(2),))
        self.assertEqual(stack_dim1_shard1_dt.shape, (8, 2, 8))
        self.assertEqual(
            stack_dim1_shard1_dt.full_tensor(),
            torch.stack([global_input, global_input], dim=1),
        )

        # stack with negative dim: dim=-1 inserts at the last position of the
        # output (ndim+1), so Shard(1) should stay Shard(1)
        stack_neg_dim_dt = torch.stack([shard1_input, cloned_shard1_input], dim=-1)
        self.assertEqual(stack_neg_dim_dt.placements, (Shard(1),))
        self.assertEqual(stack_neg_dim_dt.shape, (8, 8, 2))
        self.assertEqual(
            stack_neg_dim_dt.full_tensor(),
            torch.stack([global_input, global_input], dim=-1),
        )

    def test_stack_cache(self):
        device_mesh = self.build_device_mesh()

        shape = (4, 8)
        placements = [Replicate()]
        dtensor_list = []
        for _ in range(3):
            local_tensor = torch.randn(shape)
            dt = DTensor.from_local(local_tensor, device_mesh, placements)
            dtensor_list.append(dt)

        _ = torch.stack(dtensor_list)

        dtensor_list2 = []
        for _ in range(3):
            local_tensor = torch.randn(shape)
            dt = DTensor.from_local(local_tensor, device_mesh, placements)
            dtensor_list2.append(dt)

        def error(*args, **kwargs):
            raise AssertionError

        with unittest.mock.patch.object(
            ShardingPropagator, "_propagate_tensor_meta_non_cached", error
        ):
            _ = torch.stack(dtensor_list2)

    def test_equal(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        input_tensor_1 = torch.ones(4, 4)
        dist_tensor_1 = DTensor.from_local(input_tensor_1, device_mesh, shard_spec)

        # tensors are equal
        input_tensor_2 = torch.ones(4, 4)
        dist_tensor_2 = DTensor.from_local(input_tensor_2, device_mesh, shard_spec)

        eq_result = dist_tensor_1.equal(dist_tensor_2)
        self.assertTrue(eq_result)

        # tensors are different on some shards
        if self.rank == 0:
            input_tensor_2 = torch.ones(4, 4)
        else:
            input_tensor_2 = torch.randn(4, 4)
        dist_tensor_2 = DTensor.from_local(input_tensor_2, device_mesh, shard_spec)

        eq_result = dist_tensor_1.equal(dist_tensor_2)
        # equal op all reduces each shard's local result
        self.assertFalse(eq_result)
        self.assertTrue(dist_tensor_1.is_same_size(dist_tensor_2))

        # test if sharding are different
        replica_spec = [Replicate()]
        global_input = torch.ones(4 * self.world_size, 4)
        dist_tensor_3 = DTensor.from_local(
            global_input, device_mesh, replica_spec, run_check=False
        )

        self.assertTrue(dist_tensor_1.equal(dist_tensor_3))
        self.assertTrue(dist_tensor_1.is_same_size(dist_tensor_3))

        # test sharding difference with only some shards content difference
        self.assertFalse(dist_tensor_2.equal(dist_tensor_3))
        self.assertTrue(dist_tensor_1.is_same_size(dist_tensor_3))
        self.assertFalse(input_tensor_2.is_same_size(dist_tensor_3))

    def test_is_pinned(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        dt = DTensor.from_local(torch.ones(4, 4), device_mesh, shard_spec)
        self.assertFalse(dt.is_pinned())

    def _test_op(self, mesh, op_call, *args, **kwargs):
        out = op_call(*args, **kwargs)
        dtc = DTensorConverter(mesh, args, kwargs)
        for d_args, d_kwargs in dtc:
            self.assertTrue(dtc.successful())
            d_out = op_call(*d_args, **d_kwargs)
            self.assertEqual(d_out.full_tensor(), out)

    def test_new_full(self):
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        global_tensor = torch.randn(12, 8)
        placements = [[Shard(0)], [Replicate()]]
        for placement in placements:
            input_dt = distribute_tensor(global_tensor, device_mesh, placement)
            with comm_mode:
                new_full_diff_dt = input_dt.new_full((4, 8), 42.0)
                # new_full_diff_dt creates a replicated tensor, regardless of input_dt placement,
                # which should not trigger any communication.
                self.assertEqual(comm_mode.get_total_counts(), 0)
            new_full_diff_expected = torch.full((4, 8), 42.0)
            self.assertTrue(new_full_diff_dt.placements[0].is_replicate())
            self.assertEqual(new_full_diff_expected, new_full_diff_dt.to_local())

            with comm_mode:
                new_full_same_dt = input_dt.new_full((12, 8), 42.0)
                # new_full_same_dt creates a tensor with the same placement as input_dt,
                # which should not trigger any communication.
                self.assertEqual(comm_mode.get_total_counts(), 0)
            new_full_same_expected = torch.full((12, 8), 42.0)
            self.assertEqual(new_full_same_dt.placements, placement)
            self.assertEqual(new_full_same_expected, new_full_same_dt.full_tensor())

    def test_new_empty_strided(self):
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        shard_dim = 1
        placement = (Shard(shard_dim),)

        # output shape same as input shape, evenly sharded input -> output same sharding as input
        global_tensor = torch.randn(12, 8)
        input_dt = distribute_tensor(global_tensor, device_mesh, placement)
        self.assertTrue(input_dt.shape[shard_dim] % self.world_size == 0)
        with comm_mode:
            new_empty_strided_dt = input_dt.new_empty_strided((12, 8), (8, 1))
            self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(new_empty_strided_dt.placements, placement)
        self.assertEqual(
            new_empty_strided_dt._local_tensor.size(), (12, 8 // self.world_size)
        )
        self.assertEqual(
            new_empty_strided_dt._local_tensor.stride(), (8 // self.world_size, 1)
        )
        self.assertTrue(new_empty_strided_dt.contiguous() is new_empty_strided_dt)

        # output shape same as input shape, unevenly sharded input -> output follows input
        global_tensor = torch.randn(12, 7)
        input_dt = distribute_tensor(global_tensor, device_mesh, placement)
        self.assertTrue(input_dt.shape[shard_dim] % self.world_size != 0)
        with comm_mode:
            new_empty_strided_dt = input_dt.new_empty_strided((12, 7), (7, 1))
            self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(new_empty_strided_dt.placements, placement)
        self.assertEqual(
            new_empty_strided_dt._local_tensor.size(),
            input_dt._local_tensor.size(),
        )
        self.assertEqual(
            new_empty_strided_dt._local_tensor.stride(),
            input_dt._local_tensor.stride(),
        )

        # output shape different from input shape -> output replicated
        global_tensor = torch.randn(12, 8)
        input_dt = distribute_tensor(global_tensor, device_mesh, placement)
        with comm_mode:
            new_empty_strided_dt = input_dt.new_empty_strided((12, 4), (4, 1))
            self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(new_empty_strided_dt.placements, (Replicate(),))
        self.assertEqual(new_empty_strided_dt._local_tensor.size(), (12, 4))
        self.assertEqual(new_empty_strided_dt._local_tensor.stride(), (4, 1))

    def test_scatter(self):
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        # case 1 all replicate: input replicated, index/src replicated, output replicated
        global_indexs = [
            torch.tensor([[0, 1, 2, 0]]),
            torch.tensor([[0, 1, 2], [0, 1, 4]]),
        ]
        for scatter_dim in [0, 1]:
            srcs = [torch.arange(1, 11).reshape((2, 5)), 4]
            for global_src in srcs:
                global_input = torch.zeros(3, 5, dtype=torch.int64)
                global_index = global_indexs[scatter_dim]

                input_dt = distribute_tensor(
                    global_input.clone(), device_mesh, [Replicate()]
                )
                index_dt = distribute_tensor(global_index, device_mesh, [Replicate()])
                if isinstance(global_src, torch.Tensor):
                    src_dt = distribute_tensor(global_src, device_mesh, [Replicate()])
                else:
                    src_dt = global_src
                global_output = torch.scatter(
                    global_input, scatter_dim, global_index, global_src
                )
                with comm_mode:
                    output_dt = torch.scatter(input_dt, scatter_dim, index_dt, src_dt)

                self.assertEqual(comm_mode.get_total_counts(), 0)
                self.assertEqual(output_dt.placements, [Replicate()])
                self.assertEqual(output_dt.to_local(), global_output)

        # case 2 shard on a non-scatter dim: input/index/src and output all
        # sharded on dim 0, scatter performed along dim 1. This must run as a
        # purely local op with no communication.
        shard_dim, scatter_dim = 0, 1
        rows = self.world_size * 2
        global_input = torch.zeros(rows, 5, dtype=torch.int64)
        # deterministic index so every spawned rank builds the same tensor
        global_index = torch.arange(rows * 3).reshape(rows, 3) % 5
        srcs = [torch.arange(1, rows * 3 + 1).reshape((rows, 3)), 4]
        for global_src in srcs:
            global_output = torch.scatter(
                global_input, scatter_dim, global_index, global_src
            )
            input_dt = distribute_tensor(
                global_input.clone(), device_mesh, [Shard(shard_dim)]
            )
            index_dt = distribute_tensor(global_index, device_mesh, [Shard(shard_dim)])
            if isinstance(global_src, torch.Tensor):
                src_dt = distribute_tensor(global_src, device_mesh, [Shard(shard_dim)])
            else:
                src_dt = global_src
            with comm_mode:
                output_dt = torch.scatter(input_dt, scatter_dim, index_dt, src_dt)

            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(output_dt.placements, [Shard(shard_dim)])
            self.assertEqual(output_dt.full_tensor(), global_output)

        # case 3 src larger than index on the shard dim: sharding src to match
        # index would misalign boundaries, so the sharded strategy must not be
        # offered and the op falls back to replicate. Result must stay correct.
        global_input = torch.zeros(rows, 5, dtype=torch.int64)
        global_index = torch.arange(rows * 3).reshape(rows, 3) % 5
        global_src = torch.arange(1, (rows + 2) * 3 + 1).reshape((rows + 2, 3))
        global_output = torch.scatter(
            global_input, scatter_dim, global_index, global_src
        )
        input_dt = distribute_tensor(
            global_input.clone(), device_mesh, [Shard(shard_dim)]
        )
        index_dt = distribute_tensor(global_index, device_mesh, [Shard(shard_dim)])
        src_dt = distribute_tensor(global_src, device_mesh, [Replicate()])
        output_dt = torch.scatter(input_dt, scatter_dim, index_dt, src_dt)
        # the sharded strategy is not offered, so the op falls back to replicate
        self.assertEqual(output_dt.placements, [Replicate()])
        self.assertEqual(output_dt.full_tensor(), global_output)

    def test_gather(self):
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        # case 1 all replicate: input replicated, index replicated, output replicated
        global_input = torch.randn(12, 8, 16)
        global_index = torch.randint(8, (4, 4, 8))
        input_dt = distribute_tensor(global_input, device_mesh, [Replicate()])
        index_dt = distribute_tensor(global_index, device_mesh, [Replicate()])
        for gather_dim in [0, 1, 2]:
            global_output = torch.gather(global_input, gather_dim, global_index)
            with comm_mode:
                output_dt = torch.gather(input_dt, gather_dim, index_dt)
                self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(output_dt.placements, [Replicate()])
            self.assertEqual(output_dt.to_local(), global_output)

        # case 2 input sharding: input sharded, index replicated, output mask partial
        # only works when index has size 1 on the gather dimension and
        # input is sharded on the gather dimension
        from torch.distributed.tensor.placement_types import _MaskPartial

        gather_dim = 1
        global_input = torch.randn(12, 8, 16)
        global_index = torch.randint(8, (4, 1, 8))
        global_output = torch.gather(global_input, gather_dim, global_index)
        input_dt = distribute_tensor(global_input, device_mesh, [Shard(gather_dim)])
        index_dt = distribute_tensor(global_index, device_mesh, [Replicate()])
        with comm_mode:
            output_dt = torch.gather(input_dt, gather_dim, index_dt)
            self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertIsInstance(output_dt.placements[0], _MaskPartial)
        self.assertEqual(output_dt.full_tensor(), global_output)

        # case 3 index sharding: input replicated, index sharded, output sharded
        # only works when the sharding dimension is the gather dimension
        global_input = torch.randn(12, 8, 16)
        global_index = torch.randint(8, (4, 4, 8))
        for gather_dim in range(len(global_index.shape)):
            input_dt = distribute_tensor(global_input, device_mesh, [Replicate()])
            index_dt = distribute_tensor(global_index, device_mesh, [Shard(gather_dim)])
            global_output = torch.gather(global_input, gather_dim, global_index)
            with comm_mode:
                output_dt = torch.gather(input_dt, gather_dim, index_dt)
                self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(output_dt.placements, [Shard(gather_dim)])
            self.assertEqual(output_dt.full_tensor(), global_output)

    @serialTest()  # heavy combinatorial _test_op calls, serialize to avoid OOM
    def test_index(self):
        meshes = [
            self.build_device_mesh(),  # 1D mesh
            # TODO(@azzolini): un-comment when DTensorConverter supports N-D mesh
            # DeviceMesh(self.device_type, torch.arange(self.world_size).reshape(2, -1)), # 2D mesh
        ]
        for mesh in meshes:
            self._test_op(
                mesh,
                lambda x, y: x[y],
                torch.randn(16, 32, 16),
                torch.randint(5, (4, 8)),
            )
            self._test_op(
                mesh,
                lambda x, y: x.index_select(1, y),
                torch.randn(16, 32, 16),
                torch.randint(5, (4,)),
            )
            self._test_op(
                mesh,
                lambda x, y: x.index_select(0, y),
                torch.randn(16, 32, 16),
                torch.randint(5, (4,)),
            )
            self._test_op(
                mesh,
                lambda x, y: x[y],
                torch.randn(16, 32, 16),
                torch.randint(5, (12,)),
            )
            self._test_op(
                mesh,
                lambda x, y: x[:, y],
                torch.randn(16, 32, 16),
                torch.randint(5, (4, 8)),
            )
            self._test_op(
                mesh,
                lambda x, y: x[..., y],
                torch.randn(16, 32, 16),
                torch.randint(5, (4, 12)),
            )
            self._test_op(
                mesh,
                lambda x, y: x[..., y],
                torch.randn(16, 32, 16),
                torch.randint(5, (4, 8, 16)),
            )
            self._test_op(
                mesh,
                lambda x, y, z: x[z, y],
                torch.randn(16, 32, 16),
                torch.randint(5, (12, 8, 12)),
                torch.randint(2, (12, 8, 12)),
            )
            # Commented out to fix distributed CI timeout: each 3-tensor call
            # generates 40-80 sharding combinations via itertools.product,
            # causing combinatorial explosion.
            # self._test_op(
            #     mesh,
            #     lambda x, y, z: x[z, :, y],
            #     torch.randn(16, 32, 16),
            #     torch.randint(5, (12, 8, 12)),
            #     torch.randint(2, (12, 8, 12)),
            # )
            # self._test_op(
            #     mesh,
            #     lambda x, y, z: x[:, z, :, y],
            #     torch.randn(16, 32, 16, 12),
            #     torch.randint(5, (12, 8, 12)),
            #     torch.randint(2, (12, 8, 12)),
            # )
            # broadcast in inner dimensions
            self._test_op(
                mesh,
                lambda x, y, z: x[:, z, :, y],
                torch.randn(16, 32, 16, 12),
                torch.randint(5, (12, 8, 12)),
                torch.randint(2, (12, 1, 12)),
            )
            # Commented out to fix distributed CI timeout: each 3-tensor call
            # generates 40-80 sharding combinations via itertools.product,
            # causing combinatorial explosion.
            # # implicit (left-padded) broadcast
            # self._test_op(
            #     mesh,
            #     lambda x, y, z: x[:, z, :, y],
            #     torch.randn(16, 32, 16, 12),
            #     torch.randint(5, (12, 8, 12)),
            #     torch.randint(2, (8, 12)),
            # )
            # self._test_op(
            #     mesh,
            #     lambda x, y, z: x[z, y, :, :],
            #     torch.randn(16, 32, 16, 12),
            #     torch.randint(2, (8, 12)),
            #     torch.randint(5, (12, 8, 12)),
            # )
            # self._test_op(
            #     mesh,
            #     lambda x, y, z: x[z, :, y, :],
            #     torch.randn(16, 32, 16, 12),
            #     torch.randint(2, (8, 12)),
            #     torch.randint(5, (12, 8, 12)),
            # )
            # self._test_op(
            #     mesh,
            #     lambda x, y, z: x[z, :, :, y],
            #     torch.randn(16, 32, 16, 12),
            #     torch.randint(2, (8, 1)),
            #     torch.randint(5, (12, 8, 12)),
            # )

    def test_index_put_scalar(self):
        device_mesh = init_device_mesh(self.device_type, (2, self.world_size // 2))
        global_input = torch.randn(2, 4, 8, device=self.device_type)
        global_index = [
            torch.randint(global_input.shape[i], size=(), device=self.device_type)
            for i in range(3)
        ]
        global_value = torch.randn(size=(), device=self.device_type)
        value_dt = distribute_tensor(
            global_value, device_mesh, [Replicate(), Replicate()]
        )
        placement_choice_pool = [Shard(0), Shard(1), Replicate()]
        for i in placement_choice_pool:
            for j in placement_choice_pool:
                input_dt = distribute_tensor(global_input, device_mesh, [i, j])
                ref = torch.index_put(global_input, global_index, global_value)
                output_dt = torch.index_put(input_dt, global_index, value_dt)
                if not isinstance(output_dt, DTensor):
                    raise AssertionError(f"Expected DTensor, got {type(output_dt)}")
                # for value is a scalar case, output placement must be replicate
                self.assertEqual(output_dt.placements, (Replicate(), Replicate()))
                self.assertEqual(output_dt.full_tensor(), ref)

    def test_index_put_tensor(self):
        device_mesh = init_device_mesh(self.device_type, (2, self.world_size // 2))
        global_input = torch.randn(2, 4, 8, device=self.device_type)
        global_index = [
            torch.randint(global_input.shape[0], size=(), device=self.device_type)
        ]
        global_value = torch.zeros([4, 8], device=self.device_type)
        value_dt = distribute_tensor(global_value, device_mesh, [Shard(1), Replicate()])
        input_dt = distribute_tensor(global_input, device_mesh, [Shard(0), Replicate()])
        for accumulate in [True, False]:
            ref = torch.index_put(global_input, global_index, global_value, accumulate)
            output_dt = torch.index_put(input_dt, global_index, value_dt, accumulate)
            if not isinstance(output_dt, DTensor):
                raise AssertionError(f"Expected DTensor, got {type(output_dt)}")
            # Output should be sharded on non-indexed dims (dim 1 or 2).
            # The exact placement depends on cost-based strategy selection.
            for p in output_dt.placements:
                if isinstance(p, Shard):
                    self.assertIn(p.dim, [1, 2])
            self.assertEqual(output_dt.full_tensor(), ref)

    @with_comms
    def test_index_put_backward(self):
        """Test that index_put backward produces DTensor gradients."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))

        global_input = torch.randn(4, 4, device=self.device_type)
        global_value = torch.randn(2, device=self.device_type)
        idx0 = torch.tensor([0, 2], device=self.device_type)
        idx1 = torch.tensor([1, 3], device=self.device_type)

        input_dt = distribute_tensor(global_input, device_mesh, [Replicate()])
        value_dt = distribute_tensor(global_value, device_mesh, [Replicate()])
        idx0_dt = distribute_tensor(idx0, device_mesh, [Replicate()])
        idx1_dt = distribute_tensor(idx1, device_mesh, [Replicate()])

        input_dt.requires_grad_()
        value_dt.requires_grad_()

        output_dt = torch.index_put(
            input_dt,
            [idx0_dt, idx1_dt],
            value_dt,
            accumulate=False,
        )

        output_dt.sum().backward()

        self.assertIsInstance(input_dt.grad, DTensor)
        self.assertIsInstance(value_dt.grad, DTensor)

        expected_input_grad = torch.ones_like(global_input)
        expected_input_grad[0, 1] = 0
        expected_input_grad[2, 3] = 0
        expected_value_grad = torch.ones_like(global_value)

        self.assertEqual(input_dt.grad.full_tensor(), expected_input_grad)
        self.assertEqual(value_dt.grad.full_tensor(), expected_value_grad)

    def test_index_put_requires_replicated_index(self):
        """Test that index_put correctly replicates sharded indices."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        global_input = torch.randn(4, 8, device=self.device_type)
        global_value = torch.zeros([8], device=self.device_type)

        # Create sharded index - should be redistributed to replicated
        idx_tensor = torch.tensor([0, 1], device=self.device_type)
        idx_dt = distribute_tensor(idx_tensor, device_mesh, [Shard(0)])

        input_dt = distribute_tensor(global_input, device_mesh, [Replicate()])
        value_dt = distribute_tensor(global_value, device_mesh, [Replicate()])

        # The op should work - index gets redistributed to replicated internally
        ref = torch.index_put(global_input, [idx_tensor], global_value)
        output_dt = torch.index_put(input_dt, [idx_dt], value_dt)
        self.assertEqual(output_dt.full_tensor(), ref)

    def test_index_put_no_shard_on_indexed_dim(self):
        """Test that index_put output is not sharded on indexed dims."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        global_input = torch.randn(4, 8, device=self.device_type)
        global_value = torch.zeros([8], device=self.device_type)
        global_index = [torch.tensor(0, device=self.device_type)]

        # Shard input on indexed dim 0
        input_dt = distribute_tensor(global_input, device_mesh, [Shard(0)])
        value_dt = distribute_tensor(global_value, device_mesh, [Replicate()])

        ref = torch.index_put(global_input, global_index, global_value)
        output_dt = torch.index_put(input_dt, global_index, value_dt)

        # Verify output is not sharded on the indexed dim (dim 0)
        for p in output_dt.placements:
            if isinstance(p, Shard):
                self.assertNotEqual(
                    p.dim, 0, "Output should not be sharded on indexed dim"
                )
        self.assertEqual(output_dt.full_tensor(), ref)

    def test_index_put_partial_numerics(self):
        """Test index_put with Partial placements produces correct numerics."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        global_input = torch.randn(4, 8, device=self.device_type)
        global_index = [torch.tensor(1, device=self.device_type)]
        global_value = torch.randn(8, device=self.device_type)

        # Create Partial tensors - each rank has partial sum
        local_input = global_input / self.world_size
        local_value = global_value / self.world_size
        input_dt = DTensor.from_local(
            local_input, device_mesh, [Partial()], run_check=False
        )
        value_dt = DTensor.from_local(
            local_value, device_mesh, [Partial()], run_check=False
        )

        for accumulate in [True, False]:
            ref = torch.index_put(global_input, global_index, global_value, accumulate)
            output_dt = torch.index_put(input_dt, global_index, value_dt, accumulate)
            self.assertIsInstance(output_dt, DTensor)
            self.assertEqual(output_dt.placements, (Partial(),))
            self.assertEqual(output_dt.full_tensor(), ref)

    def test_index_put_duplicated_indices(self):
        """Test index_put with duplicated indices for both accumulate modes."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        global_input = torch.zeros(4, 8, device=self.device_type)
        # Duplicated indices - index 1 appears twice
        idx_tensor = torch.tensor([1, 1, 2], device=self.device_type)
        global_index = [idx_tensor]
        global_value = torch.ones(3, 8, device=self.device_type)

        # Shard on non-indexed dim, index must be replicated
        input_dt = distribute_tensor(global_input, device_mesh, [Shard(1)])
        idx_dt = distribute_tensor(idx_tensor, device_mesh, [Replicate()])
        value_dt = distribute_tensor(global_value, device_mesh, [Shard(1)])

        # accumulate=False: last write wins (non-deterministic with duplicates, but
        # since values are the same, result is deterministic)
        ref_no_accum = torch.index_put(
            global_input, global_index, global_value, accumulate=False
        )
        output_no_accum = torch.index_put(
            input_dt, [idx_dt], value_dt, accumulate=False
        )
        self.assertEqual(output_no_accum.full_tensor(), ref_no_accum)

        # accumulate=True: values are added (index 1 gets 2x the value)
        ref_accum = torch.index_put(
            global_input, global_index, global_value, accumulate=True
        )
        output_accum = torch.index_put(input_dt, [idx_dt], value_dt, accumulate=True)
        self.assertEqual(output_accum.full_tensor(), ref_accum)

    def test_index_put_broadcast_values(self):
        """Test index_put where values has size-1 broadcast dims."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        # self shape (4, 8), index on dim 0 -> non-indexed dim is 1
        global_input = torch.randn(4, 8, device=self.device_type)
        idx = torch.tensor([0, 1], device=self.device_type)
        global_index = [idx]
        # values shape (2, 1) — broadcast on the non-indexed dim
        global_value = torch.randn(2, 1, device=self.device_type)

        # Shard self on non-indexed dim 1, values should be replicated (size 1)
        input_dt = distribute_tensor(global_input, device_mesh, [Shard(1)])
        idx_dt = distribute_tensor(idx, device_mesh, [Replicate()])
        value_dt = distribute_tensor(global_value, device_mesh, [Replicate()])

        ref = torch.index_put(global_input, global_index, global_value)
        output_dt = torch.index_put(input_dt, [idx_dt], value_dt)
        self.assertEqual(output_dt.full_tensor(), ref)

    def _test_index_op_partial_propagation(self, op, reduce_op):
        """Helper: verify Partial placement propagates correctly through an
        index op that decomposes to index_put."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        global_input = torch.randn(4, 8, device=self.device_type)
        idx = torch.tensor([1, 3], device=self.device_type)
        global_source = torch.randn(4, 2, device=self.device_type)

        # Create Partial tensors — each rank holds partial contribution
        if reduce_op == "sum":
            local_input = global_input / self.world_size
            local_source = global_source / self.world_size
        else:
            # avg/max/min: each rank holds the full value
            local_input = global_input.clone()
            local_source = global_source.clone()

        input_dt = DTensor.from_local(
            local_input, device_mesh, [Partial(reduce_op)], run_check=False
        )
        source_dt = DTensor.from_local(
            local_source, device_mesh, [Partial(reduce_op)], run_check=False
        )

        idx_dt = distribute_tensor(idx, device_mesh, [Replicate()])

        ref = op(global_input, 1, idx, global_source)
        output_dt = op(input_dt, 1, idx_dt, source_dt)
        self.assertIsInstance(output_dt, DTensor)
        self.assertEqual(output_dt.full_tensor(), ref)

    @parametrize("reduce_op", ["sum", "avg", "max", "min"])
    def test_index_copy_partial_propagation(self, reduce_op):
        self._test_index_op_partial_propagation(torch.index_copy, reduce_op)

    @parametrize("reduce_op", ["sum", "avg"])
    def test_index_add_partial_propagation(self, reduce_op):
        self._test_index_op_partial_propagation(torch.index_add, reduce_op)

    @parametrize(
        "op",
        [torch.ops.aten.index_put, torch.index_copy, torch.index_add],
    )
    def test_index_ops_leading_none_dim_mapping(self, op):
        """Regression: index_put dim-mapping bug when indexed dim is not dim 0.

        When indices = (None, index), indexed_dims=[1] is contiguous so
        broadcast replaces dim 1 in-place:
            values shape = (self.size(0), len(index))  i.e. (non_indexed, broadcast)

        The buggy strategy assumed broadcast at front, so it wrongly allowed
        S(0) on self + S(1) on values (sharding the broadcast dim).
        We force that exact placement — if the strategy accepts it without
        redistributing, the numerics will be wrong.

        index_copy and index_add decompose to index_put with leading None,
        so they hit the same bug.
        """
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        n = self.world_size
        global_input = torch.randn(n, 2 * n, device=self.device_type)
        idx = torch.arange(n, device=self.device_type)
        global_source = torch.randn(n, n, device=self.device_type)

        input_dt = distribute_tensor(global_input, device_mesh, [Shard(0)])
        idx_dt = distribute_tensor(idx, device_mesh, [Replicate()])
        source_dt = distribute_tensor(global_source, device_mesh, [Shard(1)])

        if op is torch.ops.aten.index_put:
            ref = op(global_input, [None, idx], global_source)
            output_dt = op(input_dt, [None, idx_dt], source_dt)
        else:
            ref = op(global_input, 1, idx, global_source)
            output_dt = op(input_dt, 1, idx_dt, source_dt)

        self.assertIsInstance(output_dt, DTensor)
        self.assertEqual(output_dt.full_tensor(), ref)

    def test_index_fill(self):
        """Test index_fill with sharded input."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        global_input = torch.randn(4, 8, device=self.device_type)
        idx = torch.tensor([1, 3], device=self.device_type)
        fill_value = 5.0

        ref = global_input.index_fill(1, idx, fill_value)

        input_dt = distribute_tensor(global_input, device_mesh, [Shard(0)])
        idx_dt = distribute_tensor(idx, device_mesh, [Replicate()])

        output_dt = input_dt.index_fill(1, idx_dt, fill_value)

        self.assertIsInstance(output_dt, DTensor)
        self.assertEqual(output_dt.full_tensor(), ref)

    @parametrize("reduce_op", ["mean", "amax", "amin", "prod"])
    def test_index_reduce(self, reduce_op):
        """Test index_reduce with sharded input."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        global_input = torch.randn(4, 8, device=self.device_type)
        idx = torch.tensor([1, 3], device=self.device_type)
        global_source = torch.randn(4, 2, device=self.device_type)

        ref = global_input.index_reduce(1, idx, global_source, reduce_op)

        input_dt = distribute_tensor(global_input, device_mesh, [Shard(0)])
        idx_dt = distribute_tensor(idx, device_mesh, [Replicate()])
        source_dt = distribute_tensor(global_source, device_mesh, [Shard(0)])

        output_dt = input_dt.index_reduce(1, idx_dt, source_dt, reduce_op)

        self.assertIsInstance(output_dt, DTensor)
        self.assertEqual(output_dt.full_tensor(), ref)

    def test_index_put_none_indices(self):
        """Test index_put with None entries in the indices list.

        None indices (meaning "select all along this dim") are only
        valid at the ATen level, not through Python's index_put.
        """
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        # 3D tensor indexed on dim 0, with trailing None
        global_input = torch.randn(4, 8, 16, device=self.device_type)
        idx = torch.tensor([1, 2], device=self.device_type)
        # indices = [idx, None, None] -> indexed on dim 0, dims 1,2 not indexed
        # values shape = (2, 8, 16) matching (*broadcast_shape, *non_indexed_dims)
        global_value = torch.randn(2, 8, 16, device=self.device_type)

        ref = torch.ops.aten.index_put.default(
            global_input, [idx, None, None], global_value
        )

        idx_dt = distribute_tensor(idx, device_mesh, [Replicate()])
        value_dt = distribute_tensor(global_value, device_mesh, [Replicate()])

        # Shard self on non-indexed dims (1 or 2)
        for shard_dim in [1, 2]:
            input_dt = distribute_tensor(global_input, device_mesh, [Shard(shard_dim)])
            output_dt = torch.ops.aten.index_put.default(
                input_dt, [idx_dt, None, None], value_dt
            )
            self.assertEqual(output_dt.full_tensor(), ref)

    def test_index_put_inplace_none_indices(self):
        """Test in-place aten.index_put_ with None entries in the indices list.

        The in-place variant with None indices is generated by autograd
        (e.g. backward of aten.index.Tensor), not by Python-level
        index_put_. We call the ATen op directly.
        """
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        global_input = torch.randn(4, 8, 16, device=self.device_type)
        idx = torch.tensor([1, 2], device=self.device_type)
        global_value = torch.randn(2, 8, 16, device=self.device_type)

        ref = torch.ops.aten.index_put_.default(
            global_input.clone(), [idx, None, None], global_value
        )

        idx_dt = distribute_tensor(idx, device_mesh, [Replicate()])
        value_dt = distribute_tensor(global_value, device_mesh, [Replicate()])
        input_dt = distribute_tensor(global_input.clone(), device_mesh, [Shard(1)])
        torch.ops.aten.index_put_.default(input_dt, [idx_dt, None, None], value_dt)
        self.assertEqual(input_dt.full_tensor(), ref)

    def test_index_put_noncontiguous_indexed_dims(self):
        """Test index_put with non-contiguous indexed dims (None gaps).

        For non-contiguous indexed dims like [idx, None, idx2], advanced
        indexing moves the broadcast shape to the front of the output:
        output = (*broadcast_shape, *non_indexed_dim_sizes).
        """
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        # self[4, 8, 3, 16], index dims 0 and 2 (non-contiguous)
        global_input = torch.randn(4, 8, 3, 16, device=self.device_type)
        idx0 = torch.tensor([0, 1], device=self.device_type)
        idx2 = torch.tensor([2, 0], device=self.device_type)
        # output shape = (2, 8, 16), values must be broadcastable to that
        global_value = torch.randn(2, 8, 16, device=self.device_type)

        ref = torch.ops.aten.index_put.default(
            global_input, [idx0, None, idx2], global_value
        )

        idx0_dt = distribute_tensor(idx0, device_mesh, [Replicate()])
        idx2_dt = distribute_tensor(idx2, device_mesh, [Replicate()])
        value_dt = distribute_tensor(global_value, device_mesh, [Replicate()])

        # Shard self on non-indexed dim 1 (size 8)
        input_dt = distribute_tensor(global_input, device_mesh, [Shard(1)])
        output_dt = torch.ops.aten.index_put.default(
            input_dt, [idx0_dt, None, idx2_dt], value_dt
        )
        self.assertEqual(output_dt.full_tensor(), ref)

    def test_index_put_mid_dim_indexed(self):
        """Test index_put when indexed dims are in the middle of the tensor."""
        device_mesh = init_device_mesh(self.device_type, (self.world_size,))
        # self[16, 8, 4, 16]: index dim 2, non-indexed dims = [0, 1, 3]
        global_input = torch.randn(16, 8, 4, 16, device=self.device_type)
        idx = torch.tensor([1], device=self.device_type)
        # values shape = [16, 8, 1, 16] (broadcast replaces dim 2 in-place)
        global_value = torch.randn(16, 8, 1, 16, device=self.device_type)

        ref = torch.ops.aten.index_put.default(
            global_input, [None, None, idx], global_value
        )

        idx_dt = distribute_tensor(idx, device_mesh, [Replicate()])
        value_dt = distribute_tensor(global_value, device_mesh, [Replicate()])

        # Shard self on each non-indexed dim
        for shard_dim in [0, 1, 3]:
            input_dt = distribute_tensor(global_input, device_mesh, [Shard(shard_dim)])
            output_dt = torch.ops.aten.index_put.default(
                input_dt, [None, None, idx_dt], value_dt
            )
            self.assertEqual(output_dt.full_tensor(), ref)

    def test_where_type_promotion(self):
        mesh = self.build_device_mesh()  # 1D mesh

        specs = [[Shard(0)], [Replicate()]]
        for spec in specs:
            global_tensor = torch.randn(12, 8)
            mat = distribute_tensor(global_tensor, mesh, spec)
            res = torch.where(mat > 0, 1, 0)
            ref = torch.where(global_tensor > 0, 1, 0)
            self.assertEqual(res.full_tensor(), ref)

    def test_dtensor_dtype_conversion(self):
        from torch.distributed.tensor.debug import (
            _clear_sharding_prop_cache,
            _get_fast_path_sharding_prop_cache_stats,
        )

        _clear_sharding_prop_cache()
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]
        # by default we start from bf16 dtype
        local_tensor = torch.randn(2, 8, dtype=torch.bfloat16)
        bf16_sharded_dtensor = DTensor.from_local(local_tensor, device_mesh, shard_spec)
        self.assertEqual(bf16_sharded_dtensor.dtype, torch.bfloat16)
        self.assertEqual(bf16_sharded_dtensor.to_local().dtype, torch.bfloat16)

        # convert to float dtype
        fp32_sharded_dtensor = bf16_sharded_dtensor.float()
        self.assertEqual(fp32_sharded_dtensor.dtype, torch.float32)
        self.assertEqual(fp32_sharded_dtensor.to_local().dtype, torch.float32)

        # convert back to bf16 dtype
        bf16_sharded_dtensor1 = fp32_sharded_dtensor.type_as(bf16_sharded_dtensor)
        self.assertEqual(bf16_sharded_dtensor1.dtype, torch.bfloat16)
        self.assertEqual(bf16_sharded_dtensor1.to_local().dtype, torch.bfloat16)

        # by this point we only have cache misses
        hits, misses = _get_fast_path_sharding_prop_cache_stats()
        self.assertEqual(hits, 0)
        self.assertEqual(misses, 2)

        # convert to fp32 again and see if there's cache hit
        bf16_sharded_dtensor1.float()
        hits, misses = _get_fast_path_sharding_prop_cache_stats()
        # by now we should have cache hit
        self.assertEqual(hits, 1)
        self.assertEqual(misses, 2)

    def test_single_dim_strategy_dtype_cache_key(self):
        """Test that schema_info from single-dim strategy affects cache key.

        When @register_single_dim_strategy specifies static_kwargkey=["dtype"],
        the C++ dispatch path should include dtype in the cache key. This ensures
        calls with different dtypes don't return the same cached result.
        """
        from unittest.mock import patch

        from torch.distributed.tensor._op_schema import RuntimeSchemaInfo
        from torch.distributed.tensor._ops.single_dim_strategy import (
            _ShardingPlaceholder,
            _SingleDimStrategyInfo,
        )
        from torch.distributed.tensor.debug import _clear_sharding_prop_cache

        call_count = [0]

        def to_copy_single_dim_strategy(op, args_schema, kwargs_schema):
            call_count[0] += 1
            self_meta = args_schema[0]
            if not isinstance(self_meta, TensorMeta):
                raise AssertionError(f"Expected TensorMeta, got {type(self_meta)}")
            single_dim_strategies = []
            for dim in range(len(self_meta.shape)):
                single_dim_strategies.append(
                    [_ShardingPlaceholder(dim), _ShardingPlaceholder(dim)]
                )
            return single_dim_strategies

        _clear_sharding_prop_cache()
        mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]
        local_tensor = torch.randn(2, 8, dtype=torch.float32)
        sharded_dtensor = DTensor.from_local(local_tensor, mesh, shard_spec)

        propagator = DTensor._op_dispatcher.sharding_propagator
        op = torch.ops.aten._to_copy.default
        schema_info = RuntimeSchemaInfo(static_kwargkey=["dtype"])

        with (
            patch.dict(
                propagator.op_single_dim_strategy_funcs,
                {op: _SingleDimStrategyInfo(func=to_copy_single_dim_strategy)},
            ),
            patch.dict(
                propagator.op_to_schema_info_for_single_dim_strategy, {op: schema_info}
            ),
            patch.dict(propagator.op_strategy_funcs, clear=True),
            patch.dict(propagator.op_to_schema_info, clear=True),
        ):
            call_count[0] = 0
            sharded_dtensor.to(torch.int32)
            sharded_dtensor.to(torch.float64)

            # With dtype in cache key, strategy should be called twice (different dtypes)
            self.assertEqual(call_count[0], 2)

    def test_tensor_kwarg_in_sharding_cache_key(self):
        """The out placement is part of the sharding cache key even if schema_info does not name out.

        An out variant only accepts strategies whose output placement equals the
        placement of out.
        """
        from unittest.mock import patch

        from torch.distributed.tensor._op_schema import RuntimeSchemaInfo
        from torch.distributed.tensor.debug import _clear_sharding_prop_cache

        _clear_sharding_prop_cache()
        mesh = self.build_device_mesh()
        x = torch.randn(self.world_size * 2, 3, device=self.device_type)
        dx = distribute_tensor(x, mesh, [Shard(0)])
        op = torch.ops.aten.mean.dtype_out
        propagator = DTensor._op_dispatcher.sharding_propagator
        with patch.dict(
            propagator.op_to_schema_info_for_single_dim_strategy,
            {op: RuntimeSchemaInfo(static_argnum=1)},
        ):
            for placement in (Partial("avg"), Replicate()):
                zeros = torch.zeros((), device=self.device_type)
                out = DTensor.from_local(zeros, mesh, [placement])
                op(dx, dtype=torch.float32, out=out)
                self.assertEqual(out.placements, (placement,))
                self.assertEqual(out.full_tensor(), x.mean())

    def test_non_out_tensor_kwarg_cache_counters(self):
        """A tensor kwarg is part of the cache key whether or not schema_info names it,
        a scalar kwarg that schema_info does not name is not."""
        from torch.distributed.tensor._op_schema import RuntimeSchemaInfo
        from torch.distributed.tensor._ops.utils import replicate_op_strategy
        from torch.distributed.tensor.debug import (
            _clear_fast_path_sharding_prop_cache,
            _get_fast_path_sharding_prop_cache_stats,
        )

        mesh = self.build_device_mesh()

        def replicated(*shape):
            tensor = torch.randn(*shape, device=self.device_type)
            return distribute_tensor(tensor, mesh, [Replicate()])

        x, biases = replicated(4, 4), [replicated(4, 4), replicated(4)]
        # (bias index, scale, expected cache misses)
        calls = [(0, 1.0, 1), (0, 1.0, 0), (0, 2.0, 0), (1, 1.0, 1)]
        with torch.library._scoped_library("testlib", "FRAGMENT") as lib:
            # not a custom_op: it does not support kwarg-only Tensor args
            lib.define(
                "tensor_kwarg_op(Tensor x, *, Tensor bias, float scale=1.0) -> Tensor"
            )
            lib.impl(
                "tensor_kwarg_op",
                lambda x, *, bias, scale=1.0: (x + bias) * scale,
                "CompositeExplicitAutograd",
            )
            op = torch.ops.testlib.tensor_kwarg_op.default
            for static_kwargkey in (None, ["other"], ["bias"]):
                schema_info = RuntimeSchemaInfo(static_kwargkey=static_kwargkey)
                with op_strategy_context(
                    op, replicate_op_strategy, schema_info=schema_info
                ):
                    _clear_fast_path_sharding_prop_cache()
                    for bias, scale, miss in calls:
                        _, misses_before = _get_fast_path_sharding_prop_cache_stats()
                        op(x, bias=biases[bias], scale=scale)
                        _, misses = _get_fast_path_sharding_prop_cache_stats()
                        self.assertEqual(
                            misses - misses_before, miss, (static_kwargkey, bias, scale)
                        )
            # no cache entry may outlive the op
            _clear_fast_path_sharding_prop_cache()

    def test_slice(self):
        mesh = self.build_device_mesh()  # 1D mesh
        comm_mode = CommDebugMode()

        shard_spec = [Shard(1)]
        global_tensor = torch.randn(8, 16, requires_grad=True)
        sharded_dtensor = distribute_tensor(global_tensor, mesh, shard_spec)

        global_out = global_tensor[:, 8:]
        with comm_mode:
            sharded_out = sharded_dtensor[:, 8:]

        self.assertEqual(comm_mode.get_total_counts(), 1)

        global_out.backward(gradient=torch.ones_like(global_out))
        with comm_mode:
            sharded_out_grad = torch.distributed.tensor.ones(
                sharded_out.shape, device_mesh=mesh, placements=shard_spec
            )
            sharded_out.backward(gradient=sharded_out_grad)

        self.assertEqual(comm_mode.get_total_counts(), 1)

        self.assertEqual(sharded_out.full_tensor(), global_out)
        self.assertEqual(sharded_dtensor.grad.full_tensor(), global_tensor.grad)

    def test_slice_full_size_on_sharded_dim(self):
        """
        Test for the issue #170427 where slicing with a size that equals or
        exceeds the full dimension size should work correctly on sharded
        dimensions.

        So when slicing [:, :N] where N >= dim_size on a tensor sharded on that
        dimension, the operation may be optimized to use aten.alias.default,
        which must have a proper sharding strategy registered.
        """
        mesh = self.build_device_mesh()

        global_tensor = torch.randn(2, 4)
        sharded_dtensor = distribute_tensor(global_tensor, mesh, [Shard(1)])

        result1 = sharded_dtensor[:, :2]  # partial slice
        self.assertEqual(result1.full_tensor(), global_tensor[:, :2])

        result2 = sharded_dtensor[:, 2:]  # partial slice from middle
        self.assertEqual(result2.full_tensor(), global_tensor[:, 2:])

        # This used to fail with: NotImplementedError: Operator aten.alias.default
        # does not have a sharding strategy registered
        result3 = sharded_dtensor[:, :4]  # full dimension slice
        self.assertEqual(result3.full_tensor(), global_tensor[:, :4])

        result4 = sharded_dtensor[:, :8]  # beyond dimension size
        self.assertEqual(result4.full_tensor(), global_tensor[:, :8])

        result5 = sharded_dtensor[:2, :]  # full slice on dim 0
        self.assertEqual(result5.full_tensor(), global_tensor[:2, :])

    def test_split_on_partial(self):
        self.run_subtests(
            {
                "reduce_op": ["sum", "avg", "min", "max"],
                "split_size": [2, 3, 4],
                "split_dim": [0, 1],
            },
            self._test_split_on_partial,
        )

    def _test_split_on_partial(self, reduce_op: str, split_size: int, split_dim: int):
        self.init_manual_seed_for_rank()
        mesh = self.build_device_mesh()

        partial_tensor = torch.randn(8, 8, device=self.device_type)
        partial_dt = DTensor.from_local(
            local_tensor=partial_tensor,
            device_mesh=mesh,
            placements=[Partial(reduce_op=reduce_op)],
        )
        self._test_op_on_dtensor(
            torch.split,
            partial_dt,
            split_size,
            dim=split_dim,
        )

    def test_unbind(self):
        device_mesh = self.build_device_mesh()
        cases = [
            # (shape, shard_dim, unbind_dim)
            ((4, 8), 0, 1),
            ((4, 8), 1, 0),
            ((4, 3), 1, 0),
            ((4, 8), 0, 0),
            ((4, 8), 1, 1),
            ((4, 8), 0, -1),
            ((4, 4, 8), 0, 1),
            ((4, 4, 8), 2, 1),
            ((4, 4, 8), 1, 1),
            ((4, 4, 8), 0, -1),
        ]
        for shape, shard_dim, unbind_dim in cases:
            local_tensor = torch.randn(*shape, requires_grad=True)
            dist_tensor = distribute_tensor(
                local_tensor, device_mesh, (Shard(shard_dim),)
            )
            norm_dim = unbind_dim if unbind_dim >= 0 else unbind_dim + len(shape)
            if shard_dim == norm_dim:
                with CommDebugMode() as comm_mode:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        f"Attempted to unbind along the sharded dimension {norm_dim}. "
                        "Please redistribute the input explicitly before unbinding.",
                    ):
                        dist_tensor.unbind(dim=unbind_dim)
                self.assertEqual(comm_mode.get_total_counts(), 0)
                continue

            with CommDebugMode() as comm_mode:
                unbinded_dist_tensors = dist_tensor.unbind(dim=unbind_dim)
            self.assertEqual(len(unbinded_dist_tensors), shape[norm_dim])
            self.assertEqual(comm_mode.get_total_counts(), 0)
            new_shard_dim = shard_dim if shard_dim < norm_dim else shard_dim - 1
            self.assertTrue(
                all(
                    elem.placements[0].is_shard(dim=new_shard_dim)
                    for elem in unbinded_dist_tensors
                )
            )
            for x, y in zip(unbinded_dist_tensors, local_tensor.unbind(dim=unbind_dim)):
                self.assertEqual(x.full_tensor(), y)

        # replicated input stays replicated without communication
        local_tensor = torch.randn(4, 8)
        dist_tensor = distribute_tensor(local_tensor, device_mesh, (Replicate(),))
        with CommDebugMode() as comm_mode:
            unbinded_dist_tensors = dist_tensor.unbind(dim=0)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        for elem in unbinded_dist_tensors:
            self.assertEqual(elem.placements, (Replicate(),))

    def test_unbind_on_partial(self):
        self.run_subtests(
            {
                "reduce_op": ["sum", "avg", "min", "max"],
                "unbind_dim": [0, -1],
            },
            self._test_unbind_on_partial,
        )

    def _test_unbind_on_partial(self, reduce_op: str, unbind_dim: int):
        self.init_manual_seed_for_rank()
        mesh = self.build_device_mesh()

        partial_tensor = torch.randn(8, 8, device=self.device_type)
        partial_dt = DTensor.from_local(
            local_tensor=partial_tensor,
            device_mesh=mesh,
            placements=[Partial(reduce_op=reduce_op)],
        )
        with CommDebugMode() as comm_mode:
            unbinded = torch.unbind(partial_dt, dim=unbind_dim)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        for elem in unbinded:
            self.assertEqual(elem.placements, (Partial(reduce_op),))
        self._test_op_on_dtensor(torch.unbind, partial_dt, dim=unbind_dim)

    @with_comms
    def test_slice_scatter_backward(self):
        device_mesh = self.build_device_mesh()
        inp = torch.randn(8, 4, 6, device=self.device_type)
        src = torch.randn(2, 4, 6, device=self.device_type)
        dt_inp = distribute_tensor(inp, device_mesh, [Replicate()])
        dt_src = distribute_tensor(src, device_mesh, [Replicate()])
        dt_inp.requires_grad_()
        dt_src.requires_grad_()
        output = dt_inp.slice_scatter(dt_src, dim=0, start=2, end=4)
        output.sum().backward()
        self.assertIsInstance(dt_inp.grad, DTensor)
        self.assertIsInstance(dt_src.grad, DTensor)
        expected_inp_grad = torch.ones_like(inp)
        expected_inp_grad[2:4] = 0
        expected_src_grad = torch.ones_like(src)
        self.assertEqual(dt_inp.grad.full_tensor(), expected_inp_grad)
        self.assertEqual(dt_src.grad.full_tensor(), expected_src_grad)

    @with_comms
    def test_select_scatter_backward(self):
        device_mesh = self.build_device_mesh()
        inp = torch.randn(8, 4, 6, device=self.device_type)
        src = torch.randn(4, 6, device=self.device_type)
        dt_inp = distribute_tensor(inp, device_mesh, [Replicate()])
        dt_src = distribute_tensor(src, device_mesh, [Replicate()])
        dt_inp.requires_grad_()
        dt_src.requires_grad_()
        output = dt_inp.select_scatter(dt_src, dim=0, index=3)
        output.sum().backward()
        self.assertIsInstance(dt_inp.grad, DTensor)
        self.assertIsInstance(dt_src.grad, DTensor)
        expected_inp_grad = torch.ones_like(inp)
        expected_inp_grad[3] = 0
        expected_src_grad = torch.ones_like(src)
        self.assertEqual(dt_inp.grad.full_tensor(), expected_inp_grad)
        self.assertEqual(dt_src.grad.full_tensor(), expected_src_grad)

    @with_comms
    def test_diagonal_scatter_backward(self):
        device_mesh = self.build_device_mesh()
        inp = torch.randn(8, 4, 6, device=self.device_type)
        src = torch.randn(8, 4, device=self.device_type)
        dt_inp = distribute_tensor(inp, device_mesh, [Replicate()])
        dt_src = distribute_tensor(src, device_mesh, [Replicate()])
        dt_inp.requires_grad_()
        dt_src.requires_grad_()
        output = dt_inp.diagonal_scatter(dt_src, offset=0, dim1=1, dim2=2)
        output.sum().backward()
        self.assertIsInstance(dt_inp.grad, DTensor)
        self.assertIsInstance(dt_src.grad, DTensor)
        expected_inp_grad = torch.ones_like(inp)
        diag = torch.arange(4, device=self.device_type)
        expected_inp_grad[:, diag, diag] = 0
        expected_src_grad = torch.ones_like(src)
        self.assertEqual(dt_inp.grad.full_tensor(), expected_inp_grad)
        self.assertEqual(dt_src.grad.full_tensor(), expected_src_grad)

    @with_comms
    def test_select_scatter(self):
        device_mesh = self.build_device_mesh()
        inp = torch.randn(8, 4, 6, device=self.device_type)
        # select_scatter(self, src, dim, index): insert src at self[:, :, index]
        for dim, idx in [(0, 2), (1, 1), (2, 3)]:
            src_shape = list(inp.shape)
            src_shape.pop(dim)
            src = torch.randn(src_shape, device=self.device_type)
            expected = inp.select_scatter(src, dim, idx)

            for shard_dim in range(inp.ndim):
                if shard_dim == dim:
                    continue
                dt_inp = distribute_tensor(inp, device_mesh, [Shard(shard_dim)])
                src_shard_dim = shard_dim if shard_dim < dim else shard_dim - 1
                dt_src = distribute_tensor(src, device_mesh, [Shard(src_shard_dim)])
                result = dt_inp.select_scatter(dt_src, dim, idx)
                self.assertEqual(result.full_tensor(), expected)
                self.assertTrue(result.placements[0].is_shard(shard_dim))

    @with_comms
    def test_diagonal_scatter(self):
        device_mesh = self.build_device_mesh()
        inp = torch.randn(8, 4, 6, device=self.device_type)

        # diagonal_scatter(self, src, offset, dim1, dim2)
        src = torch.randn(8, 4, device=self.device_type)
        expected = inp.diagonal_scatter(src, 0, 1, 2)

        # shard on dim 0 (batch), which is not one of the diagonal dims
        dt_inp = distribute_tensor(inp, device_mesh, [Shard(0)])
        dt_src = distribute_tensor(src, device_mesh, [Shard(0)])
        result = dt_inp.diagonal_scatter(dt_src, 0, 1, 2)
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

    @with_comms
    @parametrize("reduce_op", ["sum", "avg", "max", "min"])
    @parametrize("inference", [False, True])
    def test_fft_partial_input(self, reduce_op, inference):
        # The DFT is linear, so a pending Partial("sum"/"avg") passes through
        # _fft_r2c, _fft_c2c and _fft_c2r without communication, while
        # Partial("max"/"min") is reduced first. irfft and fft2 of a real input
        # cast it to complex first, with _to_copy or, under inference_mode,
        # aten.to.dtype; their sum/avg placements depend on that cast and are
        # not checked. roll and flip only move elements and keep all four.
        mesh = self.build_device_mesh()
        reduce = {
            "sum": torch.sum,
            "avg": torch.mean,
            "max": torch.amax,
            "min": torch.amin,
        }[reduce_op]

        def pending(*shape):
            rows = torch.arange(8 * self.world_size, device=self.device_type) % 5
            sharded = distribute_tensor(rows.view(-1, *shape) - 2.0, mesh, [Shard(0)])
            out = reduce(sharded, 0)
            self.assertEqual(out.placements, (Partial(reduce_op),))
            return out

        vec, mat = pending(8), pending(2, 4)
        kept, reduced = (Partial(reduce_op),), (Replicate(),)
        linear = reduce_op in ("sum", "avg")
        fft_out = kept if linear else reduced
        cases = {
            "rfft": (vec, torch.fft.rfft, fft_out),
            "fft": (vec, torch.fft.fft, fft_out),
            "ifft(fft)": (vec, lambda x: torch.fft.ifft(torch.fft.fft(x)), fft_out),
            "irfft(rfft)": (vec, lambda x: torch.fft.irfft(torch.fft.rfft(x)), fft_out),
            "irfft": (vec, torch.fft.irfft, None if linear else reduced),
            "fft2": (mat, torch.fft.fft2, None if linear else reduced),
            "roll": (vec, lambda x: torch.roll(x, 1), kept),
            "flip": (vec, lambda x: torch.flip(x, [0]), kept),
        }
        for name, (d_input, op, placements) in cases.items():
            with torch.inference_mode(inference):
                with CommDebugMode() as comm_mode:
                    out = op(d_input)
                if placements is not None:
                    self.assertEqual(out.placements, placements, msg=name)
                if placements == kept:
                    self.assertEqual(comm_mode.get_total_counts(), 0, msg=name)
                expected = op(d_input.full_tensor())
                self.assertEqual(out.full_tensor(), expected, msg=name)


class DistBucketizeTest(LocalDTensorTestBase):
    @with_comms
    def test_bucketize_partial_input(self):
        # Partial inputs are reduced before bucketize. Partial("sum")/("avg")
        # because bucketize is non-linear, Partial("max")/("min") because it maps
        # NaN to the last bucket, so applying it first turns a NaN held by one
        # rank into a number that can lose the reduction (or win it on NCCL,
        # whose all_reduce MAX/MIN ignores NaN).
        with LocalTensorMode(ranks=self.world_size):
            mesh = self.build_device_mesh()
            boundaries = torch.tensor([1.0, 3.0, 5.0, 7.0], device=self.device_type)
            dist_boundaries = distribute_tensor(boundaries, mesh, [Replicate()])
            input_tensor = torch.tensor(
                [[2.0, 4.0, 6.0, 8.0], [0.0, 1.0, 5.0, 9.0]],
                device=self.device_type,
            )

            for reduce_op in ("sum", "avg", "max", "min"):
                partial_input = DTensor.from_local(
                    input_tensor, mesh, [Partial(reduce_op)]
                )
                result = torch.bucketize(partial_input, dist_boundaries)

                self.assertTrue(
                    result.placements[0].is_replicate(),
                    lambda msg: f"{msg}\nExpected Replicate output but got {result.placements[0]} "
                    f"for Partial({reduce_op}) input",
                )
                global_input = partial_input.full_tensor()
                expected = torch.bucketize(global_input, boundaries)
                self.assertEqual(result.to_local(), expected)

            rows = torch.tensor([[2.0, 4.0]], device=self.device_type).repeat(
                self.world_size, 1
            )
            rows[0] = float("nan")
            sharded = distribute_tensor(rows, mesh, [Shard(0)])
            # Pending Partial("max"/"min") whose local value on rank r is rows[r]
            for partial_input in (sharded.amax(0), sharded.amin(0)):
                result = torch.bucketize(partial_input, dist_boundaries)
                expected = torch.bucketize(partial_input.full_tensor(), boundaries)
                self.assertEqual(result.full_tensor(), expected)

    @with_comms
    def test_bucketize_sharded_input(self):
        # Sharded inputs should propagate sharding to output normally.
        with LocalTensorMode(ranks=self.world_size):
            mesh = self.build_device_mesh()
            boundaries = torch.tensor([1.0, 3.0, 5.0, 7.0], device=self.device_type)
            input_tensor = torch.randn(8, 4, device=self.device_type)
            expected = torch.bucketize(input_tensor, boundaries)

            for shard_dim in range(2):
                dist_input = distribute_tensor(input_tensor, mesh, [Shard(shard_dim)])
                dist_boundaries = distribute_tensor(boundaries, mesh, [Replicate()])
                result = torch.bucketize(dist_input, dist_boundaries)

                self.assertTrue(result.placements[0].is_shard(shard_dim))
                self.assertEqual(result.full_tensor(), expected)

    @with_comms
    def test_bucketize_sharded_boundaries(self):
        # When boundaries are sharded on dim 0, each rank counts how many of
        # its local boundary values each input exceeds. The sum across ranks
        # (Partial("sum")) gives the correct global bucket index.
        with LocalTensorMode(ranks=self.world_size):
            mesh = self.build_device_mesh()
            boundaries = torch.tensor([1.0, 3.0, 5.0, 7.0], device=self.device_type)
            input_tensor = torch.tensor(
                [[2.0, 4.0, 6.0, 8.0], [0.0, 1.0, 5.0, 9.0]],
                device=self.device_type,
            )
            expected = torch.bucketize(input_tensor, boundaries)

            dist_input = distribute_tensor(input_tensor, mesh, [Replicate()])
            dist_boundaries = distribute_tensor(boundaries, mesh, [Shard(0)])
            result = torch.bucketize(dist_input, dist_boundaries)
            self.assertEqual(result.full_tensor(), expected)


class DistToCopyTest(LocalDTensorTestBase):
    @with_comms
    @parametrize("inference", [False, True])
    def test_to_copy_partial_reduces_for_nonlinear_cast(self, inference):
        # Under inference_mode, x.to(dtype) reaches DTensor as aten.to.dtype
        # instead of _to_copy, so every case runs with inference_mode off and
        # on: both ops must place the result the same way.
        # (reduce_op, target_dtype, expect_partial)
        cases = [
            ("sum", torch.int32, False),  # truncation breaks additivity
            ("sum", torch.bool, False),  # thresholding
            ("sum", torch.float64, True),  # float→float is safe
            ("sum", torch.complex64, False),  # conservative: the cast is linear
            ("max", torch.int32, True),  # monotonic
            ("max", torch.bool, False),  # thresholding
            ("max", torch.complex64, False),  # complex numbers are unordered
        ]
        with LocalTensorMode(ranks=self.world_size):
            mesh = self.build_device_mesh()
            input_tensor = torch.randn(4, 4, device=self.device_type)
            for reduce_op, target_dtype, expect_partial in cases:
                dt = DTensor.from_local(input_tensor, mesh, [Partial(reduce_op)])
                with torch.inference_mode(inference):
                    result = dt.to(target_dtype)
                p = result.placements[0]
                if expect_partial:
                    self.assertTrue(
                        p.is_partial(),
                        lambda msg: f"{msg}\n{reduce_op}→{target_dtype}: {p}",
                    )
                    self.assertEqual(p.reduce_op, reduce_op)
                else:
                    self.assertTrue(
                        p.is_replicate(),
                        lambda msg: f"{msg}\n{reduce_op}→{target_dtype}: {p}",
                    )

    @with_comms
    def test_to_dtype_complex_to_complex_keeps_partial(self):
        # A complex Partial("max") (e.g. from view(dtype)) cast to another
        # complex dtype keeps its placement, via _to_copy and, under
        # inference_mode, via aten.to.dtype's own strategy (not a fallback).
        prop = DTensor._op_dispatcher.sharding_propagator
        to_dtype = prop.op_single_dim_strategy_funcs[torch.ops.aten.to.dtype]
        with LocalTensorMode(ranks=self.world_size):
            mesh = self.build_device_mesh()
            local = torch.randn(4, 4, dtype=torch.complex64, device=self.device_type)
            dt = DTensor.from_local(local, mesh, [Partial("max")])
            for inference in (False, True):
                _clear_sharding_prop_cache()
                with (
                    mock.patch.object(to_dtype, "func", wraps=to_dtype.func) as spy,
                    torch.inference_mode(inference),
                ):
                    result = dt.to(torch.complex128)
                msg = f"inference_mode={inference}"
                self.assertEqual(result.placements, (Partial("max"),), msg=msg)
                self.assertEqual(spy.called, inference, msg=msg)


class DistToDtypeRoundedTest(LocalDTensorTestBase):
    @with_comms
    def test_partial_reduces_unless_rounding_commutes(self):
        # (reduce_op, dtype, expect_partial)
        cases = [
            ("sum", torch.float16, False),  # rounding partial sums
            ("avg", torch.bfloat16, False),
            ("max", torch.float16, True),  # monotonic
            ("min", torch.bfloat16, True),
            ("min", torch.float8_e4m3fn, False),  # no float8 min to reduce with
            ("max", torch.float8_e8m0fnu, False),
        ]
        per_rank = [
            torch.randn(4, 4, device=self.device_type) for _ in range(self.world_size)
        ]
        with LocalTensorMode(ranks=self.world_size):
            mesh = self.build_device_mesh()
            # Different values on each rank, so that keeping a Partial sum or
            # average would give other results.
            input_tensor = LocalTensor(dict(enumerate(per_rank)))
            for reduce_op, dtype, expect_partial in cases:
                dt = DTensor.from_local(input_tensor, mesh, [Partial(reduce_op)])
                result = dt.to(dtype, round="toward_positive")
                p = result.placements[0]
                if expect_partial:
                    self.assertTrue(
                        p.is_partial(),
                        lambda msg: f"{msg}\n{reduce_op}->{dtype}: {p}",
                    )
                    self.assertEqual(p.reduce_op, reduce_op)
                else:
                    self.assertTrue(
                        p.is_replicate(),
                        lambda msg: f"{msg}\n{reduce_op}->{dtype}: {p}",
                    )
                expected = dt.full_tensor().to(dtype, round="toward_positive")
                self.assertEqual(
                    result.full_tensor().float(), expected.float(), atol=0, rtol=0
                )

    @with_comms
    def test_memory_format(self):
        # memory_format is part of the sharding cache key, so the strides of
        # the result follow it from one call to the next.
        with LocalTensorMode(ranks=self.world_size):
            mesh = self.build_device_mesh()
            x = torch.randn(2, 8, 3, 3, device=self.device_type)
            dt = distribute_tensor(x, mesh, [Shard(1)])
            for memory_format in (
                torch.contiguous_format,
                torch.channels_last,
                torch.contiguous_format,
            ):
                result = dt.to(
                    torch.bfloat16, round="toward_zero", memory_format=memory_format
                )
                self.assertTrue(result.is_contiguous(memory_format=memory_format))
                self.assertTrue(
                    result.to_local().is_contiguous(memory_format=memory_format)
                )

    @with_comms
    def test_shard(self):
        with LocalTensorMode(ranks=self.world_size):
            mesh = self.build_device_mesh()
            x = torch.randn(8, 4, device=self.device_type)
            dt = distribute_tensor(x, mesh, [Shard(0)])
            result = dt.to(torch.bfloat16, round="toward_zero")
            self.assertEqual(result.placements, (Shard(0),))
            self.assertEqual(
                result.full_tensor(),
                x.to(torch.bfloat16, round="toward_zero"),
                atol=0,
                rtol=0,
            )


class DistArgMaxArgMinTest(DTensorContinuousTestBase):
    world_size = 4
    _ops = [torch.argmax, torch.argmin]
    sample = [
        [0, 2, 1, 11, 5, 9, -2, -23],
        [3, 5, 7, 9, 0, -1, 4, 2],
        [8, 4, 6, -5, -10, 12, 7, 1],
        [13, 6, 9, -5, 0, 4, 2, 8],
        [4, 9, 2, 1, -6, -3, 5, 7],
        [0, -4, -2, 8, 6, 3, 12, -7],
        [20, 6, -3, 1, -8, 4, 2, 0],
        [5, 9, 11, -1, -4, 2, 3, 8],
    ]
    placements_tuples = (
        [Partial(), Shard(1)],
        [Partial(), Shard(0)],
        [Shard(0), Shard(1)],
        [Replicate(), Shard(0)],
        [Replicate(), Shard(1)],
    )

    @skip_if_lt_x_gpu(4)
    def test_argmax_argmin_with_placements(self):
        device_mesh = self.build_device_mesh()
        local_tensor = torch.tensor(self.sample, device=self.device_type)
        for placements in self.placements_tuples:
            dtensor_input = distribute_tensor(local_tensor, device_mesh, placements)
            for op in self._ops:
                d_result = op(dtensor_input, dim=1)
                full_dresult = d_result.full_tensor()
                local_result = op(local_tensor, dim=1)
                self.assertEqual(full_dresult, local_result)

    def test_argmax_argmin_sharded_reduction_dim(self):
        mesh = init_device_mesh(self.device_type, (self.world_size,))
        tensor = torch.tensor(self.sample, device=self.device_type, dtype=torch.float)
        dtensor = distribute_tensor(tensor, mesh, [Shard(0)])

        for op in self._ops:
            self.assertEqual(op(dtensor, dim=0).full_tensor(), op(tensor, dim=0))
            self.assertEqual(op(dtensor).full_tensor(), op(tensor))

    @parametrize("op_name", ["argmax", "argmin", "max", "min"])
    @parametrize("keepdim", [False, True])
    def test_nonlinear_reduction_multidim_layout(self, op_name, keepdim):
        mesh = self.build_device_mesh()
        tensor = torch.tensor(
            [[0.0, 0.0, 9.0], [5.0, 5.0, 1.0], [1.0, 7.0, 9.5]],
            device=self.device_type,
        )
        placements = [
            (Shard(0), Replicate()),
            (Replicate(), Shard(0)),
            (Shard(1), Replicate()),
            (Replicate(), Shard(1)),
            (Shard(0), Shard(1)),
            (Shard(1), Shard(0)),
        ]
        op = getattr(torch, op_name)
        for inp in [tensor, tensor[:, :1], tensor[:1, :]]:
            for dim in [0, 1, -1, -2, None]:
                if dim is None:
                    if op_name in ("max", "min"):
                        continue
                expected = op(inp, dim=dim, keepdim=keepdim)
                expected = expected if isinstance(expected, tuple) else (expected,)
                for layout in placements:
                    dt = distribute_tensor(inp, mesh, layout)
                    result = op(dt, dim=dim, keepdim=keepdim)
                    result = result if isinstance(result, tuple) else (result,)
                    for actual, ref in zip(result, expected):
                        self.assertEqual(actual.full_tensor(), ref)
                        local_ref = distribute_tensor(ref, mesh, actual.placements)
                        self.assertEqual(actual.to_local(), local_ref.to_local())

    @parametrize("op_name", ["argmax", "argmin", "max", "min"])
    @parametrize("keepdim", [False, True])
    @parametrize("has_partial", [False, True])
    def test_nonlinear_reduction_shard_order(self, op_name, keepdim, has_partial):
        mesh = self.build_device_mesh()
        tensor = torch.tensor(
            self.sample[:3], device=self.device_type, dtype=torch.float
        )
        if has_partial:
            tensor = tensor[:, :1]
            shares = torch.tensor(
                [[100.0, 1.5, -96.0], [-100.0, 1.5, 104.0]],
                device=self.device_type,
            ).reshape(2, 3, 1)
            src = distribute_tensor(shares, mesh, [Shard(0), Shard(2)]).sum(0)
            placements = (Partial(), Shard(1))
            shard_order = (ShardOrderEntry(1, (1,)),)
            local = src.to_local()
            expected_placements = (Replicate(), Replicate())
            expected_order = ()
        else:
            src = distribute_tensor(
                tensor,
                mesh,
                [_StridedShard(1, split_factor=2), Shard(1)],
                src_data_rank=None,
            )
            placements = (Shard(1), Shard(1))
            shard_order = (ShardOrderEntry(1, (1, 0)),)
            local = src.to_local()
            expected_placements = (Replicate(), Shard(1 if keepdim else 0))
            expected_order = (ShardOrderEntry(1 if keepdim else 0, (1,)),)
        spec = DTensorSpec(
            mesh,
            placements,
            tensor_meta=src._spec.tensor_meta,
            shard_order=shard_order,
        )
        dt = DTensor(local, spec, requires_grad=False)
        self.assertEqual(dt.full_tensor(), tensor)
        op = getattr(torch, op_name)
        with CommDebugMode() as comm_mode:
            result = op(dt, dim=0, keepdim=keepdim)
        if has_partial:
            self.assertEqual(
                comm_mode.get_comm_counts(),
                {
                    torch.ops.c10d_functional.all_reduce: 1,
                    torch.ops.c10d_functional.all_gather_into_tensor: 1,
                },
            )
        else:
            self.assertGreater(comm_mode.get_total_counts(), 0)
        expected = op(tensor, dim=0, keepdim=keepdim)
        result = result if isinstance(result, tuple) else (result,)
        expected = expected if isinstance(expected, tuple) else (expected,)
        for actual, ref in zip(result, expected):
            self.assertEqual(actual.placements, expected_placements)
            self.assertEqual(actual._spec.shard_order, expected_order)
            self.assertEqual(actual.full_tensor(), ref)

    @parametrize("op_name", ["argmax", "argmin"])
    @parametrize("dim", [None, 0, -1])
    @parametrize("keepdim", [False, True])
    def test_argmax_argmin_scalar_partial(self, op_name, dim, keepdim):
        mesh = init_device_mesh(self.device_type, (self.world_size,))
        tensor = torch.tensor(3.0, device=self.device_type)
        dt = DTensor.from_local(tensor, mesh, [Partial()])
        op = getattr(torch, op_name)
        with CommDebugMode() as comm_mode:
            result = op(dt, dim=dim, keepdim=keepdim)
        self.assertEqual(comm_mode.get_total_counts(), 1)
        self.assertEqual(
            result.full_tensor(),
            op(tensor * self.world_size, dim=dim, keepdim=keepdim),
        )

    @parametrize("op_name", ["argmax", "argmin"])
    @parametrize("keepdim", [False, True])
    @parametrize(
        "case", ["flat", "nested", "shard_order", "nan", "zero", "inf", "integer"]
    )
    def test_argmax_argmin_ties(self, op_name, keepdim, case):
        mesh = self.build_device_mesh()
        if case in ("nested", "shard_order"):
            tensor = torch.zeros(
                8 if case == "shard_order" else 7, 3, device=self.device_type
            )
            tensor[2] = tensor[4] = 5
            dim = 0
            placements = (Shard(0), Shard(0))
        else:
            tensor = torch.tensor(
                [[0.0, 0.0, 5.0, 0.0], [5.0, 0.0, 0.0, 0.0]],
                device=self.device_type,
            )
            if case == "nan":
                tensor[tensor == 5] = float("nan")
            elif case == "zero":
                tensor.fill_(-1)
                tensor[0, 2] = -0.0
                tensor[1, 0] = 0.0
            elif case == "inf":
                tensor[tensor == 5] = float("inf")
            elif case == "integer":
                tensor = tensor.to(torch.int64)
                tensor[tensor == 5] = torch.iinfo(torch.int64).max
            dim = None
            placements = (Replicate(), Shard(1))
        if op_name == "argmin":
            tensor = -tensor
        if case == "shard_order":
            src = distribute_tensor(
                tensor,
                mesh,
                [_StridedShard(0, split_factor=2), Shard(0)],
                src_data_rank=None,
            )
            spec = DTensorSpec(
                mesh,
                placements,
                tensor_meta=src._spec.tensor_meta,
                shard_order=(ShardOrderEntry(0, (1, 0)),),
            )
            dt = DTensor(src.to_local(), spec, requires_grad=False)
        else:
            dt = distribute_tensor(tensor, mesh, placements)
        self.assertEqual(dt.full_tensor(), tensor)
        op = getattr(torch, op_name)
        self.assertEqual(
            op(dt, dim=dim, keepdim=keepdim).full_tensor(),
            op(tensor, dim=dim, keepdim=keepdim),
        )

    @parametrize("op_name", ["argmax", "argmin"])
    @parametrize("dim", [0, 1, None])
    @parametrize("shape", [(8, 8), (5, 7)])
    def test_argmax_argmin_reduction_communication(self, op_name, dim, shape):
        mesh = self.build_device_mesh()
        tensor = torch.arange(
            shape[0] * shape[1], device=self.device_type, dtype=torch.float
        ).reshape(shape)
        dt = distribute_tensor(tensor, mesh, [Shard(0), Shard(1)])
        op = getattr(torch, op_name)
        with patch.object(
            funcol, "all_gather_single", wraps=funcol.all_gather_single
        ) as gather:
            with CommDebugMode() as comm_mode:
                result = op(dt, dim=dim)
        count = 4 if dim is None else 2
        self.assertEqual(comm_mode.get_total_counts(), count)
        self.assertEqual(gather.call_count, count)
        numel = dt.to_local().size(1 - dim) if dim is not None else 1
        for i, call in enumerate(gather.call_args_list):
            self.assertEqual(call.args[0].numel(), numel * (2 if i >= 2 else 1))
        placements = {
            0: (Replicate(), Shard(0)),
            1: (Shard(0), Replicate()),
            None: (Replicate(), Replicate()),
        }
        self.assertEqual(result.placements, placements[dim])
        self.assertEqual(result.full_tensor(), op(tensor, dim=dim))

    @parametrize("op_name", ["argmax", "argmin"])
    @parametrize("layout", [(Replicate(),), (Shard(0),), (Shard(1),)])
    @parametrize("strict", [False, True])
    def test_argmax_argmin_bool_dtype(self, op_name, layout, strict):
        mesh = init_device_mesh(self.device_type, (self.world_size,))
        tensor = torch.full(
            (8, 8), op_name == "argmin", device=self.device_type, dtype=torch.bool
        )
        tensor[-1] = op_name == "argmax"
        dt = distribute_tensor(tensor, mesh, layout)
        op = getattr(torch, op_name)
        with self.assertRaisesRegex(NotImplementedError, "[Bb]ool"):
            op(tensor, dim=0)
        context = ExplicitRedistributionContext() if strict else nullcontext()
        with context, CommDebugMode() as comm_mode:
            with self.assertRaisesRegex(NotImplementedError, "[Bb]ool"):
                op(dt, dim=0)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        if not self.is_local_tensor_enabled:
            context = ExplicitRedistributionContext() if strict else nullcontext()
            with context:
                with self.assertRaisesRegex(
                    torch._dynamo.exc.Unsupported, "does not support bool input"
                ):
                    torch.compile(lambda x: op(x, dim=0), fullgraph=True)(dt)

    @parametrize("op_name", ["argmax", "argmin"])
    @parametrize("placement", [Shard(0), Partial()])
    def test_argmax_argmin_implicit_redistribution(self, op_name, placement):
        mesh = init_device_mesh(self.device_type, (self.world_size,))
        tensor = torch.arange(64.0, device=self.device_type).reshape(8, 8)
        dt = distribute_tensor(tensor, mesh, [placement])
        op = getattr(torch, op_name)
        with CommDebugMode() as comm_mode:
            with ExplicitRedistributionContext():
                with self.assertRaisesRegex(
                    RuntimeError, "Implicit redistribution occurred"
                ):
                    op(dt, dim=0)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        with DebugMode(record_torchfunction=False) as debug_mode:
            result = op(dt, dim=0)
        redistributions = [
            c for c in debug_mode.logs if isinstance(c, _RedistributeCall)
        ]
        self.assertTrue(redistributions)
        self.assertTrue(any(c.is_outer_call for c in redistributions))
        self.assertTrue(all(not c.is_explicit for c in redistributions))
        self.assertEqual(result.full_tensor(), op(tensor, dim=0))

    def build_device_mesh(self):
        return init_device_mesh(self.device_type, (2, 2))


instantiate_parametrized_tests(DistArgMaxArgMinTest)
DistArgMaxArgMinTestWithLocalTensor = create_local_tensor_test_class(
    DistArgMaxArgMinTest,
    base_class=LocalDTensorContinuousTestBase,
)

instantiate_parametrized_tests(DistTensorOpsTest)
instantiate_parametrized_tests(DistToCopyTest)
DistTensorOpsTestWithLocalTensor = create_local_tensor_test_class(
    DistTensorOpsTest,
    base_class=LocalDTensorContinuousTestBase,
)


@torch.library.custom_op("testlib::optional_clamp_op", mutates_args=())
def optional_clamp_op(
    x: torch.Tensor, lo: torch.Tensor | None, hi: torch.Tensor | None
) -> torch.Tensor:
    return torch.clamp(x, lo, hi)


@optional_clamp_op.register_fake
def _optional_clamp_op_fake(x, lo, hi):
    return torch.empty_like(x)


@torch.library.custom_op("testlib::modified_cat_op", mutates_args=())
def modified_cat_op(a: list[torch.Tensor], b: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat(a, dim=0)


@modified_cat_op.register_fake
def _modified_cat_op_fake(a, b):
    total_rows = sum(t.shape[0] for t in a)
    return torch.empty(
        total_rows, *a[0].shape[1:], dtype=a[0].dtype, device=a[0].device
    )


class DistTensorCppPyTree(DTensorContinuousTestBase):
    def test_cpp_cat(self):
        from torch.distributed.tensor.debug import (
            _clear_fast_path_sharding_prop_cache,
            _get_fast_path_sharding_prop_cache_stats,
        )

        mesh = self.build_device_mesh()
        cases = [
            ((8, 8), (8, 8), 0, [Shard(1)], (Shard(1),)),
            ((4, 8), (6, 8), 0, [Replicate()], (Replicate(),)),
            ((8, 8), (8, 8), 0, [Shard(0)], (Replicate(),)),
        ]
        for shape_a, shape_b, cat_dim, placements, expected_placements in cases:
            _clear_fast_path_sharding_prop_cache()
            global_a = torch.randn(shape_a)
            global_b = torch.randn(shape_b)
            dt_a = distribute_tensor(global_a, mesh, placements)
            dt_b = distribute_tensor(global_b, mesh, placements)
            # first call: cache miss
            result = torch.cat([dt_a, dt_b], dim=cat_dim)
            self.assertEqual(result.placements, expected_placements)
            self.assertEqual(
                result.full_tensor(), torch.cat([global_a, global_b], dim=cat_dim)
            )
            # second call: should be a cache hit
            result = torch.cat([dt_a, dt_b], dim=cat_dim)
            hits, _ = _get_fast_path_sharding_prop_cache_stats()
            self.assertEqual(hits, 1)
            self.assertEqual(result.placements, expected_placements)
            self.assertEqual(
                result.full_tensor(), torch.cat([global_a, global_b], dim=cat_dim)
            )

    def test_foreach_mixed_dtensor_and_tensor(self):
        from torch.distributed.tensor.debug import (
            _clear_fast_path_sharding_prop_cache,
            _get_fast_path_sharding_prop_cache_stats,
        )
        from torch.distributed.tensor.experimental import implicit_replication

        mesh = self.build_device_mesh()
        with implicit_replication():
            _clear_fast_path_sharding_prop_cache()
            dt = distribute_tensor(
                torch.zeros(4, 4, device=self.device_type), mesh, [Shard(0)]
            )
            regular = torch.zeros(4, 4, device=self.device_type)

            torch._foreach_add_([dt, regular], 1)
            hits, misses = _get_fast_path_sharding_prop_cache_stats()
            self.assertEqual(misses, 1)
            self.assertEqual(
                dt.full_tensor(), torch.ones(4, 4, device=self.device_type)
            )
            self.assertEqual(regular, torch.ones(4, 4, device=self.device_type))

            torch._foreach_add_([dt, regular], 1)
            hits, misses = _get_fast_path_sharding_prop_cache_stats()
            self.assertEqual(hits, 1)

    def test_two_list_op_cache_collision(self):
        from torch.distributed.tensor._op_schema import RuntimeSchemaInfo
        from torch.distributed.tensor._ops.utils import replicate_op_strategy
        from torch.distributed.tensor.debug import (
            _clear_fast_path_sharding_prop_cache,
            _get_fast_path_sharding_prop_cache_stats,
        )

        mesh = self.build_device_mesh()
        op = torch.ops.testlib.modified_cat_op

        with op_strategy_context(
            op.default,
            replicate_op_strategy,
            schema_info=RuntimeSchemaInfo(needs_pytree=True),
        ):
            _clear_fast_path_sharding_prop_cache()
            a = distribute_tensor(torch.randn(4, 8), mesh, [Replicate()])
            b = distribute_tensor(torch.randn(4, 8), mesh, [Replicate()])

            op([a], [b])  # cache miss, populates cache
            result = op([a, b], [])  # different list sizes, should also miss
            hits, misses = _get_fast_path_sharding_prop_cache_stats()
            self.assertEqual(hits, 0)
            self.assertEqual(misses, 2)
            self.assertEqual(result.shape, torch.Size([8, 8]))

    def test_optional_tensor_cache_key(self):
        """Cache must distinguish op(t1, None, t2) from op(t1, t2, None).

        Uses a custom op with high static_argnum so that None args for
        optional Tensor? parameters would be dropped from the cache key
        without the is_none_or_undefined fix in handle_non_dtensor_arg.
        With same-spec DTensors the collision is deterministic.
        """
        from torch.distributed.tensor._op_schema import RuntimeSchemaInfo
        from torch.distributed.tensor._ops.utils import replicate_op_strategy
        from torch.distributed.tensor.debug import (
            _clear_fast_path_sharding_prop_cache,
            _get_fast_path_sharding_prop_cache_stats,
        )

        mesh = self.build_device_mesh()
        op = torch.ops.testlib.optional_clamp_op

        with op_strategy_context(
            op.default,
            replicate_op_strategy,
            schema_info=RuntimeSchemaInfo(static_argnum=3),
        ):
            _clear_fast_path_sharding_prop_cache()
            a = distribute_tensor(torch.randn(4, 8), mesh, [Shard(0)])

            op(a, a, None)  # miss 1: key should include None at position 2
            op(a, None, a)  # miss 2: key should include None at position 1

            hits, misses = _get_fast_path_sharding_prop_cache_stats()
            self.assertEqual(hits, 0)
            self.assertEqual(misses, 2)

    def test_optional_tensor_cache_key_python_slow_path(self):
        """Same as above but exercises the Python slow path via OpSchema directly.

        DTensor_OpSchema_recompute_comparison_key_impl must include None
        args for optional Tensor? parameters in the comparison key.
        """
        from torch.distributed.tensor._dtensor_spec import DTensorSpec
        from torch.distributed.tensor._op_schema import OpSchema, RuntimeSchemaInfo

        mesh = self.build_device_mesh()
        spec = DTensorSpec(mesh, (Shard(0),))
        op = torch.ops.testlib.optional_clamp_op.default

        schema1 = OpSchema(op, (spec, None, spec), {})
        schema1.schema_info = RuntimeSchemaInfo(static_argnum=3)
        schema1._recompute_comparison_key()

        schema2 = OpSchema(op, (spec, spec, None), {})
        schema2.schema_info = RuntimeSchemaInfo(static_argnum=3)
        schema2._recompute_comparison_key()

        self.assertNotEqual(hash(schema1), hash(schema2))
        self.assertNotEqual(schema1, schema2)


class TestNewEmptyStridedUneven(DTensorContinuousTestBase):
    world_size = NUM_DEVICES

    @with_comms
    def test_backward_no_allgather(self):
        """Backward on unevenly-sharded DTensor should not allgather (issue #107661)."""
        mesh = self.build_device_mesh()
        placement = (Shard(1),)
        x = torch.randn(12, self.world_size * 2 + 1, requires_grad=True)
        dt = distribute_tensor(x, mesh, placement)
        comm_mode = CommDebugMode()
        with comm_mode:
            (dt.to_local() * 2).sum().backward()
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(dt.grad.placements, placement)
        self.assertTrue(dt.grad._local_tensor.is_contiguous())
        self.assertEqual(
            dt.grad._local_tensor,
            torch.full_like(dt.grad._local_tensor, 2.0),
        )

    @with_comms
    def test_new_empty_propagates_partial(self):
        """new_empty/new_empty_strided on a Partial DTensor should inherit Partial.

        Uninitialized memory will be overwritten immediately, so the placement
        only needs to match the source of the subsequent write. Without this,
        copy_ from a Partial source to a Replicate destination triggers an
        unwanted all-reduce (issue #180486).
        """
        mesh = self.build_device_mesh()
        partial_dt = DTensor.from_local(
            torch.randn(4, 8, device=self.device_type),
            device_mesh=mesh,
            placements=[Partial()],
        )

        empty_dt = partial_dt.new_empty(partial_dt.shape)
        self.assertEqual(empty_dt.placements, (Partial(),))

        empty_strided_dt = partial_dt.new_empty_strided(
            partial_dt.shape, partial_dt.stride()
        )
        self.assertEqual(empty_strided_dt.placements, (Partial(),))

        # Initialized factories must keep Replicate, otherwise their values
        # would be incorrect after a Partial reduction (e.g. ones * world_size).
        ones_dt = partial_dt.new_ones(partial_dt.shape)
        self.assertEqual(ones_dt.placements, (Replicate(),))

    @with_comms
    def test_backward_partial_grad_with_transpose(self):
        """Backward preserves Partial placement when grad is non-contiguous (issue #180486).

        When a Replicate DTensor parameter is used with to_local(grad_placements=[Partial()]),
        and the backward produces a non-contiguous gradient (e.g. via transpose), autograd's
        layout invariant calls new_empty_strided + copy_ to fix strides. This must preserve
        the Partial placement rather than defaulting to Replicate.
        """
        mesh = self.build_device_mesh()

        class _Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 8, 8))
                self._grad_placement = None

            def forward(self, x):
                w = self.weight
                if isinstance(w, DTensor):
                    w = w.to_local(grad_placements=[Partial()])

                    def _capture(param, model=self):
                        if param.grad is not None and isinstance(param.grad, DTensor):
                            model._grad_placement = param.grad.placements

                    self.weight.register_post_accumulate_grad_hook(_capture)

                # transpose backward produces non-contiguous grad
                w = w.transpose(1, 2).contiguous()
                return torch.mm(x, w[0])

        model = _Model().to(self.device_type)
        with torch.no_grad():
            model.weight = torch.nn.Parameter(
                DTensor.from_local(
                    model.weight.data,
                    device_mesh=mesh,
                    placements=[Replicate()],
                )
            )

        x = torch.randn(2, 8, device=self.device_type, requires_grad=True)
        out = model(x)
        out.sum().backward()

        self.assertIsNotNone(model._grad_placement)
        self.assertTrue(
            all(isinstance(p, Partial) for p in model._grad_placement),
            lambda msg: f"{msg}\nExpected Partial grad placement, got {model._grad_placement}",
        )

    @with_comms
    def test_backward_channels_last(self):
        """Backward preserves channels-last stride order for unevenly-sharded DTensor."""
        mesh = self.build_device_mesh()
        placement = (Shard(2),)
        # H=2*world_size+1 ensures uneven sharding on dim 2
        x = torch.randn(2, 3, self.world_size * 2 + 1, 4).to(
            memory_format=torch.channels_last
        )
        x.requires_grad_(True)
        dt = distribute_tensor(x, mesh, placement)
        comm_mode = CommDebugMode()
        with comm_mode:
            (dt.to_local() * 2).sum().backward()
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(dt.grad.placements, placement)
        self.assertTrue(
            dt.grad._local_tensor.is_contiguous(memory_format=torch.channels_last)
        )
        self.assertEqual(
            dt.grad._local_tensor,
            torch.full_like(dt.grad._local_tensor, 2.0),
        )


if __name__ == "__main__":
    run_tests()
