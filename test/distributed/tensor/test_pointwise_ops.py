# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import math
from collections.abc import Callable, Sequence
from typing import Any
from unittest import skip

import torch
import torch.utils._pytree as pytree
from torch import Tensor
from torch.distributed.tensor import (
    DeviceMesh,
    distribute_tensor,
    DTensor,
    init_device_mesh,
    Partial,
    Placement,
    Replicate,
    Shard,
)
from torch.distributed.tensor._ops._math_ops import _NormPartial
from torch.distributed.tensor.debug import _clear_sharding_prop_cache, CommDebugMode
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorContinuousTestBase,
    DTensorOpTestBase,
    DTensorTestBase,
    LocalDTensorContinuousTestBase,
    LocalDTensorOpTestBase,
    map_local_for_rank,
    skip_unless_torch_gpu,
    with_comms,
)


def no_op():
    return None


def deepcopy_convert_to_dtensor(
    val: Any,
    device_mesh: DeviceMesh,
    placements: Sequence[Placement],
) -> Any:
    """
    Recursively convert (over Sequence and Dict types) Tensors into DTensors.

    :param device_mesh: the DeviceMesh to use.
    :param placements: the Placement list to use.
    :return: the transformed structure.
    """

    def f(x):
        if isinstance(x, Tensor) and not isinstance(x, DTensor):
            return distribute_tensor(
                x,
                device_mesh=device_mesh,
                placements=placements,
            )
        return x

    return pytree.tree_map(f, [val])[0]


def deepcopy_convert_from_dtensor(val: Any) -> Any:
    """
    Recursive convert any DTensor to local Tensor.

    :param val: the structure to coerce.
    :return: the coerced structure.
    """

    def f(x):
        if isinstance(x, DTensor):
            return x.full_tensor()
        return x

    return pytree.tree_map(f, [val])[0]


class DistElementwiseOpsTest(DTensorOpTestBase):
    def _compare_pairwise_ops(
        self,
        *,
        device_mesh: DeviceMesh,
        placements: Sequence[Placement],
        op: Callable,
        pre_op_fn: Callable | None = None,
        args: Sequence[Any] = (),
        kwargs: dict[str, Any] | None = None,
    ):
        if pre_op_fn is None:
            pre_op_fn = no_op

        if not kwargs:
            kwargs = {}

        dargs = deepcopy_convert_to_dtensor(
            args,
            device_mesh=device_mesh,
            placements=placements,
        )
        dkwargs = deepcopy_convert_to_dtensor(
            kwargs,
            device_mesh=device_mesh,
            placements=placements,
        )

        pre_op_fn()

        # run the reference first, in case the call is broken;
        # it's better to debug an incorrect call at this point.
        reference_result = op(*args, **kwargs)

        pre_op_fn()

        dist_result = op(*dargs, **dkwargs)

        collected_result = deepcopy_convert_from_dtensor(dist_result)

        self.assertEqualOnRank(reference_result, collected_result)

    # TODO: We need to add CPU tests for ops in the future.
    def _run_sharded_elementwise_ops(
        self,
        *,
        device_mesh: DeviceMesh,
        placements: Sequence[Placement],
        pre_op_fn: Callable | None = None,
        input_size: Sequence[int],
        op: Callable,
        **kwargs,
    ):
        if pre_op_fn is None:
            pre_op_fn = no_op

        input_tensor = torch.randn(
            *input_size,
            device=self.device_type,
            requires_grad=True,
        )

        self._compare_pairwise_ops(
            device_mesh=device_mesh,
            placements=placements,
            pre_op_fn=pre_op_fn,
            op=op,
            args=(input_tensor,),
            kwargs=kwargs,
        )

    @with_comms
    @skip("This test will sometimes hang and a timeout error will be thrown")
    def test_partial_add(self):
        device_mesh = self.build_device_mesh()
        d_1 = DTensor.from_local(torch.rand(2, 2), device_mesh, [Partial()])
        d_2 = DTensor.from_local(torch.rand(2, 2), device_mesh, [Partial()])
        d_3 = d_1 + d_2
        self.assertTrue(d_3._spec.placements[0].is_partial())

    @with_comms
    def test_partial_replicate_add(self):
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        for reduce_op in ("sum", "avg"):
            d_1 = DTensor.from_local(
                torch.rand(2, 2),
                device_mesh,
                [Partial(reduce_op=reduce_op)],
            )
            d_2 = DTensor.from_local(
                torch.rand(2, 1),
                device_mesh,
                [Replicate()],
                run_check=True,
            )

            with comm_mode:
                d_3 = d_1 + d_2

            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(d_3.placements, (Partial(reduce_op=reduce_op),))
            self.assertEqual(d_3.full_tensor(), d_1.full_tensor() + d_2.full_tensor())

    @with_comms
    def test_activations(self):
        device_mesh = self.build_device_mesh()
        self._run_sharded_elementwise_ops(
            device_mesh=device_mesh,
            placements=[Shard(0)],
            input_size=(8, 5),
            op=torch.nn.functional.gelu,
        )
        self._run_sharded_elementwise_ops(
            device_mesh=device_mesh,
            placements=[Replicate()],
            input_size=(8, 5),
            op=torch.nn.functional.gelu,
        )
        self._run_sharded_elementwise_ops(
            device_mesh=device_mesh,
            placements=[Shard(1)],
            input_size=(3, 12),
            op=torch.nn.functional.relu,
        )
        self._run_sharded_elementwise_ops(
            device_mesh=device_mesh,
            placements=[Replicate()],
            input_size=(8, 5),
            op=torch.nn.functional.relu,
        )
        self._run_sharded_elementwise_ops(
            device_mesh=device_mesh,
            placements=[Shard(0)],
            input_size=(8, 5),
            op=torch.sigmoid,
        )
        self._run_sharded_elementwise_ops(
            device_mesh=device_mesh,
            placements=[Replicate()],
            input_size=(8, 5),
            op=torch.sigmoid,
        )

    @with_comms
    @skip(
        "testing RNG based ops is broken: https://github.com/pytorch/PiPPy/issues/494"
    )
    def test_dropout(self):
        device_mesh = self.build_device_mesh()

        def _reset_random_seed():
            torch.manual_seed(self.rank + 4)

        self._run_sharded_elementwise_ops(
            device_mesh=device_mesh,
            placements=[Shard(0)],
            input_size=(8, 5),
            op=torch.nn.functional.dropout,
            pre_op_fn=_reset_random_seed,
            p=0.4,
            training=False,
        )
        self._run_sharded_elementwise_ops(
            device_mesh=device_mesh,
            placements=[Shard(1)],
            input_size=(3, 14),
            op=torch.nn.functional.dropout,
            pre_op_fn=_reset_random_seed,
            p=0.5,
            training=True,
        )

    @with_comms
    @skip_unless_torch_gpu
    def test_dropout_backward(self):
        device_mesh = self.build_device_mesh()
        placements = [Shard(0)]

        input_size = (8, 5)

        grad_output = torch.rand(
            input_size,
            device=self.device_type,
            requires_grad=True,
        )
        mask = (
            torch.rand(
                input_size,
                device=self.device_type,
                requires_grad=False,
            )
            < 0.8
        )

        self._compare_pairwise_ops(
            device_mesh=device_mesh,
            placements=placements,
            op=torch.ops.aten.native_dropout_backward,
            kwargs=dict(
                grad_output=grad_output,
                mask=mask,
                scale=0.3,
            ),
        )

    @with_comms
    @skip_unless_torch_gpu
    def test_dropout_partial_redistributes(self):
        """Dropout on Partial input redistributes to Replicate first (no error)."""
        device_mesh = self.build_device_mesh()
        input_tensor = torch.randn(8, 5, device=self.device_type)
        dt = DTensor.from_local(input_tensor, device_mesh, [Partial("sum")])
        result = torch.nn.functional.dropout(dt, training=True)
        self.assertIsInstance(result, DTensor)
        self.assertEqual(result.placements, (Replicate(),))

    @with_comms
    def test_mul_out(self):
        device_mesh = self.build_device_mesh()
        torch.manual_seed(self.rank)
        shard_spec = [Shard(0)]
        input_size = (8, 4)
        input_tensor = torch.randn(*input_size, device=self.device_type)
        dtensor = DTensor.from_local(input_tensor, device_mesh, shard_spec)

        other_tensor = torch.randn(*input_size, device=self.device_type)
        other_dtensor = DTensor.from_local(other_tensor, device_mesh, shard_spec)

        output_tensor = torch.randn(*input_size, device=self.device_type)
        output_dtensor = DTensor.from_local(output_tensor, device_mesh, shard_spec)
        dt = torch.mul(dtensor, other_dtensor, out=output_dtensor)
        expected = torch.mul(input_tensor, other_tensor, out=output_tensor)
        self.assertEqual(input_tensor, dtensor.to_local())
        self.assertEqual(expected, dt.to_local())

    @with_comms
    def test_mul_out_partial(self):
        device_mesh = self.build_device_mesh()
        input_size = (8, 4)
        # P(sum) * R -> P(sum), with out= kwarg
        partial_tensor = DTensor.from_local(
            torch.ones(*input_size, device=self.device_type),
            device_mesh,
            [Partial("sum")],
        )
        replicate_tensor = DTensor.from_local(
            torch.full(input_size, 2.0, device=self.device_type),
            device_mesh,
            [Replicate()],
            run_check=False,
        )
        output_tensor = DTensor.from_local(
            torch.empty(*input_size, device=self.device_type),
            device_mesh,
            [Partial("sum")],
        )
        dt = torch.mul(partial_tensor, replicate_tensor, out=output_tensor)
        self.assertEqual(dt.placements, (Partial("sum"),))
        self.assertEqual(output_tensor.placements, (Partial("sum"),))

    @with_comms
    def test_mul_partial(self):
        # we only test the partial behavior for mul op as other placement
        # behaviors should be well tested in test_dtensor_ops.py
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()
        # 1. simple test for partial * partial
        d_1 = DTensor.from_local(torch.ones(2, 2), device_mesh, [Partial()])
        d_2 = DTensor.from_local(torch.ones(2, 2), device_mesh, [Partial()])
        with comm_mode:
            d_3 = d_1 * d_2
        comm_counts = comm_mode.get_total_counts()
        self.assertEqual(comm_counts, 1)
        self.assertTrue(isinstance(d_3, DTensor))
        self.assertEqual(d_3.placements, (Partial(),))
        self.assertEqual(d_3.to_local(), torch.ones(2, 2) * (self.world_size))

        # 2. test the partial input DTensor * scalar/replicate input
        input = torch.full((8, 8), 1.0, device=self.device_type)

        # test for different types of other inputs
        other_inps = (
            2.0,  # scalar
            torch.tensor(2.0, device=self.device_type),  # scalar tensor
            torch.full((8, 8), 2.0, device=self.device_type),  # tensor
        )

        for partial_op in ["sum", "avg"]:
            expected_p_out = (
                input * self.world_size * 2.0 if partial_op == "sum" else input * 2.0
            )

            d_input = DTensor.from_local(input, device_mesh, [Partial(partial_op)])

            for other_inp in other_inps:
                if isinstance(other_inp, Tensor) and other_inp.numel() > 1:
                    d_other = distribute_tensor(other_inp, device_mesh, [Replicate()])
                else:
                    d_other = other_inp

                with comm_mode:
                    z = d_input * d_other

                comm_counts = comm_mode.get_total_counts()
                self.assertEqual(comm_counts, 0)
                self.assertTrue(isinstance(z, DTensor))
                self.assertEqual(z.placements, (Partial(partial_op),))
                self.assertEqual(z.full_tensor(), expected_p_out)

        # test other partial to assert the partial not getting propagated
        d_input = DTensor.from_local(input, device_mesh, [Partial("max")])
        d_other = distribute_tensor(torch.ones(8, 8), device_mesh, [Replicate()])

        z = d_input * d_other
        self.assertEqual(z.placements, (Replicate(),))
        self.assertEqual(z.to_local(), input)

    @with_comms
    def test_div_partial(self):
        # we only test the partial behavior for div op as other placement
        # behaviors should be well tested in test_dtensor_ops.py
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        # 1. test the partial input DTensor / scalar/replicate input
        # (a1 + a2) / b = a1/b + a2/b holds for a nonzero b. A tensor divisor's
        # values are unknown during propagation; a zero in it gives nan where
        # the reduced value would be inf ((2 + -1) / 0 = inf, but
        # 2/0 + -1/0 = nan), which is accepted as a known gap.
        input = torch.full((8, 8), 2.0, device=self.device_type)

        # test for different types of other inputs
        other_inps = (
            2.0,  # scalar
            torch.tensor(2.0, device=self.device_type),  # scalar tensor
            torch.full((8, 8), 2.0, device=self.device_type),  # tensor
        )

        for partial_op in ["sum", "avg"]:
            expected_p_out = (
                input * self.world_size / 2.0 if partial_op == "sum" else input / 2.0
            )

            d_input = DTensor.from_local(input, device_mesh, [Partial(partial_op)])

            for other_inp in other_inps:
                if isinstance(other_inp, Tensor) and other_inp.numel() > 1:
                    d_other = distribute_tensor(other_inp, device_mesh, [Replicate()])
                else:
                    d_other = other_inp

                with comm_mode:
                    z = d_input / d_other

                comm_counts = comm_mode.get_total_counts()
                self.assertEqual(comm_counts, 0)
                self.assertTrue(isinstance(z, DTensor))
                self.assertEqual(z.placements, (Partial(partial_op),))
                self.assertEqual(z.full_tensor(), expected_p_out)

            # In-place division keeps self's pending reduction too.
            d_inplace = DTensor.from_local(
                input.clone(), device_mesh, [Partial(partial_op)]
            )
            d_other = distribute_tensor(
                torch.full((8, 8), 2.0, device=self.device_type),
                device_mesh,
                [Replicate()],
            )
            with comm_mode:
                d_inplace.div_(d_other)
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(d_inplace.placements, (Partial(partial_op),))
            self.assertEqual(d_inplace.full_tensor(), expected_p_out)

            # A Python scalar divisor of div.Scalar is known during propagation,
            # so a zero one reduces first instead of turning mixed-sign
            # per-rank terms into inf - inf = nan.
            mixed = map_local_for_rank(
                self.rank,
                lambda rank: torch.full(
                    (8, 8),
                    float(self.world_size) if rank == 0 else -1.0,
                    device=self.device_type,
                ),
            )
            d_mixed = DTensor.from_local(mixed, device_mesh, [Partial(partial_op)])
            expected_zero_div = d_mixed.full_tensor() / 0.0
            z = torch.ops.aten.div.Scalar(d_mixed, 2.0)
            self.assertEqual(z.placements, (Partial(partial_op),))
            self.assertEqual(z.full_tensor(), d_mixed.full_tensor() / 2.0)
            z = torch.ops.aten.div.Scalar(d_mixed, 0.0)
            self.assertEqual(z.placements, (Replicate(),))
            self.assertEqual(z.full_tensor(), expected_zero_div)
            # In-place div_.Scalar cannot reduce self first, so it keeps the
            # partial with no communication, also for a zero divisor (where
            # the result is the accepted nan-vs-inf gap).
            for divisor in (2.0, 0.0):
                d_inplace = DTensor.from_local(
                    input.clone(), device_mesh, [Partial(partial_op)]
                )
                with comm_mode:
                    torch.ops.aten.div_.Scalar(d_inplace, divisor)
                self.assertEqual(comm_mode.get_total_counts(), 0)
                self.assertEqual(d_inplace.placements, (Partial(partial_op),))
                if divisor != 0.0:
                    self.assertEqual(
                        d_inplace.full_tensor(), expected_p_out * 2.0 / divisor
                    )

        # test other partial to assert the partial not getting propagated
        d_input = DTensor.from_local(input, device_mesh, [Partial("max")])
        d_other = distribute_tensor(
            torch.full((8, 8), 2.0, device=self.device_type), device_mesh, [Replicate()]
        )

        z = d_input / d_other
        self.assertEqual(z.placements, (Replicate(),))
        self.assertEqual(z.to_local(), input / 2.0)

    @with_comms
    def test_xlog1py_partial(self):
        # xlog1py(x, y) = x * log1p(y) (0 where x == 0) is linear in x only
        # while log1p(y) is finite, i.e. -1 < y < inf. Otherwise mixed-sign
        # per-rank terms of a pending sum give nan: for locals summing to 0,
        # the answer is xlog1py(0, y) = 0.
        device_mesh = self.build_device_mesh()
        zero_sum = map_local_for_rank(
            self.rank,
            lambda rank: torch.full(
                (4,),
                float(self.world_size - 1) if rank == 0 else -1.0,
                device=self.device_type,
            ),
        )
        d_x = DTensor.from_local(zero_sum, device_mesh, [Partial("sum")])
        x = d_x.full_tensor()
        self.assertEqual(x, torch.zeros(4, device=self.device_type))
        # A Replicate tensor y passes the partial through (its values are not
        # known during propagation).
        y = torch.tensor([0.0, 0.5, 1.0, 2.0], device=self.device_type)
        d_y = distribute_tensor(y, device_mesh, [Replicate()])
        out = torch.special.xlog1py(d_x, d_y)
        self.assertEqual(out.placements, (Partial("sum"),))
        self.assertEqual(out.full_tensor(), torch.special.xlog1py(x, y))
        # A Python scalar y is known, so it passes through only when it is safe.
        for scalar, keeps_partial in (
            (0.5, True),
            (-1.0, False),
            (-2.0, False),
            (math.inf, False),
        ):
            out = torch.special.xlog1py(d_x, scalar)
            self.assertEqual(
                out.placements[0].is_partial(), keeps_partial, msg=str(scalar)
            )
            self.assertEqual(
                out.full_tensor(), torch.special.xlog1py(x, scalar), msg=str(scalar)
            )
        # The kernel rounds y to the compute dtype first: -0.99999999 is
        # -1.0 in float32 and -0.999 is -1.0 in bfloat16, so these reduce.
        for dtype, scalar in ((torch.float32, -0.99999999), (torch.bfloat16, -0.999)):
            d_x_t = d_x.to(dtype)
            out = torch.special.xlog1py(d_x_t, scalar)
            self.assertFalse(out.placements[0].is_partial(), msg=f"{dtype} {scalar}")
            self.assertEqual(
                out.full_tensor(),
                torch.special.xlog1py(x.to(dtype), scalar),
                msg=f"{dtype} {scalar}",
            )

    @with_comms
    def test_masked_fill_scalar(self):
        """Test masked_fill_ with scalar value."""
        device_mesh = self.build_device_mesh()

        # Test with deterministic values to avoid random seed issues in threaded tests
        # Test with Shard(0) placement
        input_tensor = torch.arange(
            40, dtype=torch.float32, device=self.device_type
        ).reshape(8, 5)
        mask = input_tensor > 20
        fill_value = -999.0

        # Create DTensor
        dt_input = distribute_tensor(input_tensor.clone(), device_mesh, [Shard(0)])
        dt_mask = distribute_tensor(mask, device_mesh, [Shard(0)])

        # Perform in-place masked_fill
        input_tensor.masked_fill_(mask, fill_value)
        dt_input.masked_fill_(dt_mask, fill_value)

        # Compare results
        self.assertEqual(input_tensor, dt_input.full_tensor())

        # Test with Replicate placement
        input_tensor2 = (
            torch.arange(40, dtype=torch.float32, device=self.device_type).reshape(8, 5)
            - 20
        )
        mask2 = input_tensor2 < 0
        fill_value2 = 42.0

        dt_input2 = distribute_tensor(input_tensor2.clone(), device_mesh, [Replicate()])
        dt_mask2 = distribute_tensor(mask2, device_mesh, [Replicate()])

        input_tensor2.masked_fill_(mask2, fill_value2)
        dt_input2.masked_fill_(dt_mask2, fill_value2)

        self.assertEqual(input_tensor2, dt_input2.full_tensor())

        # Test with Shard(1) placement
        input_tensor3 = torch.arange(
            48, dtype=torch.float32, device=self.device_type
        ).reshape(4, 12)
        mask3 = input_tensor3 % 2 == 0  # even numbers
        fill_value3 = 0.0

        dt_input3 = distribute_tensor(input_tensor3.clone(), device_mesh, [Shard(1)])
        dt_mask3 = distribute_tensor(mask3, device_mesh, [Shard(1)])

        input_tensor3.masked_fill_(mask3, fill_value3)
        dt_input3.masked_fill_(dt_mask3, fill_value3)

        self.assertEqual(input_tensor3, dt_input3.full_tensor())

    @with_comms
    def test_inplace_op_partial_to_replicate(self):
        # test that in-place operations that require redistribution raise an error
        # to preserve aliasing semantics (issue #163374)
        device_mesh = self.build_device_mesh()

        input_tensor = torch.tensor(64.0, device=self.device_type)
        partial_dt = DTensor.from_local(
            input_tensor, device_mesh, placements=(Partial(),)
        )

        self.assertTrue(partial_dt.placements[0].is_partial())

        # Inplace ops that require placement changes (Partial -> Replicate) should error
        with self.assertRaisesRegex(
            RuntimeError,
            "in-place operations that require placement changes are not supported",
        ):
            partial_dt.clamp_(max=10)

    @with_comms
    def test_threshold_partial(self):
        # threshold(x, threshold, value) is non-decreasing only when value <= threshold.
        # When value > threshold, Partial(max)/Partial(min) must not be preserved,
        # and sharding propagation should redistribute to Replicate.
        mesh = self.build_device_mesh()

        # Test Partial(max) with rank-dependent data where rank 0 has -2.0 (<= threshold)
        # and other ranks have 1.0 (> threshold, < value=5.0).
        # If Partial(max) were incorrectly preserved when value > threshold, rank 0 would evaluate
        # threshold(-2.0, 0, 5) = 5.0 locally, causing an incorrect reduced max of 5.0 instead of 1.0.
        local_max = map_local_for_rank(
            self.rank,
            lambda rank: torch.tensor(
                [-2.0 if rank == 0 else 1.0], device=self.device_type
            ),
        )
        dt_max = DTensor.from_local(local_max, mesh, [Partial("max")])

        # value <= threshold: preserves Partial(max)
        y_max_ok = torch.nn.functional.threshold(dt_max, 0.0, 0.0)
        self.assertEqual(y_max_ok.placements, (Partial("max"),))
        self.assertEqual(
            y_max_ok.full_tensor(),
            torch.tensor([1.0], device=self.device_type),
        )

        # value > threshold: redistributes to Replicate
        y_max_redist = torch.nn.functional.threshold(dt_max, 0.0, 5.0)
        self.assertEqual(y_max_redist.placements, (Replicate(),))
        self.assertEqual(
            y_max_redist.full_tensor(),
            torch.tensor([1.0], device=self.device_type),
        )

        # Test Partial(min) with rank-dependent data
        local_min = map_local_for_rank(
            self.rank,
            lambda rank: torch.tensor(
                [-2.0 if rank == 0 else 1.0], device=self.device_type
            ),
        )
        dt_min = DTensor.from_local(local_min, mesh, [Partial("min")])

        # value <= threshold: preserves Partial(min)
        y_min_ok = torch.nn.functional.threshold(dt_min, 0.0, 0.0)
        self.assertEqual(y_min_ok.placements, (Partial("min"),))
        self.assertEqual(
            y_min_ok.full_tensor(),
            torch.tensor([0.0], device=self.device_type),
        )

        # value > threshold: redistributes to Replicate
        y_min_redist = torch.nn.functional.threshold(dt_min, 0.0, 5.0)
        self.assertEqual(y_min_redist.placements, (Replicate(),))
        self.assertEqual(
            y_min_redist.full_tensor(),
            torch.tensor([5.0], device=self.device_type),
        )

        # Test unsigned integer dtype with negative scalar value.
        # In uint8, -1 wraps to 255 in C++ kernel, so value (255) > threshold (3).
        # Sharding propagation must evaluate value > threshold in uint8 and redistribute to Replicate.
        local_uint8 = map_local_for_rank(
            self.rank,
            lambda rank: torch.tensor(
                [1 if rank == 0 else 4], dtype=torch.uint8, device=self.device_type
            ),
        )
        dt_uint8 = DTensor.from_local(local_uint8, mesh, [Partial("max")])
        y_uint8_neg = torch.nn.functional.threshold(dt_uint8, 3, -1)
        self.assertEqual(y_uint8_neg.placements, (Replicate(),))
        self.assertEqual(
            y_uint8_neg.full_tensor(),
            torch.tensor([4], dtype=torch.uint8, device=self.device_type),
        )

        # When value <= threshold in uint8, Partial(max) is preserved
        y_uint8_ok = torch.nn.functional.threshold(dt_uint8, 3, 1)
        self.assertEqual(y_uint8_ok.placements, (Partial("max"),))
        self.assertEqual(
            y_uint8_ok.full_tensor(),
            torch.tensor([4], dtype=torch.uint8, device=self.device_type),
        )

    @with_comms
    @parametrize("placement", [Replicate(), Shard(0)])
    def test_mul_scalar_complex(self, placement):
        # aten.mul.Scalar puts its Scalar argument in the sharding cache key,
        # whose hash used to reject complex values. torch.polar's backward calls
        # aten.mul.Scalar(result, 1j).
        mesh = self.build_device_mesh()
        # Take references from the DTensors: ranks may draw different data.
        dt = distribute_tensor(
            torch.randn(8, device=self.device_type), mesh, [placement]
        )
        x = dt.full_tensor()
        for scalar in (1j, 2 - 1j):
            result = torch.ops.aten.mul.Scalar(dt, scalar)
            self.assertEqual(result.full_tensor(), x * scalar)

        abs_ = torch.rand(8, device=self.device_type) + 0.5
        d_abs = distribute_tensor(abs_, mesh, [placement]).requires_grad_()
        angle = torch.randn(8, device=self.device_type)
        d_angle = distribute_tensor(angle, mesh, [placement]).requires_grad_()
        torch.polar(d_abs, d_angle).real.sum().backward()
        abs_ = d_abs.full_tensor().detach().requires_grad_()
        angle = d_angle.full_tensor().detach().requires_grad_()
        torch.polar(abs_, angle).real.sum().backward()
        self.assertEqual(d_abs.grad.full_tensor(), abs_.grad)
        self.assertEqual(d_angle.grad.full_tensor(), angle.grad)

    @with_comms
    def test_inplace_binary_empty_shard_replicate_rhs(self):
        # A Shard(0) self with fewer rows than ranks has empty shards. The
        # Replicate RHS must be sharded to match it, since self cannot be
        # redistributed (FSDP2 + Muon on [1, N] params, issue #207121).
        device_mesh = self.build_device_mesh()
        for rows in (1, self.world_size + 1):
            x = torch.arange(rows * 8, device=self.device_type).view(rows, 8).float()
            y = torch.linspace(-1, 1, rows * 8, device=self.device_type).view(rows, 8)
            dx = distribute_tensor(x, device_mesh, [Shard(0)])
            dy = distribute_tensor(y, device_mesh, [Replicate()])
            dx.add_(dy)
            self.assertEqual(dx.placements, (Shard(0),))
            self.assertEqual(dx.full_tensor(), x + y)
            dx.mul_(dy)
            self.assertEqual(dx.full_tensor(), (x + y) * y)

            # Out-of-place reuses the existing layout instead of gathering.
            dx = distribute_tensor(x, device_mesh, [Shard(0)])
            with CommDebugMode() as comm_mode:
                out = dx + dy
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(out.placements, (Shard(0),))
            self.assertEqual(out.full_tensor(), x + y)

    @with_comms
    def test_uneven_peer_layout_only_for_pointwise(self):
        # Copying a same-shaped input's uneven layout onto a Replicate input is
        # only accepted for pointwise ops. linalg_cross allows uneven sharding
        # but is not pointwise, so with a Shard(0) input that has empty shards
        # it keeps gathering instead of sharding the Replicate input.
        device_mesh = self.build_device_mesh()
        a = torch.tensor([[1.0, 2.0, 3.0]], device=self.device_type)
        b = torch.tensor([[-2.0, 0.5, 4.0]], device=self.device_type)
        da = distribute_tensor(a, device_mesh, [Shard(0)])
        db = distribute_tensor(b, device_mesh, [Replicate()])
        out = torch.linalg.cross(da, db, dim=1)
        self.assertEqual(out.placements, (Replicate(),))
        self.assertEqual(out.full_tensor(), torch.linalg.cross(a, b, dim=1))

    @with_comms
    def test_mul_div_scalar_partial(self):
        aten = torch.ops.aten
        mesh = self.build_device_mesh()

        # regular partial *,/ scalar
        local_tensor = map_local_for_rank(self.rank, lambda rank: torch.tensor([rank]))

        dt = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Partial("sum")]
        )

        res = aten.mul.Scalar(dt, 2)
        self.assertEqual(
            res.to_local(),
            map_local_for_rank(self.rank, lambda rank: torch.tensor([rank * 2])),
        )

        self.assertTrue(res._spec.placements[0].is_partial())
        res = res.redistribute(dt.device_mesh, placements=[Replicate()])
        expected = sum(i for i in range(self.world_size)) * 2
        self.assertEqual(res.full_tensor(), expected)

        res = aten.div.Scalar(dt, 2)
        self.assertEqual(
            res.to_local(),
            map_local_for_rank(self.rank, lambda rank: torch.tensor([rank / 2])),
        )

        self.assertTrue(res._spec.placements[0].is_partial())
        res = res.redistribute(dt.device_mesh, placements=[Replicate()])
        expected = sum(i for i in range(self.world_size)) / 2
        self.assertEqual(res.full_tensor(), expected)

    @with_comms
    def test_mul_div_scalar_norm_partial(self):
        mesh = self.build_device_mesh()
        aten = torch.ops.aten
        local_tensor = torch.tensor([1.0, 1.0, 7.0, 7.0])
        dt = distribute_tensor(local_tensor, mesh, [Shard(0)])

        norm = dt.norm()
        self.assertTrue(isinstance(norm._spec.placements[0], _NormPartial))

        self.assertEqual(aten.mul.Scalar(norm, 2).full_tensor(), 20)
        self.assertEqual(aten.div.Scalar(norm, 2).full_tensor(), 5)
        self.assertEqual(aten.mul.Scalar(norm, -2).full_tensor(), -20)
        self.assertEqual(aten.div.Scalar(norm, -2).full_tensor(), -5)

    @with_comms
    def test_add_sub_scalar_partial(self):
        mesh = self.build_device_mesh()

        rank = self.rank

        # regular partial + scalar -> replicate
        local_tensor = map_local_for_rank(rank, lambda rank: torch.tensor([rank]))

        dt = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Partial("sum")]
        )

        res = dt + 1
        expected = sum(i for i in range(self.world_size)) + 1
        self.assertEqual(res.full_tensor(), expected)
        self.assertTrue(res._spec.placements[0].is_replicate())

        # regular partial - scalar -> replicate
        local_tensor = map_local_for_rank(rank, lambda rank: torch.tensor([rank]))

        dt = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Partial("sum")]
        )

        res = dt - 1
        expected = sum(i for i in range(self.world_size)) - 1
        self.assertEqual(res.full_tensor(), expected)
        self.assertTrue(res._spec.placements[0].is_replicate())

        res = 7 - dt
        expected = 7 - sum(i for i in range(self.world_size))
        self.assertEqual(res.full_tensor(), expected)
        self.assertTrue(res._spec.placements[0].is_replicate())

        # regular partial + regular partial -> partial
        res = dt + dt
        self.assertEqual(res.to_local(), rank + rank)
        self.assertTrue(res._spec.placements[0].is_partial())
        res = res.redistribute(dt.device_mesh, placements=[Replicate()])
        expected = sum(i for i in range(self.world_size)) * 2
        self.assertEqual(res.full_tensor(), expected)

        # regular partial - regular partial -> partial
        res = dt - dt
        self.assertEqual(res.to_local(), rank - rank)
        self.assertTrue(res._spec.placements[0].is_partial())
        res = res.redistribute(dt.device_mesh, placements=[Replicate()])
        self.assertEqual(res.full_tensor(), 0)

    @with_comms
    def test_add_sub_scalar_norm_partial(self):
        mesh = self.build_device_mesh()

        # norm partial + scalar
        local_tensor = torch.tensor([1.0, 1.0, 7.0, 7.0])
        dt = distribute_tensor(local_tensor, mesh, [Shard(0)])

        norm = dt.norm()
        self.assertTrue(isinstance(norm._spec.placements[0], _NormPartial))
        norm = norm + 1

        self.assertEqual(norm.full_tensor(), 11)
        self.assertTrue(norm._spec.placements[0].is_replicate())

        dt = distribute_tensor(local_tensor, mesh, [Shard(0)])

        norm = dt.norm()
        self.assertTrue(isinstance(norm._spec.placements[0], _NormPartial))
        norm = norm - 1

        self.assertEqual(norm.full_tensor(), 9)
        self.assertTrue(norm._spec.placements[0].is_replicate())

    @with_comms
    @parametrize("op,reduce_op", [(torch.maximum, "max"), (torch.minimum, "min")])
    def test_two_partial_inputs_reduce_one(self, op, reduce_op):
        # torch.maximum/minimum of two Partial("max"/"min") inputs reduces one
        # input first. Passing both through is not allowed: NCCL's all_reduce
        # MAX/MIN ignores NaN, so a NaN in one input would hide that rank's value
        # of the other input.
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        input1 = torch.rand(8, 8) * self.rank
        input2 = torch.rand(8, 8) * (self.world_size - self.rank)

        d_input1 = DTensor.from_local(input1, device_mesh, [Partial(reduce_op)])
        d_input2 = DTensor.from_local(input2, device_mesh, [Partial(reduce_op)])

        with comm_mode:
            result = op(d_input1, d_input2)

        self.assertEqual(comm_mode.get_total_counts(), 1)
        # P(max), R -> P(max) keeps the other input pending
        self.assertEqual(result.placements, (Partial(reduce_op),))
        self.assertEqual(
            result.full_tensor(), op(d_input1.full_tensor(), d_input2.full_tensor())
        )

    @with_comms
    @parametrize("reduce_op", ["max", "min"])
    def test_partial_max_min_with_nan(self, reduce_op):
        # sign, sgn, nan_to_num, fmax and fmin map NaN to a number, so they must
        # not pass a pending Partial("max"/"min") through: the reduced input is
        # NaN, but applying the op first turns rank 0's NaN into a number that
        # loses the reduction to the other ranks' values.
        device_mesh = self.build_device_mesh()
        rows = torch.tensor([[5.0, -3.0]], device=self.device_type).repeat(
            self.world_size, 1
        )
        rows[0] = float("nan")
        sharded = distribute_tensor(rows, device_mesh, [Shard(0)])
        # Pending Partial(reduce_op) whose local value on rank r is rows[r]
        d_input = sharded.amax(0) if reduce_op == "max" else sharded.amin(0)
        self.assertEqual(d_input.placements, (Partial(reduce_op),))
        full_input = d_input.full_tensor()
        other = torch.full((2,), 2.0, device=self.device_type)
        d_other = distribute_tensor(other, device_mesh, [Replicate()])

        for op in (torch.sign, torch.sgn, torch.nan_to_num):
            self.assertEqual(op(d_input).full_tensor(), op(full_input))
        for op in (torch.fmax, torch.fmin):
            self.assertEqual(op(d_input, d_other).full_tensor(), op(full_input, other))
            self.assertEqual(op(d_other, d_input).full_tensor(), op(other, full_input))

        # fmax of two pending Partial("max") (fmin of two Partial("min")):
        # rank 0's NaN is replaced by its local value of the other input.
        rows2 = torch.full((self.world_size, 2), 2.0, device=self.device_type)
        rows2[0] = 1.0
        sharded2 = distribute_tensor(rows2, device_mesh, [Shard(0)])
        d_input2 = sharded2.amax(0) if reduce_op == "max" else sharded2.amin(0)
        op = torch.fmax if reduce_op == "max" else torch.fmin
        self.assertEqual(
            op(d_input, d_input2).full_tensor(), op(full_input, d_input2.full_tensor())
        )

    @with_comms
    @parametrize("reduce_op", ["max", "min"])
    def test_inplace_on_partial_max_min_raises(self, reduce_op):
        # The out-of-place versions of these ops reduce a pending
        # Partial("max"/"min") input first. An in-place op cannot change its
        # input's placement, so it raises instead.
        device_mesh = self.build_device_mesh()
        rows = torch.arange(
            2 * self.world_size, dtype=torch.float32, device=self.device_type
        ).reshape(self.world_size, 2)
        sharded = distribute_tensor(rows, device_mesh, [Shard(0)])
        d_input = sharded.amax(0) if reduce_op == "max" else sharded.amin(0)
        self.assertEqual(d_input.placements, (Partial(reduce_op),))
        d_other = distribute_tensor(
            torch.ones(2, device=self.device_type), device_mesh, [Replicate()]
        )

        inplace_ops = {
            "sign_": lambda x: x.sign_(),
            "sgn_": lambda x: x.sgn_(),
            "nan_to_num_": lambda x: x.nan_to_num_(),
            "add_": lambda x: x.add_(d_other),
            "sub_": lambda x: x.sub_(d_other),
            "_foreach_add_": lambda x: torch._foreach_add_([x], [d_other]),
            "_foreach_sub_": lambda x: torch._foreach_sub_([x], [d_other]),
        }
        for name, op in inplace_ops.items():
            with (
                self.subTest(op=name),
                self.assertRaisesRegex(
                    RuntimeError,
                    "in-place operations that require placement changes are not supported",
                ),
            ):
                op(d_input)

    @with_comms
    @parametrize("reduce_op", ["max", "min"])
    def test_modified_bessel_i1_partial_max_min_with_inf(self, reduce_op):
        # modified_bessel_i1 maps +-inf to NaN, so it must not pass a pending
        # Partial("max"/"min") through: rank 0's -inf (inf for min) loses the
        # reduction, but applying i1 first turns it into a NaN, which wins the
        # NaN-propagating reductions of this test's process groups.
        device_mesh = self.build_device_mesh()
        rows = torch.full((self.world_size, 1), 5.0, device=self.device_type)
        rows[0] = float("-inf") if reduce_op == "max" else float("inf")
        sharded = distribute_tensor(rows, device_mesh, [Shard(0)])
        d_input = sharded.amax(0) if reduce_op == "max" else sharded.amin(0)
        self.assertEqual(d_input.placements, (Partial(reduce_op),))
        i1 = torch.special.modified_bessel_i1
        self.assertEqual(i1(d_input).full_tensor(), i1(d_input.full_tensor()))

    @with_comms
    def test_neg_partial(self):
        # test that neg preserves Partial placement without communication
        # math: -(A1 + A2) = -A1 + -A2
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        input = torch.full((8, 8), 2.0, device=self.device_type)

        for partial_op in ["sum", "avg"]:
            expected_full = (
                torch.full((8, 8), -2.0 * self.world_size, device=self.device_type)
                if partial_op == "sum"
                else torch.full((8, 8), -2.0, device=self.device_type)
            )

            d_input = DTensor.from_local(input, device_mesh, [Partial(partial_op)])

            with comm_mode:
                z = torch.neg(d_input)

            comm_counts = comm_mode.get_total_counts()
            self.assertEqual(comm_counts, 0)
            self.assertTrue(isinstance(z, DTensor))
            self.assertEqual(z.placements, (Partial(partial_op),))
            self.assertEqual(z.full_tensor(), expected_full)

        # test non-sum/avg partial: neg is monotone decreasing, so
        # -max(A1, A2) = min(-A1, -A2), i.e. Partial("max") -> Partial("min")
        d_input = DTensor.from_local(input, device_mesh, [Partial("max")])

        with comm_mode:
            z = torch.neg(d_input)

        comm_counts = comm_mode.get_total_counts()
        self.assertEqual(comm_counts, 0)
        self.assertEqual(z.placements, (Partial("min"),))

        d_input = DTensor.from_local(input, device_mesh, [Partial("min")])

        with comm_mode:
            z = torch.neg(d_input)

        comm_counts = comm_mode.get_total_counts()
        self.assertEqual(comm_counts, 0)
        self.assertEqual(z.placements, (Partial("max"),))

    @with_comms
    def test_linear_ops_integer_partial_avg(self):
        # An integer Partial("avg") reduces as a wrapped sum followed by a
        # truncating division, so linear ops cannot be deferred through it.
        # With identical uint8 locals [1], avg is 1, but negating first gives
        # locals [255] whose wrapped sum no longer divides back to 255.
        if not getattr(self, "is_local_tensor_enabled", False):
            # Reducing the partial needs an integer AVG all-reduce, which the
            # threaded and Gloo process groups do not implement (NCCL and
            # LocalTensor do).
            self.skipTest("needs an integer AVG all-reduce")
        device_mesh = self.build_device_mesh()
        u8 = torch.uint8

        def partial_avg(value, dtype):
            local = torch.tensor([value], dtype=dtype, device=self.device_type)
            return DTensor.from_local(local, device_mesh, [Partial("avg")])

        def replicate(value, dtype):
            full = torch.tensor([value], dtype=dtype, device=self.device_type)
            return distribute_tensor(full, device_mesh, [Replicate()])

        # Locals [0], [1], [0], [1], ...: the truncated average is 0, while
        # dividing first averages to 0.25.
        alternating = DTensor.from_local(
            map_local_for_rank(
                self.rank,
                lambda rank: torch.tensor(
                    [rank % 2], dtype=torch.int32, device=self.device_type
                ),
            ),
            device_mesh,
            [Partial("avg")],
        )

        for name, fn, expected in [
            ("neg", lambda: -partial_avg(1, u8), 255),
            ("foreach_neg", lambda: torch._foreach_neg([partial_avg(1, u8)])[0], 255),
            ("add", lambda: partial_avg(0, u8) + replicate(200, u8), 200),
            ("radd", lambda: replicate(200, u8) + partial_avg(0, u8), 200),
            ("mul", lambda: partial_avg(1, u8) * 255, 255),
            ("div", lambda: alternating / 2, 0.0),
        ]:
            out = fn()
            self.assertNotIn(Partial("avg"), out.placements, name)
            self.assertEqual(out.full_tensor().tolist(), [expected], msg=name)

    @with_comms
    def test_linear_ops_float_partial_avg_with_integer_operand(self):
        # Only the operands placed at Partial("avg") need a floating dtype: a
        # floating Partial("avg") combined with an integer or bool Replicate
        # tensor computes in floating point, so it still passes through.
        device_mesh = self.build_device_mesh()
        local = torch.tensor([1.0, 2.0], device=self.device_type)
        int_r = distribute_tensor(
            torch.tensor([2, 3], device=self.device_type), device_mesh, [Replicate()]
        )
        mask_r = distribute_tensor(
            torch.tensor([True, False], device=self.device_type),
            device_mesh,
            [Replicate()],
        )
        for name, fn, expected in [
            ("neg", lambda x: -x, [-1.0, -2.0]),
            ("add", lambda x: x + int_r, [3.0, 5.0]),
            ("mul_mask", lambda x: x * mask_r, [1.0, 0.0]),
            ("div", lambda x: x / int_r, [0.5, 2.0 / 3.0]),
            ("mul_", lambda x: x.mul_(int_r), [2.0, 6.0]),
        ]:
            # Build a separate local per rank: under LocalTensor, from_local of
            # one plain tensor shares it across ranks, so the in-place mul_
            # would run once per rank on the same storage.
            x = DTensor.from_local(
                map_local_for_rank(self.rank, lambda rank: local.clone()),
                device_mesh,
                [Partial("avg")],
            )
            with CommDebugMode() as comm_mode:
                out = fn(x)
            self.assertEqual(comm_mode.get_total_counts(), 0, msg=name)
            self.assertEqual(out.placements, (Partial("avg"),), msg=name)
            self.assertEqual(out.full_tensor().tolist(), expected, msg=name)

    @with_comms
    def test_maximum_mixed_partials_redistribution(self):
        # Test that mixing Partial("max") with Partial("sum") correctly
        # redistributes the incompatible partial before computing maximum
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        input1 = torch.ones(4, 4) * (self.rank + 1)
        input2 = torch.ones(4, 4) * 0.1 * (self.rank + 1)

        d_input1 = DTensor.from_local(input1, device_mesh, [Partial("max")])
        d_input2 = DTensor.from_local(input2, device_mesh, [Partial("sum")])

        with comm_mode:
            result = torch.maximum(d_input1, d_input2)

        # Should require communication to reduce Partial("sum") to Replicate
        self.assertGreater(comm_mode.get_total_counts(), 0)
        # Result should be Partial("max") following the first operand
        self.assertEqual(result.placements, (Partial("max"),))

        # Verify correctness: d_input2's Partial("sum") should be reduced first
        # d_input2 full value = sum of all ranks' local values = 0.1 * (1+2+3+4) = 1.0
        # d_input1 stays as Partial("max"), so result.full_tensor() does max-reduce
        # max across ranks of max(rank_value, 1.0)
        # rank 0: max(1, 1) = 1, rank 1: max(2, 1) = 2, rank 2: max(3, 1) = 3, rank 3: max(4, 1) = 4
        # final max = 4
        expected_value = float(self.world_size)
        self.assertEqual(result.full_tensor()[0, 0].item(), expected_value)

    @with_comms
    def test_add_partial_with_replicate_rules(self):
        # P(avg) + R -> P(avg): adding a replicated constant preserves the
        # average. P(max/min) + R reduces the input first: inf - inf would create
        # a NaN on one rank only, which NCCL's all_reduce MAX/MIN ignores.
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        other_val = 3.0
        d_other = distribute_tensor(
            torch.full((8, 8), other_val, device=self.device_type),
            device_mesh,
            [Replicate()],
        )

        expected_full = {
            "avg": (self.world_size + 1) / 2.0 + other_val,
            "max": float(self.world_size) + other_val,
            "min": 1.0 + other_val,
        }

        for reduce_op in ("avg", "max", "min"):
            input_tensor = torch.ones(8, 8, device=self.device_type) * (self.rank + 1)
            d_input = DTensor.from_local(
                input_tensor, device_mesh, [Partial(reduce_op)]
            )

            with comm_mode:
                result = d_input + d_other

            if reduce_op == "avg":
                self.assertEqual(comm_mode.get_total_counts(), 0)
                self.assertEqual(result.placements, (Partial(reduce_op),))
            else:
                self.assertEqual(comm_mode.get_total_counts(), 1)
            self.assertEqual(
                result.full_tensor(),
                torch.full((8, 8), expected_full[reduce_op], device=self.device_type),
            )

    @with_comms
    def test_add_replicate_with_partial_avg(self):
        # R + P(avg) -> P(avg): avg is linear, so this holds for any alpha
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        replicate_val = 3.0
        d_input = distribute_tensor(
            torch.full((8, 8), replicate_val, device=self.device_type),
            device_mesh,
            [Replicate()],
        )
        other_tensor = torch.ones(8, 8, device=self.device_type) * (self.rank + 1)
        d_other = DTensor.from_local(other_tensor, device_mesh, [Partial("avg")])

        with comm_mode:
            result = d_input + d_other

        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(result.placements, (Partial("avg"),))
        # full_tensor = R_val + avg(1, 2, ..., world_size) = 3 + (ws+1)/2
        expected = torch.full(
            (8, 8),
            replicate_val + (self.world_size + 1) / 2.0,
            device=self.device_type,
        )
        self.assertEqual(result.full_tensor(), expected)

    @with_comms
    @parametrize("reduce_op", ["sum", "avg", "max", "min"])
    def test_complex_partial_input(self, reduce_op):
        # complex(re, im) = re + i * im is linear, so pending Partial("sum"/"avg")
        # inputs pass through without communication. Complex numbers are
        # unordered, so Partial("max"/"min") inputs are reduced first.
        device_mesh = self.build_device_mesh()
        rows = torch.arange(2 * self.world_size, device=self.device_type) % 3 - 1.0
        sharded = distribute_tensor(rows.view(-1, 2), device_mesh, [Shard(0)])
        reduce = {
            "sum": torch.sum,
            "avg": torch.mean,
            "max": torch.amax,
            "min": torch.amin,
        }[reduce_op]
        d_input = reduce(sharded, 0)
        self.assertEqual(d_input.placements, (Partial(reduce_op),))
        full = d_input.full_tensor()
        imag = torch.tensor([0.5, -2.0], device=self.device_type)
        d_imag = distribute_tensor(imag, device_mesh, [Replicate()])
        linear = reduce_op in ("sum", "avg")

        with CommDebugMode() as comm_mode:
            result = torch.complex(d_input, d_input)
        if linear:
            self.assertEqual(comm_mode.get_total_counts(), 0)
        expected = (Partial(reduce_op),) if linear else (Replicate(),)
        self.assertEqual(result.placements, expected)
        self.assertEqual(result.full_tensor(), torch.complex(full, full))

        for args, want in [
            ((d_input, d_imag), torch.complex(full, imag)),
            ((d_imag, d_input), torch.complex(imag, full)),
        ]:
            with CommDebugMode() as comm_mode:
                result = torch.complex(*args)
            if linear:
                self.assertEqual(comm_mode.get_total_counts(), 0)
                self.assertEqual(result.placements, (Partial(reduce_op),))
            else:
                self.assertEqual(result.placements, (Replicate(),))
            self.assertEqual(result.full_tensor(), want)

    @with_comms
    def test_complex_out_follows_out_placement(self):
        # torch.complex(..., out=) takes the destination's placement, also after
        # a call with the same inputs into another destination (the out placement
        # is part of the sharding cache key): a Shard(0) destination receives its
        # shards, and a Partial("sum") destination that a Partial("max") input
        # cannot reach raises instead of being relabeled.
        _clear_sharding_prop_cache()
        mesh = self.build_device_mesh()
        n = self.world_size
        real = torch.arange(2 * n, dtype=torch.float32, device=self.device_type)
        real = real.view(n, 2)
        imag = torch.ones(n, 2, device=self.device_type)
        d_real = distribute_tensor(real, mesh, [Shard(0)])
        d_imag = distribute_tensor(imag, mesh, [Replicate()])
        empty = torch.empty(n, 2, dtype=torch.complex64, device=self.device_type)
        for placement in (Replicate(), Shard(0)):
            out = distribute_tensor(empty, mesh, [placement])
            result = torch.complex(d_real, d_imag, out=out)
            self.assertIs(result, out)
            self.assertEqual(result.placements, (placement,))
            self.assertEqual(result.full_tensor(), torch.complex(real, imag))

        d_max = d_real.amax(0)
        self.assertEqual(d_max.placements, (Partial("max"),))
        zeros = torch.zeros(2, dtype=torch.complex64, device=self.device_type)
        out = DTensor.from_local(zeros, mesh, [Replicate()])
        result = torch.complex(d_max, d_imag[0], out=out)
        self.assertEqual(result.full_tensor(), torch.complex(real.amax(0), imag[0]))
        out = DTensor.from_local(zeros.clone(), mesh, [Partial("sum")])
        msg = r"partial type \(P\(max\)\) to another \(P\(sum\)\)"
        with self.assertRaisesRegex(AssertionError, msg):
            torch.complex(d_max, d_imag[0], out=out)

    @with_comms
    def test_mul_div_replicate_partial_asymmetry(self):
        # mul is bilinear: r * (p1 + p2) = r*p1 + r*p2, so R * P(sum) -> P(sum).
        # div is only linear in the numerator: r / (p1 + p2) != r/p1 + r/p2.
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        replicate_val = 3.0
        partial_local_val = 2.0

        d_replicate = distribute_tensor(
            torch.full((8, 8), replicate_val, device=self.device_type),
            device_mesh,
            [Replicate()],
        )

        # R * P(sum) -> P(sum): valid, zero communication
        d_partial = DTensor.from_local(
            torch.full((8, 8), partial_local_val, device=self.device_type),
            device_mesh,
            [Partial("sum")],
        )
        with comm_mode:
            mul_result = d_replicate * d_partial

        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(mul_result.placements, (Partial("sum"),))
        # 3 * sum(2, 2, ...) = 3 * 2 * world_size
        expected_mul = torch.full(
            (8, 8),
            replicate_val * partial_local_val * self.world_size,
            device=self.device_type,
        )
        self.assertEqual(mul_result.full_tensor(), expected_mul)

        # R / P(sum) -> requires communication (not linear in denominator)
        d_partial2 = DTensor.from_local(
            torch.full((8, 8), partial_local_val, device=self.device_type),
            device_mesh,
            [Partial("sum")],
        )
        with comm_mode:
            div_result = d_replicate / d_partial2

        self.assertGreater(comm_mode.get_total_counts(), 0)
        # After P(sum) reduction: 3 / (2 * world_size)
        expected_div = torch.full(
            (8, 8),
            replicate_val / (partial_local_val * self.world_size),
            device=self.device_type,
        )
        self.assertEqual(div_result.full_tensor(), expected_div)

    @with_comms
    def test_inplace_add_partial_avg_with_replicate(self):
        # P(avg) += R -> P(avg): self is P(avg), other is R, valid inplace
        # because the rule P(avg)+R->P(avg) keeps output == self placement.
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        self_tensor = torch.ones(8, 8, device=self.device_type) * (self.rank + 1)
        d_self = DTensor.from_local(self_tensor, device_mesh, [Partial("avg")])
        d_other = distribute_tensor(
            torch.full((8, 8), 3.0, device=self.device_type),
            device_mesh,
            [Replicate()],
        )

        with comm_mode:
            d_self.add_(d_other)

        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(d_self.placements, (Partial("avg"),))
        # avg(1,2,...,ws) + 3 = (ws+1)/2 + 3
        expected = torch.full(
            (8, 8),
            (self.world_size + 1) / 2.0 + 3.0,
            device=self.device_type,
        )
        self.assertEqual(d_self.full_tensor(), expected)

    @with_comms
    def test_inplace_add_replicate_with_partial_avg_requires_comm(self):
        # R += P(avg): the out-of-place rule R+P(avg)->P(avg) is valid, but
        # inplace requires output == self == R, so P(avg) output is rejected.
        # The runtime must redistribute P(avg) to R first (communication).
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        self_tensor = torch.full((8, 8), 3.0, device=self.device_type)
        d_self = distribute_tensor(self_tensor, device_mesh, [Replicate()])
        other_tensor = torch.ones(8, 8, device=self.device_type) * (self.rank + 1)
        d_other = DTensor.from_local(other_tensor, device_mesh, [Partial("avg")])

        with comm_mode:
            d_self.add_(d_other)

        self.assertGreater(comm_mode.get_total_counts(), 0)
        self.assertEqual(d_self.placements, (Replicate(),))
        # 3 + avg(1,2,...,ws) = 3 + (ws+1)/2
        expected = torch.full(
            (8, 8),
            3.0 + (self.world_size + 1) / 2.0,
            device=self.device_type,
        )
        self.assertEqual(d_self.full_tensor(), expected)

    @with_comms
    @parametrize(
        "op_fn,second_arg,placement,expected",
        [
            # Binary list ops preserve Partial("sum")
            (torch._foreach_add, "list", Partial("sum"), Partial("sum")),
            # Scalar mul preserves Partial("sum") (linearity)
            (torch._foreach_mul, 2.0, Partial("sum"), Partial("sum")),
            # Neg preserves Partial("sum") (linearity)
            (torch._foreach_neg, None, Partial("sum"), Partial("sum")),
            # Binary list ops preserve Shard(0)
            (torch._foreach_add, "list", Shard(0), Shard(0)),
        ],
    )
    def test_foreach_placement_propagation(
        self, op_fn, second_arg, placement, expected
    ):
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        shapes = [(8, 8), (4, 4), (2, 6)]
        if placement.is_shard():
            dts = [
                distribute_tensor(
                    torch.rand(s, device=self.device_type), device_mesh, [placement]
                )
                for s in shapes
            ]
        else:
            dts = [
                DTensor.from_local(
                    torch.rand(s, device=self.device_type), device_mesh, [placement]
                )
                for s in shapes
            ]

        if second_arg == "list":
            if placement.is_shard():
                args = [
                    distribute_tensor(
                        torch.rand(s, device=self.device_type),
                        device_mesh,
                        [placement],
                    )
                    for s in shapes
                ]
            else:
                args = [
                    DTensor.from_local(
                        torch.rand(s, device=self.device_type),
                        device_mesh,
                        [placement],
                    )
                    for s in shapes
                ]
            call_args = (dts, args)
        elif second_arg is None:
            call_args = (dts,)
        else:
            call_args = (dts, second_arg)

        with comm_mode:
            result = op_fn(*call_args)

        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(len(result), len(shapes))
        for r in result:
            self.assertIsInstance(r, DTensor)
            self.assertEqual(r.placements, (expected,))

    @with_comms
    def test_foreach_mixed_placements(self):
        """Each element in a foreach list independently preserves its placement."""
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        dt1 = DTensor.from_local(
            torch.rand(8, 8, device=self.device_type),
            device_mesh,
            [Partial("sum")],
        )
        ds1 = DTensor.from_local(
            torch.rand(8, 8, device=self.device_type),
            device_mesh,
            [Partial("sum")],
        )
        dt2 = distribute_tensor(
            torch.rand(8, 4, device=self.device_type), device_mesh, [Shard(0)]
        )
        ds2 = distribute_tensor(
            torch.rand(8, 4, device=self.device_type), device_mesh, [Shard(0)]
        )

        with comm_mode:
            result = torch._foreach_add([dt1, dt2], [ds1, ds2])

        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(result[0].placements, (Partial("sum"),))
        self.assertEqual(result[1].placements, (Shard(0),))

    @with_comms
    @parametrize("placement", [Shard(0), Partial("max"), Partial("min")])
    def test_foreach_clamp_placements(self, placement):
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()
        inputs = [
            torch.linspace(-2.0, 2.0, 32, device=self.device_type).reshape(8, 4),
            torch.linspace(-1.0, 3.0, 32, device=self.device_type).reshape(4, 8),
        ]
        if placement.is_shard():
            dts = [distribute_tensor(t, device_mesh, [placement]) for t in inputs]
        else:
            dts = [
                DTensor.from_local(t.clone(), device_mesh, [placement]) for t in inputs
            ]

        expected = [t.clamp(-0.5, 1.0) for t in inputs]
        with comm_mode:
            out = torch._foreach_clamp(dts, -0.5, 1.0)
            torch._foreach_clamp_(dts, -0.5, 1.0)

        self.assertEqual(comm_mode.get_total_counts(), 0)
        for res, inp_mut, exp in zip(out, dts, expected):
            self.assertEqual(res.placements, (placement,))
            self.assertEqual(inp_mut.placements, (placement,))
            self.assertEqual(res.full_tensor(), exp)
            self.assertEqual(inp_mut.full_tensor(), exp)

    @with_comms
    def test_auto_registered_foreach_unary(self):
        device_mesh = self.build_device_mesh()
        inputs = [
            torch.linspace(0.05, 0.95, 32, device=self.device_type).reshape(8, 4),
            torch.linspace(0.1, 0.9, 32, device=self.device_type).reshape(4, 8),
        ]
        dtensors = [
            distribute_tensor(input, device_mesh, [Shard(0)]) for input in inputs
        ]

        expected = torch._foreach_acos(inputs)
        result = torch._foreach_acos(dtensors)

        self.assertEqual(len(result), len(expected))
        for actual, expected_tensor in zip(result, expected):
            self.assertEqual(actual.placements, (Shard(0),))
            self.assertEqual(actual.full_tensor(), expected_tensor)

        inplace_inputs = [input.clone() for input in inputs]
        inplace_dtensors = [
            distribute_tensor(input, device_mesh, [Shard(0)])
            for input in inplace_inputs
        ]
        torch._foreach_acos_(inplace_inputs)
        torch._foreach_acos_(inplace_dtensors)

        for actual, expected_tensor in zip(inplace_dtensors, inplace_inputs):
            self.assertEqual(actual.placements, (Shard(0),))
            self.assertEqual(actual.full_tensor(), expected_tensor)

    @with_comms
    @skip_unless_torch_gpu
    @parametrize(
        "mesh_type,amsgrad",
        [
            # All tensors on the same 1D mesh
            ("same", False),
            # state_steps on a different sub-mesh, with max_exp_avg_sqs present
            ("cross", True),
            # state_steps on a different sub-mesh, empty max_exp_avg_sqs
            # (triggers the different_mesh_args index remapping)
            ("cross", False),
        ],
    )
    def test_fused_adam(self, mesh_type, amsgrad):
        if mesh_type == "same":
            param_mesh = self.build_device_mesh()
            step_mesh = param_mesh
        else:
            mesh_2d = init_device_mesh(
                self.device_type,
                (2, self.world_size // 2),
                mesh_dim_names=("dp", "tp"),
            )
            param_mesh = mesh_2d["tp"]
            step_mesh = mesh_2d["dp"]

        d_params = [
            distribute_tensor(
                torch.rand(8, 8, device=self.device_type), param_mesh, [Shard(0)]
            )
        ]
        d_grads = [
            distribute_tensor(
                torch.rand(8, 8, device=self.device_type), param_mesh, [Shard(0)]
            )
        ]
        d_exp_avgs = [
            distribute_tensor(
                torch.zeros(8, 8, device=self.device_type), param_mesh, [Shard(0)]
            )
        ]
        d_exp_avg_sqs = [
            distribute_tensor(
                torch.zeros(8, 8, device=self.device_type), param_mesh, [Shard(0)]
            )
        ]
        d_max_exp_avg_sqs = (
            [
                distribute_tensor(
                    torch.zeros(8, 8, device=self.device_type),
                    param_mesh,
                    [Shard(0)],
                )
            ]
            if amsgrad
            else []
        )
        d_state_steps = [
            distribute_tensor(
                torch.tensor(1.0, device=self.device_type), step_mesh, [Replicate()]
            )
        ]

        torch._fused_adam_(
            d_params,
            d_grads,
            d_exp_avgs,
            d_exp_avg_sqs,
            d_max_exp_avg_sqs,
            d_state_steps,
            lr=0.001,
            beta1=0.9,
            beta2=0.999,
            weight_decay=0.0,
            eps=1e-8,
            amsgrad=amsgrad,
            maximize=False,
        )

        self.assertIsInstance(d_params[0], DTensor)
        self.assertEqual(d_params[0].placements, (Shard(0),))
        self.assertEqual(d_params[0].device_mesh, param_mesh)

    @with_comms
    @skip_unless_torch_gpu
    def test_fused_adamw_strided_shard_cross_mesh(self):
        """Reproduce the torchtitan pattern: params with _StridedShard on a 2D
        mesh, state_steps with Replicate on a 1D DP sub-mesh."""
        mesh_2d = init_device_mesh(
            self.device_type,
            (2, self.world_size // 2),
            mesh_dim_names=("dp", "tp"),
        )
        dp_mesh = mesh_2d["dp"]
        placements = [_StridedShard(0, split_factor=2), Shard(0)]

        d_params = [
            DTensor.from_local(
                torch.randn(4, 8, device=self.device_type),
                mesh_2d,
                placements,
                run_check=False,
            )
        ]
        d_grads = [
            DTensor.from_local(
                torch.randn(4, 8, device=self.device_type),
                mesh_2d,
                placements,
                run_check=False,
            )
        ]
        d_exp_avgs = [
            DTensor.from_local(
                torch.zeros(4, 8, device=self.device_type),
                mesh_2d,
                placements,
                run_check=False,
            )
        ]
        d_exp_avg_sqs = [
            DTensor.from_local(
                torch.zeros(4, 8, device=self.device_type),
                mesh_2d,
                placements,
                run_check=False,
            )
        ]
        d_state_steps = [
            DTensor.from_local(
                torch.tensor(1.0, device=self.device_type),
                dp_mesh,
                [Replicate()],
                run_check=False,
            )
        ]

        torch.ops.aten._fused_adamw_.default(
            d_params,
            d_grads,
            d_exp_avgs,
            d_exp_avg_sqs,
            [],
            d_state_steps,
            lr=0.1,
            beta1=0.9,
            beta2=0.999,
            weight_decay=0.01,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
        )

        self.assertIsInstance(d_params[0], DTensor)
        self.assertEqual(d_params[0].placements, tuple(placements))
        self.assertEqual(d_params[0].device_mesh, mesh_2d)

    @with_comms
    def test_fused_adamw_tensor_lr(self):
        """Test _fused_adamw_ with tensor lr kwarg."""
        device_mesh = self.build_device_mesh()

        d_params = [
            distribute_tensor(
                torch.rand(8, 8, device=self.device_type), device_mesh, [Shard(0)]
            )
        ]
        d_grads = [
            distribute_tensor(
                torch.rand(8, 8, device=self.device_type), device_mesh, [Shard(0)]
            )
        ]
        d_exp_avgs = [
            distribute_tensor(
                torch.zeros(8, 8, device=self.device_type), device_mesh, [Shard(0)]
            )
        ]
        d_exp_avg_sqs = [
            distribute_tensor(
                torch.zeros(8, 8, device=self.device_type), device_mesh, [Shard(0)]
            )
        ]
        d_state_steps = [
            distribute_tensor(
                torch.tensor(1.0, device=self.device_type),
                device_mesh,
                [Replicate()],
            )
        ]
        d_lr = distribute_tensor(
            torch.tensor(0.001, device=self.device_type),
            device_mesh,
            [Replicate()],
        )

        # tensor_lr variant passes lr as a tensor kwarg
        torch.ops.aten._fused_adamw_.tensor_lr(
            d_params,
            d_grads,
            d_exp_avgs,
            d_exp_avg_sqs,
            [],
            d_state_steps,
            lr=d_lr,
            beta1=0.9,
            beta2=0.999,
            weight_decay=0.01,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
        )

        self.assertIsInstance(d_params[0], DTensor)
        self.assertEqual(d_params[0].placements, (Shard(0),))

    @with_comms
    def test_new_pointwise_ops(self):
        device_mesh = self.build_device_mesh()
        torch.manual_seed(self.rank)
        shard_spec = [Shard(0)]

        # hardshrink: non-decreasing unary, decomp-blocked
        inp = torch.randn(8, 5, device=self.device_type)
        dt = DTensor.from_local(inp, device_mesh, shard_spec)
        self.assertEqual(
            torch.nn.functional.hardshrink(dt).to_local(),
            torch.nn.functional.hardshrink(inp),
        )

        # lcm: binary integer pointwise
        a = torch.randint(1, 100, (8, 5), device=self.device_type)
        b = torch.randint(1, 100, (8, 5), device=self.device_type)
        da = DTensor.from_local(a, device_mesh, shard_spec)
        db = DTensor.from_local(b, device_mesh, shard_spec)
        self.assertEqual(torch.lcm(da, db).to_local(), torch.lcm(a, b))

        # special_xlog1py and special_entr
        pos = torch.rand(8, 5, device=self.device_type) + 0.1
        dp = DTensor.from_local(pos, device_mesh, shard_spec)
        self.assertEqual(
            torch.special.xlog1py(dp, dp).to_local(),
            torch.special.xlog1py(pos, pos),
        )
        self.assertEqual(
            torch.special.entr(dp).to_local(),
            torch.special.entr(pos),
        )

    @with_comms
    def test_new_special_pointwise_ops(self):
        device_mesh = self.build_device_mesh()
        torch.manual_seed(self.rank)
        shard_spec = [Shard(0)]

        # Unary special functions
        inp = torch.rand(8, 5, device=self.device_type) + 0.1
        dt = DTensor.from_local(inp, device_mesh, shard_spec)
        for op in [
            torch.special.airy_ai,
            torch.special.bessel_y0,
            torch.special.bessel_y1,
            torch.special.modified_bessel_i0,
            torch.special.modified_bessel_i1,
            torch.special.modified_bessel_k0,
            torch.special.modified_bessel_k1,
            torch.special.scaled_modified_bessel_k0,
            torch.special.scaled_modified_bessel_k1,
        ]:
            self.assertEqual(op(dt).to_local(), op(inp))

        # Binary special polynomial ops
        x = torch.rand(8, 5, device=self.device_type)
        n = torch.randint(0, 5, (8, 5), device=self.device_type, dtype=x.dtype)
        dx = DTensor.from_local(x, device_mesh, shard_spec)
        dn = DTensor.from_local(n, device_mesh, shard_spec)
        for op in [
            torch.special.chebyshev_polynomial_t,
            torch.special.chebyshev_polynomial_u,
            torch.special.hermite_polynomial_h,
            torch.special.hermite_polynomial_he,
            torch.special.laguerre_polynomial_l,
            torch.special.legendre_polynomial_p,
        ]:
            self.assertEqual(op(dx, dn).to_local(), op(x, n))


instantiate_parametrized_tests(DistElementwiseOpsTest)


class TestPointwiseRuleValidation(TestCase):
    """Validate registered partial-placement rules via OpInfo samples."""

    world_size = 2

    def setUp(self):
        super().setUp()
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                "fake", rank=0, world_size=self.world_size
            )

    def tearDown(self):
        super().tearDown()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def _with_even_sizes(self, fn):
        """Run fn with opinfo sizes overridden to be evenly divisible by world_size."""
        import torch.testing._internal.common_methods_invocations as common_ops
        from torch.testing._internal.opinfo import core as opinfo_core

        orig_sizes = (opinfo_core.L, opinfo_core.M, opinfo_core.S, opinfo_core.XS)
        opinfo_core.L = common_ops.L = 24
        opinfo_core.M = common_ops.M = 12
        opinfo_core.S = common_ops.S = 4
        opinfo_core.XS = common_ops.XS = 2
        try:
            return fn()
        finally:
            (
                opinfo_core.L,
                opinfo_core.M,
                opinfo_core.S,
                opinfo_core.XS,
            ) = orig_sizes
            (
                common_ops.L,
                common_ops.M,
                common_ops.S,
                common_ops.XS,
            ) = orig_sizes

    def test_per_category_no_incorrect_rules(self):
        """Verify no incorrect rules for one representative op per category.

        Each category of specialized pointwise ops shares the same partial
        placement rules. Validating one representative per category catches
        any mathematically incorrect rules via OpInfo samples (including
        edge cases like negative alpha for add/sub).
        """
        from torch.distributed.tensor._ops.strategy_validation import compare_operator

        representative_ops = [
            # (op_name, category, expected_true_positives)
            ("add", "binary_additive", 61),
            ("mul", "binary_mul", 49),
            ("div", "binary_div", 67),
            ("sigmoid", "non_decreasing_unary", 5),
            ("erfc", "non_increasing_unary", 5),
            ("neg", "neg", 6),
            ("logaddexp", "monotonic_binary", 49),
            ("abs", "pointwise_generic", 2),
        ]

        for op_name, category, expected_tp in representative_ops:
            with self.subTest(op=op_name, category=category):

                def run(name=op_name, expected=expected_tp):
                    stats = compare_operator(
                        name,
                        device="cpu",
                        dtype=torch.float32,
                        world_size=self.world_size,
                        incorrect_only=True,
                    )
                    self.assertEqual(
                        stats.true_positives,
                        expected,
                        lambda msg: f"{msg}\n{name}: expected {expected} true_positives, got {stats.true_positives}",
                    )
                    self.assertEqual(
                        len(stats.false_positives),
                        0,
                        lambda msg: f"{msg}\n{name}: found incorrect rules: {stats.false_positives}",
                    )

                self._with_even_sizes(run)


DistElementwiseOpsTestWithLocalTensor = create_local_tensor_test_class(
    DistElementwiseOpsTest, base_class=LocalDTensorOpTestBase
)


class DistPartialNaNInfTest(DTensorTestBase):
    @with_comms
    def test_partial_input_matches_reducing_first(self):
        # Each case is an input that a removed Partial pass-through rule gets
        # wrong on NCCL: applying the op to each rank's local value and reducing
        # afterwards must match reducing first. Gloo catches only some of these
        # cases. Rank 0 holds NaN, inf or an int at the dtype limit; the other
        # ranks hold ordinary values. NCCL's
        # all_reduce MAX/MIN ignores NaN (the result is NaN only if every rank
        # holds NaN). Rules that break only when NaN propagates are covered by
        # test_partial_max_min_with_nan and test_bucketize_partial_input, and
        # the inf-norm rules, which break on every backend, by
        # test_inf_norm_of_pending_partial in test_math_ops.py.
        nan, inf = float("nan"), float("inf")
        mesh = self.build_device_mesh()

        def pending(reduce_op, rank0, other_ranks, dtype=torch.float32):
            # Pending Partial(reduce_op) whose local value is rank0 on rank 0
            # and other_ranks on every other rank.
            rows = torch.tensor(
                [rank0] + [other_ranks] * (self.world_size - 1),
                dtype=dtype,
                device=self.device_type,
            )
            sharded = distribute_tensor(rows, mesh, [Shard(0)])
            reduce = {"sum": torch.sum, "max": torch.amax, "min": torch.amin}
            out = reduce[reduce_op](sharded, 0)
            self.assertEqual(out.placements, (Partial(reduce_op),))
            return out

        def replicate(values, dtype=torch.float32):
            t = torch.tensor(values, dtype=dtype, device=self.device_type)
            return distribute_tensor(t, mesh, [Replicate()])

        # The op maps rank 0's NaN to a number. The reduction drops the NaN
        # from the input, but applied first, the number competes.
        nan_max = pending("max", [nan, nan], [5.0, -3.0])
        nan_min = pending("min", [nan, nan], [5.0, -3.0])
        two = replicate([2.0, 2.0])
        cases = {}
        for name, x in (("P(max)", nan_max), ("P(min)", nan_min)):
            cases |= {
                f"sign {name}": (torch.sign, x),
                f"sgn {name}": (torch.sgn, x),
                f"nan_to_num {name}": (torch.nan_to_num, x),
            }
        cases |= {
            "fmin P(max), R": (torch.fmin, nan_max, two),
            "fmin R, P(max)": (torch.fmin, two, nan_max),
            "fmax P(min), R": (torch.fmax, nan_min, two),
            "fmax R, P(min)": (torch.fmax, two, nan_min),
            "bucketize P(max), R": (
                torch.bucketize,
                nan_max,
                replicate([1.0, 3.0, 5.0, 7.0]),
            ),
            "nansum P(sum)": (
                torch.nansum,
                pending("sum", [nan, nan], [5.0, -3.0]),
            ),
        }

        # The op combines several values per rank, so rank 0's local result
        # is NaN, and the reduction drops it together with the value that
        # should win (9 or -9).
        hidden_max = pending("max", [nan, 9.0], [1.0, 2.0])
        hidden_min = pending("min", [nan, -9.0], [-1.0, -2.0])
        win_max = pending("max", [9.0, 9.0], [2.0, 2.0])
        win_min = pending("min", [-9.0, -9.0], [2.0, 2.0])
        cases |= {
            "maximum P(max), P(max)": (torch.maximum, nan_max, win_max),
            "clamp_min P(max), P(max)": (torch.clamp_min, nan_max, win_max),
            "minimum P(min), P(min)": (torch.minimum, nan_min, win_min),
            "clamp_max P(min), P(min)": (torch.clamp_max, nan_min, win_min),
            "amax P(max)": (torch.amax, hidden_max),
            "max P(max)": (torch.max, hidden_max),
            "_foreach_max P(max)": (
                lambda x: torch._foreach_max([x])[0],
                hidden_max,
            ),
            "amin P(min)": (torch.amin, hidden_min),
            "min P(min)": (torch.min, hidden_min),
        }

        # inf - inf makes NaN on rank 0 only. Column 1 breaks when the
        # reduction ignores NaN, column 0 when it propagates NaN.
        inf_max = pending("max", [-inf, inf], [1.0, 1.0])
        inf_min = pending("min", [inf, -inf], [1.0, 1.0])
        int_max = torch.iinfo(torch.int32).max
        cases |= {
            "add P(max), R": (torch.add, inf_max, replicate([inf, -inf])),
            "sub P(max), R": (torch.sub, inf_max, replicate([-inf, inf])),
            "add P(min), R": (torch.add, inf_min, replicate([-inf, inf])),
            "sub P(min), R": (torch.sub, inf_min, replicate([inf, -inf])),
            # Integer overflow wraps around, so the rank holding the max ends
            # up holding the min. Breaks on every backend.
            "add P(max), R int32 overflow": (
                torch.add,
                pending("max", [int_max], [0], torch.int32),
                replicate([1], torch.int32),
            ),
            # modified_bessel_i1 turns rank 0's infinities into NaN. As with
            # inf - inf above, column 0 breaks when the reduction propagates
            # NaN and column 1 when it ignores NaN.
            "modified_bessel_i1 P(max)": (torch.special.modified_bessel_i1, inf_max),
            "modified_bessel_i1 P(min)": (torch.special.modified_bessel_i1, inf_min),
        }

        # Collect every mismatch instead of using subTest: the multi-process
        # runner stops at the first failing subTest.
        mismatches = []
        for name, (op, *args) in cases.items():
            expected = op(*(a.full_tensor() for a in args))
            actual = op(*args).full_tensor()
            same = (actual == expected) | (actual.isnan() & expected.isnan())
            if not same.all():
                mismatches.append(
                    f"{name}: got {actual.tolist()}, "
                    f"reducing first gives {expected.tolist()}"
                )
        if mismatches:
            self.fail("\n".join(mismatches))


class DistPartialWriteTest(DTensorContinuousTestBase):
    world_size = 4
    _meshes: dict[tuple[object, int], DeviceMesh] = {}

    def _partial_input(self, values, dtype, reduce_op, mesh_ndim):
        mesh_shape = (self.world_size,) if mesh_ndim == 1 else (2, 2)
        key = (torch.distributed.group.WORLD, mesh_ndim)
        if key not in self._meshes:
            self._meshes[key] = init_device_mesh(self.device_type, mesh_shape)
        mesh = self._meshes[key]
        placements = [Partial(reduce_op)]
        if mesh_ndim == 2:
            placements.append(Shard(0))
        local = map_local_for_rank(
            self.rank,
            lambda rank: torch.full(
                (5 if mesh_ndim == 1 else 3 if rank % 2 == 0 else 2,),
                values[(rank if mesh_ndim == 1 else rank // 2) % 2],
                dtype=dtype,
                device=self.device_type,
            ),
        )
        return DTensor.from_local(
            local, mesh, placements, shape=torch.Size([5]), stride=(1,)
        )

    @with_comms
    @parametrize("reduce_op", ["max", "min"])
    @parametrize("mesh_ndim", [1, 2])
    @parametrize("op", [torch.maximum, torch.minimum])
    @parametrize(
        "src_dtype,dst_dtype,values,expect_reduce",
        [
            (torch.int16, torch.int8, [125, 130], True),
            (torch.int32, torch.int8, [-130, -125], True),
            (torch.int8, torch.uint8, [-1, 0], True),
            (torch.int32, torch.int32, [125, 130], False),
            (torch.uint8, torch.int32, [125, 130], False),
            (torch.int32, torch.int64, [125, 130], False),
        ],
    )
    def test_out_partial_dtype_cast(
        self, reduce_op, mesh_ndim, op, src_dtype, dst_dtype, values, expect_reduce
    ):
        if src_dtype == torch.int16 and not self.is_local_tensor_enabled:
            self.skipTest("int16 reductions are covered with LocalTensor")
        src = self._partial_input(values, src_dtype, reduce_op, mesh_ndim)
        bound = min(values) if op is torch.maximum else max(values)
        other = distribute_tensor(
            torch.full(src.shape, bound, dtype=src_dtype, device=self.device_type),
            src.device_mesh,
            [Replicate()] * mesh_ndim,
        )
        dst = DTensor.from_local(
            torch.zeros_like(src.to_local(), dtype=dst_dtype),
            src.device_mesh,
            src.placements,
            shape=src.shape,
            stride=src.stride(),
        )
        expected = op(src.full_tensor(), other.full_tensor()).to(dst_dtype)
        original = src.to_local().clone()
        comm_mode = CommDebugMode()
        with comm_mode:
            result = op(src, other, out=dst)
        self.assertIs(result, dst)
        self.assertEqual(dst.placements, src.placements)
        self.assertEqual(dst.full_tensor(), expected)
        self.assertEqual(comm_mode.get_total_counts(), int(expect_reduce))
        self.assertEqual(src.to_local(), original)

    @with_comms
    @parametrize("reduce_op", ["max", "min"])
    @parametrize("mesh_ndim", [1, 2])
    @parametrize("op_name", ["copy_", "copy_to"])
    @parametrize(
        "src_dtype,dst_dtype,values,expect_reduce",
        [
            (torch.int32, torch.int8, [125, 130], True),
            (torch.int8, torch.bool, [-1, 0], True),
            (torch.float32, torch.int32, [-1.0, 1e20], True),
            (torch.float32, torch.bool, [-1.0, 0.0], True),
            (torch.int32, torch.int32, [125, 130], False),
            (torch.uint8, torch.int32, [125, 130], False),
            (torch.int32, torch.int64, [125, 130], False),
        ],
    )
    def test_copy_partial_dtype_cast(
        self, reduce_op, mesh_ndim, op_name, src_dtype, dst_dtype, values, expect_reduce
    ):
        src = self._partial_input(values, src_dtype, reduce_op, mesh_ndim)
        dst = DTensor.from_local(
            torch.zeros_like(src.to_local(), dtype=dst_dtype),
            src.device_mesh,
            src.placements,
            shape=src.shape,
            stride=src.stride(),
        )
        expected = src.full_tensor().to(dst_dtype)
        original = src.to_local().clone()
        comm_mode = CommDebugMode()
        with comm_mode:
            result = (
                dst.copy_(src)
                if op_name == "copy_"
                else torch.ops.prims.copy_to.default(dst, src)
            )
        if op_name == "copy_":
            self.assertIs(result, dst)
        self.assertEqual(result.placements, src.placements)
        self.assertEqual(dst.placements, src.placements)
        self.assertEqual(dst.full_tensor(), expected)
        self.assertEqual(comm_mode.get_total_counts(), int(expect_reduce))
        self.assertEqual(src.to_local(), original)


instantiate_parametrized_tests(DistPartialWriteTest)
DistPartialWriteTestWithLocalTensor = create_local_tensor_test_class(
    DistPartialWriteTest, base_class=LocalDTensorContinuousTestBase
)


if __name__ == "__main__":
    run_tests()
