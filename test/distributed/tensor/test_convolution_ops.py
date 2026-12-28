# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import copy
import itertools
import unittest

import torch
import torch.nn as nn
from torch.distributed import DeviceMesh
from torch.distributed._local_tensor import maybe_disable_local_tensor_mode
from torch.distributed.tensor import (
    distribute_module,
    distribute_tensor,
    DTensor,
    init_device_mesh,
    Partial,
    Replicate,
    Shard,
)
from torch.distributed.tensor._dtensor_spec import ShardOrderEntry
from torch.distributed.tensor._utils import ExplicitRedistributionContext
from torch.distributed.tensor.debug import CommDebugMode
from torch.nn import functional as F
from torch.testing._internal.common_cuda import with_tf32_off
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_distributed import run_subtests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorContinuousTestBase,
    DTensorTestBase,
    LocalDTensorContinuousTestBase,
    patched_distribute_tensor as _distribute_tensor,
    register_cpu_fallback,
    skip_if_lt_x_gpu,
    with_comms,
)


ITER_TIME = 10
LR = 0.001


def _conv_fn(
    name: str,
    module: nn.Module,
    device_mesh: DeviceMesh,
) -> None:
    for name, param in module.named_parameters():
        dist_spec = [Replicate()]
        dist_param = torch.nn.Parameter(
            distribute_tensor(param, device_mesh, dist_spec)
        )
        name = "_".join(name.split("."))
        module.register_parameter(name, dist_param)


class _ConvolutionRedistributeMixin:
    def _distribute(self, tensor, device_mesh, placements):
        """Like distribute_tensor, but a Partial("sum") value differs on each rank.

        Supports at most one Partial placement.
        """
        mesh_dim = next((i for i, p in enumerate(placements) if p.is_partial()), None)
        if mesh_dim is None:
            return distribute_tensor(tensor, device_mesh, placements)
        # Sum over a sharded leading dim that holds one partial value per rank.
        size = device_mesh.size(mesh_dim)
        parts = torch.stack([tensor * (i + 1) for i in range(size)])
        parts = parts / sum(range(1, size + 1))
        shifted = [Shard(p.dim + 1) if p.is_shard() else p for p in placements]
        shifted[mesh_dim] = Shard(0)
        result = distribute_tensor(parts, device_mesh, shifted).sum(0)
        self.assertEqual(result.placements, tuple(placements))
        return result

    def _check_dtensor(self, dt, expected):
        expected = expected.detach()
        self.assertEqual(dt.shape, expected.shape)
        if not any(p.is_partial() for p in dt.placements):
            # The local tensors must match what the placements claim.
            expected_dt = distribute_tensor(expected, dt.device_mesh, dt.placements)
            self.assertEqual(dt.to_local().shape, expected_dt.to_local().shape)
            self.assertEqual(dt.to_local(), expected_dt.to_local())
        self.assertEqual(dt.full_tensor(), expected)

    def _comm_counts(self, comm_mode):
        # Key by name, since assertEqual can't sort ops to report mismatched keys.
        return {str(op): n for op, n in comm_mode.get_comm_counts().items()}

    def _count_moves(self, dts, placements):
        """Collectives needed to move each DTensor once, straight to its placements."""
        with CommDebugMode() as comm_mode:
            for dt, target in zip(dts, placements, strict=True):
                dt.detach().redistribute(dt.device_mesh, target)
        return self._comm_counts(comm_mode)

    def _count_backward_moves(self, grad, x, w, target):
        """Collectives the backward handler needs: grad_output first moves to the
        input's placements (unless the input is Partial), then grad_output and input
        move to target and the weight to Replicate."""
        replicate = [Replicate()] * x.device_mesh.ndim
        with CommDebugMode() as comm_mode:
            grad = grad.detach()
            if not any(p.is_partial() for p in x.placements):
                grad = grad.redistribute(x.device_mesh, x.placements)
            for dt, p in ((grad, target), (x, target), (w, replicate)):
                dt.detach().redistribute(dt.device_mesh, p)
        return self._comm_counts(comm_mode)

    def _check_conv(self, mesh, x, w, x_placements, w_placements, out_placements, **kw):
        transposed = kw.pop("transposed", False)
        conv = (F.conv1d, F.conv2d, F.conv3d)[x.ndim - 3]
        if transposed:
            conv = F.conv_transpose1d
        # Integer values keep every fp32 sum exact, so gradients reduced from
        # per-rank Partial values match the reference in any summation order.
        x, w = x.round(), w.round()
        b = torch.randn(w.shape[int(transposed)], device=mesh.device_type).round()
        refs = [t.detach().clone().requires_grad_() for t in (x, w, b)]
        ref_out = conv(*refs, **kw)

        replicate = [Replicate()] * mesh.ndim
        all_placements = (x_placements, w_placements, replicate)
        dts = [
            self._distribute(t, mesh, p).detach().requires_grad_()
            for t, p in zip((x, w, b), all_placements, strict=True)
        ]
        # Only the input and weight can need a move.
        expected = self._count_moves(dts[:2], (out_placements, replicate))
        with CommDebugMode() as comm_mode:
            out = conv(*dts, **kw)
        self.assertEqual(self._comm_counts(comm_mode), expected)
        self.assertEqual(out.placements, tuple(out_placements))
        self._check_dtensor(out, ref_out)

        grad = torch.randn_like(ref_out).round()
        grad_dt = distribute_tensor(grad, mesh, out.placements)
        with CommDebugMode() as comm_mode:
            out.backward(grad_dt)
        expected = self._count_backward_moves(grad_dt, *dts[:2], out_placements)
        self.assertEqual(self._comm_counts(comm_mode), expected)
        ref_out.backward(grad)
        for dt, ref in zip(dts, refs, strict=True):
            self._check_dtensor(dt.grad, ref.grad)

    def _check_conv_backward(self, mesh, placements, target, output_mask, device_type):
        """Call the backward op directly, with grad_output placed independently.

        placements are for grad_output, input and weight. target is where grad_output
        and input should be moved, or None to leave the choice to propagation.
        """
        x = torch.randn(4, 4, 8, device=device_type)
        w = torch.randn(6, 4, 3, device=device_type)
        grad = torch.randn(4, 6, 8, device=device_type)
        op = torch.ops.aten.convolution_backward.default
        args = ([6], [1], [1], [1], False, [0], 1, output_mask)
        dts = [
            self._distribute(t, mesh, p)
            for t, p in zip((grad, x, w), placements, strict=True)
        ]
        with CommDebugMode() as comm_mode:
            outs = op(*dts, *args)
        for dt, ref in zip(outs, op(grad, x, w, *args), strict=True):
            if ref is None:
                self.assertIsNone(dt)
            else:
                self._check_dtensor(dt, ref)

        if target is not None:
            expected = self._count_backward_moves(*dts, target)
            self.assertEqual(self._comm_counts(comm_mode), expected)
            # The gradients follow the input's layout, not grad_output's.
            grad_weight = tuple(Partial() if p.is_shard() else p for p in target)
            self.assertEqual(outs[1].placements, grad_weight)
            if outs[0] is not None:
                self.assertEqual(outs[0].placements, tuple(target))


class DistConvolutionOpsTest(_ConvolutionRedistributeMixin, DTensorContinuousTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    world_size = 2

    @classmethod
    def _get_world_size(cls, device_type):
        if device_type != "cpu" and torch.accelerator.device_count() < cls.world_size:
            raise unittest.SkipTest(f"Requires {cls.world_size} accelerators")
        return cls.world_size

    @with_comms
    def test_downsampling_convolution(self, device):
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(3)]

        input_list = torch.rand(ITER_TIME, 7, 3, 512, 1024)
        grad_output_list = torch.rand(ITER_TIME, 7, 256, 128, 256) * 1e-3

        model = nn.Conv2d(3, 256, kernel_size=4, stride=4, padding=0).to(device_type)
        nn.init.ones_(model.weight)
        nn.init.zeros_(model.bias)
        model_gt = copy.deepcopy(model).to(device_type)

        # training with dtensor
        model = distribute_module(
            model, device_mesh, _conv_fn, input_fn=None, output_fn=None
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=LR)
        for i in range(ITER_TIME):
            optimizer.zero_grad()
            inp = input_list[i].to(device_type).requires_grad_()
            inp_dtensor = distribute_tensor(inp, device_mesh, shard_spec)
            output = model(inp_dtensor)
            grad_output = grad_output_list[i].to(device_type)
            grad_output_dtensor = distribute_tensor(
                grad_output, device_mesh, shard_spec
            )
            output.backward(grad_output_dtensor)
            optimizer.step()

        # training with plain tensor
        optimizer_gt = torch.optim.SGD(model_gt.parameters(), lr=LR)
        for i in range(ITER_TIME):
            optimizer_gt.zero_grad()
            inp = input_list[i].to(device_type).requires_grad_()
            output = model_gt(inp)
            grad_output = grad_output_list[i].to(device_type)
            output.backward(grad_output)
            optimizer_gt.step()

        weight_diff_abs = model.weight.to_local() - model_gt.weight
        bias_diff_abs = model.bias.to_local() - model_gt.bias
        weight_diff_rel = weight_diff_abs / (torch.abs(model_gt.weight) + 1e-8)
        bias_diff_rel = bias_diff_abs / (torch.abs(model_gt.bias) + 1e-8)
        weight_mse_abs = torch.mean(weight_diff_abs * weight_diff_abs).item()
        bias_mse_abs = torch.mean(bias_diff_abs * bias_diff_abs).item()
        weight_mse_rel = torch.mean(weight_diff_rel * weight_diff_rel).item()
        bias_mse_rel = torch.mean(bias_diff_rel * bias_diff_rel).item()
        self.assertTrue(
            weight_mse_abs <= 1e-6,
            lambda msg: f"{msg}\nToo large absolute mse for weight tensor, expected less equal 1e-6, got {weight_mse_abs}",
        )
        self.assertTrue(
            bias_mse_abs <= 1e-6,
            lambda msg: f"{msg}\nToo large absolute mse for bias tensor, expected less equal 1e-6, got {bias_mse_abs}",
        )
        self.assertTrue(
            weight_mse_rel <= 1e-6,
            lambda msg: f"{msg}\nToo large relative mse for weight tensor, expected less equal 1e-6, got {weight_mse_rel}",
        )
        self.assertTrue(
            bias_mse_rel <= 1e-6,
            lambda msg: f"{msg}\nToo large relative mse for bias tensor, expected less equal 1e-6, got {bias_mse_rel}",
        )

    # TODO: test_depthwise_convolution is broken in CI with gloo backend.
    # Temporarily disable it to unblock CI.
    @onlyAccelerator
    @with_comms
    @skip_if_lt_x_gpu(2)
    def test_depthwise_convolution(self, device):
        device_type = torch.device(device).type
        # The padded Shard(3) input is redistributed, not halo-exchanged.
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(3)]

        input_list = torch.rand(ITER_TIME, 7, 256, 128, 256)
        grad_output_list = torch.rand(ITER_TIME, 7, 256, 128, 256) * 1e-3

        model = nn.Conv2d(256, 256, kernel_size=7, padding=3, groups=256).to(
            device_type
        )
        nn.init.ones_(model.weight)
        nn.init.zeros_(model.bias)
        model_gt = copy.deepcopy(model).to(device_type)

        # training with dtensor
        model = distribute_module(
            model, device_mesh, _conv_fn, input_fn=None, output_fn=None
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=LR)
        for i in range(ITER_TIME):
            optimizer.zero_grad()
            inp = input_list[i].to(device_type).requires_grad_()
            inp_dtensor = distribute_tensor(inp, device_mesh, shard_spec)
            output = model(inp_dtensor)
            grad_output = grad_output_list[i].to(device_type)
            grad_output_dtensor = distribute_tensor(
                grad_output, device_mesh, shard_spec
            )
            output.backward(grad_output_dtensor)
            optimizer.step()

        # training with plain tensor
        optimizer_gt = torch.optim.SGD(model_gt.parameters(), lr=LR)
        for i in range(ITER_TIME):
            optimizer_gt.zero_grad()
            inp = input_list[i].to(device_type).requires_grad_()
            output = model_gt(inp)
            grad_output = grad_output_list[i].to(device_type)
            output.backward(grad_output)
            optimizer_gt.step()

        weight_diff_abs = model.weight.to_local() - model_gt.weight
        bias_diff_abs = model.bias.to_local() - model_gt.bias
        weight_diff_rel = weight_diff_abs / (torch.abs(model_gt.weight) + 1e-8)
        bias_diff_rel = bias_diff_abs / (torch.abs(model_gt.bias) + 1e-8)
        weight_mse_abs = torch.mean(weight_diff_abs * weight_diff_abs).item()
        bias_mse_abs = torch.mean(bias_diff_abs * bias_diff_abs).item()
        weight_mse_rel = torch.mean(weight_diff_rel * weight_diff_rel).item()
        bias_mse_rel = torch.mean(bias_diff_rel * bias_diff_rel).item()
        self.assertTrue(
            weight_mse_abs <= 1e-6,
            lambda msg: f"{msg}\nToo large absolute mse for weight tensor, expected less equal 1e-6, got {weight_mse_abs}",
        )
        self.assertTrue(
            bias_mse_abs <= 1e-6,
            lambda msg: f"{msg}\nToo large absolute mse for bias tensor, expected less equal 1e-6, got {bias_mse_abs}",
        )
        self.assertTrue(
            weight_mse_rel <= 1e-6,
            lambda msg: f"{msg}\nToo large relative mse for weight tensor, expected less equal 1e-6, got {weight_mse_rel}",
        )
        self.assertTrue(
            bias_mse_rel <= 1e-6,
            lambda msg: f"{msg}\nToo large relative mse for bias tensor, expected less equal 1e-6, got {bias_mse_rel}",
        )

    @with_comms
    def test_conv_backward_none_grad_inp(self, device):
        device_type = torch.device(device).type
        with maybe_disable_local_tensor_mode():
            device_mesh = init_device_mesh(device_type, (self.world_size,))
        conv = nn.Conv2d(64, 64, 3, padding=1).train()
        x = torch.randn(1, 64, 32, 32)
        x_dt = DTensor.from_local(x, device_mesh, [Replicate()])
        w = conv.weight
        w_dt = torch.nn.Parameter(DTensor.from_local(w, device_mesh, [Replicate()]))

        b = conv.bias
        b_dt = torch.nn.Parameter(DTensor.from_local(b, device_mesh, [Replicate()]))

        res = F.conv2d(x_dt, w_dt, b_dt, padding=1)
        dres = torch.rand_like(res)
        res.backward(dres)
        self.assertTrue(w_dt.grad is not None)
        self.assertTrue(b_dt.grad is not None)
        self.assertTrue(x_dt.grad is None)

    def _run_single_arg_fwd(
        self, model, arg, placements=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Given model and arg, runs fwd model local and distbuted given device_mesh"""
        device_mesh = self.build_device_mesh()
        model_copy = copy.deepcopy(model).to(device=arg.device)
        dist_model = distribute_module(model, device_mesh, _conv_fn)
        arg_dt = DTensor.from_local(arg, device_mesh, placements)
        out_dt = dist_model(arg_dt.to(device=arg.device))
        out = model_copy(arg_dt.full_tensor())
        return (out_dt.full_tensor(), out)

    @with_comms
    def test_conv1d(self, device):
        device_type = torch.device(device).type
        model = nn.Conv1d(64, 64, 3, padding=1)
        x = torch.randn(1, 64, 8, device=device_type)
        out_dt, out = self._run_single_arg_fwd(model, x)
        self.assertEqual(out_dt, out)

    @with_comms
    def test_conv3d(self, device):
        device_type = torch.device(device).type
        model = nn.Conv3d(64, 64, 3, padding=1)
        x = torch.randn(1, 64, 8, 8, 8, device=device_type)
        out_dt, out = self._run_single_arg_fwd(model, x, [Shard(0)])
        self.assertEqual(out_dt, out)

    @with_comms
    def test_conv2d_no_bias_backward(self, device):
        """Test Conv2d backward pass with bias=False (Issue #167091)

        Regression test: Previously backward pass would fail when
        grad_bias_spec was None.
        """
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()

        # Create tensors with requires_grad
        x = torch.randn(1, 4, 5, 5, device=device_type)
        w = torch.randn(8, 4, 3, 3, device=device_type, requires_grad=True)

        # Distribute tensors
        x_dt = distribute_tensor(x, device_mesh, [Replicate()])
        w_dt = torch.nn.Parameter(distribute_tensor(w, device_mesh, [Replicate()]))

        # Forward pass
        result = F.conv2d(x_dt, w_dt, bias=None, padding=1)

        # Backward pass - this should not crash
        grad_output = torch.randn_like(result)
        result.backward(grad_output)

        # Check weight gradient exists (the key regression test)
        self.assertIsNotNone(w_dt.grad)
        self.assertEqual(w_dt.grad.shape, torch.Size([8, 4, 3, 3]))

    @with_tf32_off
    @with_comms
    def test_conv2d_batch_shard_strided(self, device):
        """Batch-dim sharding with stride != 1 should not need communication."""
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()

        model = nn.Conv2d(3, 8, kernel_size=7, stride=2, padding=3).to(device_type)
        model_ref = copy.deepcopy(model).to(device_type)
        model = distribute_module(model, device_mesh, _conv_fn)

        x = torch.randn(4, 3, 16, 16, device=device_type, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        x_dt = distribute_tensor(x, device_mesh, [Shard(0)])

        comm_mode = CommDebugMode()
        with comm_mode:
            out_dt = model(x_dt)
        self.assertEqual(comm_mode.get_total_counts(), 0)

        out_ref = model_ref(x_ref)
        self.assertEqual(out_dt.full_tensor(), out_ref)

        grad = torch.randn_like(out_ref)
        grad_dt = distribute_tensor(grad, device_mesh, [Shard(0)])
        with comm_mode:
            out_dt.backward(grad_dt)
        self.assertEqual(comm_mode.get_total_counts(), 0)

        out_ref.backward(grad)
        self.assertEqual(x_dt.grad.placements, (Shard(0),))
        self.assertEqual(x_dt.grad.full_tensor(), x_ref.grad)

    @with_tf32_off
    @with_comms
    def test_convolution_last_dim_shard(self, device):
        run_subtests(
            self,
            {"conv_dim": [1, 2, 3], "width": [16, 15]},
            self._test_convolution_last_dim_shard,
            device_type=torch.device(device).type,
        )

    def _test_convolution_last_dim_shard(self, conv_dim, width, *, device_type):
        device_mesh = self.build_device_mesh()
        conv_cls = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[conv_dim - 1]
        spatial_shape = (8,) * (conv_dim - 1) + (width,)
        kernel_size = (3,) * (conv_dim - 1) + (4,)
        stride = (1,) * (conv_dim - 1) + (4,)
        padding = (1,) * (conv_dim - 1) + (0,)

        model = conv_cls(
            3, 8, kernel_size=kernel_size, stride=stride, padding=padding
        ).to(device_type)
        model_ref = copy.deepcopy(model).to(device_type)
        model = distribute_module(model, device_mesh, _conv_fn)

        x = torch.randn(4, 3, *spatial_shape, device=device_type, requires_grad=True)
        placements = (Shard(x.ndim - 1),)
        x_ref = x.detach().clone().requires_grad_(True)
        x_dt = distribute_tensor(x, device_mesh, placements)

        out_dt = model(x_dt)
        out_ref = model_ref(x_ref)
        self.assertEqual(out_dt.placements, placements)
        self.assertEqual(out_dt.shape, out_ref.shape)
        self.assertEqual(out_dt.full_tensor(), out_ref)

        grad = torch.randn_like(out_ref)
        grad_dt = distribute_tensor(grad, device_mesh, placements)
        out_dt.backward(grad_dt)
        out_ref.backward(grad)

        self.assertEqual(x_dt.grad.placements, placements)
        self.assertEqual(x_dt.grad.shape, x_ref.grad.shape)
        self.assertEqual(x_dt.grad.full_tensor(), x_ref.grad)

    @with_tf32_off
    @with_comms
    def test_convolution_redistributes_inputs(self, device):
        # https://github.com/pytorch/pytorch/issues/205020
        run_subtests(
            self,
            {
                "conv_dim": [1, 2, 3],
                "placements": [
                    (Partial(), Replicate()),
                    (Shard(1), Replicate()),
                    (Shard(2), Replicate()),
                    (Replicate(), Shard(0)),
                    (Replicate(), Shard(1)),
                    (Replicate(), Partial()),
                    (Shard(0), Shard(0)),
                ],
            },
            self._test_convolution_redistributes_inputs,
            device_type=torch.device(device).type,
        )

    def _test_convolution_redistributes_inputs(
        self, conv_dim, placements, *, device_type
    ):
        mesh = self.build_device_mesh()
        x = torch.randn(4, 4, *(6,) * conv_dim, device=device_type)
        w = torch.randn(6, 4, *(3,) * conv_dim, device=device_type)
        x_placement, w_placement = placements
        # A sharded batch is kept by redistributing only the weight.
        out = Shard(0) if x_placement == Shard(0) else Replicate()
        self._check_conv(mesh, x, w, [x_placement], [w_placement], [out], padding=1)

    @with_tf32_off
    @with_comms
    def test_convolution_redistributes_inputs_variants(self, device):
        # (weight shape, conv kwargs) for groups, depthwise and transposed
        run_subtests(
            self,
            {
                "variant": [
                    ((6, 2, 3), {"groups": 2, "padding": 1}),
                    ((4, 1, 3), {"groups": 4, "padding": 1}),
                    ((4, 6, 3), {"transposed": True, "stride": 2}),
                ],
                "placements": [
                    (Partial(), Replicate()),
                    (Shard(1), Replicate()),
                    (Replicate(), Shard(0)),
                ],
            },
            self._test_convolution_redistributes_inputs_variants,
            device_type=torch.device(device).type,
        )

    def _test_convolution_redistributes_inputs_variants(
        self, variant, placements, *, device_type
    ):
        mesh = self.build_device_mesh()
        w_shape, kwargs = variant
        x = torch.randn(4, 4, 8, device=device_type)
        w = torch.randn(w_shape, device=device_type)
        x_placement, w_placement = placements
        out = [Replicate()]
        self._check_conv(mesh, x, w, [x_placement], [w_placement], out, **kwargs)

    @with_tf32_off
    @with_comms
    def test_convolution_batch_smaller_than_mesh(self, device):
        device_type = torch.device(device).type
        mesh = self.build_device_mesh()
        x = torch.randn(1, 4, 8, device=device_type)
        w = torch.randn(6, 4, 3, device=device_type)
        self._check_conv(mesh, x, w, [Shard(0)], [Replicate()], [Replicate()])

    @with_tf32_off
    @with_comms
    def test_convolution_backward_redistributes_inputs(self, device):
        run_subtests(
            self,
            {
                "grad_placement": [Replicate(), Shard(0), Shard(1), Partial()],
                "x_placement": [Replicate(), Shard(0), Shard(1), Partial()],
                "w_placement": [Replicate(), Shard(0)],
                "output_mask": [[True, True, True], [False, True, False]],
            },
            self._test_convolution_backward_redistributes_inputs,
            device_type=torch.device(device).type,
        )

    def _test_convolution_backward_redistributes_inputs(
        self, grad_placement, x_placement, w_placement, output_mask, *, device_type
    ):
        mesh = self.build_device_mesh()
        placements = ([grad_placement], [x_placement], [w_placement])
        # A batch-sharded input stays put. Shard(1) must be gathered.
        target = [x_placement if x_placement == Shard(0) else Replicate()]
        if x_placement.is_partial():
            target = None
        self._check_conv_backward(mesh, placements, target, output_mask, device_type)

    @with_tf32_off
    @with_comms
    def test_convolution_backward_explicit_redistribution(self, device):
        device_type = torch.device(device).type
        # Only grad_output moves here, and the handler does that explicitly.
        mesh = self.build_device_mesh()
        output_mask = [True, True, True]
        for grad, x in ((Shard(0), Replicate()), (Replicate(), Shard(0))):
            with (
                self.subTest(grad=grad, x=x),
                ExplicitRedistributionContext(strict=True),
            ):
                placements = ([grad], [x], [Replicate()])
                self._check_conv_backward(
                    mesh, placements, [x], output_mask, device_type
                )

    @with_comms
    def test_convolution_backward_rejects_different_meshes(self, device):
        device_type = torch.device(device).type
        # A grad_output on the same ranks in reverse order must not be relabeled onto
        # the input's mesh: that swaps its shards and gives wrong gradients.
        x_mesh = DeviceMesh(device_type, [0, 1])
        x = torch.randn(2, 1, 1, device=device_type)
        w = torch.randn(1, 1, 1, device=device_type)
        grad = torch.randn(2, 1, 1, device=device_type)
        op = torch.ops.aten.convolution_backward.default
        args = ([1], [1], [0], [1], False, [0], 1, [True] * 3)
        x_dt = distribute_tensor(x, x_mesh, [Shard(0)])
        w_dt = distribute_tensor(w, x_mesh, [Replicate()])
        for ranks in ([0, 1], [1, 0]):
            with self.subTest(grad_ranks=ranks):
                grad_mesh = DeviceMesh(device_type, ranks)
                grad_dt = distribute_tensor(grad, grad_mesh, [Shard(0)])
                if ranks == [0, 1]:
                    outs = op(grad_dt, x_dt, w_dt, *args)
                    for dt, ref in zip(outs, op(grad, x, w, *args), strict=True):
                        self._check_dtensor(dt, ref)
                else:
                    with self.assertRaisesRegex(ValueError, "same mesh"):
                        op(grad_dt, x_dt, w_dt, *args)

    @with_tf32_off
    @with_comms
    def test_convolution_out_last_dim_shard(self, device):
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()
        weight = torch.randn(5, 3, 1, 4, device=device_type)
        w_dt = distribute_tensor(weight, device_mesh, [Replicate()])
        conv_args = ([1, 4], [0, 0], [1, 1], False, [0, 0], 1)

        def conv_out(width, out_placement):
            x = torch.randn(2, 3, 4, width, device=device_type)
            expected = torch.convolution(x, weight, None, *conv_args)
            zeros = torch.zeros_like(expected)
            out = distribute_tensor(zeros, device_mesh, [out_placement])
            x_dt = distribute_tensor(x, device_mesh, [Shard(3)])
            torch.ops.aten.convolution.out(x_dt, w_dt, None, *conv_args, out=out)
            self.assertEqual(out.placements, (out_placement,))
            self.assertEqual(out.full_tensor(), expected)

        # Width 15 shards into [8, 7], producing output shards [2, 1].
        conv_out(16, Shard(3))
        conv_out(15, Shard(3))
        conv_out(31, Shard(3))
        with self.assertRaisesRegex(RuntimeError, "no valid sharding strategy"):
            conv_out(18, Shard(3))
        conv_out(18, Replicate())
        with self.assertRaisesRegex(RuntimeError, "no valid sharding strategy"):
            conv_out(7, Shard(3))
        conv_out(7, Replicate())

    @with_tf32_off
    @with_comms
    @parametrize("width", [16, 15])
    def test_convolution_backward_out_last_dim_shard(self, device, width):
        device_type = torch.device(device).type
        mesh = self.build_device_mesh()
        x = torch.randn(2, 3, 4, width, device=device_type)
        weight = torch.randn(5, 3, 1, 4, device=device_type)
        conv_args = ([1, 4], [0, 0], [1, 1], False, [0, 0], 1)
        grad = torch.randn_like(torch.convolution(x, weight, None, *conv_args))
        args = (grad, x, weight, [5], *conv_args, [True, True, True])
        expected = torch.ops.aten.convolution_backward.default(*args)
        grad_dt = distribute_tensor(grad, mesh, [Shard(3)])
        x_dt = distribute_tensor(x, mesh, [Shard(3)])
        weight_dt = distribute_tensor(weight, mesh, [Replicate()])
        outs = (
            distribute_tensor(torch.zeros_like(x), mesh, [Shard(3)]),
            DTensor.from_local(torch.zeros_like(weight), mesh, [Partial("sum")]),
            DTensor.from_local(torch.zeros_like(expected[2]), mesh, [Partial("sum")]),
        )
        with CommDebugMode() as comm:
            result = torch.ops.aten.convolution_backward.out(
                grad_dt,
                x_dt,
                weight_dt,
                *args[3:],
                out0=outs[0],
                out1=outs[1],
                out2=outs[2],
            )
        self.assertEqual(comm.get_total_counts(), 0)
        for actual, out, reference in zip(result, outs, expected):
            self.assertIs(actual, out)
            self.assertEqual(actual.full_tensor(), reference)

    @with_comms
    def test_conv2d_module_no_bias(self, device):
        """Test nn.Conv2d module with bias=False (Issue #167091)

        Regression test: Ensures nn.Conv2d with bias=False works with DTensor.
        """
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()

        # Create model with bias=False
        model = nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=False).to(device_type)
        nn.init.ones_(model.weight)

        # Distribute model
        model_dt = distribute_module(model, device_mesh, _conv_fn)

        # Create input
        x = torch.randn(1, 4, 5, 5, device=device_type)
        x_dt = distribute_tensor(x, device_mesh, [Replicate()])

        # Forward pass - this should not crash
        output_dt = model_dt(x_dt)

        # Check outputs shape is correct
        self.assertEqual(output_dt.shape, torch.Size([1, 8, 5, 5]))

        # Check that model.bias is None
        self.assertIsNone(model.bias)

    @with_tf32_off
    @with_comms
    def test_conv1d_batch_shard(self, device):
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()

        model = nn.Conv1d(3, 8, kernel_size=3, padding=1).to(device_type)
        model_ref = copy.deepcopy(model).to(device_type)
        model = distribute_module(model, device_mesh, _conv_fn)

        x = torch.randn(4, 3, 16, device=device_type, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        x_dt = distribute_tensor(x, device_mesh, [Shard(0)])

        comm_mode = CommDebugMode()
        with comm_mode:
            out_dt = model(x_dt)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertTrue(out_dt.placements[0].is_shard(0))

        out_ref = model_ref(x_ref)
        self.assertEqual(out_dt.full_tensor(), out_ref)

        grad = torch.randn_like(out_ref)
        grad_dt = distribute_tensor(grad, device_mesh, [Shard(0)])
        with comm_mode:
            out_dt.backward(grad_dt)
        self.assertEqual(comm_mode.get_total_counts(), 0)

        out_ref.backward(grad)
        self.assertTrue(x_dt.grad.placements[0].is_shard(0))
        self.assertEqual(x_dt.grad.full_tensor(), x_ref.grad)

    @with_tf32_off
    @with_comms
    def test_conv3d_batch_shard(self, device):
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()

        model = nn.Conv3d(3, 8, kernel_size=3, padding=1).to(device_type)
        model_ref = copy.deepcopy(model).to(device_type)
        model = distribute_module(model, device_mesh, _conv_fn)

        x = torch.randn(4, 3, 8, 8, 8, device=device_type, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        x_dt = distribute_tensor(x, device_mesh, [Shard(0)])

        comm_mode = CommDebugMode()
        with comm_mode:
            out_dt = model(x_dt)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertTrue(out_dt.placements[0].is_shard(0))

        out_ref = model_ref(x_ref)
        self.assertEqual(out_dt.full_tensor(), out_ref)

        grad = torch.randn_like(out_ref)
        grad_dt = distribute_tensor(grad, device_mesh, [Shard(0)])
        with comm_mode:
            out_dt.backward(grad_dt)
        self.assertEqual(comm_mode.get_total_counts(), 0)

        out_ref.backward(grad)
        self.assertTrue(x_dt.grad.placements[0].is_shard(0))
        self.assertEqual(x_dt.grad.full_tensor(), x_ref.grad)


class DistConvolution2DMeshTest(_ConvolutionRedistributeMixin, DTensorTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    @property
    def world_size(self) -> int:
        return 4

    @with_tf32_off
    @with_comms
    def test_convolution_redistributes_inputs_2d_mesh(self, device):
        device_type = torch.device(device).type
        mesh = init_device_mesh(device_type, (2, 2))
        x = torch.randn(4, 4, 8, device=device_type)
        w = torch.randn(6, 4, 3, device=device_type)
        replicate = [Replicate(), Replicate()]
        batch = [Shard(0), Shard(0)]
        for x_placements, w_placements, out_placements in (
            # The batch dim can be sharded over both mesh dims.
            (batch, replicate, batch),
            ([Shard(0), Partial()], replicate, batch),
            ([Shard(0), Shard(1)], replicate, [Shard(0), Replicate()]),
            ([Replicate(), Shard(1)], [Shard(0), Replicate()], replicate),
        ):
            with self.subTest(x=x_placements, w=w_placements):
                placements = (x_placements, w_placements, out_placements)
                self._check_conv(mesh, x, w, *placements, padding=1)

    @with_tf32_off
    @with_comms
    def test_convolution_backward_redistributes_inputs_2d_mesh(self, device):
        device_type = torch.device(device).type
        mesh = init_device_mesh(device_type, (2, 2))
        replicate = [Replicate(), Replicate()]
        batch = [Shard(0), Shard(0)]
        mixed = [Shard(0), Replicate()]
        for grad, x, target in (
            # Only grad_output moves, to the input's layout.
            (batch, replicate, replicate),
            (replicate, batch, batch),
            (batch, mixed, mixed),
            # The input has to move, so grad_output moves twice.
            ([Replicate(), Shard(0)], [Shard(1), Shard(0)], [Replicate(), Shard(0)]),
            (mixed, [Shard(0), Shard(1)], mixed),
            (batch, [Shard(0), Partial()], None),
            (replicate, [Partial(), Replicate()], None),
        ):
            with self.subTest(grad=grad, x=x):
                placements = (grad, x, replicate)
                self._check_conv_backward(
                    mesh, placements, target, [True] * 3, device_type
                )

    @with_tf32_off
    @with_comms
    def test_convolution_backward_rejects_non_default_shard_order(self, device):
        device_type = torch.device(device).type
        # Sharding propagation compares placements, not shard_order, so with the batch
        # dim sharded over both mesh dims in another order, grad_output and input
        # would pair the wrong local shards and give wrong gradients.
        mesh = init_device_mesh(device_type, (2, 2))
        x = torch.randn(4, 4, 8, device=device_type)
        w = torch.randn(6, 4, 3, device=device_type)
        grad = torch.randn(4, 6, 8, device=device_type)
        op = torch.ops.aten.convolution_backward.default
        args = ([6], [1], [1], [1], False, [0], 1, [True] * 3)
        batch = [Shard(0), Shard(0)]
        w_dt = distribute_tensor(w, mesh, [Replicate(), Replicate()])
        for grad_order, x_order in itertools.product(((0, 1), (1, 0)), repeat=2):
            with self.subTest(grad_order=grad_order, x_order=x_order):
                grad_dt, x_dt = (
                    _distribute_tensor(t, mesh, batch, (ShardOrderEntry(0, order),))
                    for t, order in ((grad, grad_order), (x, x_order))
                )
                if grad_order == x_order == (0, 1):
                    outs = op(grad_dt, x_dt, w_dt, *args)
                    for dt, ref in zip(outs, op(grad, x, w, *args), strict=True):
                        self._check_dtensor(dt, ref)
                else:
                    with self.assertRaisesRegex(NotImplementedError, "shard_order"):
                        op(grad_dt, x_dt, w_dt, *args)


class DistConvolutionCompileTest(DTensorTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    @property
    def world_size(self) -> int:
        return 2

    @with_tf32_off
    @with_comms
    def test_conv2d_no_bias_compile(self, device):
        """Test Conv2d with bias=False in compile mode (Issue #167091)

        Regression test: Previously this would fail during torch.compile
        tracing with AssertionError when bias_spec was None.
        """
        device_type = torch.device(device).type
        device_mesh = self.build_device_mesh()

        def conv_fn(x, w):
            return F.conv2d(x, w, bias=None, padding=1)

        compiled_fn = torch.compile(conv_fn)

        # Create tensors
        x = torch.randn(1, 4, 5, 5, device=device_type)
        w = torch.randn(8, 4, 3, 3, device=device_type)

        # Distribute tensors
        x_dt = distribute_tensor(x, device_mesh, [Replicate()])
        w_dt = distribute_tensor(w, device_mesh, [Replicate()])

        # Test eager mode for comparison
        result_eager = conv_fn(x_dt, w_dt)

        # Test compiled mode - this should not crash
        result_compiled = compiled_fn(x_dt, w_dt)

        # Verify shape is correct (the key regression test)
        self.assertEqual(result_compiled.shape, torch.Size([1, 8, 5, 5]))

        # Verify numerical correctness
        self.assertEqual(result_compiled.to_local(), result_eager.to_local())


DistConvolutionOpsTestWithLocalTensor = create_local_tensor_test_class(
    DistConvolutionOpsTest,
    base_class=LocalDTensorContinuousTestBase,
    # These run every rank of a large model in one process, which takes over 5 GB of
    # host memory. test_downsampling_convolution also calls .item() on values that
    # differ between ranks by rounding on GPU, which LocalTensor rejects.
    skipped_tests=[
        "test_depthwise_convolution",
        "test_downsampling_convolution",
    ],
)

DistConvolution2DMeshTestWithLocalTensor = create_local_tensor_test_class(
    DistConvolution2DMeshTest
)

DistConvolutionCompileTestWithLocalTensor = create_local_tensor_test_class(
    DistConvolutionCompileTest,
    skipped_tests=["test_conv2d_no_bias_compile"],
)

instantiate_device_type_tests(DistConvolutionOpsTest, globals(), allow_xpu=True)
instantiate_device_type_tests(
    DistConvolutionOpsTestWithLocalTensor, globals(), allow_xpu=True
)
excluded = register_cpu_fallback(globals(), 4, DistConvolution2DMeshTest)
instantiate_device_type_tests(
    DistConvolution2DMeshTest, globals(), except_for=excluded, allow_xpu=True
)
instantiate_device_type_tests(
    DistConvolution2DMeshTestWithLocalTensor, globals(), allow_xpu=True
)
instantiate_device_type_tests(DistConvolutionCompileTest, globals(), allow_xpu=True)
instantiate_device_type_tests(
    DistConvolutionCompileTestWithLocalTensor, globals(), allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
