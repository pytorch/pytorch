# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import copy

import torch
import torch.nn as nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import (
    distribute_module,
    distribute_tensor,
    DTensor,
    Replicate,
    Shard,
)
from torch.distributed.tensor.debug import CommDebugMode
from torch.nn import functional as F
from torch.testing._internal.common_cuda import with_tf32_off
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import run_subtests
from torch.testing._internal.common_utils import HardwareClassification, run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorContinuousTestBase,
    DTensorTestBase,
    LocalDTensorContinuousTestBase,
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


class DistConvolutionOpsTest(DTensorContinuousTestBase):
    hw_classification = HardwareClassification.ACCELERATOR

    world_size = 2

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
    @with_comms
    @skip_if_lt_x_gpu(2)
    def test_depthwise_convolution(self, device):
        device_type = torch.device(device).type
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
    @skip_if_lt_x_gpu(2)
    def test_conv_backward_none_grad_inp(self, device):
        device_mesh = self.build_device_mesh()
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
        self, model, arg, placements=None, *, device_type
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Given model and arg, runs fwd model local and distbuted given device_mesh"""
        device_mesh = self.build_device_mesh()
        model_copy = copy.deepcopy(model).to(device=device_type)
        dist_model = distribute_module(model, device_mesh, _conv_fn)
        arg_dt = DTensor.from_local(arg, device_mesh, placements)
        out_dt = dist_model(arg_dt.to(device=device_type))
        out = model_copy(arg_dt.full_tensor())
        return (out_dt.full_tensor(), out)

    @with_comms
    def test_conv1d(self, device):
        device_type = torch.device(device).type
        model = nn.Conv1d(64, 64, 3, padding=1)
        x = torch.randn(1, 64, 8, device=device_type)
        out_dt, out = self._run_single_arg_fwd(model, x, device_type=device_type)
        self.assertEqual(out_dt, out)

    @with_comms
    def test_conv3d(self, device):
        device_type = torch.device(device).type
        model = nn.Conv3d(64, 64, 3, padding=1)
        x = torch.randn(1, 64, 8, 8, 8, device=device_type)
        out_dt, out = self._run_single_arg_fwd(
            model, x, [Shard(0)], device_type=device_type
        )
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
    @skip_if_lt_x_gpu(2)
    def test_conv2d_batch_shard_strided(self, device):
        """Batch-dim sharding with stride != 1 should not hit _is_supported."""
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
        self.assertEqual(x_dt.grad.full_tensor(), x_ref.grad)

    @with_tf32_off
    @with_comms
    def test_convolution_last_dim_shard(self, device):
        device_type = torch.device(device).type
        run_subtests(
            self,
            {"conv_dim": [1, 2, 3]},
            self._test_convolution_last_dim_shard,
            device_type=device_type,
        )

    def _test_convolution_last_dim_shard(self, conv_dim, *, device_type):
        device_mesh = self.build_device_mesh()
        conv_cls = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[conv_dim - 1]
        spatial_shape = (8,) * (conv_dim - 1) + (16,)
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
    @skip_if_lt_x_gpu(2)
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
    @skip_if_lt_x_gpu(2)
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
        device_mesh = self.build_device_mesh()

        def conv_fn(x, w):
            return F.conv2d(x, w, bias=None, padding=1)

        compiled_fn = torch.compile(conv_fn)

        # Create tensors
        x = torch.randn(1, 4, 5, 5, device=device)
        w = torch.randn(8, 4, 3, 3, device=device)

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
    # Send / recv ops are not supported
    skipped_tests=[
        "test_conv_backward_none_grad_inp",
        "test_depthwise_convolution",
        "test_downsampling_convolution",
        "test_conv2d_batch_shard_strided",
        # New tests for Issue #167091 - use send/recv via tp_convolution
        "test_conv2d_no_bias_backward",
        "test_conv2d_module_no_bias",
        "test_conv1d_batch_shard",
        "test_conv3d_batch_shard",
    ],
)
instantiate_device_type_tests(
    DistConvolutionOpsTest, globals(), except_for=["cpu"], allow_xpu=True
)
instantiate_device_type_tests(
    DistConvolutionOpsTestWithLocalTensor,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)


DistConvolutionCompileTestWithLocalTensor = create_local_tensor_test_class(
    DistConvolutionCompileTest,
    skipped_tests=["test_conv2d_no_bias_compile"],
)

instantiate_device_type_tests(
    DistConvolutionCompileTest, globals(), except_for=["cpu"], allow_xpu=True
)
instantiate_device_type_tests(
    DistConvolutionCompileTestWithLocalTensor,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
