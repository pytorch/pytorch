# Owner(s): ["module: inductor"]

import collections
import contextlib
import copy
import operator
import unittest
from unittest.mock import patch

import torch
import torch._dynamo
import torch._inductor
import torch._inductor.fx_passes.group_batch_fusion
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.fx_passes.group_batch_fusion import (
    _option_matches_graph_devices,
    apply_group_batch_fusion,
    BatchLinearLHSFusion,
    BatchLinearRHSFusion,
    BatchSubPostGradFusion,
    default_graph_search_options,
    MMAddKCatFusion,
)
from torch._inductor.fx_passes.pad_mm import _pad_pass_measured
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import BF16X9_SUPPORTED
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    parametrize,
    recover_orig_fp32_precision,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU,
    HAS_XPU_AND_TRITON,
    requires_gpu,
)


try:
    # importing this will register fbgemm lowerings for inductor
    import deeplearning.fbgemm.fbgemm_gpu.fb.inductor_lowerings  # noqa: F401

    has_fbgemm = True
except Exception:
    has_fbgemm = False


@torch.library.custom_op("_batch_linear_lhs_test::require_contiguous", mutates_args=())
def _require_contiguous(x: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous():
        raise RuntimeError(f"expected contiguous input, got stride={x.stride()}")
    return x.clone()


@_require_contiguous.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("_batch_linear_lhs_test::same_ptr", mutates_args=())
def _same_ptr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.tensor([float(x.data_ptr() == y.data_ptr())])


@_same_ptr.register_fake
def _(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.empty(1)


@torch.library.custom_op("_batch_linear_lhs_test::same_ptr_out", mutates_args=("out",))
def _same_ptr_out(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    out.copy_(torch.tensor([float(x.data_ptr() == y.data_ptr())]))


@_same_ptr_out.register_fake
def _(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    pass


@torch.library.custom_op("_batch_linear_lhs_test::mutate_input", mutates_args=("x",))
def _mutate_input(x: torch.Tensor) -> None:
    x.add_(1)


@_mutate_input.register_fake
def _(x: torch.Tensor) -> None:
    pass


@contextlib.contextmanager
def _record_fusion_subsets():
    from unittest import mock

    rule_cls = torch._inductor.fx_passes.group_batch_fusion.BatchLinearLHSFusion
    recorded: list[int] = []
    original_fuse = rule_cls.fuse

    def spy(self, graph, subset):
        recorded.append(len(subset))
        return original_fuse(self, graph, subset)

    with mock.patch.object(rule_cls, "fuse", new=spy):
        yield recorded


class _TestHighwaySelfGating(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        size: int,
        device="cuda",
    ) -> None:
        super().__init__()
        self.size = size
        self.device = device
        self.gating_proj = torch.nn.Linear(d_model, d_model).to(self.device)
        self.transform_proj = torch.nn.Linear(d_model, d_model).to(self.device)
        self.gating_func = torch.nn.Sigmoid().to(self.device)

        self.d_model = d_model

    def forward(
        self,
        inputs: list[torch.Tensor],
    ) -> torch.Tensor:
        results = []
        for i in range(self.size):
            x = inputs[i]
            gating_proj = self.gating_proj(x)
            transform_proj = self.transform_proj(x)
            x = gating_proj * self.gating_func(transform_proj)
            results.append(x)

        return torch.cat(results, dim=-1)


class MyModule(torch.nn.Module):
    def __init__(self, z: int, has_bias: bool, device="cuda") -> None:
        super().__init__()
        self.z = z
        self.device = device
        self.seq_len = 10
        self.seq1 = torch.nn.ModuleList(
            [torch.nn.Linear(z, z, has_bias) for _ in range(self.seq_len)]
        ).to(self.device)
        self.seq2 = torch.nn.ModuleList(
            [torch.nn.Linear(z, z, has_bias) for _ in range(self.seq_len)]
        ).to(self.device)
        self.seq3 = torch.nn.ModuleList(
            [torch.nn.Linear(z, z, has_bias) for _ in range(self.seq_len)]
        ).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = [x + 0.1 * i for i in range(self.seq_len)]
        x2 = [self.seq1[i](x1[i]) for i in range(self.seq_len)]
        x3 = [x2[i] - 0.1 * i for i in range(self.seq_len)]
        x4 = [x1[i] for i in range(3)] + [x3[i] for i in range(3, self.seq_len)]
        x5 = [self.seq2[i](x4[i]) for i in range(self.seq_len)]
        x6 = [x5[i] + 0.1 * (self.seq_len - i) for i in range(self.seq_len)]
        x7 = (
            [x1[i] for i in range(4)]
            + [x3[i] for i in range(6, 8)]
            + [x6[i] for i in range(4)]
        )
        x8 = [self.seq3[i](x7[i]) for i in range(self.seq_len)]
        x9 = torch.cat(x8, dim=1)
        return x9


class MyModule2(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear0 = torch.nn.Linear(6, 8)
        self.linear1 = torch.nn.Linear(8, 8)
        self.linear2 = torch.nn.Linear(10, 8)
        self.linear3 = torch.nn.Linear(6, 8)
        self.linear4 = torch.nn.Linear(8, 8)
        self.linear5 = torch.nn.Linear(10, 8)
        self.bn0 = torch.nn.BatchNorm1d(8)
        self.bn1 = torch.nn.BatchNorm1d(8)
        self.bn2 = torch.nn.BatchNorm1d(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.split(x, [6, 8, 10], dim=1)
        a0 = self.bn0(self.linear0(t[0] + 0.1))
        a1 = self.bn1(self.linear1(t[1] + 0.2))
        a2 = self.bn2(self.linear2(t[2] + 0.3))
        a3 = self.linear3(torch.sin(t[0]))
        a4 = self.linear4(torch.cos(t[1]))
        a5 = self.linear5(torch.sin(t[2] * 0.5))

        b = torch.cat([a0, a1, a2, a3, a4, a5])
        return torch.sigmoid(b)


class MyModule3(torch.nn.Module):
    def __init__(self, device, has_weight=True, has_bias=True):
        super().__init__()
        self.device = device
        self.scale0 = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.randn(10)) for _ in range(5)]
        ).to(self.device)
        self.bias0 = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.randn(10)) for _ in range(5)]
        ).to(self.device)
        self.scale1 = (
            torch.nn.ParameterList(
                [torch.nn.Parameter(torch.randn(5, 10)) for _ in range(5)]
            ).to(self.device)
            if has_weight
            else [None for _ in range(5)]
        )
        self.bias1 = (
            torch.nn.ParameterList(
                [torch.nn.Parameter(torch.randn(5, 10)) for _ in range(5)]
            ).to(self.device)
            if has_bias
            else [None for _ in range(5)]
        )

    def forward(self, x):
        l1_out = torch.split(x.to(self.device), 10, dim=2)
        post_l1 = [
            torch.nn.functional.layer_norm(
                l1_out[i], (10,), weight=self.scale0[i], bias=self.bias0[i]
            )
            for i in range(len(l1_out))
        ]
        l1_out = torch.cat(post_l1, dim=2)

        l2_out = torch.split(l1_out, 10, dim=2)
        post_l2 = [
            torch.nn.functional.layer_norm(
                l2_out[i], (5, 10), weight=self.scale1[i], bias=self.bias1[i]
            )
            for i in range(len(l2_out))
        ]

        return torch.cat(post_l2, dim=2)


class MyModule4(torch.nn.Module):
    def __init__(self, z, device, has_bias):
        super().__init__()
        self.z = z
        self.device = device
        self.has_bias = has_bias
        self.seq_len = 10
        self.weights1 = torch.nn.ParameterList(
            [
                torch.nn.Parameter(torch.randn(z - i % 5, z, device=device))
                for i in range(self.seq_len)
            ]
        )
        self.weights2 = torch.nn.ParameterList(
            [
                torch.nn.Parameter(torch.randn(z - i % 5, z, device=device))
                for i in range(self.seq_len)
            ]
        )

        if has_bias:
            self.biases1 = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(torch.randn(z - i % 5, device=device))
                    for i in range(self.seq_len)
                ]
            )
            self.biases2 = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(torch.randn(z - i % 5, device=device))
                    for i in range(self.seq_len)
                ]
            )

    def forward(self, x):
        x = x + 1.2
        x1 = [
            torch.nn.functional.linear(
                x, self.weights1[i], self.biases1[i] if self.has_bias else None
            )
            for i in range(self.seq_len)
        ]
        x2 = torch.cat(x1, dim=1)
        x3 = torch.split(x2, 10, dim=1)
        x4 = torch.cat(x3)
        x5 = [
            torch.nn.functional.linear(
                x4, self.weights2[i], self.biases2[i] if self.has_bias else None
            )
            for i in range(self.seq_len)
        ]
        x6 = torch.cat(x5, dim=1)
        return torch.sigmoid(x6)


class MyModule5(torch.nn.Module):
    def __init__(self, device, has_bias=True):
        super().__init__()
        self.device = device

        self.weights = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.randn(50, 100, device=device)) for _ in range(5)]
        )

        self.biases = (
            torch.nn.ParameterList(
                [torch.nn.Parameter(torch.randn(50, device=device)) for _ in range(5)]
            )
            if has_bias
            else [None for _ in range(5)]
        )

    def forward(self, x):
        l1_out = torch.split(x.to(self.device), 100, dim=1)
        l1_linear = [
            torch.nn.functional.linear(l1_out[i], self.weights[i], self.biases[i])
            for i in range(len(l1_out))
        ]
        l1_out = torch.cat(l1_linear, dim=1)
        return torch.sin(l1_out)


class _TestPointwiseOps(torch.nn.Module):
    def __init__(self, device, has_bias=True):
        super().__init__()
        self.device = device

    def forward(self, x):
        inputs = torch.split(x.to(self.device), 500, dim=1)
        x_split = torch.split(inputs[0].to(self.device), 50, dim=1)
        y_split = torch.split(inputs[1].to(self.device), 50, dim=1)
        sigmoid_1 = [torch.sigmoid(x_split[i]) for i in range(len(x_split))]
        sigmoid_2 = [torch.sigmoid(y_split[i]) for i in range(len(y_split))]
        relu_1 = [torch.nn.functional.relu(sigmoid_1[i]) for i in range(len(sigmoid_1))]
        relu_2 = [torch.nn.functional.relu(sigmoid_2[i]) for i in range(len(sigmoid_2))]
        add = [torch.add(relu_1[i], relu_2[i]) for i in range(len(relu_1))]
        mul = [torch.mul(add[i], add[i]) for i in range(len(add))]
        sub = [torch.sub(mul[i], add[i]) for i in range(len(mul))]
        div = [torch.div(sub[i], add[i]) for i in range(len(sub))]
        return torch.cat(div, dim=1)


class _TestPointwiseOpsWithAlpha(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x):
        inputs = torch.split(x.to(self.device), 500, dim=1)
        x_split = torch.split(inputs[0], 50, dim=1)
        y_split = torch.split(inputs[1], 50, dim=1)
        add = [
            torch.add(x_split[i], y_split[i], alpha=3.0) for i in range(len(x_split))
        ]
        sub = [torch.sub(add[i], y_split[i], alpha=2.0) for i in range(len(add))]
        return torch.cat(sub, dim=1)


class _TestPointwiseOpsPostGrad(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x):
        inputs = torch.ops.aten.split(x.to(self.device), 500, dim=1)
        x_split = torch.ops.aten.split(inputs[0].to(self.device), 50, dim=1)
        y_split = torch.ops.aten.split(inputs[1].to(self.device), 50, dim=1)
        tanh_1 = [torch.ops.aten.tanh(x_split[i]) for i in range(len(x_split))]
        tanh_2 = [torch.ops.aten.tanh(y_split[i]) for i in range(len(y_split))]
        sigmoid_1 = [torch.ops.aten.sigmoid(tanh_1[i]) for i in range(len(tanh_1))]
        sigmoid_2 = [torch.ops.aten.sigmoid(tanh_2[i]) for i in range(len(tanh_2))]
        relu_1 = [torch.ops.aten.relu(sigmoid_1[i]) for i in range(len(sigmoid_1))]
        relu_2 = [torch.ops.aten.relu(sigmoid_2[i]) for i in range(len(sigmoid_2))]
        add = [torch.ops.aten.add(relu_1[i], relu_2[i]) for i in range(len(relu_1))]
        return torch.cat(add, dim=1)


class _TestMathOps(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x):
        inputs = [x.to(self.device) for i in range(10)]
        others = [x.to(self.device) for i in range(10)]
        clamp_input = [x.clamp(min=-1000.1, max=1000.1) for x in inputs]
        clamp_other = [x.clamp(min=-1000.1, max=1000.1) for x in others]
        nan_to_num_input = [torch.nan_to_num(x, 7.0) for x in clamp_input]
        nan_to_num_other = [torch.nan_to_num(x, 7.0) for x in clamp_other]
        detach_input = [x.detach() for x in nan_to_num_input]
        detach_other = [x.detach() for x in nan_to_num_other]
        stack_input = torch.stack(detach_input, dim=0)
        stack_other = torch.stack(detach_other, dim=0)
        return torch.stack((stack_input, stack_other), dim=0)


class _TestDropout(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        split = x.split([20, 20, 20, 20, 20], 1)
        getitem_1 = split[0]
        getitem_2 = split[1]
        getitem_3 = split[2]
        getitem_4 = split[3]
        getitem_5 = split[4]
        dropout = torch.nn.functional.dropout(
            getitem_1, p=0.05, training=True, inplace=False
        )
        dropout_1 = torch.nn.functional.dropout(
            getitem_2, p=0.05, training=True, inplace=False
        )
        dropout_2 = torch.nn.functional.dropout(
            getitem_3, p=0.05, training=True, inplace=False
        )
        dropout_3 = torch.nn.functional.dropout(
            getitem_4, p=0.05, training=True, inplace=False
        )
        dropout_4 = torch.nn.functional.dropout(
            getitem_5, p=0.05, training=True, inplace=False
        )
        return (dropout, dropout_1, dropout_2, dropout_3, dropout_4)


class _TestDropoutMixedArgs(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        split = x.split([20, 20, 20, 20, 20], 1)
        dropout = torch.nn.functional.dropout(split[0], 0.05, True, False)
        dropout_1 = torch.nn.functional.dropout(split[1], 0.05, True, False)
        dropout_2 = torch.nn.functional.dropout(
            split[2], p=0.05, training=True, inplace=False
        )
        dropout_3 = torch.nn.functional.dropout(
            split[3], p=0.05, training=True, inplace=False
        )
        dropout_4 = torch.nn.functional.dropout(split[4], 0.05)
        return (dropout, dropout_1, dropout_2, dropout_3, dropout_4)


@instantiate_parametrized_tests
class TestGroupBatchFusion(TestCase):
    def compare_pred(self, module, traced, input, rtol=1e-3, atol=1e-3):
        ref = module(*input)
        res = traced(*input)
        self.assertEqual(ref, res, rtol=rtol, atol=atol)

    def compare_parameters(self, module, traced):
        ref_params = dict(module.named_parameters())
        res_params = dict(traced.named_parameters())
        self.assertEqual(set(res_params), {"_orig_mod." + key for key in ref_params})
        for key, ref_param in ref_params.items():
            self.assertEqual(
                res_params["_orig_mod." + key],
                ref_param,
                rtol=0,
                atol=0,
                msg=key,
            )

    def compare_gradients(self, module, traced, rtol=1e-3, atol=1e-3):
        ref_grad = {key: param.grad for key, param in module.named_parameters()}
        res_grad = {key: param.grad for key, param in traced.named_parameters()}
        self.assertEqual(set(res_grad), {"_orig_mod." + key for key in ref_grad})
        for key, ref_value in ref_grad.items():
            self.assertEqual(
                res_grad["_orig_mod." + key],
                ref_value,
                rtol=rtol,
                atol=atol,
                msg=key,
            )

    @requires_gpu()
    @unittest.skipIf(not has_fbgemm, "requires fbgemm")
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "group_linear": {"require_fbgemm": True},
        },
    )
    def test_group_linear_fusion(self):
        z = 10
        for has_bias in [True, False]:
            counters.clear()
            module = MyModule(z, has_bias).to(GPU_TYPE)
            ref_module = copy.deepcopy(module)
            input = [torch.randn(z, z, device=GPU_TYPE)]
            traced = torch.compile(module)
            ref = ref_module(*input)
            res = traced(*input)
            self.compare_pred(ref_module, traced, input)
            self.assertEqual(
                counters["inductor"]["group_linear"],
                2,
            )
            ref.sum().backward()
            res.sum().backward()
            self.compare_parameters(ref_module, traced)
            # Fused fbgemm GMM gradients use a different accumulation order
            # than eager FP32 mm. Measured max abs diff is 1.4e-3 on
            # seq1.6.weight; a real grouping bug would be O(1).
            self.compare_gradients(ref_module, traced, rtol=1e-2, atol=1e-2)
            self.assertEqual(
                counters["inductor"]["group_linear"],
                4,
            )
            counters.clear()

    @requires_gpu()
    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @recover_orig_fp32_precision
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={"group_linear": {"require_fbgemm": False}},
    )
    def test_bfx9_skips_group_linear_fusion(self):
        torch.backends.cuda.matmul.fp32_precision = "bfx9"
        inputs = (torch.randn(10, 10, device=GPU_TYPE),)
        for has_bias in (False, True):
            with self.subTest(has_bias=has_bias):
                counters.clear()
                module = MyModule(10, has_bias).to(GPU_TYPE)
                expected = module(*inputs)
                actual = torch.compile(module)(*inputs)
                self.assertEqual(actual, expected)
                self.assertEqual(counters["inductor"]["group_linear"], 0)

    @requires_gpu()
    @unittest.skipIf(not has_fbgemm, "requires fbgemm")
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "group_linear": {"require_fbgemm": True},
        },
    )
    def test_group_linear_fusion_different_shapes(self):
        counters.clear()
        module = MyModule2().eval().to(GPU_TYPE)
        ref_module = copy.deepcopy(module)
        input = [torch.rand(4, 24, device=GPU_TYPE)]
        traced = torch.compile(module)
        ref = ref_module(*input)
        res = traced(*input)
        self.compare_pred(ref_module, traced, input)
        self.assertEqual(
            counters["inductor"]["group_linear"],
            1,
        )
        self.assertEqual(
            counters["inductor"]["batch_fusion"],
            0,
        )
        ref.sum().backward()
        res.sum().backward()
        self.compare_parameters(ref_module, traced)
        self.compare_gradients(ref_module, traced)
        self.assertEqual(
            counters["inductor"]["group_linear"],
            2,
        )
        counters.clear()

    @requires_gpu()
    @unittest.skipIf(GPU_TYPE == "mps", "welford_reduce is yet not implemented for MPS")
    @torch._inductor.config.patch(
        pre_grad_fusion_options={"batch_layernorm": {}},
        post_grad_fusion_options={},
    )
    def test_batch_layer_norm_fusion(self):
        for has_weight in [True, False]:
            for has_bias in [True, False]:
                counters.clear()
                module = MyModule3(GPU_TYPE, has_weight, has_bias).to(GPU_TYPE)
                ref_module = copy.deepcopy(module)
                input = [torch.randn(2, 5, 50, device=GPU_TYPE)]
                traced = torch.compile(module)
                ref = ref_module(*input)
                res = traced(*input)
                self.compare_pred(ref_module, traced, input)
                self.assertEqual(counters["inductor"]["batch_layernorm"], 2)
                ref.sum().backward()
                res.sum().backward()
                self.compare_parameters(ref_module, traced)
                # Fused FP32 reductions differ by up to 5.4e-7 locally.
                self.compare_gradients(ref_module, traced, rtol=1e-5, atol=1e-5)
                counters.clear()

    @requires_gpu()
    @torch._inductor.config.patch(
        post_grad_fusion_options={"batch_linear_lhs": {}},
    )
    def test_batch_linear_lhs_fusion(self):
        z = 10
        for has_bias in [True, False]:
            counters.clear()
            module = MyModule4(z, GPU_TYPE, has_bias)
            ref_module = copy.deepcopy(module)
            input = [torch.randn(20, z, device=GPU_TYPE)]
            traced = torch.compile(module)
            ref = ref_module(*input)
            res = traced(*input)
            self.compare_pred(ref_module, traced, input)
            self.assertEqual(counters["inductor"]["batch_linear_lhs"], 2)
            ref.sum().backward()
            res.sum().backward()
            self.compare_parameters(ref_module, traced)
            # Fused FP32 gradients differ by up to 4.8e-6 locally.
            self.compare_gradients(ref_module, traced, rtol=1e-5, atol=1e-5)
            counters.clear()

    @unittest.skipUnless(HAS_XPU_AND_TRITON, "requires XPU and Triton")
    def test_xpu_auto_enable_batch_linear_lhs(self):
        z = 10
        for has_bias in [True, False]:
            counters.clear()
            module = MyModule4(z, "xpu", has_bias)
            ref_module = copy.deepcopy(module)
            input = [torch.randn(20, z, device="xpu")]
            traced = torch.compile(module)
            ref = ref_module(*input)
            res = traced(*input)
            self.compare_pred(ref_module, traced, input)
            self.assertEqual(counters["inductor"]["batch_linear_lhs"], 2)
            self.assertEqual(ref, res)
            ref.sum().backward()
            res.sum().backward()
            self.compare_parameters(ref_module, traced)
            self.compare_gradients(ref_module, traced, rtol=1e-5, atol=1e-5)
            counters.clear()

    def test_batch_linear_lhs_default_is_xpu_only(self):
        default = config.post_grad_fusion_options["batch_linear_lhs"]
        self.assertEqual(default["devices"], ("xpu",))
        self.assertEqual(default["min_fuse_set_size"], 2)
        self.assertTrue(default["static_widths_only"])
        self.assertEqual(default["max_fuse_tensor_bytes_batch_linear_lhs"], 4 << 20)
        self.assertTrue(default["skip_user_visible"])

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return torch.sin(self.a(x)), torch.cos(self.b(x))

        module = M().eval()
        x = torch.randn(32, 64)
        counters.clear()
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)

    def test_option_matches_graph_devices(self):
        self.assertTrue(_option_matches_graph_devices({}, {"cpu"}))
        self.assertTrue(
            _option_matches_graph_devices({"devices": ("xpu",)}, {"cpu", "xpu"})
        )
        self.assertFalse(_option_matches_graph_devices({"devices": ("xpu",)}, {"cuda"}))
        # A bare string is a single device, not a substring to search for.
        self.assertTrue(_option_matches_graph_devices({"devices": "xpu"}, {"xpu"}))
        self.assertFalse(_option_matches_graph_devices({"devices": "xpu"}, {"xp"}))
        self.assertTrue(_option_matches_graph_devices({"devices": "cpu,xpu"}, {"xpu"}))
        self.assertTrue(_option_matches_graph_devices({"devices": "xpu:0"}, {"xpu"}))
        self.assertTrue(
            _option_matches_graph_devices({"devices": torch.device("xpu")}, {"xpu"})
        )
        # A torch.device with an index selects the device type.
        self.assertTrue(
            _option_matches_graph_devices({"devices": torch.device("xpu:0")}, {"xpu"})
        )
        self.assertTrue(_option_matches_graph_devices({"devices": {"xpu"}}, {"xpu"}))
        # Explicit None keeps the option on; invalid values are rejected.
        self.assertTrue(_option_matches_graph_devices({"devices": None}, {"cuda"}))
        with self.assertRaisesRegex(ValueError, "invalid devices 7"):
            _option_matches_graph_devices({"devices": 7}, {"cuda"})
        with self.assertRaisesRegex(ValueError, "batch_linear_lhs: invalid devices 7"):
            _option_matches_graph_devices({"devices": 7}, {"cuda"}, "batch_linear_lhs")
        with self.assertRaisesRegex(ValueError, "invalid devices entry"):
            _option_matches_graph_devices({"devices": ("xpu", 7)}, {"cuda"})

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_leaves_cat_of_mm_alone(self):
        # cat over mm outputs with no other consumers keeps the zero-copy
        # cat-mm buffer reuse, so the fusion must not match.
        class M(torch.nn.Module):
            def forward(self, a, b, c):
                return torch.cat([torch.mm(a, b), torch.mm(a, c)], dim=1)

        module = M().eval()
        ref_module = copy.deepcopy(module)
        inputs = [
            torch.randn(32, 64),
            torch.randn(64, 16),
            torch.randn(64, 16),
        ]
        counters.clear()
        with torch.no_grad():
            expected = ref_module(*inputs)
            actual = torch.compile(module)(*inputs)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)
        self.assertEqual(actual, expected)
        counters.clear()

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_leaves_add_mm_for_addmm(self):
        # Any add user blocks the fusion; the addmm pattern matcher owns
        # add(mm, bias), and scalar adds stay as written.
        class M(torch.nn.Module):
            def forward(self, a, b, c):
                return torch.mm(a, b) + 1.0, torch.mm(a, c) + 2.0

        module = M().eval()
        ref_module = copy.deepcopy(module)
        inputs = [
            torch.randn(32, 64),
            torch.randn(64, 16),
            torch.randn(64, 32),
        ]
        counters.clear()
        with torch.no_grad():
            expected = ref_module(*inputs)
            actual = torch.compile(module)(*inputs)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)
        self.assertEqual(actual, expected)
        counters.clear()

        # add(mm, tensor bias) is the addmm pattern; it must stay unfused too.
        class Bias(torch.nn.Module):
            def forward(self, a, b, c, bias):
                return torch.mm(a, b) + bias, torch.mm(a, c) + bias

        module = Bias().eval()
        ref_module = copy.deepcopy(module)
        inputs = [
            torch.randn(32, 64),
            torch.randn(64, 16),
            torch.randn(64, 16),
            torch.randn(32, 16),
        ]
        counters.clear()
        with torch.no_grad():
            expected = ref_module(*inputs)
            actual = torch.compile(module)(*inputs)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)
        self.assertEqual(actual, expected)
        counters.clear()

    @parametrize("static_widths_only,expected_count", [(False, 1), (True, 0)])
    def test_batch_linear_lhs_static_widths_only(
        self, static_widths_only, expected_count
    ):
        class M(torch.nn.Module):
            def forward(self, x, w1, w2):
                return torch.mm(x, w1.t()), torch.mm(x, w2.t())

        module = M().eval()
        x = torch.randn(32, 64)
        with torch._inductor.config.patch(
            post_grad_fusion_options={
                "batch_linear_lhs": {
                    "devices": ("cpu",),
                    "min_fuse_set_size": 2,
                    "static_widths_only": static_widths_only,
                }
            },
        ):
            w1 = torch.randn(16, 64)
            w2 = torch.randn(32, 64)
            torch._dynamo.mark_dynamic(w1, 0)
            torch._dynamo.mark_dynamic(w2, 0)
            counters.clear()
            with torch.no_grad():
                expected = module(x, w1, w2)
                actual = torch.compile(module, fullgraph=True)(x, w1, w2)
            self.assertEqual(actual, expected)
            self.assertEqual(counters["inductor"]["batch_linear_lhs"], expected_count)
        counters.clear()

    # Weights sum to 12288 bytes and the returned [32, 16] and [32, 32]
    # outputs each add a contiguous copy of 2048 and 4096 bytes, so the
    # fused total is 18432 bytes.
    @parametrize("max_fuse_tensor_bytes,expected_count", [(18431, 0), (18432, 1)])
    def test_batch_linear_lhs_respects_max_fuse_tensor_bytes(
        self, max_fuse_tensor_bytes, expected_count
    ):
        class M(torch.nn.Module):
            def forward(self, x, w1, w2):
                return torch.mm(x, w1.t()), torch.mm(x, w2.t())

        module = M().eval()
        x = torch.randn(32, 64)
        w1 = torch.randn(16, 64)
        w2 = torch.randn(32, 64)
        with torch._inductor.config.patch(
            post_grad_fusion_options={
                "batch_linear_lhs": {
                    "devices": ("cpu",),
                    "min_fuse_set_size": 2,
                    "max_fuse_tensor_bytes_batch_linear_lhs": max_fuse_tensor_bytes,
                }
            },
        ):
            counters.clear()
            with torch.no_grad():
                expected = module(x, w1, w2)
                actual = torch.compile(module, fullgraph=True)(x, w1, w2)
            self.assertEqual(actual, expected)
            self.assertEqual(counters["inductor"]["batch_linear_lhs"], expected_count)
        counters.clear()

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {
                "devices": ("cpu",),
                "min_fuse_set_size": 2,
                "max_fuse_tensor_bytes_batch_linear_lhs": 12288,
            }
        },
    )
    def test_batch_linear_lhs_declined_subset_not_retried(self):
        # Each 5KB weight passes the per-node cap check, but the fused
        # subset of all three is over the 12KB cap. The decline must be
        # remembered so the same subset is not walked and declined again.
        class M(torch.nn.Module):
            def forward(self, x, w1, w2, w3):
                outs = (
                    torch.mm(x, w1.t()),
                    torch.mm(x, w2.t()),
                    torch.mm(x, w3.t()),
                )
                return (*outs, torch.stack(outs).sum(0))

        module = M().eval()
        x = torch.randn(32, 64)
        weights = [torch.randn(20, 64) for _ in range(3)]
        counters.clear()
        with torch.no_grad():
            with _record_fusion_subsets() as subsets:
                expected = module(x, *weights)
                actual = torch.compile(module, fullgraph=True)(x, *weights)
        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)
        self.assertEqual(counters["inductor"]["batch_linear_lhs_declined"], 1)
        self.assertEqual(subsets, [3])
        counters.clear()

    def test_batch_linear_lhs_explicit_post_grad_options_win(self):
        # An explicit post_grad_fusion_options entry that differs from the
        # shipped default wins over the legacy pre_grad_fusion_options key,
        # so min_fuse_set_size: 3 leaves the pair unfused.
        class M(torch.nn.Module):
            def forward(self, x, w1, w2):
                return torch.mm(x, w1.t()), torch.mm(x, w2.t())

        module = M().eval()
        x = torch.randn(32, 64)
        w1 = torch.randn(16, 64)
        w2 = torch.randn(32, 64)
        with torch._inductor.config.patch(
            pre_grad_fusion_options={
                "batch_linear_lhs": {"min_fuse_set_size": 2},
            },
            post_grad_fusion_options={
                "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 3},
            },
        ):
            counters.clear()
            with torch.no_grad():
                expected = module(x, w1, w2)
                actual = torch.compile(module, fullgraph=True)(x, w1, w2)
            self.assertEqual(actual, expected)
            self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)
        counters.clear()

    def test_batch_linear_lhs_explicit_post_grad_options_fuse(self):
        # The explicit post-grad entry wins and is the one that fuses: a pair
        # fuses with min_fuse_set_size: 2 while the legacy pre-grad key asks 3.
        class M(torch.nn.Module):
            def forward(self, x, w1, w2):
                return torch.mm(x, w1.t()), torch.mm(x, w2.t())

        module = M().eval()
        x = torch.randn(32, 64)
        w1 = torch.randn(16, 64)
        w2 = torch.randn(32, 64)
        with torch._inductor.config.patch(
            pre_grad_fusion_options={
                "batch_linear_lhs": {"min_fuse_set_size": 3},
            },
            post_grad_fusion_options={
                "batch_linear_lhs": {"min_fuse_set_size": 2},
            },
        ):
            counters.clear()
            with torch.no_grad():
                expected = module(x, w1, w2)
                actual = torch.compile(module, fullgraph=True)(x, w1, w2)
            self.assertEqual(actual, expected)
            self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        counters.clear()

    def test_batch_linear_lhs_default_options_fuse_fake_xpu_graph(self):
        # Pin the shipped post_grad_fusion_options against the pass without
        # an XPU device: a fake-xpu graph with pointwise-consumed projections
        # must fuse under the defaults. The next test pins the user-visible
        # exclusion.
        def f(x, w1, w2):
            return torch.sigmoid(torch.mm(x, w1.t())), torch.sigmoid(
                torch.mm(x, w2.t())
            )

        with FakeTensorMode():
            fake_inputs = [
                torch.randn(32, 64, device="xpu"),
                torch.randn(16, 64, device="xpu"),
                torch.randn(32, 64, device="xpu"),
            ]
            gm = make_fx(f)(*fake_inputs)

        counters.clear()
        opts = default_graph_search_options.copy()
        opts.update(config.post_grad_fusion_options["batch_linear_lhs"])
        rule = BatchLinearLHSFusion(graph_search_options=opts)
        apply_group_batch_fusion(gm.graph, rule)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        counters.clear()

    def test_batch_linear_lhs_default_options_skip_fake_xpu_user_visible(self):
        # The shipped default leaves returned projections unfused so their
        # contiguous output copies stay off the default path.
        def f(x, w1, w2):
            return torch.mm(x, w1.t()), torch.mm(x, w2.t())

        with FakeTensorMode():
            fake_inputs = [
                torch.randn(32, 64, device="xpu"),
                torch.randn(16, 64, device="xpu"),
                torch.randn(32, 64, device="xpu"),
            ]
            gm = make_fx(f)(*fake_inputs)

        counters.clear()
        opts = default_graph_search_options.copy()
        opts.update(config.post_grad_fusion_options["batch_linear_lhs"])
        rule = BatchLinearLHSFusion(graph_search_options=opts)
        apply_group_batch_fusion(gm.graph, rule)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)
        counters.clear()

    def test_batch_linear_lhs_default_graph_device_filter_fake_graphs(self):
        def f(x, w1, w2):
            return torch.sigmoid(torch.mm(x, w1.t())), torch.sigmoid(
                torch.mm(x, w2.t())
            )

        def build(device):
            with FakeTensorMode():
                fake_inputs = [
                    torch.randn(32, 64, device=device),
                    torch.randn(16, 64, device=device),
                    torch.randn(32, 64, device=device),
                ]
                return make_fx(f)(*fake_inputs)

        for device, expected in (("cpu", 0), ("xpu", 1)):
            gm = build(device)
            counters.clear()
            torch._inductor.fx_passes.group_batch_fusion.group_batch_fusion_passes(
                gm.graph, pre_grad=False
            )
            self.assertEqual(counters["inductor"]["batch_linear_lhs"], expected)
            counters.clear()

    def test_batch_linear_lhs_default_drops_graph_without_matmul(self):
        def f(x):
            return torch.sigmoid(x)

        with FakeTensorMode():
            gm = make_fx(f)(torch.randn(32, 64, device="xpu"))

        counters.clear()
        with patch.object(
            torch._inductor.fx_passes.group_batch_fusion,
            "apply_group_batch_fusion",
        ) as apply:
            torch._inductor.fx_passes.group_batch_fusion.group_batch_fusion_passes(
                gm.graph, pre_grad=False
            )
        apply.assert_not_called()
        counters.clear()

    @parametrize("dynamic", [False, True])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_cpu_silu_modules_fuse(self, dynamic):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = torch.nn.Linear(64, 16, bias=False)
                self.up = torch.nn.Linear(64, 16, bias=False)
                self.act = torch.nn.SiLU()

            def forward(self, x):
                gate = self.gate(x)
                up = self.up(x)
                out = self.act(gate) * up
                # Exercise the symbolic batch-size output without preventing
                # fusion of the two pointwise-consumed projections.
                return (out, gate.shape[0]) if dynamic else out

        module = M().eval()
        x = torch.randn(32, 64)
        if dynamic:
            torch._dynamo.mark_dynamic(x, 0)
        counters.clear()
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @parametrize("consumer", ["softmax", "layer_norm"])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_cpu_functional_consumers_fuse(self, consumer):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                a = self.a(x)
                b = self.b(x)
                if consumer == "softmax":
                    return torch.nn.functional.softmax(
                        a, dim=-1
                    ) * torch.nn.functional.softmax(b, dim=-1)
                return torch.nn.functional.layer_norm(
                    a, (16,)
                ) * torch.nn.functional.layer_norm(b, (16,))

        module = M().eval()
        x = torch.randn(32, 64)
        counters.clear()
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @parametrize("invalid_projection", ["bias_width", "bias_rank"])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_invalid_projection_keeps_valid_subset(
        self, invalid_projection
    ):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(8, 4, bias=False)
                self.b = torch.nn.Linear(8, 4, bias=False)
                self.bad_weights = torch.nn.ParameterList(
                    [
                        torch.nn.Parameter(torch.randn(6, 8)),
                        torch.nn.Parameter(torch.randn(6, 8)),
                    ]
                )
                if invalid_projection == "bias_width":
                    shape = (1,)
                else:
                    shape = (1, 6)
                self.bad_biases = torch.nn.ParameterList(
                    [
                        torch.nn.Parameter(torch.randn(shape)),
                        torch.nn.Parameter(torch.randn(shape)),
                    ]
                )

            def forward(self, x):
                bad = tuple(
                    torch.nn.functional.linear(x, weight, bias)
                    for weight, bias in zip(self.bad_weights, self.bad_biases)
                )
                return torch.sin(self.a(x)), torch.cos(self.b(x)), *bad

        module = M().eval()
        x = torch.randn(4, 8)
        counters.clear()
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        self.assertEqual(subsets, [2])

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_zero_width_preserves_stride(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.valid_weights = torch.nn.ParameterList(
                    [
                        torch.nn.Parameter(torch.randn(4, 8)),
                        torch.nn.Parameter(torch.randn(4, 8)),
                    ]
                )
                self.empty_weights = torch.nn.ParameterList(
                    [
                        torch.nn.Parameter(torch.randn(0, 8)),
                        torch.nn.Parameter(torch.randn(0, 8)),
                    ]
                )

            def forward(self, x):
                valid = tuple(
                    torch.sin(torch.nn.functional.linear(x, w))
                    for w in self.valid_weights
                )
                empty = tuple(
                    torch.nn.functional.linear(x, w) for w in self.empty_weights
                )
                return *valid, *empty

        module = M().eval()
        x = torch.randn(4, 8)
        counters.clear()
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual([t.stride() for t in actual], [t.stride() for t in expected])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        self.assertEqual(subsets, [2])

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_different_width_pointwise_consumers_fuse(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj_large = torch.nn.Linear(64, 192, bias=False)
                self.proj_small = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return torch.sin(self.proj_large(x)), torch.cos(self.proj_small(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)

        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        self.assertEqual(subsets, [2])

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_symbolic_projection_width_fuses(self):
        # Weights and biases are graph inputs so Dynamo keeps their leading
        # dimension symbolic; the matcher must still prove the width check.
        def fn(x, w1, w2, b1, b2):
            return (
                torch.sin(torch.nn.functional.linear(x, w1, b1)),
                torch.cos(torch.nn.functional.linear(x, w2, b2)),
            )

        x = torch.randn(4, 8)
        w1 = torch.randn(6, 8)
        w2 = torch.randn(6, 8)
        b1 = torch.randn(6)
        b2 = torch.randn(6)
        for tensor in (w1, w2, b1, b2):
            torch._dynamo.mark_dynamic(tensor, 0)
        counters.clear()
        with torch.no_grad():
            expected = fn(x, w1, w2, b1, b2)
            actual = torch.compile(fn, fullgraph=True)(x, w1, w2, b1, b2)
        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_keeps_contiguous_fusion(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj_large = torch.nn.Linear(64, 192, bias=False)
                self.proj_a = torch.nn.Linear(64, 16, bias=False)
                self.proj_b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                large = _require_contiguous(self.proj_large(x).contiguous())
                a = _require_contiguous(self.proj_a(x).contiguous())
                b = _require_contiguous(self.proj_b(x).contiguous())
                return torch.cat((large, a, b), dim=1)

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)

        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        self.assertEqual(subsets, [3])

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_materializes_output_users(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.large = torch.nn.Linear(64, 48, bias=False)
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return (
                    self.large(x),
                    torch.sin(self.a(x)),
                    torch.cos(self.b(x)),
                )

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # A direct graph output must keep eager strides and own storage.
        self.assertEqual(actual[0].stride(), expected[0].stride())
        self.assertEqual(actual[0].view(-1), expected[0].view(-1))
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        self.assertEqual(subsets, [3])

    @parametrize("view", ["unsqueeze", "split"])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_materializes_output_views(self, view):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.large = torch.nn.Linear(64, 48, bias=False)
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                large = self.large(x)
                large = (
                    large.unsqueeze(0)
                    if view == "unsqueeze"
                    else large.split(16, dim=0)[0]
                )
                return large, torch.sin(self.a(x)), torch.cos(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # A view of the projection returned as output must still be contiguous.
        self.assertEqual(actual[0].stride(), expected[0].stride())
        self.assertEqual(actual[0].view(-1), expected[0].view(-1))
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        self.assertEqual(subsets, [3])

    def test_batch_linear_lhs_post_grad_strided_meta(self):
        from torch._inductor.fx_passes.group_batch_fusion import BatchLinearLHSFusion

        graph = torch.fx.Graph()
        input = graph.placeholder("input")
        input.meta["val"] = torch.randn(4, 8)
        weights = []
        for i in range(3):
            weight = graph.placeholder(f"weight_{i}")
            weight.meta["val"] = torch.randn(8, 6)
            weights.append(weight)
        mms = []
        for weight in weights:
            mm = graph.call_function(torch.ops.aten.mm.default, args=(input, weight))
            mm.meta["val"] = torch.ops.aten.mm(input.meta["val"], weight.meta["val"])
            mms.append(mm)
        graph.output(tuple(mms))

        BatchLinearLHSFusion().fuse(graph, mms)

        getitems = [node for node in graph.nodes if node.target is operator.getitem]
        self.assertEqual(len(getitems), 3)
        for getitem in getitems:
            self.assertEqual(getitem.meta["val"].shape, torch.Size([4, 6]))
            # The slice keeps the wide GEMM row stride, not the eager (6, 1).
            self.assertEqual(getitem.meta["val"].stride(), (18, 1))
        # Direct graph outputs are materialized to eager contiguous slices;
        # internal consumers keep the honest strided getitem.
        output = next(node for node in graph.nodes if node.op == "output")
        clones = [
            arg for arg in output.args[0] if arg.target is torch.ops.aten.clone.default
        ]
        self.assertEqual(len(clones), 3)
        for clone in clones:
            self.assertIs(clone.args[0].target, operator.getitem)
            self.assertEqual(clone.meta["val"].shape, torch.Size([4, 6]))
            self.assertEqual(clone.meta["val"].stride(), (6, 1))
        graph.lint()

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_post_grad_view_stride(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q = torch.nn.Linear(64, 16, bias=False)
                self.k = torch.nn.Linear(64, 16, bias=False)
                self.v = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return (
                    torch.sin(self.q(x).flatten()),
                    torch.cos(self.k(x)),
                    self.v(x),
                )

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0].stride(), expected[0].stride())
        self.assertEqual(actual[0].stride(), (1,))
        # self.v(x) is returned directly, so it must keep eager strides.
        self.assertEqual(actual[2].stride(), expected[2].stride())
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @torch._inductor.config.patch(
        strict_output_strides=True,
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_post_grad_strict_output_strides(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q = torch.nn.Linear(64, 16, bias=False)
                self.a = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return self.q(x).t(), torch.sin(self.a(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0].stride(), expected[0].stride())
        self.assertEqual(actual[0].stride(), (1, 16))
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_post_grad_as_strided(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q = torch.nn.Linear(64, 16, bias=False)
                self.a = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return (
                    torch.sin(self.q(x).as_strided((32, 16), (16, 1))),
                    torch.cos(self.a(x)),
                )

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # as_strided observes the raw storage, so lowering cannot materialize
        # the wide GEMM row stride away. The pass must skip this fusion.
        self.assertEqual(subsets, [])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)

    @parametrize("consumer", ["as_strided", "as_strided_copy"])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_post_grad_aliased_as_strided(self, consumer):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)
                self.c = torch.nn.Linear(64, 48, bias=False)
                self.d = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                a = self.a(x)
                if consumer == "as_strided":
                    out = a.t().as_strided((48, 32), (32, 1))
                else:
                    out = torch.as_strided_copy(a.t(), (48, 32), (32, 1))
                return (
                    torch.sin(out),
                    torch.cos(self.b(x)),
                    self.c(x),
                    self.d(x),
                )

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # The view chain leading to the raw-storage consumer blocks a, while
        # the unrelated b/c/d projections still fuse.
        self.assertEqual(subsets, [3])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @parametrize("view", ["split", "unbind"])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_post_grad_getitem_as_strided(self, view):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                large = self.a(x)
                if view == "split":
                    piece = large.split(16, dim=0)[0]
                    out = piece.as_strided((16, 48), (48, 1))
                else:
                    piece = large.unbind(1)[0]
                    out = piece.as_strided((32,), (1,))
                return torch.sin(out), torch.cos(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # as_strided behind a multi-output view still observes raw storage.
        self.assertEqual(subsets, [])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)

    @parametrize("view", ["split", "unbind"])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_post_grad_multi_output_view_fuses(self, view):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                large = self.a(x)
                piece = (
                    large.split(16, dim=0)[0] if view == "split" else large.unbind(1)[0]
                )
                return torch.sin(piece), torch.cos(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(subsets, [2])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @parametrize(
        "consumer",
        [
            "unsafe_view",
            "unsafe_view_pointwise",
            "channels_last",
            "broadcast",
            "setitem",
            "transpose_mutation",
        ],
    )
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_alias_consumers_keep_numerics(self, consumer):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                large = self.a(x)
                if consumer == "unsafe_view":
                    out = torch.ops.aten._unsafe_view.default(large, [4, 384])
                elif consumer == "unsafe_view_pointwise":
                    out = torch.sin(
                        torch.ops.aten._unsafe_view.default(large, [4, 384])
                    )
                elif consumer == "channels_last":
                    out = large.view(32, 4, 1, 12).to(memory_format=torch.channels_last)
                elif consumer == "broadcast":
                    out = torch.broadcast_to(large, (4, 32, 48))
                elif consumer == "setitem":
                    large[0] = 0
                    out = large
                else:
                    large.t().mul_(2)
                    out = large
                return out, torch.cos(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual([t.stride() for t in actual], [t.stride() for t in expected])
        self.assertEqual(subsets, [2])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    def _run_batch_linear_lhs_eval(self, module, x, *, shape_padding=True, **cfg):
        torch._dynamo.reset()
        counters.clear()
        with (
            torch._inductor.config.patch(shape_padding=shape_padding, **cfg),
            torch.no_grad(),
        ):
            expected = module(x)
            actual, codes = run_and_get_code(torch.compile(module, fullgraph=True), x)
        self.assertEqual(actual, expected, rtol=2e-2, atol=2e-2)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        return actual, codes[0]

    @requires_gpu()
    @unittest.skipUnless(
        _pad_pass_measured(torch.device(GPU_TYPE)), "pad_mm backend alignment path"
    )
    @parametrize("bias", [False, True])
    @parametrize("shape_padding", [True, False])
    @torch._inductor.config.patch(
        freezing=False,
        post_grad_fusion_options={
            "batch_linear_lhs": {"min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_gpu_align_and_pad(self, bias, shape_padding):
        """(4, 32) bf16 reorders aligned 32 to offset 0 and pads to 40 when shape_padding=True."""

        class TwoBranchLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.unaligned = torch.nn.Linear(64, 4, bias=bias)
                self.aligned = torch.nn.Linear(64, 32, bias=bias)
                self.up = torch.nn.Linear(32, 64, bias=False)

            def forward(self, x):
                return self.up(self.aligned(x)) + self.unaligned(x).sum(
                    dim=-1, keepdim=True
                )

        x = torch.randn(16, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        module = TwoBranchLinear().to(device=GPU_TYPE, dtype=torch.bfloat16).eval()
        actual, code = self._run_batch_linear_lhs_eval(
            module, x, shape_padding=shape_padding
        )
        self.assertEqual(actual.shape, (16, 64))
        width = 40 if shape_padding else 36
        FileCheck().check(f"((16, {width}), ({width}, 1)").check(
            "reinterpret_tensor(buf"
        ).check(f"(16, 32), ({width}, 1), 0)").run(code)

    @requires_gpu()
    @unittest.skipUnless(
        _pad_pass_measured(torch.device(GPU_TYPE)), "pad_mm backend alignment path"
    )
    @torch._inductor.config.patch(
        freezing=False,
        shape_padding=True,
        post_grad_fusion_options={
            "batch_linear_lhs": {"min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_gpu_align_training_and_edge_cases(self):
        """Training gradients, tiny-sum skip, reorder-only, 9-sibling pad, and tight byte cap."""

        class TwoBranchLinear(torch.nn.Module):
            def __init__(self, n1, n2, bias=False):
                super().__init__()
                self.a = torch.nn.Linear(64, n1, bias=bias)
                self.b = torch.nn.Linear(64, n2, bias=bias)
                self.up = torch.nn.Linear(n2, 64, bias=False)

            def forward(self, x):
                return self.up(self.b(x)) + self.a(x).sum(dim=-1, keepdim=True)

        x = torch.randn(16, 64, device=GPU_TYPE, dtype=torch.bfloat16)

        # Training fwd+bwd: reordered weights produce matching gradients.
        torch._dynamo.reset()
        counters.clear()
        train_mod = TwoBranchLinear(4, 32, bias=True).to(
            device=GPU_TYPE, dtype=torch.bfloat16
        )
        ref_mod = copy.deepcopy(train_mod)
        x_train = x.clone().requires_grad_(True)
        x_ref = x.clone().requires_grad_(True)
        out_train = torch.compile(train_mod, fullgraph=True)(x_train)
        out_train.sum().backward()
        out_ref = ref_mod(x_ref)
        out_ref.sum().backward()
        self.assertEqual(out_train, out_ref, rtol=2e-2, atol=2e-2)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        for param_train, param_ref in zip(train_mod.parameters(), ref_mod.parameters()):
            self.assertEqual(param_train.grad, param_ref.grad, rtol=3e-2, atol=3e-2)

        # Tiny unaligned sum (1, 1) bf16 stays unpadded (width 2, not bloated to 8).
        tiny_mod = (
            TwoBranchLinear(1, 1).to(device=GPU_TYPE, dtype=torch.bfloat16).eval()
        )
        _, tiny_code = self._run_batch_linear_lhs_eval(tiny_mod, x)
        FileCheck().check("((16, 2), (2, 1)").run(tiny_code)

        # Reorder-only (4, 32, 4) -> total 40 already aligned (pad=0), 32 at offset 0.
        class ThreeBranchLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 4, bias=False)
                self.b = torch.nn.Linear(64, 32, bias=False)
                self.c = torch.nn.Linear(64, 4, bias=False)
                self.up = torch.nn.Linear(32, 64, bias=False)

            def forward(self, x):
                return (
                    self.up(self.b(x))
                    + self.a(x).sum(dim=-1, keepdim=True)
                    + self.c(x).sum(dim=-1, keepdim=True)
                )

        three_mod = ThreeBranchLinear().to(device=GPU_TYPE, dtype=torch.bfloat16).eval()
        _, three_code = self._run_batch_linear_lhs_eval(three_mod, x)
        FileCheck().check("((16, 40), (40, 1)").check("reinterpret_tensor(buf").check(
            "(16, 32), (40, 1), 0)"
        ).run(three_code)

        # 9-sibling unaligned fusion pads only the last slice (no full (64, 67) copy).
        class NineBranchLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                widths = [3] + [8] * 8
                self.projs = torch.nn.ModuleList(
                    [torch.nn.Linear(64, w, bias=False) for w in widths]
                )

            def forward(self, x):
                return torch.stack([proj(x).sum(dim=-1) for proj in self.projs])

        torch._dynamo.reset()
        counters.clear()
        nine_mod = NineBranchLinear().to(device=GPU_TYPE, dtype=torch.bfloat16).eval()
        with torch.no_grad():
            expected_nine = nine_mod(x)
            actual_nine, codes_nine = run_and_get_code(
                torch.compile(nine_mod, fullgraph=True), x
            )
        self.assertEqual(actual_nine, expected_nine, rtol=5e-2, atol=5e-2)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        FileCheck().check("((16, 72), (72, 1)").run(codes_nine[0])
        self.assertNotIn("((64, 67),", codes_nine[0])

        # Tight byte cap (4608B = exact unpadded weights) drops pad, keeps fusion & reorder.
        cap_mod = (
            TwoBranchLinear(4, 32).to(device=GPU_TYPE, dtype=torch.bfloat16).eval()
        )
        cap_opts = {
            "batch_linear_lhs": {
                "min_fuse_set_size": 2,
                "max_fuse_tensor_bytes_batch_linear_lhs": 4608,
            }
        }
        _, cap_code = self._run_batch_linear_lhs_eval(
            cap_mod, x, post_grad_fusion_options=cap_opts
        )
        self.assertEqual(counters["inductor"]["batch_linear_lhs_pad_declined"], 1)
        FileCheck().check("((16, 36), (36, 1)").check("reinterpret_tensor(buf").check(
            "(16, 32), (36, 1), 0)"
        ).run(cap_code)

    @requires_gpu()
    @unittest.skipUnless(
        _pad_pass_measured(torch.device(GPU_TYPE)), "pad_mm backend alignment path"
    )
    @parametrize("widths,total_width", [((4, 32, 4), 40), ((3, 32), 35)])
    @torch._inductor.config.patch(
        freezing=False,
        shape_padding=True,
        post_grad_fusion_options={
            "batch_linear_lhs": {"min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_gpu_align_preserves_dim1_cat(self, widths, total_width):
        """Shared dim=1 cat consumer skips reorder/pad so split_with_sizes + cat cancels."""

        class CatMM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projs = torch.nn.ModuleList(
                    [torch.nn.Linear(64, w, bias=False) for w in widths]
                )
                self.down = torch.nn.Linear(sum(widths), 64, bias=False)

            def forward(self, x):
                return self.down(torch.cat([proj(x) for proj in self.projs], dim=1))

        x = torch.randn(16, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        cat_mod = CatMM().to(device=GPU_TYPE, dtype=torch.bfloat16).eval()
        _, code = self._run_batch_linear_lhs_eval(cat_mod, x)
        # Only 1 Triton kernel (weight cat) and 1 (16, total_width) buffer: activation cat cancelled.
        self.assertEqual(code.count("@triton.jit"), 1)
        self.assertEqual(code.count(f"((16, {total_width}), ({total_width}, 1)"), 1)

    @requires_gpu()
    @unittest.skipUnless(
        _pad_pass_measured(torch.device(GPU_TYPE)), "pad_mm backend alignment path"
    )
    @torch._inductor.config.patch(
        batch_invariant=True,
        freezing=False,
        shape_padding=True,
    )
    def test_batch_linear_lhs_batch_invariant_pad_ignores_batch_size(self):
        # Weights are 64 * 36 * 2 = 4608 bytes, pad adds 512 bytes (5120 total),
        # and each returned row would add 72 copy bytes (at batch 32: 4608 + 2304
        # = 6912 > 6000). Under batch_invariant the byte cap ignores batch-dependent
        # output-copy bytes so both fusion and padding stay identical for batch 1, 16, 32.
        class TwoOutputs(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 4, bias=False)
                self.b = torch.nn.Linear(64, 32, bias=False)

            def forward(self, x):
                return self.a(x), self.b(x)

        module = TwoOutputs().to(device=GPU_TYPE, dtype=torch.bfloat16).eval()
        x = torch.randn(32, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        for max_bytes, expected_width, expected_pad_declined in (
            (6000, 40, 0),
            (4608, 36, 1),
        ):
            opts = {
                "batch_linear_lhs": {
                    "min_fuse_set_size": 2,
                    "max_fuse_tensor_bytes_batch_linear_lhs": max_bytes,
                }
            }
            for batch in (1, 16, 32):
                _, code = self._run_batch_linear_lhs_eval(
                    module, x[:batch], post_grad_fusion_options=opts
                )
                self.assertEqual(
                    counters["inductor"]["batch_linear_lhs_pad_declined"],
                    expected_pad_declined,
                )
                FileCheck().check(
                    f"(({batch}, {expected_width}), ({expected_width}, 1)"
                ).run(code)

    @parametrize("alias", ["self", "transpose", "view"])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_preserves_alias_observation(self, alias):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                large = self.a(x)
                if alias == "self":
                    other = large
                elif alias == "transpose":
                    other = large.t()
                else:
                    other = large.view(32, 4, 12)
                return _same_ptr(large, other), torch.sin(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # The pass refuses to fuse when a consumer observes two aliases, so
        # eager aliasing (and this data_ptr comparison) is preserved.
        self.assertEqual(actual[0].item(), 1.0)
        self.assertEqual(subsets, [])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_preserves_alias_observation_kwargs(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                large = self.a(x)
                out = torch.empty(1)
                _same_ptr_out(large, large.t(), out)
                return out, torch.sin(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # auto_functionalized keeps the aliases in kwargs; the guard must
        # still see them and refuse the fusion.
        self.assertEqual(actual[0].item(), 1.0)
        self.assertEqual(subsets, [])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_preserves_mutated_view(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                large = self.a(x)
                _mutate_input(large.t())
                return large, torch.sin(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # auto_functionalized_v2 rebuilds the mutated view from the base, so
        # fusing would let it write into sibling columns.
        self.assertEqual(subsets, [])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_single_alias_consumer_fuses(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                large = self.a(x)
                return _same_ptr(large, x), torch.sin(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # A consumer with one aliased input does not observe alias identity.
        self.assertEqual(actual[0].item(), 0.0)
        self.assertEqual(subsets, [2])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    def test_batch_linear_lhs_alias_guard_read_only_hop(self):
        from torch._inductor.fx_passes.group_batch_fusion import BatchLinearLHSFusion

        def build(hop):
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            x.meta["val"] = torch.randn(32, 64)
            w = graph.placeholder("w")
            w.meta["val"] = torch.randn(48, 64)
            mm = graph.call_function(torch.ops.aten.mm.default, args=(x, w))
            mm.meta["val"] = torch.randn(32, 48)
            view = graph.call_function(torch.ops.aten.t.default, args=(mm,))
            view.meta["val"] = torch.randn(48, 32)
            graph.call_function(hop, args=(view,))
            return mm

        # A read-only HOP with one aliased input reads the slice with its real
        # strides, so it must not block fusion.
        self.assertFalse(
            BatchLinearLHSFusion._consumes_multiple_aliases(
                build(torch.ops.higher_order.flex_attention)
            )
        )
        # auto_functionalized rebuilds the mutated view from the base.
        self.assertTrue(
            BatchLinearLHSFusion._consumes_multiple_aliases(
                build(torch.ops.higher_order.auto_functionalized)
            )
        )

    def test_batch_linear_lhs_match_ignores_mm_dtype(self):
        from torch._inductor.fx_passes.group_batch_fusion import BatchLinearLHSFusion

        graph = torch.fx.Graph()
        input = graph.placeholder("input")
        weight = graph.placeholder("weight")
        input.meta["val"] = torch.randn(4, 8)
        weight.meta["val"] = torch.randn(8, 6)
        mm = graph.call_function(
            torch.ops.aten.mm.dtype,
            args=(input, weight),
            kwargs={"out_dtype": torch.float32},
        )
        mm.meta["val"] = torch.randn(4, 6)
        self.assertIsNone(BatchLinearLHSFusion().match(mm))

    def test_batch_linear_lhs_reaches_user_visible_output_static_call(self):
        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        add = next(node for node in gm.graph.nodes if node.op == "call_function")
        self.assertTrue(
            BatchLinearLHSFusion._reaches_user_visible_output(add, gm.graph)
        )
        visible = BatchLinearLHSFusion._user_visible_outputs(gm.graph)
        self.assertTrue(
            BatchLinearLHSFusion._reaches_user_visible_output(add, gm.graph, visible)
        )

    def test_batch_linear_lhs_stage_config_migration(self):
        from torch._inductor.fx_passes.group_batch_fusion import (
            generate_fusion_from_config,
        )

        # batch_linear_lhs is registered post grad. The old pre-grad key is
        # forwarded by group_batch_fusion_passes; the E2E test above covers it.
        self.assertEqual(
            len(generate_fusion_from_config({"batch_linear_lhs": {}}, pre_grad=False)),
            1,
        )
        # Other cross-stage fusion options still fail loudly.
        with self.assertRaises(KeyError):
            generate_fusion_from_config({"group_linear": {}}, pre_grad=True)

    @torch._inductor.config.patch(
        pre_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2}
        },
    )
    def test_batch_linear_lhs_pre_grad_option_runs_post_grad(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return torch.sin(self.a(x)), torch.cos(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # Existing configs still enable the fusion through the pre-grad option;
        # it now runs in the post-grad pass.
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @torch._inductor.config.patch(
        pre_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("xpu",), "min_fuse_set_size": 2}
        },
    )
    def test_batch_linear_lhs_pre_grad_option_respects_devices(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return torch.sin(self.a(x)), torch.cos(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        # The forwarded pre-grad option keeps its device restriction; this is a
        # CPU graph, so the XPU-only option must not fuse.
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 0)

    @parametrize(
        "consumer",
        [
            "clone",
            "contiguous",
            "to_float64",
            "zero_pad",
            "nonzero_pad",
            "two_contiguous",
        ],
    )
    @parametrize("m", [1, 32])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_copy_consumers_keep_numerics(self, consumer, m):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)
                self.c = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                large = self.a(x)
                if consumer == "clone":
                    out = large.clone()
                elif consumer == "contiguous":
                    out = large.contiguous()
                elif consumer == "to_float64":
                    out = large.to(torch.float64)
                elif consumer == "zero_pad":
                    out = torch.nn.functional.pad(large, (0, 0))
                elif consumer == "nonzero_pad":
                    out = torch.nn.functional.pad(large, (0, 2))
                else:
                    return (
                        large.contiguous(),
                        large.contiguous(),
                        torch.sin(self.b(x)),
                        self.c(x),
                    )
                return out, torch.sin(self.b(x)), self.c(x)

        counters.clear()
        module = M().eval()
        x = torch.randn(m, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        if consumer == "to_float64":
            # The inputs are float32 GEMMs; compare at float32 precision.
            self.assertEqual(actual[0].float(), expected[0].float())
            self.assertEqual(actual[1:], expected[1:])
        else:
            self.assertEqual(actual, expected)
        self.assertEqual([t.stride() for t in actual], [t.stride() for t in expected])
        self.assertEqual(subsets, [3])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        if consumer == "two_contiguous":
            self.assertEqual(actual[0].data_ptr(), actual[1].data_ptr())

    @parametrize("p,inplace", [(0.5, False), (0.0, False), (0.5, True)])
    @parametrize("m", [1, 32])
    @torch._inductor.config.patch(
        fallback_random=True,
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_dropout_keeps_numerics(self, p, inplace, m):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(64, 48, bias=False)
                self.b = torch.nn.Linear(64, 48, bias=False)
                self.c = torch.nn.Linear(64, 48, bias=False)

            def forward(self, x):
                dropped = torch.nn.functional.dropout(
                    self.a(x), p, True, inplace=inplace
                )
                return dropped, torch.sin(self.b(x)), self.c(x)

        counters.clear()
        module = M().eval()
        x = torch.randn(m, 64)
        with torch.no_grad():
            torch.manual_seed(1234)
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                torch.manual_seed(1234)
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual([t.stride() for t in actual], [t.stride() for t in expected])
        self.assertEqual(subsets, [3])
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @parametrize("consumer", ["custom_contiguous", "merge_view"])
    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_materializes_layout_consumers(self, consumer):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.large = torch.nn.Linear(64, 48, bias=False)
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                large = self.large(x)
                if consumer == "custom_contiguous":
                    large = _require_contiguous(large)
                else:
                    large = large.view(-1)
                return large, torch.sin(self.a(x)), torch.cos(self.b(x))

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            with _record_fusion_subsets() as subsets:
                actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0].stride(), expected[0].stride())
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        self.assertEqual(subsets, [3])

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_materializes_dropout(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.large = torch.nn.Linear(64, 48, bias=False)
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return (
                    torch.ops.aten.dropout.default(self.large(x), 0.0, True),
                    torch.sin(self.a(x)),
                    torch.cos(self.b(x)),
                )

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @torch._inductor.config.patch(
        post_grad_fusion_options={
            "batch_linear_lhs": {"devices": ("cpu",), "min_fuse_set_size": 2},
        },
    )
    def test_batch_linear_lhs_materializes_inplace_view(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.large = torch.nn.Linear(64, 48, bias=False)
                self.a = torch.nn.Linear(64, 16, bias=False)
                self.b = torch.nn.Linear(64, 16, bias=False)

            def forward(self, x):
                return (
                    torch.relu_(self.large(x)).view(-1),
                    torch.sin(self.a(x)),
                    torch.cos(self.b(x)),
                )

        counters.clear()
        module = M().eval()
        x = torch.randn(32, 64)
        with torch.no_grad():
            expected = module(x)
            actual = torch.compile(module, fullgraph=True)(x)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0].stride(), expected[0].stride())
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)

    @requires_gpu()
    def test_as_strided_storage_offset_after_mm_fusion(self):
        """
        Post-grad batch linear fusion rewrites parallel mm nodes into a
        batched bmm followed by select views. The select outputs preserve the
        original row stride, but they inherit a non-zero storage offset.
        Downstream as_strided must inherit that offset instead of resetting to
        the base storage offset.
        """
        import copy

        from torch._dynamo.backends.common import aot_autograd
        from torch._inductor.compile_fx import compile_fx_inner
        from torch._inductor.decomposition import select_decomp_table
        from torch._inductor.fx_passes.group_batch_fusion import (
            graph_search_options,
            PostGradBatchLinearFusion,
        )
        from torch._inductor.pattern_matcher import stable_topological_sort

        fused_counts = []

        def fusing_compiler(gm, example_inputs):
            opts = graph_search_options.copy()
            opts["min_fuse_set_size"] = 3
            rule = PostGradBatchLinearFusion(graph_search_options=opts)
            mm_nodes = [n for n in gm.graph.nodes if rule.match(n) is not None]
            fused_counts.append(len(mm_nodes))
            if len(mm_nodes) >= 3:
                rule.fuse(gm.graph, mm_nodes[:3])
                stable_topological_sort(gm.graph)
                gm.graph.lint()
                gm.recompile()
            return compile_fx_inner(gm, example_inputs)

        fusing_backend = aot_autograd(
            fw_compiler=fusing_compiler,
            decompositions=select_decomp_table(),
        )

        class QKVModel(torch.nn.Module):
            def __init__(self, hidden_size=64, num_heads=4):
                super().__init__()
                self.hidden_size = hidden_size
                self.num_heads = num_heads
                self.head_dim = hidden_size // num_heads
                self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
                self.k_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
                self.v_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
                self.scale = self.head_dim**0.5

            def forward(self, x):
                # Reduced-size version of the issue author's QKV repro.
                x = x.permute(1, 0, 2)
                q = self.q_proj(x)
                k = self.k_proj(x)
                v = self.v_proj(x)
                seq_len, batch_size, _ = q.shape

                q = q / self.scale
                q = q.view(seq_len, batch_size, self.num_heads, self.head_dim)
                q = q.permute(2, 1, 0, 3)
                q = q.reshape(self.num_heads, batch_size * seq_len, self.head_dim)
                q = q.as_strided(
                    (self.num_heads, batch_size * seq_len, self.head_dim),
                    (self.head_dim, self.num_heads * self.head_dim, 1),
                )

                k = k.view(seq_len, batch_size, self.num_heads, self.head_dim)
                k = k.permute(2, 1, 0, 3)
                k = k.reshape(self.num_heads, batch_size * seq_len, self.head_dim)
                k = k.as_strided(
                    (self.num_heads, batch_size * seq_len, self.head_dim),
                    (self.head_dim, self.num_heads * self.head_dim, 1),
                )
                k = k.permute(0, 2, 1)

                v = v.view(seq_len, batch_size, self.num_heads, self.head_dim)
                v = v.permute(2, 1, 0, 3)
                v = v.reshape(self.num_heads, batch_size * seq_len, self.head_dim)
                v = v.as_strided(
                    (self.num_heads, batch_size * seq_len, self.head_dim),
                    (self.head_dim, self.num_heads * self.head_dim, 1),
                )
                v = v.permute(0, 2, 1)

                return torch.bmm(q, k), k, v

        torch.manual_seed(42)
        model = QKVModel().to(GPU_TYPE).eval()
        x = torch.randn(1, 8, 64, device=GPU_TYPE)

        torch._dynamo.reset()
        with torch.no_grad():
            ref = model(x)

        torch._dynamo.reset()
        compiled = torch.compile(copy.deepcopy(model), backend=fusing_backend)
        with torch.no_grad():
            res = compiled(x)

        self.assertEqual(fused_counts, [3])
        for ref_t, res_t in zip(ref, res):
            self.assertEqual(ref_t, res_t, rtol=1e-3, atol=1e-3)

    @requires_gpu()
    @torch._inductor.config.patch(
        post_grad_fusion_options={"batch_linear_lhs": {}},
    )
    def test_batch_linear_lhs_fusion_nn_linear_inlined(self):
        # Same shape pattern as test_batch_linear_lhs_fusion, but the linears
        # are produced through nn.Linear modules. Dynamo inlines those to
        # torch._C._nn.linear, which the upstream matcher used to miss.
        class M(torch.nn.Module):
            def __init__(self, z, n, has_bias):
                super().__init__()
                self.linears = torch.nn.ModuleList(
                    [torch.nn.Linear(z, z - i % 5, bias=has_bias) for i in range(n)]
                )

            def forward(self, x):
                x = x + 1.2
                outs = [lin(x) for lin in self.linears]
                return torch.sigmoid(torch.cat(outs, dim=1))

        z, n = 10, 10
        for has_bias in [True, False]:
            counters.clear()
            module = M(z, n, has_bias).to(GPU_TYPE)
            ref_module = copy.deepcopy(module)
            input = [torch.randn(20, z, device=GPU_TYPE)]
            traced = torch.compile(module)
            ref = ref_module(*input)
            res = traced(*input)
            self.compare_pred(ref_module, traced, input)
            self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
            ref.sum().backward()
            res.sum().backward()
            self.compare_parameters(ref_module, traced)
            # Fused FP32 gradients differ by up to 4.8e-7 locally.
            self.compare_gradients(ref_module, traced, rtol=1e-5, atol=1e-5)
            counters.clear()

    @requires_gpu()
    @torch._inductor.config.patch(
        pre_grad_fusion_options={"batch_linear": {}},
        post_grad_fusion_options={},
    )
    def test_batch_linear_pre_grad_fusion(self):
        for has_bias in [True, False]:
            counters.clear()
            module = MyModule5(GPU_TYPE, has_bias)
            ref_module = copy.deepcopy(module)
            input = [torch.randn(50, 500, device=GPU_TYPE)]
            traced = torch.compile(module)
            ref = ref_module(*input)
            res = traced(*input)
            self.compare_pred(ref_module, traced, input)
            self.assertEqual(counters["inductor"]["batch_linear"], 1)
            ref.sum().backward()
            res.sum().backward()
            self.compare_parameters(ref_module, traced)
            # Independent fused/eager FP32 GEMM reductions differ by up to
            # 5e-5 on ROCm and 5.7e-6 on CPU; gradients reach ~2e1, and a
            # dropped projection would differ by O(1).
            self.compare_gradients(ref_module, traced, rtol=1e-4, atol=1e-4)
            counters.clear()

    @requires_gpu()
    @torch._inductor.config.patch(
        pre_grad_fusion_options={
            "batch_relu": {},
            "batch_sigmoid": {},
        },
        post_grad_fusion_options={
            "batch_aten_add": {},
            "batch_aten_mul": {},
            "batch_aten_sub": {},
            "batch_aten_div": {},
        },
    )
    def test_pointwise_op_fusion(self):
        counters.clear()
        module = _TestPointwiseOps(GPU_TYPE)
        ref_input = torch.randn(50, 1000, requires_grad=True, device=GPU_TYPE)
        res_input = ref_input.detach().clone().requires_grad_(True)
        traced = torch.compile(module)
        ref = module(ref_input)
        res = traced(res_input)
        self.assertEqual(ref, res)
        self.assertEqual(counters["inductor"]["batch_relu"], 1)
        self.assertEqual(counters["inductor"]["batch_sigmoid"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_add"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_mul"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_sub"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_div"], 1)
        ref.sum().backward()
        res.sum().backward()
        # Fused FP32 pointwise gradients differ by up to 1.2e-7 locally.
        self.assertEqual(ref_input.grad, res_input.grad, rtol=1e-5, atol=1e-5)
        counters.clear()

    @requires_gpu()
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "batch_aten_add": {},
            "batch_aten_sub": {},
        },
    )
    def test_pointwise_math_ops_with_alpha_fusion(self):
        counters.clear()
        module = _TestPointwiseOpsWithAlpha(GPU_TYPE)
        input_ref = [torch.randn(50, 1000, requires_grad=True, device=GPU_TYPE)]
        input_res = [input_ref[0].detach().clone().requires_grad_(True)]
        traced = torch.compile(module)
        ref = module(*input_ref)
        res = traced(*input_res)
        self.assertEqual(ref, res, rtol=1e-5, atol=1e-5)
        self.assertEqual(counters["inductor"]["batch_aten_add"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_sub"], 1)
        ref.sum().backward()
        res.sum().backward()
        self.assertEqual(input_ref[0].grad, input_res[0].grad, rtol=1e-5, atol=1e-5)
        counters.clear()

    def test_batch_aten_sub_preserves_alpha(self):
        class Model(torch.nn.Module):
            def forward(self, *args):
                # Two fusion groups: five subs with alpha=2.0, five with
                # alpha=3.5.
                alphas = [2.0] * 5 + [3.5] * 5
                return tuple(
                    torch.ops.aten.sub.Tensor(
                        args[2 * i], args[2 * i + 1], alpha=alphas[i]
                    )
                    for i in range(10)
                )

        inputs = [torch.randn(16, 16) for _ in range(20)]
        model = Model()
        with FakeTensorMode() as fake_mode:
            fake_inputs = [fake_mode.from_tensor(t) for t in inputs]
            gm = make_fx(model)(*fake_inputs)
            apply_group_batch_fusion(gm.graph, BatchSubPostGradFusion())

        fused_sub_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.sub.Tensor
        ]
        self.assertEqual(len(fused_sub_nodes), 2)
        alphas = {n.kwargs.get("alpha") for n in fused_sub_nodes}
        self.assertEqual(alphas, {2.0, 3.5})

        res = gm(*inputs)
        ref = model(*inputs)
        self.assertEqual(res, ref)

    def test_batch_aten_sub_normalizes_default_alpha(self):
        # The dispatcher elides kwargs equal to their schema defaults, so
        # sub(x, y) and sub(x, y, alpha=1) trace to identical nodes and
        # fuse into a single group: keying on node.kwargs loses no fusion
        # opportunity for default-valued kwargs.
        class Model(torch.nn.Module):
            def forward(self, *args):
                bare = [
                    torch.ops.aten.sub.Tensor(args[2 * i], args[2 * i + 1])
                    for i in range(5)
                ]
                explicit = [
                    torch.ops.aten.sub.Tensor(
                        args[10 + 2 * i], args[11 + 2 * i], alpha=1
                    )
                    for i in range(5)
                ]
                return tuple(bare + explicit)

        inputs = [torch.randn(16, 16) for _ in range(20)]
        model = Model()
        with FakeTensorMode() as fake_mode:
            fake_inputs = [fake_mode.from_tensor(t) for t in inputs]
            gm = make_fx(model)(*fake_inputs)
            apply_group_batch_fusion(gm.graph, BatchSubPostGradFusion())

        fused_sub_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.sub.Tensor
        ]
        self.assertEqual(len(fused_sub_nodes), 1)
        self.assertEqual(dict(fused_sub_nodes[0].kwargs), {})

        res = gm(*inputs)
        ref = model(*inputs)
        self.assertEqual(res, ref)

    @requires_gpu()
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "batch_aten_relu": {},
            "batch_aten_sigmoid": {},
            "batch_aten_tanh": {},
            "unbind_stack_aten_pass": {},
        },
    )
    def test_pointwise_op_fusion_post_grad(self):
        counters.clear()
        module = _TestPointwiseOpsPostGrad(GPU_TYPE)
        ref_input = torch.randn(50, 1000, requires_grad=True, device=GPU_TYPE)
        res_input = ref_input.detach().clone().requires_grad_(True)
        traced = torch.compile(module)
        ref = module(ref_input)
        res = traced(res_input)
        self.assertEqual(ref, res)
        self.assertEqual(counters["inductor"]["batch_aten_tanh"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_relu"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_sigmoid"], 1)
        self.assertEqual(counters["inductor"]["unbind_stack_aten_pass"], 2)
        ref.sum().backward()
        res.sum().backward()
        # Fused FP32 pointwise gradients differ by up to 6.0e-8 locally.
        self.assertEqual(ref_input.grad, res_input.grad, rtol=1e-5, atol=1e-5)
        counters.clear()

    @requires_gpu()
    @torch._dynamo.config.patch(canonicalize_output_graph_node_order=False)
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "batch_linear_post_grad": {
                "shape_broadcast_batch_linear": True,
                "fuse_nodes_with_same_users": True,
            },
            "batch_aten_mul": {"fuse_nodes_with_same_parent": False},
            "batch_aten_sigmoid": {"fuse_nodes_with_same_parent": True},
            "batch_aten_add": {"fuse_nodes_with_same_parent": True},
            "normalization_aten_pass": {},
            "unbind_stack_aten_pass": {},
        },
    )
    def test_gate_fusion_post_grad(self):
        counters.clear()
        size = 20
        module = _TestHighwaySelfGating(d_model=10, size=size, device=GPU_TYPE)
        ref_module = copy.deepcopy(module)
        input = [
            [
                torch.randn(10, 10, requires_grad=True, device=GPU_TYPE)
                for i in range(size)
            ]
        ]
        traced = torch.compile(module)
        ref = ref_module(*input)
        res = traced(*input)
        self.compare_pred(ref_module, traced, input)
        self.assertEqual(counters["inductor"]["batch_linear_post_grad"], 2)
        self.assertEqual(counters["inductor"]["batch_aten_sigmoid"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_mul"], 1)
        self.assertEqual(counters["inductor"]["batch_aten_add"], 2)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 1)
        self.assertEqual(counters["inductor"]["unbind_stack_aten_pass"], 5)
        ref.sum().backward()
        res.sum().backward()
        self.compare_parameters(ref_module, traced)
        # Fused FP32 reductions differ by up to 2.9e-6 locally.
        self.compare_gradients(ref_module, traced, rtol=1e-5, atol=1e-5)
        counters.clear()

    @requires_gpu()
    @torch._inductor.config.patch(
        pre_grad_fusion_options={
            "normalization_pass": {},
            "batch_detach": {},
            "batch_nan_to_num": {},
            "batch_clamp": {},
            "unbind_stack_pass": {},
            "unbind_stack_to_slices_pass": {},
        },
    )
    def test_math_op_fusion(self):
        counters.clear()
        module = _TestMathOps(GPU_TYPE)
        input = [
            torch.tensor(
                [float("nan"), float("inf"), -float("inf"), 3.14], device=GPU_TYPE
            )
        ]
        traced = torch.compile(module)
        ref = module(*input)
        res = traced(*input)
        self.compare_pred(module, traced, input)
        self.assertEqual(counters["inductor"]["normalization_pass"], 3)
        self.assertEqual(counters["inductor"]["batch_clamp"], 1)
        self.assertEqual(counters["inductor"]["batch_detach"], 1)
        self.assertEqual(counters["inductor"]["batch_nan_to_num"], 1)
        self.assertEqual(counters["inductor"]["unbind_stack_to_slices_pass"], 2)
        self.assertEqual(counters["inductor"]["unbind_stack_pass"], 2)
        self.assertTrue(torch.allclose(ref, res))
        counters.clear()

    @config.patch(
        is_predispatch=True,
        pre_grad_fusion_options={"batch_clamp": {}},
    )
    def test_math_op_fusion_predispatch_positional_args(self):
        counters.clear()

        def fn(x):
            return torch.stack(
                [torch.clamp(x + i, -1.0, 1.0) for i in range(5)]
                + [torch.clamp(x + i, 0.0, 2.0) for i in range(5, 10)]
            )

        x = torch.randn(8)
        self.assertEqual(fn(x), torch.compile(fn, fullgraph=True)(x))
        self.assertEqual(counters["inductor"]["batch_clamp"], 2)
        counters.clear()

    @config.patch(
        is_predispatch=True,
        pre_grad_fusion_options={"batch_clamp": {}},
    )
    def test_math_op_fusion_predispatch_keyword_input(self):
        counters.clear()

        def fn(x):
            return torch.stack(
                [torch.clamp(input=x, min=-1.0, max=1.0) for _ in range(5)]
            )

        x = torch.randn(8)
        self.assertEqual(fn(x), torch.compile(fn, fullgraph=True)(x))
        self.assertEqual(counters["inductor"]["batch_clamp"], 1)
        counters.clear()

    @config.patch(
        is_predispatch=True,
        pre_grad_fusion_options={"batch_clamp": {}},
    )
    def test_math_op_fusion_predispatch_normalizes_args(self):
        counters.clear()

        def fn(x):
            return torch.stack(
                [torch.clamp(x + i, -1.0) for i in range(3)]
                + [torch.clamp(input=x + i, min=-1.0, max=None) for i in range(3, 6)]
            )

        x = torch.randn(8)
        self.assertEqual(fn(x), torch.compile(fn, fullgraph=True)(x))
        self.assertEqual(counters["inductor"]["batch_clamp"], 1)
        counters.clear()

    @config.patch(
        is_predispatch=True,
        pre_grad_fusion_options={"batch_clamp": {}},
    )
    def test_math_op_fusion_predispatch_skips_tensor_bounds(self):
        counters.clear()

        def fn(x, bound):
            return torch.stack([torch.clamp(x + i, min=bound) for i in range(5)])

        x, bound = torch.randn(8), torch.randn(8)
        self.assertEqual(fn(x, bound), torch.compile(fn, fullgraph=True)(x, bound))
        self.assertEqual(counters["inductor"]["batch_clamp"], 0)
        counters.clear()

    @requires_gpu()
    @torch._inductor.config.patch(
        pre_grad_fusion_options={
            "normalization_pass": {},
            "batch_dropout": {},
        }
    )
    def test_batch_dropout_pre_grad_fusion(self):
        counters.clear()
        module = _TestDropout(GPU_TYPE)
        input = [torch.randn(10, 100, requires_grad=True, device=GPU_TYPE)]
        traced = torch.compile(module)
        module(*input)
        traced(*input)
        self.assertEqual(counters["inductor"]["normalization_pass"], 1)
        self.assertEqual(counters["inductor"]["batch_dropout"], 1)
        counters.clear()

    @requires_gpu()
    @torch._inductor.config.patch(
        pre_grad_fusion_options={
            "normalization_pass": {},
            "batch_dropout": {},
        }
    )
    def test_batch_dropout_pre_grad_fusion_mixed_args(self):
        counters.clear()
        module = _TestDropoutMixedArgs(GPU_TYPE)
        input = [torch.randn(10, 100, requires_grad=True, device=GPU_TYPE)]
        traced = torch.compile(module)
        module(*input)
        traced(*input)
        self.assertEqual(counters["inductor"]["normalization_pass"], 1)
        self.assertEqual(counters["inductor"]["batch_dropout"], 1)
        counters.clear()

    @config.patch(pre_grad_fusion_options={"batch_dropout": {}})
    def test_batch_dropout_pre_grad_fusion_skips_inplace(self):
        counters.clear()

        def fn(x):
            return [
                torch.nn.functional.dropout(s, p=0.05, training=True, inplace=True)
                for s in (x + 1).split([20, 20, 20, 20, 20], 1)
            ]

        torch.compile(fn)(torch.randn(10, 100))
        self.assertEqual(counters["inductor"]["batch_dropout"], 0)
        counters.clear()


class _TestBMMFusionModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.my_modules = torch.nn.ModuleList()
        for _ in range(10):
            self.my_modules.append(torch.nn.Linear(10, 10))

    def forward(self, inputs):
        output = None
        for linear, input in zip(self.my_modules, inputs):
            if output is None:
                output = linear(input)
            else:
                output += linear(input)
        return output


class _TestMixedDtypeBMMFusionModule(torch.nn.Module):
    """Same-shape linears split across two dtypes, as autocast-exempt layers produce."""

    def __init__(self) -> None:
        super().__init__()
        # Each dtype needs its own fusable group, so >= MIN_FUSE_SET_SIZE of each.
        self.fp32_modules = torch.nn.ModuleList(
            [torch.nn.Linear(10, 10) for _ in range(5)]
        )
        self.bf16_modules = torch.nn.ModuleList(
            [torch.nn.Linear(10, 10).to(torch.bfloat16) for _ in range(5)]
        )

    def forward(self, fp32_inputs, bf16_inputs):
        fp32_output = None
        for linear, input in zip(self.fp32_modules, fp32_inputs):
            fp32_output = (
                linear(input) if fp32_output is None else fp32_output + linear(input)
            )
        bf16_output = None
        for linear, input in zip(self.bf16_modules, bf16_inputs):
            bf16_output = (
                linear(input) if bf16_output is None else bf16_output + linear(input)
            )
        return fp32_output, bf16_output


@requires_gpu()
@torch._inductor.config.patch(
    post_grad_fusion_options={"batch_linear_post_grad": {"require_fbgemm": False}}
)
class TestPostGradBatchLinearFusion(TestCase):
    def test_batch_linear_post_grad_fusion_mixed_dtype(self):
        # Grouping only on shape would batch the fp32 and bf16 addmms together;
        # the stack lowers to aten.cat, which type-promotes instead of erroring,
        # and the promoted operand then fails a downstream mm/addmm.
        counters.clear()
        pt1_module = _TestMixedDtypeBMMFusionModule().to(GPU_TYPE)
        fp32_inputs = [torch.randn(10, 10, device=GPU_TYPE) for _ in range(5)]
        bf16_inputs = [
            torch.randn(10, 10, device=GPU_TYPE, dtype=torch.bfloat16) for _ in range(5)
        ]
        eager_fp32, eager_bf16 = pt1_module(fp32_inputs, bf16_inputs)
        pt2_module = torch.compile(pt1_module)
        compiled_fp32, compiled_bf16 = pt2_module(fp32_inputs, bf16_inputs)
        self.assertTrue(torch.allclose(eager_fp32, compiled_fp32))
        # bmm reassociates the sum, which bf16 cannot represent exactly.
        self.assertTrue(torch.allclose(eager_bf16, compiled_bf16, rtol=1e-2, atol=1e-2))
        # Each dtype still forms its own batch, so fusion is not merely disabled.
        self.assertEqual(counters["inductor"]["batch_linear_post_grad"], 2)

    def test_batch_linear_post_grad_fusion(self):
        pt1_module = _TestBMMFusionModule().to(GPU_TYPE)
        inputs = []
        for _ in range(10):
            inputs.append(torch.randn(10, 10).to(GPU_TYPE))
        eager_output = pt1_module(inputs)
        pt2_module = torch.compile(pt1_module)
        pt2_output = pt2_module(inputs)
        self.assertTrue(torch.allclose(eager_output, pt2_output))
        self.assertEqual(
            counters["inductor"]["batch_linear_post_grad"],
            2,
        )


class TestFindIndependentSubsetGreedy(TestCase):
    # Helper function to build a Graph from a data description.
    def build_graph(self, desc):
        # desc: {
        #   "n1": ["n2", "n3"],
        #   "n2": ["n3"],
        #   "n3": [],
        # }
        #
        g = torch.fx.Graph()
        lookup = {}
        desc = collections.deque((k, v) for k, v in desc.items())
        unsatisfied = 0
        while desc:
            unsatisfied += 1
            if unsatisfied > len(desc):
                raise AssertionError("cycle or bad input?")
            name, v = desc.popleft()
            args = tuple(lookup.get(n) for n in v)
            if None in args:
                desc.append((name, v))
                continue
            node = g.create_node("placeholder", "target", name=name, args=args)
            lookup[name] = node
            unsatisfied = 0
        return g, lookup

    def verify(self, tree, subnodes, min_fuse, max_fuse, expected):
        _, lookup = self.build_graph(tree)
        subnodes = [lookup[n] for n in subnodes]
        expected = [[lookup[n] for n in sub] for sub in expected]
        opts = {
            "min_fuse_set_size": min_fuse,
            "max_fuse_set_size": max_fuse,
        }
        result = list(
            torch._inductor.fx_passes.group_batch_fusion.find_independent_subset_greedy(
                subnodes, opts
            )
        )
        self.assertEqual(expected, result)

    def test_find_independent_subset_greedy(self):
        # First some randomly generated tests.
        self.verify({"n0": (), "n1": ()}, ["n0"], 0, 100, [["n0"]])
        self.verify(
            {"n0": (), "n1": (), "n2": ("n0",)}, ["n1", "n2"], 0, 100, [["n1", "n2"]]
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": ("n0",),
                "n3": (),
                "n4": ("n0", "n1", "n2"),
                "n5": ("n0", "n2", "n4"),
                "n6": ("n3",),
                "n7": ("n4", "n5", "n6", "n1", "n3"),
                "n8": ("n7", "n1", "n3", "n5", "n0"),
                "n9": ("n3", "n4", "n8", "n6", "n5", "n2", "n0", "n7"),
                "n10": ("n0",),
                "n11": ("n4", "n0", "n2", "n3", "n1", "n9"),
                "n12": ("n2", "n3", "n10", "n6", "n9"),
            },
            ["n10", "n5", "n3", "n4", "n9"],
            0,
            100,
            [["n10", "n5", "n3"], ["n4"], ["n9"]],
        )
        self.verify({"n0": (), "n1": (), "n2": ("n0",)}, ["n2"], 0, 100, [["n2"]])
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": (),
                "n4": ("n3", "n1", "n0"),
                "n5": ("n1", "n2", "n4", "n0"),
                "n6": ("n0", "n3", "n2"),
                "n7": ("n6", "n1", "n5", "n4", "n3", "n0"),
                "n8": ("n2", "n7", "n3"),
                "n9": ("n3", "n5", "n6", "n7", "n2", "n1"),
                "n10": ("n8", "n0", "n2", "n4", "n6", "n3"),
                "n11": ("n6", "n5", "n8", "n1", "n3", "n10", "n2"),
                "n12": ("n7", "n4"),
            },
            ["n7"],
            0,
            100,
            [["n7"]],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": ("n1", "n2"),
                "n4": ("n1",),
                "n5": (),
                "n6": ("n5",),
                "n7": ("n1", "n6", "n5", "n2", "n3", "n0"),
                "n8": ("n5", "n7", "n2", "n6"),
                "n9": ("n1",),
                "n10": ("n9",),
                "n11": ("n3", "n4", "n0", "n2"),
                "n12": ("n8", "n9", "n5", "n1"),
                "n13": ("n11", "n4", "n12", "n1", "n9", "n3", "n0"),
            },
            ["n9", "n2", "n8", "n10", "n5", "n6", "n13", "n7", "n3", "n0", "n4"],
            0,
            100,
            [
                ["n9", "n2", "n5", "n0", "n4"],
                ["n8", "n10"],
                ["n6", "n3"],
                ["n13"],
                ["n7"],
            ],
        )
        self.verify({"n0": ()}, ["n0"], 0, 100, [["n0"]])
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": (),
                "n4": ("n1", "n2"),
                "n5": ("n0", "n4", "n1"),
                "n6": ("n1", "n5"),
                "n7": (),
                "n8": ("n7", "n1", "n3", "n5", "n6"),
                "n9": ("n2", "n1", "n8", "n0", "n4", "n7", "n6", "n5"),
                "n10": ("n4", "n7", "n2", "n3", "n8"),
                "n11": (),
                "n12": ("n9", "n7", "n5", "n11", "n8"),
                "n13": (
                    "n5",
                    "n6",
                    "n12",
                    "n3",
                    "n9",
                    "n8",
                    "n4",
                    "n11",
                    "n2",
                    "n10",
                    "n1",
                ),
                "n14": ("n7", "n3", "n12", "n10", "n2", "n0", "n4", "n5"),
                "n15": ("n9", "n5", "n1", "n13", "n8", "n10", "n12", "n7", "n11", "n3"),
                "n16": (
                    "n2",
                    "n4",
                    "n15",
                    "n5",
                    "n0",
                    "n6",
                    "n3",
                    "n8",
                    "n14",
                    "n12",
                    "n9",
                    "n10",
                    "n7",
                    "n13",
                ),
            },
            ["n0", "n3", "n2", "n11", "n1", "n6", "n12", "n5", "n4", "n15", "n8"],
            0,
            100,
            [
                ["n0", "n3", "n2", "n11", "n1"],
                ["n6"],
                ["n12"],
                ["n5"],
                ["n4"],
                ["n15"],
                ["n8"],
            ],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": ("n2", "n1"),
                "n4": ("n2", "n3", "n1"),
                "n5": ("n3", "n1"),
                "n6": ("n1",),
                "n7": ("n5", "n4"),
                "n8": ("n6", "n2"),
            },
            ["n4", "n3", "n1", "n8", "n5", "n6", "n2"],
            0,
            100,
            [["n4", "n8", "n5"], ["n3", "n6"], ["n1", "n2"]],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": ("n1", "n0"),
                "n4": ("n0",),
                "n5": ("n1", "n4"),
                "n6": ("n2", "n1", "n4"),
                "n7": ("n0", "n3"),
                "n8": ("n5", "n0", "n6", "n1", "n4", "n2", "n3"),
                "n9": ("n1", "n4", "n8", "n7", "n5"),
                "n10": ("n9", "n8", "n0", "n2", "n7", "n1", "n3", "n5"),
                "n11": ("n9", "n2", "n6", "n0", "n3"),
                "n12": ("n1", "n4", "n7", "n10", "n5", "n2", "n11", "n6"),
                "n13": ("n9", "n2", "n3", "n0", "n7", "n5", "n10", "n11"),
                "n14": (
                    "n8",
                    "n0",
                    "n3",
                    "n6",
                    "n10",
                    "n1",
                    "n5",
                    "n9",
                    "n12",
                    "n11",
                    "n4",
                ),
                "n15": (
                    "n3",
                    "n10",
                    "n0",
                    "n4",
                    "n9",
                    "n11",
                    "n2",
                    "n13",
                    "n12",
                    "n8",
                    "n5",
                    "n14",
                ),
                "n16": ("n6",),
                "n17": (
                    "n4",
                    "n3",
                    "n14",
                    "n8",
                    "n15",
                    "n16",
                    "n2",
                    "n5",
                    "n7",
                    "n12",
                    "n1",
                    "n0",
                    "n11",
                ),
            },
            ["n17", "n16", "n10", "n4", "n8", "n12", "n6", "n1"],
            0,
            100,
            [["n17"], ["n16", "n10"], ["n4", "n1"], ["n8"], ["n12"], ["n6"]],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": ("n0",),
                "n3": ("n0", "n1"),
                "n4": ("n0",),
                "n5": ("n0",),
                "n6": ("n5", "n3", "n0", "n2"),
                "n7": (),
                "n8": ("n2", "n5", "n3", "n1", "n7", "n6", "n0"),
                "n9": ("n4",),
                "n10": ("n4", "n5", "n1", "n2", "n0", "n6", "n8", "n9", "n7"),
                "n11": ("n3", "n0", "n9", "n10", "n5", "n1", "n2", "n7", "n4", "n6"),
                "n12": ("n9", "n5"),
            },
            ["n8", "n3", "n1", "n12", "n2", "n5", "n11", "n4", "n10", "n6", "n0"],
            0,
            100,
            [
                ["n8", "n12"],
                ["n3", "n2", "n5", "n4"],
                ["n1", "n0"],
                ["n11"],
                ["n10"],
                ["n6"],
            ],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": (),
                "n4": ("n2", "n3"),
                "n5": ("n1", "n3", "n2", "n4"),
                "n6": ("n5", "n4", "n1", "n3"),
                "n7": ("n5",),
                "n8": ("n5", "n4", "n1"),
                "n9": ("n2", "n3", "n1", "n5", "n7", "n0", "n8"),
                "n10": ("n5", "n3", "n1", "n7", "n8", "n9"),
                "n11": ("n1", "n4", "n2", "n0", "n8", "n9"),
                "n12": ("n4", "n3", "n9"),
                "n13": (
                    "n6",
                    "n10",
                    "n4",
                    "n8",
                    "n0",
                    "n11",
                    "n12",
                    "n7",
                    "n3",
                    "n2",
                    "n1",
                ),
                "n14": ("n4", "n13", "n2"),
                "n15": ("n11", "n7", "n6", "n10", "n14"),
                "n16": ("n15", "n3"),
                "n17": ("n10", "n2", "n7", "n0", "n5", "n6", "n9"),
                "n18": (
                    "n16",
                    "n8",
                    "n6",
                    "n9",
                    "n11",
                    "n12",
                    "n14",
                    "n5",
                    "n13",
                    "n4",
                    "n1",
                ),
            },
            [
                "n1",
                "n0",
                "n16",
                "n6",
                "n15",
                "n9",
                "n7",
                "n4",
                "n3",
                "n11",
                "n13",
                "n17",
                "n12",
                "n18",
            ],
            0,
            100,
            [
                ["n1", "n0", "n4"],
                ["n16", "n17"],
                ["n6", "n9"],
                ["n15"],
                ["n7"],
                ["n3"],
                ["n11", "n12"],
                ["n13"],
                ["n18"],
            ],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": ("n2",),
                "n4": ("n1",),
                "n5": (),
                "n6": ("n1", "n4"),
                "n7": ("n5", "n1"),
                "n8": ("n6",),
                "n9": ("n6", "n1", "n2", "n0"),
                "n10": ("n0", "n7"),
                "n11": ("n0", "n4", "n3", "n5"),
                "n12": ("n9", "n8", "n7", "n4", "n0"),
            },
            ["n8", "n9", "n11", "n2", "n4", "n0", "n7", "n5", "n1"],
            0,
            100,
            [["n8", "n9", "n11", "n7"], ["n2", "n4", "n0", "n5"], ["n1"]],
        )
        self.verify(
            {"n0": (), "n1": (), "n2": (), "n3": ("n0",), "n4": ("n3",)},
            ["n1", "n2", "n4"],
            0,
            100,
            [["n1", "n2", "n4"]],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": ("n1",),
                "n3": ("n2", "n1"),
                "n4": ("n3",),
                "n5": (),
                "n6": ("n1", "n5"),
                "n7": (),
                "n8": ("n4", "n5"),
                "n9": ("n0", "n3", "n6", "n4", "n5", "n8", "n7", "n1"),
                "n10": ("n3", "n0", "n6", "n9", "n7"),
                "n11": (),
                "n12": ("n1", "n8", "n3", "n6", "n7", "n0", "n10", "n5", "n9", "n11"),
                "n13": ("n9", "n11", "n4"),
                "n14": (),
                "n15": ("n6", "n12"),
                "n16": (
                    "n1",
                    "n7",
                    "n10",
                    "n3",
                    "n9",
                    "n0",
                    "n2",
                    "n5",
                    "n8",
                    "n13",
                    "n14",
                    "n15",
                    "n4",
                    "n6",
                ),
            },
            [
                "n11",
                "n16",
                "n5",
                "n12",
                "n7",
                "n2",
                "n0",
                "n6",
                "n3",
                "n9",
                "n8",
                "n15",
                "n14",
                "n4",
                "n13",
                "n1",
            ],
            0,
            100,
            [
                ["n11", "n5", "n7", "n2", "n0", "n14"],
                ["n16"],
                ["n12", "n13"],
                ["n6", "n3"],
                ["n9"],
                ["n8"],
                ["n15"],
                ["n4"],
                ["n1"],
            ],
        )
        self.verify({"n0": (), "n1": ()}, ["n1"], 0, 100, [["n1"]])
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": ("n1",),
                "n3": (),
                "n4": ("n0", "n2", "n3"),
                "n5": ("n2", "n3"),
                "n6": ("n3",),
            },
            ["n6", "n2", "n3", "n1"],
            0,
            100,
            [["n6", "n2"], ["n3", "n1"]],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": ("n2",),
                "n4": ("n0",),
                "n5": ("n1", "n2"),
                "n6": ("n2", "n3", "n1", "n0", "n5"),
                "n7": ("n6", "n2", "n0", "n4", "n5", "n1"),
                "n8": ("n4",),
                "n9": ("n4", "n6", "n7", "n1", "n2"),
            },
            ["n8", "n6", "n2", "n4", "n7", "n5", "n3", "n9"],
            0,
            100,
            [["n8", "n6"], ["n2", "n4"], ["n7"], ["n5", "n3"], ["n9"]],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": ("n1", "n2"),
                "n4": ("n0",),
                "n5": ("n2", "n3", "n0", "n1"),
                "n6": ("n4", "n1"),
                "n7": ("n5",),
                "n8": ("n7", "n1", "n5", "n6", "n3", "n4", "n0"),
                "n9": ("n2", "n8"),
            },
            ["n1", "n7", "n4", "n2", "n0", "n8", "n3", "n5"],
            0,
            100,
            [["n1", "n4", "n2"], ["n7"], ["n0", "n3"], ["n8"], ["n5"]],
        )
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": ("n0",),
                "n3": ("n1",),
                "n4": ("n2", "n1"),
                "n5": (),
                "n6": ("n0",),
                "n7": ("n6", "n3", "n2", "n1", "n0"),
                "n8": ("n0", "n2"),
                "n9": ("n6", "n5", "n8", "n4", "n0"),
                "n10": ("n1", "n7", "n5", "n8", "n6", "n2", "n4", "n9"),
            },
            ["n0"],
            0,
            100,
            [["n0"]],
        )

        # trivial test of min_fuse
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": ("n1", "n2"),
                "n4": ("n1",),
                "n5": (),
                "n6": ("n5",),
                "n7": ("n1", "n6", "n5", "n2", "n3", "n0"),
                "n8": ("n5", "n7", "n2", "n6"),
                "n9": ("n1",),
                "n10": ("n9",),
                "n11": ("n3", "n4", "n0", "n2"),
                "n12": ("n8", "n9", "n5", "n1"),
                "n13": ("n11", "n4", "n12", "n1", "n9", "n3", "n0"),
            },
            ["n9", "n2", "n8", "n10", "n5", "n6", "n13", "n7", "n3", "n0", "n4"],
            2,
            10,
            [["n9", "n2", "n5", "n0", "n4"], ["n8", "n10"], ["n6", "n3"]],
        )

        # trivial test of max_fuse
        self.verify(
            {
                "n0": (),
                "n1": (),
                "n2": (),
                "n3": ("n1", "n2"),
                "n4": ("n1",),
                "n5": (),
                "n6": ("n5",),
                "n7": ("n1", "n6", "n5", "n2", "n3", "n0"),
                "n8": ("n5", "n7", "n2", "n6"),
                "n9": ("n1",),
                "n10": ("n9",),
                "n11": ("n3", "n4", "n0", "n2"),
                "n12": ("n8", "n9", "n5", "n1"),
                "n13": ("n11", "n4", "n12", "n1", "n9", "n3", "n0"),
            },
            ["n9", "n2", "n8", "n10", "n5", "n6", "n13", "n7", "n3", "n0", "n4"],
            0,
            3,
            [
                ["n9", "n2", "n5"],
                ["n8", "n10", "n4"],
                ["n6", "n3", "n0"],
                ["n13"],
                ["n7"],
            ],
        )

    def test_find_independent_subset_greedy_fuse(self):
        # ensure that fusing the sets during iteration results in the correct
        # iteration results. In the example graph after we merge n2 and n3,
        # n4 is no longer independent from n1.
        g, lookup = self.build_graph(
            {
                "n0": (),
                "n1": (),
                "n2": ("n0",),
                "n3": ("n1",),
                "n4": ("n2",),
                "n5": (),
            }
        )
        opts = {
            "min_fuse_set_size": 0,
            "max_fuse_set_size": 100,
        }
        subnodes = ["n2", "n3", "n4", "n0", "n1", "n5"]
        subnodes = [lookup[n] for n in subnodes]
        i = torch._inductor.fx_passes.group_batch_fusion.find_independent_subset_greedy(
            subnodes, opts
        )
        self.assertEqual(next(i), [lookup[n] for n in ["n2", "n3", "n5"]])

        # fuse n2 and n3 which makes n4 now dependent on n1.
        args = tuple(lookup[n] for n in ["n0", "n1"])
        fused = g.create_node("placeholder", "target", name="n2+n3", args=args)
        lookup["n2"].replace_all_uses_with(fused)
        g.erase_node(lookup["n2"])
        lookup["n3"].replace_all_uses_with(fused)
        g.erase_node(lookup["n3"])

        self.assertEqual(next(i), [lookup[n] for n in ["n4"]])
        self.assertEqual(next(i), [lookup[n] for n in ["n0", "n1"]])
        self.assertRaises(StopIteration, lambda: next(i))


class CatLinearMod(torch.nn.Module):
    # linear(cat(parts, dim=cat_dim)). cat_dim=-1 is the matchable shape.
    def __init__(self, widths, out_features, has_bias=True, cat_dim=-1, device="cpu"):
        super().__init__()
        self.cat_dim = cat_dim
        # when the cat is not on the last dim the feature width is unchanged,
        # so the linear contracts a single part's width
        in_features = sum(widths) if cat_dim == -1 else widths[0]
        self.lin = torch.nn.Linear(in_features, out_features, bias=has_bias).to(device)

    def forward(self, parts):
        x = torch.cat(parts, dim=self.cat_dim)
        return self.lin(x)


class CatLinearTwoUserMod(torch.nn.Module):
    # the cat feeds the linear *and* a second consumer, so it can't be erased.
    def __init__(self, widths, out_features, device="cpu"):
        super().__init__()
        self.lin = torch.nn.Linear(sum(widths), out_features).to(device)

    def forward(self, parts):
        x = torch.cat(parts, dim=-1)
        return self.lin(x), x.sum()


@torch._inductor.config.patch(
    pre_grad_fusion_options={"cat_linear": {}},
    post_grad_fusion_options={},
)
class TestCatLinearFusion(TestCase):
    def _fires(self, module, parts, traffic_floor=0):
        # unit-test tensors never reach the real 512 MiB floor, so unless a test
        # is exercising the floor, drop it to 0 and let the shape gates decide.
        from unittest import mock

        from torch._inductor.fx_passes import group_batch_fusion as gbf

        counters.clear()
        torch._dynamo.reset()
        with mock.patch.object(
            gbf, "CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES", traffic_floor
        ):
            torch.compile(module)(parts)
        n = counters["inductor"]["cat_linear"]
        counters.clear()
        return n

    def _fuse_and_get_graph(self, module, parts):
        # run the pre-grad pass on the dynamo graph and hand the rewritten
        # GraphModule back so we can check the cat is really gone, not just that
        # the counter bumped (the counter increments inside fuse, before DCE).
        from unittest import mock

        from torch._inductor.fx_passes import group_batch_fusion as gbf
        from torch._inductor.fx_passes.group_batch_fusion import (
            group_batch_fusion_passes,
        )

        captured = {}

        def backend(gm, example_inputs):
            group_batch_fusion_passes(gm.graph, pre_grad=True)
            # the rewrite drops the linear's only use of the cat; DCE is what
            # actually deletes the now-dead cat, same as the real pre-grad path.
            gm.graph.eliminate_dead_code()
            gm.graph.lint()
            gm.recompile()
            captured["gm"] = gm
            return gm.forward

        counters.clear()
        torch._dynamo.reset()
        with mock.patch.object(gbf, "CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES", 0):
            torch.compile(module, backend=backend)(parts)
        return captured["gm"]

    def _node_counts(self, gm):
        cats = linears = adds = 0
        for n in gm.graph.nodes:
            if n.op != "call_function":
                continue
            if n.target is torch.cat:
                cats += 1
            elif n.target in (torch.nn.functional.linear, torch._C._nn.linear):
                linears += 1
            elif n.target is operator.add:
                adds += 1
        return cats, linears, adds

    def test_cat_linear_removes_cat_two_part(self):
        m = CatLinearMod([16, 16], 32)
        parts = [torch.randn(4, 16), torch.randn(4, 16)]
        gm = self._fuse_and_get_graph(m, parts)
        self.assertEqual(counters["inductor"]["cat_linear"], 1)
        cats, linears, adds = self._node_counts(gm)
        self.assertEqual(cats, 0)
        self.assertEqual(linears, 2)
        self.assertEqual(adds, 1)
        counters.clear()

    def test_cat_linear_removes_cat_three_part(self):
        m = CatLinearMod([16, 16, 16], 32)
        parts = [torch.randn(4, 16) for _ in range(3)]
        gm = self._fuse_and_get_graph(m, parts)
        self.assertEqual(counters["inductor"]["cat_linear"], 1)
        cats, linears, adds = self._node_counts(gm)
        self.assertEqual(cats, 0)
        self.assertEqual(linears, 3)
        self.assertEqual(adds, 2)
        counters.clear()

    def test_cat_linear_keeps_cat_when_rejected(self):
        # a rejected case (too many parts) must leave the cat untouched
        m = CatLinearMod([16, 16, 16, 16], 32)
        parts = [torch.randn(4, 16) for _ in range(4)]
        gm = self._fuse_and_get_graph(m, parts)
        self.assertEqual(counters["inductor"]["cat_linear"], 0)
        cats, _, _ = self._node_counts(gm)
        self.assertEqual(cats, 1)
        counters.clear()

    def test_cat_linear_two_part(self):
        m = CatLinearMod([16, 16], 32)
        parts = [torch.randn(4, 16), torch.randn(4, 16)]
        self.assertEqual(self._fires(m, parts), 1)

    def test_cat_linear_three_part(self):
        m = CatLinearMod([16, 16, 16], 32)
        parts = [torch.randn(4, 16) for _ in range(3)]
        self.assertEqual(self._fires(m, parts), 1)

    def test_cat_linear_rejects_non_last_dim(self):
        m = CatLinearMod([16, 16], 16, cat_dim=0)
        parts = [torch.randn(4, 16), torch.randn(4, 16)]
        self.assertEqual(self._fires(m, parts), 0)

    def test_cat_linear_rejects_too_many_parts(self):
        m = CatLinearMod([16, 16, 16, 16], 32)
        parts = [torch.randn(4, 16) for _ in range(4)]
        self.assertEqual(self._fires(m, parts), 0)

    def test_cat_linear_rejects_wide_output(self):
        # N=128 is past the N<=96 ceiling; a wide output is compute-bound.
        m = CatLinearMod([64, 64], 128)
        parts = [torch.randn(4, 64), torch.randn(4, 64)]
        self.assertEqual(self._fires(m, parts), 0)

    def test_cat_linear_rejects_small_traffic(self):
        # all shape gates pass; at the real 512 MiB floor this concat is too small.
        from torch._inductor.fx_passes import group_batch_fusion as gbf

        m = CatLinearMod([16, 16], 32)
        parts = [torch.randn(4, 16), torch.randn(4, 16)]
        self.assertEqual(
            self._fires(m, parts, traffic_floor=gbf.CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES),
            0,
        )

    def test_cat_linear_rejects_thin_piece(self):
        m = CatLinearMod([4, 16], 32)
        parts = [torch.randn(4, 4), torch.randn(4, 16)]
        self.assertEqual(self._fires(m, parts), 0)

    def test_cat_linear_rejects_multi_user_cat(self):
        m = CatLinearTwoUserMod([16, 16], 32)
        parts = [torch.randn(4, 16), torch.randn(4, 16)]
        self.assertEqual(self._fires(m, parts), 0)

    @requires_gpu()
    def test_cat_linear_numerics(self):
        from unittest import mock

        from torch._inductor.fx_passes import group_batch_fusion as gbf

        for has_bias in [True, False]:
            counters.clear()
            torch._dynamo.reset()
            module = CatLinearMod(
                [176, 176], 64, has_bias=has_bias, device=GPU_TYPE
            ).to(torch.bfloat16)
            parts = [
                torch.randn(64, 176, device=GPU_TYPE, dtype=torch.bfloat16),
                torch.randn(64, 176, device=GPU_TYPE, dtype=torch.bfloat16),
            ]
            ref = module(parts)
            with mock.patch.object(gbf, "CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES", 0):
                res = torch.compile(module)(parts)
            self.assertEqual(counters["inductor"]["cat_linear"], 1)
            self.assertEqual(ref, res, rtol=1.6e-2, atol=1e-2)
            counters.clear()

    @requires_gpu()
    def test_cat_linear_numerics_backward(self):
        # forward is not enough: the rewrite has to keep the backward correct too.
        # grads reach the shared weight through the differentiable slices (one
        # slice per piece), and the bias grad flows only through out_0 since bias
        # rides on the first piece. Compare W.grad, bias.grad, and the per-part
        # input grads eager-vs-compiled at the same bf16 tol as the fwd test.
        from unittest import mock

        from torch._inductor.fx_passes import group_batch_fusion as gbf

        for has_bias in [True, False]:
            counters.clear()
            torch._dynamo.reset()
            module = CatLinearMod(
                [176, 176], 64, has_bias=has_bias, device=GPU_TYPE
            ).to(torch.bfloat16)
            base = [
                torch.randn(64, 176, device=GPU_TYPE, dtype=torch.bfloat16),
                torch.randn(64, 176, device=GPU_TYPE, dtype=torch.bfloat16),
            ]

            def run(compiled):
                module.zero_grad(set_to_none=True)
                parts = [p.detach().clone().requires_grad_(True) for p in base]
                fn = torch.compile(module) if compiled else module
                fn(parts).sum().backward()
                return (
                    module.lin.weight.grad.detach().clone(),
                    module.lin.bias.grad.detach().clone() if has_bias else None,
                    [p.grad.detach().clone() for p in parts],
                )

            w_ref, b_ref, in_ref = run(False)
            with mock.patch.object(gbf, "CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES", 0):
                w_res, b_res, in_res = run(True)

            self.assertEqual(counters["inductor"]["cat_linear"], 1)
            self.assertEqual(w_ref, w_res, rtol=1.6e-2, atol=1e-2)
            if has_bias:
                self.assertEqual(b_ref, b_res, rtol=1.6e-2, atol=1e-2)
            for gr, gs in zip(in_ref, in_res):
                self.assertEqual(gr, gs, rtol=1.6e-2, atol=1e-2)
            counters.clear()

    def test_cat_linear_numerics_cpu(self):
        from unittest import mock

        from torch._inductor.fx_passes import group_batch_fusion as gbf

        for has_bias in [True, False]:
            counters.clear()
            torch._dynamo.reset()
            module = CatLinearMod([24, 24], 32, has_bias=has_bias)
            parts = [torch.randn(8, 24), torch.randn(8, 24)]
            ref = module(parts)
            with mock.patch.object(gbf, "CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES", 0):
                res = torch.compile(module)(parts)
            self.assertEqual(counters["inductor"]["cat_linear"], 1)
            self.assertEqual(ref, res)
            counters.clear()

    def test_cat_linear_numerics_backward_cpu(self):
        # fp32 pin for the backward. forward alone can't catch a wrong weight
        # column offset or a misplaced bias, both only show up in the grads:
        # the shared weight grad comes through the differentiable slices (one
        # per piece) and the bias grad flows only through out_0 since the bias
        # rides the first piece. fp32 at the default (tight) tol so a subtle
        # slice/bias error can't hide under a loose bf16 tolerance.
        from unittest import mock

        from torch._inductor.fx_passes import group_batch_fusion as gbf

        for has_bias in [True, False]:
            counters.clear()
            torch._dynamo.reset()
            module = CatLinearMod([24, 24], 32, has_bias=has_bias)
            base = [torch.randn(8, 24), torch.randn(8, 24)]

            def run(compiled):
                module.zero_grad(set_to_none=True)
                parts = [p.detach().clone().requires_grad_(True) for p in base]
                fn = torch.compile(module) if compiled else module
                fn(parts).sum().backward()
                return (
                    module.lin.weight.grad.detach().clone(),
                    module.lin.bias.grad.detach().clone() if has_bias else None,
                    [p.grad.detach().clone() for p in parts],
                )

            w_ref, b_ref, in_ref = run(False)
            with mock.patch.object(gbf, "CAT_LINEAR_CAT_TRAFFIC_FLOOR_BYTES", 0):
                w_res, b_res, in_res = run(True)

            self.assertEqual(counters["inductor"]["cat_linear"], 1)
            self.assertEqual(w_ref, w_res)
            if has_bias:
                self.assertEqual(b_ref, b_res)
            for gr, gs in zip(in_ref, in_res):
                self.assertEqual(gr, gs)
            counters.clear()


@instantiate_parametrized_tests
class TestSiblingLinearBwdFusion(TestCase):
    @parametrize("device", ["cpu", GPU_TYPE] if HAS_GPU else ["cpu"])
    def test_sibling_linear_bwd_rhs_and_k_cat_fusion(self, device):
        """batch_linear_rhs (dW) + mm_add_k_cat (dX) fuse sibling linear backward
        without state-dict changes, respecting determinism and byte caps."""
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        T, D, N1, N2 = 128, 256, 64, 4

        x = torch.randn(T, D, device=device, dtype=dtype) * 0.1
        w1 = torch.randn(N1, D, device=device, dtype=dtype) * 0.1
        w2 = torch.randn(N2, D, device=device, dtype=dtype) * 0.1
        dy1 = torch.randn(T, N1, device=device, dtype=dtype) * 0.1
        dy2 = torch.randn(T, N2, device=device, dtype=dtype) * 0.1

        def mod(inp, p1, p2):
            return torch.nn.functional.linear(inp, p1), torch.nn.functional.linear(
                inp, p2
            )

        def run(fn):
            xp = x.detach().clone().requires_grad_(True)
            p1 = w1.detach().clone().requires_grad_(True)
            p2 = w2.detach().clone().requires_grad_(True)
            y1, y2 = fn(xp, p1, p2)
            torch.autograd.backward((y1, y2), (dy1, dy2))
            return y1.detach(), y2.detach(), xp.grad, p1.grad, p2.grad

        ref = run(mod)
        opts = {
            "batch_linear_lhs": {"min_fuse_set_size": 2, "devices": (device,)},
            "batch_linear_rhs": {"min_fuse_set_size": 2, "devices": (device,)},
            "mm_add_k_cat": {"devices": (device,)},
        }
        torch._dynamo.reset()
        counters.clear()
        with torch._inductor.config.patch(
            post_grad_fusion_options=opts, freezing=False
        ):
            out = run(torch.compile(mod, fullgraph=True))
        self.assertEqual(counters["inductor"]["batch_linear_lhs"], 1)
        self.assertEqual(counters["inductor"]["batch_linear_rhs"], 1)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 1)
        # Returned sibling weight grads must not alias each other.
        self.assertNotEqual(
            out[3].untyped_storage().data_ptr(), out[4].untyped_storage().data_ptr()
        )
        tol = {"atol": 2e-2, "rtol": 2e-2} if dtype == torch.bfloat16 else {}
        for expected, actual in zip(ref, out):
            self.assertEqual(actual, expected, **tol)

        # Both passes are deterministic graph rewrites, so both stay on under
        # DeterministicGuard(True) and reproduce bitwise across runs.
        torch._dynamo.reset()
        counters.clear()
        with (
            DeterministicGuard(True),
            torch._inductor.config.patch(post_grad_fusion_options=opts, freezing=False),
        ):
            compiled = torch.compile(mod, fullgraph=True)
            det_out1 = run(compiled)
            det_out2 = run(compiled)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 1)
        self.assertEqual(counters["inductor"]["batch_linear_rhs"], 1)
        for first, second in zip(det_out1, det_out2):
            self.assertEqual(first, second, atol=0, rtol=0)

        # batch_invariant=True disables both passes.
        torch._dynamo.reset()
        counters.clear()
        with torch._inductor.config.patch(
            post_grad_fusion_options=opts, freezing=False, batch_invariant=True
        ):
            run(torch.compile(mod, fullgraph=True))
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 0)
        self.assertEqual(counters["inductor"]["batch_linear_rhs"], 0)

        # Fuse-level byte cap declines oversized subsets cleanly.
        single_lhs_bytes = T * N1 * x.element_size()
        capped_opts = {
            "batch_linear_rhs": {
                "min_fuse_set_size": 2,
                "devices": (device,),
                "max_fuse_tensor_bytes_batch_linear_rhs": single_lhs_bytes + 1,
            },
            "mm_add_k_cat": {
                "devices": (device,),
                "max_fuse_tensor_bytes_mm_add_k_cat": single_lhs_bytes,
            },
        }
        torch._dynamo.reset()
        counters.clear()
        with torch._inductor.config.patch(
            post_grad_fusion_options=capped_opts, freezing=False
        ):
            run(torch.compile(mod, fullgraph=True))
        self.assertEqual(counters["inductor"]["batch_linear_rhs"], 0)
        self.assertEqual(counters["inductor"]["batch_linear_rhs_declined"], 1)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 0)
        self.assertEqual(counters["inductor"]["mm_add_k_cat_declined"], 1)

    def test_batch_linear_rhs_shared_x_add_handoff(self):
        """batch_linear_rhs fuses mm(A1, X) + mm(A2, X) unless mm_add_k_cat is on."""
        a1 = torch.randn(16, 8)
        a2 = torch.randn(16, 8)
        x = torch.randn(8, 32)

        def fn(u1, u2, w):
            return u1 @ w + u2 @ w

        expected = fn(a1, a2, x)

        rhs_only_opts = {
            "batch_linear_rhs": {"min_fuse_set_size": 2, "devices": ("cpu",)},
        }
        torch._dynamo.reset()
        counters.clear()
        with torch._inductor.config.patch(post_grad_fusion_options=rhs_only_opts):
            actual = torch.compile(fn, fullgraph=True)(a1, a2, x)
        self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["batch_linear_rhs"], 1)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 0)

        both_opts = {
            "batch_linear_rhs": {"min_fuse_set_size": 2, "devices": ("cpu",)},
            "mm_add_k_cat": {"devices": ("cpu",)},
        }
        torch._dynamo.reset()
        counters.clear()
        with torch._inductor.config.patch(post_grad_fusion_options=both_opts):
            actual_both = torch.compile(fn, fullgraph=True)(a1, a2, x)
        self.assertEqual(actual_both, expected)
        self.assertEqual(counters["inductor"]["batch_linear_rhs"], 0)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 1)

    def test_mm_add_k_cat_3term_cleanup_and_guards(self):
        """3-term chains leave zero dead mm nodes; duplicate terms, non-unit
        alpha/beta, and symbolic K are rejected; constructor does not mutate defaults."""
        orig_min = default_graph_search_options["min_fuse_set_size"]
        _ = MMAddKCatFusion()
        self.assertEqual(default_graph_search_options["min_fuse_set_size"], orig_min)

        # Direct FX 3-term addmm chain: exactly 1 aten.mm node must remain.
        g = torch.fx.Graph()
        a1, b1 = g.placeholder("a1"), g.placeholder("b1")
        a2, b2 = g.placeholder("a2"), g.placeholder("b2")
        a3, b3 = g.placeholder("a3"), g.placeholder("b3")
        for node, shp in (
            (a1, (16, 4)),
            (b1, (4, 32)),
            (a2, (16, 8)),
            (b2, (8, 32)),
            (a3, (16, 12)),
            (b3, (12, 32)),
        ):
            node.meta["val"] = torch.empty(shp)
        m1 = g.call_function(torch.ops.aten.mm.default, (a1, b1))
        m1.meta["val"] = torch.empty((16, 32))
        m2 = g.call_function(torch.ops.aten.addmm.default, (m1, a2, b2))
        m2.meta["val"] = torch.empty((16, 32))
        m3 = g.call_function(torch.ops.aten.addmm.default, (m2, a3, b3))
        m3.meta["val"] = torch.empty((16, 32))
        g.output(m3)
        gm = torch.fx.GraphModule({}, g)
        counters.clear()
        rule = MMAddKCatFusion(
            graph_search_options={
                **default_graph_search_options,
                "devices": ("cpu",),
            }
        )
        apply_group_batch_fusion(gm.graph, rule)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 1)
        mm_nodes = [
            node
            for node in gm.graph.nodes
            if node.target in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default)
        ]
        self.assertEqual(len(mm_nodes), 1)

        # Quantized weight conversion (int8 -> float32) must be rejected.
        gq = torch.fx.Graph()
        qa1, qb1_q = gq.placeholder("a1"), gq.placeholder("b1_q")
        qa2, qb2 = gq.placeholder("a2"), gq.placeholder("b2")
        qa1.meta["val"] = torch.empty((16, 4))
        qb1_q.meta["val"] = torch.empty((4, 32), dtype=torch.int8)
        qa2.meta["val"] = torch.empty((16, 8))
        qb2.meta["val"] = torch.empty((8, 32))
        qb1 = gq.call_function(
            torch.ops.prims.convert_element_type.default, (qb1_q, torch.float32)
        )
        qb1.meta["val"] = torch.empty((4, 32))
        qm1 = gq.call_function(torch.ops.aten.mm.default, (qa1, qb1))
        qm1.meta["val"] = torch.empty((16, 32))
        qm2 = gq.call_function(torch.ops.aten.addmm.default, (qm1, qa2, qb2))
        qm2.meta["val"] = torch.empty((16, 32))
        gq.output(qm2)
        gmq = torch.fx.GraphModule({}, gq)
        counters.clear()
        apply_group_batch_fusion(gmq.graph, rule)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 0)

        # Duplicate term add(m, m) and self-operand addmm(m, m, c) must be rejected.
        def dup_add(a, b):
            m = a @ b
            return m + m

        def self_addmm(a, b, c):
            m = a @ b
            return torch.addmm(m, m, c)

        def non_unit_addmm(a, b, c, d):
            return torch.addmm(a @ b, c, d, beta=2.0)

        a = torch.randn(16, 16)
        b = torch.randn(16, 16)
        c = torch.randn(16, 16)
        d = torch.randn(16, 16)
        opts = {"mm_add_k_cat": {"devices": ("cpu",)}}
        for fn, args in (
            (dup_add, (a, b)),
            (self_addmm, (a, b, c)),
            (non_unit_addmm, (a, b, c, d)),
        ):
            torch._dynamo.reset()
            counters.clear()
            with torch._inductor.config.patch(post_grad_fusion_options=opts):
                out = torch.compile(fn, fullgraph=True)(*args)
            self.assertEqual(out, fn(*args))
            self.assertEqual(counters["inductor"]["mm_add_k_cat"], 0)

        # Dynamic M fires; symbolic K safely bails.
        am = torch.randn(16, 8)
        bm = torch.randn(8, 32)
        cm = torch.randn(16, 4)
        dm = torch.randn(4, 32)
        torch._dynamo.mark_dynamic(am, 0)
        torch._dynamo.mark_dynamic(cm, 0)
        torch._dynamo.reset()
        counters.clear()
        with torch._inductor.config.patch(post_grad_fusion_options=opts):
            out_m = torch.compile(lambda x1, y1, x2, y2: x1 @ y1 + x2 @ y2)(
                am, bm, cm, dm
            )
        self.assertEqual(out_m, am @ bm + cm @ dm)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 1)

        ak = torch.randn(16, 8)
        bk = torch.randn(8, 32)
        ck = torch.randn(16, 8)
        dk = torch.randn(8, 32)
        torch._dynamo.mark_dynamic(ak, 1)
        torch._dynamo.mark_dynamic(bk, 0)
        torch._dynamo.reset()
        counters.clear()
        with torch._inductor.config.patch(post_grad_fusion_options=opts):
            out_k = torch.compile(lambda x1, y1, x2, y2: x1 @ y1 + x2 @ y2)(
                ak, bk, ck, dk
            )
        self.assertEqual(out_k, ak @ bk + ck @ dk)
        self.assertEqual(counters["inductor"]["mm_add_k_cat"], 0)

    def test_sibling_linear_fusions_keep_order_and_mutations(self):
        """Fused graphs stay topologically sorted, and no fusion moves a read of a
        tensor past an in-place write to it."""

        def rhs_user_between(a1, a2, x):
            m1 = torch.mm(a1, x)
            scaled = m1 * 2
            m2 = torch.mm(a2, x)
            return scaled, m2

        def lhs_user_between(x, w1, w2):
            m1 = torch.mm(x, w1)
            scaled = m1 * 2
            m2 = torch.mm(x, w2)
            return scaled, m2

        def rhs_write_between(a1, a2, x):
            m1 = torch.mm(a1, x)
            a1.zero_()
            m2 = torch.mm(a2, x)
            return m1 * 1, m2 * 1

        def lhs_write_between(x, w1, w2):
            m1 = torch.mm(x, w1)
            w1.zero_()
            m2 = torch.mm(x, w2)
            return m1 * 1, m2 * 1

        def k_cat_write_between(a1, b1, a2, b2):
            m1 = torch.mm(a1, b1)
            a1.zero_()
            m2 = torch.mm(a2, b2)
            return m1 + m2

        def rhs_inputs():
            return [torch.full((2, 4), 2.0), torch.ones(3, 4), torch.ones(4, 8)]

        def lhs_inputs():
            return [torch.ones(2, 4), torch.full((4, 3), 2.0), torch.ones(4, 5)]

        def k_cat_inputs():
            return [
                torch.full((1, 2), 2.0),
                torch.ones(2, 1),
                torch.full((1, 2), 4.0),
                torch.ones(2, 1),
            ]

        # (graph, rule, counter, expected fusions, inputs)
        cases = [
            (
                rhs_user_between,
                BatchLinearRHSFusion,
                "batch_linear_rhs",
                1,
                rhs_inputs,
            ),
            (
                lhs_user_between,
                BatchLinearLHSFusion,
                "batch_linear_lhs",
                1,
                lhs_inputs,
            ),
            (
                rhs_write_between,
                BatchLinearRHSFusion,
                "batch_linear_rhs",
                0,
                rhs_inputs,
            ),
            (
                lhs_write_between,
                BatchLinearLHSFusion,
                "batch_linear_lhs",
                0,
                lhs_inputs,
            ),
            (
                k_cat_write_between,
                MMAddKCatFusion,
                "mm_add_k_cat",
                0,
                k_cat_inputs,
            ),
        ]
        for fn, rule_cls, counter, expected_count, make_inputs in cases:
            with self.subTest(fn=fn.__name__):
                # make_fx keeps in-place ops, like a post-grad graph with a
                # mutation between the sibling matmuls.
                with FakeTensorMode():
                    gm = make_fx(fn)(*make_inputs())
                expected = gm(*make_inputs())

                counters.clear()
                rule = rule_cls(
                    graph_search_options={
                        **default_graph_search_options,
                        "min_fuse_set_size": 2,
                    }
                )
                apply_group_batch_fusion(gm.graph, rule)
                gm.graph.lint()
                self.assertEqual(counters["inductor"][counter], expected_count)
                self.assertEqual(gm(*make_inputs()), expected)


if __name__ == "__main__":
    run_tests()
