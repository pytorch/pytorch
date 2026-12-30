# Owner(s): ["module: inductor"]
import copy
import importlib
import itertools

import torch
import torch.nn.functional as F
from torch import nn
from torch._dynamo.utils import counters
from torch._functorch import config as functorch_config
from torch._inductor import config as inductor_config
from torch._inductor.test_case import TestCase
from torch.testing._internal.common_cuda import tf32_on_and_off
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipCPUIf,
    skipIf,
)
from torch.testing._internal.common_utils import HardwareClassification, parametrize
from torch.testing._internal.inductor_utils import HAS_CPU
from torch.utils._triton import has_triton


importlib.import_module("functorch")
importlib.import_module("filelock")


class ConvOp(nn.Module):
    expected_optimization_count = 1

    def __init__(
        self,
        conv_class,
        bn_class,
        use_bias,
        in_channels,
        out_channels,
        device,
        **kwargs,
    ):
        super().__init__()
        self.conv = conv_class(in_channels, out_channels, bias=use_bias, **kwargs).to(
            device
        )
        self.bn = bn_class(out_channels).to(device)

    def forward(self, x):
        x = self.conv(x)
        return self.bn(x)


class MultiUserConvOp(nn.Module):
    expected_optimization_count = 3

    def __init__(
        self,
        conv_class,
        bn_class,
        use_bias,
        in_channels,
        out_channels,
        device,
        **kwargs,
    ):
        super().__init__()
        self.conv1 = conv_class(in_channels, out_channels, bias=use_bias, **kwargs).to(
            device
        )
        self.bn1 = bn_class(out_channels).to(device)
        self.conv2 = conv_class(out_channels, out_channels, bias=use_bias, **kwargs).to(
            device
        )
        self.bn2 = bn_class(out_channels).to(device)
        self.conv3 = conv_class(out_channels, out_channels, bias=use_bias, **kwargs).to(
            device
        )
        self.bn3 = bn_class(out_channels).to(device)

    def forward(self, x):
        # this conv-bn pair can use efficient_conv_bn_eval
        x = self.bn1(self.conv1(input=x))
        # this conv-bn pair cannot use efficient_conv_bn_eval feature
        # just for the second forward of the `self.conv2`
        x = self.bn2(input=self.conv2(self.conv2(x)))
        # this conv-bn pair can use efficient_conv_bn_eval feature
        # just for the first forward of the `self.bn3`
        # test for multiple users of one computation node
        x = self.bn3(input=self.conv3(input=x))
        x = self.bn3(x) + x
        return x


class EfficientConvBNEvalTests(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @skipCPUIf(
        not HAS_CPU or torch.backends.mps.is_available(),
        "need cpu support for inductor in not MPS env",
    )
    @skipIf(
        not has_triton(), "need triton for cuda and xpu", device_type=("cuda", "xpu")
    )
    @tf32_on_and_off(0.003)
    @inductor_config.patch({"efficient_conv_bn_eval_fx_passes": True})
    def test_functional_batch_norm_defaults(self, device):
        class Model(torch.nn.Module):
            def forward(self, x, mean, var):
                return torch.nn.functional.batch_norm(x, mean, var)

        mod = Model().eval()
        x = torch.randn(1, 3, 4, 4)
        mean = torch.randn(3)
        var = torch.abs(torch.randn(3))

        mod.to(device)
        x = x.to(device)
        mean = mean.to(device)
        var = var.to(device)

        opt = torch.compile(mod, backend="inductor")
        opt(x, mean, var)

    @skipCPUIf(
        not HAS_CPU or torch.backends.mps.is_available(),
        "need cpu support for inductor in not MPS env",
    )
    @skipIf(
        not has_triton(), "need triton for cuda and xpu", device_type=("cuda", "xpu")
    )
    @tf32_on_and_off(0.003)
    @inductor_config.patch({"efficient_conv_bn_eval_fx_passes": True})
    def test_fx_graph_batch_norm_defaults(self, device):
        """Regression test for issue #169011.

        Tests that torch.compile handles FX graphs containing F.batch_norm
        with only 3 positional arguments (input, running_mean, running_var).
        The original bug was an AssertionError: assert len(bn_node.args) == 8.
        """
        from torch.fx import Graph, GraphModule

        graph = Graph()

        # Create input placeholders
        inp = graph.placeholder("input")
        mean = graph.placeholder("mean")
        var = graph.placeholder("var")

        # Create F.batch_norm call with only 3 args (the original bug case)
        z = graph.call_function(torch.nn.functional.batch_norm, args=(inp, mean, var))

        # Create output node
        graph.output(z)

        # Wrap in a GraphModule
        gm = GraphModule({}, graph)

        gm.to(device)
        gm_compiled = torch.compile(gm, backend="inductor")

        inp_tensor = torch.randn(4, 4, device=device)
        mean_tensor = torch.randn(4, device=device)
        var_tensor = torch.abs(torch.randn(4, device=device))  # Must be positive

        # This should not raise AssertionError
        out = gm_compiled(inp_tensor, mean_tensor, var_tensor)

        # Verify result matches eager evaluation
        expected = gm(inp_tensor, mean_tensor, var_tensor)
        self.assertEqual(out, expected)

    @skipCPUIf(
        not HAS_CPU or torch.backends.mps.is_available(),
        "need cpu support for inductor in not MPS env",
    )
    @skipIf(
        not has_triton(), "need triton for cuda and xpu", device_type=("cuda", "xpu")
    )
    @tf32_on_and_off(0.02)
    @inductor_config.patch(
        {"efficient_conv_bn_eval_fx_passes": True, "freezing": False}
    )
    @parametrize("dim", (1, 2, 3))
    def test_fx_graph_conv_padding(self, device, dim):
        import torch._inductor.fx_passes.efficient_conv_bn_eval
        from torch._inductor.fx_passes.pre_grad import efficient_conv_bn_eval_pass

        conv_op = getattr(torch.ops.aten, f"conv{dim}d").padding
        spatial = [3] * dim
        ones = [1] * dim

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 3, *spatial))
                self.bias = torch.nn.Parameter(torch.randn(4))
                self.register_buffer("running_mean", torch.randn(4))
                self.register_buffer("running_var", torch.rand(4) + 1.0)

            def forward(self, x):
                conv = conv_op(x, self.weight, self.bias, ones, "same", ones, 1)
                return torch.ops.aten.batch_norm.default(
                    conv,
                    None,
                    None,
                    self.running_mean,
                    self.running_var,
                    False,
                    0.1,
                    1e-5,
                    torch.backends.cudnn.enabled,
                )

        mod = Model().eval().to(device)
        x = torch.randn(2, 3, *([16] * dim), device=device)
        gm = torch.fx.symbolic_trace(mod)
        with torch.no_grad():
            expected = gm(x)

        efficient_conv_bn_eval_pass.apply(gm.graph)
        gm.graph.lint()
        gm.recompile()

        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertNotIn(conv_op, targets)
        self.assertNotIn(torch.ops.aten.batch_norm.default, targets)
        with torch.no_grad():
            self.assertEqual(gm(x), expected)

    @skipCPUIf(
        not HAS_CPU or torch.backends.mps.is_available(),
        "need cpu support for inductor in not MPS env",
    )
    @skipIf(
        not has_triton(), "need triton for cuda and xpu", device_type=("cuda", "xpu")
    )
    @tf32_on_and_off(0.003)
    @inductor_config.patch({"efficient_conv_bn_eval_fx_passes": True})
    @functorch_config.patch({"enable_autograd_cache": False})
    def test_basic(self, device):
        def test_conv_bn_eval(
            test_class, use_bias, module, sync_bn, decompose_nn_module
        ):
            from functorch import make_fx
            from torch._dispatch.python import enable_python_dispatcher

            kwargs = {"kernel_size": 3, "stride": 2} if module[0] != nn.Linear else {}
            mod_eager = test_class(
                module[0],
                module[1],
                use_bias,
                3,
                32,
                device,
                **kwargs,
            ).eval()
            # Copy module to test backward
            mod_optimized = copy.deepcopy(mod_eager)
            if sync_bn:
                mod_eager = nn.SyncBatchNorm.convert_sync_batchnorm(mod_eager).eval()
                mod_optimized = nn.SyncBatchNorm.convert_sync_batchnorm(
                    mod_optimized
                ).eval()
            torch._dynamo.reset()

            inps = [4, 3]
            # Conv shape goes from big to small, and ConvTranspose shape goes from small to big
            spatial_d = (
                4 if issubclass(module[0], nn.modules.conv._ConvTransposeNd) else 96
            )
            if module[0] is nn.Conv1d or module[0] is nn.ConvTranspose1d:
                inps += [spatial_d] * 1
            if module[0] is nn.Conv2d or module[0] is nn.ConvTranspose2d:
                inps += [spatial_d] * 2
            if module[0] is nn.Conv3d or module[0] is nn.ConvTranspose3d:
                inps += [spatial_d] * 3
            inp = torch.rand(inps).to(device)

            if decompose_nn_module:
                with enable_python_dispatcher():
                    mod_optimized = make_fx(mod_optimized, pre_dispatch=True)(inp)
            mod_optimized = torch.compile(mod_optimized)

            original_value = counters["inductor"]["efficient_conv_bn_eval"]

            optim_eager = torch.optim.SGD(mod_eager.parameters(), lr=1e-3)
            optim_optimized = torch.optim.SGD(mod_optimized.parameters(), lr=1e-3)

            optim_eager.zero_grad()
            optim_optimized.zero_grad()

            # test forward
            out_eager = mod_eager(inp)
            out_optimized = mod_optimized(inp)

            self.assertEqual(out_optimized, out_eager)

            out_eager.mean().backward()
            out_optimized.mean().backward()

            optim_eager.step()
            optim_optimized.step()
            # test forward (by testing forward again after one training iteration)
            inp_bw = torch.rand_like(inp)
            out_eager_bw = mod_eager(inp_bw)
            out_optimized_bw = mod_optimized(inp_bw)

            self.assertEqual(out_eager_bw, out_optimized_bw)
            current_value = counters["inductor"]["efficient_conv_bn_eval"]
            self.assertEqual(
                current_value - original_value, test_class.expected_optimization_count
            )

        conv_bias = [True, False]
        modules = [
            (nn.Linear, nn.BatchNorm1d),
            (nn.Conv1d, nn.BatchNorm1d),
            (nn.Conv2d, nn.BatchNorm2d),
            (nn.Conv3d, nn.BatchNorm3d),
            (nn.ConvTranspose1d, nn.BatchNorm1d),
            (nn.ConvTranspose2d, nn.BatchNorm2d),
            (nn.ConvTranspose3d, nn.BatchNorm3d),
        ]
        test_classes = [ConvOp, MultiUserConvOp]
        sync_bns = [False, True]
        decompose_nn_modules = [False, True]
        for (
            test_class,
            use_bias,
            module,
            sync_bn,
            decompose_nn_module,
        ) in itertools.product(
            test_classes,
            conv_bias,
            modules,
            sync_bns,
            decompose_nn_modules,
        ):
            test_conv_bn_eval(
                test_class, use_bias, module, sync_bn, decompose_nn_module
            )

    @tf32_on_and_off(0.003)
    @inductor_config.patch({"efficient_conv_bn_eval_fx_passes": True})
    def test_conv_bn_eval_kwarg_conv_args(self):
        """Regression test for gh-196165.

        F.conv2d may pass bias, stride and padding by keyword.  The
        conv-bn fusion used to read the conv node positionally, dropping
        the keyword arguments and silently computing with the defaults.
        """

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 3, 3, 3))
                self.bias = torch.nn.Parameter(torch.randn(4))
                self.register_buffer("running_mean", torch.randn(4))
                self.register_buffer("running_var", torch.rand(4) + 1.0)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                conv = F.conv2d(
                    x,
                    self.weight,
                    bias=self.bias,
                    stride=2,
                    padding=1,
                )
                return F.batch_norm(conv, self.running_mean, self.running_var)

        torch.manual_seed(1703)
        model = Model().eval().to(self.device)
        x = torch.randn(2, 3, 16, 16).to(self.device)
        with torch.no_grad():
            expected = model(x)
            compiled = torch.compile(model, backend="inductor")(x)

        self.assertEqual(compiled, expected)

    @tf32_on_and_off(0.003)
    @inductor_config.patch({"efficient_conv_bn_eval_fx_passes": True})
    def test_conv_bn_eval_kwarg_input_weight(self):
        """gh-196165: conv input and weight may themselves be passed by
        keyword, leaving no positional args to read."""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 3, 3, 3))
                self.register_buffer("running_mean", torch.randn(4))
                self.register_buffer("running_var", torch.rand(4) + 1.0)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                conv = torch.conv2d(input=x, weight=self.weight, stride=2, padding=1)
                return F.batch_norm(conv, self.running_mean, self.running_var)

        torch.manual_seed(1703)
        model = Model().eval().to(self.device)
        x = torch.randn(2, 3, 16, 16).to(self.device)
        with torch.no_grad():
            expected = model(x)
            compiled = torch.compile(model, backend="inductor")(x)

        self.assertEqual(compiled, expected)

    @tf32_on_and_off(0.003)
    @inductor_config.patch({"efficient_conv_bn_eval_fx_passes": True})
    def test_conv_transpose_bn_eval_kwarg_conv_args(self):
        """gh-196165: keyword conv args on the transposed-conv path."""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(3, 4, 3, 3))
                self.register_buffer("running_mean", torch.randn(4))
                self.register_buffer("running_var", torch.rand(4) + 1.0)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                conv = F.conv_transpose2d(
                    x,
                    self.weight,
                    stride=2,
                    padding=1,
                    output_padding=1,
                )
                return F.batch_norm(conv, self.running_mean, self.running_var)

        torch.manual_seed(1703)
        model = Model().eval().to(self.device)
        x = torch.randn(2, 3, 8, 8).to(self.device)
        with torch.no_grad():
            expected = model(x)
            compiled = torch.compile(model, backend="inductor")(x)

        self.assertEqual(compiled, expected)


instantiate_device_type_tests(
    EfficientConvBNEvalTests,
    globals(),
    allow_xpu=True,
)

if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_CPU or has_triton():
        run_tests(needs="filelock")
