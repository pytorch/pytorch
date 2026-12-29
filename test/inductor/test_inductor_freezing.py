# Owner(s): ["module: inductor"]
import contextlib
import copy
import functools
import importlib
import os
import re
import tempfile
import unittest
import weakref

import torch
from torch import nn
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.freezing_utils import is_frozen_param
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import (
    override_lowering,
    run_and_get_code,
    run_and_get_cpp_code,
    run_and_get_graph_lowering,
)
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import SM80OrLater, tf32_on_and_off
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_FBCODE,
    IS_MACOS,
    parametrize,
    TEST_WITH_ROCM,
    TEST_WITH_SLOW_GRADCHECK,
)


importlib.import_module("functorch")
importlib.import_module("filelock")

from torch.testing._internal.inductor_utils import HAS_CPU, HAS_TRITON


aten = torch.ops.aten
prims = torch.ops.prims


class TestCase(InductorTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stack = contextlib.ExitStack()
        cls._stack.enter_context(
            config.patch(
                {
                    "debug": True,
                    "cpp.min_chunk_size": 1,
                    "triton.autotune_pointwise": False,  # too slow
                    "implicit_fallbacks": False,
                    "freezing": True,
                    "freezing_discard_parameters": True,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        super().tearDownClass()

    def setUp(self):
        torch._dynamo.reset()
        super().setUp()

    def tearDown(self):
        super().tearDown()
        torch._dynamo.reset()


class ConvBN(torch.nn.Module):
    def __init__(self, in_channels, out_channels, bias=False, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv2d(in_channels, out_channels, bias=bias, **kwargs)
        self.bn = torch.nn.BatchNorm2d(out_channels, eps=0.001, dtype=torch.float)

    def forward(self, x):
        return self.bn(self.conv(x))


class ConvBNHardswish(torch.nn.Module):
    def __init__(self, in_channels, out_channels, bias=False, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv2d(in_channels, out_channels, bias=bias, **kwargs)
        self.bn = torch.nn.BatchNorm2d(out_channels, eps=0.001, dtype=torch.float)
        self.hardswish = nn.Hardswish(inplace=True)

    def forward(self, x):
        return self.hardswish(self.bn(self.conv(x)))


class ConvFunctionalBN(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        bias=False,
        kernel_size=3,
        stride=2,
        running_mean=None,
        running_var=None,
        weight=None,
        bn_bias=None,
    ):
        super().__init__()
        self.conv = torch.nn.Conv2d(
            in_channels, out_channels, bias=bias, kernel_size=kernel_size, stride=stride
        )
        self.running_mean = running_mean
        self.running_var = running_var
        self.weight = weight
        self.bias = bn_bias

    def forward(self, x):
        return torch.nn.functional.batch_norm(
            self.conv(x),
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            False,
            0.1,
            1e-5,
        )


class ConvMultiBN(torch.nn.Module):
    def __init__(self, in_channels, out_channels, bias=False, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv2d(in_channels, out_channels, bias=bias, **kwargs)
        self.bn = torch.nn.BatchNorm2d(out_channels, eps=0.001, dtype=torch.float)
        self.bn2 = torch.nn.BatchNorm2d(out_channels, eps=0.1, dtype=torch.float)

    def forward(self, x):
        tmp = self.bn(self.conv(x))
        tmp2 = self.bn2(self.conv(x))
        return tmp + tmp2


class ConvMultiFunctionalBN(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        bias=False,
        kernel_size=3,
        stride=2,
        running_mean=None,
        running_var=None,
        weight=None,
        bn_bias=None,
        running_mean2=None,
    ):
        super().__init__()
        self.conv = torch.nn.Conv2d(
            in_channels, out_channels, bias=bias, kernel_size=kernel_size, stride=stride
        )
        self.running_mean = running_mean
        self.running_var = running_var
        self.weight = weight
        self.bias = bn_bias
        self.running_mean2 = running_mean2

    def forward(self, x):
        tmp = torch.nn.functional.batch_norm(
            self.conv(x),
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            False,
            0.1,
            1e-5,
        )
        tmp2 = torch.nn.functional.batch_norm(
            self.conv(x),
            self.running_mean2,
            self.running_var,
            self.weight,
            self.bias,
            False,
            0.1,
            1e-5,
        )
        return tmp + tmp2


def _frozen_param_dtypes(code):
    return re.findall(r"_frozen_param\d+ = rand_strided\(.*?dtype=torch\.(\w+)\)", code)


class OptimizeForInferenceTemplate(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR
    _do_cuda_memory_leak_check = False
    _do_cuda_non_default_stream = False

    @classmethod
    def setUpClass(cls):
        if cls.device_type != "cpu" and not HAS_TRITON:
            raise unittest.SkipTest("requires triton")
        super().setUpClass()

    def test_mutation(self, device):
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mutated_param = torch.nn.Parameter(torch.zeros([10, 10]))

            def forward(self):
                self.mutated_param.add_(10)
                return self.mutated_param

        with torch.no_grad():
            mod = Mod().to(device)
            out_eager = mod()
            out_eager2 = mod()

            mod = Mod().to(device)

            @torch.compile
            def foo(mod):
                return mod()

            out_comp = foo(mod)
            out_comp2 = foo(mod)

            self.assertEqual(out_eager, out_comp)
            self.assertEqual(out_eager2, out_comp2)

    def test_aliased_param_return(self, device):
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.aliased_param = torch.nn.Parameter(torch.zeros([10, 10]))

            def forward(self):
                return self.aliased_param[1:], self.aliased_param

        mod = Mod().to(device).eval()

        @torch.compile()
        def foo(mod):
            return mod()

        with torch.no_grad():
            mod_eager = mod()
            self.assertEqual(foo(mod), mod_eager)

    def test_aliased_intermediate_output_folds_params(self, device):
        # https://github.com/pytorch/pytorch/issues/191449
        # base_idx on an alias_of_intermediate* output indexes user outputs,
        # not graph inputs. Treating it as an input index preserved whichever
        # parameter happened to share that number, silently disabling folding.
        from unittest.mock import patch as mock_patch

        from torch._inductor import freezing

        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(4, 4)

            def forward(self, x):
                base = self.lin(x)
                return base, base.view_as(base)

        mod = Mod().to(device).eval()
        inp = torch.randn(2, 4, device=device)
        preserved = []
        orig = freezing.replace_params_with_constants

        def spy(gm, flat_params, fw_metadata):
            out = orig(gm, flat_params, fw_metadata)
            preserved.append(list(out))
            return out

        with torch.no_grad():
            mod_eager = mod(inp)
            with mock_patch.object(freezing, "replace_params_with_constants", spy):
                self.assertEqual(torch.compile(mod)(inp), mod_eager)

        # Only the graph input survives; the Linear weight and bias are folded.
        self.assertTrue(preserved)
        self.assertEqual(preserved[0], [2])

    @torch._inductor.config.patch(
        {"cpp.enable_concat_linear": True, "shape_padding": False}
    )
    def test_mm_concat(self, device):
        class MM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

                self.t1 = torch.nn.Parameter(torch.rand(10, 10))
                self.t2 = torch.nn.Parameter(torch.rand(10, 10))
                self.t3 = torch.nn.Parameter(torch.rand(10, 10))

            def forward(self, x):
                return x @ self.t1, x @ self.t2, x @ self.t3

        class MM2(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

                self.t1 = torch.nn.Parameter(torch.rand(10, 10))
                self.t2 = torch.nn.Parameter(torch.rand(10, 10))

            def forward(self, x):
                return x @ self.t1, x @ self.t2

        class AddMM(MM):
            def __init__(self) -> None:
                super().__init__()

                self.b1 = torch.nn.Parameter(torch.rand([10]))
                self.b2 = torch.nn.Parameter(torch.rand([10]))
                self.b3 = torch.nn.Parameter(torch.rand([10]))

            def forward(self, x):
                return [
                    aten.addmm(b, x, p)
                    for b, p in [
                        (self.b1, self.t1),
                        (self.b2, self.t2),
                        (self.b3, self.t3),
                    ]
                ]

        for mod_fn in [
            lambda: MM().to(device),
            lambda: MM2().to(device),
            lambda: AddMM().to(device),
        ]:
            mod = mod_fn()
            inp = torch.rand([10, 10]).to(device)

            @torch.compile()
            def foo(mod, inp):
                return mod(inp)

            dev_type = torch.device(device).type
            kernel_invoke = "kernel_cpp_0" if dev_type == "cpu" else "triton.jit"
            mm_invoke = "mm("
            # https://github.com/pytorch/pytorch/blob/e754611d190b323e53c5d17db0dc39a96687513c/torch/_inductor/fx_passes/mkldnn_fusion.py#L1263
            mkldnn_weight_pack_init = (
                torch.backends.mkldnn.enabled and torch.backends.mkldnn.is_available()
            )
            if dev_type == "cpu" and mkldnn_weight_pack_init:
                if torch.ops.mkldnn._is_mkldnn_acl_supported():
                    # for aarch64 with acl supported, use mkldnn weight prepack
                    # https://github.com/pytorch/pytorch/blob/e754611d190b323e53c5d17db0dc39a96687513c/torch/_inductor/fx_passes/mkldnn_fusion.py#L1176-L1184
                    mm_invoke = "mkldnn._linear_pointwise.default("
                elif torch._C.has_mkl:
                    mm_invoke = "mkl_linear.default("

            with torch.no_grad():
                out_eager = mod(inp)
                out, code = run_and_get_code(foo, mod, inp)
                FileCheck().check_not(kernel_invoke).check_count(
                    mm_invoke, count=1, exactly=True
                ).run(code[0])
                self.assertEqual(out_eager, out)

            mod2 = mod_fn()
            mod2.t1 = torch.nn.Parameter(torch.rand([10, 15], device=device))
            mod2.t2 = torch.nn.Parameter(torch.rand([10, 20], device=device))

            if hasattr(mod2, "b1"):
                mod2.b1 = torch.nn.Parameter(torch.rand([15], device=device))
                mod2.b2 = torch.nn.Parameter(torch.rand([20], device=device))

            # fused: weights share same dim 0 (in_features), different dim 1 is OK
            with torch.no_grad():
                out_eager = mod2(inp)
                out, code = run_and_get_code(foo, mod2, inp)
                FileCheck().check_not(kernel_invoke).check_count(
                    mm_invoke, count=1, exactly=True
                ).run(code[0])
                self.assertEqual(out_eager, out)

    def test_rng_op(self, device):
        @torch.compile()
        def foo():
            return torch.rand([4, 4], device=device) + 1

        with torch.no_grad():
            o1 = foo()
            o2 = foo()
            self.assertNotEqual(o1, o2)

    def test_symint_not_folded(self, device):
        def fn(a):
            return a.cos(), torch.zeros(a.shape[0], a.shape[1])

        fn_opt = torch.compile(fn, backend="inductor", dynamic=True)
        inp = torch.randn(2, 4, 6).to(device)
        torch._dynamo.mark_dynamic(inp, 0)
        torch._dynamo.mark_dynamic(inp, 1)

        with torch.no_grad():
            self.assertEqual(fn(inp), fn_opt(inp))
            inp2 = torch.randn(3, 5, 6).to(device)
            torch._dynamo.mark_dynamic(inp2, 0)
            torch._dynamo.mark_dynamic(inp2, 1)
            self.assertEqual(fn(inp2), fn_opt(inp2))

    def test_unfolded_bn(self, device):
        x = torch.rand([3, 32, 15, 15]).to(device)

        mod = torch.nn.BatchNorm2d(32, eps=0.001).eval().to(device)

        @torch.compile()
        def foo(mod, x):
            return mod(x) + 10

        out_compiled_no_inference = foo(mod, x)

        # would error if not decomposed
        with torch.no_grad():
            out_compiled = foo(mod, x)

            self.assertEqual(out_compiled_no_inference, out_compiled)

    @config.patch({"cpp.enable_concat_linear": True, "force_disable_caches": True})
    def test_mm_concat_shared_weights_no_duplicated_constants(self, device):
        class MM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin1 = torch.nn.Linear(16, 16, bias=False)
                self.lin2 = torch.nn.Linear(16, 16, bias=False)

            def forward(self, *inps):
                return [lin(inp) for inp in inps for lin in (self.lin1, self.lin2)]

        def validate_compile_and_get_num_frozen_params(*inps):
            model = MM().to(device)
            expected = model(*inps)
            compiled = torch.compile(model)
            actual, (graph,) = run_and_get_graph_lowering(compiled, *inps)
            self.assertEqual(expected, actual)
            return sum(map(is_frozen_param, graph.constants.values()))

        inp1 = torch.rand(8, 16, device=device)
        inp2 = torch.rand(8, 16, device=device)

        with torch.no_grad():
            num_one_input = validate_compile_and_get_num_frozen_params(inp1)
            num_two_inputs = validate_compile_and_get_num_frozen_params(inp1, inp2)
            # An extra usage of the weights must not add any copies of them.
            self.assertEqual(num_one_input, num_two_inputs)

    @skipIf(lambda device: device == "cpu", "small-M mm is not decomposed on CPU")
    @torch._inductor.config.patch(coordinate_descent_tuning=True)
    def test_small_m_mm_keeps_frozen_weight_dtype(self, device):
        # With coordinate descent tuning, an M=1 mm decomposes into mul + sum
        # computed in fp32. Freezing must not store an fp32 copy of the bf16
        # weight, which doubles the bytes read per call.
        if torch.device(device).type == "cuda" and not SM80OrLater:
            raise unittest.SkipTest("requires bf16 support")
        mod = torch.nn.Linear(64, 128, bias=False).eval().to(device).to(torch.bfloat16)
        x = torch.randn(1, 64, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            out_eager = mod(x)
            out_compiled, code = run_and_get_code(torch.compile(mod), x)

        self.assertEqual(out_compiled, out_eager, atol=1e-2, rtol=1e-2)
        self.assertNotIn("extern_kernels.mm", code[0])
        dtypes = _frozen_param_dtypes(code[0])
        self.assertTrue(dtypes)
        self.assertNotIn("float32", dtypes)

    def test_widened_weight_feeding_mm_stays_folded(self, device):
        # When the consumer is a matmul, folding the upcast is worth it: the
        # frozen fp32 weight saves a cast kernel on every call.
        if torch.device(device).type == "cuda" and not SM80OrLater:
            raise unittest.SkipTest("requires bf16 support")
        mod = torch.nn.Linear(64, 128, bias=False).eval().to(device).to(torch.bfloat16)
        x = torch.randn(16, 64, device=device)

        def foo(mod, x):
            return x @ mod.weight.float().t()

        with torch.no_grad():
            out_eager = foo(mod, x)
            out_compiled, code = run_and_get_code(torch.compile(foo), mod, x)

        self.assertEqual(out_compiled, out_eager)
        self.assertIn("float32", _frozen_param_dtypes(code[0]))

    def test_expensive_widening_chain_stays_folded(self, device):
        # Only views and casts are cheap to recompute; non-cast pointwise
        # chains (e.g. -exp(a_log.float()) broadcast over the input) must stay
        # folded as an fp32 constant.
        if torch.device(device).type == "cuda" and not SM80OrLater:
            raise unittest.SkipTest("requires bf16 support")

        class Mod(torch.nn.Module):
            def __init__(self, device) -> None:
                super().__init__()
                self.register_buffer(
                    "a_log", torch.randn(16, device=device, dtype=torch.bfloat16)
                )

            def forward(self, delta):
                a = -torch.exp(self.a_log.float())
                return torch.exp(delta.unsqueeze(-1) * a)

        mod = Mod(device).eval()
        delta = torch.randn(4, 32, device=device)

        with torch.no_grad():
            out_eager = mod(delta)
            out_compiled, code = run_and_get_code(torch.compile(mod), delta)

        self.assertEqual(out_compiled, out_eager)
        self.assertEqual(_frozen_param_dtypes(code[0]), ["float32"])

    def test_complex_view_of_widened_buffer(self, device):
        if torch.device(device).type == "cuda" and not SM80OrLater:
            raise unittest.SkipTest("requires bf16 support")

        class RotaryEmbedding(torch.nn.Module):
            def __init__(self, device) -> None:
                super().__init__()
                self.register_buffer(
                    "freqs",
                    torch.randn(16, 32, 2, device=device, dtype=torch.bfloat16),
                )

            def forward(self, x):
                freqs = torch.view_as_complex(self.freqs.float())
                xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
                return torch.view_as_real(xc * freqs).flatten(-2).type_as(x)

        mod = RotaryEmbedding(device).eval()
        x = torch.randn(4, 16, 64, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            out_eager = mod(x)
            out_compiled, code = run_and_get_code(torch.compile(mod), x)

        self.assertEqual(out_compiled, out_eager)
        self.assertEqual(_frozen_param_dtypes(code[0]), ["complex64"])

    def test_fallback_pointwise_user_stays_folded(self, device):
        # Pointwise ops that fall back to ATen cannot fuse the cast, so the
        # widened constant must stay folded.
        if torch.device(device).type == "cuda" and not SM80OrLater:
            raise unittest.SkipTest("requires bf16 support")

        class Mod(torch.nn.Module):
            def __init__(self, device) -> None:
                super().__init__()
                self.register_buffer(
                    "w", torch.rand(64, device=device, dtype=torch.bfloat16) + 1.5
                )

            def forward(self, x):
                return torch.special.zeta(x, self.w.float())

        mod = Mod(device).eval()
        x = torch.rand(4, 64, device=device) + 2.0

        with torch.no_grad():
            out_eager = mod(x)
            out_compiled, code = run_and_get_code(torch.compile(mod), x)

        self.assertEqual(out_compiled, out_eager)
        self.assertEqual(_frozen_param_dtypes(code[0]), ["float32"])

    # AOTI has no Dynamo TracingContext, so invalidate_eager_modules would raise.
    @torch._inductor.config.patch(freezing_discard_parameters=False)
    def test_aoti_freezing_nested_widened_buffer(self, device):
        # AOTI keeps dotted qualnames like "sub.bias" on get_attr nodes.
        if torch.device(device).type == "cuda" and not SM80OrLater:
            raise unittest.SkipTest("requires bf16 support")

        class Sub(torch.nn.Module):
            def __init__(self, device) -> None:
                super().__init__()
                self.register_buffer(
                    "bias", torch.randn(64, device=device, dtype=torch.bfloat16)
                )

        class Mod(torch.nn.Module):
            def __init__(self, device) -> None:
                super().__init__()
                self.register_buffer(
                    "weight", torch.randn(64, device=device, dtype=torch.bfloat16)
                )
                self.sub = Sub(device)

            def forward(self, x):
                return x * self.weight.float() + self.sub.bias.float()

        mod = Mod(device).eval()
        x = torch.randn(4, 64, device=device)

        with torch.no_grad():
            out_eager = mod(x)
            ep = torch.export.export(mod, (x,))
            with tempfile.TemporaryDirectory() as tmp_dir:
                package_path, code = run_and_get_cpp_code(
                    torch._inductor.aoti_compile_and_package,
                    ep,
                    package_path=os.path.join(tmp_dir, "model.pt2"),
                    inductor_configs={"freezing": True},
                )
                compiled = torch._inductor.aoti_load_package(package_path)
                out_compiled = compiled(x)

        self.assertEqual(out_compiled, out_eager)
        self.assertNotIn("_frozen_param", code)

    # AOTI has no Dynamo TracingContext, so invalidate_eager_modules would raise.
    @torch._inductor.config.patch(freezing_discard_parameters=False)
    def test_aoti_runtime_constant_folding_folds_widenings(self, device):
        # Under use_runtime_constant_folding, split_const_gm materializes the
        # fp32 copy anyway, so keeping the cast would only retain both copies.
        if torch.device(device).type == "cuda" and not SM80OrLater:
            raise unittest.SkipTest("requires bf16 support")

        class Mod(torch.nn.Module):
            def __init__(self, device) -> None:
                super().__init__()
                self.register_buffer(
                    "weight", torch.randn(64, device=device, dtype=torch.bfloat16)
                )

            def forward(self, x):
                return x * self.weight.float()

        mod = Mod(device).eval()
        x = torch.randn(4, 64, device=device)

        with torch.no_grad():
            out_eager = mod(x)
            ep = torch.export.export(mod, (x,))
            with tempfile.TemporaryDirectory() as tmp_dir:
                package_path, code = run_and_get_cpp_code(
                    torch._inductor.aoti_compile_and_package,
                    ep,
                    package_path=os.path.join(tmp_dir, "model.pt2"),
                    inductor_configs={
                        "freezing": True,
                        "aot_inductor.use_runtime_constant_folding": True,
                    },
                )
                compiled = torch._inductor.aoti_load_package(package_path)
                out_compiled = compiled(x)

        self.assertEqual(out_compiled, out_eager)
        self.assertIn("_frozen_param", code)

    @parametrize("use_bias", [True, False])
    @parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @torch._inductor.config.patch(layout_optimization=False)
    def test_folded_conv_bn(self, device, use_bias, dtype):
        dev_type = torch.device(device).type
        if dev_type == "cpu" and dtype == torch.float16:
            self.skipTest("float16 not supported on CPU")

        if dev_type == "cuda" and dtype == torch.bfloat16 and not SM80OrLater:
            self.skipTest("bfloat16 requires SM80+ on CUDA")

        mod = (
            ConvBN(3, 32, bias=use_bias, kernel_size=3, stride=2)
            .eval()
            .to(device)
            .to(dtype)
        )

        x = torch.rand(3, 3, 32, 32).to(device).to(dtype)

        torch._dynamo.reset()
        counters.clear()

        @torch.compile()
        def foo(mod, x):
            return mod(x)

        # TODO - bias is separate kernel right now, we should only unfuse it
        # from conv if it can be fused

        with torch.no_grad():
            out_eager = mod(x)
            out_optimized_for_infernece, code = run_and_get_code(foo, mod, x)

        # we unfuse the conv bias, but it should only have one constant in the kernel
        if torch.device(device).type == "cuda":
            FileCheck().check_not(".run(").check("conv").check(".run(").check_same(
                "frozen_param"
            ).check_not("frozen_param").check_next("return").run(code[0])

        self.assertEqual(out_optimized_for_infernece, out_eager, atol=1e-2, rtol=1e-2)
        self.assertEqual(counters["inductor"]["binary_folding"], 4)

    @parametrize("use_bias", [True, False])
    @parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @torch._inductor.config.patch(layout_optimization=False)
    def test_folded_conv_bn_hardswish(self, device, use_bias, dtype):
        dev_type = torch.device(device).type
        if dev_type == "cpu" and dtype == torch.float16:
            self.skipTest("float16 not supported on CPU")

        if dev_type == "cuda" and dtype == torch.bfloat16 and not SM80OrLater:
            self.skipTest("bfloat16 requires SM80+ on CUDA")

        mod = (
            ConvBNHardswish(3, 32, bias=use_bias, kernel_size=3, stride=2)
            .eval()
            .to(device)
            .to(dtype)
        )

        x = torch.rand(3, 3, 32, 32).to(device).to(dtype)

        torch._dynamo.reset()
        counters.clear()

        @torch.compile()
        def foo(mod, x):
            return mod(x)

        # TODO - bias is separate kernel right now, we should only unfuse it
        # from conv if it can be fused

        with torch.no_grad():
            out_eager = mod(x)
            out_optimized_for_infernece, code = run_and_get_code(foo, mod, x)

        # we unfuse the conv bias, but it should only have one constant in the kernel
        if torch.device(device).type == "cuda":
            FileCheck().check_not(".run(").check("conv").check(".run(").check_same(
                "frozen_param"
            ).check_not("frozen_param").check_next("return").run(code[0])

        self.assertEqual(out_optimized_for_infernece, out_eager, atol=1e-2, rtol=1e-2)
        self.assertEqual(counters["inductor"]["binary_folding"], 4)

    @torch._inductor.config.patch(layout_optimization=False)
    def test_folded_conv_bn_with_module_sharing(self, device):
        mod = (
            ConvBN(32, 32, bias=True, kernel_size=3, stride=2)
            .to(device)
            .to(torch.float32)
        )

        # Update the default parameters of BN module
        for _ in range(10):
            mod(torch.rand(3, 32, 32, 32).to(device).to(torch.float32))

        mod.eval()
        x = torch.rand(3, 32, 32, 32).to(device).to(torch.float32)

        def foo(mod, x):
            mod(x)
            return mod(x)

        with torch.no_grad():
            out_eager = foo(mod, x)
            out_optimized_for_infernece, _ = run_and_get_code(
                torch.compile(foo), mod, x
            )

        self.assertEqual(out_optimized_for_infernece, out_eager, atol=1e-2, rtol=1e-2)

    @torch._inductor.config.patch(layout_optimization=False)
    def test_folded_conv_functional_bn_with_module_sharing(self, device):
        x = torch.rand(3, 32, 32, 32).to(device).to(torch.float32)
        running_mean = torch.mean(x, dim=(0, 2, 3)).to(device)
        running_var = torch.var(x, dim=(0, 2, 3)).to(device)

        mod = (
            ConvFunctionalBN(
                32,
                32,
                bias=True,
                kernel_size=3,
                stride=2,
                running_mean=running_mean,
                running_var=running_var,
                weight=torch.ones(32).to(device),
                bn_bias=torch.zeros(32).to(device),
            )
            .eval()
            .to(device)
            .to(torch.float32)
        )

        def foo(mod, x):
            mod(x)
            return mod(x)

        with torch.no_grad():
            out_eager = foo(mod, x)
            out_optimized_for_infernece, _ = run_and_get_code(
                torch.compile(foo), mod, x
            )

        self.assertEqual(out_optimized_for_infernece, out_eager, atol=1e-2, rtol=1e-2)

    @torch._inductor.config.patch(layout_optimization=False)
    def test_conv_bn_with_multi_bn_share_conv(self, device):
        mod = (
            ConvMultiBN(32, 32, bias=True, kernel_size=3, stride=2)
            .to(device)
            .to(torch.float32)
        )

        # Update the default parameters of BN module
        for _ in range(10):
            mod(torch.rand(3, 32, 32, 32).to(device).to(torch.float32))

        mod.eval()
        x = torch.rand(3, 32, 32, 32).to(device).to(torch.float32)

        def foo(mod, x):
            return mod(x)

        with torch.no_grad():
            out_eager = foo(mod, x)
            out_optimized_for_infernece, _ = run_and_get_code(
                torch.compile(foo), mod, x
            )

        self.assertEqual(out_optimized_for_infernece, out_eager, atol=1e-2, rtol=1e-2)

    @torch._inductor.config.patch(layout_optimization=False)
    def test_conv_functional_bn_with_multi_bn_share_conv(self, device):
        x = torch.rand(3, 32, 32, 32).to(device).to(torch.float32)
        running_mean = torch.mean(x, dim=(0, 2, 3)).to(device)
        running_var = torch.var(x, dim=(0, 2, 3)).to(device)
        running_mean2 = torch.mean(x, dim=(0, 2, 3)).to(device)

        mod = (
            ConvMultiFunctionalBN(
                32,
                32,
                bias=True,
                kernel_size=3,
                stride=2,
                running_mean=running_mean,
                running_var=running_var,
                weight=torch.ones(32).to(device),
                bn_bias=torch.zeros(32).to(device),
                running_mean2=running_mean2,
            )
            .eval()
            .to(device)
            .to(torch.float32)
        )

        def foo(mod, x):
            return mod(x)

        with torch.no_grad():
            out_eager = foo(mod, x)
            out_optimized_for_infernece, _ = run_and_get_code(
                torch.compile(foo), mod, x
            )
        self.assertEqual(out_optimized_for_infernece, out_eager, atol=1e-2, rtol=1e-2)

    @torch._inductor.config.patch(layout_optimization=False)
    def test_dont_change_dtype_folding(self, device):
        dtype = torch.float16 if torch.device(device).type != "cpu" else torch.bfloat16

        mod = (
            torch.nn.Conv2d(3, 32, bias=None, kernel_size=3, stride=2)
            .eval()
            .to(device)
            .to(dtype)
        )
        x = torch.rand(3, 3, 32, 32).to(device).to(dtype)

        def foo(mod, x):
            return mod(x) * torch.full([1], 2.0, device=device)

        foo_c = torch.compile(foo)

        with torch.no_grad():
            out_eager = foo(mod, x)
            out_compiled = foo_c(mod, x)
            self.assertEqual(out_eager, out_compiled)

    @torch._inductor.config.patch(layout_optimization=True)
    def test_conv_with_as_strided(self, device):
        class Model(nn.Module):
            def __init__(self, groups):
                super().__init__()
                self.kv = torch.nn.Conv2d(
                    256,
                    384,
                    kernel_size=(1, 1),
                    stride=(1, 1),
                    bias=False,
                    groups=groups,
                )

            def forward(self, x):
                convolution = self.kv(x)
                constant_pad_nd = torch.ops.aten.constant_pad_nd.default(
                    convolution, [2, 2, 2, 2], 0.0
                )
                # as_strided inputs are depend on input's size and stride.
                as_strided = torch.ops.aten.as_strided.default(
                    constant_pad_nd, [8, 384, 2, 20, 12], [153600, 400, 160, 1, 20]
                )
                as_strided_1 = torch.ops.aten.as_strided.default(
                    as_strided, [8, 384, 2, 2, 12, 12], [153600, 400, 160, 8, 20, 1]
                )
                clone = torch.ops.aten.clone.default(
                    as_strided_1, memory_format=torch.contiguous_format
                )
                return clone

        @torch.compile()
        def foo(mod, inp):
            return mod(inp)

        with torch.no_grad():
            x = torch.randn(8, 256, 16, 16).to(device)
            for groups in [1, 2]:
                mod = Model(groups).to(device).eval()
                mod_eager = mod(x)
                self.assertEqual(foo(mod, x), mod_eager)

    @skipIf(IS_MACOS, "https://github.com/pytorch/pytorch/issues/106557")
    @skipIf(IS_FBCODE, "Not yet runnable in fbcode")
    @skipIf(
        TEST_WITH_SLOW_GRADCHECK,
        "Failing in slow gradcheck on cuda12.8, see https://github.com/pytorch/pytorch/pull/156731 for example",
    )
    def test_cpp_wrapper(self, device):
        mod = ConvBN(3, 32, kernel_size=3, stride=2).eval().to(device)

        x = torch.rand(3, 3, 32, 32).to(device)

        @torch.compile(options={"cpp_wrapper": True})
        def foo(mod, x):
            return mod(x)

        out_eager = mod(x)

        with torch.no_grad():
            self.assertEqual(foo(mod, x), out_eager)
            self.assertEqual(foo(mod, x), out_eager)

    @tf32_on_and_off(0.001)
    def test_conv_layout_convert_with_view(self, device):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(
                    3, 128, kernel_size=3, padding=1, stride=1, bias=False
                )
                self.bn = nn.BatchNorm2d(3)

            def forward(self, x):
                x = self.bn(x)
                x = self.conv(x)
                return torch.flatten(x, 1)

        mod = Model().to(device).eval()

        @torch.compile()
        def foo(mod, inp):
            return mod(inp)

        with torch.no_grad():
            x = torch.rand(2, 3, 5, 5).to(device)
            mod_eager = mod(x)
            self.assertEqual(foo(mod, x), mod_eager)

    @torch._inductor.config.patch(layout_optimization=True)
    def test_conv_weight_layout_convert(self, device):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(
                    3, 128, kernel_size=3, padding=1, stride=1, bias=False
                )

            def forward(self, x):
                return self.conv(x)

            @staticmethod
            def get_example_inputs():
                return (torch.rand(2, 3, 5, 5).to(device),)

        from torch._inductor.compile_fx import compile_fx, compile_fx_inner

        nconv = 0

        def my_inner_compile(gm, example_inputs, *args, **kwargs):
            out = compile_fx_inner(gm, example_inputs, *args, **kwargs)

            nonlocal nconv
            convs = [n for n in gm.graph.nodes if n.target == aten.convolution.default]
            nconv += len(convs)
            for conv in convs:
                weight_node = conv.args[1]
                weight_const_tensor = getattr(gm, weight_node.target)
                self.assertTrue(
                    weight_const_tensor.is_contiguous(memory_format=torch.channels_last)
                )
                self.assertTrue(
                    weight_node.meta["val"].is_contiguous(
                        memory_format=torch.channels_last
                    )
                )

            return out

        mod = torch.compile(
            Model().eval().to(device),
            backend=functools.partial(compile_fx, inner_compile=my_inner_compile),
        )
        inp = mod.get_example_inputs()
        with torch.no_grad():
            mod(*inp)

        # Only check the assertion for CUDA.
        # For CPU, we may get torch.ops.mkldnn._convolution_pointwise.default
        # in the joint graph rather than torch.ops.aten.convolution.default.
        # Currently we only handle aten.convolution.default in layout
        # optimization. That's why the count may be 0 here for CPU.
        if torch.device(device).type == "cuda":
            self.assertTrue(nconv == 1)

    def test_unequal_bias_horizontal_addmm_fusion(self, device):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w1 = torch.tensor(
                    [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], device=device
                )
                self.b1 = torch.zeros(3, device=device)
                self.w2 = torch.tensor(
                    [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], device=device
                )
                self.b2 = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
                self.w3 = torch.tensor(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device
                )
                self.b3 = torch.tensor([1.0, 2.0, 3.0], device=device)

            def forward(self, x):
                out1 = torch.nn.functional.linear(x, self.w1, self.b1)
                out2 = torch.nn.functional.linear(x, self.w2, self.b2)
                out3 = torch.nn.functional.linear(x, self.w3, self.b3)
                return (out1, out2, out3)

        func = Model().to(device).eval()
        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)

        with torch.no_grad():
            out_eager = func(x.clone())

            func1 = torch.compile(func)
            out_compiled = func1(x.clone())
            self.assertEqual(out_eager, out_compiled)

    @torch._inductor.config.patch(
        layout_optimization=True, force_layout_optimization=True
    )
    def test_as_strided_input_layout_with_symbolic_strides(self, device):
        from torch._inductor.compile_fx import compile_fx, compile_fx_inner

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x.transpose(1, 2)
                return torch.as_strided(y, y.size(), y.stride())

        graph_modules = []

        def my_inner_compile(gm, example_inputs, *args, **kwargs):
            graph_modules.append(gm)
            return compile_fx_inner(gm, example_inputs, *args, **kwargs)

        mod = Model().eval().to(device)
        inp = torch.randn(2, 3, 4, device=device)
        torch._dynamo.mark_dynamic(inp, 1)
        torch._dynamo.mark_dynamic(inp, 2)

        with torch.no_grad():
            expected = mod(inp)
            opt_mod = torch.compile(
                mod,
                backend=functools.partial(compile_fx, inner_compile=my_inner_compile),
                dynamic=True,
            )
            actual = opt_mod(inp)
            self.assertEqual(expected, actual)

        self.assertTrue(graph_modules)
        gm = graph_modules[0]
        nodes = list(gm.graph.nodes)
        force_stride_node = next(
            n for n in nodes if n.target == prims.inductor_force_stride_order.default
        )
        as_strided_node = next(n for n in nodes if n.target == aten.as_strided.default)

        self.assertLess(nodes.index(force_stride_node), nodes.index(as_strided_node))
        for stride_arg in force_stride_node.args[1]:
            if isinstance(stride_arg, torch.fx.Node):
                self.assertLess(nodes.index(stride_arg), nodes.index(force_stride_node))

    @tf32_on_and_off(0.001)
    @torch._inductor.config.patch(layout_optimization=True)
    def test_redundant_clone_for_layout_convert(self, device):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(
                    3, 128, kernel_size=3, padding=1, stride=1, bias=False
                )

            def forward(self, x):
                y = x + 1
                return self.conv(x), y

            @staticmethod
            def get_example_inputs():
                return (torch.rand(2, 3, 5, 5).to(device),)

        mod = Model().eval().to(device)
        inp = mod.get_example_inputs()
        with torch.no_grad():
            expected_outputs = mod(*inp)

        num_same_stride = 0
        num_diff_stride = 0

        def debug_inductor_force_stride_order(orig_fn, input_tensor, stride):
            nonlocal num_same_stride, num_diff_stride
            input_tensor.realize()
            if tuple(input_tensor.get_stride()) == tuple(stride):
                num_same_stride += 1
            else:
                num_diff_stride += 1
            return orig_fn(input_tensor, stride)

        with override_lowering(
            prims.inductor_force_stride_order.default, debug_inductor_force_stride_order
        ):
            opt_mod = torch.compile(mod)
            with torch.no_grad():
                actual_outputs = opt_mod(*inp)

        self.assertEqual(len(actual_outputs), len(expected_outputs))
        self.assertEqual(2, len(actual_outputs))
        for actual, expected in zip(actual_outputs, expected_outputs):
            self.assertEqual(expected, actual)

        if torch.device(device).type == "cpu":
            # CPU use different convolution implementation, skip the checks below
            return

        self.assertTrue(
            actual_outputs[0].is_contiguous(memory_format=torch.contiguous_format)
        )
        self.assertTrue(
            actual_outputs[1].is_contiguous(memory_format=torch.contiguous_format)
        )

        # we don't change the stride of y returned by forward. So there will
        # be no extra copy
        self.assertTrue(
            num_same_stride == 1,
            lambda msg: f"{msg}\nnum_same_stride is {num_same_stride}",
        )
        # we changed the stride of self.conv(x) returned by forward. So there
        # may be an extra copy
        self.assertTrue(
            num_diff_stride == 1,
            lambda msg: f"{msg}\nnum_diff_stride is {num_diff_stride}",
        )


if TEST_WITH_ROCM:
    torch._inductor.config.force_layout_optimization = 1
    os.environ["PYTORCH_MIOPEN_SUGGEST_NHWC"] = "1"


class OptimizeForInferenceAcceleratorTemplate(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR
    _do_cuda_memory_leak_check = False
    _do_cuda_non_default_stream = False

    @skipIf(not HAS_TRITON, "requires triton")
    def test_autocast(self, device):
        mod = torch.nn.Linear(10, 10).to(device).eval()
        inp = torch.rand([10, 10]).to(device).to(torch.half)

        @torch.compile()
        def foo(mod, inp):
            return mod(inp)

        with torch.no_grad():
            with torch.autocast(torch.device(device).type):
                out_eager = mod(inp)
                out_compiled, code = run_and_get_code(foo, mod, inp)

                FileCheck().check_not("@triton.jit").run(code[0])
                self.assertEqual(out_eager, out_compiled)

    @skipIf(not HAS_TRITON, "requires triton")
    def test_conv_multiple_uses(self, device):
        from torch import nn

        class ToyModel(nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.conv1 = nn.Conv2d(1, 1, 1)
                self.bn1 = nn.BatchNorm2d(1)
                self.bn1.weight.data.normal_()

            def forward(self, x, y):
                return self.conv1(x) + self.bn1(self.conv1(y))

        model = ToyModel()
        model.eval().to(device)

        a = torch.rand(64, 1, 32, 32).to(device)
        b = torch.rand(64, 1, 32, 32).to(device)

        output = model(a, b)

        with torch.no_grad():
            output2 = torch.compile(model)(a, b)

        self.assertEqual(output, output2)

    @skipIf(not HAS_TRITON, "requires triton")
    def test_param_deallocated(self, device):
        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros([10, 10]))

            def forward(self, x):
                return (self.param + 10) + x

        mod = Mod().eval().to(device)
        inp = torch.rand([10], device=device)

        with torch.no_grad():
            eager = mod(inp)

        weight_ref = weakref.ref(mod.param)

        @torch.compile()
        def foo(mod, inp):
            return mod(inp)

        with torch.no_grad():
            compiled = foo(mod, inp)

        self.assertEqual(eager, compiled)
        self.assertTrue(weight_ref() is None)


class OptimizeForInferenceCudaTemplate(TestCase):
    hw_classification = HardwareClassification.CUDA
    _do_cuda_memory_leak_check = False
    _do_cuda_non_default_stream = False

    @skipIf(not HAS_TRITON, "requires triton")
    def test_static_indices_cudagraph(self, device):
        mod1 = torch.nn.Sequential(
            torch.nn.Linear(2, 2).to(device), torch.nn.Linear(2, 2).to(device)
        )
        mod2 = copy.deepcopy(mod1)

        def fn(x, y, mod):
            x.add_(1)
            getattr(mod, "0").bias.add_(2)
            getattr(mod, "1").weight.add_(3)
            return mod(x) + y

        x1 = torch.randn(2, 2, device=device)
        y1 = torch.randn(2, 2, device=device)
        x2 = x1.clone()
        y2 = y1.clone()

        opt_fn = torch.compile(fn, mode="reduce-overhead")

        with torch.no_grad():
            ref = fn(x1, y1, mod1)
            res = opt_fn(x2, y2, mod2)
        self.assertEqual(ref, res)
        self.assertEqual(x1, x2)
        self.assertEqual(y1, y2)


instantiate_device_type_tests(
    OptimizeForInferenceTemplate,
    globals(),
    except_for=None if HAS_CPU else "cpu",
    allow_xpu=True,
)

instantiate_device_type_tests(
    OptimizeForInferenceAcceleratorTemplate,
    globals(),
    except_for="cpu",
    allow_xpu=True,
)

instantiate_device_type_tests(
    OptimizeForInferenceCudaTemplate, globals(), only_for="cuda"
)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_CPU or HAS_TRITON:
        run_tests(needs="filelock")
