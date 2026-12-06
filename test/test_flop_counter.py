# Owner(s): ["module: unknown"]
# ruff: noqa: F841
import contextlib
import functools
import unittest
import warnings

import torch
import torch.nn.functional as F
import torch.utils.flop_counter
from torch._higher_order_ops.utils import autograd_not_implemented
from torch._ops import HigherOrderOperator
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_CUDNN_ATTENTION,
    PLATFORM_SUPPORTS_FLASH_ATTENTION,
    PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
)
from torch.testing._internal.common_device_type import (
    Capability,
    e4m3_type,
    instantiate_device_type_tests,
    requires_capabilities,
    skipXPUIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfCppFakeTensor,
    subtest,
    TEST_WITH_CROSSREF,
    TEST_WITH_TORCHDYNAMO,
    TestCase,
    xfailIfNoAcceleratorTriton,
)
from torch.testing._internal.inductor_utils import requires_triton
from torch.utils.flop_counter import (
    _efficient_attention_backward_flop,
    _varlen_attn_backward_flop,
    sdpa_backward_flop_count,
    sdpa_flop_count,
)


try:
    from torchvision import models as torchvision_models

    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
skipIfNoTorchVision = unittest.skipIf(not HAS_TORCHVISION, "no torchvision")


def FlopCounterMode(*args, **kwargs):
    return torch.utils.flop_counter.FlopCounterMode(*args, **kwargs, display=False)


def get_total_flops(mode):
    return str(sum(v for _, v in mode.flop_counts["Global"].items()))


def T(*shape, requires_grad=False):
    return torch.randn(*shape, requires_grad=requires_grad)


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "torchdynamo doesn't work with __torch_dispatch__ right now"
)
class TestFlopCounter(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_sdpa_flop_count_gqa(self):
        """sdpa_flop_count should handle GQA where KV heads < Q heads."""
        # MHA: q_heads == kv_heads
        q_shape = (2, 32, 128, 64)
        k_shape = (2, 32, 128, 64)
        v_shape = (2, 32, 128, 64)
        mha_flops = sdpa_flop_count(q_shape, k_shape, v_shape)
        self.assertTrue(mha_flops > 0)

        # GQA: q_heads=32, kv_heads=8 (ratio 4:1)
        k_gqa = (2, 8, 128, 64)
        v_gqa = (2, 8, 128, 64)
        gqa_flops = sdpa_flop_count(q_shape, k_gqa, v_gqa)
        # Flops should be equal since KV heads are broadcast to match Q heads
        self.assertEqual(gqa_flops, mha_flops)

        # Incompatible: q_heads not a multiple of kv_heads
        k_bad = (2, 5, 128, 64)
        v_bad = (2, 5, 128, 64)
        with self.assertRaises(AssertionError):
            sdpa_flop_count(q_shape, k_bad, v_bad)

    def test_sdpa_flop_count_batch_dims(self):
        """Leading batch dims may be any number (or none) and broadcast."""
        flat = sdpa_flop_count((6, 4, 32, 64), (6, 4, 16, 64), (6, 4, 16, 64))
        self.assertEqual(
            sdpa_flop_count((2, 3, 4, 32, 64), (2, 3, 4, 16, 64), (2, 3, 4, 16, 64)),
            flat,
        )
        self.assertEqual(
            sdpa_flop_count((2, 1, 4, 32, 64), (1, 3, 4, 16, 64), (1, 3, 4, 16, 64)),
            flat,
        )
        self.assertEqual(
            sdpa_flop_count((4, 32, 64), (4, 16, 64), (4, 16, 64)) * 6, flat
        )
        grad = (2, 3, 4, 32, 64)
        self.assertEqual(
            sdpa_backward_flop_count(
                grad, (2, 1, 4, 32, 64), (1, 3, 4, 16, 64), (1, 3, 4, 16, 64)
            ),
            sdpa_backward_flop_count(
                (6, 4, 32, 64), (6, 4, 32, 64), (6, 4, 16, 64), (6, 4, 16, 64)
            ),
        )

    def test_flop_counter_variety(self):
        mod = torch.nn.Linear(9, 10)
        with FlopCounterMode() as mode:
            torch.mm(T(4, 5), T(5, 6))
            torch.addmm(T(4, 6), T(4, 5), T(5, 6), beta=0.5, alpha=0.5)
            torch.matmul(T(5, 6), T(6, 7))
            torch.einsum("ab,bc->ac", T(6, 7), T(7, 8))
            mod(T(8, 9))

        self.assertExpectedInline(get_total_flops(mode), """3012""")

    def test_op(self):
        with FlopCounterMode() as mode:
            torch.mm(T(4, 5), T(5, 6))
        # 4 * 6 * 2 * 5 = 240
        self.assertExpectedInline(get_total_flops(mode), """240""")

        with mode:
            torch.bmm(T(3, 4, 5), T(3, 5, 6))
        # 3 * 4 * 6 * 2 * 5 = 720
        self.assertExpectedInline(get_total_flops(mode), """720""")

        with mode:
            torch.addmm(T(4, 6), T(4, 5), T(5, 6))
            torch.addmm(T(4, 1), T(4, 5), T(5, 6))
            torch.addmm(T(6), T(4, 5), T(5, 6))

        # 4 * 6 * 2 * 5 = 240
        self.assertExpectedInline(get_total_flops(mode), """720""")

        with mode:
            torch.baddbmm(T(3, 4, 6), T(3, 4, 5), T(3, 5, 6))

        # 3 * 4 * 6 * 2 * 5 = 720
        self.assertExpectedInline(get_total_flops(mode), """720""")

        with mode:
            torch.conv2d(T(2, 3, 6, 6), T(6, 3, 4, 4), padding=1)

        # out_image_size = 2 * 5 * 5
        # kernel_size = 4 * 4
        # c_out = 6
        # c_in = 3
        # out_image_size * kernel_size * c_out * 2 * c_in

        # NB: I don't think this properly accounts for padding?
        self.assertExpectedInline(get_total_flops(mode), """28800""")

        with mode:
            torch.conv1d(T(2, 3, 6), T(6, 3, 4), padding=1)

        # out_image_size = 2 * 5
        # kernel_size = 4
        # c_out = 6
        # c_in = 3
        # out_image_size * kernel_size * c_out * 2 * c_in

        # NB: I don't think this properly accounts for padding?
        self.assertExpectedInline(get_total_flops(mode), """1440""")

    def test_backward(self):
        with FlopCounterMode() as mode:
            a = T(4, 5, requires_grad=True)
            a = torch.mm(a, T(5, 6))
            a = a.unsqueeze(0).expand(7, 4, 6)
            a = torch.bmm(a, T(7, 6, 7))
            a.sum().backward()

        self.assertExpectedInline(get_total_flops(mode), """5184""")

    def test_backward_reset(self):
        with FlopCounterMode() as mode:
            a = T(4, 5, requires_grad=True)
            a.mm(a.t()).sum().backward()
            a.mm(a.t()).sum().backward()

        self.assertExpectedInline(get_total_flops(mode), """960""")

    def test_autograd_op(self):
        class _CustomOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input: torch.Tensor) -> torch.Tensor:
                return torch.mm(input, input)

            @staticmethod
            def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
                return torch.mm(grad_output, grad_output) + torch.mm(
                    grad_output, grad_output
                )

        a = T(5, 5, requires_grad=True)
        with FlopCounterMode() as mode:
            a = _CustomOp.apply(a)
            a.sum().backward()

        self.assertExpectedInline(get_total_flops(mode), """750""")

    def test_conv_backwards_as_decomposition(self):
        # [conv backwards decomposition as conv forwards]

        class onlyConvs(torch.autograd.Function):
            @staticmethod
            def forward(inp, weight, transposed):
                if not transposed:
                    return F.conv1d(inp, weight)
                else:
                    return F.conv_transpose1d(inp, weight)

            @staticmethod
            def setup_context(ctx, inputs, output):
                inp, weight, transposed = inputs
                ctx.save_for_backward(inp, weight)
                ctx.transposed = transposed

            @staticmethod
            def backward(ctx, grad_out):
                inp, weight = ctx.saved_tensors
                if not ctx.transposed:
                    grad_inp = F.conv_transpose1d(grad_out, weight)
                    grad_weight = F.conv1d(inp, grad_out)
                    return grad_inp, grad_weight, None
                else:
                    grad_inp = F.conv1d(grad_out, weight)
                    grad_weight = F.conv1d(
                        grad_out.transpose(1, 0), inp.transpose(1, 0)
                    )
                    return grad_inp, grad_weight.transpose(1, 0), None

        from torch.func import grad

        x = torch.randn(2, 3, 16, dtype=torch.float64)
        weight = torch.randn(3, 4, 4, dtype=torch.float64)

        def boring_conv(x, weight, transposed):
            if not transposed:
                return F.conv1d(x, weight).pow(2).sum()
            else:
                return F.conv_transpose1d(x, weight).pow(2).sum()

        def only_convs(x, weight, transposed):
            return onlyConvs.apply(x, weight, transposed).pow(2).sum()

        boring_grads = grad(boring_conv, argnums=(0, 1))(x, weight, True)
        fun_grads = grad(only_convs, argnums=(0, 1))(x, weight, True)

        self.assertEqual(boring_grads, fun_grads)

    def test_convs(self):
        def assert_equivalence(f, expected_forward=None):
            with FlopCounterMode() as mode:
                f()
            conv_forward_flops = mode.get_flop_counts()["Global"][
                torch.ops.aten.convolution
            ]
            conv_backward_flops = mode.get_flop_counts()["Global"][
                torch.ops.aten.convolution_backward
            ]

            self.assertEqual(conv_forward_flops * 2, conv_backward_flops)
            if expected_forward is not None:
                self.assertEqual(conv_forward_flops, expected_forward)

        x = torch.rand(1, 1, 2, 2, requires_grad=True)
        weight = torch.randn(1, 1, 2, 2, requires_grad=True)
        assert_equivalence(lambda: F.conv_transpose2d(x, weight).sum().backward(), 32)

        x = torch.rand(1, 1, 2, 2, requires_grad=True)
        weight = torch.randn(1, 1, 1, 1, requires_grad=True)
        assert_equivalence(lambda: F.conv2d(x, weight).sum().backward(), 8)

        for in_channels, out_channels, groups in [
            (1, 1, 1),
            (1, 3, 1),
            (3, 1, 1),
            (3, 7, 1),
            (2, 4, 2),
            (4, 2, 2),
        ]:
            x = torch.rand(1, in_channels, 4, 4, requires_grad=True)
            weight = torch.randn(out_channels, in_channels, 2, 2, requires_grad=True)
            assert_equivalence(lambda: F.conv2d(x, weight).sum().backward())
            transposed_weight = torch.randn(
                in_channels, out_channels, 2, 2, requires_grad=True
            )
            assert_equivalence(
                lambda: F.conv_transpose2d(x, transposed_weight).sum().backward()
            )

    @skipIfNoTorchVision
    def test_module(self):
        resnet18 = torchvision_models.resnet18()
        with FlopCounterMode(resnet18) as mode:
            a = T(1, 3, 224, 224, requires_grad=True)
            resnet18(a).sum().backward()

        self.assertExpectedInline(get_total_flops(mode), """10884440064""")
        layer1_conv_flops = mode.flop_counts["ResNet.layer1"][
            torch.ops.aten.convolution
        ]
        layer1_conv_back_flops = mode.flop_counts["ResNet.layer1"][
            torch.ops.aten.convolution_backward
        ]
        self.assertExpectedInline(str(layer1_conv_flops), """924844032""")
        self.assertExpectedInline(str(layer1_conv_back_flops), """1849688064""")

    def test_conv_transpose_loop(self):
        x = torch.rand(1, 4, 30, 2)
        model = torch.nn.ConvTranspose2d(4, 8, (2, 2), stride=2)

        with FlopCounterMode() as mode:
            for _ in range(50):
                out = model(x)
                out.sum().backward()
        self.assertExpectedInline(str(mode.get_total_flops()), """1536000""")

    def test_custom(self):
        mode = FlopCounterMode(
            custom_mapping={torch.ops.aten.add: lambda *args, out_shape: 5}
        )
        with mode:
            a = T(4, 5)
            a + a

        self.assertExpectedInline(get_total_flops(mode), """5""")

        def count(*args, out_val):
            return out_val.numel()

        count._get_raw = True

        mode = FlopCounterMode(custom_mapping={torch.ops.aten.add: count})
        with mode:
            a = T(4, 5)
            a + a

        self.assertExpectedInline(get_total_flops(mode), """20""")

    def test_noop(self):
        with FlopCounterMode() as mode:
            T(4, 5).cos()

    def test_sdpa_cpu(self):
        query = T(1, 2, 16, 16, requires_grad=True)
        key = T(1, 2, 16, 16, requires_grad=True)
        value = T(1, 2, 16, 16, requires_grad=True)

        expected_forward = sdpa_flop_count(query.shape, key.shape, value.shape)
        with FlopCounterMode() as mode:
            out = F.scaled_dot_product_attention(query, key, value)
            self.assertEqual(int(get_total_flops(mode)), expected_forward)
            out.sum().backward()

        expected_backward = sdpa_backward_flop_count(
            out.shape, query.shape, key.shape, value.shape
        )
        self.assertEqual(
            int(get_total_flops(mode)), expected_forward + expected_backward
        )

    @parametrize(
        "batch_size", [subtest(None, name="unbatched"), subtest(2, name="batched")]
    )
    def test_sdpa_overrideable_flops(self, batch_size):
        """The overrideable fused attention op takes (H, S, D) or (B, H, S, D)."""
        H_Q, H_KV, S, D = 32, 8, 128, 64
        batch = () if batch_size is None else (batch_size,)
        q = torch.randn(*batch, H_Q, S, D, device="meta", dtype=torch.float16)
        k = torch.randn(*batch, H_KV, S, D, device="meta", dtype=torch.float16)
        v = torch.randn(*batch, H_KV, S, D, device="meta", dtype=torch.float16)
        b = 1 if batch_size is None else batch_size
        q_shape, kv_shape = (b, H_Q, S, D), (b, H_KV, S, D)

        with FlopCounterMode() as mode:
            fwd = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
                q, k, v, None, 0.0, True, False
            )
        out, lse, cu_q, cu_k, max_q, max_k, seed, offset, _ = fwd
        expected = sdpa_flop_count(q_shape, kv_shape, kv_shape)
        self.assertEqual(int(get_total_flops(mode)), expected)

        bias = torch.empty(0, device="meta", dtype=torch.float16)
        with FlopCounterMode() as mode:
            torch.ops.aten._scaled_dot_product_fused_attention_overrideable_backward(
                torch.empty_like(out),
                q,
                k,
                v,
                bias,
                [True, True, True, False],
                out,
                lse,
                cu_q,
                cu_k,
                max_q,
                max_k,
                0.0,
                True,
                seed,
                offset,
            )
        expected = sdpa_backward_flop_count(q_shape, q_shape, kv_shape, kv_shape)
        self.assertEqual(int(get_total_flops(mode)), expected)

    def test_flash_attention_forward_flop_layout(self):
        B, S, H, D = 2, 128, 8, 64
        q = torch.randn(B, S, H, D, device="meta", dtype=torch.float16)
        k = torch.randn(B, S, H, D, device="meta", dtype=torch.float16)
        v = torch.randn(B, S, H, D, device="meta", dtype=torch.float16)

        with FlopCounterMode() as mode:
            torch.ops.aten._flash_attention_forward(
                q,
                k,
                v,
                None,
                None,
                S,
                S,
                0.0,
                False,
                False,
            )

        flash_flops = int(get_total_flops(mode))
        expected = sdpa_flop_count((B, H, S, D), (B, H, S, D), (B, H, S, D))
        self.assertEqual(flash_flops, expected)

    def test_flash_attention_backward_flop_layout(self):
        B, S, H, D = 2, 128, 8, 64
        q = torch.randn(B, S, H, D, device="meta", dtype=torch.float16)
        k = torch.randn(B, S, H, D, device="meta", dtype=torch.float16)
        v = torch.randn(B, S, H, D, device="meta", dtype=torch.float16)
        out = torch.randn(B, S, H, D, device="meta", dtype=torch.float16)
        grad_out = torch.randn(B, S, H, D, device="meta", dtype=torch.float16)
        logsumexp = torch.randn(B, H, S, device="meta", dtype=torch.float32)
        rng_state = torch.zeros(2, dtype=torch.int64, device="meta")

        with FlopCounterMode() as mode:
            torch.ops.aten._flash_attention_backward(
                grad_out,
                q,
                k,
                v,
                out,
                logsumexp,
                None,
                None,
                S,
                S,
                0.0,
                False,
                rng_state,
                None,
            )

        bwd_flops = int(get_total_flops(mode))
        expected = sdpa_backward_flop_count(
            (B, H, S, D),
            (B, H, S, D),
            (B, H, S, D),
            (B, H, S, D),
        )
        self.assertEqual(bwd_flops, expected)

    def test_addmm_out(self):
        def f(x):
            y = torch.zeros(10, 10)
            return torch.mm(x, x, out=y)

        with FlopCounterMode() as mode:
            f(torch.randn(10, 10))

        self.assertExpectedInline(get_total_flops(mode), """2000""")

    def test_matmul_flop_formula_extra_positional_out(self):
        # Regression test: Inductor's count_flops_fx can hand a matmul flop
        # formula the output as an extra trailing positional arg, while
        # shape_wrapper simultaneously passes out_shape by keyword.
        # shape_wrapper strips the extra trailing positional before forwarding
        # to the formula, preventing a TypeError collision on out_shape.
        from torch.utils.flop_counter import flop_registry

        # Mirrors FlopCounterMode._count_flops: f(*args, **kwargs, out_val=out),
        # where args carries the output shape as a trailing positional.
        a, b = (8, 128, 64), (8, 64, 32)
        out = (8, 128, 32)
        expected_bmm = 8 * 128 * 32 * 2 * 64
        self.assertEqual(
            flop_registry[torch.ops.aten.bmm](a, b, out, out_val=out), expected_bmm
        )
        self.assertEqual(
            flop_registry[torch.ops.aten.baddbmm](out, a, b, out, out_val=out),
            expected_bmm,
        )

        a2, b2 = (128, 64), (64, 32)
        out2 = (128, 32)
        self.assertEqual(
            flop_registry[torch.ops.aten.addmm](out2, a2, b2, out2, out_val=out2),
            128 * 32 * 2 * 64,
        )

    def test_hook_registration(self):
        model = torch.nn.Linear(100, 100)
        x = torch.randn(3, 100)

        with FlopCounterMode() as mode:
            self.assertEqual(len(torch.nn.modules.module._global_forward_pre_hooks), 1)
            self.assertEqual(len(torch.nn.modules.module._global_forward_hooks), 1)
            model(x).sum().backward()

        self.assertEqual(len(torch.nn.modules.module._global_forward_pre_hooks), 0)
        self.assertEqual(len(torch.nn.modules.module._global_forward_hooks), 0)

    def test_pytrees(self):
        class Foo(torch.nn.Module):
            def forward(self, x):
                x = x["a"].relu_()
                return {"a": torch.mm(x, x)}

        class Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = Foo()
                self.b = Foo()

            def forward(self, x):
                return self.b(self.a(x))

        mod = Mod()
        with FlopCounterMode() as mode:
            mod({"a": torch.randn(10, 10, requires_grad=True).clone()})[
                "a"
            ].sum().backward()
        self.assertExpectedInline(
            (mode.flop_counts["Mod"][torch.ops.aten.mm]), """12000"""
        )

        class Mod2(torch.nn.Module):
            def forward(self, x):
                return (torch.mm(x, x),)

        mod = Mod2()
        with FlopCounterMode() as mode:
            mod(torch.randn(10, 10, requires_grad=True))[0].sum().backward()
        self.assertExpectedInline(
            (mode.flop_counts["Mod2"][torch.ops.aten.mm]), """6000"""
        )

    def test_warning(self):
        mod = torch.nn.Linear(2, 2)
        with self.assertWarnsRegex(UserWarning, "not needed"):
            FlopCounterMode(mod)

    def test_custom_op(self):
        from torch.utils.flop_counter import FlopCounterMode, register_flop_formula

        @torch.library.custom_op("mylib::foo", mutates_args=())
        def foo(x: torch.Tensor) -> torch.Tensor:
            return x.sin()

        called = 0

        with self.assertRaisesRegex(
            ValueError, "expected each target to be OpOverloadPacket"
        ):
            register_flop_formula(torch.ops.mylib.foo.default)(lambda x: x)

        @register_flop_formula(torch.ops.mylib.foo)
        def formula(*args, **kwargs):
            nonlocal called
            called += 1
            return 9001

        x = torch.randn(3)
        with FlopCounterMode(display=False) as mode:
            y = foo(x)

        self.assertEqual(called, 1)
        self.assertExpectedInline(get_total_flops(mode), """9001""")

    @skipIfNoTorchVision
    def test_inference_mode(self):
        def get_flops(model):
            with FlopCounterMode(model) as mode:
                a = T(1, 3, 224, 224)
                model(a).sum()
            return mode

        resnet18 = torchvision_models.resnet18()

        mode_standard = get_flops(resnet18)

        with torch.inference_mode():
            mode_inference = get_flops(resnet18)

        self.assertEqual(
            get_total_flops(mode_standard), get_total_flops(mode_inference)
        )

        layer1_conv_flops_standard = mode_standard.flop_counts["ResNet.layer1"][
            torch.ops.aten.convolution
        ]
        layer1_conv_flops_inference = mode_inference.flop_counts["ResNet.layer1"][
            torch.ops.aten.convolution
        ]
        self.assertEqual(layer1_conv_flops_standard, layer1_conv_flops_inference)

    @parametrize(
        "backward_flop,q_shape,k_shape,v_shape,grad_shape",
        [
            subtest(
                (
                    _varlen_attn_backward_flop,
                    (16, 4, 192),
                    (16, 2, 192),
                    (16, 2, 128),
                    (16, 4, 128),
                ),
                name="flash",
            ),
            subtest(
                (
                    _efficient_attention_backward_flop,
                    (1, 16, 4, 192),
                    (1, 16, 2, 192),
                    (1, 16, 2, 128),
                    (1, 16, 4, 128),
                ),
                name="efficient",
            ),
        ],
    )
    def test_nested_attn_backward_flops_with_unequal_qk_value_dims(
        self, backward_flop, q_shape, k_shape, v_shape, grad_shape
    ):
        # Meta offsets represent two sequences of maximum length eight.
        offsets = torch.empty(3, dtype=torch.int32, device="meta")
        query = torch.empty(q_shape, device="meta")
        key = torch.empty(k_shape, device="meta")
        value = torch.empty(v_shape, device="meta")
        grad_out = torch.empty(grad_shape, device="meta")
        # These positions are out/lse for flash and bias/out for efficient attention.
        actual = backward_flop(
            grad_out,
            query,
            key,
            value,
            None,
            None,
            offsets,
            offsets,
            8,
            8,
        )
        self.assertEqual(actual, 851968)

        bad_grad_out = torch.empty((*grad_shape[:-1], 64), device="meta")
        with self.assertRaisesRegex(AssertionError, "grad_out has shape.*expected"):
            backward_flop(
                bad_grad_out,
                query,
                key,
                value,
                None,
                None,
                offsets,
                offsets,
                8,
                8,
            )


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "torchdynamo doesn't work with __torch_dispatch__ right now"
)
class TestFlopCounterDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @requires_triton()
    def test_flop_counter_custom_triton_manual_decomp(self, device):
        import triton
        import triton.language as tl

        from torch.utils.flop_counter import _FlopCounterMode, register_flop_formula

        @triton.jit
        def sin_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            out = tl.sin(x)
            tl.store(out_ptr + offsets, out, mask=mask)

        x = torch.randn(3, device=device)
        out = torch.empty(3, device=device)

        @register_flop_formula(sin_kernel)
        def compute_sin_kernel_flops(*args, **kwargs) -> int:
            # dummy implementation
            return 2

        def sin_grid(meta):
            return (triton.cdiv(3, meta["BLOCK_SIZE"]),)

        with FlopCounterMode() as m:
            torch.library.wrap_triton(sin_kernel)[sin_grid](x, out, 3, 256)

        self.assertExpectedInline(get_total_flops(m), """2""")

        # Now, wrap in a triton op and do the decomp
        @torch._library.triton.triton_op("mylib::sin_op", mutates_args=())
        def op() -> None:
            torch.library.wrap_triton(sin_kernel)[sin_grid](x, out, 3, 256)

        def op_decompose(mode, *args, **kwargs):
            with mode:
                torch.library.wrap_triton(sin_kernel)[sin_grid](x, out, 3, 256)

        torch.library.register_torch_dispatch(
            "mylib::sin_op", _FlopCounterMode, op_decompose
        )
        # Should now output 2 flops; previously would be 0
        with FlopCounterMode() as m2:
            torch.ops.mylib.sin_op()
        self.assertExpectedInline(get_total_flops(m2), """2""")

    @requires_triton()
    def test_flop_counter_custom_triton_op_two_kernels_manual_decomp(self, device):
        import triton
        import triton.language as tl

        from torch.utils.flop_counter import _FlopCounterMode, register_flop_formula

        @triton.jit
        def sin_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            out = tl.sin(x)
            tl.store(out_ptr + offsets, out, mask=mask)

        @triton.jit
        def cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            out = tl.cos(x)
            tl.store(out_ptr + offsets, out, mask=mask)

        x = torch.randn(3, device=device)
        out = torch.empty(3, device=device)

        @register_flop_formula(sin_kernel)
        def compute_sin_kernel_flops(*args, **kwargs) -> int:
            return 1

        @register_flop_formula(cos_kernel)
        def compute_cos_kernel_flops(*args, **kwargs) -> int:
            return 1

        def sin_grid(meta):
            return (triton.cdiv(3, meta["BLOCK_SIZE"]),)

        def cos_grid(meta):
            return (triton.cdiv(3, meta["BLOCK_SIZE"]),)

        with FlopCounterMode() as m:
            torch.library.wrap_triton(sin_kernel)[sin_grid](x, out, 3, 256)
            torch.library.wrap_triton(cos_kernel)[cos_grid](x, out, 3, 256)

        self.assertExpectedInline(get_total_flops(m), """2""")

        # Now, wrap in a triton op and do the decomp
        @torch._library.triton.triton_op("mylib::trig_op", mutates_args=())
        def trig_op() -> None:
            torch.library.wrap_triton(sin_kernel)[sin_grid](x, out, 3, 256)
            torch.library.wrap_triton(cos_kernel)[cos_grid](x, out, 3, 256)

        def op_decompose(mode, *args, **kwargs):
            with mode:
                torch.library.wrap_triton(sin_kernel)[sin_grid](x, out, 3, 256)
                torch.library.wrap_triton(cos_kernel)[cos_grid](x, out, 3, 256)

        # Simulate the decomposition of the triton op into its kernels
        # this takes place in aot_autograd, which is then seen for AC
        torch.library.register_torch_dispatch(
            "mylib::trig_op", _FlopCounterMode, op_decompose
        )

        # Should now output 2 flops; It is important that we compile
        # this function to aot_eager in order to decompose the triton
        # op into its kernels
        with FlopCounterMode() as m2:
            torch.ops.mylib.trig_op()
        self.assertExpectedInline(get_total_flops(m2), """2""")

    @requires_triton()
    @torch._functorch.config.patch("activation_memory_budget", 0.1)
    @torch._functorch.config.patch("activation_memory_budget_solver", "dp")
    @torch._functorch.config.patch("is_non_builtin_to_include", True)
    def test_flop_counter_custom_triton_op_two_kernels_auto_ac(self, device):
        import triton
        import triton.language as tl

        from torch.utils.flop_counter import register_flop_formula

        @triton.jit
        def sin_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            out = tl.sin(x)
            tl.store(out_ptr + offsets, out, mask=mask)

        @triton.jit
        def cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            out = tl.cos(x)
            tl.store(out_ptr + offsets, out, mask=mask)

        n_elements = int(1e7)
        x = torch.randn(n_elements, device=device, requires_grad=True)

        cos_flops_recorded, sin_flops_recorded = 0, 0

        @register_flop_formula(sin_kernel)
        def compute_sin_kernel_flops(*args, **kwargs) -> int:
            # dummy implementation
            nonlocal sin_flops_recorded
            sin_flops_recorded += 1
            return 1

        @register_flop_formula(cos_kernel)
        def compute_cos_kernel_flops(*args, **kwargs) -> int:
            # dummy implementation
            nonlocal cos_flops_recorded
            cos_flops_recorded += 1
            return 1

        def sin_grid(meta):
            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

        def cos_grid(meta):
            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

        @torch._library.triton.triton_op("mylib::trig_op", mutates_args=())
        def trig_op(x_inp: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x_inp)
            torch.library.wrap_triton(sin_kernel)[sin_grid](
                x_inp, output, n_elements, 256
            )
            torch.library.wrap_triton(cos_kernel)[cos_grid](
                x_inp, output, n_elements, 256
            )
            return output

        # Register a backward
        def trig_op_backward(ctx, grad_output):
            (out,) = ctx.saved_tensors
            return grad_output * out

        def trig_op_setup_context(ctx, inputs, output):
            ctx.save_for_backward(output)

        trig_op.register_autograd(trig_op_backward, setup_context=trig_op_setup_context)

        def fn(x_inp: torch.Tensor):
            y1 = torch.ops.mylib.trig_op(x_inp)
            y2 = torch.ops.mylib.trig_op(y1)
            y3 = torch.ops.mylib.trig_op(y2)
            return y3

        torch.compile(fn, backend="aot_eager_decomp_partition", fullgraph=True)(x)

        # Since we decompose, we will call the formula 3 times
        self.assertEqual(
            sin_flops_recorded,
            3,
            "Custom formula for sin_kernel not recorded during partitioning",
        )
        self.assertEqual(
            cos_flops_recorded,
            3,
            "Custom formula for cos_kernel not recorded during partitioning",
        )

    @requires_capabilities(Capability.dtype.fp8)
    def test_scaled_mm(self, device):
        dtype = e4m3_type
        with FlopCounterMode() as mode:
            torch._scaled_mm(
                torch.randn((3 * 16, 5 * 16), device=device).to(dtype),
                torch.randn((7 * 16, 5 * 16), device=device).to(dtype).t(),
                scale_a=torch.ones((), device=device),
                scale_b=torch.ones((), device=device),
                out_dtype=torch.bfloat16,
            )

        self.assertExpectedInline(get_total_flops(mode), """860160""")

    @requires_capabilities(Capability.attention.flash_attention)
    def test_sdpa_gqa(self, device):
        """Test flop counting for grouped-query attention (GQA)."""
        batch_size = 2
        n_heads_q = 32
        n_heads_kv = 8
        seq_len = 128
        head_dim = 64
        dtype = torch.float16

        query = torch.randn(
            batch_size,
            n_heads_q,
            seq_len,
            head_dim,
            device=device,
            dtype=dtype,
        )
        key = torch.randn(
            batch_size,
            n_heads_kv,
            seq_len,
            head_dim,
            device=device,
            dtype=dtype,
        )
        value = torch.randn(
            batch_size,
            n_heads_kv,
            seq_len,
            head_dim,
            device=device,
            dtype=dtype,
        )

        mode = FlopCounterMode()
        with mode:
            out = F.scaled_dot_product_attention(
                query, key, value, dropout_p=0, is_causal=True, enable_gqa=True
            )
        gqa_flops = int(get_total_flops(mode))

        # Compare with MHA (KV heads expanded to match Q heads)
        key_expanded = key.repeat_interleave(n_heads_q // n_heads_kv, dim=1)
        value_expanded = value.repeat_interleave(n_heads_q // n_heads_kv, dim=1)
        mode_mha = FlopCounterMode()
        with mode_mha:
            out_mha = F.scaled_dot_product_attention(
                query,
                key_expanded,
                value_expanded,
                dropout_p=0,
                is_causal=True,
            )
        mha_flops = int(get_total_flops(mode_mha))

        # GQA flops should equal MHA flops (kernel broadcasts KV heads)
        self.assertEqual(gqa_flops, mha_flops)
        self.assertTrue(gqa_flops > 0)

    @skipIfCppFakeTensor("no nested tensor support")
    @requires_capabilities(
        Capability.attention.flash_attention,
        Capability.attention.mem_efficient_attention,
    )
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/3093")
    def test_sdpa_nested_tensor(self, device):
        def get_flops(q, k, v, backend, with_backward=False):
            mode = FlopCounterMode()

            backend = {
                "math": SDPBackend.MATH,
                "flash": SDPBackend.FLASH_ATTENTION,
                "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
            }[backend]

            with sdpa_kernel(backend), mode:
                out = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0, is_causal=True
                )
                if with_backward:
                    if out.is_nested:
                        out.values().sum().backward()
                    else:
                        out.sum().backward()

            return int(get_total_flops(mode))

        def get_nested_inputs(
            batch_size,
            n_heads,
            max_seq_len_q,
            max_seq_len_k,
            head_dim,
            head_dim_v,
            dtype,
        ):
            q_lengths = torch.tensor(
                [
                    max_seq_len_q // 4,
                    max_seq_len_q // 4 * 2,
                    max_seq_len_q // 4 * 3,
                    max_seq_len_q // 4 * 4,
                ]
            )
            k_lengths = torch.tensor(
                [
                    max_seq_len_k // 4,
                    max_seq_len_k // 4 * 2,
                    max_seq_len_k // 4 * 3,
                    max_seq_len_k // 4 * 4,
                ]
            )
            q_offsets, k_offsets = (
                torch.cat((torch.tensor([0]), torch.cumsum(lengths, dim=0))).to(device)
                for lengths in (q_lengths, k_lengths)
            )
            q_values = torch.randn(
                q_offsets[-1],
                head_dim * n_heads,
                dtype=dtype,
                requires_grad=True,
                device=device,
            )
            k_values = torch.randn(
                k_offsets[-1],
                head_dim * n_heads,
                dtype=dtype,
                requires_grad=True,
                device=device,
            )
            v_values = torch.randn(
                k_offsets[-1],
                head_dim_v * n_heads,
                dtype=dtype,
                requires_grad=True,
                device=device,
            )

            q = torch.nested.nested_tensor_from_jagged(q_values, q_offsets)
            k = torch.nested.nested_tensor_from_jagged(k_values, k_offsets)
            v = torch.nested.nested_tensor_from_jagged(v_values, k_offsets)

            q = q.view(batch_size, -1, n_heads, head_dim).transpose(1, 2)
            k = k.view(batch_size, -1, n_heads, head_dim).transpose(1, 2)
            v = v.view(batch_size, -1, n_heads, head_dim_v).transpose(1, 2)

            return q, k, v

        def get_dense_flops(q, k, v, backend, with_backward=False):
            def split_tensor(x):
                return (
                    y.unsqueeze(0).transpose(1, 2).detach().requires_grad_(True)
                    for y in x.transpose(1, 2).unbind(0)
                )

            q_tensors = split_tensor(q)
            k_tensors = split_tensor(k)
            v_tensors = split_tensor(v)

            flops = 0
            for q_i, k_i, v_i in zip(q_tensors, k_tensors, v_tensors):
                flops += get_flops(
                    q_i, k_i, v_i, backend=backend, with_backward=with_backward
                )

            return flops

        uniform_config = {
            "batch_size": 4,
            "n_heads": 8,
            "max_seq_len_q": 128,
            "max_seq_len_k": 128,
            "head_dim": 64,
            "head_dim_v": 64,
            "dtype": torch.float16,
        }

        # max_seq_len_q != max_seq_len_k doesn't work for flash attention with dense tensors.
        differing_config = {
            "batch_size": 4,
            "n_heads": 8,
            "max_seq_len_q": 128,
            "max_seq_len_k": 256,
            "head_dim": 64,
            "head_dim_v": 64,
            "dtype": torch.float16,
        }

        self.assertEqual(
            get_dense_flops(
                *get_nested_inputs(**uniform_config),
                backend="flash",
                with_backward=False,
            ),
            get_flops(
                *get_nested_inputs(**uniform_config),
                backend="flash",
                with_backward=False,
            ),
        )
        self.assertEqual(
            get_dense_flops(
                *get_nested_inputs(**uniform_config),
                backend="mem_efficient",
                with_backward=False,
            ),
            get_flops(
                *get_nested_inputs(**uniform_config),
                backend="mem_efficient",
                with_backward=False,
            ),
        )
        self.assertEqual(
            get_dense_flops(
                *get_nested_inputs(**differing_config),
                backend="mem_efficient",
                with_backward=False,
            ),
            get_flops(
                *get_nested_inputs(**differing_config),
                backend="mem_efficient",
                with_backward=False,
            ),
        )

        self.assertEqual(
            get_dense_flops(
                *get_nested_inputs(**uniform_config),
                backend="flash",
                with_backward=True,
            ),
            get_flops(
                *get_nested_inputs(**uniform_config),
                backend="flash",
                with_backward=True,
            ),
        )
        self.assertEqual(
            get_dense_flops(
                *get_nested_inputs(**uniform_config),
                backend="mem_efficient",
                with_backward=True,
            ),
            get_flops(
                *get_nested_inputs(**uniform_config),
                backend="mem_efficient",
                with_backward=True,
            ),
        )
        self.assertEqual(
            get_dense_flops(
                *get_nested_inputs(**differing_config),
                backend="mem_efficient",
                with_backward=True,
            ),
            get_flops(
                *get_nested_inputs(**differing_config),
                backend="mem_efficient",
                with_backward=True,
            ),
        )

    @requires_capabilities(Capability.attention.flash_attention)
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/2853")
    def test_nested_attention_fake_tensors(self, device):
        x = torch.randn(123, 4, 16, device=device, dtype=torch.bfloat16)
        offsets = torch.tensor([0, 30, 60, 90, 123], device=device)
        max_seqlen = 40
        with FakeTensorMode() as fake_mode:
            fake_x = fake_mode.from_tensor(x)
            fake_offsets = fake_mode.from_tensor(offsets)

            with FlopCounterMode() as fake_flop_counter_mode:
                torch.ops.aten._flash_attention_forward(
                    fake_x,
                    fake_x,
                    fake_x,
                    fake_offsets,
                    fake_offsets,
                    max_seqlen,
                    max_seqlen,
                    0.0,
                    False,
                    False,
                )

        dense_x = torch.randn(4, 40, 4, 16, dtype=torch.bfloat16, device=device)

        with FlopCounterMode() as real_flop_counter_mode:
            torch.ops.aten._flash_attention_forward(
                dense_x,
                dense_x,
                dense_x,
                None,
                None,
                max_seqlen,
                max_seqlen,
                0.0,
                False,
                False,
            )

        self.assertEqual(
            int(get_total_flops(fake_flop_counter_mode)),
            int(get_total_flops(real_flop_counter_mode)),
        )

    @requires_capabilities(Capability.attention.flash_attention)
    @skipXPUIf(True, "https://github.com/intel/torch-xpu-ops/issues/2853")
    def test_varlen_attn(self, device):
        import torch.nn.attention.varlen

        n_heads = 8
        head_dim = 64
        dtype = torch.float16
        seq_lens = [128, 64]
        total_tokens = sum(seq_lens)
        cu_seqs = torch.tensor(
            [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
            dtype=torch.int32,
            device=device,
        )
        max_s = max(seq_lens)

        query = torch.randn(
            total_tokens,
            n_heads,
            head_dim,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        key = torch.randn(
            total_tokens,
            n_heads,
            head_dim,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        value = torch.randn(
            total_tokens,
            n_heads,
            head_dim,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )

        mode = FlopCounterMode()
        with mode:
            out, _, _ = torch.ops.torch_attn._varlen_attn(
                query,
                key,
                value,
                cu_seqs,
                cu_seqs,
                max_s,
                max_s,
                is_causal=True,
            )
        fw_flops = int(get_total_flops(mode))
        expected_fw = sum(
            sdpa_flop_count(
                (1, n_heads, s, head_dim),
                (1, n_heads, s, head_dim),
                (1, n_heads, s, head_dim),
            )
            for s in seq_lens
        )
        self.assertEqual(fw_flops, expected_fw)
        # 2 bmms per sequence, each 2*h*s*d*s; total = 2048*(128^2 + 64^2) = 41943040
        self.assertExpectedInline(str(fw_flops), """41943040""")

        mode_bw = FlopCounterMode()
        with mode_bw:
            out, _, _ = torch.ops.torch_attn._varlen_attn(
                query,
                key,
                value,
                cu_seqs,
                cu_seqs,
                max_s,
                max_s,
                is_causal=True,
            )
            out.sum().backward()
        fw_bw_flops = int(get_total_flops(mode_bw))
        # fw=2 bmms, bw=5 bmms (flash recomputes scores), fw+bw = fw * 7/2
        self.assertEqual(fw_bw_flops, fw_flops * 7 // 2)
        self.assertExpectedInline(str(fw_bw_flops), """146800640""")


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "torchdynamo doesn't work with __torch_dispatch__ right now"
)
class TestFlopCounterCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION
        or not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION
        or not PLATFORM_SUPPORTS_CUDNN_ATTENTION,
        "Does not support all SDPA backends (pre-SM80 hardware on CUDA)",
    )
    def test_sdpa(self, device):
        batch_size = 4
        n_heads = 8
        seq_len_q = 128
        seq_len_k = 256
        head_dim = 64
        head_dim_v = 64
        dtype = torch.float16

        torch.manual_seed(0)

        def get_flops(
            batch_size,
            n_heads,
            seq_len_q,
            seq_len_k,
            head_dim,
            head_dim_v,
            dtype,
            backend,
            with_backward=False,
        ):
            query = torch.randn(
                batch_size,
                n_heads,
                seq_len_q,
                head_dim,
                device=device,
                dtype=dtype,
                requires_grad=True,
            )
            key = torch.randn(
                batch_size,
                n_heads,
                seq_len_k,
                head_dim,
                device=device,
                dtype=dtype,
                requires_grad=True,
            )
            value = torch.randn(
                batch_size,
                n_heads,
                seq_len_k,
                head_dim_v,
                device=device,
                dtype=dtype,
                requires_grad=True,
            )

            backend = {
                "math": SDPBackend.MATH,
                "flash": SDPBackend.FLASH_ATTENTION,
                "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
                "cudnn": SDPBackend.CUDNN_ATTENTION,
            }[backend]

            mode = FlopCounterMode()
            with sdpa_kernel(backend), mode:
                out = F.scaled_dot_product_attention(
                    query, key, value, dropout_p=0, is_causal=True
                )
                if with_backward:
                    out.sum().backward()
            return int(get_total_flops(mode))

        # Sets seq_len_q == seq_len_k and dim_q == dim_v
        run_uniform_flops = functools.partial(
            get_flops,
            batch_size,
            n_heads,
            seq_len_q,
            seq_len_q,
            head_dim,
            head_dim,
            dtype,
        )

        flops = [
            run_uniform_flops(backend, with_backward=False)
            for backend in ["math", "flash", "mem_efficient", "cudnn"]
        ]
        flops_fw_math, flops_fw_flash, flops_fw_efficient, flops_fw_cudnn = flops
        self.assertEqual(flops_fw_math, flops_fw_flash)
        self.assertEqual(flops_fw_math, flops_fw_efficient)
        self.assertEqual(flops_fw_math, flops_fw_cudnn)

        self.assertExpectedInline(str(flops_fw_math), """134217728""")

        flops = [
            run_uniform_flops(backend, with_backward=True)
            for backend in ["math", "flash", "mem_efficient", "cudnn"]
        ]
        (
            flops_fw_bw_math,
            flops_fw_bw_flash,
            flops_fw_bw_efficient,
            flops_fw_bw_cudnn,
        ) = flops
        self.assertEqual(flops_fw_math * 3, flops_fw_bw_math)
        self.assertEqual(flops_fw_math * 7 // 2, flops_fw_bw_flash)
        self.assertEqual(flops_fw_bw_flash, flops_fw_bw_efficient)
        self.assertEqual(flops_fw_bw_flash, flops_fw_bw_cudnn)

        run_nonuniform_flops = functools.partial(
            get_flops,
            batch_size,
            n_heads,
            seq_len_q,
            seq_len_k,
            head_dim,
            head_dim_v,
            dtype,
        )
        # Flash does not support non-uniform attention, i.e. seq_len_q != seq_len_k or dim_q != dim_v"
        non_uniform_backends = ["math", "mem_efficient"]
        flops = [
            run_nonuniform_flops(backend, with_backward=False)
            for backend in non_uniform_backends
        ]
        flops_fw_math, flops_fw_efficient = flops
        self.assertEqual(flops_fw_math, flops_fw_efficient)

        self.assertExpectedInline(str(flops_fw_math), """268435456""")

        flops = [
            run_nonuniform_flops(backend, with_backward=True)
            for backend in non_uniform_backends
        ]
        flops_fw_bw_math, flops_fw_bw_efficient = flops
        self.assertExpectedInline(str(flops_fw_bw_math), """805306368""")
        self.assertExpectedInline(str(flops_fw_bw_efficient), """939524096""")


class TestFlexAttentionEstimation(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_flex_attention_flop_registration(self):
        """flex_attention HOPs are registered in flop_registry and recognized as compute nodes."""
        from torch._inductor.fx_passes.overlap_scheduling import is_compute_node
        from torch.utils.flop_counter import flop_registry

        # Registered in flop_registry like sdpa
        self.assertIn(torch.ops.higher_order.flex_attention, flop_registry)
        self.assertIn(torch.ops.higher_order.flex_attention_backward, flop_registry)

        # GQA: 16 query heads, 4 kv heads
        q_shape = (2, 16, 1024, 64)
        k_shape = (2, 4, 1024, 64)
        v_shape = (2, 4, 1024, 64)

        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        q.meta["val"] = torch.randn(*q_shape, device="meta", dtype=torch.bfloat16)
        k.meta["val"] = torch.randn(*k_shape, device="meta", dtype=torch.bfloat16)
        v.meta["val"] = torch.randn(*v_shape, device="meta", dtype=torch.bfloat16)

        fwd = graph.call_function(torch.ops.higher_order.flex_attention, args=(q, k, v))
        # Realistic output: (out_bf16, logsumexp_fp32, max_scores_fp32)
        fwd.meta["val"] = (
            torch.randn(*q_shape, device="meta", dtype=torch.bfloat16),
            torch.randn(
                q_shape[0], q_shape[1], q_shape[2], device="meta", dtype=torch.float32
            ),
            torch.randn(
                q_shape[0], q_shape[1], q_shape[2], device="meta", dtype=torch.float32
            ),
        )
        mm = graph.call_function(torch.ops.aten.mm.default, args=(q, q))

        # is_compute_node recognizes flex_attention alongside mm
        self.assertTrue(is_compute_node(fwd))
        self.assertTrue(is_compute_node(mm))
        self.assertFalse(is_compute_node(q))

        # Flops match sdpa_flop_count
        fwd_flops = flop_registry[torch.ops.higher_order.flex_attention](
            q.meta["val"], k.meta["val"], v.meta["val"], out_val=fwd.meta["val"]
        )
        expected_flops = sdpa_flop_count(q_shape, k_shape, v_shape)
        self.assertEqual(fwd_flops, expected_flops)

    def test_sparsity_hint_annotate_propagates(self):
        """fx_traceback.annotate propagates sparsity_hint to flex_attention node."""
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.traceback import annotate, preserve_node_meta
        from torch.nn.attention.flex_attention import flex_attention

        class M(torch.nn.Module):
            def forward(self, q, k, v):
                with annotate({"sparsity_hint": 0.9}):
                    return flex_attention(q, k, v)

        with FakeTensorMode():
            q = torch.randn(1, 8, 64, 64, device="cpu", dtype=torch.bfloat16)
            with preserve_node_meta():
                ep = torch.export.export(M(), (q, q, q), strict=False)

        flex_node = next(
            (
                n
                for n in ep.graph.nodes
                if n.op == "call_function" and "flex_attention" in str(n.target)
            ),
            None,
        )
        self.assertIsNotNone(flex_node)
        custom = flex_node.meta.get("custom", {})
        self.assertIn("sparsity_hint", custom)
        self.assertAlmostEqual(custom["sparsity_hint"], 0.9)

    def test_sparsity_hint_affects_flex_attention_flops(self):
        """sparsity_hint via annotate reduces flex_attention flop count."""
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.traceback import annotate, preserve_node_meta
        from torch.nn.attention.flex_attention import flex_attention
        from torch.utils._pytree import tree_map

        class Dense(torch.nn.Module):
            def forward(self, q, k, v):
                return flex_attention(q, k, v)

        class Sparse(torch.nn.Module):
            def forward(self, q, k, v):
                with annotate({"sparsity_hint": 0.5}):
                    return flex_attention(q, k, v)

        with FakeTensorMode():
            q = torch.randn(1, 8, 64, 64, device="cpu", dtype=torch.bfloat16)
            with preserve_node_meta():
                dense_ep = torch.export.export(Dense(), (q, q, q), strict=False)
                sparse_ep = torch.export.export(Sparse(), (q, q, q), strict=False)

        def find_flex(graph):
            return next(
                (
                    n
                    for n in graph.nodes
                    if n.op == "call_function" and "flex_attention" in str(n.target)
                ),
                None,
            )

        dense_node = find_flex(dense_ep.graph)
        sparse_node = find_flex(sparse_ep.graph)
        self.assertIsNotNone(dense_node)
        self.assertIsNotNone(sparse_node)

        def get_flops(node):
            from torch._inductor.fx_passes.overlap_scheduling import (
                _get_flop_registry_key,
            )

            def _get_val(n):
                return n.meta.get("val") if isinstance(n, torch.fx.Node) else n

            args = tree_map(_get_val, node.args)
            kwargs = tree_map(_get_val, node.kwargs)
            out = _get_val(node)
            flop_key = _get_flop_registry_key(node.target)
            self.assertIsNotNone(flop_key)
            flop_func = torch.utils.flop_counter.flop_registry[flop_key]
            return flop_func(*args, **kwargs, out_val=out, _node_meta=node.meta)

        dense_flops = get_flops(dense_node)
        sparse_flops = get_flops(sparse_node)
        self.assertGreater(dense_flops, 0)
        self.assertEqual(sparse_flops, dense_flops // 2)


class TestFlexAttentionEstimationDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @xfailIfNoAcceleratorTriton
    def test_flex_attention_roofline_estimate(self, device):
        """estimate_roofline_runtime_ms works for flex_attention with mixed-dtype output."""
        from torch._inductor.fx_passes.overlap_scheduling import (
            estimate_roofline_runtime_ms,
        )

        # estimate_roofline_runtime_ms takes no device argument - it queries real
        # tflops/DRAM bandwidth for torch.accelerator.current_accelerator(), so only
        # that device is actually measured.
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is None or accelerator.type != torch.device(device).type:
            self.skipTest(f"roofline estimate measures {accelerator}, not {device}")

        q_shape = (2, 16, 1024, 64)
        k_shape = (2, 4, 1024, 64)
        v_shape = (2, 4, 1024, 64)

        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        v = graph.placeholder("v")
        q.meta["val"] = torch.randn(*q_shape, device="meta", dtype=torch.bfloat16)
        k.meta["val"] = torch.randn(*k_shape, device="meta", dtype=torch.bfloat16)
        v.meta["val"] = torch.randn(*v_shape, device="meta", dtype=torch.bfloat16)

        fwd = graph.call_function(torch.ops.higher_order.flex_attention, args=(q, k, v))
        fwd.meta["val"] = (
            torch.randn(*q_shape, device="meta", dtype=torch.bfloat16),
            torch.randn(
                q_shape[0], q_shape[1], q_shape[2], device="meta", dtype=torch.float32
            ),
            torch.randn(
                q_shape[0], q_shape[1], q_shape[2], device="meta", dtype=torch.float32
            ),
        )

        est_ms = estimate_roofline_runtime_ms(fwd)
        self.assertGreater(est_ms, 0.0)


_flex_global_bias = torch.randn(128, requires_grad=True)


def _global_bias_score_mod(score, b, h, q_idx, kv_idx):
    return score + _flex_global_bias[kv_idx]


class _MockHOP(HigherOrderOperator):
    """Minimal HOP that dispatches through super().__call__() like real HOPs."""

    def __init__(self, name, impl):
        super().__init__(name)
        self.py_impl(torch._C.DispatchKey.CPU)(impl)
        self.py_autograd_impl(autograd_not_implemented(self, deferred_error=True))

    def __call__(self, x):
        return super().__call__(x)


# HOPs register into a process-global registry and cannot be unregistered, so
# they are created once at module scope to keep in-process re-runs working.
_unregistered_hop = _MockHOP("mock_unregistered_hop_for_flop_test", lambda x: x * 2)
_tuple_hop = _MockHOP("mock_tuple_hop_registered", lambda x: (x * 2, x.sum(), x.max()))
_inner_mm_hop = _MockHOP("mock_inner_mm_hop", lambda x: torch.mm(x, x))


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "torchdynamo doesn't work with __torch_dispatch__ right now"
)
class TestSkipUnsupported(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_custom_op_not_tracked_by_default(self):
        """Custom ops without a formula execute and count 0 FLOPs by default."""
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            lib.define("unregistered_op(Tensor x) -> Tensor")
            lib.impl("unregistered_op", lambda x: x * 2, "CompositeExplicitAutograd")

            x = torch.randn(10, 10)
            with FlopCounterMode() as mode:
                result = torch.ops.mylib.unregistered_op(x)

            self.assertEqual(result, x * 2)
        self.assertEqual(mode.get_total_flops(), 0)
        self.assertEqual(len(mode.get_unsupported_ops()), 0)

    def test_custom_op_not_tracked_with_skip_enabled(self):
        """skip_unsupported only affects HOPs: regular ops without formulas
        execute, count 0 FLOPs, and are neither tracked nor warned about."""
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            lib.define("unregistered_op2(Tensor x) -> Tensor")
            lib.impl("unregistered_op2", lambda x: x * 2, "CompositeExplicitAutograd")

            x = torch.randn(10, 10)
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                with FlopCounterMode(skip_unsupported=True) as mode:
                    result = torch.ops.mylib.unregistered_op2(x)

            self.assertEqual(result, x * 2)
        self.assertEqual(mode.get_total_flops(), 0)
        self.assertEqual(len(mode.get_unsupported_ops()), 0)
        self.assertFalse(any("FLOP formula" in str(w.message) for w in ws))

    def test_skip_unsupported_unknown_hop(self):
        """Unknown HOPs execute, warn, and are tracked when skip_unsupported=True."""
        from torch.utils.flop_counter import flop_registry

        self.assertNotIn(_unregistered_hop, flop_registry)

        x = torch.randn(4, 4)
        expected = x * 2

        with self.assertWarnsRegex(
            UserWarning, "does not have a registered FLOP formula"
        ):
            with FlopCounterMode(skip_unsupported=True) as mode:
                result = _unregistered_hop(x)

        self.assertEqual(result, expected)
        self.assertEqual(mode.get_total_flops(), 0)
        self.assertEqual(
            mode.get_unsupported_ops()["mock_unregistered_hop_for_flop_test"], 1
        )

    def test_skip_unsupported_multiple_calls(self):
        """The unsupported ops counter tracks each call."""
        x = torch.randn(4, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FlopCounterMode(skip_unsupported=True) as mode:
                for _ in range(5):
                    _unregistered_hop(x)

        self.assertEqual(
            mode.get_unsupported_ops()["mock_unregistered_hop_for_flop_test"], 5
        )

    def test_skip_unsupported_with_mixed_ops(self):
        """Supported ops are counted while unknown HOPs are skipped and tracked."""
        x = torch.randn(4, 5)
        y = torch.randn(5, 6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FlopCounterMode(skip_unsupported=True) as mode:
                torch.mm(x, y)
                _unregistered_hop(torch.randn(4, 4))

        self.assertEqual(mode.get_total_flops(), 240)  # 4 * 6 * 2 * 5
        self.assertEqual(
            mode.get_unsupported_ops()["mock_unregistered_hop_for_flop_test"], 1
        )

    def test_get_unsupported_ops_returns_copy(self):
        """Mutating the returned Counter must not affect the mode's state."""
        x = torch.randn(4, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FlopCounterMode(skip_unsupported=True) as mode:
                _unregistered_hop(x)

        mode.get_unsupported_ops().clear()
        self.assertEqual(len(mode.get_unsupported_ops()), 1)

    def test_skipped_hop_inner_flops_not_counted(self):
        """FLOPs inside a skipped HOP are not counted (docstring contract).

        This guards against accidentally counting inner work when a HOP is
        skipped. The HOP's torch.mm would add FLOPs if the exclusion broke.
        """
        x = torch.randn(4, 5)
        y = torch.randn(5, 6)
        z = torch.randn(5, 5)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FlopCounterMode(skip_unsupported=True) as mode:
                torch.mm(x, y)  # external: 4 * 6 * 2 * 5 = 240 FLOPs
                _inner_mm_hop(z)  # skipped HOP with inner mm (5 * 5 * 2 * 5 = 250)

        # Only external mm counted; inner mm inside skipped HOP excluded
        self.assertEqual(mode.get_total_flops(), 240)
        self.assertEqual(mode.get_unsupported_ops()["mock_inner_mm_hop"], 1)

    @unittest.skipIf(
        TEST_WITH_CROSSREF,
        "NotImplemented return raises under active TorchFunctionMode",
    )
    def test_unknown_hop_without_skip_returns_not_implemented(self):
        """With skip_unsupported=False (default), the mode returns NotImplemented
        for unknown HOPs (pre-existing dispatch behavior). This is the failure
        mode that skip_unsupported=True addresses."""
        x = torch.randn(4, 4)

        with FlopCounterMode() as mode:
            result = _unregistered_hop(x)

        self.assertIs(result, NotImplemented)
        self.assertEqual(len(mode.get_unsupported_ops()), 0)

    def test_flex_attention_hop_end_to_end(self):
        """The flex_attention HOP executes under FlopCounterMode and its FLOPs
        are counted via the registered formula (registered-HOP dispatch path)."""
        from torch.nn.attention.flex_attention import (
            _create_empty_block_mask,
            _identity,
        )

        q = torch.randn(2, 4, 128, 64)
        k = torch.randn(2, 4, 128, 64)
        v = torch.randn(2, 4, 128, 64)
        block_mask = _create_empty_block_mask(q, k)

        with FlopCounterMode() as mode:
            out = torch.ops.higher_order.flex_attention(
                q, k, v, _identity, block_mask.as_tuple(), 0.125, {}
            )

        self.assertIsInstance(out, tuple)
        self.assertEqual(out[0].shape, q.shape)
        self.assertEqual(
            mode.get_total_flops(), sdpa_flop_count(q.shape, k.shape, v.shape)
        )
        self.assertEqual(len(mode.get_unsupported_ops()), 0)

    def test_flex_attention_hop_backward_end_to_end(self):
        """flex_attention_backward takes the executing branch and counts Bkv=1 as Bq."""
        from torch.nn.attention.flex_attention import (
            _create_empty_block_mask,
            _identity,
        )

        q = torch.randn(4, 4, 128, 64, requires_grad=True)
        k = torch.randn(1, 4, 128, 64, requires_grad=True)
        v = torch.randn(1, 4, 128, 64, requires_grad=True)
        block_mask = _create_empty_block_mask(q, k)

        with FlopCounterMode() as mode:
            out = torch.ops.higher_order.flex_attention(
                q, k, v, _identity, block_mask.as_tuple(), 0.125, {}
            )
            out[0].sum().backward()

        self.assertIsInstance(out, tuple)
        self.assertEqual(out[0].shape, q.shape)
        self.assertIsNotNone(q.grad)
        self.assertIsNotNone(k.grad)
        self.assertIsNotNone(v.grad)
        kv = (4, *k.shape[1:])
        fwd = sdpa_flop_count(q.shape, kv, kv)
        bwd = sdpa_backward_flop_count(q.shape, q.shape, kv, kv)
        self.assertEqual(mode.get_total_flops(), fwd + bwd)
        self.assertEqual(len(mode.get_unsupported_ops()), 0)

    def test_registered_hop_returns_output_not_none(self):
        """Registered HOPs return their actual output. Guards against the bug
        where _handle_higher_order_ops passed None to _count_flops instead of
        the HOP's return value, breaking tuple-returning HOPs like
        flex_attention."""
        from torch.utils.flop_counter import flop_registry, register_flop_formula

        @register_flop_formula(_tuple_hop, get_raw=True)
        def mock_hop_flops(*args, out_val=None, **kwargs):
            return 100

        self.addCleanup(lambda: flop_registry.pop(_tuple_hop, None))
        self.assertIn(_tuple_hop, flop_registry)

        x = torch.randn(4, 4)

        with FlopCounterMode() as mode:
            result = _tuple_hop(x)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
        out, _, _ = result
        self.assertEqual(out, x * 2)
        self.assertEqual(mode.get_total_flops(), 100)

    def test_registered_formula_wins_over_decompose(self):
        """A CompositeImplicitAutograd op reached below autograd (inference_mode)
        uses its registered formula instead of decomposing."""
        from torch.utils.flop_counter import flop_registry, register_flop_formula

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            lib.define("double_mm(Tensor x) -> Tensor")
            lib.impl("double_mm", lambda x: torch.mm(x, x), "CompositeImplicitAutograd")

            op = torch.ops.mylib.double_mm

            @register_flop_formula(op)
            def double_mm_flops(x_shape, out_shape=None, **kwargs):
                return 999

            self.addCleanup(lambda: flop_registry.pop(op, None))

            x = torch.randn(5, 5)
            with torch.inference_mode(), FlopCounterMode() as mode:
                op(x)

        self.assertEqual(mode.get_total_flops(), 999)


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "torchdynamo doesn't work with __torch_dispatch__ right now"
)
class TestSkipUnsupportedDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @requires_triton()
    def test_triton_skip_unsupported(self, device):
        """Unregistered Triton kernels execute and are tracked with skip_unsupported=True."""
        import triton
        import triton.language as tl

        @triton.jit
        def cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            out = tl.cos(x)
            tl.store(out_ptr + offsets, out, mask=mask)

        x = torch.randn(3, device=device)
        out = torch.full((3,), float("nan"), device=device)
        expected = torch.cos(x)

        def cos_grid(meta):
            return (triton.cdiv(3, meta["BLOCK_SIZE"]),)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with FlopCounterMode(skip_unsupported=True) as mode:
                torch.library.wrap_triton(cos_kernel)[cos_grid](x, out, 3, 256)

        self.assertEqual(out, expected)
        self.assertEqual(mode.get_total_flops(), 0)
        self.assertEqual(mode.get_unsupported_ops()["cos_kernel"], 1)
        self.assertTrue(any("cos_kernel" in str(warning.message) for warning in w))

    @requires_triton()
    def test_triton_registered_kernel_executes_with_skip_unsupported(self, device):
        """Registered Triton kernels execute (not just count) with skip_unsupported=True."""
        import triton
        import triton.language as tl

        from torch.utils.flop_counter import flop_registry, register_flop_formula

        @triton.jit
        def sin_kernel_skip(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask)
            out = tl.sin(x)
            tl.store(out_ptr + offsets, out, mask=mask)

        @register_flop_formula(sin_kernel_skip)
        def sin_kernel_skip_flops(*args, **kwargs) -> int:
            return 2

        self.addCleanup(lambda: flop_registry.pop(sin_kernel_skip, None))

        x = torch.randn(3, device=device)
        out = torch.full((3,), float("nan"), device=device)

        def grid(meta):
            return (triton.cdiv(3, meta["BLOCK_SIZE"]),)

        with FlopCounterMode(skip_unsupported=True) as mode:
            torch.library.wrap_triton(sin_kernel_skip)[grid](x, out, 3, 256)

        self.assertEqual(out, torch.sin(x))
        self.assertEqual(mode.get_total_flops(), 2)
        self.assertEqual(len(mode.get_unsupported_ops()), 0)


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "torchdynamo doesn't work with __torch_dispatch__ right now"
)
class TestFlexAttentionPublicAPI(TestCase):
    """Public flex_attention API under dispatch modes, and Bkv=1 flop formulas."""

    hw_classification = HardwareClassification.GENERIC

    def test_flex_attention_public_api_end_to_end(self):
        """The call from issue #134385 runs and counts FLOPs under FlopCounterMode."""
        from torch.nn.attention.flex_attention import flex_attention

        q = torch.randn(2, 4, 128, 64)
        k = torch.randn(2, 4, 128, 64)
        v = torch.randn(2, 4, 128, 64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FlopCounterMode() as mode:
                out = flex_attention(q, k, v)

        self.assertEqual(out.shape, q.shape)
        self.assertEqual(
            mode.get_total_flops(), sdpa_flop_count(q.shape, k.shape, v.shape)
        )
        self.assertEqual(len(mode.get_unsupported_ops()), 0)

    def test_flex_attention_broadcast_kv_batch(self):
        """Bkv=1 broadcast counts as expanded KV, including with GQA."""
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        q = torch.randn(4, 8, 128, 64)
        k = torch.randn(1, 2, 128, 64)
        v = torch.randn(1, 2, 128, 64)
        block_mask = create_block_mask(
            lambda b, h, qi, ki: qi >= ki, 4, 8, 128, 128, device="cpu"
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FlopCounterMode() as mode:
                flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)

        kv = (4, *k.shape[1:])
        self.assertEqual(mode.get_total_flops(), sdpa_flop_count(q.shape, kv, kv))
        self.assertEqual(len(mode.get_unsupported_ops()), 0)

    def test_flex_attention_flop_formula_unbacked_batch(self):
        """The formula must not guard on an unbacked batch size."""
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        from torch.utils.flop_counter import flop_registry

        fwd_formula = flop_registry[torch.ops.higher_order.flex_attention]
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            b = shape_env.create_unbacked_symint()
            q = torch.empty(b, 4, 128, 64)
            k = torch.empty(b, 4, 128, 64)
            k1 = torch.empty(1, 4, 128, 64)
            expected = sdpa_flop_count(q.shape, k.shape, k.shape)
            self.assertEqual(fwd_formula(q, k, k), expected)
            self.assertEqual(fwd_formula(q, k1, k1), expected)

    def test_flex_attention_flash_backend_lse(self):
        """Uncompiled lse is natural log with BACKEND=FLASH, with or without a mode."""
        from torch.nn.attention.flex_attention import AuxRequest, flex_attention

        q = torch.randn(2, 4, 128, 64)
        k = torch.randn(2, 4, 128, 64)
        v = torch.randn(2, 4, 128, 64)
        kernel_options = {"BACKEND": "FLASH"}
        expected = torch.logsumexp((q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5, -1)

        for mode in (contextlib.nullcontext(), FlopCounterMode()):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with mode:
                    _, aux = flex_attention(
                        q,
                        k,
                        v,
                        kernel_options=kernel_options,
                        return_aux=AuxRequest(lse=True),
                    )
            self.assertEqual(aux.lse, expected)

    def test_flex_attention_flash_backend_lse_traced(self):
        """lse is natural log when FLASH is traced by export or make_fx."""
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.nn.attention.flex_attention import AuxRequest, flex_attention

        class Attention(torch.nn.Module):
            def forward(self, q, k, v):
                kernel_options = {"BACKEND": "FLASH"}
                aux_request = AuxRequest(lse=True)
                _, aux = flex_attention(
                    q, k, v, kernel_options=kernel_options, return_aux=aux_request
                )
                return aux.lse

        q = torch.randn(2, 4, 128, 64)
        k = torch.randn(2, 4, 128, 64)
        v = torch.randn(2, 4, 128, 64)
        expected = torch.logsumexp((q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5, -1)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exported = torch.export.export(Attention(), (q, k, v), strict=False)
            traced = make_fx(Attention())(q, k, v)
        self.assertEqual(exported.module()(q, k, v), expected)
        self.assertEqual(traced(q, k, v), expected)

    def test_flex_attention_warns_for_global_score_mod_capture(self):
        """A global tensor in score_mod cannot be lifted on the eager path, so it
        warns; closure and attribute captures are lifted and do not."""
        import torch.nn.attention.flex_attention as fa
        from torch.nn.attention.flex_attention import flex_attention

        q = torch.randn(2, 4, 128, 64)
        k = torch.randn(2, 4, 128, 64)
        v = torch.randn(2, 4, 128, 64)
        bias = torch.randn(128, requires_grad=True)

        def closure_score_mod(score, b, h, q_idx, kv_idx):
            return score + bias[kv_idx]

        def warned(score_mod):
            fa._WARNINGS_SHOWN.discard("flex_attention_eager_global_capture")
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                with FlopCounterMode():
                    flex_attention(q, k, v, score_mod=score_mod)
            return any("will not receive gradients" in str(w.message) for w in ws)

        holder = torch.nn.Module()
        holder._flex_global_bias = torch.nn.Parameter(torch.randn(128))

        def attribute_score_mod(score, b, h, q_idx, kv_idx):
            return score + holder._flex_global_bias[kv_idx]

        self.assertTrue(warned(_global_bias_score_mod))
        self.assertFalse(warned(closure_score_mod))
        self.assertFalse(warned(attribute_score_mod))


@unittest.skipIf(
    TEST_WITH_TORCHDYNAMO, "torchdynamo doesn't work with __torch_dispatch__ right now"
)
class TestFlexAttentionPublicAPICUDA(TestCase):
    """The public flex_attention API rejects backward on CPU."""

    hw_classification = HardwareClassification.CUDA

    def test_flex_attention_broadcast_kv_batch_backward(self, device):
        """Bkv=1 broadcast is handled by the backward formula too."""
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        q = torch.randn(4, 8, 128, 64, device=device, requires_grad=True)
        k = torch.randn(1, 8, 128, 64, device=device, requires_grad=True)
        v = torch.randn(1, 8, 128, 64, device=device, requires_grad=True)
        block_mask = create_block_mask(
            lambda b, h, qi, ki: qi >= ki, 4, 8, 128, 128, device=device
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FlopCounterMode() as mode:
                flex_attention(q, k, v, block_mask=block_mask).sum().backward()

        kv = (4, *k.shape[1:])
        fwd = sdpa_flop_count(q.shape, kv, kv)
        bwd = sdpa_backward_flop_count(q.shape, q.shape, kv, kv)
        self.assertEqual(mode.get_total_flops(), fwd + bwd)

    def test_flex_attention_self_captured_param_grads_under_flop_counter(self, device):
        """A score_mod reading a parameter through self gets the same grads under
        FlopCounterMode as when compiled."""
        from torch.nn.attention.flex_attention import flex_attention

        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rel_bias = torch.nn.Parameter(torch.randn(2, device=device))

            def forward(self, q, k, v):
                def score_mod(score, b, h, q_idx, kv_idx):
                    return score + self.rel_bias[h]

                return flex_attention(q, k, v, score_mod=score_mod)

        k = torch.randn(2, 2, 128, 16, device=device)
        v = torch.randn(2, 2, 128, 16, device=device)

        def run(mode):
            torch.manual_seed(0)
            attn = Attention()
            q = torch.randn(2, 2, 128, 16, device=device, requires_grad=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with mode:
                    out = attn(q, k, v)
            out.sum().backward()
            return out, q.grad, attn.rel_bias.grad

        expected = run(contextlib.nullcontext())
        actual = run(FlopCounterMode())
        self.assertIsNotNone(actual[2])
        self.assertEqual(actual, expected, atol=1e-3, rtol=1e-3)

    def test_flex_attention_score_mod_closure_grads_under_flop_counter(self, device):
        """Tensors captured by score_mod get the same grads under FlopCounterMode
        (eager path, captures lifted) as when compiled."""
        from torch.nn.attention.flex_attention import flex_attention

        k = torch.randn(2, 2, 128, 16, device=device)
        v = torch.randn(2, 2, 128, 16, device=device)

        def run(mode):
            torch.manual_seed(0)
            q = torch.randn(2, 2, 128, 16, device=device, requires_grad=True)
            bias = torch.randn(128, device=device, requires_grad=True)

            def score_mod(score, b, h, q_idx, kv_idx):
                return score + bias[kv_idx]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with mode:
                    out = flex_attention(q, k, v, score_mod=score_mod)
            out.sum().backward()
            return out, q.grad, bias.grad

        expected = run(contextlib.nullcontext())
        flop_mode = FlopCounterMode()
        actual = run(flop_mode)
        self.assertGreater(flop_mode.get_total_flops(), 0)
        self.assertIsNotNone(actual[2])
        self.assertEqual(actual, expected, atol=1e-3, rtol=1e-3)


instantiate_parametrized_tests(TestFlopCounter)
instantiate_device_type_tests(
    TestFlopCounterDevice, globals(), except_for=("cpu",), allow_xpu=True
)
instantiate_device_type_tests(TestFlopCounterCUDA, globals(), only_for="cuda")
instantiate_device_type_tests(
    TestFlexAttentionEstimationDevice,
    globals(),
    except_for=("cpu",),
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestSkipUnsupportedDevice, globals(), except_for=("cpu",), allow_xpu=True
)
instantiate_device_type_tests(
    TestFlexAttentionPublicAPICUDA, globals(), only_for="cuda"
)


if __name__ == "__main__":
    run_tests()
