# Owner(s): ["module: inductor"]
import functools
import itertools
import math
import os
import re
from types import SimpleNamespace
from unittest import mock

import torch
import torch._inductor.config
import torch.utils.checkpoint
from torch._C import FileCheck
from torch._dynamo.debug_utils import aot_graph_input_parser
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_FLASH_ATTENTION,
    PLATFORM_SUPPORTS_FUSED_ATTENTION,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    add_skip_condition,
    HardwareClassification,
    IS_LINUX,
    IS_WINDOWS,
    isRocmArchAnyOf,
    MI200_ARCH,
    recover_orig_fp32_precision,
    skipIfXpu,
    TEST_WITH_ROCM,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_CUDA_AND_TRITON,
    HAS_XPU_AND_TRITON,
    RUN_CPU,
)


def checkpoint_wrapper(fn):
    def inner(*args):
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=True)

    return inner


class TestSDPAPatternRewriterTemplate(TestCase):
    use_static_shapes = True

    def setUp(self):
        self.prev_tf32 = torch.backends.cuda.matmul.fp32_precision
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        super().setUp()

    def tearDown(self):
        super().tearDown()
        torch.backends.cuda.matmul.fp32_precision = self.prev_tf32

    def _clone_inputs(self, inputs):
        def clone(x):
            if not isinstance(x, torch.Tensor):
                return x
            return x.clone()

        return [clone(x) for x in inputs]

    def _check_common(
        self,
        dot_prod_attention,
        args1=None,
        contains=True,
        atol=1e-3,
        has_fuse_pattern=True,
        has_dropout=False,
        check_train=True,
        override_check_equal=False,
        dtype=torch.float,
        rtol=0.2,
        expected_fused_attention_patterns=None,
    ):
        if args1 is None:
            tensor_shape = (4, 2, 16, 32)
            args1 = [
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
            ]
        else:
            args1 = list(args1)
        args2 = self._clone_inputs(args1)

        for training in [False, True] if check_train else [False]:
            for x in itertools.chain(args1[:], args2[:]):
                if isinstance(x, torch.Tensor) and x.is_floating_point():
                    x.requires_grad = training

            if not self.use_static_shapes:
                for i in range(min(3, len(args2))):
                    if isinstance(args2[i], torch.Tensor):
                        torch._dynamo.mark_dynamic(args2[i], 0)

            dropout_arg = [training] if has_dropout else []
            torch.manual_seed(1234)
            result1 = dot_prod_attention(*(args1 + dropout_arg))

            counters.clear()
            torch.manual_seed(1234)
            expected_fused_attention_pattern = (
                expected_fused_attention_patterns.get(training)
                if expected_fused_attention_patterns is not None
                else None
            )
            if expected_fused_attention_pattern is not None:
                with mock.patch.dict(
                    os.environ, {"TORCHINDUCTOR_PATTERN_MATCH_DEBUG": "__none__"}
                ):
                    result2, source_code = run_and_get_code(
                        torch.compile(dot_prod_attention, fullgraph=True),
                        *(args2 + dropout_arg),
                    )
            else:
                result2, source_code = run_and_get_code(
                    torch.compile(dot_prod_attention, fullgraph=True),
                    *(args2 + dropout_arg),
                )
            source_code = "\n".join(source_code)
            if has_fuse_pattern:
                self.assertGreaterEqual(counters["inductor"]["fuse_attention"], 1)
            if expected_fused_attention_pattern is not None:
                self.assertGreaterEqual(
                    counters["inductor_pattern_matcher_per_pattern"][
                        expected_fused_attention_pattern
                    ],
                    1,
                )
            if contains:
                # many of the patterns get re-expanded in dispatcher
                self.assertIn(
                    "aten._scaled_dot_product",
                    source_code,
                )

            # some tests configured with very low dropout where we still want to check equality
            if not has_dropout or override_check_equal:
                self.assertEqual(result1, result2, atol=atol, rtol=rtol)

            if training:
                result1.sum().backward()
                result2.sum().backward()
                for arg1, arg2 in zip(args1, args2):
                    if (
                        isinstance(arg1, torch.Tensor)
                        and arg1.is_floating_point()
                        and (not has_dropout or override_check_equal)
                    ):
                        self.assertEqual(arg1.grad, arg2.grad, atol=atol, rtol=rtol)

    def _test_sdpa_rewriter_1(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, n_head, seq_len, embed_dim)"""
            return (
                torch.matmul(query, key.transpose(-2, -1))
                .div(math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .matmul(value)
            )

        for dtype in [torch.float, torch.half]:
            atol = 0.0015
            rtol = 1.3e-6 if dtype == torch.float else 0.7
            if self.device in ["cpu", "xpu"] and dtype == torch.half:
                atol = 2e-3
                rtol = 1e-2
            if TEST_WITH_ROCM and dtype == torch.float:
                atol = 3e-3
                rtol = 1e-2
            if (
                self.device == GPU_TYPE
                and dtype == torch.half
                and isRocmArchAnyOf(MI200_ARCH)
            ):
                # MI200 fp16 backward GEMMs use the bf16-intermediate alt
                # implementation (fp16_on_mi200 in numerical_accuracy.md), so
                # the eager reference grads are the less accurate side here
                # (grad rmse vs fp64 gold ~2e-3 vs ~1e-4 for the fused
                # kernel). Measured max grad diff 3.4e-3 on 1/4096 elements.
                # The device check keeps this off test_sdpa_rewriter_1_cpu,
                # which also binds this helper.
                atol = 5e-3
            self._check_common(dot_prod_attention, dtype=dtype, atol=atol, rtol=rtol)
            self._check_common(
                checkpoint_wrapper(dot_prod_attention),
                dtype=dtype,
                atol=atol,
                rtol=rtol,
            )

    @torch._inductor.config.patch("freezing", True)
    def _test_sdpa_rewriter_1_freezing(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, n_head, seq_len, embed_dim)"""
            return (
                torch.matmul(query, key.transpose(-2, -1))
                .div(math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .matmul(value)
            )

        for dtype in [torch.half]:
            atol = 0.001
            rtol = 1.3e-6 if dtype == torch.float else 0.7
            if self.device in ["cpu", "xpu"] and dtype == torch.half:
                atol = 2e-3
                rtol = 1e-2
            with torch.no_grad():
                self._check_common(
                    dot_prod_attention,
                    dtype=dtype,
                    atol=atol,
                    rtol=rtol,
                    check_train=False,
                )

    def _test_insignificant_strides(self):
        f32 = torch.float32

        # repro taken from https://github.com/pytorch/pytorch/issues/124289
        # constant_pad_nd is a single element tensor that gets expanded

        def forward(
            permute_3: "f32[1, 32, 1, 128]",
            permute_4: "f32[1, 32, 1, 128]",
            permute_5: "f32[1, 32, 1, 128]",
            permute_6: "f32[1, 1, 64]",
            mul_2: "f32[1, 1, 1, 1]",
        ):
            cat = torch.ops.aten.cat.default([permute_6, permute_6], 2)
            permute_6 = None
            cos = torch.ops.aten.cos.default(cat)
            sin = torch.ops.aten.sin.default(cat)
            unsqueeze_10 = torch.ops.aten.unsqueeze.default(cos, 1)
            cos = None
            unsqueeze_11 = torch.ops.aten.unsqueeze.default(sin, 1)
            sin = None
            mul_5 = torch.ops.aten.mul.Tensor(permute_3, unsqueeze_10)
            slice_10 = torch.ops.aten.slice.Tensor(permute_3, 3, 0, 64)
            slice_11 = torch.ops.aten.slice.Tensor(
                permute_3, 3, 64, 9223372036854775807
            )
            permute_3 = None
            neg = torch.ops.aten.neg.default(slice_11)
            slice_11 = None
            cat_1 = torch.ops.aten.cat.default([neg, slice_10], 3)
            neg = slice_10 = None
            mul_6 = torch.ops.aten.mul.Tensor(cat_1, unsqueeze_11)
            cat_1 = None
            add_1 = torch.ops.aten.add.Tensor(mul_5, mul_6)
            mul_5 = mul_6 = None
            mul_7 = torch.ops.aten.mul.Tensor(permute_4, unsqueeze_10)
            unsqueeze_10 = None
            slice_12 = torch.ops.aten.slice.Tensor(permute_4, 3, 0, 64)
            slice_13 = torch.ops.aten.slice.Tensor(
                permute_4, 3, 64, 9223372036854775807
            )
            permute_4 = None
            neg_1 = torch.ops.aten.neg.default(slice_13)
            slice_13 = None
            cat_2 = torch.ops.aten.cat.default([neg_1, slice_12], 3)
            neg_1 = slice_12 = None
            mul_8 = torch.ops.aten.mul.Tensor(cat_2, unsqueeze_11)
            cat_2 = unsqueeze_11 = None
            add_2 = torch.ops.aten.add.Tensor(mul_7, mul_8)
            mul_7 = mul_8 = None
            slice_14 = torch.ops.aten.slice.Tensor(mul_2, 0, 0, 9223372036854775807)
            mul_2 = None
            slice_15 = torch.ops.aten.slice.Tensor(slice_14, 1, 0, 9223372036854775807)
            slice_14 = None
            slice_16 = torch.ops.aten.slice.Tensor(slice_15, 2, 0, 9223372036854775807)
            slice_15 = None
            constant_pad_nd = torch.ops.aten.constant_pad_nd.default(
                slice_16, [0, 7], 0.0
            )
            slice_16 = None
            slice_17 = torch.ops.aten.slice.Tensor(constant_pad_nd, -1, 0, 1)
            constant_pad_nd = None
            expand_5 = torch.ops.aten.expand.default(slice_17, [1, 32, 1, 1])
            _scaled_dot_product_efficient_attention = (
                torch.ops.aten._scaled_dot_product_efficient_attention.default(
                    add_1, add_2, permute_5, expand_5, True
                )
            )
            return _scaled_dot_product_efficient_attention

        kwargs = aot_graph_input_parser(forward, device=GPU_TYPE)
        # runs successfully
        out_eager = forward(**kwargs)
        out_c = torch.compile(forward)(**kwargs)
        # dont compare philox_seed/offset
        torch.testing.assert_close(out_eager[0:2], out_c[0:2])

    def _test_pattern_fails_with_reuse(self):
        """
        This test checks that the replacement is not done
        when an intermediate result is being used / returned downstream
        """

        @torch.compile(fullgraph=True)
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            attn_weights = (
                torch.matmul(query, key.transpose(-2, -1))
                .div(math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
            )
            return attn_weights.matmul(value), attn_weights

        tensor_shape = (2, 4, 8, 16)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
        ]
        _, (source_code,) = run_and_get_code(dot_prod_attention, *args)
        self.assertNotIn("aten._scaled_dot_product_efficient_attention", source_code)

    def _test_sdpa_rewriter_2(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            return (
                torch.matmul(query, key.transpose(-2, -1))
                .mul(1.0 / math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .matmul(value)
            )

        self._check_common(dot_prod_attention)
        self._check_common(checkpoint_wrapper(dot_prod_attention))

    def _test_sdpa_rewriter_3(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, training: bool
        ) -> torch.Tensor:
            return torch.nn.functional.dropout(
                torch.matmul(query, key.transpose(-2, -1)).div(3.0).softmax(dim=-1),
                p=0.4,
                training=training,
                inplace=False,
            ).matmul(value)

        self._check_common(dot_prod_attention, contains=False, has_dropout=True)
        self._check_common(
            checkpoint_wrapper(dot_prod_attention), contains=False, has_dropout=True
        )

    def _test_sdpa_rewriter_4(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            training: bool,
        ) -> torch.Tensor:
            return torch.nn.functional.dropout(
                torch.matmul(query, key.transpose(-2, -1)).mul(0.4).softmax(dim=-1),
                p=0.2,
                inplace=False,
                training=training,
            ).matmul(value)

        self._check_common(dot_prod_attention, contains=False, has_dropout=True)
        self._check_common(
            checkpoint_wrapper(dot_prod_attention), contains=False, has_dropout=True
        )

    def _test_sdpa_rewriter_5(self):
        def sfdp_pattern_5_v1(query, key, value):
            attn_mask = torch.ones(
                query.size(-2), key.size(-2), dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            attn_mask = attn_mask.masked_fill(
                torch.logical_not(attn_mask), -float("inf")
            )
            attn_weight = torch.softmax(
                (query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))) + attn_mask,
                dim=-1,
            )
            return attn_weight @ value

        def sfdp_pattern_5_v2(query, key, value):
            # https://github.com/pytorch/pytorch/issues/100318.
            attn_mask = torch.zeros(
                query.size(-2), key.size(-2), dtype=torch.bool, device=query.device
            ).bool()
            attn_weight = torch.softmax(
                (query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))) + attn_mask,
                dim=-1,
            )
            return attn_weight @ value

        def sfdp_pattern_5_v3(query, key, value):
            # https://github.com/pytorch/pytorch/issues/174049.
            attn_mask = torch.ones(
                query.size(-2), key.size(-2), dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            attn_mask = attn_mask.masked_fill(
                torch.logical_not(attn_mask), -float("inf")
            )
            attn_weight = torch.softmax(
                (query @ key.transpose(-2, -1) / (math.sqrt(query.size(-1)) + 0.1))
                + attn_mask,
                dim=-1,
            )
            return attn_weight @ value

        self._check_common(sfdp_pattern_5_v1, contains=False)
        self._check_common(checkpoint_wrapper(sfdp_pattern_5_v1), contains=False)
        self._check_common(sfdp_pattern_5_v2, contains=False)
        self._check_common(checkpoint_wrapper(sfdp_pattern_5_v2), contains=False)
        self._check_common(sfdp_pattern_5_v3, contains=False)
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_5_v3),
            contains=False,
        )

    def _test_sdpa_rewriter_6(self):
        def sfdp_pattern_6(query, key, value, training):
            attn_mask = torch.ones(
                query.size(-2), key.size(-2), dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            attn_mask = attn_mask.masked_fill(
                torch.logical_not(attn_mask), -float("inf")
            )
            attn_weight = torch.softmax(
                (query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))) + attn_mask,
                dim=-1,
            )
            attn_weight = torch.nn.functional.dropout(attn_weight, 0.5, training)
            return attn_weight @ value

        def sfdp_pattern_6_v2(query, key, value, training):
            attn_mask = torch.ones(
                query.size(-2), key.size(-2), dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            attn_mask = attn_mask.masked_fill(
                torch.logical_not(attn_mask), -float("inf")
            )
            attn_weight = torch.softmax(
                (query @ key.transpose(-2, -1) / (math.sqrt(query.size(-1)) + 0.1))
                + attn_mask,
                dim=-1,
            )
            attn_weight = torch.nn.functional.dropout(attn_weight, 0.5, training)
            return attn_weight @ value

        self._check_common(sfdp_pattern_6, contains=False, has_dropout=True)
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_6), contains=False, has_dropout=True
        )
        self._check_common(sfdp_pattern_6_v2, contains=False, has_dropout=True)
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_6_v2),
            contains=False,
            has_dropout=True,
        )

    def _test_sdpa_rewriter_7(self):
        # MI200: the eager fp16 reference backward uses the bf16-intermediate
        # alt implementation and is the less accurate side (see
        # _test_sdpa_rewriter_1); measured max grad diff 2.7e-3.
        atol = 4e-3 if isRocmArchAnyOf(MI200_ARCH) else 2e-3

        def sfdp_pattern_7(query, key, value, training):
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            div = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
            div = div.to(torch.float32)
            attn_weight = torch.softmax(div, dim=-1)
            # Set to False
            attn_weight = torch.dropout(attn_weight, 0.00000000001, training)
            attn_weight = attn_weight.to(torch.float16)
            return attn_weight @ v

        def sfdp_pattern_7_v2(query, key, value, training):
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            div = q @ k.transpose(-2, -1) / (math.sqrt(q.size(-1)) + 0.1)
            div = div.to(torch.float32)
            attn_weight = torch.softmax(div, dim=-1)
            # Set to False
            attn_weight = torch.dropout(attn_weight, 0.00000000001, training)
            attn_weight = attn_weight.to(torch.float16)
            return attn_weight @ v

        args = (
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
        )
        self._check_common(
            sfdp_pattern_7,
            args,
            contains=self.device == "cuda" and PLATFORM_SUPPORTS_FLASH_ATTENTION,
            has_dropout=True,
            override_check_equal=True,
            atol=atol,
        )
        args = (
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
        )
        self._check_common(
            sfdp_pattern_7_v2,
            args,
            contains=False,
            has_dropout=True,
            override_check_equal=True,
            atol=atol,
        )

        args = (
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
        )
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_7),
            args,
            contains=self.device == "cuda" and PLATFORM_SUPPORTS_FLASH_ATTENTION,
            has_dropout=True,
            override_check_equal=True,
            atol=atol,
        )
        args = (
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
        )
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_7_v2),
            args,
            contains=self.device == "cuda" and PLATFORM_SUPPORTS_FLASH_ATTENTION,
            has_dropout=True,
            override_check_equal=True,
            atol=atol,
        )

    def _test_sdpa_rewriter_8(self):
        # MI200: the eager fp16 reference backward uses the bf16-intermediate
        # alt implementation and is the less accurate side (see
        # _test_sdpa_rewriter_1); measured max grad diff 2.7e-3.
        atol = 4e-3 if isRocmArchAnyOf(MI200_ARCH) else 2e-3

        def sfdp_pattern_8(query, key, value):
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            div = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
            div = div.to(torch.float32)
            attn_weight = torch.softmax(div, dim=-1)
            attn_weight = attn_weight.to(torch.float16)
            return attn_weight @ v

        def sfdp_pattern_8_v2(query, key, value):
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            div = q @ k.transpose(-2, -1) / (math.sqrt(q.size(-1)) + 0.1)
            div = div.to(torch.float32)
            attn_weight = torch.softmax(div, dim=-1)
            attn_weight = attn_weight.to(torch.float16)
            return attn_weight @ v

        args = (
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
        )
        self._check_common(sfdp_pattern_8, args, atol=atol)
        args = (
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
        )
        self._check_common(sfdp_pattern_8_v2, args, atol=atol, contains=False)

        args = (
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
        )
        self._check_common(checkpoint_wrapper(sfdp_pattern_8), args, atol=atol)
        args = (
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
        )
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_8_v2),
            args,
            atol=atol,
            contains=False,
        )

    def _test_sdpa_rewriter_9(self):
        def sfdp_pattern_9(query, key, value, training):
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            q = q / math.sqrt(q.size(-1))
            div = q @ k.transpose(-2, -1)
            div = div.to(torch.float32)
            attn_weight = torch.softmax(div, dim=-1)
            # very low dropout to make test pass
            attn_weight = torch.dropout(attn_weight, 0.00000000001, training)
            attn_weight = attn_weight.to(torch.float16)
            return attn_weight @ v

        def sfdp_pattern_9_v2(query, key, value, training):
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            q = q / (math.sqrt(q.size(-1)) + 0.1)
            div = q @ k.transpose(-2, -1)
            div = div.to(torch.float32)
            attn_weight = torch.softmax(div, dim=-1)
            # very low dropout to make test pass
            attn_weight = torch.dropout(attn_weight, 0.00000000001, training)
            attn_weight = attn_weight.to(torch.float16)
            return attn_weight @ v

        args = (
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
        )
        self._check_common(
            sfdp_pattern_9,
            args,
            contains=self.device == "cuda" and PLATFORM_SUPPORTS_FLASH_ATTENTION,
            has_dropout=True,
            override_check_equal=True,
            atol=2e-3,
        )
        args = (
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
        )
        self._check_common(
            sfdp_pattern_9_v2,
            args,
            contains=self.device == "cuda" and PLATFORM_SUPPORTS_FLASH_ATTENTION,
            has_dropout=True,
            override_check_equal=True,
            atol=2e-3,
        )
        args = (
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
        )
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_9),
            args,
            contains=self.device == "cuda" and PLATFORM_SUPPORTS_FLASH_ATTENTION,
            has_dropout=True,
            override_check_equal=True,
            atol=2e-3,
        )
        args = (
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
        )
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_9_v2),
            args,
            contains=self.device == "cuda" and PLATFORM_SUPPORTS_FLASH_ATTENTION,
            has_dropout=True,
            override_check_equal=True,
            atol=2e-3,
        )

    def _test_sdpa_rewriter_10(self):
        def sfdp_pattern_10(query, key, value):
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            q = q / math.sqrt(q.size(-1))
            div = q @ k.transpose(-2, -1)
            div = div.to(torch.float32)
            attn_weight = torch.softmax(div, dim=-1)
            attn_weight = attn_weight.to(torch.float16)
            return attn_weight @ v

        def sfdp_pattern_10_v2(query, key, value):
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            q = q / (math.sqrt(q.size(-1)) + 0.1)
            div = q @ k.transpose(-2, -1)
            div = div.to(torch.float32)
            attn_weight = torch.softmax(div, dim=-1)
            attn_weight = attn_weight.to(torch.float16)
            return attn_weight @ v

        args = (
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
        )
        self._check_common(sfdp_pattern_10, args, atol=2e-3)
        args = (
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=self.device, dtype=torch.half),
        )
        self._check_common(
            sfdp_pattern_10_v2,
            args,
            atol=2e-3,
            contains=False,
        )

        args = (
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
        )
        self._check_common(checkpoint_wrapper(sfdp_pattern_10), args, atol=2e-3)
        args = (
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
            torch.randn((2, 8, 4, 16), device=GPU_TYPE, dtype=torch.half),
        )
        self._check_common(
            checkpoint_wrapper(sfdp_pattern_10_v2),
            args,
            atol=2e-3,
            contains=False,
        )

    def _test_pattern_fails_with_tensor_factor(self):
        # https://github.com/pytorch/pytorch/issues/99124
        class Model(torch.nn.Module):
            def __init__(self, is_inv_factor):
                super().__init__()
                self.is_inv_factor = is_inv_factor

            def forward(self, query, key, value, scale_factor) -> torch.Tensor:
                # Dividing by scale_factor makes scale_factor gradients very
                # unstable
                scale_factor = scale_factor.detach()
                y = torch.matmul(query, key.transpose(-2, -1))
                if self.is_inv_factor:
                    y = y.div(scale_factor)
                else:
                    y = y.mul(scale_factor)
                return y.softmax(dim=-1).matmul(value)

        tensor_shape = (2, 4, 4, 4)
        for is_inv_factor in [True, False]:
            args = [
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                torch.randn((4, 1, 1), device=self.device),
            ]
            model = Model(is_inv_factor).eval()
            # The training path has an accuracy gap compared with eager mode.
            self._check_common(
                model, args1=args, contains=False, atol=1e-3, has_fuse_pattern=False
            )

    def _test_pattern_fails_with_tensor_scale(self):
        # https://github.com/pytorch/pytorch/issues/191203
        def model(query, key, value, attn_mask, scale):
            # Dividing by scale makes the scale gradients very unstable
            scale = scale.detach()
            scores = query @ key.transpose(-2, -1) / scale
            weights = torch.softmax(scores + attn_mask, dim=-1)
            return weights @ value

        tensor_shape = (2, 4, 4, 4)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn((1, 1, 4, 4), device=self.device),
            torch.tensor(0.5, device=self.device),
        ]
        self._check_common(
            model, args1=args, contains=False, atol=1e-3, has_fuse_pattern=False
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

    def _test_pattern_fails_with_batch_permuted_key(self):
        # https://github.com/pytorch/pytorch/issues/195320
        def dot_prod_attention(query, key, value):
            # key arrives as (B, T, H, D); permute(0, 2, 3, 1) also moves
            # batch axes, so it is not key.transpose(-2, -1) and must not
            # fuse as attention.
            return (
                torch.matmul(query, key.permute(0, 2, 3, 1))
                .mul(1.0 / math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .matmul(value)
            )

        def control_dot_prod_attention(query, key, value):
            return (
                torch.matmul(query, key.transpose(-2, -1))
                .mul(1.0 / math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .matmul(value)
            )

        # batch 1 keeps the permuted key viewable (no clone in the matmul
        # decomposition) and T == H keeps the mis-bound replacement shape
        # consistent, so before the fix this silently fused and produced
        # wrong results instead of crashing.
        tensor_shape = (1, 8, 8, 8)

        def make_args():
            return [torch.randn(tensor_shape, device=self.device) for _ in range(3)]

        self._check_common(
            dot_prod_attention,
            args1=make_args(),
            contains=False,
            has_fuse_pattern=False,
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)
        # the same shapes spelled with a genuine transpose must still fuse
        self._check_common(control_dot_prod_attention, args1=make_args())

        # a negative-dim spelling of the same transpose must also fuse
        def negative_dims_dot_prod_attention(query, key, value):
            return (
                torch.matmul(query, key.permute(0, 1, -1, -2))
                .mul(1.0 / math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .matmul(value)
            )

        self._check_common(negative_dims_dot_prod_attention, args1=make_args())

    def _test_pattern_fails_with_non_last_dim_softmax(self):
        # https://github.com/pytorch/pytorch/issues/195320
        def dot_prod_attention(query, key, value):
            # softmax over dim=-2 is a different computation and must not
            # fuse as attention
            scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(
                query.shape[-1]
            )
            return scores.softmax(dim=-2).matmul(value)

        def positive_dim_dot_prod_attention(query, key, value):
            scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(
                query.shape[-1]
            )
            return scores.softmax(dim=3).matmul(value)

        # T == H keeps the mis-bound replacement shape consistent, so before
        # the fix this silently fused and produced wrong results.
        tensor_shape = (1, 8, 8, 8)

        def make_args():
            return [torch.randn(tensor_shape, device=self.device) for _ in range(3)]

        self._check_common(
            dot_prod_attention,
            args1=make_args(),
            contains=False,
            has_fuse_pattern=False,
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)
        # softmax over the last dim spelled positively must still fuse
        self._check_common(positive_dim_dot_prod_attention, args1=make_args())

    @recover_orig_fp32_precision
    def _test_pattern_fails_with_mismatched_view_grouping(self):
        if self.device == GPU_TYPE and TEST_WITH_ROCM:
            # setUp sets fp32_precision="tf32", which hipBLASLt honors as XF32 on
            # gfx942 and gfx950, degrading the eager bmm reference while the fused
            # path runs full fp32. Unlike its neighbours, _sfdp_pattern_24 registers
            # _sfdp_extra_check uncalled, so it fuses whatever fp32_precision says and
            # this test can compare two exact results instead of an exact one against
            # a degraded reference.
            torch.backends.cuda.matmul.fp32_precision = "ieee"

        # The view sizes of _sfdp_pattern_24 are wildcards in the serialized
        # pattern; grouping the scores heads-major instead of batch-major
        # before the mask add coarse-matched anyway and crashed while tracing
        # the replacement (the #195282 failure mode).  The match-time re-trace
        # must reject it.
        def dot_prod_attention(query, key, value, attn_mask, heads_major):
            bs, n_head, seq_len, embed_dim = query.shape
            q = query.view(bs * n_head, seq_len, embed_dim)
            k = key.reshape(bs * n_head, seq_len, embed_dim)
            v = value.reshape(bs * n_head, seq_len, embed_dim)
            attn_weights = torch.bmm(q, k.transpose(1, 2))
            grouping = (n_head, bs) if heads_major else (bs, n_head)
            attn_weights = attn_weights.view(*grouping, seq_len, seq_len) + attn_mask
            attn_weights = attn_weights.view(bs * n_head, seq_len, seq_len)
            attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
            return torch.bmm(attn_weights, v).view(bs, n_head, seq_len, embed_dim)

        bs, n_head, seq_len, embed_dim = 4, 2, 16, 32
        tensor_shape = (bs, n_head, seq_len, embed_dim)

        def make_args(mask_shape):
            return [
                *[torch.randn(tensor_shape, device=self.device) for _ in range(3)],
                torch.randn(mask_shape, device=self.device),
            ]

        self._check_common(
            functools.partial(dot_prod_attention, heads_major=True),
            args1=make_args((n_head, 1, seq_len, seq_len)),
            contains=False,
            has_fuse_pattern=False,
            has_dropout=False,
            check_train=False,
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)
        # the batch-major grouping the pattern was traced from must still fuse
        self._check_common(
            functools.partial(dot_prod_attention, heads_major=False),
            args1=make_args((1, 1, seq_len, seq_len)),
            has_dropout=False,
            check_train=False,
        )

    def _test_pattern_fails_with_lower_rank_inputs(self):
        # Rank-3 inputs whose views mirror _sfdp_pattern_24's op structure
        # coarse-match the 4-D-traced pattern (its view sizes are wildcards),
        # so the match-time re-trace runs search_fn on them and indexes
        # query.size(3).  The candidate must be rejected, not crash compile.
        n_head, seq_len, head_size = 2, 16, 32

        def dot_prod_attention(query, key, value, attn_mask):
            bs_heads = query.size(0) * n_head
            q = query.view(bs_heads, seq_len, head_size)
            k = key.view(bs_heads, seq_len, head_size)
            v = value.view(bs_heads, seq_len, head_size)
            attn_weights = torch.bmm(q, k.transpose(1, 2))
            attn_weights = attn_weights.view(-1, n_head, seq_len, seq_len) + attn_mask
            attn_weights = attn_weights.view(bs_heads, seq_len, seq_len)
            attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
            return torch.bmm(attn_weights, v).view(-1, n_head, seq_len * head_size)

        tensor_shape = (4, n_head, seq_len * head_size)
        args = [
            *[torch.randn(tensor_shape, device=self.device) for _ in range(3)],
            torch.randn((1, 1, seq_len, seq_len), device=self.device),
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            contains=False,
            has_fuse_pattern=False,
            has_dropout=False,
            check_train=False,
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

    def _test_sdpa_rewriter_stacked_layers_with_mask(self):
        # HF BERT shape: stacked attention layers share the batch dim.  Under
        # dynamic shapes the s0*heads size from matmul's reshape is one sym
        # node shared by every layer, so the retraced pattern must not pin it
        # structurally (its users count differs from a single layer's).
        def attention(query, key, value, attn_mask):
            scores = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
            return torch.softmax(scores + attn_mask, dim=-1) @ value

        def stacked(query, key, value, attn_mask):
            hidden = attention(query, key, value, attn_mask)
            return attention(hidden, hidden, hidden, attn_mask)

        # a bool mask keeps requires_grad off the mask in the training run
        tensor_shape = (4, 2, 16, 32)
        args = [
            *[torch.randn(tensor_shape, device=self.device) for _ in range(3)],
            torch.rand((1, 1, 1, 16), device=self.device) > 0.5,
        ]
        self._check_common(
            stacked,
            args1=args,
            contains=False,
            expected_fused_attention_patterns={
                False: "_sfdp_pattern_5_inference",
                True: "_sfdp_pattern_5_training",
            },
        )
        # counters hold the last (training) run; both layers must have fused
        per_pattern = counters["inductor_pattern_matcher_per_pattern"]
        self.assertEqual(per_pattern["_sfdp_pattern_5_training"], 2)

    def _test_pattern_fuses_with_symint_scale(self):
        # A SymInt scale is a scalar the fused kernel accepts. _check_common
        # only marks dim 0 dynamic, so the scale is taken from that dim.
        if self.use_static_shapes:
            self.skipTest("the scale is only symbolic under dynamic shapes")

        # The mask is built inside the model: a mask input would require grad
        # in the training run, which blocks the fusion for any scale.
        def model(query, key, value):
            scale = query.size(0) // 2
            attn_mask = torch.ones(
                query.size(-2), key.size(-2), dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            attn_mask = attn_mask.masked_fill(
                torch.logical_not(attn_mask), -float("inf")
            )
            scores = query @ key.transpose(-2, -1) / scale
            weights = torch.softmax(scores + attn_mask, dim=-1)
            return weights @ value

        tensor_shape = (8, 4, 4, 4)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
        ]
        self._check_common(model, args1=args, contains=False)

    add_skip_condition(
        _test_pattern_fuses_with_symint_scale,
        lambda cls: cls.use_static_shapes,
        "the scale is only symbolic under dynamic shapes",
    )

    def _test_pattern_fuses_with_symint_scale_div(self):
        # Same SymInt scale, reaching the guard through _sfdp_extra_check
        # instead of _sfdp_params_check.
        if self.use_static_shapes:
            self.skipTest("the scale is only symbolic under dynamic shapes")

        def model(query, key, value):
            scale = query.size(0) // 2
            return (
                torch.matmul(query, key.transpose(-2, -1))
                .div(scale)
                .softmax(dim=-1)
                .matmul(value)
            )

        tensor_shape = (8, 4, 4, 4)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
        ]
        self._check_common(model, args1=args)

    add_skip_condition(
        _test_pattern_fuses_with_symint_scale_div,
        lambda cls: cls.use_static_shapes,
        "the scale is only symbolic under dynamic shapes",
    )

    def _test_pattern_fails_with_symfloat_scale(self):
        # tensorify_python_scalars turns the SymFloat scale into a 0-d tensor
        # before the pattern check, so the fusion is skipped.
        # TODO: the scalar behind a tensorified SymFloat scale (e.g.
        # head_dim**0.5 under dynamic shapes) could be recovered from the
        # aten.scalar_tensor node to keep the fusion - tracked in #194444.
        if self.use_static_shapes:
            self.skipTest("the scale is only symbolic under dynamic shapes")

        def model(query, key, value, attn_mask):
            scale = query.size(0) ** 0.5
            scores = query @ key.transpose(-2, -1) / scale
            weights = torch.softmax(scores + attn_mask, dim=-1)
            return weights @ value

        tensor_shape = (8, 4, 4, 4)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn((1, 1, 4, 4), device=self.device),
        ]
        self._check_common(
            model, args1=args, contains=False, atol=1e-3, has_fuse_pattern=False
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

    add_skip_condition(
        _test_pattern_fails_with_symfloat_scale,
        lambda cls: cls.use_static_shapes,
        "the scale is only symbolic under dynamic shapes",
    )

    def _test_pattern_fails_with_zero_scale(self):
        # https://github.com/pytorch/pytorch/issues/195591
        def model(query, key, value):
            scores = query @ key.transpose(-2, -1) / 0.0
            return torch.softmax(scores, dim=-1) @ value

        tensor_shape = (2, 4, 4, 4)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
        ]
        self._check_common(model, args1=args, contains=False, has_fuse_pattern=False)
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

    def _test_pattern_fails_with_masked_zero_scale(self):
        # https://github.com/pytorch/pytorch/issues/195591
        def model(query, key, value, attn_mask):
            scores = query @ key.transpose(-2, -1) / 0.0 + attn_mask
            return torch.softmax(scores, dim=-1) @ value

        tensor_shape = (2, 4, 4, 4)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.rand((1, 1, 4, 4), device=self.device) > 0.5,
        ]
        self._check_common(model, args1=args, contains=False, has_fuse_pattern=False)
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

    def _test_pattern_fuses_with_mul_zero_scale(self):
        def model(query, key, value):
            scores = query @ key.transpose(-2, -1) * 0.0
            return torch.softmax(scores, dim=-1) @ value

        tensor_shape = (2, 4, 4, 4)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
        ]
        self._check_common(
            model,
            args1=args,
            contains=False,
            expected_fused_attention_patterns={
                False: "_sfdp_pattern_2_inference",
                True: "_sfdp_pattern_2_training",
            },
        )

    def _test_pattern_fails_with_unsupported_mask(self):
        if not self.use_static_shapes:
            self.skipTest("Causes shape specialization. TODO: investigate")

        # https://github.com/pytorch/pytorch/issues/100315
        class Model(torch.nn.Module):
            def __init__(
                self,
            ):
                super().__init__()

            def forward(self, query, key, value, attn_mask) -> torch.Tensor:
                attn_weight = torch.softmax(
                    query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
                    + attn_mask,
                    dim=-1,
                )
                return attn_weight @ value

        tensor_shape = (2, 4, 4, 4)

        upsupported_masks = [
            torch.randn((2, 4, 4, 4), device=self.device).to(dtype=torch.int),
            2.0,
        ]
        for atte_mask in upsupported_masks:
            args = [
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                atte_mask,
            ]
            model = Model().eval()
            # The training path has an accuracy gap compared with eager mode.
            self._check_common(
                model, args1=args, contains=False, atol=1e-4, has_fuse_pattern=False
            )

    add_skip_condition(
        _test_pattern_fails_with_unsupported_mask,
        lambda cls: not cls.use_static_shapes,
        "Causes shape specialization. TODO: investigate",
    )

    def _test_sdpa_rewriter_11(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            return (
                torch.matmul(q, k.transpose(-2, -1))
                .div(math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .matmul(v)
            )

        self._check_common(dot_prod_attention)

    def _test_sdpa_rewriter_12(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            training: bool,
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            attn_weight = torch.nn.functional.dropout(
                torch.matmul(q, k.transpose(-2, -1))
                .div(math.sqrt(key.shape[-1]))
                .softmax(dim=-1),
                p=0.4,
                training=training,
                inplace=False,
            )
            return attn_weight.matmul(v)

        self._check_common(
            dot_prod_attention,
            contains=False,
            has_dropout=True,
            expected_fused_attention_patterns={True: "_sfdp_pattern_12_training"},
        )

    def _test_sdpa_prev_13(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, n_head, seq_len, embed_dim)"""
            return (
                torch.matmul(query, key.transpose(-2, -1))
                .div(math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .clone()
                .matmul(value)
            )

        self._check_common(dot_prod_attention, check_train=False)

    def _test_sdpa_rewriter_15_variants(self):
        for variant in ("unsqueeze", "broadcast", "logical_not"):

            def dot_prod_attention(
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                variant: str = variant,
            ) -> torch.Tensor:
                """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
                q = query.transpose(1, 2)
                k = key.transpose(1, 2)
                v = value.transpose(1, 2)
                bs = q.size(0)
                k_len = k.size(-2)
                attn_mask = torch.ones(
                    bs, k_len, dtype=torch.bool, device=query.device
                ).tril(diagonal=0)
                scores = torch.matmul(q, k.transpose(-2, -1)) / 3.0
                if variant == "unsqueeze":
                    attn_mask = (
                        (attn_mask == 0).unsqueeze(1).unsqueeze(1).expand_as(scores)
                    )
                elif variant == "broadcast":
                    attn_mask = (attn_mask == 0).view((bs, 1, 1, k_len))
                elif variant == "logical_not":
                    attn_mask = (
                        torch.logical_not(attn_mask)
                        .view((bs, 1, 1, k_len))
                        .expand_as(scores)
                    )
                scores = scores.masked_fill(attn_mask, -float("inf"))
                weights = torch.nn.functional.softmax(scores, dim=-1)
                return torch.matmul(weights, v)

            self._check_common(dot_prod_attention, check_train=False)
        self._check_common(checkpoint_wrapper(dot_prod_attention), check_train=False)

    def _test_sdpa_prev_14(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            return (
                torch.matmul(query, key.transpose(-2, -1))
                .mul(1.0 / math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .clone()
                .matmul(value)
            )

        self._check_common(dot_prod_attention, check_train=False)

    def _test_sdpa_rewriter_15_variants(self):
        for variant in ("unsqueeze", "broadcast", "logical_not"):

            def dot_prod_attention(
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                variant: str = variant,
            ) -> torch.Tensor:
                """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
                q = query.transpose(1, 2)
                k = key.transpose(1, 2)
                v = value.transpose(1, 2)
                bs = q.size(0)
                k_len = k.size(-2)
                attn_mask = torch.ones(
                    bs, k_len, dtype=torch.bool, device=query.device
                ).tril(diagonal=0)
                scores = torch.matmul(q, k.transpose(-2, -1)) / 3.0
                if variant == "unsqueeze":
                    attn_mask = (
                        (attn_mask == 0).unsqueeze(1).unsqueeze(1).expand_as(scores)
                    )
                elif variant == "broadcast":
                    attn_mask = (attn_mask == 0).view((bs, 1, 1, k_len))
                elif variant == "logical_not":
                    attn_mask = (
                        torch.logical_not(attn_mask)
                        .view((bs, 1, 1, k_len))
                        .expand_as(scores)
                    )
                scores = scores.masked_fill(attn_mask, -float("inf"))
                weights = torch.nn.functional.softmax(scores, dim=-1)
                return torch.matmul(weights, v)

            self._check_common(dot_prod_attention, check_train=False)
        self._check_common(checkpoint_wrapper(dot_prod_attention), check_train=False)

    def _test_sdpa_prev_15(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            return (
                torch.matmul(q, k.transpose(-2, -1))
                .div(math.sqrt(key.shape[-1]))
                .softmax(dim=-1)
                .clone()
                .matmul(v)
            )

        self._check_common(dot_prod_attention, check_train=False)

    def _test_sdpa_rewriter_15_variants(self):
        for variant in ("unsqueeze", "broadcast", "logical_not"):

            def dot_prod_attention(
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                variant: str = variant,
            ) -> torch.Tensor:
                """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
                q = query.transpose(1, 2)
                k = key.transpose(1, 2)
                v = value.transpose(1, 2)
                bs = q.size(0)
                k_len = k.size(-2)
                attn_mask = torch.ones(
                    bs, k_len, dtype=torch.bool, device=query.device
                ).tril(diagonal=0)
                scores = torch.matmul(q, k.transpose(-2, -1)) / 3.0
                if variant == "unsqueeze":
                    attn_mask = (
                        (attn_mask == 0).unsqueeze(1).unsqueeze(1).expand_as(scores)
                    )
                elif variant == "broadcast":
                    attn_mask = (attn_mask == 0).view((bs, 1, 1, k_len))
                elif variant == "logical_not":
                    attn_mask = (
                        torch.logical_not(attn_mask)
                        .view((bs, 1, 1, k_len))
                        .expand_as(scores)
                    )
                scores = scores.masked_fill(attn_mask, -float("inf"))
                weights = torch.nn.functional.softmax(scores, dim=-1)
                return torch.matmul(weights, v)

            self._check_common(dot_prod_attention, check_train=False)

    def _test_sdpa_rewriter_13(self, dtype):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            training: bool,
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            attn_weight = torch.bmm(query, key.transpose(1, 2)).softmax(dim=-1)
            attn_weight = torch.nn.functional.dropout(
                attn_weight, p=0.5, training=training
            )
            return torch.bmm(attn_weight, value)

        tensor_shape = (4, 8, 16)
        args = [
            torch.randn(tensor_shape, device=self.device, dtype=dtype),
            torch.randn(tensor_shape, device=self.device, dtype=dtype),
            torch.randn(tensor_shape, device=self.device, dtype=dtype),
        ]

        self._check_common(
            dot_prod_attention,
            check_train=False,
            args1=args,
            has_dropout=True,
            override_check_equal=True,
            atol=1e-2,
            rtol=1e-2,
        )

    def _test_sdpa_rewriter_13_non_transpose_permute(self, dtype):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            training: bool,
        ) -> torch.Tensor:
            attn_weight = torch.bmm(query, key.permute(1, 2, 0)).softmax(dim=-1)
            attn_weight = torch.nn.functional.dropout(
                attn_weight, p=0.5, training=training
            )
            return torch.bmm(attn_weight, value)

        args = [
            torch.randn((8, 3, 4), device=self.device, dtype=dtype),
            torch.randn((3, 8, 4), device=self.device, dtype=dtype),
            torch.randn((8, 3, 4), device=self.device, dtype=dtype),
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            contains=False,
            has_fuse_pattern=False,
            has_dropout=True,
            check_train=False,
            override_check_equal=True,
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

    def _test_sdpa_rewriter_14(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            attn_mask = torch.ones(
                query.size(1), key.size(1), dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            attn_mask = attn_mask.masked_fill(
                torch.logical_not(attn_mask), -float("inf")
            )
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            return (
                (torch.matmul(q, k.transpose(-2, -1)).div(3.0) + attn_mask)
                .softmax(dim=-1)
                .matmul(v)
            )

        self._check_common(dot_prod_attention)

    def _test_sdpa_rewriter_15(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            bs = q.size(0)
            k_len = k.size(-2)
            attn_mask = torch.ones(
                bs, k_len, dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            scores = torch.matmul(q, k.transpose(-2, -1)) / 3.0
            attn_mask = (attn_mask == 0).view((bs, 1, 1, k_len)).expand_as(scores)
            scores = scores.masked_fill(attn_mask, -float("inf"))
            weights = torch.nn.functional.softmax(scores, dim=-1)
            return torch.matmul(weights, v)

        self._check_common(dot_prod_attention, check_train=False)

    def _test_sdpa_rewriter_15_variants(self):
        for variant in ("unsqueeze", "broadcast", "logical_not"):

            def dot_prod_attention(
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                variant: str = variant,
            ) -> torch.Tensor:
                """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
                q = query.transpose(1, 2)
                k = key.transpose(1, 2)
                v = value.transpose(1, 2)
                bs = q.size(0)
                k_len = k.size(-2)
                attn_mask = torch.ones(
                    bs, k_len, dtype=torch.bool, device=query.device
                ).tril(diagonal=0)
                scores = torch.matmul(q, k.transpose(-2, -1)) / 3.0
                if variant == "unsqueeze":
                    attn_mask = (
                        (attn_mask == 0).unsqueeze(1).unsqueeze(1).expand_as(scores)
                    )
                elif variant == "broadcast":
                    attn_mask = (attn_mask == 0).view((bs, 1, 1, k_len))
                elif variant == "logical_not":
                    attn_mask = (
                        torch.logical_not(attn_mask)
                        .view((bs, 1, 1, k_len))
                        .expand_as(scores)
                    )
                scores = scores.masked_fill(attn_mask, -float("inf"))
                weights = torch.nn.functional.softmax(scores, dim=-1)
                return torch.matmul(weights, v)

            self._check_common(dot_prod_attention, check_train=False)

    def _test_sdpa_rewriter_16(
        self,
        check_train=True,
        override_check_equal=False,
    ):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, training
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            attn_mask = torch.ones(
                query.size(1), key.size(1), dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            attn_mask = attn_mask.masked_fill(
                torch.logical_not(attn_mask), -float("inf")
            )
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            return (
                torch.nn.functional.dropout(
                    (torch.matmul(q, k.transpose(-2, -1)).div(3.0) + attn_mask).softmax(
                        dim=-1
                    ),
                    p=0.4,
                    training=training,
                    inplace=False,
                )
                .to(dtype=query.dtype)
                .matmul(v)
            )

        self._check_common(
            dot_prod_attention,
            contains=False,
            has_dropout=True,
            check_train=check_train,
            override_check_equal=override_check_equal,
        )

        # also check batch_size=1 because the graph is slightly different
        tensor_shape = (1, 2, 16, 32)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            contains=False,
            has_dropout=True,
            check_train=check_train,
            override_check_equal=override_check_equal,
        )

    def _test_sdpa_rewriter_16_fp32_mask(
        self,
        check_train=True,
        override_check_equal=False,
    ):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, training
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            attn_mask = torch.randn(
                query.size(1), key.size(1), dtype=torch.float, device=query.device
            ).tril(diagonal=0)
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            return (
                torch.nn.functional.dropout(
                    (torch.matmul(q, k.transpose(-2, -1)).div(3.0) + attn_mask).softmax(
                        dim=-1
                    ),
                    p=0.4,
                    training=training,
                    inplace=False,
                )
                .to(dtype=query.dtype)
                .matmul(v)
            )

        self._check_common(
            dot_prod_attention,
            contains=False,
            has_dropout=True,
            check_train=check_train,
            override_check_equal=override_check_equal,
        )

        # also check batch_size=1 because the graph is slightly different
        tensor_shape = (1, 2, 16, 32)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            contains=False,
            has_dropout=True,
            check_train=check_train,
            override_check_equal=override_check_equal,
        )

    def _test_sdpa_rewriter_17(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, training
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            bs = q.size(0)
            k_len = k.size(-2)
            attn_mask = torch.ones(
                bs, k_len, dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            scores = torch.matmul(q, k.transpose(-2, -1)) / 3.0
            attn_mask = (attn_mask == 0).view((bs, 1, 1, k_len)).expand_as(scores)
            scores = scores.masked_fill(attn_mask, -float("inf"))
            weights = torch.nn.functional.softmax(scores, dim=-1)
            weights = torch.nn.functional.dropout(
                weights,
                p=0.4,
                training=training,
                inplace=False,
            )
            return torch.matmul(weights, v)

        self._check_common(dot_prod_attention, check_train=False, has_dropout=True)

    def _test_sdpa_rewriter_18(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            causal_mask: torch.Tensor,
        ) -> torch.Tensor:
            # for hf_GPT2 with dropout
            query = query.permute([0, 2, 1, 3])
            key = key.permute([0, 2, 1, 3])
            value = value.permute([0, 2, 1, 3])
            attn_weights = torch.matmul(query, key.permute(0, 1, 3, 2))
            inv_scale = torch.full(
                (), math.sqrt(value.size(-1)), dtype=query.dtype, device=query.device
            )
            attn_weights = attn_weights.div(inv_scale)
            causal_mask_value = torch.full(
                (), torch.finfo(query.dtype).min, dtype=query.dtype, device=query.device
            )
            attn_weights = torch.where(causal_mask, attn_weights, causal_mask_value)
            return (
                (
                    torch.nn.functional.dropout(
                        attn_weights.softmax(dim=-1), 0.0
                    ).matmul(value)
                ),
                key.permute([0, 2, 1, 3]),
                value.permute([0, 2, 1, 3]),
            )

        def dot_prod_attention_v2(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            causal_mask: torch.Tensor,
        ) -> torch.Tensor:
            query = query.permute([0, 2, 1, 3])
            key = key.permute([0, 2, 1, 3])
            value = value.permute([0, 2, 1, 3])
            attn_weights = torch.matmul(query, key.permute(0, 1, 3, 2))
            inv_scale = torch.full(
                (),
                math.sqrt(value.size(-1)) + 0.1,
                dtype=query.dtype,
                device=query.device,
            )
            attn_weights = attn_weights.div(inv_scale)
            causal_mask_value = torch.full(
                (), torch.finfo(query.dtype).min, dtype=query.dtype, device=query.device
            )
            attn_weights = torch.where(causal_mask, attn_weights, causal_mask_value)
            return (
                (
                    torch.nn.functional.dropout(
                        attn_weights.softmax(dim=-1), 0.0
                    ).matmul(value)
                ),
                key.permute([0, 2, 1, 3]),
                value.permute([0, 2, 1, 3]),
            )

        tensor_shape = (4, 2, 16, 32)
        causal_mask = torch.ones(2, 2, dtype=torch.bool, device=self.device).tril(
            diagonal=0
        )
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            causal_mask,
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            contains=False,
            has_dropout=False,
            check_train=False,
        )

        self._check_common(
            dot_prod_attention_v2,
            args1=args,
            atol=2e-3,
            contains=False,
            has_dropout=False,
            check_train=False,
        )

        # also check batch_size=1 because the graph is slightly different
        tensor_shape = (1, 2, 16, 32)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            causal_mask,
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            contains=False,
            has_dropout=False,
            check_train=False,
        )
        self._check_common(
            dot_prod_attention_v2,
            args1=args,
            contains=False,
            atol=2e-3,
            has_dropout=False,
            check_train=False,
        )

    def _test_sdpa_rewriter_19(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            causal_mask: torch.Tensor,
            attn_mask: torch.Tensor,
            training,
        ) -> torch.Tensor:
            attn_weights = torch.matmul(query, key.permute(0, 1, 3, 2))
            inv_scale = torch.full(
                (),
                math.sqrt(value.size(-1)),
                dtype=attn_weights.dtype,
                device=attn_weights.device,
            )
            attn_weights = attn_weights.div(inv_scale)
            causal_mask_value = torch.full(
                (), torch.finfo(query.dtype).min, dtype=query.dtype, device=query.device
            )
            attn_weights = torch.where(causal_mask, attn_weights, causal_mask_value)
            attn_weights = attn_weights + attn_mask
            attn_weights = attn_weights.softmax(dim=-1).type(value.dtype)
            return torch.nn.functional.dropout(
                attn_weights,
                p=0.4,
                training=training,
                inplace=False,
            ).matmul(value)

        def dot_prod_attention_v2(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            causal_mask: torch.Tensor,
            attn_mask: torch.Tensor,
            training,
        ) -> torch.Tensor:
            attn_weights = torch.matmul(query, key.permute(0, 1, 3, 2))
            inv_scale = torch.full(
                (),
                math.sqrt(value.size(-1)) + 0.1,
                dtype=attn_weights.dtype,
                device=attn_weights.device,
            )
            attn_weights = attn_weights.div(inv_scale)
            causal_mask_value = torch.full(
                (), torch.finfo(query.dtype).min, dtype=query.dtype, device=query.device
            )
            attn_weights = torch.where(causal_mask, attn_weights, causal_mask_value)
            attn_weights = attn_weights + attn_mask
            attn_weights = attn_weights.softmax(dim=-1).type(value.dtype)
            return torch.nn.functional.dropout(
                attn_weights,
                p=0.4,
                training=training,
                inplace=False,
            ).matmul(value)

        tensor_shape = (4, 2, 16, 32)
        causal_mask = torch.ones(16, 16, dtype=torch.bool, device=self.device).tril(
            diagonal=0
        )
        attn_mask = torch.randn((16, 16), dtype=torch.float, device=self.device)
        args = [
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            torch.randn(tensor_shape, device=self.device),
            causal_mask,
            attn_mask,
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            contains=False,
            has_dropout=True,
            check_train=False,
        )
        self._check_common(
            dot_prod_attention_v2,
            args1=args,
            contains=False,
            has_dropout=True,
            check_train=False,
        )

    def _test_sdpa_rewriter_20(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, training
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            bs = q.size(0)
            k_len = k.size(-2)
            q = q / math.sqrt(q.size(-1))
            scores = torch.matmul(q, k.transpose(-2, -1))
            attn_mask = torch.ones(
                bs, k_len, dtype=torch.bool, device=query.device
            ).tril(diagonal=0)
            attn_mask = (attn_mask == 0).view((bs, 1, 1, k_len)).expand_as(scores)
            scores = scores.masked_fill(attn_mask, -float("inf"))
            weights = torch.nn.functional.softmax(scores, dim=-1)
            weights = torch.nn.functional.dropout(
                weights,
                p=0.4,
                training=training,
                inplace=False,
            )
            return torch.matmul(weights, v)

        self._check_common(dot_prod_attention, check_train=False, has_dropout=True)

    def _test_sdpa_rewriter_21(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor,
        ) -> torch.Tensor:
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            scores = torch.matmul(query, key.permute(0, 1, 3, 2))
            scores += attn_mask
            attn_weights = scores.float().softmax(dim=-1).type(value.dtype)
            return attn_weights.matmul(value)

        atol = 1e-3
        rtol = 0.2
        if TEST_WITH_ROCM:
            atol = 3e-3
            rtol = 1e-2

        tensor_shapes = [(4, 2, 16, 32), (1, 2, 16, 32)]
        for tensor_shape in tensor_shapes:
            attn_mask = torch.randn((1, 1, 1, 2), dtype=torch.float, device=self.device)
            args = [
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                attn_mask,
            ]
            self._check_common(
                dot_prod_attention,
                args1=args,
                has_dropout=False,
                check_train=False,
                atol=atol,
                rtol=rtol,
            )

    def _test_sdpa_rewriter_22(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor,
        ) -> torch.Tensor:
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            scores = torch.matmul(query, key.permute(0, 1, 3, 2))
            scores += attn_mask
            attn_weights = scores.float().softmax(dim=-1).type(value.dtype)
            return attn_weights.matmul(value), key, value

        tensor_shapes = [(4, 2, 16, 32), (1, 2, 16, 32)]
        for tensor_shape in tensor_shapes:
            attn_mask = torch.randn((1, 1, 2, 2), dtype=torch.float, device=self.device)
            args = [
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                attn_mask,
            ]
            self._check_common(
                dot_prod_attention,
                args1=args,
                has_dropout=False,
                check_train=False,
            )
            # test attn_mask with stride of last dim != 1
            attn_mask_ = attn_mask.transpose(2, 3)
            args[3] = attn_mask_
            self._check_common(
                dot_prod_attention,
                args1=args,
                has_dropout=False,
                check_train=False,
                contains=self.device == "cpu",
            )

    def _test_sdpa_rewriter_23(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
        ) -> torch.Tensor:
            attn_mask = torch.full((1, 1, 1, 2), 0.0, device=query.device)
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            scores = torch.matmul(query, key.permute(0, 1, 3, 2))
            scores += attn_mask
            attn_weights = scores.float().softmax(dim=-1).type(value.dtype)
            return attn_weights.matmul(value), key, value

        tensor_shapes = [(4, 2, 16, 32), (1, 2, 16, 32)]
        for tensor_shape in tensor_shapes:
            args = [
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
                torch.randn(tensor_shape, device=self.device),
            ]
            self._check_common(
                dot_prod_attention,
                args1=args,
                has_dropout=False,
                check_train=False,
            )

    def _test_sdpa_rewriter_24(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, n_head, seq_len, embed_dim)"""
            bs = query.size(0)
            n_head = query.size(1)
            seq_len = query.size(2)
            embed_dim = query.size(3)
            q = query.view(bs * n_head, seq_len, embed_dim)
            k = key.reshape(bs * n_head, seq_len, embed_dim)
            v = value.reshape(bs * n_head, seq_len, embed_dim)
            attn_weights = torch.bmm(q, k.transpose(1, 2))
            attn_weights = attn_weights.view(bs, n_head, seq_len, seq_len) + attn_mask
            attn_weights = attn_weights.view(bs * n_head, seq_len, seq_len)
            attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
            attn_output = torch.bmm(attn_weights, v)
            attn_output = attn_output.view(bs, n_head, seq_len, embed_dim)
            return attn_output

        tensor_shape = (4, 2, 16, 32)
        attn_mask = torch.randn((1, 1, 16, 16), dtype=torch.float, device=self.device)
        args = [
            torch.randn(tensor_shape, device=self.device, dtype=torch.float),
            torch.randn(tensor_shape, device=self.device, dtype=torch.float),
            torch.randn(tensor_shape, device=self.device, dtype=torch.float),
            attn_mask,
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            has_dropout=False,
            check_train=False,
        )

    def _check_sdpa_rewriter_24_bf16(self, attn_mask):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, n_head, seq_len, embed_dim)"""
            bs = query.size(0)
            n_head = query.size(1)
            seq_len = query.size(2)
            embed_dim = query.size(3)
            # autocast keeps the fp32 mask and softmax output, as in HF models
            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                q = query.view(bs * n_head, seq_len, embed_dim)
                k = key.reshape(bs * n_head, seq_len, embed_dim)
                v = value.reshape(bs * n_head, seq_len, embed_dim)
                attn_weights = torch.bmm(q, k.transpose(1, 2))
                attn_weights = (
                    attn_weights.view(bs, n_head, seq_len, seq_len) + attn_mask
                )
                attn_weights = attn_weights.view(bs * n_head, seq_len, seq_len)
                attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
                attn_output = torch.bmm(attn_weights, v)
            attn_output = attn_output.view(bs, n_head, seq_len, embed_dim)
            return attn_output

        tensor_shape = (4, 2, 16, 32)
        args = [
            torch.randn(tensor_shape, device=self.device, dtype=torch.bfloat16),
            torch.randn(tensor_shape, device=self.device, dtype=torch.bfloat16),
            torch.randn(tensor_shape, device=self.device, dtype=torch.bfloat16),
            attn_mask,
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            has_dropout=False,
            check_train=False,
            atol=5e-2,
            rtol=5e-2,
        )

    def _test_sdpa_rewriter_24_bf16(self):
        # bf16 q/k/v with an fp32 mask: pattern 24 is traced for float/half only
        attn_mask = torch.randn((1, 1, 16, 16), dtype=torch.float, device=self.device)
        self._check_sdpa_rewriter_24_bf16(attn_mask)

    def _test_sdpa_rewriter_25(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor,
            training: bool,
        ) -> torch.Tensor:
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            scores = torch.matmul(query, key.permute(0, 1, 3, 2))
            scores += attn_mask
            attn_weights = scores.float().softmax(dim=-1).type(value.dtype)
            attn_weights = torch.nn.functional.dropout(
                attn_weights, p=0.1, training=training
            )
            return attn_weights.matmul(value)

        tensor_shape = (4, 2, 16, 32)
        attn_mask = torch.randn((1, 1, 1, 2), dtype=torch.half, device=self.device)
        args = [
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
            attn_mask,
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            has_dropout=True,
            check_train=False,
        )

    @torch._inductor.config.patch("cache_sdpa_constraint", True)
    def _test_cache_sdpa_constraint_shared_kv_enabled(self):
        """When cache_sdpa_constraint is True and the same tensor feeds both key
        and value in SDPA (PMA pattern), the constraint cache should deduplicate
        the buffer copy, producing fewer copy operations than when disabled."""

        def pma_attention(query, kv):
            return torch.nn.functional.scaled_dot_product_attention(query, kv, kv)

        tensor_shape = (4, 2, 16, 32)
        dtype = torch.float
        query = torch.randn(tensor_shape, device=self.device, dtype=dtype)
        kv = torch.randn(tensor_shape, device=self.device, dtype=dtype)

        counters.clear()
        torch._dynamo.reset()
        result_eager = pma_attention(query, kv)
        result_compiled, (source_code,) = run_and_get_code(
            torch.compile(pma_attention, fullgraph=True),
            query.clone(),
            kv.clone(),
        )
        self.assertEqual(result_eager, result_compiled, atol=1e-3, rtol=0.2)
        copy_count_cached = source_code.count("copy_")
        return copy_count_cached

    @torch._inductor.config.patch("cache_sdpa_constraint", False)
    def _test_cache_sdpa_constraint_shared_kv_disabled(self):
        """When cache_sdpa_constraint is False and the same tensor feeds both key
        and value in SDPA (PMA pattern), the constraint should create separate
        buffer copies, producing more copy operations than when enabled."""

        def pma_attention(query, kv):
            return torch.nn.functional.scaled_dot_product_attention(query, kv, kv)

        tensor_shape = (4, 2, 16, 32)
        dtype = torch.float
        query = torch.randn(tensor_shape, device=self.device, dtype=dtype)
        kv = torch.randn(tensor_shape, device=self.device, dtype=dtype)

        counters.clear()
        torch._dynamo.reset()
        result_eager = pma_attention(query, kv)
        result_compiled, (source_code,) = run_and_get_code(
            torch.compile(pma_attention, fullgraph=True),
            query.clone(),
            kv.clone(),
        )
        self.assertEqual(result_eager, result_compiled, atol=1e-3, rtol=0.2)
        copy_count_uncached = source_code.count("copy_")
        return copy_count_uncached

    def _test_cache_sdpa_constraint_shared_kv(self):
        """Verify that cache_sdpa_constraint=True produces no more copy_
        operations than cache_sdpa_constraint=False when the same tensor feeds
        both key and value in SDPA."""
        copy_count_cached = self._test_cache_sdpa_constraint_shared_kv_enabled()
        copy_count_uncached = self._test_cache_sdpa_constraint_shared_kv_disabled()
        self.assertLessEqual(
            copy_count_cached,
            copy_count_uncached,
            lambda msg: f"{msg}\nExpected caching to produce <= copy_ ops (got {copy_count_cached}) "
            f"vs no caching ({copy_count_uncached})",
        )

    def _test_sdpa_constraint_flexible_kv_layout(self):
        # kv has two SDPA users, so it is realized with a FlexibleLayout before the
        # first SDPA is lowered, and its reads favor a layout with stride(-1) != 1.
        if not PLATFORM_SUPPORTS_FLASH_ATTENTION:
            self.skipTest("requires flash attention")

        def pma_attention(query, a, b, weight):
            x = torch.nn.functional.silu(a).transpose(1, 2) + b.transpose(1, 2)
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * weight
            kv = x.unsqueeze(1).contiguous()
            sdpa = torch.nn.functional.scaled_dot_product_attention
            return sdpa(query, kv, kv) + sdpa(query * 2, kv, kv)

        dtype = torch.float16
        query = torch.randn(4, 1, 8, 64, device=self.device, dtype=dtype)
        a = torch.randn(4, 64, 32, device=self.device, dtype=dtype)
        b = torch.randn(4, 64, 32, device=self.device, dtype=dtype)
        weight = torch.rand(64, device=self.device, dtype=dtype) + 0.5
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out_eager = pma_attention(query, a, b, weight)
            compiled = torch.compile(pma_attention, fullgraph=True)
            out_compiled, (code,) = run_and_get_code(compiled, query, a, b, weight)
        self.assertEqual(out_eager, out_compiled, atol=2e-2, rtol=2e-2)
        # kv gets one buffer (no copy for either SDPA), with stride(-1) == 1.
        kv_strides = re.findall(r"empty_strided_\w+\(\(4, 1, 32, 64\), \((.*?)\)", code)
        self.assertEqual(kv_strides, ["2048, 2048, 64, 1"])

    def _test_sdpa_rewriter_26(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor,
            training: bool,
        ) -> torch.Tensor:
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            scores = torch.matmul(query, key.permute(0, 1, 3, 2))
            scores += attn_mask
            attn_weights = scores.float().softmax(dim=-1).type(value.dtype)
            attn_weights = torch.nn.functional.dropout(
                attn_weights, p=0.1, training=training
            )

            return attn_weights.matmul(value), key, value

        tensor_shape = (4, 2, 16, 32)
        attn_mask = torch.randn((1, 1, 1, 2), dtype=torch.half, device=self.device)
        args = [
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
            attn_mask,
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            has_dropout=True,
            check_train=False,
        )

    def _test_sdpa_rewriter_27(self):
        def dot_prod_attention(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            training: bool,
        ) -> torch.Tensor:
            attn_mask = torch.full(
                (1, 1, 1, 2), 0.0, dtype=torch.half, device=query.device
            )
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            scores = torch.matmul(query, key.permute(0, 1, 3, 2))
            scores += attn_mask
            attn_weights = scores.float().softmax(dim=-1).type(value.dtype)
            attn_weights = torch.nn.functional.dropout(
                attn_weights, p=0.1, training=training
            )
            return attn_weights.matmul(value), key, value

        tensor_shape = (4, 2, 16, 32)
        args = [
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            has_dropout=True,
            check_train=False,
        )

    def _test_sdpa_rewriter_29(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            scale = 1.0 / query.size(-1) ** 0.5
            q = torch.ops.aten.mul.Scalar(q, scale)
            k_t = torch.ops.aten.mul.Scalar(k.transpose(-2, -1), scale)
            attn_mask = torch.zeros(
                1, 1, query.size(1), key.size(1), device=query.device, dtype=query.dtype
            )
            attn_weight = (q @ k_t) + attn_mask
            attn_weight = torch.ops.aten._safe_softmax(attn_weight, -1)
            return attn_weight @ v

        for dtype in [torch.half, torch.float]:
            # batch_size > 1 (generates clone nodes), also exercise training.
            tensor_shape = (2, 8, 4, 16)
            args = [
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
            ]
            self._check_common(
                dot_prod_attention, args1=args, dtype=dtype, check_train=True
            )

            # batch_size = 1 (no clone)
            tensor_shape_bs1 = (1, 8, 4, 16)
            args_bs1 = [
                torch.randn(tensor_shape_bs1, device=self.device, dtype=dtype),
                torch.randn(tensor_shape_bs1, device=self.device, dtype=dtype),
                torch.randn(tensor_shape_bs1, device=self.device, dtype=dtype),
            ]
            self._check_common(
                dot_prod_attention, args1=args_bs1, dtype=dtype, check_train=False
            )

    def _test_sdpa_rewriter_30(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            scale = 1.0 / query.size(-1) ** 0.5
            q = torch.ops.aten.mul.Scalar(q, scale)
            k_t = torch.ops.aten.mul.Scalar(k.transpose(-2, -1), scale)
            attn_weight = q @ k_t
            attn_weight = torch.ops.aten._safe_softmax(attn_weight, -1)
            return attn_weight @ v

        for dtype in [torch.half, torch.float]:
            # batch_size > 1 (generates clone nodes), also exercise training.
            tensor_shape = (2, 8, 4, 16)
            args = [
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
                torch.randn(tensor_shape, device=self.device, dtype=dtype),
            ]
            self._check_common(
                dot_prod_attention, args1=args, dtype=dtype, check_train=True
            )

            # batch_size = 1 (no clone)
            tensor_shape_bs1 = (1, 8, 4, 16)
            args_bs1 = [
                torch.randn(tensor_shape_bs1, device=self.device, dtype=dtype),
                torch.randn(tensor_shape_bs1, device=self.device, dtype=dtype),
                torch.randn(tensor_shape_bs1, device=self.device, dtype=dtype),
            ]
            self._check_common(
                dot_prod_attention, args1=args_bs1, dtype=dtype, check_train=False
            )

    def _test_sdpa_rewriter_31(self):
        def dot_prod_attention(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            """Input tensors assumed to have shape (batch_size, seq_len, n_head, embed_dim)"""
            S, L = query.size(1), key.size(1)
            causal = torch.ones(S, L, dtype=torch.bool, device=query.device).tril()
            attn_mask = torch.zeros(S, L, dtype=query.dtype, device=query.device)
            attn_mask = attn_mask.masked_fill(~causal, float("-inf"))
            q = query.permute(0, 2, 1, 3)
            k = key.permute(0, 2, 1, 3)
            v = value.permute(0, 2, 1, 3)
            scale = 1.0 / math.sqrt(key.shape[-1])
            return (
                (torch.matmul(q, k.transpose(-2, -1)).mul(scale) + attn_mask)
                .softmax(dim=-1)
                .matmul(v)
            )

        on_mi200 = self.device == GPU_TYPE and isRocmArchAnyOf(MI200_ARCH)
        for dtype in [torch.half, torch.float]:
            prefix = "_sfdp_pattern_31" + ("_half" if dtype == torch.half else "")
            # MI200: the eager fp16 reference backward uses the bf16-intermediate
            # alt implementation and is the less accurate side (see
            # _test_sdpa_rewriter_1); measured max grad diff 2.1e-3.
            atol = 4e-3 if on_mi200 and dtype == torch.half else 1e-3
            for bs in [2, 1]:
                # batch_size = 1 traces without clone nodes, so it needs its own pattern
                args = [
                    torch.randn((bs, 8, 4, 16), device=self.device, dtype=dtype)
                    for _ in range(3)
                ]
                name = prefix + ("_bs1" if bs == 1 else "")
                self._check_common(
                    dot_prod_attention,
                    args1=args,
                    atol=atol,
                    dtype=dtype,
                    check_train=bs > 1,
                    expected_fused_attention_patterns={
                        False: name + "_inference",
                        True: name + "_training",
                    },
                )

    def _test_sdpa_rewriter_32(self):
        def sink_attention(
            query, key, value, drop_first=False, sink_width=1, scalar_mask=False
        ):
            """Input tensors assumed to have shape (batch_size, n_head, seq_len, embed_dim)"""
            S, L = query.size(-2), key.size(-2)
            # per-query position bias and sink logits computed from the inputs
            bias = query[..., :1] * key[..., :1].transpose(-2, -1)
            sinks = query[..., :sink_width]
            causal = torch.ones(S, L, dtype=torch.bool, device=query.device).tril()
            attn_mask = torch.zeros(S, L, dtype=query.dtype, device=query.device)
            attn_mask = attn_mask.masked_fill(~causal, float("-inf"))
            if scalar_mask:
                attn_mask = 0.5
            # use 1/D, so a dropped scale is caught
            scale = 1.0 / key.shape[-1]
            attn_weight = torch.matmul(query, key.transpose(-2, -1)) * scale
            attn_weight = attn_weight + bias
            attn_weight = attn_weight + attn_mask
            combined = torch.cat([attn_weight, sinks], dim=-1).float()
            probs = combined.softmax(dim=-1)
            # drop_first keeps the sink and drops a real key
            probs = probs[..., 1:] if drop_first else probs[..., :-1]
            return probs.to(query.dtype).matmul(value)

        for dtype in [torch.half, torch.float]:
            name = "_sfdp_pattern_32" + ("_half" if dtype == torch.half else "")
            for bs in [2, 1]:
                # without a permute, batch_size = 1 is matched by the same pattern
                args = [
                    torch.randn((bs, 4, 8, 16), device=self.device, dtype=dtype)
                    for _ in range(3)
                ]
                self._check_common(
                    sink_attention,
                    args1=args,
                    dtype=dtype,
                    check_train=False,
                    expected_fused_attention_patterns={False: name + "_inference"},
                )

        # key lengths that pad by 3 and by 1 rather than by 8
        q = torch.randn((2, 4, 8, 16), device=self.device)
        for L in [13, 15]:
            k, v = (torch.randn((2, 4, L, 16), device=self.device) for _ in range(2))
            self._check_common(sink_attention, args1=[q, k, v], check_train=False)

        # a dynamic key length compiles once across the kv_len % 8 boundaries
        torch._dynamo.reset()
        counters.clear()
        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(sink_attention, backend=cnt)
        for L in [13, 15, 16]:
            k, v = (torch.randn((2, 4, L, 16), device=self.device) for _ in range(2))
            torch._dynamo.mark_dynamic(k, 2)
            torch._dynamo.mark_dynamic(v, 2)
            out = compiled(q, k, v)
            self.assertEqual(out, sink_attention(q, k, v), atol=1e-3, rtol=0.2)
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(counters["inductor"]["fuse_attention"], 1)

        # reject fusion when the slice removes a real key instead of sink
        args = [torch.randn((2, 4, 8, 16), device=self.device) for _ in range(3)]
        self._check_common(
            functools.partial(sink_attention, drop_first=True),
            args1=args,
            contains=False,
            has_fuse_pattern=False,
            check_train=False,
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

        # a sink wider than one column; value has to cover the extra column,
        # so the key/value length check is what rejects it
        q, k = (torch.randn((2, 4, 8, 16), device=self.device) for _ in range(2))
        v = torch.randn((2, 4, 9, 16), device=self.device)
        self._check_common(
            functools.partial(sink_attention, sink_width=2),
            args1=[q, k, v],
            contains=False,
            has_fuse_pattern=False,
            check_train=False,
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

        # a python scalar in place of the mask
        self._check_common(
            functools.partial(sink_attention, scalar_mask=True),
            args1=args,
            contains=False,
            has_fuse_pattern=False,
            check_train=False,
        )
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)

    def _test_sdpa_rewriter_28(self):
        def dot_prod_attention(
            qkv: torch.Tensor,
            training: bool,
        ) -> torch.Tensor:
            q, k, v = qkv.permute(1, 0, 2, 4, 3).unbind(0)
            scores = torch.matmul(q, k.transpose(-2, -1))
            scores = scores.mul(0.2)
            attn_weights = scores.softmax(dim=-1)
            attn_weights = torch.nn.functional.dropout(
                attn_weights, p=0.1, training=training
            )
            return attn_weights.matmul(v)

        tensor_shape = (2, 3, 4, 16, 8)
        args = [
            torch.randn(tensor_shape, dtype=torch.half, device=self.device),
        ]
        self._check_common(
            dot_prod_attention,
            args1=args,
            contains=False,
            has_dropout=True,
            check_train=True,
        )


class TestSDPAPatternRegistration(TestCase):
    def test_inference_only_patterns_not_registered_for_training(self):
        from torch._inductor.fx_passes import fuse_attention

        inference_only_patterns = [
            "_sfdp_pattern_13",
            "_sfdp_pattern_15",
            "_sfdp_pattern_17",
            "_sfdp_pattern_18",
            "_sfdp_pattern_19",
            "_sfdp_pattern_20",
            "_sfdp_pattern_21",
            "_sfdp_pattern_22",
            "_sfdp_pattern_23",
            "_sfdp_pattern_24",
            "_sfdp_pattern_32",
        ]
        self.assertEqual(
            inference_only_patterns,
            sorted(fuse_attention._INFERENCE_ONLY_SFDP_PATTERNS),
        )

        registered_names = [
            name for name, _ in fuse_attention._get_sfdp_patterns(torch.device("cpu"))
        ]
        unexpected_training_names = sorted(
            name
            for name in registered_names
            if name.endswith("_training")
            and any(
                name.startswith(f"{pattern_name}_")
                for pattern_name in inference_only_patterns
            )
        )
        self.assertEqual([], unexpected_training_names)

        missing_inference_names = sorted(
            pattern_name
            for pattern_name in inference_only_patterns
            if not any(
                name.endswith("_inference") and name.startswith(f"{pattern_name}_")
                for name in registered_names
            )
        )
        self.assertEqual([], missing_inference_names)


class TestAttentionFusionDeviceRouting(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _match_for(self, device, **extra_kwargs):
        dev = torch.device(device)
        tensor = SimpleNamespace(dtype=torch.float32, device=dev)
        node = SimpleNamespace(meta={"val": tensor})
        return SimpleNamespace(
            kwargs={"query": node, "key": node, "value": node, **extra_kwargs},
            nodes=[],
        )

    def test_keep_attention_on_math_path(self, device):
        from torch._inductor.fx_passes import fuse_attention

        tensor_shape = (4, 16, 2, 32)
        query = torch.randn(tensor_shape, device=device)
        key = torch.randn(tensor_shape, device=device)
        value = torch.randn(tensor_shape, device=device)
        attn_mask = torch.zeros(1, 1, 16, 16, device=device)
        inv_scale = 3.0
        dropout_p = 0.4

        sdpa_calls = 0

        def fake_sdpa(*args, **kwargs):
            nonlocal sdpa_calls
            sdpa_calls += 1
            return torch.empty_like(query.transpose(1, 2))

        counters.clear()
        with mock.patch.object(
            fuse_attention, "_scaled_dot_product_attention", fake_sdpa
        ):
            fuse_attention._sfdp_replacement_16(
                query, key, value, attn_mask, inv_scale, dropout_p
            )

        # CUDA keeps pattern 16 on the explicit math path (no fused SDPA call);
        # every other device calls fused SDPA.
        self.assertEqual(counters["inductor"]["fuse_attention"], 1)
        on_cuda = torch.device(device).type == "cuda" and torch.version.hip is None
        self.assertEqual(sdpa_calls, 0 if on_cuda else 1)

    @recover_orig_fp32_precision
    def test_zero_scale_rejection(self, device):
        from torch._inductor.fx_passes.fuse_attention import (
            _sfdp_extra_check,
            _sfdp_params_check,
        )

        # Fuse fp32 attention on CUDA too, so False below comes from the zero
        # check and not from _sfdp_params_check's fp32 gate. The factory passes
        # the flag down to _sfdp_params_check, which checks match.kwargs.
        torch.backends.cuda.matmul.fp32_precision = "tf32"

        # The zero check runs before the dtype/precision gates, so any device
        # rejects 0.0, -0.0 and the int 0 with the flag set.
        for inv_scale in (0.0, -0.0, 0):
            match = self._match_for(device, inv_scale=inv_scale)
            self.assertFalse(_sfdp_params_check(match, reject_zero_scale=True))
            self.assertFalse(_sfdp_extra_check(reject_zero_scale=True)(match))

        # A nonzero scale fuses through both guards.
        match = self._match_for(device, inv_scale=0.5)
        self.assertTrue(_sfdp_params_check(match, reject_zero_scale=True))
        self.assertTrue(_sfdp_extra_check(reject_zero_scale=True)(match))

    @recover_orig_fp32_precision
    def test_zero_hint_symint_scale_rejection(self, device):
        from torch._dynamo.source import LocalSource
        from torch._inductor.fx_passes.fuse_attention import _sfdp_params_check
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        torch.backends.cuda.matmul.fp32_precision = "tf32"

        shape_env = ShapeEnv()
        source = LocalSource("batch")
        symint = shape_env.create_symintnode(
            shape_env.create_symbol(
                2, source, dynamic_dim=DimDynamic.DYNAMIC, constraint_dim=None
            ),
            hint=2,
            source=source,
        )
        scale_node = torch.fx.Graph().placeholder("scale")
        scale_node.meta["val"] = symint - 2
        match = self._match_for(device, inv_scale=scale_node)
        self.assertFalse(_sfdp_params_check(match, reject_zero_scale=True))

        # A nonzero-hint symbolic scale is not zero and stays fuse-eligible.
        scale_node.meta["val"] = symint + 2
        match = self._match_for(device, inv_scale=scale_node)
        self.assertTrue(_sfdp_params_check(match, reject_zero_scale=True))

    def test_fp32_fusion_gated_by_precision(self, device):
        from torch._inductor.fx_passes.fuse_attention import _sfdp_params_check

        match = self._match_for(device)
        matmul = torch.backends.cuda.matmul
        saved = matmul.fp32_precision
        try:
            if torch.device(device).type == "cuda":
                # CUDA blocks fp32 fusion under "ieee" and allows it under "tf32".
                matmul.fp32_precision = "ieee"
                self.assertFalse(_sfdp_params_check(match))
                matmul.fp32_precision = "tf32"
                self.assertTrue(_sfdp_params_check(match))
            else:
                # Non-CUDA inherits the base fall-through and fuses regardless.
                for precision in ("tf32", "ieee"):
                    matmul.fp32_precision = precision
                    self.assertTrue(_sfdp_params_check(match))
        finally:
            matmul.fp32_precision = saved


instantiate_device_type_tests(TestAttentionFusionDeviceRouting, globals())


if HAS_XPU_AND_TRITON or (HAS_CUDA_AND_TRITON and PLATFORM_SUPPORTS_FUSED_ATTENTION):

    class SDPAPatternRewriterGpuTests(TestSDPAPatternRewriterTemplate):
        device = GPU_TYPE
        test_sdpa_rewriter_1_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_1
        test_sdpa_rewriter_1_freezing = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_1_freezing
        )
        test_insignificant_strides = (
            TestSDPAPatternRewriterTemplate._test_insignificant_strides
        )
        test_pattern_fails_with_reuse_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_reuse
        )
        test_sdpa_rewriter_2_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_2
        test_sdpa_rewriter_3_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_3
        test_sdpa_rewriter_4_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_4
        test_sdpa_rewriter_5_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_5
        test_sdpa_rewriter_6_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_6
        test_sdpa_rewriter_7_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_7
        test_sdpa_rewriter_8_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_8
        test_sdpa_rewriter_9_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_9
        test_sdpa_rewriter_10_gpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_10
        )
        test_pattern_fails_with_tensor_factor_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_tensor_factor
        )
        test_pattern_fails_with_tensor_scale_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_tensor_scale
        )
        test_pattern_fuses_with_symint_scale_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fuses_with_symint_scale
        )
        test_pattern_fuses_with_symint_scale_div_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fuses_with_symint_scale_div
        )
        test_pattern_fails_with_symfloat_scale_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_symfloat_scale
        )
        test_pattern_fails_with_zero_scale_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_zero_scale
        )
        test_pattern_fails_with_masked_zero_scale_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_masked_zero_scale
        )
        test_pattern_fuses_with_mul_zero_scale_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fuses_with_mul_zero_scale
        )
        test_pattern_fails_with_unsupported_mask_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_unsupported_mask
        )
        test_pattern_fails_with_batch_permuted_key_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_batch_permuted_key
        )
        test_pattern_fails_with_non_last_dim_softmax_gpu = TestSDPAPatternRewriterTemplate._test_pattern_fails_with_non_last_dim_softmax
        test_pattern_fails_with_mismatched_view_grouping_gpu = TestSDPAPatternRewriterTemplate._test_pattern_fails_with_mismatched_view_grouping
        test_pattern_fails_with_lower_rank_inputs_gpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_lower_rank_inputs
        )
        test_sdpa_rewriter_stacked_layers_with_mask_gpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_stacked_layers_with_mask
        )
        test_sdpa_rewriter_11_gpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_11
        )
        test_sdpa_rewriter_12_gpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_12
        )
        test_sdpa_prev_13_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_prev_13
        test_sdpa_prev_14_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_prev_14
        test_sdpa_prev_15_gpu = TestSDPAPatternRewriterTemplate._test_sdpa_prev_15
        test_sdpa_rewriter_13_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_13, dtype=torch.half
        )
        test_sdpa_rewriter_14_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_14
        )
        test_sdpa_rewriter_15_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_15
        )
        test_sdpa_rewriter_15_variants_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_15_variants
        )
        if TEST_WITH_ROCM:
            test_sdpa_rewriter_16_gpu = functools.partialmethod(
                TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_16
            )
            test_sdpa_rewriter_16_fp32_mask_gpu = functools.partialmethod(
                TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_16_fp32_mask
            )
        elif GPU_TYPE == "cuda":
            test_sdpa_rewriter_16_inference_gpu = functools.partialmethod(
                TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_16,
                check_train=False,
                override_check_equal=True,
            )
        test_sdpa_rewriter_17_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_17
        )
        test_sdpa_rewriter_18_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_18
        )
        test_sdpa_rewriter_19_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_19
        )
        test_sdpa_rewriter_20_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_20
        )
        test_sdpa_rewriter_21_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_21
        )
        test_sdpa_rewriter_22_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_22
        )
        test_sdpa_rewriter_23_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_23
        )
        test_sdpa_rewriter_24_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_24
        )
        test_sdpa_rewriter_24_bf16_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_24_bf16
        )
        test_cache_sdpa_constraint_shared_kv_gpu = (
            TestSDPAPatternRewriterTemplate._test_cache_sdpa_constraint_shared_kv
        )
        test_sdpa_constraint_flexible_kv_layout_gpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_constraint_flexible_kv_layout
        )
        test_sdpa_rewriter_28_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_28
        )
        test_sdpa_rewriter_29_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_29
        )
        test_sdpa_rewriter_30_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_30
        )
        test_sdpa_rewriter_31_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_31
        )
        test_sdpa_rewriter_32_gpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_32
        )
        if HAS_XPU_AND_TRITON:
            test_sdpa_rewriter_25_gpu = functools.partialmethod(
                TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_25
            )
            test_sdpa_rewriter_26_gpu = functools.partialmethod(
                TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_26
            )
            test_sdpa_rewriter_27_gpu = functools.partialmethod(
                TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_27
            )

        @skipIfXpu(msg="FIXME: ENable for XPU")
        def test_skip_non_tf32(self):
            try:
                orig = torch.backends.cuda.matmul.fp32_precision
                torch.backends.cuda.matmul.fp32_precision = "ieee"

                class Model(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.inv_scale = 1.0 / 8**0.5
                        self.query = torch.nn.Linear(64, 64)
                        self.key = torch.nn.Linear(64, 64)
                        self.value = torch.nn.Linear(64, 64)

                    def forward(self, x1, attn_mask):
                        q = self.query(x1).permute([0, 2, 1, 3])
                        k = self.key(x1).permute([0, 2, 1, 3])
                        v = self.value(x1).permute([0, 2, 1, 3])
                        t1 = torch.matmul(q, k.transpose(-2, -1))
                        t2 = t1.div(self.inv_scale)
                        t3 = t2 + attn_mask
                        t4 = t3.softmax(dim=-1)
                        t5 = t4.matmul(v)
                        return t5

                func = Model().to("cuda")
                x1 = torch.randn(1, 16, 64, 64, device="cuda")
                attn_mask = torch.zeros(1, 1, 16, 16, device="cuda")
                test_inputs = [x1, attn_mask]

                out, code = run_and_get_code(torch.compile(func), *test_inputs)
                FileCheck().check_not("scaled_dot_product").run(code[0])
                self.assertEqual(out, func(*test_inputs))

            finally:
                torch.backends.cuda.matmul.fp32_precision = orig

    class SDPAPatternRewriterGpuDynamicTests(SDPAPatternRewriterGpuTests):
        use_static_shapes = False


if RUN_CPU:

    class SDPAPatternRewriterCpuTests(TestSDPAPatternRewriterTemplate):
        hw_classification = HardwareClassification.CPU
        device = "cpu"
        test_sdpa_rewriter_1_cpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_1
        test_pattern_fails_with_reuse_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_reuse
        )
        test_sdpa_rewriter_2_cpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_2
        test_sdpa_rewriter_5_cpu = TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_5
        test_pattern_fails_with_tensor_factor_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_tensor_factor
        )
        test_pattern_fails_with_tensor_scale_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_tensor_scale
        )
        test_pattern_fuses_with_symint_scale_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fuses_with_symint_scale
        )
        test_pattern_fuses_with_symint_scale_div_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fuses_with_symint_scale_div
        )
        test_pattern_fails_with_symfloat_scale_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_symfloat_scale
        )
        test_pattern_fails_with_zero_scale_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_zero_scale
        )
        test_pattern_fails_with_masked_zero_scale_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_masked_zero_scale
        )
        test_pattern_fuses_with_mul_zero_scale_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fuses_with_mul_zero_scale
        )
        test_pattern_fails_with_unsupported_mask_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_unsupported_mask
        )
        test_pattern_fails_with_batch_permuted_key_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_batch_permuted_key
        )
        test_pattern_fails_with_non_last_dim_softmax_cpu = TestSDPAPatternRewriterTemplate._test_pattern_fails_with_non_last_dim_softmax
        test_pattern_fails_with_mismatched_view_grouping_cpu = TestSDPAPatternRewriterTemplate._test_pattern_fails_with_mismatched_view_grouping
        test_pattern_fails_with_lower_rank_inputs_cpu = (
            TestSDPAPatternRewriterTemplate._test_pattern_fails_with_lower_rank_inputs
        )
        test_sdpa_rewriter_stacked_layers_with_mask_cpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_stacked_layers_with_mask
        )
        test_sdpa_rewriter_11_cpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_11
        )
        test_sdpa_rewriter_12_cpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_12
        )
        test_sdpa_prev_13_cpu = TestSDPAPatternRewriterTemplate._test_sdpa_prev_13
        test_sdpa_prev_14_cpu = TestSDPAPatternRewriterTemplate._test_sdpa_prev_14
        test_sdpa_prev_15_cpu = TestSDPAPatternRewriterTemplate._test_sdpa_prev_15
        test_sdpa_rewriter_13_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_13, dtype=torch.float32
        )
        test_sdpa_rewriter_14_cpu = (
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_14
        )
        test_sdpa_rewriter_15_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_15
        )
        test_sdpa_rewriter_15_variants_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_15_variants
        )
        test_sdpa_rewriter_16_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_16
        )
        test_sdpa_rewriter_16_fp32_mask_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_16_fp32_mask
        )
        test_sdpa_rewriter_17_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_17
        )
        test_sdpa_rewriter_18_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_18
        )
        test_sdpa_rewriter_19_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_19
        )
        test_sdpa_rewriter_20_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_20
        )
        test_sdpa_rewriter_21_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_21
        )
        test_sdpa_rewriter_22_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_22
        )
        test_sdpa_rewriter_23_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_23
        )
        test_sdpa_rewriter_24_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_24
        )
        test_sdpa_rewriter_24_bf16_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_24_bf16
        )
        test_cache_sdpa_constraint_shared_kv_cpu = (
            TestSDPAPatternRewriterTemplate._test_cache_sdpa_constraint_shared_kv
        )
        test_sdpa_rewriter_28_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_28
        )
        test_sdpa_rewriter_29_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_29
        )
        test_sdpa_rewriter_30_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_30
        )
        test_sdpa_rewriter_31_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_31
        )
        test_sdpa_rewriter_32_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_32
        )

    class SDPAPatternRewriterCpuDynamicTests(SDPAPatternRewriterCpuTests):
        use_static_shapes = False

    class SDPAPatternRewriterPatternGuardCpuTests(TestSDPAPatternRewriterTemplate):
        hw_classification = HardwareClassification.CPU
        device = "cpu"
        test_sdpa_rewriter_13_non_transpose_permute_cpu = functools.partialmethod(
            TestSDPAPatternRewriterTemplate._test_sdpa_rewriter_13_non_transpose_permute,
            dtype=torch.float32,
        )


if __name__ == "__main__":
    if IS_LINUX or IS_WINDOWS:
        run_tests()
