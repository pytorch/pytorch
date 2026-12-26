# Owner(s): ["module: inductor"]
import copy
import os
import types
import unittest
from collections.abc import Callable

import torch
import torch._dynamo.config as dynamo_config
import torch._inductor.config as inductor_config
import torch._inductor.fx_passes.post_grad
import torch._inductor.pattern_matcher as pattern_matcher
import torch.nn.functional as F
from torch._dynamo.source import ConstantSource
from torch._dynamo.utils import count_calls, counters, detect_fake_mode
from torch._higher_order_ops.auto_functionalize import auto_functionalized
from torch._higher_order_ops.out_dtype import out_dtype
from torch._inductor.fx_passes import joint_graph
from torch._inductor.fx_passes.replace_random import replace_random_passes
from torch._inductor.fx_utils import get_node_storage
from torch._inductor.pattern_matcher import (
    Arg,
    CallFunction,
    fwd_only,
    gen_pattern,
    gen_pattern_and_search_gm,
    GetAttr,
    is_mutation_op,
    KeywordArg,
    Match,
    PatternMatcherPass,
    PatternPrettyPrinter,
    register_graph_pattern,
    register_replacement,
    ReplacementPatternEntry,
    stable_topological_sort,
)
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch._library.opaque_object import (
    CustomClassBase,
    get_opaque_type_name,
    register_custom_class,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_BF16, xfailIfSM89
from torch.testing._internal.common_device_type import skipCUDAIf
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU, IS_BIG_GPU
from torch.testing._internal.logging_utils import LoggingTestCase, make_logging_test
from torch.utils import _pytree as pytree


aten = torch.ops.aten
convert = torch.ops.prims.convert_element_type.default


class OpaqueScaleFactor(CustomClassBase):
    def __init__(self, val):
        self.val = val

    def __eq__(self, other):
        return isinstance(other, OpaqueScaleFactor) and self.val == other.val

    def __hash__(self):
        return hash(self.val)

    def __fx_repr__(self):
        return (
            f"OpaqueScaleFactor({self.val!r})",
            {"OpaqueScaleFactor": OpaqueScaleFactor},
        )


register_custom_class(OpaqueScaleFactor, typ="constant", hoist=True)


@instantiate_parametrized_tests
class TestPatternMatcher(TestCase):
    device_type = GPU_TYPE

    def common(
        self,
        fn,
        args,
        expected_matches,
        expected_nodes,
        additional_check=lambda code: None,
        reference_in_float=False,
    ):
        counters.clear()
        torch.manual_seed(42)
        if reference_in_float:
            ref_inputs = pytree.tree_map_only(
                torch.Tensor, lambda x: x.to(torch.float32), args
            )
        else:
            ref_inputs = args
        expected = fn(*ref_inputs)
        torch.manual_seed(42)
        actual, codes = run_and_get_code(torch.compile(fn), *args)
        if len(codes) == 1:
            codes = codes[0]
        torch.testing.assert_close(actual, expected, check_dtype=not reference_in_float)

        self.assertEqual(
            counters["inductor"]["pattern_matcher_count"], expected_matches
        )
        self.assertEqual(counters["inductor"]["pattern_matcher_nodes"], expected_nodes)
        additional_check(codes)
        counters.clear()

    @inductor_config.patch(max_autotune_gemm=True)
    def test_mm_plus_mm(self):
        def fn(a, b, c, d):
            return torch.add(torch.mm(a, b), torch.mm(c, d))

        # when m1 == n1 and m2 == n2, mm_plus_mm can be matched to fused op
        fusible_args_list = [
            (
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
            ),
            (
                torch.randn(1, 4, device=GPU_TYPE),
                torch.randn(4, 2, device=GPU_TYPE),
                torch.randn(1, 5, device=GPU_TYPE),
                torch.randn(5, 2, device=GPU_TYPE),
            ),
        ]
        for args in fusible_args_list:
            self.common(fn, args, 1, 3)

        # if not fusible, it can only match add(mm())
        unfusible_args_list = [
            # https://github.com/pytorch/pytorch/issues/100670.
            (
                torch.randn(1, 4, device=GPU_TYPE),
                torch.randn(4, 2, device=GPU_TYPE),
                torch.randn(1, 2, device=GPU_TYPE),
                torch.randn(2, 1, device=GPU_TYPE),
            ),
            (
                torch.randn(1, 2, device=GPU_TYPE),
                torch.randn(2, 1, device=GPU_TYPE),
                torch.randn(1, 4, device=GPU_TYPE),
                torch.randn(4, 2, device=GPU_TYPE),
            ),
        ]
        for args in unfusible_args_list:
            self.common(fn, args, 1, 2)

    def _test_fused_int_mm_mul_impl(self, fn, args, fused_int_mm_mul_expected=True):
        torch._dynamo.reset()
        counters.clear()
        ref = fn(*args)
        test, (code,) = run_and_get_code(torch.compile(fn, mode="max-autotune"), *args)
        self.assertEqual("triton_tem_fused__int" in code, fused_int_mm_mul_expected)
        if fused_int_mm_mul_expected:
            indices = ~ref.isinf()
            torch.testing.assert_close(
                ref[indices], test[indices]
            )  # also checks that dtype is correct

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "need sm_80")
    @inductor_config.patch(
        {
            "benchmark_template_fusion": False,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm": True,
        }
    )
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_fused_int_mm_mul(self):
        def fn1(a, b, c):
            return out_dtype(torch.ops.aten.mm.default, torch.int32, a, b) * c

        def fn2(a, b, c):
            return (out_dtype(torch.ops.aten.mm.default, torch.int32, a, b) * c).to(
                torch.bfloat16
            )

        args_list = [
            (
                torch.randint(-128, 127, (32, 32), dtype=torch.int8, device=GPU_TYPE),
                torch.randint(-128, 127, (32, 8), dtype=torch.int8, device=GPU_TYPE),
                torch.randn((32, 1), dtype=torch.float16, device=GPU_TYPE) * 0 + 0.5,
            ),
            (
                torch.randint(-128, 127, (32, 32), dtype=torch.int8, device=GPU_TYPE),
                torch.randint(-128, 127, (32, 8), dtype=torch.int8, device=GPU_TYPE),
                torch.randn((1, 8), dtype=torch.bfloat16, device=GPU_TYPE),
            ),
            (
                torch.randint(-128, 127, (32, 32), dtype=torch.int8, device=GPU_TYPE),
                torch.randint(-128, 127, (32, 8), dtype=torch.int8, device=GPU_TYPE),
                torch.randn((1, 8), dtype=torch.float32, device=GPU_TYPE),
            ),
        ]

        for args in args_list:
            self._test_fused_int_mm_mul_impl(fn1, args, True)
            self._test_fused_int_mm_mul_impl(fn2, args, True)

    def test_duplicate_search(self):
        from collections.abc import Callable, Iterable

        import torch
        from torch._inductor.pattern_matcher import (
            fwd_only,
            PatternMatcherPass,
            register_replacement,
        )

        def pattern1(x: torch.Tensor) -> torch.Tensor:
            return x + 1

        def replacement1(x: torch.Tensor) -> torch.Tensor:
            return x - 1

        def pattern2(x: torch.Tensor) -> torch.Tensor:
            return x + 2

        def replacement2(x: torch.Tensor) -> torch.Tensor:
            return x - 2

        patterns = PatternMatcherPass()
        inputs = [torch.empty(4, 5, dtype=torch.float32, device=GPU_TYPE)]
        register_replacement(pattern1, replacement1, inputs, fwd_only, patterns)
        register_replacement(pattern2, replacement2, inputs, fwd_only, patterns)

        count = 0

        def custom_pass(graph: torch.fx.Graph):
            nonlocal count
            count = patterns.apply(graph)

        def custom_backend(
            graph: torch.fx.GraphModule, example_inputs: Iterable[torch.Tensor]
        ) -> Callable:
            from torch._inductor import config

            current_config = config.shallow_copy_dict()
            from torch._inductor.compile_fx import compile_fx

            current_config["post_grad_custom_post_pass"] = custom_pass
            return compile_fx(graph, example_inputs, config_patches=current_config)

        @torch.compile(backend=custom_backend)
        def f(x: torch.Tensor) -> torch.Tensor:
            y = x + 1
            y2 = y.relu() + 2
            return y2

        def f_replaced(x: torch.Tensor) -> torch.Tensor:
            y = x - 1
            y2 = y.relu() - 2
            return y2

        inp = torch.rand(3, 5, device=GPU_TYPE)
        self.assertEqual(f(inp), f_replaced(inp))
        self.assertEqual(count, 2)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "need sm_80")
    @inductor_config.patch(
        {
            "benchmark_template_fusion": False,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm": True,
        }
    )
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    @inductor_config.patch(force_fuse_int_mm_with_mul=True)
    @inductor_config.patch("test_configs.runtime_triton_dtype_assert", True)
    def test_fused_int_mm_mul_epilogue(self):
        def fn1(a, b, c):
            return (
                (out_dtype(torch.ops.aten.mm.default, torch.int32, a, b) * c) * 0.5
            ).relu()

        def fn2(a, b, c):
            return (
                (out_dtype(torch.ops.aten.mm.default, torch.int32, a, b) * c).to(
                    torch.bfloat16
                )
                * 0.5
            ).relu()

        args_list = [
            (
                torch.randint(-128, 127, (32, 32), dtype=torch.int8, device=GPU_TYPE),
                torch.randint(-128, 127, (32, 8), dtype=torch.int8, device=GPU_TYPE),
                torch.randn((32, 1), dtype=torch.float16, device=GPU_TYPE) * 0 + 0.5,
            ),
            (
                torch.randint(-128, 127, (32, 32), dtype=torch.int8, device=GPU_TYPE),
                torch.randint(-128, 127, (32, 8), dtype=torch.int8, device=GPU_TYPE),
                torch.randn((1, 8), dtype=torch.bfloat16, device=GPU_TYPE),
            ),
            (
                torch.randint(-128, 127, (32, 32), dtype=torch.int8, device=GPU_TYPE),
                torch.randint(-128, 127, (32, 8), dtype=torch.int8, device=GPU_TYPE),
                torch.randn((1, 8), dtype=torch.float32, device=GPU_TYPE),
            ),
        ]

        for args in args_list:
            self._test_fused_int_mm_mul_impl(fn1, args, True)
            self._test_fused_int_mm_mul_impl(fn2, args, True)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "need sm_80")
    @inductor_config.patch(
        {
            "benchmark_template_fusion": False,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm": True,
        }
    )
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_fused_int_mm_mul_gating(self):
        def fn1(a, b, c):
            return out_dtype(torch.ops.aten.mm.default, torch.int32, a, b) * c

        args1 = (
            torch.randint(-128, 127, (32, 32), dtype=torch.int8, device=GPU_TYPE),
            torch.randint(-128, 127, (32, 8), dtype=torch.int8, device=GPU_TYPE),
            torch.randn((8), dtype=torch.float32, device=GPU_TYPE),
        )
        self._test_fused_int_mm_mul_impl(fn1, args1, True)

    def _test_mixed_impl(
        self,
        fn,
        args,
        mixed_mm_expected,
        fallback_mixed_mm_expected,
        rtol=None,
        atol=None,
    ):
        torch._dynamo.reset()
        counters.clear()
        ref = fn(*args)
        test, (code,) = run_and_get_code(torch.compile(fn), *args)
        torch.testing.assert_close(ref, test, rtol=rtol, atol=atol)

        if mixed_mm_expected:
            FileCheck().check("k_idx").check(".to(").check("tl.dot").run(code)
        else:
            if "extern_kernels.mm" not in code:
                FileCheck().check("k_idx").check_not(".to(").check("tl.dot").run(code)

        if fallback_mixed_mm_expected:
            extern_mm = "extern_kernels.mm" in code
            FileCheck().check("def call").check(".run").check(
                "triton_tem" if not extern_mm else "extern_kernels.mm"
            ).run(code)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "need sm_80")
    @inductor_config.patch(
        {
            "benchmark_fusion": False,
            "benchmark_template_fusion": False,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm": True,
        }
    )
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_mixed_mm(self):
        def fn(a, b):
            return torch.mm(a, b.to(a.dtype))

        args_list = [
            (
                torch.randn(8, 8, device=GPU_TYPE),
                torch.randint(-128, 127, (8, 8), dtype=torch.int8, device=GPU_TYPE),
            ),
            (
                torch.randn(8, 2, device=GPU_TYPE, dtype=torch.bfloat16),
                torch.randint(-128, 127, (2, 8), dtype=torch.int8, device=GPU_TYPE),
            ),
            (
                torch.randn(8, 5, device=GPU_TYPE, dtype=torch.float16),
                torch.randint(0, 255, (5, 2), dtype=torch.uint8, device=GPU_TYPE),
            ),
            (
                torch.randn(8, 8, device=GPU_TYPE, dtype=torch.float32),
                torch.randn(8, 8, device=GPU_TYPE, dtype=torch.bfloat16),
            ),
        ]

        for args in args_list:
            self._test_mixed_impl(fn, args, True, False)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "need sm_80")
    @inductor_config.patch(
        {
            "benchmark_fusion": False,
            "benchmark_template_fusion": False,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm": True,
        }
    )
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    @parametrize("dtype_left", (torch.float16, torch.float32, torch.bfloat16))
    @parametrize("dtype_right", (torch.int8, torch.uint8))
    def test_mixed_mm_exhaustive(self, dtype_left, dtype_right):
        def fn(a, b):
            return torch.mm(a, b.to(a.dtype))

        dtype_ranges = {torch.uint8: (0, 255), torch.int8: (-128, 127)}
        low, high = dtype_ranges[dtype_right]
        args = (
            torch.randn(256, 256, dtype=dtype_left, device=GPU_TYPE),
            torch.randint(low, high, (256, 256), dtype=dtype_right, device=GPU_TYPE),
        )
        self._test_mixed_impl(fn, args, True, False, rtol=0.16, atol=1e-4)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "need sm_80")
    @inductor_config.patch(
        {
            "benchmark_fusion": False,
            "benchmark_template_fusion": False,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm": True,
        }
    )
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_mixed_mm_bad_cases(self):
        def fn(a, b):
            return torch.mm(a, b.to(a.dtype))

        args_list = [
            (
                torch.randn(8, 8, device=GPU_TYPE, dtype=torch.float16),
                torch.randint(-128, 127, (4, 8), dtype=torch.int8, device=GPU_TYPE).t()[
                    :, ::2
                ],
            ),
            (
                torch.randn(8, 8, device=GPU_TYPE, dtype=torch.bfloat16),
                torch.randint(0, 255, (4, 8), dtype=torch.uint8, device=GPU_TYPE).t()[
                    :, ::2
                ],
            ),
        ]

        for args in args_list:
            self._test_mixed_impl(fn, args, True, False)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "need sm_80")
    @inductor_config.patch(
        {
            "benchmark_fusion": False,
            "benchmark_template_fusion": False,
            "max_autotune_gemm_backends": "TRITON",
            "max_autotune_gemm": True,
        }
    )
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_mixed_mm_epi_works(self):
        def fn(a, b, c, d):
            return torch.mm(a, b.to(a.dtype)) * c + d

        args_list = [
            (
                torch.randn(8, 8, device=GPU_TYPE),
                torch.randint(-128, 127, (8, 8), dtype=torch.int8, device=GPU_TYPE),
                torch.randn(8, device=GPU_TYPE),
                torch.randn(8, device=GPU_TYPE),
            ),
            (
                torch.randn(8, 2, device=GPU_TYPE, dtype=torch.bfloat16),
                torch.randint(-128, 127, (2, 8), dtype=torch.int8, device=GPU_TYPE),
                torch.randn(8, device=GPU_TYPE, dtype=torch.bfloat16),
                torch.randn(8, device=GPU_TYPE, dtype=torch.bfloat16),
            ),
            (
                torch.randn(8, 5, device=GPU_TYPE, dtype=torch.float16),
                torch.randint(0, 255, (5, 2), dtype=torch.uint8, device=GPU_TYPE),
                torch.randn(2, device=GPU_TYPE, dtype=torch.float16),
                torch.randn(2, device=GPU_TYPE, dtype=torch.float16),
            ),
        ]

        for args in args_list:
            self._test_mixed_impl(fn, args, True, False)

    @skipCUDAIf(not PLATFORM_SUPPORTS_BF16, "need sm_80")
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_mixed_mm_gating(self):
        def fn(a, b):
            return torch.mm(a, b.to(a.dtype))

        args = (
            torch.randn(8, 8, device=GPU_TYPE),
            torch.randint(-128, 127, (8, 8), dtype=torch.int8, device=GPU_TYPE),
        )
        # will no max autotune, will not generate fused template
        self._test_mixed_impl(fn, args, False, True)

        with inductor_config.patch(
            {
                "benchmark_fusion": False,
                "benchmark_template_fusion": False,
                "max_autotune_gemm_backends": "TRITON",
                "max_autotune_gemm": True,
            }
        ):
            self._test_mixed_impl(fn, args, True, False)

    def test_mixed_mm_cpu(self):
        def fn(a, b):
            return torch.mm(a, b.to(a.dtype))

        args = (
            torch.randn(8, 8),
            torch.randint(-128, 127, (8, 8), dtype=torch.int8),
        )
        self._test_mixed_impl(fn, args, False, False)

    @parametrize(
        "case",
        [
            ((4, 8), GPU_TYPE),
            ("dynamic", GPU_TYPE),
        ],
    )
    def test_unsuccessful_partial_reuse(self, case):
        shape, device = case

        def test_fn(x):
            partial = torch.amax(x, [0], True)
            full = torch.amax(x)
            return partial, full

        if shape == "dynamic":
            x = torch.rand([2048, 64], device=GPU_TYPE)
            torch._dynamo.mark_dynamic(x, 0)
        else:
            x = torch.randn(*shape, device=device)

        compiled_fn = torch.compile(test_fn)

        self.assertEqual(compiled_fn(x), test_fn(x))
        self.assertEqual(counters["inductor"]["partial_reduction_reuse"], 0)

    @parametrize(
        "case",
        [
            ((2048, 2048), (torch.amax, torch.amax)),
            ((1024, 1024), (torch.amin, torch.min)),
            ((4096, 512), (torch.amax, torch.max)),
        ],
    )
    def test_successful_partial_reuse(self, case):
        shape, (partial_fn, full_fn) = case

        def test_fn(x):
            partial = partial_fn(x, [0], True)
            full = full_fn(x)
            return partial, full

        x = torch.randn(*shape, device=GPU_TYPE)

        compiled_fn = torch.compile(test_fn)

        self.assertEqual(compiled_fn(x), test_fn(x))
        self.assertEqual(counters["inductor"]["partial_reduction_reuse"], 1)

    @inductor_config.patch(var_std_reduction_dedup=True)
    def test_var_std_reduction_dedup(self):
        def test_fn(x):
            return torch.var(x, dim=-1) + torch.std(x, dim=-1)

        x = torch.randn(64, 32768, dtype=torch.float16)
        counters.clear()
        compiled_fn = torch.compile(test_fn)
        self.assertEqual(compiled_fn(x), test_fn(x))
        self.assertEqual(counters["inductor"]["var_std_reduction_dedup"], 1)

    @inductor_config.patch(var_std_reduction_dedup=True)
    def test_var_std_reduction_dedup_no_match(self):
        def test_fn(x):
            return torch.std(x, dim=-1) + torch.var(x, dim=-1, correction=0)

        x = torch.randn(64, 32768, dtype=torch.float16)
        counters.clear()
        compiled_fn = torch.compile(test_fn)
        self.assertEqual(compiled_fn(x), test_fn(x))
        self.assertEqual(counters["inductor"]["var_std_reduction_dedup"], 0)

    @inductor_config.patch(var_std_reduction_dedup=True)
    def test_var_std_reduction_dedup_keepdim(self):
        def test_fn(x):
            return torch.var(x, dim=-1, keepdim=True) + torch.std(
                x, dim=-1, keepdim=True
            )

        x = torch.randn(64, 32768, dtype=torch.float16)
        counters.clear()
        compiled_fn = torch.compile(test_fn)
        self.assertEqual(compiled_fn(x), test_fn(x))
        self.assertEqual(counters["inductor"]["var_std_reduction_dedup"], 1)

    @inductor_config.patch(var_std_reduction_dedup=True)
    def test_var_std_reduction_dedup_different_dim(self):
        def test_fn(x):
            return torch.var(x, dim=-1), torch.std(x, dim=0)

        x = torch.randn(64, 128, dtype=torch.float16)
        counters.clear()
        compiled_fn = torch.compile(test_fn)
        self.assertEqual(compiled_fn(x), test_fn(x))
        self.assertEqual(counters["inductor"]["var_std_reduction_dedup"], 0)

    @inductor_config.patch(var_std_reduction_dedup=True)
    def test_var_std_reduction_dedup_float32(self):
        def test_fn(x):
            return torch.var(x, dim=-1) + torch.std(x, dim=-1)

        x = torch.randn(64, 128, dtype=torch.float32)
        counters.clear()
        compiled_fn = torch.compile(test_fn)
        self.assertEqual(compiled_fn(x), test_fn(x))
        self.assertEqual(counters["inductor"]["var_std_reduction_dedup"], 0)

    def test_addmm(self):
        def fn(a, b, c):
            return torch.add(a, torch.mm(b, c)), torch.mm(b, c) + a

        args_list = [
            (
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                True,
            ),
            (
                torch.randn(8, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(16, 8, device=GPU_TYPE),
                True,
            ),
            (
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(1, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                False,
            ),
            (
                torch.randn(1, 16, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                False,
            ),
            (
                4,
                torch.randn(16, 16, device=GPU_TYPE),
                torch.randn(16, 16, device=GPU_TYPE),
                False,
            ),
        ]
        for a, b, c, should_fuse in args_list:
            torch._dynamo.reset()
            counters.clear()
            args = (a, b, c)
            e1, e2 = fn(*args)
            a1, a2 = torch.compile(fn)(*args)
            torch.testing.assert_close(a1, e1)
            torch.testing.assert_close(a2, e2)
            count, nodes = (2, 4) if should_fuse else (0, 0)
            self.assertEqual(counters["inductor"]["pattern_matcher_count"], count)
            self.assertEqual(counters["inductor"]["pattern_matcher_nodes"], nodes)

    def test_addmm_add_alpha(self):
        # https://github.com/pytorch/pytorch/issues/199698
        def fn(a, b, c):
            return (
                torch.add(a, torch.mm(b, c), alpha=0.5),
                torch.add(torch.mm(b, c), a, alpha=0.5),
            )

        args = [torch.randn(16, 16, device=GPU_TYPE) for _ in range(3)]
        e1, e2 = fn(*args)
        a1, a2 = torch.compile(fn)(*args)
        torch.testing.assert_close(a1, e1)
        torch.testing.assert_close(a2, e2)
        # the addmm patterns don't declare alpha, so they must not match
        self.assertEqual(counters["inductor"]["pattern_matcher_count"], 0)

    def test_undeclared_non_default_kwarg_blocks_match(self):
        add, div = torch.ops.aten.add, torch.ops.aten.div
        undeclared = CallFunction(add, KeywordArg("x"), KeywordArg("y"))
        declared = CallFunction(add, KeywordArg("x"), KeywordArg("y"), alpha=Arg())
        div_pattern = CallFunction(div, KeywordArg("x"), KeywordArg("y"))

        def matches(pattern, op, **kwargs):
            gm = make_fx(lambda x, y: op(x, y, **kwargs))(
                torch.randn(2), torch.randn(2)
            )
            node = next(n for n in gm.graph.nodes if n.op == "call_function")
            return bool(pattern.match(node))

        self.assertTrue(matches(undeclared, add))
        # make_fx drops kwargs equal to their default, so build alpha=1 by hand
        graph = torch.fx.Graph()
        x, y = graph.placeholder("x"), graph.placeholder("y")
        explicit = graph.call_function(add.Tensor, (x, y), {"alpha": 1})
        self.assertTrue(undeclared.match(explicit))
        self.assertFalse(matches(undeclared, add, alpha=2))
        self.assertTrue(matches(declared, add, alpha=2))
        # rounding_mode is Optional with no schema default, so None is the default
        self.assertTrue(matches(div_pattern, div, rounding_mode=None))
        self.assertFalse(matches(div_pattern, div, rounding_mode="floor"))
        # strided layout and unpinned memory are equivalent to their None default
        empty_op = torch.ops.aten.empty.memory_format
        empty = CallFunction(empty_op, Arg())
        for k, v, ok in (
            ("layout", torch.strided, True),
            ("layout", torch.sparse_coo, False),
            ("pin_memory", False, True),
            ("pin_memory", True, False),
        ):
            node = graph.call_function(empty_op, ([2],), {k: v})
            self.assertEqual(bool(empty.match(node)), ok)
        # without a schema, any undeclared kwarg blocks the match
        torch_add = CallFunction(torch.add, KeywordArg("x"), KeywordArg("y"))
        self.assertTrue(torch_add.match(graph.call_function(torch.add, (x, y))))
        node = graph.call_function(torch.add, (x, y), {"alpha": 1})
        self.assertFalse(torch_add.match(node))

    def test_failed_match_drops_traceback(self):
        # A FailedMatch raised mid-match (here: one KeywordArg bound to two
        # different nodes) is returned to the caller. Its traceback would hold
        # the matcher frames and, via f_back, the whole calling stack (e.g. the
        # real tensors of a backward that triggered compilation) in a cycle.
        add = torch.ops.aten.add.Tensor
        pattern = CallFunction(add, KeywordArg("x"), KeywordArg("x"))
        graph = torch.fx.Graph()
        x, y = graph.placeholder("x"), graph.placeholder("y")
        m = pattern.match(graph.call_function(add, (x, y)))
        self.assertFalse(m)
        self.assertEqual(str(m), "kwarg mismatch: x")
        self.assertIsNone(m.__traceback__)

    def test_auto_functionalized_default_kwarg_matches(self):
        # functionalization passes defaulted args too; patterns written against
        # auto_functionalized usually omit them
        lib = self.enterContext(torch.library._scoped_library("pm_af", "FRAGMENT"))
        lib.define("quant(Tensor! result, Tensor input, int[]? group_shape=None) -> ()")
        op = torch.ops.pm_af.quant.default
        af = torch.ops.higher_order.auto_functionalized
        pattern = CallFunction(af, op, result=KeywordArg("r"), input=KeywordArg("i"))
        graph = torch.fx.Graph()
        r, i = graph.placeholder("r"), graph.placeholder("i")
        for group_shape, ok in ((None, True), ([1, 128], False)):
            kwargs = {"result": r, "input": i, "group_shape": group_shape}
            node = graph.call_function(af, (op,), kwargs)
            self.assertEqual(bool(pattern.match(node)), ok)

    def test_addcdiv_fma_keeps_add_alpha(self):
        # https://github.com/pytorch/pytorch/issues/199839
        args = [torch.randn(8, device=GPU_TYPE) for _ in range(3)]
        for alpha, fuses in ((1, True), (0.1, False)):

            def fn(m, t1, t2):
                return torch.add(m, t1 / t2 * 0.01, alpha=alpha)

            torch._dynamo.reset()
            counters.clear()
            torch.testing.assert_close(torch.compile(fn)(*args), fn(*args))
            self.assertEqual(counters["inductor"]["addcdiv_fma_fused"], int(fuses))

    def test_addmm_symbolic_scalar(self):
        def fn(m1, m2):
            bias = m1.size(0)
            return torch.add(bias, torch.mm(m1, m2)), torch.mm(m1, m2) + bias

        m1 = torch.randn(16, 16, device=GPU_TYPE)
        m2 = torch.randn(16, 16, device=GPU_TYPE)

        counters.clear()
        expect = fn(m1, m2)
        actual = torch.compile(fn, dynamic=True)(m1, m2)
        self.assertEqual(expect, actual)
        self.assertEqual(counters["inductor"]["pattern_matcher_count"], 0)

    def test_addmm_broadcasting_bias(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.functional.linear
                self.linear_weight = torch.randn(4, 4).to(GPU_TYPE)
                self.bias = torch.randn(1, 4).to(GPU_TYPE)

            def forward(self, x):
                x = self.linear(x, self.linear_weight, self.bias)
                return x

        input_tensor = torch.randn(1, 3, 4).to(GPU_TYPE)

        func = Model().to(GPU_TYPE)

        res1 = func(input_tensor)
        jit_func = torch.compile(func)
        res2 = jit_func(input_tensor)

        self.assertEqual(res1, res2)

    @inductor_config.patch(
        {
            "max_autotune_gemm_backends": "ATEN",
        }
    )
    def test_bmm_to_mm(self):
        def fn(a, b):
            return torch.bmm(a, b)

        a = torch.randn(1, 16, 8, device=GPU_TYPE)
        b = torch.randn(1, 8, 32, device=GPU_TYPE)

        result, (code,) = run_and_get_code(torch.compile(fn), a, b)

        expected = fn(a, b)
        torch.testing.assert_close(result, expected)

        # The mm kernel should use ATen (because we set max_autotune_gemm_backends = ATEN).
        # Its name should contain `aten.bmm` since this is the original aten op where the bmm came from.
        if HAS_GPU:
            FileCheck().check("extern_kernels.mm(").check_not(
                "extern_kernels.bmm("
            ).run(code)
        else:
            FileCheck().check("extern_kernels.bmm(")

        a_multi = torch.randn(3, 16, 8, device=GPU_TYPE)
        b_multi = torch.randn(3, 8, 32, device=GPU_TYPE)

        result_multi, (code_multi,) = run_and_get_code(
            torch.compile(fn), a_multi, b_multi
        )

        expected_multi = fn(a_multi, b_multi)
        torch.testing.assert_close(result_multi, expected_multi)

        FileCheck().check("extern_kernels.bmm(").run(code_multi)

    def test_cat_mm(self):
        def fn(a, b, c):
            return torch.cat(
                [
                    torch.mm(a, b),
                    torch.mm(b, c),
                    torch.mm(a, c),
                ],
                1,
            )

        args = [
            torch.randn(16, 16, device=GPU_TYPE),
            torch.randn(16, 16, device=GPU_TYPE),
            torch.randn(16, 16, device=GPU_TYPE),
        ]
        out, code = run_and_get_code(torch.compile(fn), *args)
        self.assertEqual(out, fn(*args))
        FileCheck().check("call").check_not(".run").run(code[0])

    def test_cat_addmm(self):
        def fn(a, b, c):
            return torch.cat(
                [
                    torch.addmm(a, b, c),
                    torch.addmm(b, c, a),
                    torch.addmm(c, a, b),
                ],
                1,
            )

        args = [
            torch.randn(16, 16, device=GPU_TYPE),
            torch.randn(16, 16, device=GPU_TYPE),
            torch.randn(16, 16, device=GPU_TYPE),
        ]
        out, code = run_and_get_code(torch.compile(fn), *args)
        self.assertEqual(out, fn(*args))
        FileCheck().check("call").check_not(".run").run(code[0])

    def test_cat_slice_cat_cuda(self):
        def fn(a, b):
            cat_1 = torch.ops.aten.cat.default([a, b], 1)
            slice_1 = torch.ops.aten.slice.Tensor(cat_1, 0, 0, 9223372036854775807)
            slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 0, 19)
            return torch.ops.aten.cat.default([cat_1, slice_2], 1)

        args = [
            torch.randn(2, 32, device=GPU_TYPE),
            torch.randn(2, 16, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 3)

        args = [
            torch.randn(2, 8, device=GPU_TYPE),
            torch.randn(2, 16, device=GPU_TYPE),
        ]
        torch._dynamo.reset()
        counters.clear()
        expected = fn(*args)
        actual = torch.compile(fn)(*args)
        torch.testing.assert_close(actual, expected)
        # We don't recompile for dynamic-shape cases.
        if dynamo_config.assume_static_by_default:
            self.assertEqual(counters["inductor"]["pattern_matcher_count"], 1)
            self.assertEqual(counters["inductor"]["pattern_matcher_nodes"], 3)

        # Verify we fallback to non-optimal path for negative `end`.
        def fn(a, b):
            cat_1 = torch.ops.aten.cat.default([a, b], 1)
            slice_1 = torch.ops.aten.slice.Tensor(cat_1, 0, 0, 9223372036854775807)
            slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 0, -1)
            return torch.ops.aten.cat.default([cat_1, slice_2], 1)

        args = [
            torch.randn(2, 8, device=GPU_TYPE),
            torch.randn(2, 16, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 3)

    # called in test_gpu_cpp_wrapper
    test_cat_slice_cat_xpu = test_cat_slice_cat_cuda

    def test_pointless_view_pair(self):
        def f(x):
            x = aten.view.default(x, [3, 5, 7])
            x = aten.view.default(x, [15, 7])
            return x

        x = torch.randn(15, 7, device=GPU_TYPE)
        gm = make_fx(f)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 0)

        def f(x):
            x1 = aten.view.default(x, [3, 5, 7])
            x2 = aten.view.default(x1, [15, 7])
            return x1, x2

        gm = make_fx(f)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 2)

        # handle negative 1 in size argument of view
        def f(x):
            x = aten.view.default(x, [3, 5, 7])
            x = aten.view.default(x, [-1, 7])
            return x

        gm = make_fx(f)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 0)

    def test_pointless_view_pair_dynamic_shapes(self):
        def f(x):
            s1, s2 = x.shape
            x = aten.view.default(x, [-1])
            x = aten.view.default(x, [s1, s2])
            return x

        x = torch.randn(15, 7, device=GPU_TYPE)
        torch._dynamo.decorators.mark_unbacked(x, 0)

        out = torch.compile(f, dynamic=True)(x)
        self.assertTrue(torch.equal(x, out))

        self.assertEqual(counters["inductor"]["removed_pointless_view_pair"], 1)

    def test_pointless_permute_pair(self):
        def f(x):
            x = aten.permute.default(x, [1, 0])
            x = aten.permute.default(x, [1, 0])
            return x

        x = torch.randn(15, 7, device=GPU_TYPE)
        gm = make_fx(f)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 0)

        def f(x):
            x1 = aten.permute.default(x, [1, 0])
            x2 = aten.permute.default(x1, [1, 0])
            return x1, x2

        gm = make_fx(f)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 2)

    def test_pointless_permute_pair_3d(self):
        def f(x):
            x = aten.permute.default(x, [1, 0, 2])
            x = aten.permute.default(x, [1, 0, 2])
            return x

        x = torch.randn(3, 5, 7, device=GPU_TYPE)
        gm = make_fx(f)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 0)

        def f(x):
            x1 = aten.permute.default(x, [1, 0, 2])
            x2 = aten.permute.default(x1, [1, 0, 2])
            return x1, x2

        gm = make_fx(f)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 2)

    @parametrize(
        "input_dtype, intermediate_dtype, emulate_precision_casts, expected_calls",
        [
            (torch.float32, torch.float16, False, 2),
            (torch.float32, torch.bfloat16, False, 2),
            (torch.float32, torch.float64, False, 1),
            (torch.float32, torch.float16, True, 2),
            (torch.float16, torch.float32, True, 1),
        ],
    )
    def test_pointless_convert(
        self, input_dtype, intermediate_dtype, emulate_precision_casts, expected_calls
    ):
        def fn(x):
            x = convert(x, intermediate_dtype)
            x = convert(x, input_dtype)
            return x

        x = torch.randn(8, device=GPU_TYPE, dtype=input_dtype)
        gm = make_fx(fn)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        with inductor_config.patch(emulate_precision_casts=emulate_precision_casts):
            joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), expected_calls)

        def fn_int(x):
            x = convert(x, torch.int32)
            x = convert(x, torch.float32)
            return x

        x = torch.randn(8, device=GPU_TYPE, dtype=torch.float32)
        gm = make_fx(fn_int)(x)
        self.assertEqual(count_calls(gm.graph), 2)
        joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 2)

    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_pointless_convert_keeps_float64_through_float32(self, dtype):
        # Like eager, it rounds twice, unlike a direct conversion.
        def fn(x):
            return convert(convert(x, torch.float32), dtype)

        x = torch.randn(8, device=GPU_TYPE, dtype=torch.float64)
        gm = make_fx(fn)(x)
        with inductor_config.patch(emulate_precision_casts=False):
            joint_graph.joint_graph_passes(gm)
        self.assertEqual(count_calls(gm.graph), 2)

    def _run_reuse_dtype_conversions(
        self,
        gm: torch.fx.GraphModule,
        *,
        expected_conversions: int,
        expected_rewrites: int,
    ) -> None:
        counters.clear()
        torch._inductor.fx_passes.post_grad.reuse_dtype_conversions(gm.graph)
        gm.recompile()

        self.assertEqual(
            len(gm.graph.find_nodes(op="call_function", target=convert, sort=False)),
            expected_conversions,
        )
        self.assertEqual(
            counters["inductor"]["reuse_dtype_conversions"],
            expected_rewrites,
        )

    def test_reuse_conversion_across_views(self):
        def fn(x, lhs, lhs_t):
            x_bf16 = convert(x, torch.bfloat16)
            x_t_bf16 = convert(aten.permute.default(x, [0, 2, 1]), torch.bfloat16)
            out = aten.bmm.default(
                lhs,
                aten.expand.default(x_bf16, list(x_bf16.shape)),
            )
            out_t = aten.bmm.default(
                lhs_t,
                aten.expand.default(x_t_bf16, list(x_t_bf16.shape)),
            )
            return out, out_t

        args = (
            torch.randn(4, 5, 7, device=GPU_TYPE),
            torch.randn(4, 3, 5, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(4, 3, 7, device=GPU_TYPE, dtype=torch.bfloat16),
        )
        expected = fn(*args)
        gm = make_fx(fn, tracing_mode="fake")(*args)
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=1, expected_rewrites=1
        )
        conversion = next(node for node in gm.graph.nodes if node.target is convert)
        replacement = next(
            node
            for node in gm.graph.nodes
            if node.target is aten.permute.default and node.args[0] is conversion
        )
        self.assertEqual(get_node_storage(replacement), get_node_storage(conversion))
        torch.testing.assert_close(gm(*args), expected)

    @inductor_config.patch(fallback_random=True)
    def test_reuse_conversion_after_fallback_random_ordering(self):
        def fn(x):
            base = x.to(torch.bfloat16)
            first_random = torch.rand_like(x)
            viewed = x.permute(1, 0).to(torch.bfloat16)
            second_random = torch.rand_like(x)
            return base.sum(), first_random, viewed.sum(), second_random

        x = torch.randn(5, 7, device=GPU_TYPE)
        torch.manual_seed(0)
        expected = fn(x)
        counters.clear()
        torch.manual_seed(0)
        actual = torch.compile(fn)(x)

        self.assertEqual(counters["inductor"]["reuse_dtype_conversions"], 1)
        torch.testing.assert_close(actual, expected)

    # Reuse is safe when at most one conversion storage reaches a graph output,
    # but must be skipped when both do to preserve output-output aliasing.
    def test_reuse_conversion_allows_output_candidate_with_internal_base(self):
        def fn(x):
            base = convert(x, torch.bfloat16)
            viewed = convert(aten.permute.default(x, [1, 0]), torch.bfloat16)
            return aten.sum.default(base), viewed

        x = torch.randn(5, 7, device=GPU_TYPE)
        expected = fn(x)
        gm = make_fx(fn, tracing_mode="fake")(x)
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=1, expected_rewrites=1
        )
        torch.testing.assert_close(gm(x), expected)

    def test_reuse_conversion_allows_output_base_with_internal_candidate(self):
        def fn(x):
            base = convert(x, torch.bfloat16)
            viewed = convert(aten.permute.default(x, [1, 0]), torch.bfloat16)
            return base, aten.sum.default(viewed)

        x = torch.randn(5, 7, device=GPU_TYPE)
        expected = fn(x)
        gm = make_fx(fn, tracing_mode="fake")(x)
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=1, expected_rewrites=1
        )
        torch.testing.assert_close(gm(x), expected)

    def test_reuse_conversion_across_views_preserves_output_aliasing(self):
        def fn(x):
            base = convert(x, torch.bfloat16)
            viewed = convert(aten.permute.default(x, [1, 0]), torch.bfloat16)
            return base, viewed

        x = torch.randn(5, 7, device=GPU_TYPE)
        gm = make_fx(fn, tracing_mode="fake")(x)
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=2, expected_rewrites=0
        )

    def test_reuse_conversion_across_views_bails_on_set(self):
        def fn(x):
            base = convert(x, torch.bfloat16)
            viewed = convert(aten.permute.default(x, [1, 0]), torch.bfloat16)
            aten.set_.default(x)
            return aten.sum.default(base), aten.sum.default(viewed)

        x = torch.randn(5, 7, device=GPU_TYPE)
        gm = make_fx(fn, tracing_mode="fake")(x)
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=2, expected_rewrites=0
        )

    def test_reuse_conversion_across_views_invalid_view_replay(self):
        def fn(x):
            base = convert(x, torch.bfloat16)
            viewed = convert(aten.view.default(x, [2, 4]), torch.bfloat16)
            return aten.sum.default(base), aten.sum.default(viewed)

        x = torch.empty_strided(
            (2, 2, 2), (1, 2, 1), device=GPU_TYPE, dtype=torch.float32
        )
        expected = fn(x)
        gm = make_fx(fn, tracing_mode="fake")(x)
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=2, expected_rewrites=0
        )
        torch.testing.assert_close(gm(x), expected)

    def test_reuse_conversion_allows_different_intermediate_strides(self):
        def fn(x):
            x_bf16 = convert(x, torch.bfloat16)
            x_t_bf16 = convert(aten.permute.default(x, [1, 0]), torch.bfloat16)
            return aten.sum.default(x_bf16), aten.sum.default(x_t_bf16)

        x = torch.randn(5, 7, device=GPU_TYPE)
        expected = fn(x)
        gm = make_fx(fn, tracing_mode="fake")(x)
        permuted_convert = next(
            node
            for node in gm.graph.nodes
            if node.target is convert
            and isinstance(node.args[0], torch.fx.Node)
            and node.args[0].target is aten.permute.default
        )
        # Simulate a valid intermediate layout different from
        # permute(convert(x)); consumers constrain required strides at use.
        permuted_convert.meta["val"] = torch.empty_strided(
            (7, 5),
            (5, 1),
            dtype=torch.bfloat16,
            device=GPU_TYPE,
        )
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=1, expected_rewrites=1
        )
        torch.testing.assert_close(gm(x), expected)

    @parametrize(
        "view,input_shape",
        [
            subtest(
                (lambda x: aten.permute.default(x, [1, 0]), (5, 7)),
                name="permute",
            ),
            subtest(
                (lambda x: aten.transpose.int(x, 0, 1), (5, 7)),
                name="transpose",
            ),
            subtest((lambda x: aten.t.default(x), (5, 7)), name="t"),
            subtest(
                (lambda x: aten.view.default(x, [6, 4]), (2, 3, 4)),
                name="view",
            ),
            subtest(
                (lambda x: aten.squeeze.dim(x, 0), (1, 5, 7)),
                name="squeeze",
            ),
            subtest(
                (lambda x: aten.unsqueeze.default(x, 0), (5, 7)),
                name="unsqueeze",
            ),
            subtest(
                (lambda x: aten.slice.Tensor(x, 0, 1, 5), (5, 7)),
                name="slice",
            ),
            subtest(
                (lambda x: aten.select.int(x, 0, 1), (5, 7)),
                name="select",
            ),
            subtest(
                (lambda x: aten.narrow.default(x, 0, 1, 3), (5, 7)),
                name="narrow",
            ),
        ],
    )
    def test_reuse_conversion_across_supported_views(self, view, input_shape):
        def fn(x):
            x_bf16 = convert(x, torch.bfloat16)
            viewed_bf16 = convert(view(x), torch.bfloat16)
            return aten.sum.default(x_bf16), aten.sum.default(viewed_bf16)

        x = torch.randn(*input_shape, device=GPU_TYPE)
        expected = fn(x)
        gm = make_fx(fn, tracing_mode="fake")(x)
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=1, expected_rewrites=1
        )
        torch.testing.assert_close(gm(x), expected)

    def test_reuse_conversion_across_views_symbolic_shapes(self):
        def fn(x):
            x_bf16 = convert(x, torch.bfloat16)
            x_t_bf16 = convert(aten.permute.default(x, [1, 0]), torch.bfloat16)
            return aten.sum.default(x_bf16), aten.sum.default(x_t_bf16)

        x = torch.randn(5, 7, device=GPU_TYPE)
        gm = make_fx(fn, tracing_mode="symbolic")(x)
        converted_permute = next(
            node
            for node in gm.graph.nodes
            if node.target is convert
            and isinstance(node.args[0], torch.fx.Node)
            and node.args[0].target is aten.permute.default
        )
        self.assertTrue(
            any(
                isinstance(size, torch.SymInt)
                for size in converted_permute.meta["val"].size()
            )
        )
        self._run_reuse_dtype_conversions(
            gm, expected_conversions=1, expected_rewrites=1
        )

    # Constant folding was explicitly turned off due to issue #108388
    # Turn it back on for test
    @inductor_config.patch(joint_graph_constant_folding=True)
    def test_pointless_cumsum(self):
        def fn1():
            ones = torch.full(
                [1, 128], 1, layout=torch.strided, dtype=torch.float32
            ).to(torch.int64)
            return torch.cumsum(ones, 1) * ones

        def fn2():
            ones = torch.full(
                [55, 10], 1, layout=torch.strided, dtype=torch.float32
            ).to(torch.int64)
            return torch.cumsum(ones, 1)

        def fn3():
            twos = torch.full([5, 4, 3], 2, dtype=torch.int64)
            return torch.cumsum(twos, 0)

        def fn4():
            x = torch.full([100], 0.1, dtype=torch.float32)
            return torch.cumsum(x, 0)

        def fn5():
            t1 = torch.full([2, 4], 1)
            t2 = t1.to(dtype=torch.bool)
            return torch.cumsum(t2, 1)

        def fn6():
            x = torch.full([10, 10], True, dtype=torch.int32)
            return torch.cumsum(x, 1)

        def fn7():
            ones = torch.full([2, 4, 4], True, dtype=torch.bool)
            return torch.cumsum(ones, 1, dtype=torch.bfloat16)

        def fn8():
            x = torch.full([10, 10], 2, dtype=torch.int32)
            return torch.cumsum(x, 1, dtype=torch.float64)

        def fn9():
            x = torch.full([100], 0.1, dtype=torch.float32)
            return torch.cumsum(x, 0, dtype=torch.float64)

        def fn10():
            x = torch.full([5000], 1.0, dtype=torch.float16)
            return torch.cumsum(x, 0, dtype=torch.float32)

        def fn11():
            x = torch.full([10], 2.5, dtype=torch.float32)
            return torch.cumsum(x, 0, dtype=torch.int64)

        for fn in (fn1, fn2, fn3, fn4, fn5, fn6, fn7, fn8, fn9, fn10, fn11):
            result, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True))
            self.assertNotIn("aten.cumsum", code)
            self.assertEqual(result, fn())
            self.assertGreaterEqual(counters["inductor"]["pattern_matcher_count"], 1)
            counters.clear()

    @parametrize(
        "fn",
        [
            subtest(lambda: torch.tensor(5.0).cumsum(0), name="float"),
            subtest(lambda: torch.tensor(5).cumsum(0), name="integer"),
            subtest(lambda: torch.tensor(True).cumsum(0), name="boolean"),
            subtest(lambda: torch.zeros(()).cumsum(0), name="zeros"),
            subtest(lambda: torch.full((), 5.0).cumsum(0), name="full"),
            subtest(lambda: torch.tensor(5.0).cumsum(-1), name="negative_dim"),
        ],
    )
    def test_pointless_cumsum_scalar(self, fn):
        expected = fn()
        result = torch.compile(fn, fullgraph=True)()
        self.assertEqual(result, expected)

    @dynamo_config.patch(capture_scalar_outputs=True)
    @parametrize("dtype", [torch.int64, torch.float32, torch.bool])
    def test_pointless_cumsum_symbolic_fill(self, dtype):
        # fill_value reaches the pattern as an fx Node either from an unbacked
        # .item(), or - the second closure below - from a recompile of the same code
        # object with a different constant in its cell.
        def unbacked(x):
            return torch.full((2,), x.item(), dtype=dtype).cumsum(0).sum()

        x = torch.tensor(0)
        result, (code,) = run_and_get_code(torch.compile(unbacked, fullgraph=True), x)
        self.assertEqual(result, unbacked(x))
        self.assertIn("aten.cumsum", code)

        def make(fill):
            def fn():
                return torch.full((2,), fill, dtype=dtype).cumsum(0).sum()

            return fn

        for fill in (1, 2):
            fn = make(fill)
            self.assertEqual(torch.compile(fn, fullgraph=True)(), fn())

    def test_reciprocal_sqrt_to_rsqrt(self):
        # reciprocal(sqrt(x)) should fuse into a single rsqrt in the kernel.
        def fn(x):
            return torch.reciprocal(torch.sqrt(x))

        x = torch.rand(64) + 1.0
        result, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        # A standalone sqrt (".sqrt(") must not survive; only ".rsqrt(" should.
        self.assertIn("rsqrt", code)
        self.assertNotIn(".sqrt(", code)
        self.assertEqual(result, fn(x))
        self.assertGreaterEqual(counters["inductor"]["pattern_matcher_count"], 1)

    def test_splitwithsizes_cat(self):
        # Good case
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [8, 24], 1)
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1], 1)
            return cat**2

        args = [
            torch.randn(2, 32, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 4)

        # Not all getitems are passed to cat
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [8, 8, 16], 1)
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            getitem_2 = split_with_sizes[2]
            cat = torch.ops.aten.cat.default([getitem, getitem_1], 1)
            return cat**2 + getitem_2

        args = [
            torch.randn(2, 32, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

        # Different dimensions  (TODO this case should be handled by replacing with a reshape)
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                a, [8, 8, 8, 8], 1
            )
            cat = torch.ops.aten.cat.default(split_with_sizes, 0)
            return cat**2

        args = [
            torch.randn(2, 32, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

        # https://github.com/pytorch/pytorch/issues/99686.
        def fn(a):
            x = torch.ops.aten.split_with_sizes.default(a, [3, 2, 3], dim=1)
            cat = torch.ops.aten.cat.default([x[1], x[0], x[2]], dim=1)
            return cat

        args = [
            torch.randn(1, 8, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

    def test_cat_splitwithsizes(self):
        # good case
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], 1)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                cat, [2, 3, 5], 1
            )
            return [s**2 for s in split_with_sizes]

        args = [
            torch.randn(2, 2, device=GPU_TYPE),
            torch.randn(2, 3, device=GPU_TYPE),
            torch.randn(2, 5, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 2)

        # cat node has other users
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], 1)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                cat, [2, 3, 5], 1
            )
            return [s**2 for s in split_with_sizes] + [cat**3]

        args = [
            torch.randn(2, 2, device=GPU_TYPE),
            torch.randn(2, 3, device=GPU_TYPE),
            torch.randn(2, 5, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

        # cat and split dims are different
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], 1)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                cat, [2, 3, 5], 0
            )
            return [s**2 for s in split_with_sizes]

        args = [
            torch.randn(10, 2, device=GPU_TYPE),
            torch.randn(10, 3, device=GPU_TYPE),
            torch.randn(10, 5, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

        # cat and split lengths are different
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], 1)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(cat, [5, 5], 1)
            return [s**2 for s in split_with_sizes]

        args = [
            torch.randn(2, 2, device=GPU_TYPE),
            torch.randn(2, 3, device=GPU_TYPE),
            torch.randn(2, 5, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

        # cat input sizes and split sizes are different
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], 1)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                cat, [2, 5, 3], 1
            )
            return [s**2 for s in split_with_sizes]

        args = [
            torch.randn(2, 2, device=GPU_TYPE),
            torch.randn(2, 3, device=GPU_TYPE),
            torch.randn(2, 5, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

    def test_cat_splitwithsizes_negative_dim(self):
        # cat on dim=1, split on dim=-1 name the same axis on a 2D input:
        # the pair must be eliminated exactly as with positive dims (#196905).
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], 1)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                cat, [2, 3, 5], -1
            )
            return [s**2 for s in split_with_sizes]

        args = [
            torch.randn(2, 2, device=GPU_TYPE),
            torch.randn(2, 3, device=GPU_TYPE),
            torch.randn(2, 5, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 2)

        # the mirror: cat dim negative, split dim positive
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], -1)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                cat, [2, 3, 5], 1
            )
            return [s**2 for s in split_with_sizes]

        self.common(fn, args, 1, 2)

        # negative dims on both sides, on a 3D input where the normalization
        # has to use the real rank
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], -2)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                cat, [2, 3, 5], -2
            )
            return [s**2 for s in split_with_sizes]

        args = [
            torch.randn(2, 2, 4, device=GPU_TYPE),
            torch.randn(2, 3, 4, device=GPU_TYPE),
            torch.randn(2, 5, 4, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 2)

        # a true mismatch still rejects: on 3D, cat dim=-1 (axis 2) vs split
        # dim=1, with the cat input count and split sizes in agreement so the
        # dims are the only thing that can reject
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], -1)
            split_with_sizes = torch.ops.aten.split_with_sizes.default(
                cat, [0, 0, 0], 1
            )
            return [s**2 for s in split_with_sizes]

        args = [
            torch.randn(4, 0, 2, device=GPU_TYPE),
            torch.randn(4, 0, 3, device=GPU_TYPE),
            torch.randn(4, 0, 5, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

        # eager cat accepts any dim when every input is a legacy (0,) empty;
        # the out-of-range dim must not crash extra_check
        def fn(a, b):
            cat = torch.ops.aten.cat.default([a, b], 1)
            return torch.ops.aten.split_with_sizes.default(cat, [0, 0], 0)

        args = [
            torch.empty(0, device=GPU_TYPE),
            torch.empty(0, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

        # a dim left at its default shows up as None in the graph; that
        # default is 0 and must match an explicit cat(dim=0)
        def fn(a, b, c):
            cat = torch.ops.aten.cat.default([a, b, c], 0)
            return torch.split_with_sizes(cat, [2, 3, 5])

        args = [
            torch.randn(2, device=GPU_TYPE),
            torch.randn(3, device=GPU_TYPE),
            torch.randn(5, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 2)

        # a legacy 1D empty riding along in the cat inputs has a lower rank
        # than the cat output; the extra_check must decline the match instead
        # of indexing it on the canonical dim and raising
        def fn(a, b):
            cat = torch.ops.aten.cat.default([a, b], 1)
            return torch.ops.aten.split_with_sizes.default(cat, [0, 0], -1)

        args = [
            torch.empty(0, device=GPU_TYPE),
            torch.empty(2, 0, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

    def test_splitwithsizes_cat_negative_dim(self):
        # the sibling direction: split on dim=1, cat on dim=-1 is the same
        # axis and must pass through the same as positive dims (#196905).
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [8, 24], 1)
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1], -1)
            return cat**2

        args = [
            torch.randn(2, 32, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 4)

        # negative dims on both sides also match
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [8, 24], -1)
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1], -1)
            return cat**2

        self.common(fn, args, 1, 4)

        # cat dim -1 vs split dim 0 is a true mismatch and must not collapse
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [1, 1], 0)
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1], -1)
            return cat**2

        args = [
            torch.randn(2, 32, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

        # all-legacy-empty cat keeps rank 1 while the dim stays out of range;
        # extra_check must compare raw rather than raise
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [0, 0], 0)
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1], 1)
            return cat**2

        args = [
            torch.empty(0, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

    def test_splitwithsizes_cat_omitted_dim(self):
        # dim defaults to 0 for both ops and aot autograd does not fill in
        # defaults, so an omitted dim traces to a different arity. Both sides
        # omitted must collapse exactly like the explicit case.
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [8, 24])
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1])
            return cat**2

        args = [
            torch.randn(32, 2, device=GPU_TYPE),
        ]
        self.common(fn, args, 1, 4)

        # only the split dim omitted: the default 0 must match an explicit
        # cat(dim=0)
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [8, 24])
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1], 0)
            return cat**2

        self.common(fn, args, 1, 4)

        # only the cat dim omitted
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [8, 24], 0)
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1])
            return cat**2

        self.common(fn, args, 1, 4)

        # split's default dim 0 against an explicit cat dim 1 is a true
        # mismatch and must not collapse
        def fn(a):
            split_with_sizes = torch.ops.aten.split_with_sizes.default(a, [16, 16])
            getitem = split_with_sizes[0]
            getitem_1 = split_with_sizes[1]
            cat = torch.ops.aten.cat.default([getitem, getitem_1], 1)
            return cat**2

        args = [
            torch.randn(32, 32, device=GPU_TYPE),
        ]
        self.common(fn, args, 0, 0)

    def test_symint_pattern_matching(self):
        import torch._inductor.config as config
        from torch._inductor.pattern_matcher import (
            fwd_only,
            PatternMatcherPass,
            register_replacement,
        )

        saved_graph = None

        class _CustomPass(PatternMatcherPass):
            def __init__(self) -> None:
                super().__init__()

            def __call__(self, g: torch.fx.graph.Graph):
                self.apply(g)
                nonlocal saved_graph
                saved_graph = g

        with config.patch(
            # leave custom pass only in post_grad_passes()
            pattern_matcher=False,
            # define pattern match as custom post grad opt pass
            post_grad_custom_pre_pass=None,
            post_grad_custom_post_pass=_CustomPass(),
        ):

            def add(x, y):
                return x + y

            # testing that
            def sym_minus(x, y):
                return (x - (-y.size(0))) - (y * -1) - y.size(0)

            device = "cpu"
            my_args = [
                torch.empty([8, 1], device=device),
                torch.empty([10], device=device),
            ]

            invoked = False

            def extra_check(match):
                nonlocal invoked
                invoked = True
                return True

            register_replacement(
                add,
                sym_minus,
                my_args,
                fwd_only,
                [config.post_grad_custom_post_pass],
                extra_check=extra_check,
            )

            @torch.compile(dynamic=True)
            def foo(x, y):
                return x + y

            x = torch.rand([8, 1])
            y = torch.rand([10])

            self.assertEqual(foo(x, y), x + y)

            self.assertTrue(invoked)
            # we trace out the y.sym_size in replacement
            FileCheck().check("sym_size_int").check_same("num_users=2").check_same(
                "target=torch.ops.aten.sym_size"
            ).run(str(saved_graph))

    @inductor_config.patch(fx_graph_remote_cache=False)
    def test_match_with_mutation(self):
        counter = 0
        test_pass = PatternMatcherPass(pass_name="test")

        @register_graph_pattern(
            CallFunction(
                torch.add, KeywordArg("x"), CallFunction(torch.sin, KeywordArg("x"))
            ),
            pass_dict=test_pass,
        )
        def _test(match, x):
            nonlocal counter
            counter += 1

        def fn0(x, y):
            a = torch.sin(x)
            b = torch.add(x, a)
            return b

        def fn1(x, y):
            a = torch.sin(x)
            x.copy_(y)
            b = torch.add(x, a)
            return b

        def fn2(x, y):
            a = torch.sin(x)
            with torch.no_grad():
                b = torch.add(x, a)
            return b

        def fn3(x, y):
            a = torch.sin(x)
            with torch.autocast(GPU_TYPE):
                b = torch.add(x, a)
            return b

        def fn4(x, y):
            a = torch.sin(x)
            torch.manual_seed(1234)
            b = torch.add(x, a)
            return b

        def fn5(x, y):
            a = torch.sin(x)
            torch.add(y, 1, out=x)
            b = torch.add(x, a)
            return b

        args = [
            torch.randn(5, 5, device=GPU_TYPE),
            torch.randn(5, 5, device=GPU_TYPE),
        ]

        with (
            unittest.mock.patch(
                "torch._inductor.fx_passes.pre_grad.config.pre_grad_fusion_options",
                {"test": {}},
            ),
            unittest.mock.patch(
                "torch._inductor.fx_passes.pre_grad.PRE_GRAD_FUSIONS",
                [],
            ),
            unittest.mock.patch(
                "torch._inductor.fx_passes.pre_grad.PRE_GRAD_PATTERNS",
                {"test": test_pass},
            ),
        ):
            for fn in (fn0, fn1, fn2, fn3, fn4, fn5):
                counter = 0
                expected = fn(*copy.deepcopy(args))
                actual = torch.compile(fn)(*copy.deepcopy(args))
                # should not match
                self.assertEqual(counter, int(fn is fn0))
                torch.testing.assert_close(actual, expected)

    def test_mutation_region_ids_update_after_replacement_adds_mutation(self):
        insert_mutation_pass = PatternMatcherPass()

        @register_graph_pattern(
            CallFunction(aten.sin.default, KeywordArg("x")),
            pass_dict=insert_mutation_pass,
        )
        def insert_mutation(match: Match, x):
            def repl(a):
                y = torch.sin(a)
                a.copy_(a)
                return y

            match.replace_by_example(repl, [x], run_functional_passes=False)

        later_pass = PatternMatcherPass()
        later_matches = 0

        @register_graph_pattern(
            CallFunction(
                aten.cos.default,
                CallFunction(aten.sin.default, KeywordArg("x")),
            ),
            pass_dict=later_pass,
        )
        def match_across_mutation(match: Match, x):
            nonlocal later_matches
            later_matches += 1

        def fn(x):
            y = torch.sin(x)
            return torch.cos(y)

        gm = make_fx(fn)(torch.randn(4))
        graph = gm.graph

        self.assertEqual(insert_mutation_pass.apply(graph), 1)
        self.assertEqual(later_pass.apply(graph), 0)
        self.assertEqual(later_matches, 0)

        nodes_by_target = {
            node.target: node for node in graph.nodes if node.op == "call_function"
        }
        self.assertEqual(
            nodes_by_target[aten.sin.default].meta["mutation_region_id"], 0
        )
        self.assertEqual(
            nodes_by_target[aten.copy_.default].meta["mutation_region_id"], 1
        )
        self.assertEqual(
            nodes_by_target[aten.cos.default].meta["mutation_region_id"], 1
        )

    def test_pure_replacement_skips_mutation_region_refresh(self):
        pure_replacement_pass = PatternMatcherPass()

        def pattern(x):
            return torch.sin(x)

        def replacement(x):
            return torch.cos(x)

        register_replacement(
            pattern,
            replacement,
            [torch.randn(4)],
            fwd_only,
            pure_replacement_pass,
        )

        gm = make_fx(pattern)(torch.randn(4))
        with unittest.mock.patch.object(
            pattern_matcher,
            "_mutation_region_refresh",
            side_effect=AssertionError("pure replacements should not refresh"),
        ):
            self.assertEqual(pure_replacement_pass.apply(gm.graph), 1)

    def test_pure_graph_pattern_skips_mutation_region_refresh(self):
        pure_graph_pass = PatternMatcherPass()

        @register_graph_pattern(
            CallFunction(aten.sin.default, KeywordArg("x")),
            pass_dict=pure_graph_pass,
        )
        def pure_graph_pattern(match: Match, x):
            pass

        def fn(x):
            return torch.sin(x)

        gm = make_fx(fn)(torch.randn(4))
        pattern_matcher.compute_mutation_region_ids(gm.graph)
        with unittest.mock.patch.object(
            pattern_matcher,
            "compute_mutation_region_ids",
            side_effect=AssertionError("pure graph patterns should not refresh"),
        ):
            self.assertEqual(pure_graph_pass.apply(gm.graph), 1)

    def test_mutating_register_replacement_refreshes_mutation_regions(self):
        insert_mutation_pass = PatternMatcherPass()

        def pattern(x):
            return torch.sin(x)

        def replacement(x):
            y = torch.sin(x)
            x.copy_(x)
            return y

        register_replacement(
            pattern,
            replacement,
            [torch.randn(4)],
            fwd_only,
            insert_mutation_pass,
        )

        later_pass = PatternMatcherPass()
        later_matches = 0

        @register_graph_pattern(
            CallFunction(
                aten.cos.default,
                CallFunction(aten.sin.default, KeywordArg("x")),
            ),
            pass_dict=later_pass,
        )
        def match_across_mutation(match: Match, x):
            nonlocal later_matches
            later_matches += 1

        def fn(x):
            y = torch.sin(x)
            return torch.cos(y)

        gm = make_fx(fn)(torch.randn(4))
        graph = gm.graph

        self.assertEqual(insert_mutation_pass.apply(graph), 1)
        self.assertEqual(later_pass.apply(graph), 0)
        self.assertEqual(later_matches, 0)

        nodes_by_target = {
            node.target: node for node in graph.nodes if node.op == "call_function"
        }
        self.assertEqual(
            nodes_by_target[aten.sin.default].meta["mutation_region_id"], 0
        )
        self.assertEqual(
            nodes_by_target[aten.copy_.default].meta["mutation_region_id"], 1
        )
        self.assertEqual(
            nodes_by_target[aten.cos.default].meta["mutation_region_id"], 1
        )

    def test_graph_pattern_mutation_before_match_refreshes_full_graph(self):
        insert_mutation_pass = PatternMatcherPass()

        @register_graph_pattern(
            CallFunction(
                aten.relu.default,
                CallFunction(aten.neg.default, KeywordArg("z")),
            ),
            pass_dict=insert_mutation_pass,
        )
        def insert_mutation_before_match(match: Match, z):
            sin_node = z.args[0]
            x = sin_node.args[0]
            with match.graph.inserting_before(z):
                match.graph.call_function(aten.copy_.default, (x, x))

        later_pass = PatternMatcherPass()
        later_matches = 0

        @register_graph_pattern(
            CallFunction(
                aten.relu.default,
                CallFunction(
                    aten.neg.default,
                    CallFunction(
                        aten.cos.default,
                        CallFunction(aten.sin.default, KeywordArg("x")),
                    ),
                ),
            ),
            pass_dict=later_pass,
        )
        def match_across_mutation(match: Match, x):
            nonlocal later_matches
            later_matches += 1

        def fn(x):
            return torch.relu(torch.neg(torch.cos(torch.sin(x))))

        gm = make_fx(fn)(torch.randn(4))
        graph = gm.graph

        self.assertEqual(insert_mutation_pass.apply(graph), 1)
        self.assertEqual(later_pass.apply(graph), 0)
        self.assertEqual(later_matches, 0)

        nodes_by_target = {
            node.target: node for node in graph.nodes if node.op == "call_function"
        }
        self.assertEqual(
            nodes_by_target[aten.sin.default].meta["mutation_region_id"], 0
        )
        self.assertEqual(
            nodes_by_target[aten.copy_.default].meta["mutation_region_id"], 1
        )
        self.assertEqual(
            nodes_by_target[aten.cos.default].meta["mutation_region_id"], 1
        )
        self.assertEqual(
            nodes_by_target[aten.neg.default].meta["mutation_region_id"], 1
        )
        self.assertEqual(
            nodes_by_target[aten.relu.default].meta["mutation_region_id"], 1
        )

    def test_remove_pointless_clones(self):
        @torch.compile(fullgraph=True)
        def fn(a, b):
            return torch.mm(a, b).clone()

        _, (code) = run_and_get_code(fn, torch.randn(8, 8), torch.randn(8, 8))
        # clone would create a buf1
        self.assertIn("return (buf0, )", code[0])
        self.assertNotIn("async_compile.cpp", code[0])

    def test_unfuse_bias_addmm(self):
        args = [
            torch.randn(20, device=GPU_TYPE),
            torch.randn(10, 15, device=GPU_TYPE),
            torch.randn(15, 20, device=GPU_TYPE),
        ]

        @torch.compile()
        def fn(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b)

        _, (code) = run_and_get_code(fn, args[0], args[1], args[2])
        FileCheck().check("extern_kernels.addmm(").run(code[0])

        @torch.compile()
        def fn2(inp, a, b):
            return torch.nn.functional.gelu(torch.ops.aten.addmm(inp, a, b))

        _, (code) = run_and_get_code(fn2, args[0], args[1], args[2])
        FileCheck().check_not("extern_kernels.addmm(").run(code[0])

        @torch.compile()
        def fn2(inp, a, b):
            return torch.nn.functional.gelu(
                torch.ops.aten.addmm(inp, a, b).unsqueeze(0)
            )

        # hit the view path
        _, (code) = run_and_get_code(fn2, args[0], args[1], args[2])
        FileCheck().check_not("extern_kernels.addmm(").run(code[0])

    @parametrize("op", (torch.addmm, torch.baddbmm))
    @parametrize("device", ("cuda", "xpu", "mps"))
    @parametrize("beta", (0, 1))
    def test_unfuse_bias_zero_beta(self, op, device, beta):
        def fn(inp, a, b):
            return op(inp, a, b, beta=beta).relu()

        mat_shape = (4, 4) if op is torch.addmm else (2, 4, 4)
        with torch._subclasses.FakeTensorMode():
            args = (
                torch.empty(4, device=device),
                torch.empty(mat_shape, device=device),
                torch.empty(mat_shape, device=device),
            )
            gm = make_fx(fn)(*args)
            patterns = torch._inductor.fx_passes.post_grad.pass_patterns[2]
            # beta == 0 stays fused so the lowering drops the ignored input.
            self.assertEqual(patterns.apply(gm), int(beta != 0))

    def test_unfuse_broadcast_bias_baddbmm(self):
        args = [
            torch.randn(4, 1, 8, device=GPU_TYPE),
            torch.randn(4, 6, 5, device=GPU_TYPE),
            torch.randn(4, 5, 8, device=GPU_TYPE),
        ]

        @torch.compile()
        def fn(inp, a, b):
            return torch.ops.aten.baddbmm(inp, a, b)

        actual, (code) = run_and_get_code(fn, args[0], args[1], args[2])
        self.assertEqual(actual, torch.baddbmm(*args))
        FileCheck().check("extern_kernels.baddbmm(").run(code[0])

        @torch.compile()
        def fn2(inp, a, b):
            return torch.nn.functional.gelu(torch.ops.aten.baddbmm(inp, a, b))

        actual, (code) = run_and_get_code(fn2, args[0], args[1], args[2])
        self.assertEqual(actual, torch.nn.functional.gelu(torch.baddbmm(*args)))
        FileCheck().check_not("extern_kernels.baddbmm(").check(
            "extern_kernels.bmm("
        ).run(code[0])

        @torch.compile()
        def fn3(inp, a, b):
            inp = inp.expand(4, 6, 8)
            return torch.ops.aten.baddbmm(inp, a, b).relu()

        actual, (code) = run_and_get_code(fn3, args[0], args[1], args[2])
        expanded_bias = args[0].expand(4, 6, 8)
        self.assertEqual(expanded_bias.stride(1), 0)
        self.assertEqual(actual, torch.baddbmm(expanded_bias, args[1], args[2]).relu())
        FileCheck().check_not("extern_kernels.baddbmm(").check(
            "extern_kernels.bmm("
        ).run(code[0])

    def test_unfuse_broadcast_bias_baddbmm_alpha_beta(self):
        args = [
            torch.randn(4, 1, 8, device=GPU_TYPE),
            torch.randn(4, 6, 5, device=GPU_TYPE),
            torch.randn(4, 5, 8, device=GPU_TYPE),
        ]

        @torch.compile()
        def fn(inp, a, b):
            return torch.nn.functional.relu(
                torch.ops.aten.baddbmm(inp, a, b, alpha=0.8, beta=0.2)
            )

        actual, (code) = run_and_get_code(fn, args[0], args[1], args[2])
        expected = torch.nn.functional.relu(
            torch.baddbmm(args[0], args[1], args[2], alpha=0.8, beta=0.2)
        )
        self.assertEqual(actual, expected)
        FileCheck().check_not("extern_kernels.baddbmm(").check(
            "extern_kernels.bmm("
        ).run(code[0])

    def test_preserve_accumulator_addmm_with_pointwise(self):
        args = [
            torch.randn(10, 20, device=GPU_TYPE),
            torch.randn(10, 15, device=GPU_TYPE),
            torch.randn(15, 20, device=GPU_TYPE),
        ]

        @torch.compile()
        def fn(inp, a, b):
            inp = torch.sin(inp)
            return torch.nn.functional.gelu(torch.ops.aten.addmm(inp, a, b))

        actual, (code) = run_and_get_code(fn, args[0], args[1], args[2])
        self.assertEqual(
            actual, torch.nn.functional.gelu(torch.addmm(torch.sin(args[0]), *args[1:]))
        )
        FileCheck().check("extern_kernels.addmm(").run(code[0])

    def test_unfuse_same_shape_leaf_bias_addmm(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.randn(10, 20, device=GPU_TYPE))

            def forward(self, a, b):
                return (torch.mm(a, b) + self.bias).relu()

        mod = Mod()
        args = [
            torch.randn(10, 15, device=GPU_TYPE),
            torch.randn(15, 20, device=GPU_TYPE),
        ]

        actual, (code) = run_and_get_code(torch.compile(mod), args[0], args[1])
        self.assertEqual(actual, mod(*args))
        FileCheck().check_not("extern_kernels.addmm(").run(code[0])

    def test_addmm_fusion_extra_check_without_beta_kwarg(self):
        graph = torch.fx.Graph()
        inp = graph.placeholder("inp")
        mat1 = graph.placeholder("mat1")
        mat2 = graph.placeholder("mat2")
        mm = graph.call_function(torch.ops.aten.mm.default, (mat1, mat2))
        mm_plus_inp = graph.call_function(torch.ops.aten.add.Tensor, (mm, inp))
        graph.call_function(torch.ops.aten.relu.default, (mm_plus_inp,))
        inp_plus_mm = graph.call_function(torch.ops.aten.add.Tensor, (inp, mm))
        graph.call_function(torch.ops.aten.relu.default, (inp_plus_mm,))

        mps_device = torch.device("mps")
        with torch._subclasses.FakeTensorMode():
            inp.meta["val"] = torch.empty(10, 20, device=mps_device)
            mat1.meta["val"] = torch.empty(10, 15, device=mps_device)
            mat2.meta["val"] = torch.empty(15, 20, device=mps_device)
            mm_plus_inp.meta["val"] = torch.empty(10, 20, device=mps_device)
            inp_plus_mm.meta["val"] = torch.empty(10, 20, device=mps_device)

        for output in (mm_plus_inp, inp_plus_mm):
            match = types.SimpleNamespace(
                args=[mat1, mat2],
                kwargs={"inp": inp},
                output_node=lambda output=output: output,
            )
            self.assertTrue(
                torch._inductor.fx_passes.post_grad.should_prefer_unfused_addmm(match)
            )

    def test_unfuse_expanded_bias_addmm(self):
        args = [
            torch.randn(20, device=GPU_TYPE),
            torch.randn(10, 15, device=GPU_TYPE),
            torch.randn(15, 20, device=GPU_TYPE),
        ]

        @torch.compile()
        def fn(bias, a, b):
            bias = bias.unsqueeze(0).expand(10, 20)
            return torch.ops.aten.addmm(bias, a, b).relu()

        actual, (code) = run_and_get_code(fn, args[0], args[1], args[2])
        bias = args[0].unsqueeze(0).expand(10, 20)
        self.assertEqual(bias.stride(0), 0)
        self.assertEqual(actual, torch.addmm(bias, args[1], args[2]).relu())
        FileCheck().check_not("extern_kernels.addmm(").run(code[0])

    @parametrize("inplace", [False, True])
    def test_accumulator_addmm_loop_does_not_delay_pointwise(self, inplace):
        def fn(x, ws):
            buf = torch.zeros_like(x)
            for w in ws:
                if inplace:
                    buf.addmm_(w, w)
                else:
                    buf = torch.addmm(buf, w, w)
                buf = torch.cos(buf)
            return buf

        args = [
            torch.randn(32, 32, device=GPU_TYPE),
            [torch.randn(32, 32, device=GPU_TYPE) for _ in range(3)],
        ]

        actual, (code) = run_and_get_code(torch.compile(fn), args[0], args[1])
        self.assertEqual(actual, fn(*args))
        self.assertEqual(code[0].count("extern_kernels.addmm("), 3)
        self.assertNotIn("extern_kernels.mm(", code[0])

    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @inductor_config.patch(
        {
            "fx_graph_remote_cache": False,
            "keep_addmm_fused_for_half_dtypes": True,
        }
    )
    def test_unfuse_bias_addmm_half_dtypes(self, dtype):
        args = [
            torch.randn(20, device=GPU_TYPE, dtype=dtype),
            torch.randn(10, 15, device=GPU_TYPE, dtype=dtype),
            torch.randn(15, 20, device=GPU_TYPE, dtype=dtype),
        ]

        # addmm with pointwise consumer should not be unfused for half dtypes
        # to avoid precision loss from extra truncation at the mm output
        @torch.compile()
        def fn(inp, a, b):
            return torch.nn.functional.gelu(torch.ops.aten.addmm(inp, a, b))

        _, (code) = run_and_get_code(fn, args[0], args[1], args[2])
        FileCheck().check("extern_kernels.addmm(").run(code[0])

    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @inductor_config.patch(
        {
            "fx_graph_remote_cache": False,
            "keep_addmm_fused_for_half_dtypes": False,
        }
    )
    def test_unfuse_bias_addmm_half_dtypes_when_flag_disabled(self, dtype):
        args = [
            torch.randn(20, device=GPU_TYPE, dtype=dtype),
            torch.randn(10, 15, device=GPU_TYPE, dtype=dtype),
            torch.randn(15, 20, device=GPU_TYPE, dtype=dtype),
        ]

        @torch.compile()
        def fn(inp, a, b):
            return torch.nn.functional.gelu(torch.ops.aten.addmm(inp, a, b))

        _, (code) = run_and_get_code(fn, args[0], args[1], args[2])
        FileCheck().check_not("extern_kernels.addmm(").run(code[0])

    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @inductor_config.patch(
        {
            "fx_graph_remote_cache": False,
            "keep_addmm_fused_for_half_dtypes": True,
        }
    )
    @unittest.skipIf(
        GPU_TYPE != "xpu",
        "narrowing-cast unfuse is XPU-only; CUDA/ROCm keep addmm fused",
    )
    def test_unfuse_bias_addmm_half_dtypes_narrowing_cast(self, dtype):
        # When bias is fp32 and cast to a half dtype (e.g. AMP), unfusing
        # lets the Triton pointwise kernel load the fp32 bias directly,
        # preserving precision instead of truncating before fused addmm.
        bias_fp32 = torch.randn(20, device=GPU_TYPE, dtype=torch.float32)
        args = [
            torch.randn(10, 15, device=GPU_TYPE, dtype=dtype),
            torch.randn(15, 20, device=GPU_TYPE, dtype=dtype),
        ]

        @torch.compile()
        def fn(bias, a, b):
            bias_half = bias.to(dtype)
            return torch.nn.functional.gelu(torch.ops.aten.addmm(bias_half, a, b))

        _, (code) = run_and_get_code(fn, bias_fp32, args[0], args[1])
        # Should be unfused (mm, not addmm) because bias is a narrowing cast
        FileCheck().check_not("extern_kernels.addmm(").run(code[0])

    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @inductor_config.patch(
        {
            "fx_graph_remote_cache": False,
            "keep_addmm_fused_for_half_dtypes": True,
        }
    )
    def test_unfuse_bias_addmm_half_dtypes_narrowing_cast_numerics(self, dtype):
        # Verify that unfusing a narrowing-cast bias produces results whose
        # RMSE vs fp64 stays within 3x of eager's RMSE (the torchbench
        # accuracy check threshold for half dtypes).
        torch.manual_seed(42)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linears = torch.nn.ModuleList(
                    [torch.nn.Linear(256, 256) for _ in range(8)]
                )
                for l in self.linears:
                    l.bias.data = torch.randn(256, device=GPU_TYPE) * 0.01 + 1.0
                    l.weight.data *= 0.1

            def forward(self, x):
                for l in self.linears:
                    x = l(x) + x  # residual add is pointwise use
                return x

        model = Model().to(GPU_TYPE)
        x = torch.randn(32, 256, device=GPU_TYPE)

        def rmse(a, b):
            return torch.sqrt(torch.mean((a.float() - b.float()) ** 2)).item()

        # fp64 ground truth
        model_fp64 = Model().double().to(GPU_TYPE)
        model_fp64.load_state_dict(
            {k: v.double() for k, v in model.state_dict().items()}
        )
        with torch.no_grad():
            fp64_ref = model_fp64(x.double())

        # Eager under AMP
        with torch.no_grad(), torch.autocast(GPU_TYPE, dtype=dtype):
            eager_out = model(x)

        # Compiled under AMP
        torch._dynamo.reset()
        compiled = torch.compile(model)
        with torch.no_grad(), torch.autocast(GPU_TYPE, dtype=dtype):
            compiled_out = compiled(x)

        eager_err = rmse(fp64_ref, eager_out)
        compiled_err = rmse(fp64_ref, compiled_out)
        # compiled should not be significantly worse than eager
        self.assertLessEqual(compiled_err, 3.0 * eager_err + 1e-4)

    def test_addmm_alpha_beta_with_pointwise(self):
        # Test that addmm with alpha/beta != 1 is unfused correctly with pointwise ops
        # See https://github.com/pytorch/pytorch/issues/167313
        x = torch.rand(2, device=GPU_TYPE)
        a = torch.rand(2, 3, device=GPU_TYPE)
        b = torch.rand(3, 2, device=GPU_TYPE)

        def f(x, a, b):
            return torch.nn.functional.relu(torch.addmm(x, a, b, alpha=0.8, beta=0.2))

        fc = torch.compile(f)

        expected = f(x, a, b)
        actual = fc(x, a, b)

        # The compiled version should produce the same result as eager
        torch.testing.assert_close(actual, expected)

        # Verify that addmm is unfused (should not use extern_kernels.addmm)
        # The pattern should be replaced with beta * x + alpha * (a @ b)
        _, (code) = run_and_get_code(fc, x, a, b)
        FileCheck().check_not("extern_kernels.addmm(").run(code[0])

        # Test with alpha=1, beta=1 (default) - should also unfuse
        def f_default(x, a, b):
            return torch.nn.functional.relu(torch.addmm(x, a, b))

        fc_default = torch.compile(f_default)
        expected_default = f_default(x, a, b)
        actual_default = fc_default(x, a, b)

        torch.testing.assert_close(actual_default, expected_default)

        # Should unfuse and not use extern_kernels.addmm
        _, (code) = run_and_get_code(fc_default, x, a, b)
        FileCheck().check_not("extern_kernels.addmm(").run(code[0])

    def test_serialized_patterns_up_to_date(self):
        import torch.utils._pytree as pytree
        from torch._inductor.fx_passes import joint_graph
        from torch._inductor.pattern_matcher import _known_precompiled_patterns

        # Ensure the patterns are loaded
        os.environ.pop("PYTORCH_GEN_PATTERNS", None)
        joint_graph.lazy_init()

        with torch._subclasses.FakeTensorMode() as mode:
            for precompiled in _known_precompiled_patterns:
                # Because the example_inputs were saved as fake tensors in a
                # different FakeTensorMode we need to update them to our
                # FakeTensorMode().
                def remap_fake_tensor(x):
                    if isinstance(x, torch.Tensor):
                        return torch._subclasses.FakeTensor.from_tensor(x, mode)
                    return x

                example_inputs = pytree.tree_map(
                    remap_fake_tensor, precompiled.example_inputs
                )

                pattern = gen_pattern(
                    precompiled.search_fn,
                    example_inputs,
                    precompiled.trace_fn,
                    precompiled.scalar_workaround,
                )
                pattern_pp = PatternPrettyPrinter.run(pattern)

                self.assertEqual(
                    pattern_pp,
                    PatternPrettyPrinter.run(precompiled.search_fn_pattern),
                    msg=lambda msg: (
                        f"{msg}\nFound mismatched pattern {precompiled.search_fn.__name__}. Run torchgen/fuse/gen_patterns.py"
                    ),
                )

                # Since we've already checked that the serialized patterns match
                # lets verify the serializer by ensuring the generated patterns
                # also match (since search_fn_pattern is the serialized version
                # of search_fn).
                self.assertTrue(pattern.pattern_eq(precompiled.search_fn_pattern))

    @xfailIfSM89
    @inductor_config.patch(
        {
            "triton.unique_kernel_names": "original_aten",
            "fx_graph_remote_cache": False,
            "max_autotune_gemm_backends": "TRITON",
        }
    )
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_original_aten_preserved_split_addmm(self):
        # bias addmm -> elementwise should be decomposed into
        # mm -> add -> elementwise.
        def fn(x, y, z):
            return torch.addmm(z, x, y).sin()

        args = [
            torch.randn(16, 24, device=GPU_TYPE),
            torch.randn(24, 32, device=GPU_TYPE),
            torch.randn(32, device=GPU_TYPE),
        ]

        counters.clear()

        opt_fn = torch.compile(fn, mode="max-autotune")
        ret, code = run_and_get_code(opt_fn, *args)
        self.assertEqual(counters["inductor"]["pattern_matcher_count"], 1)

        # The mm kernel should use a template (because we set max_autotune_gemm_backends = TRITON).
        # Its name should contain `addmm` because `addmm` was the original aten op where the mm came from.
        FileCheck().check_not("extern_kernels.addmm(").check(
            "def triton_tem_fused_addmm"
        ).run(code[0])

    @inductor_config.patch(fx_graph_remote_cache=False)
    def test_match_equivalent_function_invocations1(self):
        counter = 0
        test_pass = PatternMatcherPass()

        args = [
            torch.randn(20, device=GPU_TYPE),
            torch.randn(10, 15, device=GPU_TYPE),
            torch.randn(15, 20, device=GPU_TYPE),
        ]

        def f0(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b)

        def f1(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b, beta=1.0)

        def f2(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b, beta=1.0, alpha=1.0)

        # This graph pattern should successfully match all of the above functions
        @register_graph_pattern(
            CallFunction(
                torch.ops.aten.addmm,
                Arg(),
                Arg(),
                Arg(),
                beta=KeywordArg("beta"),
                alpha=KeywordArg("alpha"),
            ),
            pass_dict=test_pass,
        )
        def addmm_replacement(match: Match, inp, mat1, mat2, beta, alpha):
            nonlocal counter
            counter += 1

            def repl(inp, x1, x2):
                return (x1 @ x2) * alpha + inp * beta

            with V.fake_mode:
                match.replace_by_example(repl, [inp, mat1, mat2])

        with unittest.mock.patch(
            "torch._inductor.fx_passes.post_grad.pass_patterns",
            torch._inductor.fx_passes.post_grad.pass_patterns + [test_pass],
        ):
            for fn in (f0, f1, f2):
                counter = 0
                expected = fn(*copy.deepcopy(args))
                opt_fn = torch.compile(fn)
                actual, (code) = run_and_get_code(opt_fn, args[0], args[1], args[2])
                # pattern should match
                self.assertEqual(counter, 1)
                self.assertEqual(actual, expected)
                # addmm should be replaced
                FileCheck().check_not("extern_kernels.addmm(").run(code[0])

    @inductor_config.patch(fx_graph_remote_cache=False)
    def test_replace_by_example_in_pre_grad(self):
        counter = 0
        test_pass = PatternMatcherPass()

        args = [
            torch.randn(20, device=GPU_TYPE),
            torch.randn(10, 15, device=GPU_TYPE),
            torch.randn(15, 20, device=GPU_TYPE),
        ]

        def fn(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b)

        # This graph pattern should successfully match all of the above functions
        @register_graph_pattern(
            CallFunction(
                torch.ops.aten.addmm,
                Arg(),
                Arg(),
                Arg(),
                beta=KeywordArg("beta"),
                alpha=KeywordArg("alpha"),
            ),
            pass_dict=test_pass,
        )
        def addmm_replacement(match: Match, inp, mat1, mat2, beta, alpha):
            nonlocal counter
            counter += 1

            def repl(inp, x1, x2):
                return (x1 @ x2) * alpha + inp * beta

            match.replace_by_example(repl, [inp, mat1, mat2])

        with inductor_config.patch(
            pre_grad_custom_pass=lambda *args: test_pass.apply(*args),
            pre_grad_pass_timing="early",
        ):
            counter = 0
            expected = fn(*copy.deepcopy(args))
            opt_fn = torch.compile(fn)
            actual, (code) = run_and_get_code(opt_fn, args[0], args[1], args[2])
            # pattern should match
            self.assertEqual(counter, 1)
            self.assertEqual(actual, expected)

    def test_addmm_dtype_mismatch(self):
        a = torch.nn.Linear(1024, 1024, bias=False).to(GPU_TYPE)
        a = a.to(dtype=torch.float16)

        w = torch.randn(1024, 1024, device=GPU_TYPE)

        def func():
            x = torch.ones(1024, 1024, device=GPU_TYPE, dtype=torch.float16)
            x = a(x)
            x = x + w
            return x

        actual, (code) = run_and_get_code(torch.compile(func))
        self.assertEqual(actual, func())
        FileCheck().check_not("addmm").run(code[0])

    def test_replace_mul_zero(self):
        def test(x, y):
            return x + (y * 0)

        # For integer dtypes, y * 0 is uniformly 0, so the multiply is folded
        # away and y (in_ptr1) is never read. The outer x + 0 still runs to
        # avoid aliasing the graph output with input x.
        xi = torch.randint(0, 10, [256], device=GPU_TYPE)
        yi = torch.randint(0, 10, [256], device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(test), xi, yi)
        FileCheck().check_not("in_ptr1").run(code[0])
        self.assertEqual(out, test(xi, yi))

        # For floating point dtypes, y * 0 must NOT be folded to 0: nan * 0 == nan
        # and (+/-inf) * 0 == nan, so the multiply has to run and read y (in_ptr1)
        # to match eager.
        xf = torch.rand([8], device=GPU_TYPE)
        yf = torch.tensor(
            [float("nan"), float("inf"), float("-inf"), 0.0, 1.0, -1.0, 2.0, -3.0],
            device=GPU_TYPE,
        )
        out, code = run_and_get_code(torch.compile(test), xf, yf)
        FileCheck().check("in_ptr1").run(code[0])
        self.assertEqual(out, test(xf, yf))

    @inductor_config.patch(fx_graph_remote_cache=False)
    def test_match_equivalent_function_invocations2(self):
        counter = 0
        test_pass = PatternMatcherPass()

        args = [
            torch.randn(20, device=GPU_TYPE),
            torch.randn(10, 15, device=GPU_TYPE),
            torch.randn(15, 20, device=GPU_TYPE),
        ]

        def f0(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b)

        def f1(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b, beta=1.0)

        def f2(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b, beta=1.0, alpha=1.0)

        # This graph pattern should only match f0
        @register_graph_pattern(
            CallFunction(torch.ops.aten.addmm, Arg(), Arg(), Arg()),
            pass_dict=test_pass,
        )
        def addmm_replacement(match: Match, inp, mat1, mat2):
            nonlocal counter
            counter += 1

            def repl(inp, x1, x2):
                return x1 @ x2 + inp

            with V.fake_mode:
                match.replace_by_example(repl, [inp, mat1, mat2])

        with unittest.mock.patch(
            "torch._inductor.fx_passes.post_grad.pass_patterns",
            torch._inductor.fx_passes.post_grad.pass_patterns + [test_pass],
        ):
            for fn in (f0, f1, f2):
                counter = 0
                expected = fn(*copy.deepcopy(args))
                actual = torch.compile(fn)(*copy.deepcopy(args))
                self.assertEqual(counter, 1)
                torch.testing.assert_close(actual, expected)

    def test_input_output_same(self):
        def pattern(x, y):
            out1 = torch.add(x, y)
            return out1, x

        def replace(x, y):
            out1 = torch.mul(x, y)
            out2 = torch.mul(out1, y)
            return out1, out2

        my_patterns = PatternMatcherPass()
        inputs = (torch.ones(3, 3), torch.ones(3, 3))
        register_replacement(pattern, replace, inputs, fwd_only, my_patterns)

        def custom_pass(graph: torch.fx.Graph) -> torch.fx.Graph:
            _ = my_patterns.apply(graph)
            stable_topological_sort(graph)
            graph.eliminate_dead_code()
            return graph

        @torch.compile(
            options={
                "post_grad_custom_post_pass": custom_pass,
            }
        )
        def f(x, y):
            res = torch.add(x, y)
            sub = torch.sub(res, x)
            return sub

        test, (code,) = run_and_get_code(f, *(torch.ones(3, 3), torch.ones(3, 3)))

        self.assertTrue("aten.add.default" not in code)
        self.assertTrue("aten.mul.default" not in code)

    @inductor_config.patch(fx_graph_remote_cache=False)
    def test_match_equivalent_function_invocations3(self):
        counter = 0
        test_pass = PatternMatcherPass()

        args = [
            torch.randn(20, device=GPU_TYPE),
            torch.randn(10, 15, device=GPU_TYPE),
            torch.randn(15, 20, device=GPU_TYPE),
        ]

        def f0(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b)

        def f1(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b, beta=1.0)

        def f2(inp, a, b):
            return torch.ops.aten.addmm(inp, a, b, beta=1.0, alpha=1.0)

        # This graph pattern should only match f1
        @register_graph_pattern(
            CallFunction(
                torch.ops.aten.addmm, Arg(), Arg(), Arg(), beta=KeywordArg("beta")
            ),
            pass_dict=test_pass,
        )
        def addmm_replacement(match: Match, inp, mat1, mat2, beta):
            nonlocal counter
            counter += 1

            def repl(inp, x1, x2):
                return x1 @ x2 + inp

            with V.fake_mode:
                match.replace_by_example(repl, [inp, mat1, mat2])

        with unittest.mock.patch(
            "torch._inductor.fx_passes.post_grad.pass_patterns",
            torch._inductor.fx_passes.post_grad.pass_patterns + [test_pass],
        ):
            for fn in (f0, f1, f2):
                counter = 0
                expected = fn(*copy.deepcopy(args))
                actual = torch.compile(fn)(*copy.deepcopy(args))
                self.assertEqual(counter, 1)
                torch.testing.assert_close(actual, expected)

    def test_stable_topological_sort(self):
        def fn1(a, b):
            return a + b

        graph = torch.fx.Graph()
        a = graph.placeholder("x")
        b = graph.placeholder("y")
        c = graph.call_function(fn1, (a, b))
        stable_topological_sort(graph)
        self.assertEqual(list(graph.nodes), [a, b, c])

        graph = torch.fx.Graph()
        b = graph.placeholder("y")
        a = graph.placeholder("x")
        c = graph.call_function(fn1, (a, b))
        stable_topological_sort(graph)
        self.assertEqual(list(graph.nodes), [b, a, c])

        graph = torch.fx.Graph()
        a = graph.placeholder("x")
        b = graph.placeholder("y")
        c = graph.call_function(fn1, (b, a))
        c.append(a)
        stable_topological_sort(graph)
        self.assertEqual(list(graph.nodes), [b, a, c])

    def test_scaled_softmax(self):
        def mul_softmax(a, b):
            return F.softmax(a * b, dim=0)

        def div_softmax(x, inv_scale):
            return F.softmax(x / inv_scale, dim=0)

        x = torch.randn(10, 10)
        scale = 1e6
        inv_scale = 1 / scale
        self.common(mul_softmax, (x, scale), 1, 3)
        self.common(mul_softmax, (scale, x), 1, 3)
        self.common(div_softmax, (x, inv_scale), 1, 3)

        scale = torch.randn(10) * 1e6
        inv_scale = 1 / scale
        self.common(mul_softmax, (x, scale), 1, 3)
        self.common(mul_softmax, (scale, x), 1, 3)
        self.common(div_softmax, (x, inv_scale), 1, 3)

        scale = torch.randn(1, 10) * 1e6
        inv_scale = 1 / scale
        self.common(mul_softmax, (x, scale), 1, 3)
        self.common(mul_softmax, (scale, x), 1, 3)
        self.common(div_softmax, (x, inv_scale), 1, 3)

        # Test matching with type promotion
        x = torch.randn(10, 10, dtype=torch.bfloat16)
        scale = torch.randn(10, dtype=torch.bfloat16) * 1e6
        inv_scale = 1 / scale
        self.common(mul_softmax, (x, scale), 1, 4, reference_in_float=True)
        self.common(mul_softmax, (scale, x), 1, 4, reference_in_float=True)
        self.common(div_softmax, (x, inv_scale), 1, 4, reference_in_float=True)

        # No match if scale changes in softmax dim
        scale = torch.randn(10, 10)
        self.common(mul_softmax, (x, scale), 0, 0)
        self.common(mul_softmax, (scale, x), 0, 0)
        self.common(div_softmax, (x, scale), 0, 0)

    @inductor_config.patch(fx_graph_cache=False)
    def test_scaled_softmax_nonfinite_matches_eager(self):
        def check(fn, args):
            torch._dynamo.reset()
            counters.clear()
            expected = fn(*args)
            actual, _ = run_and_get_code(torch.compile(fn), *args)
            torch.testing.assert_close(actual[0], expected[0])
            self.assertTrue(torch.isnan(expected[-1]).all().item())
            self.assertTrue(torch.isnan(actual[-1]).all().item())
            self.assertGreaterEqual(counters["inductor"]["pattern_matcher_count"], 1)

        def mul_softmax(x, scale):
            for _ in range(3):
                x = x * scale
            return x, F.softmax(x, dim=0)

        def div_softmax(x, inv_scale):
            x = x / inv_scale
            return x, F.softmax(x, dim=0)

        def duplicated_mul_softmax(x, scale):
            y = x
            for _ in range(3):
                y = y * scale
            z = x
            for _ in range(3):
                z = z * scale
            return y, F.softmax(z, dim=0)

        torch.manual_seed(100)
        check(mul_softmax, (torch.randn((1, 10)), torch.tensor([-1.7e14])))
        check(duplicated_mul_softmax, (torch.randn((1, 10)), torch.tensor([-1.7e14])))
        check(
            div_softmax,
            (
                torch.tensor([[1.0, -1.0, 2.0, -2.0]]),
                torch.tensor([1e-45]),
            ),
        )

    @inductor_config.patch(fx_graph_cache=False)
    def test_scaled_amax_sub_nonfinite_matches_eager(self):
        def fn(x, scale):
            y = x * scale
            return y - torch.amax(y, dim=0, keepdim=True)

        torch._dynamo.reset()
        counters.clear()
        x = torch.tensor([[10.0], [0.0]])
        scale = torch.tensor([1e38])
        expected = fn(x, scale)
        actual, _ = run_and_get_code(torch.compile(fn), x, scale)
        self.assertTrue(torch.isnan(expected[0, 0]).item())
        self.assertTrue(torch.isnan(actual[0, 0]).item())
        self.assertEqual(actual[1, 0].item(), float("-inf"))
        self.assertGreaterEqual(counters["inductor"]["pattern_matcher_count"], 1)

    @inductor_config.patch(fx_graph_cache=False)
    def test_scaled_softmax_constant_scale_nonfinite_guard(self):
        num_where = 0

        def count_where(graph):
            nonlocal num_where
            num_where += sum(n.target is aten.where.self for n in graph.nodes)

        def check(fn, guarded, ref=None):
            nonlocal num_where
            torch._dynamo.reset()
            counters.clear()
            num_where = 0
            opts = {"joint_custom_post_pass": count_where}
            self.assertEqual(torch.compile(fn, options=opts)(x), (ref or fn)(x))
            self.assertGreaterEqual(counters["inductor"]["pattern_matcher_count"], 1)
            self.assertEqual(num_where > 0, guarded)

        def bf16_softmax(x):
            return F.softmax(x.bfloat16() * 0.125, dim=-1, dtype=torch.float32)

        def fp8_softmax(x):
            x = x.to(torch.float8_e4m3fn)
            return F.softmax(x * 0.5, dim=-1, dtype=torch.float32)

        # Eager has no float8 mul on CPU; x * 0.5 is exact after the upcast.
        def fp8_softmax_ref(x):
            x = x.to(torch.float8_e4m3fn).float()
            return F.softmax(x * 0.5, dim=-1)

        inf, nan = float("inf"), float("nan")
        x = torch.tensor(
            [
                [1.0, -2.0, 3.0],
                [inf, 1.0, -inf],
                [-inf, 1.0, 2.0],
                [-inf, -inf, -inf],
                [nan, 1.0, 2.0],
                [3e38, 0.0, -1.0],
            ]
        )
        # Scales that cannot overflow need no guard; the stable form already
        # matches eager on nonfinite inputs.
        check(lambda x: F.softmax(x * 0.125, dim=-1), False)
        check(lambda x: F.softmax(x * -0.125, dim=-1), False)
        check(lambda x: F.softmax(x / 8.0, dim=-1), False)
        check(bf16_softmax, False)
        check(lambda x: F.softmax(x * 1e38, dim=-1), True)
        check(lambda x: F.softmax(x / 1e-38, dim=-1), True)
        check(lambda x: F.softmax(x * 0.0, dim=-1), True)
        # float8 keeps the guard: it has no type promotion.
        check(fp8_softmax, True, fp8_softmax_ref)

    def test_mutation_op_matching(self):
        def check(type, func_name, args, kwargs, expect=True):
            if type not in ["call_function", "call_method"]:
                raise AssertionError
            graph = torch.fx.Graph()
            getattr(graph, type)(func_name, args, kwargs)
            res = is_mutation_op(next(iter(graph.nodes)))
            if expect:
                self.assertTrue(res)
            else:
                self.assertFalse(res)

        t = torch.randn(1)
        check("call_function", torch._C._set_grad_enabled, (False,), {})
        check("call_method", "copy_", (t, t), {})
        check("call_method", "relu_", (t,), {})
        check("call_function", torch.manual_seed, (0,), {})
        check("call_function", torch.ops.aten.set_.source_Tensor, (t, t), {})
        check(
            "call_function",
            torch.amp.autocast_mode._enter_autocast,
            (GPU_TYPE, None, True, None),
            {},
        )
        check("call_function", torch.amp.autocast_mode._exit_autocast, (None,), {})
        check(
            "call_function",
            torch.ops._c10d_functional.all_gather_into_tensor_out,
            (t, 2, "0"),
            {"out": t},
        )
        check("call_function", torch.ops.inductor.resize_storage_bytes_, (t, 0), {})
        check(
            "call_function",
            torch.ops.inductor.resize_storage_bytes_.default,
            (t, 0),
            {},
        )
        check(
            "call_function",
            torch.ops.fsdp.split_with_sizes_copy,
            (t, [64, 128, 8, 8]),
            {"dim": 1, "out": [t, t, t, t]},
        )
        check("call_function", torch.ops.fsdp.copy_, (t, t), {})
        check(
            "call_function", torch.ops.aten.__rshift__.Scalar, (t, 2), {}, expect=False
        )
        check(
            "call_function",
            torch.ops._c10d_functional.all_gather_into_tensor,
            (t, 2, "0"),
            {},
            expect=False,
        )

        @torch.library.custom_op("vllm::fused_rms_norm_quant_static", mutates_args=[])
        def fused_rms_norm_quant_static(out: torch.Tensor, input: torch.Tensor) -> None:
            pass

        check(
            "call_function",
            torch.ops.vllm.fused_rms_norm_quant_static,
            (t, t),
            {},
            expect=False,
        )

    def test_multioutput_register_replacement(self):
        @torch.library.custom_op(
            "vllm::fused_rms_norm_quant_static", mutates_args=["result", "scale"]
        )
        def fused_rms_norm_quant_static(
            result: torch.Tensor,
            input: torch.Tensor,
            weight: torch.Tensor,
            scale: torch.Tensor,
            azp: torch.Tensor,
            epsilon: float,
        ) -> None:
            print("vllm::fused_rms_norm_quant_static")
            result_rms = torch.mul(input, weight) + epsilon
            _result = torch.mul(result_rms, scale).to(torch.int8)
            scale.fill_(0.5)

        @torch.library.custom_op("vllm::rms_norm", mutates_args=["result"])
        def rms_norm(
            result: torch.Tensor,
            input: torch.Tensor,
            weight: torch.Tensor,
            epsilon: float,
        ) -> None:
            # bogus implementation doesn't matter
            _result = torch.mul(input, weight) + epsilon

        @torch.library.custom_op(
            "vllm::static_scaled_int8_quant", mutates_args=["result", "scale"]
        )
        def static_scaled_int8_quant(
            result: torch.Tensor,
            input: torch.Tensor,
            scale: torch.Tensor,
            azp: torch.Tensor | None = None,
        ) -> None:
            # bogus implementation doesn't matter
            _result = torch.mul(input, scale).to(torch.int8)
            scale.fill_(0.5)

        def rms_pattern_static(
            result: torch.Tensor,
            result_rms: torch.Tensor,
            input: torch.Tensor,
            weight: torch.Tensor,
            scale: torch.Tensor,
        ):
            at1 = auto_functionalized(
                torch.ops.vllm.rms_norm.default,
                result=result_rms,
                input=input,
                weight=weight,
                epsilon=1e-6,
            )
            at2 = auto_functionalized(
                torch.ops.vllm.static_scaled_int8_quant.default,
                result=result,
                input=at1[1],
                scale=scale,
                azp=None,
            )

            return at2[1], at2[2]

        def rms_replacement_static(
            result: torch.Tensor,
            result_rms: torch.Tensor,
            input: torch.Tensor,
            weight: torch.Tensor,
            scale: torch.Tensor,
        ):
            at = auto_functionalized(
                torch.ops.vllm.fused_rms_norm_quant_static.default,
                result=result,
                input=input,
                weight=weight,
                epsilon=1e-6,
                scale=scale,
                azp=None,
            )
            return at[1], at[2]

        def empty_bf16(*args, **kwargs):
            return torch.empty(*args, **kwargs, dtype=torch.bfloat16)

        def empty_int8(*args, **kwargs):
            return torch.empty(*args, **kwargs, dtype=torch.int8)

        my_patterns = PatternMatcherPass()
        inputs = [
            empty_int8(5, 4),
            empty_bf16(5, 4),
            empty_bf16(5, 4),
            empty_bf16(5, 1),
            torch.empty(1, 1),
        ]
        register_replacement(
            rms_pattern_static, rms_replacement_static, inputs, fwd_only, my_patterns
        )

        def custom_pass(graph: torch.fx.Graph) -> torch.fx.Graph:
            _count = my_patterns.apply(graph)
            # print(f"Count: {_count}")
            graph.eliminate_dead_code()
            # graph.print_tabular()
            return graph

        def custom_backend(
            graph: torch.fx.GraphModule, example_inputs: list[torch.Tensor]
        ) -> Callable:
            from torch._inductor import config

            current_config = config.shallow_copy_dict()
            from torch._inductor.compile_fx import compile_fx

            current_config["post_grad_custom_post_pass"] = custom_pass
            return compile_fx(graph, example_inputs, config_patches=current_config)

        @torch.compile(backend=custom_backend)
        def my_func_static(x, w, epsilon):
            quant_result = torch.empty_like(x, dtype=torch.int8)
            result_rms = torch.empty_like(x, dtype=torch.bfloat16)
            scale = torch.ones((1, 1))

            x = x.to(torch.bfloat16)
            w = w.to(torch.bfloat16)

            quant_result, scale = rms_pattern_static(
                result=quant_result,
                result_rms=result_rms,
                input=x,
                weight=w,
                scale=scale,
            )

            return quant_result, scale

        inputs = [torch.empty((5, 4)), torch.empty((5, 1)), 1e-6]
        # print(my_func_static(*inputs))
        test, (code,) = run_and_get_code(my_func_static, *inputs)
        self.assertTrue("static_scaled_int8_quant" not in code)

    @parametrize("symint_layout", ["none", "flat", "nested"])
    def test_nested_replacement_args_do_not_percolate_tags(self, symint_layout):
        class DummyMatch:
            def __init__(self, outputs):
                self.nodes = outputs
                self._outputs = outputs

            def output_nodes(self):
                return self._outputs

            def erase_nodes(self):
                pass

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        sin = graph.call_function(torch.ops.aten.sin.default, (x,))
        old = graph.call_function(torch.ops.aten.add.Tensor, (sin, y))
        graph.output(old)
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)

        def replacement(args, *shape):
            a, b = args
            return torch.mul(a, b)

        replacement_gm = torch.fx.symbolic_trace(replacement)

        old.meta["recompute"] = torch.utils.checkpoint.CheckpointPolicy.PREFER_RECOMPUTE
        old.meta["ac_graph_id"] = 1

        args = [(sin, y)]
        if symint_layout != "none":
            symint = ShapeEnv().create_unbacked_symint()
            args.append(symint if symint_layout == "flat" else (symint,))

        ReplacementPatternEntry.replace_with_graph(
            DummyMatch([old]),
            gm.graph,
            replacement_gm,
            args=args,
        )

        self.assertFalse(
            "recompute" in sin.meta,
            "recompute tag should not percolate past nested replacement inputs",
        )
        self.assertFalse(
            "ac_graph_id" in sin.meta,
            "ac_graph_id should not percolate past nested replacement inputs",
        )
        graph_str = str(gm.graph)
        self.assertIn("torch.mul", graph_str)
        self.assertIn("operator.getitem", graph_str)
        gm.graph.lint()
        for node in gm.graph.nodes:
            if node.op == "call_function" and node is not sin:
                self.assertEqual(node.meta["recompute"], old.meta["recompute"])
                self.assertEqual(node.meta["ac_graph_id"], old.meta["ac_graph_id"])

    def test_fwd_only_generate_original_aten_meta(self):
        def f(x):
            return torch.ops.aten.sigmoid(x)

        sample_input = torch.randn(3, 5, device=GPU_TYPE)
        gm_with_meta = fwd_only(f, args=[sample_input])
        sigmoid_nodes = gm_with_meta.graph.find_nodes(
            op="call_function", target=torch.ops.aten.sigmoid.default
        )
        self.assertEqual(len(sigmoid_nodes), 1)
        self.assertTrue("original_aten" in sigmoid_nodes[0].meta)

    def test_fwd_only_uses_get_decomp_fn(self):
        """fwd_only traces the pattern graph using the table from get_decomp_fn."""

        def fn(x):
            return F.gelu(x)

        x = torch.randn(4, 4, device=GPU_TYPE)

        # Default: gelu decomposes into erf/mul/add primitives.
        gm = fwd_only(fn, args=[x])
        targets = {n.target for n in gm.graph.nodes if n.op == "call_function"}
        self.assertNotIn(aten.gelu.default, targets)
        self.assertIn(aten.erf.default, targets)

        # Empty decomp table: gelu stays intact as aten.gelu.default.
        gm_nodec = fwd_only(fn, args=[x], get_decomp_fn=dict)
        targets_nodec = {
            n.target for n in gm_nodec.graph.nodes if n.op == "call_function"
        }
        self.assertIn(aten.gelu.default, targets_nodec)
        self.assertNotIn(aten.erf.default, targets_nodec)

    def test_register_replacement_get_decomp_fn(self):
        """A pattern registered with get_decomp_fn matches graphs traced with
        the same decomposition table, and does not match graphs traced with a
        different one."""

        def gelu_pattern(x):
            return F.gelu(x)

        def gelu_double(x):
            return F.gelu(x) * 2.0

        x = torch.randn(4, 4, device=GPU_TYPE)

        # Pattern traced without decompositions: stored as aten.gelu.default.
        my_patterns = PatternMatcherPass()
        register_replacement(
            gelu_pattern,
            gelu_double,
            [x],
            fwd_only,
            my_patterns,
            get_decomp_fn=dict,
        )

        # Graph where gelu is also not decomposed: pattern should match once.
        gm_nodec = make_fx(gelu_pattern, {})(x)
        self.assertEqual(my_patterns.apply(gm_nodec.graph), 1)

        # Graph where gelu is decomposed (default decomps): no match.
        gm_decomposed = fwd_only(gelu_pattern, args=[x])
        self.assertEqual(my_patterns.apply(gm_decomposed.graph), 0)

    @inductor_config.patch(is_predispatch=True)
    def test_remove_noop_pass_with_remove_passes(self):
        def fn_with_noop(x):
            batch_size, dim = x.shape
            y = x.view(batch_size, dim)
            return y + 1

        def count_view_ops(graph_module):
            count = 0
            for node in graph_module.graph.nodes:
                if node.op == "call_function" and node.target in [
                    torch.ops.aten.view.default,
                    torch.ops.aten.reshape.default,
                ]:
                    count += 1
            return count

        device = GPU_TYPE if HAS_GPU else "cpu"
        input_tensor = torch.randn(8, 16, device=device)

        with inductor_config.patch(remove_pre_grad_passes=None):
            compiled_fn_default = torch.compile(fn_with_noop, fullgraph=True)
            result_default = compiled_fn_default(input_tensor)

        with inductor_config.patch(remove_pre_grad_passes="remove_noop"):
            compiled_fn_skip_noop = torch.compile(fn_with_noop, fullgraph=True)
            result_skip_noop = compiled_fn_skip_noop(input_tensor)

        expected = fn_with_noop(input_tensor)
        torch.testing.assert_close(result_default, expected)
        torch.testing.assert_close(result_skip_noop, expected)

        from torch._inductor.fx_passes.pre_grad import pre_grad_passes
        from torch.fx.experimental.proxy_tensor import make_fx

        with inductor_config.patch(
            is_predispatch=True, pattern_matcher=True, remove_pre_grad_passes=None
        ):
            gm_default = make_fx(fn_with_noop)(input_tensor)
            gm_default_processed = pre_grad_passes(
                gm_default, [input_tensor], add_passes=None, remove_passes=None
            )
            view_count_default = count_view_ops(gm_default_processed)

        with inductor_config.patch(
            is_predispatch=True,
            pattern_matcher=True,
            remove_pre_grad_passes="remove_noop",
        ):
            gm_skip_noop = make_fx(fn_with_noop)(input_tensor)
            gm_skip_noop_processed = pre_grad_passes(
                gm_skip_noop,
                [input_tensor],
                add_passes=None,
                remove_passes="remove_noop",
            )
            view_count_skip_noop = count_view_ops(gm_skip_noop_processed)

        self.assertGreaterEqual(
            view_count_skip_noop,
            view_count_default,
            lambda msg: (
                f"{msg}\nExpected view count with remove_noop disabled ({view_count_skip_noop}) "
                f"to be >= view count with remove_noop enabled ({view_count_default})"
            ),
        )

    def test_bound_method_pattern_matcher(self):
        class ReluSumPattern:
            def __init__(self, e: float):
                self.e = e

            def pattern(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
                return x.pow(self.e) + y.pow(self.e) + z.pow(self.e)

            def replacement(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
                return (x + y + z).pow(self.e)

            def inputs(self):
                return [
                    torch.empty(5, 5),  # x
                    torch.empty(5, 5),  # y
                    torch.empty(5, 5),  # z
                ]

            def register(self, pm: PatternMatcherPass):
                register_replacement(
                    self.pattern, self.replacement, self.inputs(), fwd_only, pm
                )

        my_patterns = PatternMatcherPass()
        ReluSumPattern(4).register(my_patterns)

        count = 0

        def custom_pass(graph: torch.fx.Graph) -> torch.fx.Graph:
            nonlocal count
            count = my_patterns.apply(graph)
            graph.eliminate_dead_code()
            return graph

        def custom_backend(graph: torch.fx.GraphModule, example_inputs):
            from torch._inductor import config

            current_config = config.shallow_copy_dict()
            from torch._inductor.compile_fx import compile_fx

            current_config["post_grad_custom_post_pass"] = custom_pass
            current_config["enable_auto_functionalized_v2"] = False
            return compile_fx(graph, example_inputs, config_patches=current_config)

        @torch.compile(fullgraph=True, backend=custom_backend)
        def fn(x):
            y = x.relu()
            z = y.tanh()
            z2 = x.pow(2) + y.pow(2) + z.pow(2)
            z3 = x.pow(3) + y.pow(3) + z2.pow(3)
            z4 = x.pow(4) + y.pow(4) + z3.pow(4)
            return z4 + 5

        def fn_replaced(x):
            y = x.relu()
            z = y.tanh()
            z2 = x.pow(2) + y.pow(2) + z.pow(2)
            z3 = x.pow(3) + y.pow(3) + z2.pow(3)
            z4 = (x + y + z3).pow(4)
            return z4 + 5

        x = [torch.ones((5, 4))]
        fn_result = fn(*x)
        fn_replaced_result = fn_replaced(*x)
        self.assertEqual(count, 1)
        self.assertEqual(fn_result, fn_replaced_result)

    def test_empty_like_pattern_matching(self):
        def pattern(x):
            y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            z = y * 2
            return x + z

        def replacement(x):
            return x * 3

        my_patterns = PatternMatcherPass()
        inputs = [torch.randn(4, 4, device=GPU_TYPE)]
        register_replacement(pattern, replacement, inputs, fwd_only, my_patterns)

        count = 0

        def custom_pass(graph: torch.fx.Graph):
            nonlocal count
            count = my_patterns.apply(graph)
            return count

        def replacement(x):
            return x * 3

        my_patterns = PatternMatcherPass()
        inputs = [torch.randn(4, 4, device=GPU_TYPE)]
        register_replacement(pattern, replacement, inputs, fwd_only, my_patterns)

        def fn(x):
            y = torch.empty_like(x)
            z = y * 2
            return x + z

        x = torch.randn(4, 4, device=GPU_TYPE)

        compiled_fn = torch.compile(
            fn, fullgraph=True, options={"post_grad_custom_post_pass": custom_pass}
        )

        result = compiled_fn(x)
        self.assertEqual(result, x * 3)
        self.assertEqual(count, 1)

    def test_get_attr_tensor_constant_pattern_matching(self):
        def pattern(x):
            y = x + 1
            fill = torch.tensor(torch.finfo(y.dtype).min)
            return torch.maximum(y, fill)

        def different_constant(x):
            y = x + 1
            fill = torch.tensor(0.0)
            return torch.maximum(y, fill)

        x = torch.randn(4, 4)
        generated_pattern = gen_pattern(pattern, [x], fwd_only)

        gm = fwd_only(pattern, [x])
        maximum = next(
            n for n in gm.graph.nodes if n.target == torch.ops.aten.maximum.default
        )
        self.assertTrue(generated_pattern.match(maximum))

        other_gm = fwd_only(different_constant, [x])
        other_maximum = next(
            n
            for n in other_gm.graph.nodes
            if n.target == torch.ops.aten.maximum.default
        )
        self.assertFalse(generated_pattern.match(other_maximum))

    def test_pretty_print_get_attr_tensor_constant_under_fake_mode(self):
        def pattern(x):
            y = x + 1
            fill = torch.tensor(torch.finfo(y.dtype).min)
            return torch.maximum(y, fill)

        x = torch.randn(2, 2)
        with torch._guards.tracing(None), torch._subclasses.FakeTensorMode() as mode:
            fx = mode.from_tensor(x)
            generated_pattern, _ = gen_pattern_and_search_gm(pattern, [fx], fwd_only)
            pattern_str = PatternPrettyPrinter.run(generated_pattern)

        self.assertIn("GetAttr(torch.tensor(", pattern_str)
        self.assertIn("dtype=torch.float32", pattern_str)

    def test_pretty_print_get_attr_nonfinite_tensor_constant_executes(self):
        get_attr_pattern = GetAttr(
            torch.tensor([float("inf"), -float("inf"), float("nan")])
        )
        pattern_str = PatternPrettyPrinter.run(get_attr_pattern)
        namespace = {"GetAttr": GetAttr, "torch": torch}

        exec(pattern_str, namespace)

        self.assertIsInstance(namespace["output"], GetAttr)
        self.assertTrue(get_attr_pattern.pattern_eq(namespace["output"]))
        self.assertIn("float('inf')", pattern_str)
        self.assertIn("float('nan')", pattern_str)

        complex_get_attr_pattern = GetAttr(
            torch.tensor([complex(float("nan"), 1.0), complex(2.0, float("inf"))])
        )
        complex_pattern_str = PatternPrettyPrinter.run(complex_get_attr_pattern)
        namespace = {"GetAttr": GetAttr, "torch": torch}

        exec(complex_pattern_str, namespace)

        self.assertIsInstance(namespace["output"], GetAttr)
        self.assertTrue(complex_get_attr_pattern.pattern_eq(namespace["output"]))
        self.assertIn("complex(float('nan'), 1.0)", complex_pattern_str)
        self.assertIn("complex(2.0, float('inf'))", complex_pattern_str)

    def test_pretty_print_get_attr_tensor_constant_requires_contiguous(self):
        get_attr_pattern = GetAttr(torch.arange(6)[1:5:2])

        with self.assertRaisesRegex(
            NotImplementedError, "non-contiguous get_attr tensor"
        ):
            PatternPrettyPrinter.run(get_attr_pattern)

    def test_get_attr_nonfinite_tensor_constant_pattern_matching(self):
        def make_attr_node(value):
            graph = torch.fx.Graph()
            attr = graph.get_attr("constant")
            graph.output(attr)
            mod = torch.nn.Module()
            mod.constant = value
            gm = torch.fx.GraphModule(mod, graph)
            return next(n for n in gm.graph.nodes if n.op == "get_attr")

        expected = torch.tensor([float("inf"), -float("inf"), float("nan")])

        self.assertTrue(GetAttr(expected).match(make_attr_node(expected.clone())))
        self.assertFalse(
            GetAttr(expected).match(
                make_attr_node(torch.tensor([float("inf"), -float("inf"), 0.0]))
            )
        )

        complex_expected = torch.tensor([complex(float("nan"), 1.0)])
        self.assertTrue(
            GetAttr(complex_expected).match(make_attr_node(complex_expected.clone()))
        )
        self.assertFalse(
            GetAttr(complex_expected).match(
                make_attr_node(torch.tensor([complex(float("nan"), 2.0)]))
            )
        )

    def test_get_attr_tensor_constant_metadata_must_match(self):
        def make_attr_node(value):
            graph = torch.fx.Graph()
            attr = graph.get_attr("constant")
            graph.output(attr)
            mod = torch.nn.Module()
            mod.constant = value
            gm = torch.fx.GraphModule(mod, graph)
            return next(n for n in gm.graph.nodes if n.op == "get_attr")

        expected = torch.arange(6)[1:5:2]
        same_metadata = torch.as_strided(torch.tensor([0, 1, 0, 3]), (2,), (2,), 1)
        same_values_contiguous = expected.clone()
        same_values_different_offset = torch.as_strided(
            torch.tensor([1, 0, 3]), (2,), (2,), 0
        )
        same_values_requires_grad = torch.tensor([1.0, 3.0], requires_grad=True)

        self.assertTrue(GetAttr(expected).match(make_attr_node(same_metadata)))
        self.assertFalse(
            GetAttr(expected).match(make_attr_node(same_values_contiguous))
        )
        self.assertFalse(
            GetAttr(expected).match(make_attr_node(same_values_different_offset))
        )
        self.assertFalse(
            GetAttr(expected.float()).match(make_attr_node(same_values_requires_grad))
        )

    def test_get_attr_fake_tensor_constant_requires_value(self):
        def make_attr_node(value):
            graph = torch.fx.Graph()
            attr = graph.get_attr("constant")
            graph.output(attr)
            mod = torch.nn.Module()
            mod.constant = value
            gm = torch.fx.GraphModule(mod, graph)
            return next(n for n in gm.graph.nodes if n.op == "get_attr")

        expected = torch.tensor([1.0, 2.0])
        unknown_source = torch.empty_like(expected)
        with torch._subclasses.FakeTensorMode() as mode:
            unknown_fake = mode.from_tensor(unknown_source)
            known_fake = mode.fake_tensor_converter.from_real_tensor(
                mode, expected, make_constant=True
            )

        self.assertFalse(GetAttr(expected).match(make_attr_node(unknown_fake)))
        self.assertTrue(GetAttr(known_fake).match(make_attr_node(expected)))

    def test_register_replacement_with_get_attr_tensor_constant(self):
        def pattern(x):
            y = x + 1
            fill = torch.tensor(torch.finfo(y.dtype).min)
            return torch.maximum(y, fill)

        def replacement(x):
            return x + 2

        def fn(x):
            y = x + 1
            fill = torch.tensor(torch.finfo(y.dtype).min)
            return torch.maximum(y, fill)

        my_patterns = PatternMatcherPass()
        x = torch.randn(4, 4)
        register_replacement(pattern, replacement, [x], fwd_only, my_patterns)

        gm = fwd_only(fn, [x])
        self.assertEqual(my_patterns.apply(gm), 1)
        gm.graph.eliminate_dead_code()
        gm.recompile()

        self.assertEqual(gm(x), replacement(x))
        self.assertFalse(any(n.op == "get_attr" for n in gm.graph.nodes))

    def test_register_replacement_single_tensor_input(self):
        def pattern(x):
            return x + 1

        def replacement(x):
            return x - 1

        my_patterns = PatternMatcherPass()

        # Single tensor should fail fast instead of reaching tracing logic.
        example_input = torch.randn(4, 4, device=GPU_TYPE, requires_grad=True)
        with self.assertRaisesRegex(
            TypeError,
            f"example_inputs must be a list or tuple, got {type(example_input)}",
        ):
            register_replacement(
                pattern, replacement, example_input, fwd_only, my_patterns
            )

    def _inject_test_metadata(self, graph):
        """Inject identifiable metadata on all call_function nodes for testing."""
        for node in graph.nodes:
            if node.op == "call_function":
                node.meta["stack_trace"] = f"trace_for_{node.name}"
                node.meta["nn_module_stack"] = {"test": ("m", "M")}
                node.meta["_numeric_debug_handle"] = 42
                node.meta["custom"] = {"test_key": "test_value"}

    def test_replace_random_pass_preserves_stack_trace_on_rng_prims(self):
        def fn(x):
            return x + torch.randn(x.shape, device=x.device)

        gm = make_fx(fn, tracing_mode="fake")(torch.randn(4))

        fake_inputs = [
            node.meta.get("val") for node in gm.graph.nodes if node.op == "placeholder"
        ]
        fake_mode = detect_fake_mode(fake_inputs)
        self.assertIsNotNone(fake_mode)

        stack_trace = '  File "test_replace_random.py", line 1, in fn\n'
        source_fn_stack = [("randn", torch.randn)]

        randn_node = next(
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.randn.default
        )
        randn_node.meta["stack_trace"] = stack_trace
        randn_node.meta["source_fn_stack"] = source_fn_stack

        with V.set_fake_mode(fake_mode):
            replace_random_passes(gm)
        gm.graph.lint()

        for target in (
            torch.ops.prims.inductor_seeds.default,
            torch.ops.prims.inductor_lookup_seed.default,
            torch.ops.prims.inductor_random.default,
        ):
            node = next(node for node in gm.graph.nodes if node.target == target)
            self.assertEqual(
                node.meta.get("stack_trace"),
                stack_trace,
                msg=lambda msg: f"{msg}\n{target}: {node.meta}",
            )
            self.assertEqual(
                node.meta.get("source_fn_stack"),
                source_fn_stack,
                msg=lambda msg: f"{msg}\n{target}: {node.meta}",
            )

        expected_metadata = {
            torch.ops.prims.inductor_seeds.default: (torch.Size([1]), torch.int64),
            torch.ops.prims.inductor_lookup_seed.default: (torch.Size([]), torch.int64),
            torch.ops.prims.inductor_random.default: (torch.Size([4]), torch.float32),
        }
        for target, (shape, dtype) in expected_metadata.items():
            node = next(node for node in gm.graph.nodes if node.target == target)
            self.assertEqual(
                node.meta["val"].shape,
                shape,
                msg=lambda msg: f"{msg}\n{target}: {node.meta}",
            )
            self.assertEqual(
                node.meta["val"].dtype,
                dtype,
                msg=lambda msg: f"{msg}\n{target}: {node.meta}",
            )
            self.assertEqual(
                node.meta["tensor_meta"].shape,
                shape,
                msg=lambda msg: f"{msg}\n{target}: {node.meta}",
            )
            self.assertEqual(
                node.meta["tensor_meta"].dtype,
                dtype,
                msg=lambda msg: f"{msg}\n{target}: {node.meta}",
            )

    def test_meta_matches_specializes_backed_not_unbacked(self):
        def meta_matches(shape_env, actual, expected):
            with FakeTensorMode(shape_env=shape_env):
                val = torch.empty(actual, 8)
            node = torch.fx.Graph().placeholder("x")
            node.meta["val"] = val
            pattern = CallFunction(torch.ops.aten.mm.default, Arg(), Arg())
            pattern.expected_meta = ((expected, 8), val.dtype, val.device)
            num_guards = len(shape_env.guards)
            matched = pattern._meta_matches(node)
            return matched, shape_env.guards[num_guards:]

        def backed(shape_env, hint, name):
            return shape_env.create_unspecified_symint_and_symbol(
                hint, ConstantSource(name), DimDynamic.DYNAMIC
            )

        # backed, equal at the hint: matches by guarding s0 == s1 + 1
        shape_env = ShapeEnv()
        s0, s1 = backed(shape_env, 5, "s0"), backed(shape_env, 4, "s1")
        matched, guards = meta_matches(shape_env, s0, s1 + 1)
        self.assertTrue(matched)
        self.assertEqual(len(guards), 1)

        # backed, not equal at the hint: rejected
        shape_env = ShapeEnv()
        s0, s1 = backed(shape_env, 5, "s0"), backed(shape_env, 5, "s1")
        matched, _ = meta_matches(shape_env, s0, s1 + 1)
        self.assertFalse(matched)

        # unbacked: rejected without installing a guard
        shape_env = ShapeEnv()
        u0, u1 = shape_env.create_unbacked_symint(), shape_env.create_unbacked_symint()
        matched, guards = meta_matches(shape_env, u0, u1 + 1)
        self.assertFalse(matched)
        self.assertEqual(guards, [])

    def test_metadata_propagation_register_replacement(self):
        """Verify metadata from matched nodes transfers to replacement nodes."""

        def pattern(x, y):
            return x + y

        def replacement(x, y):
            return x * y

        my_patterns = PatternMatcherPass()
        inputs = [
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
        ]
        register_replacement(pattern, replacement, inputs, fwd_only, my_patterns)

        def custom_pass(graph: torch.fx.Graph):
            self._inject_test_metadata(graph)
            # _transfer_meta runs inside replace_with_graph for
            # each old->new pair to propagate metadata fields
            my_patterns.apply(graph)

        def fn(x, y):
            return x + y

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)

        compiled_fn = torch.compile(
            fn, options={"post_grad_custom_post_pass": custom_pass}
        )
        compiled_fn(x, y)

    def test_metadata_propagation_register_replacement_multinode(self):
        """Verify metadata propagation for multi-node patterns."""

        def pattern(x, y):
            tmp = x + y
            return tmp * 2

        def replacement(x, y):
            return (x + y) * 3

        my_patterns = PatternMatcherPass()
        inputs = [
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
        ]
        register_replacement(pattern, replacement, inputs, fwd_only, my_patterns)

        def custom_pass(graph: torch.fx.Graph):
            self._inject_test_metadata(graph)
            my_patterns.apply(graph)

        def fn(x, y):
            tmp = x + y
            return tmp * 2

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)

        compiled_fn = torch.compile(
            fn, options={"post_grad_custom_post_pass": custom_pass}
        )
        compiled_fn(x, y)

    def test_metadata_propagation_graph_pattern_replace_by_example(self):
        """Verify metadata propagation for replace_by_example (single-node match)."""

        test_pass = PatternMatcherPass()

        @register_graph_pattern(
            CallFunction(aten.add.Tensor, KeywordArg("x"), KeywordArg("y")),
            pass_dict=test_pass,
        )
        def add_to_mul(match: Match, x, y):
            def repl(a, b):
                return a * b

            with V.fake_mode:
                match.replace_by_example(repl, [x, y])

        def custom_pass(graph: torch.fx.Graph):
            self._inject_test_metadata(graph)
            test_pass.apply(graph)

        def fn(x, y):
            return x + y

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)

        compiled_fn = torch.compile(
            fn, options={"post_grad_custom_post_pass": custom_pass}
        )
        compiled_fn(x, y)

    def test_replace_by_example_returns_inserted_nodes(self):
        test_pass = PatternMatcherPass()
        replacement_targets = []

        @register_graph_pattern(
            CallFunction(aten.add.Tensor, KeywordArg("x"), KeywordArg("y")),
            pass_dict=test_pass,
        )
        def add_to_mul_add(match: Match, x, y):
            def repl(a, b):
                prod = a * b
                return prod + b

            with V.fake_mode:
                replacement_nodes = match.replace_by_example(repl, [x, y])

            replacement_targets.extend(
                node.target for node in replacement_nodes if node.op == "call_function"
            )

        def custom_pass(graph: torch.fx.Graph):
            test_pass.apply(graph)

        def fn(x, y):
            return x + y

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)

        compiled_fn = torch.compile(
            fn, options={"post_grad_custom_post_pass": custom_pass}
        )
        self.assertEqual(compiled_fn(x, y), x * y + y)
        self.assertEqual(replacement_targets, [aten.mul.Tensor, aten.add.Tensor])

    def test_metadata_propagation_replace_by_example_multinode(self):
        """Verify metadata propagation for replace_by_example with a multi-node
        match.  The output node should inherit metadata from the matched output
        node via replace_with_graph's replace() inner function."""

        test_pass = PatternMatcherPass()

        @register_graph_pattern(
            CallFunction(
                aten.mul.Tensor,
                CallFunction(aten.add.Tensor, KeywordArg("x"), KeywordArg("y")),
                KeywordArg("z"),
            ),
            pass_dict=test_pass,
        )
        def add_mul_to_sub(match: Match, x, y, z):
            def repl(a, b, c):
                return (a - b) * c

            with V.fake_mode:
                match.replace_by_example(repl, [x, y, z])

        def custom_pass(graph: torch.fx.Graph):
            self._inject_test_metadata(graph)
            test_pass.apply(graph)

        def fn(x, y, z):
            return (x + y) * z

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)
        z = torch.randn(4, 4, device=GPU_TYPE)

        compiled_fn = torch.compile(
            fn, options={"post_grad_custom_post_pass": custom_pass}
        )
        compiled_fn(x, y, z)

    def test_metadata_propagation_lowering_pattern(self):
        """Verify metadata propagation for LoweringPatternEntry.apply.

        LoweringPatternEntry uses _transfer_meta to copy _COPY_META_FIELDS
        and stack_trace from the matched node to the replacement.
        """
        from torch._inductor.pattern_matcher import _transfer_meta

        test_pass = PatternMatcherPass()

        counter = 0

        @register_graph_pattern(
            CallFunction(aten.add.Tensor, KeywordArg("x"), KeywordArg("y")),
            pass_dict=test_pass,
        )
        def manual_lowering(match: Match, x, y):
            nonlocal counter
            # Manually exercise the LoweringPatternEntry code path:
            # create a replacement node, propagate meta, and replace
            node = match.output_node()
            graph = match.graph
            with graph.inserting_before(node):
                replacement = graph.call_function(aten.mul.Tensor, (x, y))
                _transfer_meta(replacement.meta, node)
                node.replace_all_uses_with(replacement)
            match.erase_nodes()
            counter += 1

        def custom_pass(graph: torch.fx.Graph):
            self._inject_test_metadata(graph)
            test_pass.apply(graph)

        def fn(x, y):
            return x + y

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)

        compiled_fn = torch.compile(
            fn, options={"post_grad_custom_post_pass": custom_pass}
        )
        compiled_fn(x, y)
        self.assertEqual(counter, 1)


@inductor_config.patch(fx_graph_cache=False)
class TestPatternMatcherLogging(LoggingTestCase):
    device_type = GPU_TYPE

    @make_logging_test()
    def test_pattern_match_debug_output(self, records):
        def pattern(x, y):
            return x + y

        def replacement(x, y):
            return x * y

        my_patterns = PatternMatcherPass()
        inputs = [
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
        ]
        register_replacement(pattern, replacement, inputs, fwd_only, my_patterns)

        def custom_pass(graph: torch.fx.Graph):
            return my_patterns.apply(graph)

        def fn(x, y):
            return x + y

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)

        with unittest.mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_PATTERN_MATCH_DEBUG": "add"}
        ):
            compiled_fn = torch.compile(
                fn, options={"post_grad_custom_post_pass": custom_pass}
            )
            result = compiled_fn(x, y)
            self.assertEqual(result, x * y)

        specific_record = self.getRecord(records, "Specific pattern match")
        self.assertIn(
            "Match(..., [], {'x': arg0_1, 'y': arg1_1})", specific_record.getMessage()
        )
        self.assertIn("add(arg0_1, arg1_1)", specific_record.getMessage())

    @make_logging_test()
    def test_failed_match_constant_args_format_string(self, records):
        def pattern(x):
            return x + 1

        def replacement(x):
            return x * 2

        my_patterns = PatternMatcherPass()
        inputs = [
            torch.randn(4, 4, device=GPU_TYPE),
        ]
        register_replacement(pattern, replacement, inputs, fwd_only, my_patterns)

        def custom_pass(graph: torch.fx.Graph):
            return my_patterns.apply(graph)

        def fn(x):
            return x + 2

        x = torch.randn(4, 4, device=GPU_TYPE)

        with unittest.mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_PATTERN_MATCH_DEBUG": "add"}
        ):
            compiled_fn = torch.compile(
                fn, options={"post_grad_custom_post_pass": custom_pass}
            )
            result = compiled_fn(x)
            self.assertEqual(result, x + 2)

        specific_record = self.getRecord(records, "Specific pattern match")
        self.assertIn(
            "add(arg0_1, 2) constant_args: add 2!=1 CallFunction(aten.add.Tensor, KeywordArg('x'), 1, _users=0)",
            specific_record.getMessage(),
        )

    @make_logging_test()
    def test_pattern_match_debug_multiple_nodes(self, records):
        def pattern_add(x, y):
            return x + y

        def replacement_add(x, y):
            return x * y

        def pattern_sub(x, y):
            return x - y

        def replacement_sub(x, y):
            return x * y

        my_patterns = PatternMatcherPass()
        inputs = [
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
        ]
        register_replacement(
            pattern_add, replacement_add, inputs, fwd_only, my_patterns
        )
        register_replacement(
            pattern_sub, replacement_sub, inputs, fwd_only, my_patterns
        )

        def custom_pass(graph: torch.fx.Graph):
            return my_patterns.apply(graph)

        def fn(x, y):
            return (x + y) + (x - y)

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)

        # Debug both "add" and "sub" nodes
        with unittest.mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_PATTERN_MATCH_DEBUG": "add,sub"}
        ):
            compiled_fn = torch.compile(
                fn, options={"post_grad_custom_post_pass": custom_pass}
            )
            _ = compiled_fn(x, y)

        self.assertTrue(self.hasRecord(records, "Specific pattern match: add"))
        self.assertTrue(self.hasRecord(records, "Specific pattern match: sub"))

    @make_logging_test()
    def test_pattern_match_debug_all_nodes(self, records):
        def pattern_add(x, y):
            return x + y

        def replacement_add(x, y):
            return x * y

        def pattern_sub(x, y):
            return x - y

        def replacement_sub(x, y):
            return x * y

        my_patterns = PatternMatcherPass()
        inputs = [
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
        ]
        register_replacement(
            pattern_add, replacement_add, inputs, fwd_only, my_patterns
        )
        register_replacement(
            pattern_sub, replacement_sub, inputs, fwd_only, my_patterns
        )

        def custom_pass(graph: torch.fx.Graph):
            return my_patterns.apply(graph)

        def fn(x, y):
            return (x + y) + (x - y)

        x = torch.randn(4, 4, device=GPU_TYPE)
        y = torch.randn(4, 4, device=GPU_TYPE)

        with unittest.mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_PATTERN_MATCH_DEBUG": "all"}
        ):
            compiled_fn = torch.compile(
                fn, options={"post_grad_custom_post_pass": custom_pass}
            )
            _ = compiled_fn(x, y)
        self.assertTrue(self.hasRecord(records, "Specific pattern match: add"))
        self.assertTrue(self.hasRecord(records, "Specific pattern match: sub"))

    def test_gumbel_max_trick(self):
        counters.clear()

        @torch.compile
        def sample(logits, temperature):
            logits = logits / max(temperature, 1e-5)
            probs = torch.nn.functional.softmax(logits, dim=-1)
            q = torch.empty_like(logits).exponential_(1)
            return torch.argmax(probs / q, dim=-1, keepdim=True).to(dtype=torch.int)

        N = 10
        temperature = 0.8
        row = (
            torch.arange(1, N + 1, dtype=torch.float, device=GPU_TYPE).log()
            * temperature
        )
        expected_distribution = []
        tot_val = N * (N + 1) / 2
        for i in range(1, N + 1):
            expected_distribution.append(float(i) / tot_val)

        # Item 0 expect to appear M / (1 + 2 +...+ N) times. Make M large enough
        # so the test is less flaky.
        # If this is still flaky, either recduce N or increase M
        M = 1000000
        logits = row[None, :].repeat(M, 1)
        output = sample(logits, temperature=temperature)
        stat = (torch.bincount(output.flatten()) / M).tolist()

        for expected, actual in zip(expected_distribution, stat):
            tol = 0.1
            ratio = actual / expected

            self.assertTrue(
                abs(ratio - 1) < tol, lambda msg: f"{msg}\n{expected} v.s. {actual}"
            )

        self.assertTrue(counters["inductor"]["apply_gumbel_max_trick"] == 1)

    def test_per_pattern_counter(self):
        """Test that per-pattern counters track individual pattern matches"""
        with unittest.mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_PATTERN_MATCH_DEBUG": "1"}
        ):
            counters.clear()

            def fn(x, y):
                return torch.bmm(x, y)

            x = torch.randn(4, 10, 10, device=GPU_TYPE)
            y = torch.randn(4, 10, 10, device=GPU_TYPE)

            compiled = torch.compile(fn)
            compiled(x, y)

            counter_key = "inductor_pattern_matcher_per_pattern"
            per_pattern = counters.get(counter_key, None)

            self.assertIsInstance(per_pattern, dict)
            self.assertGreater(len(per_pattern), 0)
            self.assertIn("CallFunction_aten.bmm.default", per_pattern)
            self.assertEqual(per_pattern["CallFunction_aten.bmm.default"], 1)

    def test_per_pattern_counter_accumulation(self):
        """Test that per-pattern counters accumulate across compilations"""
        with unittest.mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_PATTERN_MATCH_DEBUG": "1"}
        ):
            counter_key = "inductor_pattern_matcher_per_pattern"

            counters.clear()

            x = torch.randn(2, 10, 10, device=GPU_TYPE)
            y = torch.randn(2, 10, 10, device=GPU_TYPE)

            def fn1(a, b):
                return torch.bmm(a, b)

            compiled1 = torch.compile(fn1)
            compiled1(x, y)
            count1 = sum(counters.get(counter_key, {}).values())

            # Compile second function without clearing counters
            def fn2(a, b):
                return torch.bmm(a, b) * 2

            compiled2 = torch.compile(fn2)
            compiled2(x, y)
            accumulated_count = sum(counters.get(counter_key, {}).values())

            # Verify accumulation
            counters.clear()
            torch._dynamo.reset()
            compiled2 = torch.compile(fn2)
            compiled2(x, y)
            count2 = sum(counters.get(counter_key, {}).values())

            self.assertEqual(accumulated_count, count1 + count2)

    def test_list_tensor_pattern_replacement(self):
        with torch.library._scoped_library("_test_pm_list", "FRAGMENT") as lib:
            lib.define("list_op(Tensor[] xs) -> Tensor[]")
            lib.impl(
                "list_op",
                lambda xs: [x + 1 for x in xs],
                "CompositeExplicitAutograd",
            )

            @torch.library.register_fake("_test_pm_list::list_op", lib=lib)
            def list_op_fake(xs):
                return xs

            def src_pattern(xs: list[torch.Tensor]):
                return torch.ops._test_pm_list.list_op.default(xs)

            def target_pattern(xs: list[torch.Tensor]):
                return xs

            class Backend:
                def __init__(self, example_inputs) -> None:
                    self.pm = PatternMatcherPass()
                    self.count = 0
                    self.graph = None
                    register_replacement(
                        src_pattern,
                        target_pattern,
                        [example_inputs],
                        fwd_only,
                        self.pm,
                    )

                def __call__(self, gm, example_inputs):
                    self.count = self.pm.apply(gm.graph)
                    gm.graph.lint()
                    gm.recompile()
                    self.graph = gm.graph
                    return gm.forward

            def run_case(length):
                torch._dynamo.reset()
                backend = Backend([torch.empty(4, 5) for _ in range(length)])

                def fn(xs):
                    return torch.ops._test_pm_list.list_op.default(xs)

                xs = [torch.randn(4, 5) for _ in range(length)]
                result = torch.compile(fn, backend=backend)(xs)

                self.assertEqual(backend.count, 1)
                self.assertEqual(len(result), length)
                for actual, expected in zip(result, xs):
                    self.assertEqual(actual, expected)

                if backend.graph is None:
                    self.fail("Expected the custom backend to record a graph")
                op_targets = [
                    n.target for n in backend.graph.nodes if n.op == "call_function"
                ]
                self.assertNotIn(torch.ops._test_pm_list.list_op.default, op_targets)

            run_case(1)
            run_case(2)

    def test_scalar_workaround_arg_survives_specific_match(self):
        def src_pattern(x, dim):
            xmax = x.amax(dim=dim, keepdim=True)
            xsub = x - xmax
            xexp = xsub.exp()
            xsum = xexp.sum(dim=dim, keepdim=True)
            return xexp / xsum

        def target_pattern(x, dim):
            return torch.softmax(x, dim=dim)

        def fn(x):
            xmax = x.amax(dim=1, keepdim=True)
            xsub = x - xmax
            xexp = xsub.exp()
            xsum = xexp.sum(dim=1, keepdim=True)
            return xexp / xsum

        patterns = PatternMatcherPass()
        dims = []

        def extra_check(match):
            dims.append(match.kwargs["dim"])
            return True

        register_replacement(
            src_pattern,
            target_pattern,
            [torch.empty(4, 8)],
            fwd_only,
            patterns,
            extra_check=extra_check,
            scalar_workaround={"dim": -1},
        )

        x = torch.randn(4, 8)
        gm = fwd_only(fn, [x])
        count = patterns.apply(gm.graph)
        gm.graph.lint()
        gm.recompile()

        self.assertEqual(count, 1)
        self.assertEqual(dims, [1])
        self.assertEqual(gm(x), torch.softmax(x, dim=1))

    def test_opaque_obj_custom_op(self):
        with torch.library._scoped_library("_test_pm", "FRAGMENT") as lib:
            lib.define(
                f"original_op(Tensor x, {get_opaque_type_name(OpaqueScaleFactor)} s) -> Tensor"
            )
            lib.impl("original_op", lambda x, s: x * s.val, "CompositeExplicitAutograd")

            @torch.library.register_fake("_test_pm::original_op", lib=lib)
            def _orig_fake(x, s):
                return torch.empty_like(x)

            lib.define(
                f"replacement_op(Tensor x, {get_opaque_type_name(OpaqueScaleFactor)} s) -> Tensor"
            )
            lib.impl(
                "replacement_op", lambda x, s: x + s.val, "CompositeExplicitAutograd"
            )

            @torch.library.register_fake("_test_pm::replacement_op", lib=lib)
            def _repl_fake(x, s):
                return torch.empty_like(x)

            def pattern(x, factor):
                return torch.ops._test_pm.original_op(x, factor)

            def replacement(x, factor):
                return torch.ops._test_pm.replacement_op(x, factor)

            patterns = PatternMatcherPass()
            register_replacement(
                pattern,
                replacement,
                [torch.randn(4, 4), OpaqueScaleFactor(2.0)],
                fwd_only,
                patterns,
            )

            count = 0
            post_pass_graph = None

            def custom_pass(graph):
                nonlocal count, post_pass_graph
                count = patterns.apply(graph)
                post_pass_graph = graph
                return graph

            def custom_backend(graph, example_inputs):
                from torch._inductor.compile_fx import compile_fx

                current_config = inductor_config.get_config_copy()
                current_config["post_grad_custom_post_pass"] = custom_pass
                return compile_fx(graph, example_inputs, config_patches=current_config)

            @torch.compile(backend=custom_backend)
            def f(x, s):
                return torch.ops._test_pm.original_op(x, s)

            inp = torch.randn(4, 4)
            result = f(inp, OpaqueScaleFactor(4.0))
            self.assertEqual(result, inp + 4.0)
            self.assertEqual(count, 1)
            op_targets = [
                n.target for n in post_pass_graph.nodes if n.op == "call_function"
            ]
            self.assertNotIn(torch.ops._test_pm.original_op.default, op_targets)
            self.assertIn(torch.ops._test_pm.replacement_op.default, op_targets)


class TestNormSavedActivation(TestCase):
    """Tests for config.norm_backward_save_output (#136733)."""

    @staticmethod
    def _saved_activation_bytes(fw_module, num_fwd_outputs):
        (output_node,) = fw_module.graph.find_nodes(op="output")
        saved_values = output_node.args[0][num_fwd_outputs:]
        names = []
        total = 0
        for node in saved_values:
            if not isinstance(node, torch.fx.Node):
                continue
            names.append(node.name)
            value = node.meta.get("val")
            if isinstance(value, torch.Tensor):
                total += value.numel() * value.element_size()
        return total, names

    def _clone_args(self, args):
        return [
            a.detach().clone().requires_grad_(a.requires_grad)
            if isinstance(a, torch.Tensor)
            else a
            for a in args
        ]

    def _run_with_saved_inspection(
        self,
        fn,
        args,
        *,
        enable: bool,
        dynamic: bool = False,
        numerics: str = "default",
        mark_recompute=None,
        anchor_meta: dict | None = None,
    ):
        from functorch.compile import make_boxed_func
        from torch._functorch.aot_autograd import aot_module_simplified
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch._inductor.decomposition import select_decomp_table
        from torch._inductor.fx_passes.joint_graph import joint_graph_passes

        torch._dynamo.reset()
        counters.clear()
        info = {
            "saved_bytes": 0,
            "saved_names": [],
            "slices_before": 0,
            "emitted_meta": [],
        }

        def fw(gm, ex):
            return make_boxed_func(gm.forward)

        def bw(gm, ex):
            return make_boxed_func(gm.forward)

        def part(gm, inps, *, num_fwd_outputs, **kwargs):
            for n in gm.graph.nodes:
                if n.op == "call_function" and n.target is torch.ops.aten.slice.Tensor:
                    info["slices_before"] += 1
                if (
                    mark_recompute is not None
                    and n.op == "call_function"
                    and n.meta.get("partitioner_tag") == "is_forward"
                ):
                    n.meta["recompute"] = mark_recompute
                if (
                    anchor_meta is not None
                    and n.op == "call_function"
                    and n.meta.get("partitioner_tag") == "is_backward"
                ):
                    for k, v in anchor_meta.items():
                        n.meta[k] = v
            fake_mode = detect_fake_mode(
                [
                    n.meta.get("val")
                    for n in gm.graph.nodes
                    if isinstance(n.meta.get("val"), torch.Tensor)
                ]
            )
            with (
                inductor_config.patch(
                    {
                        "norm_backward_save_output": enable,
                        "numerics": numerics,
                        "fx_graph_cache": False,
                    }
                ),
                V.set_fake_mode(fake_mode),
            ):
                gm = joint_graph_passes(gm)
            if anchor_meta is not None:
                for n in gm.graph.nodes:
                    if (
                        n.op == "call_function"
                        and n.target is torch.ops.aten.reciprocal.default
                    ):
                        info["emitted_meta"].append(dict(n.meta))
            fw_mod, bw_mod = min_cut_rematerialization_partition(
                gm, inps, num_fwd_outputs=num_fwd_outputs, **kwargs
            )
            saved_bytes, saved_names = self._saved_activation_bytes(
                fw_mod, num_fwd_outputs
            )
            info["saved_bytes"] = saved_bytes
            info["saved_names"] = saved_names
            return fw_mod, bw_mod

        cloned_args = self._clone_args(args)
        f_comp = torch.compile(
            fn,
            dynamic=dynamic,
            backend=lambda gm, ex: aot_module_simplified(
                gm,
                ex,
                fw_compiler=fw,
                bw_compiler=bw,
                partition_fn=part,
                decompositions=select_decomp_table(),
            ),
        )
        out = f_comp(*cloned_args)
        out.sum().backward()
        rewrites = counters["inductor"]["norm_saved_activation_rewrites"]
        grads = [
            a.grad
            for a in cloned_args
            if isinstance(a, torch.Tensor) and a.requires_grad
        ]
        return rewrites, info, out.detach(), grads

    def _assert_parity(
        self,
        fn,
        args,
        *,
        expected_rw,
        atol=1e-4,
        rtol=1e-4,
        dynamic=False,
        check_saved=False,
    ):
        rw0, info0, o0, g0 = self._run_with_saved_inspection(
            fn, args, enable=False, dynamic=dynamic
        )
        rw1, info1, o1, g1 = self._run_with_saved_inspection(
            fn, args, enable=True, dynamic=dynamic
        )
        self.assertEqual(rw0, 0)
        self.assertEqual(rw1, expected_rw)
        if check_saved:
            self.assertLess(info1["saved_bytes"], info0["saved_bytes"])
            self.assertIn("mm", info0["saved_names"])
            self.assertNotIn("mm", info1["saved_names"])
        self.assertEqual(o0, o1)
        for a, c in zip(g0, g1):
            torch.testing.assert_close(a, c, atol=atol, rtol=rtol)
        return info0, info1

    def test_default_disabled(self):
        self.assertFalse(inductor_config.norm_backward_save_output)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_inductor_e2e_parity(self):
        B, D = 16, 64
        torch.manual_seed(0)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        g = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(D, device=GPU_TYPE, requires_grad=True)

        for fn, args in (
            (
                lambda x, w1, w2, g, b: F.layer_norm(x @ w1, (D,), g, b) @ w2,
                (x, w1, w2, g, b),
            ),
            (lambda x, w1, w2, g: F.rms_norm(x @ w1, (D,), g) @ w2, (x, w1, w2, g)),
        ):
            e_args = self._clone_args(args)
            o_eager = fn(*e_args)
            o_eager.sum().backward()
            g_eager = [a.grad for a in e_args]

            with inductor_config.patch(
                {"norm_backward_save_output": True, "fx_graph_cache": False}
            ):
                torch._dynamo.reset()
                counters.clear()
                c_args = self._clone_args(args)
                o_comp = torch.compile(fn, backend="inductor")(*c_args)
                o_comp.sum().backward()
                rw = counters["inductor"]["norm_saved_activation_rewrites"]
                g_comp = [a.grad for a in c_args]

            self.assertEqual(rw, 1)
            torch.testing.assert_close(o_eager, o_comp, atol=1e-4, rtol=1e-4)
            for a, c in zip(g_eager, g_comp):
                torch.testing.assert_close(a, c, atol=1e-4, rtol=1e-4)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_returned_output_inplace_mutation(self):
        B, D = 16, 64
        torch.manual_seed(11)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        g = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(D, device=GPU_TYPE, requires_grad=True)

        for fn, args in (
            (lambda x, w1, g, b: F.layer_norm(x @ w1, (D,), g, b), (x, w1, g, b)),
            (lambda x, w1, g: F.rms_norm(x @ w1, (D,), g), (x, w1, g)),
        ):
            e_args = self._clone_args(args)
            o_e = fn(*e_args)
            o_e.mul_(2)
            o_e.sum().backward()
            g_e = [a.grad for a in e_args]

            with inductor_config.patch(
                {"norm_backward_save_output": True, "fx_graph_cache": False}
            ):
                torch._dynamo.reset()
                counters.clear()
                c_args = self._clone_args(args)
                o_c = torch.compile(fn, backend="inductor")(*c_args)
                o_c.mul_(2)
                o_c.sum().backward()
                rw = counters["inductor"]["norm_saved_activation_rewrites"]
                g_c = [a.grad for a in c_args]

            self.assertEqual(rw, 0)
            for a, c in zip(g_e, g_c):
                torch.testing.assert_close(a, c, atol=1e-4, rtol=1e-4)

        def multi_out(x, w1, g, b):
            y = F.layer_norm(x @ w1, (D,), g, b)
            return y, y.sum()

        with inductor_config.patch(
            {"norm_backward_save_output": True, "fx_graph_cache": False}
        ):
            torch._dynamo.reset()
            counters.clear()
            c_args = self._clone_args((x, w1, g, b))
            y, z = torch.compile(multi_out, backend="inductor")(*c_args)
            y.mul_(2)
            (y.sum() + z).backward()
            self.assertEqual(counters["inductor"]["norm_saved_activation_rewrites"], 0)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_layer_norm_saved_output_fp32_fp64(self):
        B, D = 16, 64
        for dtype, atol, rtol in (
            (torch.float32, 1e-4, 1e-4),
            (torch.float64, 1e-11, 1e-11),
        ):
            torch.manual_seed(0)
            x = torch.randn(B, D, device=GPU_TYPE, dtype=dtype, requires_grad=True)
            w1 = torch.randn(D, D, device=GPU_TYPE, dtype=dtype, requires_grad=True)
            w2 = torch.randn(D, D, device=GPU_TYPE, dtype=dtype, requires_grad=True)
            g = torch.randn(D, device=GPU_TYPE, dtype=dtype, requires_grad=True)
            b = torch.randn(D, device=GPU_TYPE, dtype=dtype, requires_grad=True)

            self._assert_parity(
                lambda x, w1, w2, g, b: F.layer_norm(x @ w1, (D,), g, b) @ w2,
                (x, w1, w2, g, b),
                expected_rw=1,
                atol=atol,
                rtol=rtol,
                check_saved=True,
            )

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_layer_norm_affine_variants(self):
        B, D = 16, 64
        torch.manual_seed(1)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        g = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(D, device=GPU_TYPE, requires_grad=True)

        # Weight only
        self._assert_parity(
            lambda x, w1, w2, g: F.layer_norm(x @ w1, (D,), g, None) @ w2,
            (x, w1, w2, g),
            expected_rw=1,
            check_saved=True,
        )

        # Bias only
        self._assert_parity(
            lambda x, w1, w2, b: F.layer_norm(x @ w1, (D,), None, b) @ w2,
            (x, w1, w2, b),
            expected_rw=1,
            check_saved=True,
        )

        # Neither weight nor bias: already optimal, no rewrite.
        rw, _, _, _ = self._run_with_saved_inspection(
            lambda x, w1, w2: F.layer_norm(x @ w1, (D,), None, None) @ w2,
            (x, w1, w2),
            enable=True,
        )
        self.assertEqual(rw, 0)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_rms_norm_saved_output(self):
        B, D = 16, 64
        torch.manual_seed(2)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        g = torch.randn(D, device=GPU_TYPE, requires_grad=True)

        self._assert_parity(
            lambda x, w1, w2, g: F.rms_norm(x @ w1, (D,), g) @ w2,
            (x, w1, w2, g),
            expected_rw=1,
            check_saved=True,
        )

        # No weight: already optimal, no rewrite.
        rw_now, _, _, _ = self._run_with_saved_inspection(
            lambda x, w1, w2: F.rms_norm(x @ w1, (D,), None) @ w2,
            (x, w1, w2),
            enable=True,
        )
        self.assertEqual(rw_now, 0)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_prenorm_dynamic_chained_view_multidim(self):
        B, D = 16, 64
        torch.manual_seed(3)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        g1 = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        b1 = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        g2 = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        b2 = torch.randn(D, device=GPU_TYPE, requires_grad=True)

        # Pre-norm 2-stage LayerNorm & RMSNorm
        self._assert_parity(
            lambda x, w1, w2, g1, b1, g2, b2: (
                (h := x + (F.layer_norm(x, (D,), g1, b1) @ w1))
                + (F.layer_norm(h, (D,), g2, b2) @ w2)
            ),
            (x, w1, w2, g1, b1, g2, b2),
            expected_rw=2,
        )

        self._assert_parity(
            lambda x, w1, w2, g1, g2: (
                (h := x + (F.rms_norm(x, (D,), g1) @ w1))
                + (F.rms_norm(h, (D,), g2) @ w2)
            ),
            (x, w1, w2, g1, g2),
            expected_rw=2,
        )

        # Dynamic shapes
        self._assert_parity(
            lambda x, w1, w2, g, b: F.layer_norm(x @ w1, (D,), g, b) @ w2,
            (x, w1, w2, g1, b1),
            expected_rw=1,
            dynamic=True,
            check_saved=True,
        )

        # Chained norms: only downstream norm rewrites (reverse topo order).
        self._assert_parity(
            lambda x, w1, w2, g1, b1, g2, b2: (
                F.layer_norm(F.layer_norm(x @ w1, (D,), g1, b1), (D,), g2, b2) @ w2
            ),
            (x, w1, w2, g1, b1, g2, b2),
            expected_rw=1,
        )

        # View between norm and matmul
        x3 = torch.randn(4, 4, D, device=GPU_TYPE, requires_grad=True)
        self._assert_parity(
            lambda x, w1, w2, g, b: F.layer_norm(x @ w1, (D,), g, b).reshape(B, D) @ w2,
            (x3, w1, w2, g1, b1),
            expected_rw=1,
        )

        # Multi-dim normalized_shape
        xm = torch.randn(4, 192, device=GPU_TYPE, requires_grad=True)
        wm1 = torch.randn(192, 192, device=GPU_TYPE, requires_grad=True)
        wm2 = torch.randn(192, 64, device=GPU_TYPE, requires_grad=True)
        gm = torch.randn(3, 8, 8, device=GPU_TYPE, requires_grad=True)
        bm = torch.randn(3, 8, 8, device=GPU_TYPE, requires_grad=True)
        self._assert_parity(
            lambda x, wm1, wm2, gm, bm: (
                F.layer_norm((x @ wm1).reshape(4, 3, 8, 8), (3, 8, 8), gm, bm).reshape(
                    4, 192
                )
                @ wm2
            ),
            (xm, wm1, wm2, gm, bm),
            expected_rw=1,
        )

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_no_memory_regression_cases(self):
        B, D = 16, 64
        torch.manual_seed(4)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w1_2d = torch.randn(D, 2 * D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w3 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w3_2d = torch.randn(2 * D, D, device=GPU_TYPE, requires_grad=True)
        wd = torch.randn(B, device=GPU_TYPE, requires_grad=True)
        wu = torch.randn(B, D - 7, 8, device=GPU_TYPE, requires_grad=True)
        was = torch.randn(B, D // 2, device=GPU_TYPE, requires_grad=True)
        g = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(D, device=GPU_TYPE, requires_grad=True)

        def inplace_y(x, w1, w2, g, b):
            y = F.layer_norm(x @ w1, (D,), g, b)
            y.add_(1.0)
            return y @ w2

        def split_case(x, w1, w2, w3, g, b):
            a, c = (x @ w1).split(D, dim=-1)
            return F.layer_norm(a, (D,), g, b) @ w2 + c @ w3

        cases = [
            (
                lambda x, w1, w2, g, b: ((h := x @ w1) + F.layer_norm(h, (D,), g, b))
                @ w2,
                (x, w1, w2, g, b),
            ),
            (
                lambda x, w1, w2, g: ((h := x @ w1) + F.rms_norm(h, (D,), g)) @ w2,
                (x, w1, w2, g),
            ),
            (
                lambda x, w1, w2, w3, g, b: F.layer_norm((h := x @ w1), (D,), g, b) @ w2
                + h @ w3,
                (x, w1, w2, w3, g, b),
            ),
            (
                lambda x, w1, w2, g, b: F.layer_norm((h := x @ w1), (D,), g, b) @ w2
                + F.gelu(h),
                (x, w1, w2, g, b),
            ),
            (
                lambda x, w1, g, b: F.layer_norm(x @ w1, (D,), g, b).sum(),
                (x, w1, g, b),
            ),
            (
                lambda x, w1, w2, g, b: F.relu(F.layer_norm(x @ w1, (D,), g, b)) @ w2,
                (x, w1, w2, g, b),
            ),
            (split_case, (x, w1_2d, w2, w3, g, b)),
            (
                lambda x, w1, w2, wd, g, b: F.layer_norm((h := x @ w1), (D,), g, b) @ w2
                + (h.diagonal() * wd).sum(),
                (x, w1, w2, wd, g, b),
            ),
            (
                lambda x, w1, w2, wu, g, b: F.layer_norm((h := x @ w1), (D,), g, b) @ w2
                + (h.unfold(-1, 8, 1) * wu).sum(),
                (x, w1, w2, wu, g, b),
            ),
            (
                lambda x, w1, w2, was, g, b: F.layer_norm((h := x @ w1), (D,), g, b)
                @ w2
                + (h.as_strided((B, D // 2), (D, 2)) * was).sum(),
                (x, w1, w2, was, g, b),
            ),
            (inplace_y, (x, w1, w2, g, b)),
        ]
        for fn, args in cases:
            rw, _, _, _ = self._run_with_saved_inspection(fn, args, enable=True)
            self.assertEqual(rw, 0)

        # Real sub-view (D x 2D w1) so remove_noop_ops does not drop the slice.
        rw_sv, info_sv, _, _ = self._run_with_saved_inspection(
            lambda x, w1, w2, w3, g, b: F.layer_norm(
                (base := x @ w1)[:, :D], (D,), g, b
            )
            @ w2
            + base @ w3,
            (x, w1_2d, w2, w3_2d, g, b),
            enable=True,
        )
        self.assertGreaterEqual(info_sv["slices_before"], 1)
        self.assertEqual(rw_sv, 0)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_numerics_strict_and_recompute_skipped(self):
        from torch.utils.checkpoint import CheckpointPolicy

        B, D = 16, 64
        torch.manual_seed(12)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        g = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(D, device=GPU_TYPE, requires_grad=True)

        def fn(x, w1, w2, g, b):
            return F.layer_norm(x @ w1, (D,), g, b) @ w2

        for mode in ("strict", "strict_pointwise", "strict_reduction"):
            rw, _, _, _ = self._run_with_saved_inspection(
                fn, (x, w1, w2, g, b), enable=True, numerics=mode
            )
            self.assertEqual(rw, 0)

        for policy in (
            CheckpointPolicy.MUST_RECOMPUTE,
            CheckpointPolicy.PREFER_RECOMPUTE,
        ):
            rw, _, _, _ = self._run_with_saved_inspection(
                fn, (x, w1, w2, g, b), enable=True, mark_recompute=policy
            )
            self.assertEqual(rw, 0)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_emitted_node_metadata_preserved(self):
        B, D = 16, 64
        torch.manual_seed(13)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        g = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        nn_stack = {"L__mod__": ("mod", torch.nn.LayerNorm)}

        rw, info, _, _ = self._run_with_saved_inspection(
            lambda x, w1, w2, g, b: F.layer_norm(x @ w1, (D,), g, b) @ w2,
            (x, w1, w2, g, b),
            enable=True,
            anchor_meta={
                "custom": {"stream": 7},
                "nn_module_stack": nn_stack,
                "seq_nr": 42,
            },
        )
        self.assertEqual(rw, 1)
        self.assertTrue(info["emitted_meta"])
        for meta in info["emitted_meta"]:
            self.assertEqual(meta.get("custom"), {"stream": 7})
            self.assertEqual(meta.get("nn_module_stack"), nn_stack)
            self.assertEqual(meta.get("seq_nr"), 42)
            self.assertEqual(meta.get("partitioner_tag"), "is_backward")

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_zero_weight_upstream_spread_documented(self):
        B, D = 16, 64
        torch.manual_seed(5)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        g = torch.randn(D, device=GPU_TYPE)
        g[::4] = 0.0
        g.requires_grad_(True)
        b = torch.randn(D, device=GPU_TYPE, requires_grad=True)
        mask_z = g.detach() == 0
        mask_nz = ~mask_z

        def fn(x, w1, w2, g, b):
            return F.layer_norm(x @ w1, (D,), g, b) @ w2

        _, _, _, g0 = self._run_with_saved_inspection(
            fn, (x, w1, w2, g, b), enable=False
        )
        rw, _, _, g1 = self._run_with_saved_inspection(
            fn, (x, w1, w2, g, b), enable=True
        )
        self.assertEqual(rw, 1)
        dx0, dw1_0, dw2_0, dg0, db0 = g0
        dx1, dw1_1, dw2_1, dg1, db1 = g1
        for t in g1:
            self.assertTrue(torch.isfinite(t).all())
        # Non-zero channels match for exact-zero weights.
        torch.testing.assert_close(
            dw1_0[:, mask_nz], dw1_1[:, mask_nz], atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(dw2_0, dw2_1, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(dg0[mask_nz], dg1[mask_nz], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(db0, db1, atol=1e-4, rtol=1e-4)
        # Documented limitation: inv_w = 0 zeroes dg on zero-weight channels
        # (zero-init gains never train) and spreads wrong finite d_input into
        # upstream dx and dw1[:, mask_z].
        self.assertEqual(dg1[mask_z].abs().max().item(), 0.0)
        self.assertGreater(dg0[mask_z].abs().max().item(), 1e-1)
        self.assertGreater((dx0 - dx1).abs().max().item(), 1e-2)
        self.assertGreater(
            (dw1_0[:, mask_z] - dw1_1[:, mask_z]).abs().max().item(), 1e-2
        )

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_autocast_bfloat16(self):
        B, D = 16, 64
        torch.manual_seed(6)
        x = torch.randn(B, D, device=GPU_TYPE, requires_grad=True)
        w1 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)
        w2 = torch.randn(D, D, device=GPU_TYPE, requires_grad=True)

        g_ones = torch.ones(D, device=GPU_TYPE, requires_grad=True)
        b_zero = torch.zeros(D, device=GPU_TYPE, requires_grad=True)
        g_nt = torch.randn(D, device=GPU_TYPE)
        g_nt = torch.where(
            g_nt.abs() < 0.25, torch.sign(g_nt + 1e-6) * 0.25, g_nt
        ).requires_grad_(True)
        b_nt = torch.randn(D, device=GPU_TYPE, requires_grad=True)

        def fn(x, w1, w2, g, b):
            with torch.amp.autocast(GPU_TYPE, dtype=torch.bfloat16):
                return F.layer_norm(x @ w1, (D,), g, b) @ w2

        for idx, (g, b) in enumerate(((g_ones, b_zero), (g_nt, b_nt))):
            rw, info1, o1, g1 = self._run_with_saved_inspection(
                fn, (x, w1, w2, g, b), enable=True
            )
            _, info0, o0, g0 = self._run_with_saved_inspection(
                fn, (x, w1, w2, g, b), enable=False
            )
            self.assertEqual(rw, 1)
            self.assertLess(info1["saved_bytes"], info0["saved_bytes"])
            self.assertEqual(o0, o1)
            for j, (a, c) in enumerate(zip(g0, g1)):
                self.assertTrue(torch.isfinite(c).all())
                if idx == 0:
                    # g=ones, b=zeros: bf16 rounding accumulates in sum-reduced dg.
                    torch.testing.assert_close(a, c, atol=1e-1, rtol=5e-2)
                elif j in (2, 4):
                    # dw2 and db do not depend on rebuilt x_hat.
                    torch.testing.assert_close(a, c, atol=1e-3, rtol=1e-3)
                else:
                    # Non-trivial g, b (|b|/|w| up to ~8.9): bf16 output rounding
                    # (~2^-8 |y|/|w| worst-case) scales with |b|/|w|; compare to RMS.
                    ref_rms = a.float().pow(2).mean().sqrt().clamp_min(1e-6)
                    max_abs = (a - c).abs().max()
                    self.assertLess((max_abs / ref_rms).item(), 5e-2)

    def test_cpu_layer_norm(self):
        B, D = 16, 64
        torch.manual_seed(7)
        x = torch.randn(B, D, requires_grad=True)
        w1 = torch.randn(D, D, requires_grad=True)
        w2 = torch.randn(D, D, requires_grad=True)
        g = torch.randn(D, requires_grad=True)
        b = torch.randn(D, requires_grad=True)

        self._assert_parity(
            lambda x, w1, w2, g, b: F.layer_norm(x @ w1, (D,), g, b) @ w2,
            (x, w1, w2, g, b),
            expected_rw=1,
            check_saved=True,
        )

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_subnormal_weight_no_nan_inf_propagation(self):
        B, D = 16, 64
        for dtype, subnormal, atol, rtol in (
            (torch.float32, 1e-40, 1e-4, 1e-4),
            (torch.float64, 1e-320, 1e-11, 1e-11),
        ):
            torch.manual_seed(8)
            h = torch.randn(B, D, device=GPU_TYPE, dtype=dtype, requires_grad=True)
            w2 = torch.randn(D, D, device=GPU_TYPE, dtype=dtype, requires_grad=True)
            g = torch.randn(D, device=GPU_TYPE, dtype=dtype)
            g[0] = subnormal
            g.requires_grad_(True)
            b = torch.randn(D, device=GPU_TYPE, dtype=dtype, requires_grad=True)
            mask_nz = torch.arange(D, device=GPU_TYPE) != 0

            # LayerNorm
            def ln_fn(h, w2, g, b):
                return F.layer_norm(h, (D,), g, b) @ w2

            _, _, _, g0 = self._run_with_saved_inspection(
                ln_fn, (h, w2, g, b), enable=False
            )
            rw, _, _, g1 = self._run_with_saved_inspection(
                ln_fn, (h, w2, g, b), enable=True
            )
            self.assertEqual(rw, 1)
            for t in g1:
                self.assertTrue(torch.isfinite(t).all())
            torch.testing.assert_close(
                g0[0][:, mask_nz], g1[0][:, mask_nz], atol=atol, rtol=rtol
            )
            torch.testing.assert_close(g0[1], g1[1], atol=atol, rtol=rtol)
            torch.testing.assert_close(
                g0[2][mask_nz], g1[2][mask_nz], atol=atol, rtol=rtol
            )
            torch.testing.assert_close(g0[3], g1[3], atol=atol, rtol=rtol)

            # RMSNorm
            def rms_fn(h, w2, g):
                return F.rms_norm(h, (D,), g) @ w2

            _, _, _, r0 = self._run_with_saved_inspection(
                rms_fn, (h, w2, g), enable=False
            )
            rw_r, _, _, r1 = self._run_with_saved_inspection(
                rms_fn, (h, w2, g), enable=True
            )
            self.assertEqual(rw_r, 1)
            for t in r1:
                self.assertTrue(torch.isfinite(t).all())
            torch.testing.assert_close(
                r0[0][:, mask_nz], r1[0][:, mask_nz], atol=atol, rtol=rtol
            )
            torch.testing.assert_close(r0[1], r1[1], atol=atol, rtol=rtol)
            torch.testing.assert_close(
                r0[2][mask_nz], r1[2][mask_nz], atol=atol, rtol=rtol
            )

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_lossy_fp16_bf16_cast_skipped(self):
        B, D = 16, 64
        torch.manual_seed(9)
        for in_dt, out_dt, expected_rw in (
            (torch.float16, torch.bfloat16, 0),
            (torch.bfloat16, torch.float16, 0),
            (torch.float16, torch.float16, 1),
            (torch.bfloat16, torch.bfloat16, 1),
        ):
            x = torch.randn(B, D, device=GPU_TYPE, dtype=in_dt, requires_grad=True)
            w1 = torch.randn(D, D, device=GPU_TYPE, dtype=in_dt, requires_grad=True)
            w2 = torch.randn(D, D, device=GPU_TYPE, dtype=out_dt, requires_grad=True)
            g = torch.ones(D, device=GPU_TYPE, dtype=torch.float32, requires_grad=True)
            b = torch.zeros(D, device=GPU_TYPE, dtype=torch.float32, requires_grad=True)

            def fn(x, w1, w2, g, b):
                h = (x @ w1).float()
                y = F.layer_norm(h, (D,), g, b).to(out_dt)
                return y @ w2

            rw, _, _, _ = self._run_with_saved_inspection(
                fn, (x, w1, w2, g, b), enable=True
            )
            self.assertEqual(rw, expected_rw)


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
