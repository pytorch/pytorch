# Owner(s): ["module: inductor"]
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sympy

import torch
from torch._dynamo.source import ConstantSource
from torch._inductor import config
from torch._inductor.codegen.cpp import cexpr
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import (
    _index_expr_fits_in_int32,
    _simplify_index_with_mask_axioms,
    texpr,
    TritonCSEVariable,
    TritonKernel,
    TritonKernelOverrides,
)
from torch._inductor.codegen.wrapper import pexpr
from torch._inductor.dependencies import MemoryDep
from torch._inductor.runtime.benchmarking import benchmarker
from torch._inductor.sizevars import (
    join_dimensions,
    simplify_index_in_vec_range,
    SizeVarAllocator,
    stride_at_vec_range,
)
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import (
    run_and_get_code,
    run_and_get_kernels,
    run_and_get_triton_code,
)
from torch._inductor.virtualized import V
from torch.testing import FileCheck
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_MACOS,
    IS_WINDOWS,
    parametrize,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_CPU,
    HAS_CUDA_AND_TRITON,
    HAS_GPU,
)
from torch.utils._sympy.functions import (
    FloorDiv,
    Identity,
    Max,
    Min,
    Mod,
    ModularIndexing,
    PythonMod,
    RoundDecimal,
    RoundToInt,
)
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.value_ranges import ValueRanges


# int64_t is long long on MacOS, but long on 64-bit Linux
LONG_SUFFIX = "LL" if IS_MACOS or IS_WINDOWS else "L"
DO_PERF_TEST = os.environ.get("DO_PERF_TEST") == "1"
REDUCTION_INVARIANT_X_LOAD = r"tl\.load\([^\n]*\[XBLOCK, 1\]"
REDUCTION_INVARIANT_YX_LOAD = r"tl\.load\([^\n]*\[YBLOCK, 1, 1\]"
DENSE_X_INDEX_LOAD = r"tl\.load\([^\n]*tl\.broadcast_to\(x\d+, \[XBLOCK, R0_BLOCK\]\)"
REDUCTION_DEPENDENT_LOAD = r"tl\.load\([^\n]*r0_"


@instantiate_parametrized_tests
class TestIndexingSimplification(InductorTestCase):
    def test_mask_axioms_simplify_guarded_modular_indexing(self):
        sizevars = SizeVarAllocator()
        i = sympy.Symbol("i", integer=True, nonnegative=True)
        r = sympy.Symbol("r", integer=True, nonnegative=True)
        modulus = sympy.Symbol("modulus", integer=True, positive=True)
        base = i + 64 * r
        bound = 64 * modulus
        ranges = {i: 64, r: 1024}
        axiom = sympy.Lt(base, bound)

        direct = ModularIndexing(base, 1, bound)
        quotient = ModularIndexing(base, 64, modulus)
        self.assertEqual(sizevars.simplify_with_ranges(direct, ranges), direct)
        self.assertEqual(
            sizevars.simplify_with_ranges(quotient, ranges),
            ModularIndexing(r, 1, modulus),
        )
        self.assertEqual(
            sizevars.simplify_with_ranges(direct, ranges, (axiom,)),
            base,
        )
        self.assertEqual(
            sizevars.simplify_with_ranges(quotient, ranges, (axiom,)),
            r,
        )

        unrelated = sympy.Lt(base, 64 * (modulus + 1))
        self.assertEqual(
            sizevars.simplify_with_ranges(direct, ranges, (unrelated,)),
            direct,
        )
        self.assertEqual(
            sizevars.simplify_with_ranges(direct, ranges, (sympy.false,)),
            direct,
        )

        loop = sympy.Symbol("loop", integer=True)
        group = sympy.Symbol("group", integer=True)
        extent = sympy.Symbol("extent", integer=True)
        captured_base = loop + group * FloorDiv(68 * extent + 1446, 1447)
        captured_bound = 68 * extent
        captured_ranges = {loop: 68, group: 1447}
        captured_axiom = sympy.Lt(captured_base, captured_bound)
        self.assertEqual(
            sizevars.simplify_with_ranges(
                ModularIndexing(captured_base, 1, captured_bound),
                captured_ranges,
                (captured_axiom,),
            ),
            captured_base,
        )
        self.assertEqual(
            sizevars.simplify_with_ranges(
                ModularIndexing(captured_base, 68, extent),
                captured_ranges,
                (captured_axiom,),
            ),
            FloorDiv(captured_base, 68),
        )
        negative_base = loop - 1
        self.assertEqual(
            sizevars.simplify_with_ranges(
                ModularIndexing(negative_base, 1, captured_bound),
                captured_ranges,
                (sympy.Lt(negative_base, captured_bound),),
            ),
            ModularIndexing(negative_base, 1, captured_bound),
        )

    def test_mask_axiom_simplification_uses_ranges_cache(self):
        sizevars = SizeVarAllocator()
        index = sympy.Symbol("index", integer=True, nonnegative=True)
        extent = sympy.Symbol("extent", integer=True, positive=True)
        expr = ModularIndexing(index, 1, extent)
        ranges = {index: 1024}
        axiom = sympy.Lt(index, extent)

        with patch.object(
            sizevars,
            "_simplify_with_ranges",
            wraps=sizevars._simplify_with_ranges,
        ) as simplify:
            self.assertEqual(
                sizevars.simplify_with_ranges(expr, ranges, (axiom,)),
                index,
            )
            first_call_count = simplify.call_count
            self.assertEqual(
                sizevars.simplify_with_ranges(expr, ranges, (axiom,)),
                index,
            )
            self.assertEqual(simplify.call_count, first_call_count)

        unrelated_axiom = sympy.Lt(index, extent + 1)
        self.assertEqual(
            sizevars.simplify_with_ranges(expr, ranges, (unrelated_axiom,)),
            expr,
        )

    def test_triton_cse_variable_tracks_mask_axioms(self):
        i = sympy.Symbol("i", integer=True, nonnegative=True)
        modulus = sympy.Symbol("modulus", integer=True, positive=True)
        lhs = TritonCSEVariable("tmp0", ValueRanges.unknown(), torch.int32, shape=(1,))
        lhs.index_expr = i
        rhs = TritonCSEVariable("tmp1", ValueRanges.unknown(), torch.int32, shape=(1,))
        rhs.index_expr = modulus
        predicate = TritonCSEVariable(
            "tmp2", ValueRanges.unknown(), torch.bool, shape=(1,)
        )
        predicate.update_on_args("lt", (lhs, rhs), {})
        self.assertEqual(predicate.mask_axioms, ())

        with config.patch({"triton.mask_aware_index_simplification": True}):
            predicate.update_on_args("lt", (lhs, rhs), {})
            self.assertEqual(predicate.mask_axioms, (sympy.Lt(i, modulus),))

            other = TritonCSEVariable(
                "tmp3", ValueRanges.unknown(), torch.bool, shape=(1,)
            )
            other.mask_axioms = (sympy.Ge(i, 0),)
            for name in ("and_", "logical_and"):
                with self.subTest(name=name):
                    conjunction = TritonCSEVariable(
                        "tmp4", ValueRanges.unknown(), torch.bool, shape=(1,)
                    )
                    conjunction.update_on_args(name, (predicate, other), {})
                    self.assertEqual(
                        conjunction.mask_axioms,
                        (sympy.Lt(i, modulus), sympy.Ge(i, 0)),
                    )

            narrowed = TritonCSEVariable(
                "tmp5", ValueRanges.unknown(), torch.float32, shape=(1,)
            )
            narrowed.index_expr = i
            rejected = TritonCSEVariable(
                "tmp6", ValueRanges.unknown(), torch.bool, shape=(1,)
            )
            rejected.update_on_args("lt", (narrowed, rhs), {})
            self.assertEqual(rejected.mask_axioms, ())

            non_integer = TritonCSEVariable(
                "tmp7", ValueRanges.unknown(), torch.bool, shape=(1,)
            )
            non_integer.update_on_args("lt", (lhs, sympy.Rational(1, 2)), {})
            self.assertEqual(non_integer.mask_axioms, ())

            always_true = TritonCSEVariable(
                "tmp8", ValueRanges.unknown(), torch.bool, shape=(1,)
            )
            always_true.update_on_args("le", (lhs, lhs), {})
            self.assertEqual(always_true.mask_axioms, ())

            always_false = TritonCSEVariable(
                "tmp9", ValueRanges.unknown(), torch.bool, shape=(1,)
            )
            always_false.update_on_args("lt", (lhs, lhs), {})
            self.assertEqual(always_false.mask_axioms, (sympy.false,))

            bool_bound = TritonCSEVariable(
                "tmp10", ValueRanges.unknown(), torch.bool, shape=(1,)
            )
            bool_bound.update_on_args("lt", (lhs, True), {})
            self.assertEqual(bool_bound.mask_axioms, ())

    def test_mask_axioms_simplify_load_index(self):
        sizevars = SizeVarAllocator()
        loop = sympy.Symbol("loop", integer=True)
        group = sympy.Symbol("group", integer=True)
        extent = sympy.Symbol("extent", integer=True)
        base = loop + group * FloorDiv(68 * extent + 1446, 1447)
        bound = 68 * extent
        index = ModularIndexing(base, 1, bound)
        ranges = {loop: 68, group: 1447}
        axiom = sympy.Lt(base, bound)

        with V.set_graph_handler(SimpleNamespace(sizevars=sizevars)):
            self.assertEqual(
                _simplify_index_with_mask_axioms(index, ranges, (axiom,)),
                base,
            )

            with patch.object(
                sizevars,
                "simplify_with_ranges",
                return_value=sympy.Integer(0),
            ):
                self.assertEqual(
                    _simplify_index_with_mask_axioms(index, ranges, (axiom,)),
                    index,
                )

            with patch.object(sizevars, "simplify_with_ranges") as simplify:
                self.assertEqual(
                    _simplify_index_with_mask_axioms(index, ranges, (sympy.false,)),
                    index,
                )
                simplify.assert_not_called()

    def test_mask_index_int32_narrowing_uses_kernel_ranges(self):
        sizevars = SizeVarAllocator()
        xnumel = sympy.Integer(128)
        rnumel = sympy.Integer(1)
        with V.set_graph_handler(SimpleNamespace(sizevars=sizevars)):
            kernel = TritonKernel(
                {"x": xnumel, "r0_": rnumel},
                features=SIMDKernelFeatures([], xnumel, rnumel),
                override_persistent_reduction=False,
                override_cooperative_reduction=False,
            )

            with V.set_kernel_handler(kernel):
                x_index = kernel.range_trees[0].full_range().symbol()
                self.assertTrue(_index_expr_fits_in_int32(x_index))
                self.assertFalse(_index_expr_fits_in_int32(x_index + 2**31))
                kernel._index_dtype = torch.int64
                with config.patch({"triton.mask_aware_index_simplification": True}):
                    narrowed = TritonKernelOverrides.value_expr(x_index, torch.int32)
                    out_of_range = TritonKernelOverrides.value_expr(
                        x_index + 2**31, torch.int32
                    )
                self.assertEqual(narrowed.index_expr, x_index)
                self.assertIsNone(out_of_range.index_expr)

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch({"force_disable_caches": True})
    def test_mask_aware_index_simplification_removes_split_reduction_mod(self):
        def fn(x):
            return x.sum()

        x = torch.randn(5803, 68, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 0)

        def compile_kernels(enabled):
            with config.patch({"triton.mask_aware_index_simplification": enabled}):
                compiled = torch.compile(fn, fullgraph=True)
                result, kernels = run_and_get_kernels(compiled, x)
            return result, kernels

        native, native_kernels = compile_kernels(False)
        actual, kernels = compile_kernels(True)
        self.assertEqual(native, actual, atol=0, rtol=0)
        self.assertEqual(fn(x), actual, atol=1e-2, rtol=1e-4)
        native_split = next(kernel for kernel in native_kernels if "ks0*x0" in kernel)
        narrowed_split = next(kernel for kernel in kernels if "ks0*x0" in kernel)
        FileCheck().check_regex(
            r"tl\.load\(in_ptr0 \+ \(\(\(r0_\d+ \+ ks0\*x0\) % \(68\*ks1\)\)\),"
        ).run(native_split)
        FileCheck().check_regex(r"tl\.load\(in_ptr0 \+ \(r0_\d+ \+ ks0\*x0\),").run(
            narrowed_split
        )

    def test_mask_aware_index_simplification_rejects_unproven_and_cast(self):
        sizevars = SizeVarAllocator()
        loop = sympy.Symbol("loop", integer=True)
        group = sympy.Symbol("group", integer=True)
        extent = sympy.Symbol("extent", integer=True, positive=True)
        base = loop + group * FloorDiv(68 * extent + 415, 416)
        bound = 68 * extent
        index = ModularIndexing(base, 1, bound)
        ranges = {loop: 68, group: 416}

        unrelated = sympy.Lt(base, bound + 1)
        with V.set_graph_handler(SimpleNamespace(sizevars=sizevars)):
            self.assertEqual(
                _simplify_index_with_mask_axioms(index, ranges, (unrelated,)),
                index,
            )

        lhs = TritonCSEVariable(
            "tmp0", ValueRanges.unknown(), torch.float32, shape=(1,)
        )
        lhs.index_expr = base
        rhs = TritonCSEVariable("tmp1", ValueRanges.unknown(), torch.int64, shape=(1,))
        rhs.index_expr = bound
        predicate = TritonCSEVariable(
            "tmp2", ValueRanges.unknown(), torch.bool, shape=(1,)
        )
        with config.patch({"triton.mask_aware_index_simplification": True}):
            predicate.update_on_args("lt", (lhs, rhs), {})
        self.assertEqual(predicate.mask_axioms, ())
        with V.set_graph_handler(SimpleNamespace(sizevars=sizevars)):
            self.assertEqual(
                _simplify_index_with_mask_axioms(index, ranges, predicate.mask_axioms),
                index,
            )

    def test_simplify_index_in_vec_range(self):
        i = sympy.Symbol("i", integer=True, nonnegative=True)

        self.assertEqual(
            simplify_index_in_vec_range(ModularIndexing(i, 1, 16), i, 8),
            i + sympy.Symbol("i_mod_c0"),
        )
        self.assertEqual(stride_at_vec_range(ModularIndexing(i, 1, 16), i, 8), 1)
        self.assertEqual(stride_at_vec_range(FloorDiv(i, 8), i, 8), 0)
        self.assertEqual(
            simplify_index_in_vec_range(ModularIndexing(i, 1, 10), i, 8),
            ModularIndexing(i, 1, 10),
        )

    def test_simplify_index_in_vec_range_with_relational(self):
        """Regression test for https://github.com/pytorch/pytorch/issues/181115

        sympy.simplify crashes with 'StrictLessThan has no attribute diff'
        when index expressions contain relational sub-expressions. This happens
        with dynamic=True + torch.func.grad producing Piecewise/Min/Max terms.
        """
        i = sympy.Symbol("i", integer=True, nonnegative=True)
        s0 = sympy.Symbol("s0", positive=True, integer=True)
        index = sympy.Piecewise((i, i < s0), (s0 - 1, True))
        result = simplify_index_in_vec_range(index, i, 16)
        self.assertIsNotNone(result)
        result2 = stride_at_vec_range(index, i, 16)
        self.assertIsNotNone(result2)

    def test_simplify_index_in_vec_range_skips_full_simplify(self):
        """Regression test for https://github.com/pytorch/pytorch/issues/133734"""
        i = sympy.Symbol("i", integer=True, nonnegative=True)
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        s1 = sympy.Symbol("s1", integer=True, positive=True)
        base = 2 * s0 + 3 * s1
        deep_expr = base
        for k in range(1, 5):
            deep_expr = FloorDiv((k + 3) * deep_expr * (base + k), k + 5)

        index = deep_expr + ModularIndexing(i, 1, 16)
        expected = deep_expr + i + sympy.Symbol("i_mod_c0")
        original_simplify = sympy.simplify

        def fail_simplify(expr):
            raise AssertionError(f"unexpected sympy.simplify({expr})")

        simplify_index_in_vec_range.cache_clear()
        try:
            sympy.simplify = fail_simplify
            self.assertEqual(simplify_index_in_vec_range(index, i, 16), expected)
        finally:
            sympy.simplify = original_simplify
            simplify_index_in_vec_range.cache_clear()

    def test_analyze_lane_contiguity(self):
        sizevars = SizeVarAllocator()
        i = sympy.Symbol("i", integer=True, nonnegative=True)
        j = sympy.Symbol("j", integer=True, nonnegative=True)

        result = sizevars.analyze_lane_contiguity(i + 8, i)
        self.assertEqual(result.contiguous_width, int_oo)
        self.assertEqual(result.stride, 1)
        self.assertFalse(result.uniform)

        result = sizevars.analyze_lane_contiguity(2 * i, i)
        self.assertIsNone(result.contiguous_width)
        self.assertEqual(result.stride, 2)
        self.assertFalse(result.uniform)

        result = sizevars.analyze_lane_contiguity(2 * i * j, i)
        self.assertIsNone(result.contiguous_width)
        self.assertEqual(result.stride, 2 * j)
        self.assertFalse(result.uniform)

        result = sizevars.analyze_lane_contiguity(i * i, i)
        self.assertTrue(result.unknown)

        result = sizevars.analyze_lane_contiguity(ModularIndexing(i, 1, 4), i)
        self.assertEqual(result.contiguous_width, 4)
        self.assertEqual(result.stride, 1)

        result = sizevars.analyze_lane_contiguity(ModularIndexing(i + 4, 1, 8), i)
        self.assertEqual(result.contiguous_width, 4)
        self.assertEqual(result.stride, 1)

        result = sizevars.analyze_lane_contiguity(ModularIndexing(i + 2, 1, 8), i)
        self.assertEqual(result.contiguous_width, 2)
        self.assertEqual(result.stride, 1)

        result = sizevars.analyze_lane_contiguity(Mod(i, 4), i)
        self.assertEqual(result.contiguous_width, 4)
        self.assertEqual(result.stride, 1)

        result = sizevars.analyze_lane_contiguity(ModularIndexing(i + 1, 1, 8), i)
        self.assertTrue(result.unknown)

        result = sizevars.analyze_lane_contiguity(FloorDiv(i, 8), i)
        self.assertTrue(result.uniform)
        self.assertEqual(result.uniform_width, 8)
        self.assertEqual(result.stride, 0)

        result = sizevars.analyze_lane_contiguity(FloorDiv(i, 2), i)
        self.assertTrue(result.uniform)
        self.assertEqual(result.uniform_width, 2)

        result = sizevars.analyze_lane_contiguity(ModularIndexing(i, 8, 4), i)
        self.assertTrue(result.uniform)
        self.assertEqual(result.uniform_width, 8)

        result = sizevars.analyze_lane_contiguity(FloorDiv(i, 8) + i, i)
        self.assertEqual(result.contiguous_width, 8)
        self.assertFalse(result.uniform)

        result = sizevars.analyze_lane_contiguity(2 * i - ModularIndexing(i, 1, 4), i)
        self.assertTrue(result.unknown)

    def test_indexing_simplification(self):
        sizevars = SizeVarAllocator()
        i0 = sympy.Symbol("i0", integer=True, nonnegative=True)
        i1 = sympy.Symbol("i1", integer=True, nonnegative=True)
        i2 = sympy.Symbol("i2", integer=True, nonnegative=True)
        r3 = sympy.Symbol("r3", integer=True, nonnegative=True)

        var_ranges = {i0: 3136, i1: 64, i2: 32, r3: 3}
        expr = (
            128 * i2
            + ModularIndexing(i1, 1, 64)
            + 64 * ModularIndexing(i1 + 64 * r3, 64, 2)
        )
        # check that `i1//64` is removed when i1 is always less than 64,
        # and the next simplificaton doesn't happen
        self.assertEqual(
            sizevars.simplify_with_ranges(expr, var_ranges),
            i1 + 128 * i2 + 64 * ModularIndexing(r3, 1, 2),
        )
        # all the modular indexing should be removed when the body can't be larger than the modulus
        var_ranges[r3] = 2
        self.assertEqual(
            sizevars.simplify_with_ranges(expr, var_ranges), i1 + 128 * i2 + 64 * r3
        )
        # if there are negative terms in ModularIndexing base, we cannot replace it with FloorDiv
        expr = ModularIndexing(i1 - 15, 1, 64)
        self.assertEqual(
            sizevars.simplify_with_ranges(expr, var_ranges),
            ModularIndexing(i1 - 15, 1, 64),
        )
        # small terms should be kept if the rest is not guaranteed to be divisible
        self.assertEqual(
            sizevars.simplify_with_ranges(FloorDiv(r3 + i2 + i1, 32), var_ranges),
            FloorDiv(r3 + i2 + i1, 32),
        )

        expr = ModularIndexing(2 * i2 + r3, 1, 64)
        # modular indexing is removed if base is smaller than modulo
        self.assertEqual(sizevars.simplify_with_ranges(expr, var_ranges), 2 * i2 + r3)

        # check the same thing but with symbolic divisor
        self.assertEqual(FloorDiv(r3 * i0, r3), i0)
        self.assertEqual(ModularIndexing(r3 * i0, r3, 10), ModularIndexing(i0, 1, 10))

        # (10*i) % 10 is always zero and should get optimized away
        self.assertEqual(
            ModularIndexing(i0 + i1 * 10, 1, 10), ModularIndexing(i0, 1, 10)
        )

        # ((20*i)//2) % 10 is always zero and should get optimized away
        self.assertEqual(
            ModularIndexing(i0 + i1 * 20, 2, 10), ModularIndexing(i0, 2, 10)
        )

        # the same things happens with symbolic divisor
        self.assertEqual(
            ModularIndexing(i0 + i1 * i2 * r3, i2, r3), ModularIndexing(i0, i2, r3)
        )

        # if there are negative terms, we cannot optimize away zero terms due to https://github.com/triton-lang/triton/issues/619
        self.assertEqual(
            ModularIndexing(-i0 + i1 * 20, 2, 10), ModularIndexing(-i0 + i1 * 20, 2, 10)
        )
        self.assertEqual(
            ModularIndexing(-15 + i1 * 20, 2, 10), ModularIndexing(-15 + i1 * 20, 2, 10)
        )

        # Constant fold from divisor into base
        self.assertEqual(ModularIndexing(i0 * 4, 2, 10), ModularIndexing(i0 * 2, 1, 10))
        self.assertEqual(FloorDiv(i0 * 4, 2), i0 * 2)

        # Nested modular indexing is correctly simplified
        var_ranges = {i1: 13, i2: 121}
        expr = ModularIndexing(ModularIndexing(121 * i1 + i2, 1, 784), 1, 28)
        self.assertEqual(
            sizevars.simplify_with_ranges(expr, var_ranges),
            ModularIndexing(121 * i1 + i2, 1, 28),
        )
        expr = ModularIndexing(ModularIndexing(121 * i1 + i2, 1, 784) + 1, 1, 28)
        self.assertEqual(sizevars.simplify_with_ranges(expr, var_ranges), expr)
        expr = ModularIndexing(ModularIndexing(i2, 1, 29), 7, 4)
        self.assertEqual(sizevars.simplify_with_ranges(expr, {}), expr)
        expr = ModularIndexing(ModularIndexing(i2, -3, 12), -3, 4)
        self.assertEqual(sizevars.simplify_with_ranges(expr, {}), expr)
        var_ranges = {i2: 784}
        expr = ModularIndexing(ModularIndexing(i2, 1, 28), 7, 4)
        # FloorDiv(ModularIndexing(b, d1, m), d2) simplifies to
        # ModularIndexing(b, d1*d2, m//d2) when d2 | m
        expected = ModularIndexing(i2, 7, 4)
        self.assertEqual(sizevars.simplify_with_ranges(expr, var_ranges), expected)
        expr = ModularIndexing(ModularIndexing(i2, 1, 28) + 1, 7, 4)
        self.assertEqual(sizevars.simplify_with_ranges(expr, var_ranges), expr)

        var_ranges = {i0: 4096, r3: 256}
        p = r3 + 256 * i0
        expr = (
            32768 * FloorDiv(p, 32768)
            + 4 * FloorDiv(ModularIndexing(p, 1, 32768), 8192)
            + 16 * ModularIndexing(ModularIndexing(p, 1, 32768), 256, 32)
            + 512
            * ModularIndexing(
                ModularIndexing(ModularIndexing(p, 1, 32768), 1, 8192),
                4,
                64,
            )
            + ModularIndexing(
                ModularIndexing(ModularIndexing(p, 1, 32768), 1, 8192),
                1,
                4,
            )
        )
        expected = (
            512 * FloorDiv(r3, 4)
            + 32768 * FloorDiv(i0, 128)
            + ModularIndexing(r3, 1, 4)
            + 16 * ModularIndexing(i0, 1, 32)
            + 4 * ModularIndexing(i0, 32, 4)
        )
        self.assertEqual(sizevars.simplify_with_ranges(expr, var_ranges), expected)

    def test_floordiv_modularindexing_simplification(self):
        sizevars = SizeVarAllocator()
        i0 = sympy.Symbol("i0", integer=True, nonneg=True)

        # FloorDiv(ModularIndexing(b, d1, m), d2) -> ModularIndexing(b, d1*d2, m//d2)
        # when d2 divides m
        self.assertEqual(
            sizevars.simplify_with_ranges(
                FloorDiv(ModularIndexing(i0, 1, 8192), 128), {}
            ),
            ModularIndexing(i0, 128, 64),
        )
        self.assertEqual(
            sizevars.simplify_with_ranges(FloorDiv(ModularIndexing(i0, 2, 120), 6), {}),
            ModularIndexing(i0, 12, 20),
        )
        # Does NOT simplify when d2 does not divide m
        expr = FloorDiv(ModularIndexing(i0, 1, 28), 5)
        self.assertEqual(sizevars.simplify_with_ranges(expr, {}), expr)

        # FloorDiv(base, divisor) -> 0 when 0 <= base < divisor
        self.assertEqual(
            sizevars.simplify_with_ranges(FloorDiv(ModularIndexing(i0, 1, 10), 10), {}),
            sympy.S.Zero,
        )

    def test_simplify_with_ranges_forwards_local_ranges_to_shape_env(self):
        sizevars = SizeVarAllocator()
        q3 = sympy.Symbol("q3", integer=True, nonnegative=True)
        base = Min(
            Min(28, FloorDiv(q3, 2) + 1) - 1,
            Max(0, FloorDiv(q3 - 1, 2)),
        )
        expr = ModularIndexing(base, 1, 14)

        self.assertNotIn(q3, sizevars.shape_env.var_to_range)
        self.assertEqual(sizevars.simplify_with_ranges(expr, {q3: 28}), base)

    def test_remove_zero_terms_generalized(self):
        sizevars = SizeVarAllocator()
        i0 = sympy.Symbol("i0", integer=True, nonneg=True)
        i1 = sympy.Symbol("i1", integer=True, nonneg=True)

        # FloorDiv(v + 128*i1, 8192): gcd(128*i1, 8192) = 128
        # Old rule fails (128 != 8192), new rule: v < 128 => drop v
        self.assertEqual(
            sizevars.simplify_with_ranges(FloorDiv(i0 + 128 * i1, 8192), {i0: 128}),
            FloorDiv(128 * i1, 8192),
        )
        # v range equals gcd exactly — still safe since v < gcd (strict)
        # v=127 max, 127 < 128
        self.assertEqual(
            sizevars.simplify_with_ranges(FloorDiv(i0 + 6 * i1, 18), {i0: 6}),
            FloorDiv(6 * i1, 18),
        )
        # v range exceeds gcd — cannot simplify
        expr = FloorDiv(i0 + 128 * i1, 8192)
        self.assertEqual(
            sizevars.simplify_with_ranges(expr, {i0: 129}),
            expr,
        )

    def test_indexing_join(self):
        sizevars = SizeVarAllocator()
        i0 = sympy.Symbol("i0", integer=True)
        i1 = sympy.Symbol("i1", integer=True)
        i2 = sympy.Symbol("i2", integer=True)

        # join two ModularIndexing calls into one larger one when possible
        expr1 = ModularIndexing(i0, 1, 32) + 32 * ModularIndexing(i0, 32, 4)
        self.assertEqual(
            sizevars.simplify_with_ranges(expr1, {}), ModularIndexing(i0, 1, 128)
        )

        # it should also work with a scale
        self.assertEqual(
            sizevars.simplify_with_ranges(2 * expr1, {}),
            2 * ModularIndexing(i0, 1, 128),
        )

        # it should work when divisor is not 1
        expr2 = ModularIndexing(i0, 3, 32) + 32 * ModularIndexing(i0, 32 * 3, 4)
        simplified = sizevars.simplify_with_ranges(expr2, {})
        self.assertEqual(simplified, ModularIndexing(i0, 3, 128))
        self.assertEqual(expr2.subs({i0: 39485}), simplified.subs({i0: 39485}))

        # it should not happen in this case as the modulus is wrong
        expr3 = ModularIndexing(i0, 1, 30) + 32 * ModularIndexing(i0, 32, 4)
        self.assertEqual(sizevars.simplify_with_ranges(expr3, {}), expr3)

        # check that it also works with a modulus>1
        expr4 = ModularIndexing(i0, 10, i1) + i1 * ModularIndexing(i0, i1 * 10, i2)
        res0 = expr4.subs({i0: 24056, i1: 13, i2: 19})
        simplified = sizevars.simplify_with_ranges(expr4, {})
        res1 = simplified.subs({i0: 24056, i1: 13, i2: 19})
        self.assertEqual(res0, res1)
        self.assertEqual(simplified, ModularIndexing(i0, 10, i1 * i2))

        # and also works with an offset
        self.assertEqual(
            sizevars.simplify_with_ranges(expr4 + 10, {}),
            ModularIndexing(i0, 10, i1 * i2) + 10,
        )

        # works for ModularIndexing + FloorDiv
        expr5 = 197 * FloorDiv(i0, 197) + ModularIndexing(i0, 1, 197)
        simplified = sizevars.simplify_with_ranges(expr5, {})
        self.assertEqual(simplified, i0)
        self.assertEqual(expr5.subs({i0: 39485}), simplified.subs({i0: 39485}))

        # works with a scale
        self.assertEqual(
            sizevars.simplify_with_ranges(2 * expr5, {}),
            2 * i0,
        )

        # divisor != 1
        expr6 = 197 * FloorDiv(i0, 197 * 3) + ModularIndexing(i0, 3, 197)
        simplified = sizevars.simplify_with_ranges(expr6, {})
        self.assertEqual(simplified, FloorDiv(i0, 3))
        self.assertEqual(expr6.subs({i0: 39485}), simplified.subs({i0: 39485}))

        # terms without ModularIndexing or FloorDiv are left alone
        expr7 = expr1 + 7 * i1 + 3
        self.assertEqual(
            join_dimensions(expr7), ModularIndexing(i0, 1, 128) + 7 * i1 + 3
        )

        # the FloorDiv pattern can simplify away: FloorDiv(64 * i0, 64) is i0, so
        # the matching term has no FloorDiv
        expr8 = ModularIndexing(64 * i0, 1, 64, evaluate=False) + 64 * i0
        self.assertEqual(join_dimensions(expr8), 64 * i0)

    def test_modular_indexing_pairs_merged(self):
        sizevars = SizeVarAllocator()
        x = sympy.Symbol("x", integer=True, positive=True)
        a = 1024
        b = 32
        expr1 = ModularIndexing(x, 1, a)
        expr2 = ModularIndexing(expr1, 1, b)
        expected = ModularIndexing(x, 1, b)

        actual = sizevars.combine_modular_indexing_pairs(expr2)
        self.assertEqual(expected, actual)
        self.assertNotEqual(expr2, actual)

    def test_modular_indexing_pairs_not_merged(self):
        sizevars = SizeVarAllocator()
        x = sympy.Symbol("x", integer=True, positive=True)
        a = 1024
        b = 3  # pick a 'b' that we can not merge
        expr1 = ModularIndexing(x, 1, a)
        expr2 = ModularIndexing(expr1, 1, b)

        actual = sizevars.combine_modular_indexing_pairs(expr2)
        self.assertEqual(expr2, actual)
        self.assertNotEqual(ModularIndexing(x, 1, b), actual)

    def test_modular_indexing_symbolic_whole_period(self):
        w = sympy.Symbol("w", integer=True, positive=True)
        self.assertEqual(ModularIndexing(w, 1, w), 0)

    @parametrize("divisor", [2, 3])
    def test_modular_indexing_factored_period(self, divisor):
        s, x, y = sympy.symbols("s x y", integer=True, positive=True)
        expr = ModularIndexing(divisor * x * (s + 1) + y, divisor, s + 1)

        self.assertEqual(expr, ModularIndexing(y, divisor, s + 1))

    def test_modular_indexing_cancel_fractional_period(self):
        s, x = sympy.symbols("s x", integer=True, positive=True)
        expr = ModularIndexing(x * (s**2 + s) / 2, 1, s + 1)

        self.assertEqual(expr.subs({x: 1, s: 3}), 2)

    def test_modular_indexing_cancel_fractional_even_period(self):
        s = sympy.Symbol("s", integer=True, positive=True)
        e = sympy.Symbol("e", even=True, positive=True)
        expr = ModularIndexing(e * (s**2 + 2 * s + 1) / 18, 1, s + 1)

        self.assertEqual(expr.subs({s: 2, e: 2}), 1)

    def test_modular_indexing_fractional_period(self):
        w = sympy.Symbol("w", integer=True, positive=True)
        expr = ModularIndexing(w * (w + 1) / 2 + 1, 1, w)

        self.assertEqual(expr.subs(w, 4), 3)

    @parametrize("value", [2, 4, 22, 44])
    @parametrize("offset", [0, 1])
    def test_modular_indexing_fractional_even_period(self, value, offset):
        w = sympy.Symbol("w", integer=True, positive=True)
        e = sympy.Symbol("e", even=True, positive=True)
        expr = ModularIndexing(w * e / 22 + offset, 1, w)

        self.assertEqual(expr.subs({w: 22, e: value}), (value + offset) % 22)

    @parametrize("divisor", [1, 2])
    @parametrize("whole_period", [False, True])
    def test_modular_indexing_piecewise_base(self, divisor, whole_period):
        x = sympy.Symbol("x", integer=True, positive=True)
        scale = 1024 * divisor if whole_period else 1
        base = scale * sympy.Piecewise((x, x < 10), (x + 1, True))
        expr = ModularIndexing(base, divisor, 1024)

        self.assertEqual(expr.subs(x, 5), (scale * 5 // divisor) % 1024)
        self.assertEqual(expr.subs(x, 15), (scale * 16 // divisor) % 1024)

    def test_modular_indexing_piecewise_modulus(self):
        x = sympy.Symbol("x", integer=True, positive=True)
        modulus = sympy.Piecewise((x, x < 10), (x + 1, True)) + 1
        expr = ModularIndexing(x * modulus + 1, 1, modulus)

        self.assertEqual(expr.subs(x, 5), 1)
        self.assertEqual(expr.subs(x, 15), 1)

    def test_modular_indexing_positive(self):
        x = sympy.Symbol("x", integer=True, positive=True)
        expr = ModularIndexing(x, 1, 1024) - 1
        expr2 = abs(expr)

        self.assertNotEqual(expr2, expr)

    def test_expand_floor_div_skipped(self):
        sizevars = SizeVarAllocator()
        x = sympy.Symbol("x", integer=True, positive=True)
        y = sympy.Symbol("y", integer=True, positive=True)

        expr = FloorDiv(x, 2) + FloorDiv(y, 3)
        # The expression can not be simplified since there are multiple
        # FloorDiv. We return False in that case
        self.assertFalse(sizevars.expand_floor_div(expr))

    def test_expand_floor_div_applied(self):
        sizevars = SizeVarAllocator()
        x = sympy.Symbol("x", integer=True, positive=True)
        y = sympy.Symbol("y", integer=True, positive=True)

        expr = x * 5 + FloorDiv(y, 3)
        actual, denominator = sizevars.expand_floor_div(expr)
        self.assertNotEqual(expr, actual)
        expected = FloorDiv(x * 15 + y, 3)
        self.assertEqual(expected, FloorDiv(actual, denominator))

    def test_expand_floor_div_applied_symbolic_factor(self):
        sizevars = SizeVarAllocator()
        s = sympy.Symbol("s", integer=True, positive=True)
        x = sympy.Symbol("x", integer=True, positive=True)
        y = sympy.Symbol("y", integer=True, positive=True)

        expr = s * x + FloorDiv(y, 3)
        actual, denominator = sizevars.expand_floor_div(expr, (x, y))
        self.assertNotEqual(expr, actual)
        expected = FloorDiv(3 * s * x + y, 3)
        self.assertEqual(expected, FloorDiv(actual, denominator))

    def test_expand_floor_div_skipped_cross_tree_symbolic_factor(self):
        sizevars = SizeVarAllocator()
        s = sympy.Symbol("s", integer=True, positive=True)
        x = sympy.Symbol("x", integer=True, positive=True)
        y = sympy.Symbol("y", integer=True, positive=True)

        expr = s * x + FloorDiv(y, 3)
        self.assertFalse(sizevars.expand_floor_div(expr, (x,)))

    @unittest.skipUnless(HAS_GPU, "Need GPU for this test")
    def test_int8_unpack(self):
        @torch.compile
        def f(x):
            first_elements = x >> 4
            second_elements = x & 15
            unpacked = torch.stack([first_elements, second_elements], dim=-1).view(
                *x.size()[:-1], -1
            )
            return unpacked * 2

        x = torch.randint(0, 255, (2, 4096, 5504), dtype=torch.uint8, device=GPU_TYPE)

        triton_code = run_and_get_triton_code(f, x)
        # Make sure the 2 load uses simplified indexing rather than something like
        # tl.load(in_ptr0 + ((5504*x1) + (x0 // 2)),
        numel = 2 * x.numel()
        if V.choices.use_modular_indexing(GPU_TYPE, numel=numel, kind="view_pass"):
            self.assertEqual(2, triton_code.count("tl.load(in_ptr0 + (x2 // 2),"))
        else:
            # Where indices must be affine the stacked halves are realized and
            # multiplied in place by the same kernel, which iterates them as
            # [x1, x0] with x1 = xindex // 2.
            self.assertIn("x1 = xindex // 2", triton_code)
            self.assertEqual(2, triton_code.count("tl.load(in_ptr0 + (x1),"))
        if DO_PERF_TEST:
            ms = benchmarker.benchmark_gpu(lambda: f(x))
            print(f"{ms=:.03f}")

    @unittest.skipUnless(HAS_GPU, "Need GPU for this test")
    def test_int8_unpack_dynamic_shape(self):
        @torch.compile(dynamic=True)
        def f(x):
            first_elements = x >> 4
            second_elements = x & 15
            unpacked = torch.stack([first_elements, second_elements], dim=-1).view(
                *x.size()[:-1], -1
            )
            return unpacked * 2

        x = torch.randint(0, 255, (2, 16, 32), dtype=torch.uint8, device=GPU_TYPE)

        triton_code = run_and_get_triton_code(f, x)
        # Dynamic shape coefficients should still be coalesced through the
        # pointwise-cat view instead of loading from s*x1 + x0//2.
        numel = 2 * x.numel()
        if V.choices.use_modular_indexing(GPU_TYPE, numel=numel, kind="view_pass"):
            self.assertEqual(2, triton_code.count("tl.load(in_ptr0 + (x2 // 2),"))

    @unittest.skipUnless(HAS_GPU, "Need GPU for this test")
    def test_floordiv_div_sympy_is_integer_bug(self):
        def foo(arg0, arg1, arg2, arg3, arg4, sentinel):
            t0 = arg0
            t1 = t0.reshape((28, 24, 3, 127))
            t2 = t1.var(dim=2)
            t3 = arg1
            t4 = arg2
            t5 = torch.nn.functional.embedding(
                torch.clamp(t3, 0, t4.size(0) - 1).to(torch.long), t4
            )
            t6 = arg3
            t7 = torch.nn.functional.pad(t6, [0, 1], mode="constant", value=0.0)
            t8 = arg4
            t9 = t8.sum(dim=1)
            t10 = torch.baddbmm(t5, t7, t9)
            t11 = torch.cat([t2, t10], dim=0)
            output = t11 + sentinel
            return output

        arg0 = torch.rand(
            [36, 7112, 1, 1], dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True
        )
        arg1 = torch.randint(0, 512, [30, 24], dtype=torch.int64, device=GPU_TYPE)
        arg2 = torch.rand(
            [512, 127], dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True
        )
        arg3 = torch.rand(
            [30, 24, 15], dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True
        )
        arg4 = torch.rand(
            [30, 4, 16, 127], dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True
        )
        sentinel = torch.tensor(
            0.0, dtype=torch.bfloat16, device=GPU_TYPE, requires_grad=True
        )
        compiled_foo = torch.compile(foo, fullgraph=True, dynamic=True)
        out_compiled = compiled_foo(arg0, arg1, arg2, arg3, arg4, sentinel)
        out_compiled.sum().backward()

    @unittest.skipUnless(HAS_CPU, "requires CPU")
    def test_bool_minimum_maximum_index_propagation(self):
        def foo(x):
            thresh = torch.nn.functional.threshold(x, 6.08522335982976, -0.05932757)
            eq = torch.eq(thresh, x)
            empty = torch.empty_like(eq)
            return torch.minimum(empty, empty), torch.maximum(empty, empty)

        x = torch.randn([32], dtype=torch.float64)
        compiled_foo = torch.compile(foo, backend="inductor")
        with torch.no_grad():
            out_min, out_max = compiled_foo(x)
        self.assertEqual(out_min.dtype, torch.bool)
        self.assertEqual(out_max.dtype, torch.bool)
        self.assertEqual(out_min.shape, x.shape)
        self.assertEqual(out_max.shape, x.shape)


class ExprPrinterTests(InductorTestCase):
    def test_print_pow(self):
        s1 = sympy.Symbol("foo", integer=True)
        s2 = sympy.Symbol("bar", integer=True)

        common_cases = [
            # expr, result
            # Test Pow directly.
            (
                sympy.Pow(s1 + s2, 0),
                lambda _, L: f"1{L}",
            ),  # note: simplified before _print_Pow
        ]

        gpu_cases = common_cases + [
            (sympy.Pow(s1 + s2, 2), lambda c, L: "(bar + foo)*(bar + foo)")
        ]
        cpu_cases = common_cases + [
            (
                sympy.Pow(s1 + s2, 2),
                lambda c, L: "static_cast<int64_t>((bar + foo)*(bar + foo))",
            )
        ]
        for expr, result in gpu_cases:
            self.assertEqual(texpr(expr), result(1, ""))
            self.assertEqual(pexpr(expr), result(1, ""))
        for expr, result in cpu_cases:
            self.assertEqual(
                cexpr(expr),
                result(1.0, "LL")
                if sys.platform in ["darwin", "win32"]
                else result(1.0, "L"),
            )  # 1.0 for FP div

    def test_print_floor(self):
        for integer in [True, False]:
            s1 = sympy.Symbol("s1", integer=integer)
            expr = sympy.floor(s1 / 2)
            if integer:
                self.assertEqual(pexpr(expr), "math.floor((1/2)*s1)")
                self.assertEqual(
                    cexpr(expr), "static_cast<int64_t>(std::floor((1.0/2.0)*s1))"
                )
            else:
                self.assertExpectedInline(pexpr(expr), """math.floor((1/2)*s1)""")
                self.assertExpectedInline(
                    texpr(expr),
                    """triton_helpers.rounding_to_int((1/2)*s1, tl.int64, 'floor')""",
                )
                self.assertExpectedInline(cexpr(expr), """std::floor((1.0/2.0)*s1)""")

    def test_print_ceil(self):
        for integer in [True, False]:
            s1 = sympy.Symbol("s1", integer=integer)
            expr = sympy.ceiling(s1 / 2)
            if integer:
                self.assertExpectedInline(pexpr(expr), """math.ceil((1/2)*s1)""")
                self.assertExpectedInline(
                    cexpr(expr), """static_cast<int64_t>(std::ceil((1.0/2.0)*s1))"""
                )
            else:
                self.assertExpectedInline(pexpr(expr), """math.ceil((1/2)*s1)""")
                self.assertExpectedInline(cexpr(expr), """std::ceil((1.0/2.0)*s1)""")

    def test_print_round(self):
        expr = RoundToInt(sympy.Symbol("x", integer=True) / 2)
        self.assertExpectedInline(pexpr(expr), """round((1/2)*x)""")
        self.assertExpectedInline(cexpr(expr), """std::lrint((1.0/2.0)*x)""")
        self.assertExpectedInline(
            texpr(expr), """libdevice.llrint((1/2)*x).to(tl.int64)"""
        )

    def test_print_nan(self):
        expr = sympy.nan
        self.assertExpectedInline(pexpr(expr), """math.nan""")
        self.assertExpectedInline(
            cexpr(expr), """std::numeric_limits<double>::quiet_NaN()"""
        )

    def test_print_infinity(self):
        expr = sympy.oo
        self.assertExpectedInline(pexpr(expr), """math.inf""")
        self.assertExpectedInline(
            cexpr(expr),
            """std::numeric_limits<double>::infinity()""",
        )

    def test_print_negative_infinity(self):
        expr = -sympy.oo
        self.assertExpectedInline(pexpr(expr), """-math.inf""")
        self.assertExpectedInline(
            cexpr(expr),
            """-std::numeric_limits<double>::infinity()""",
        )

    def test_print_integer(self):
        expr = sympy.S((-1) << 63)
        self.assertExpectedInline(cexpr(expr), f"""(-1{LONG_SUFFIX} << 63)""")

        expr = sympy.S(((-1) << 63) - 1)
        with self.assertRaises(OverflowError):
            cexpr(expr)

        expr = sympy.S(1 << 63)
        with self.assertRaises(OverflowError):
            cexpr(expr)

    def test_print_mod(self):
        x = sympy.Symbol("x", integer=True)
        expr = Mod(x - 1, 2)
        self.assertExpectedInline(pexpr(expr), """((-1) + x) % 2""")
        self.assertExpectedInline(
            cexpr(expr), f"""((-1{LONG_SUFFIX}) + x) % 2{LONG_SUFFIX}"""
        )
        self.assertExpectedInline(texpr(expr), """((-1) + x) % 2""")

        expr = (x - 10) % x
        self.assertExpectedInline(pexpr(expr), """(-10) % x""")
        self.assertExpectedInline(cexpr(expr), f"""(-10{LONG_SUFFIX}) % x""")
        self.assertExpectedInline(texpr(expr), """(-10) % x""")

    def test_print_mod_index(self):
        x = sympy.Symbol("x", integer=True)
        ks = sympy.Symbol("ks", integer=True)
        expr = ModularIndexing(x - 10, ks, ks)
        self.assertExpectedInline(pexpr(expr), """((((-10) + x) // ks) % ks)""")
        self.assertExpectedInline(
            cexpr(expr),
            """(static_cast<int64_t>(c10::div_floor_integer("""
            f"""static_cast<int64_t>((-10{LONG_SUFFIX}) + x), static_cast<int64_t>(ks))) % static_cast<int64_t>(ks))""",
        )
        self.assertExpectedInline(texpr(expr), """((((-10) + x) // ks) % ks)""")

    def test_print_python_mod(self):
        x = sympy.Symbol("x", integer=True)
        expr = PythonMod(x - 10, x)
        self.assertExpectedInline(pexpr(expr), """((-10) + x) % x""")
        self.assertExpectedInline(
            cexpr(expr), f"""c10::div_mod((-10{LONG_SUFFIX}) + x, x)"""
        )
        self.assertExpectedInline(
            texpr(expr), """triton_helpers.remainder_integer((-10) + x, x)"""
        )

    @parametrize("ndigits", [-1, 0, 1])
    def test_print_round_decimal(self, ndigits):
        expr = RoundDecimal(sympy.Symbol("x", integer=True) / 2, ndigits)
        self.assertEqual(pexpr(expr), f"round((1/2)*x, {ndigits})")
        self.assertEqual(
            cexpr(expr),
            f"static_cast<double>(std::nearbyint(1e{ndigits} * ((1.0/2.0)*x)) * 1e{-ndigits})",
        )
        self.assertEqual(
            texpr(expr),
            f"libdevice.nearbyint(1e{ndigits} * ((1/2)*x)) * 1e{-ndigits}",
        )

    def test_print_floor_div(self):
        s1 = sympy.Symbol("s1", integer=True)
        s2 = sympy.Symbol("s2", integer=True)
        expr = FloorDiv(s1, s2)
        self.assertEqual(pexpr(expr), "s1 // s2")
        self.assertEqual(
            cexpr(expr),
            "c10::div_floor_integer(static_cast<int64_t>(s1), static_cast<int64_t>(s2))",
        )

        s1 = sympy.Symbol("s1", integer=True)
        s2 = sympy.S(-1)
        expr = FloorDiv(s1, s2)
        self.assertEqual(pexpr(expr), "(-1)*s1")
        self.assertEqual(
            cexpr(expr),
            "(-1LL)*s1"
            if sys.platform
            in [
                "darwin",
                "win32",
            ]
            else "(-1L)*s1",
        )

        s0 = sympy.Symbol("s0", integer=True)
        s2 = sympy.S(2)
        expr = FloorDiv(s0 + 1, s2)
        self.assertEqual(pexpr(expr), "(1 + s0) // 2")
        self.assertEqual(str(expr), "((s0 + 1)//2)")

    def test_print_Min_Max(self):
        cases = (
            (sympy.Min, "min", "<"),
            (sympy.Max, "max", ">"),
        )
        for f, s, cmp in cases:
            x = sympy.Symbol("x", integer=True)
            expr = f(-2, x)
            self.assertEqual(
                texpr(expr), f"((-2) * ((-2) {cmp}= (x)) + (x) * ((x) {cmp} (-2)))"
            )
            self.assertEqual(
                cexpr(expr),
                f"std::{s}(static_cast<int64_t>(-2LL), static_cast<int64_t>(x))"
                if sys.platform in ["darwin", "win32"]
                else f"std::{s}(static_cast<int64_t>(-2L), static_cast<int64_t>(x))",
            )

            expr = f(x, 2 * x, 3 * x)
            self.assertEqual(
                texpr(expr),
                f"((x) * ((x) {cmp}= (((2*x) * ((2*x) {cmp}= (3*x)) + (3*x) * ((3*x) {cmp} (2*x))))) + (((2*x) * ((2*x) {cmp}= (3*x)) + (3*x) * ((3*x) {cmp} (2*x)))) * ((((2*x) * ((2*x) {cmp}= (3*x)) + (3*x) * ((3*x) {cmp} (2*x)))) {cmp} (x)))",
            )
            self.assertEqual(
                cexpr(expr),
                f"std::{s}<int64_t>({{x, 2LL*x, 3LL*x}})"
                if sys.platform in ["darwin", "win32"]
                else f"std::{s}<int64_t>({{x, 2L*x, 3L*x}})",
            )


instantiate_parametrized_tests(ExprPrinterTests)


class TestIndexConstOverflowInt32(InductorTestCase):
    """Tests for the constant-offset check in
    ``SIMDKernelFeatures.any_index_expr_overflows_int32`` (index evaluated at
    the origin)."""

    def make_feats(self, indices):
        # Bypass __init__ (needs V.graph) and shadow scheduler_nodes().
        deps = [MemoryDep(f"buf{i}", idx, (), ()) for i, idx in enumerate(indices)]
        node = types.SimpleNamespace(
            read_writes=types.SimpleNamespace(reads=deps, writes=[])
        )
        feats = SIMDKernelFeatures.__new__(SIMDKernelFeatures)
        feats.scheduler_nodes = lambda: [node]
        feats.indexing_node_schedule = [node]
        return feats

    def check(self, indices):
        return self.make_feats(indices).any_index_expr_overflows_int32()

    def test_production_constant_detected(self):
        x0, x1 = sympy.symbols("x0 x1", integer=True)
        expr = sympy.Integer(-2_779_057_358) + x0 + 310 * x1
        self.assertTrue(self.check([expr]))

    def test_small_constant_not_flagged(self):
        x0, x1 = sympy.symbols("x0 x1", integer=True)
        expr = sympy.Integer(-1_000_000) + x0 + 310 * x1
        self.assertFalse(self.check([expr]))

    def test_boundary_at_int32_limits(self):
        # int32 range is asymmetric: [-2**31, 2**31 - 1].
        x0 = sympy.Symbol("x0", integer=True)
        self.assertFalse(self.check([sympy.Integer(2**31 - 1) + x0]))
        self.assertFalse(self.check([sympy.Integer(-(2**31)) + x0]))

    def test_boundary_just_outside_int32_limits(self):
        x0 = sympy.Symbol("x0", integer=True)
        self.assertTrue(self.check([sympy.Integer(2**31) + x0]))
        self.assertTrue(self.check([sympy.Integer(-(2**31) - 1) + x0]))

    def test_pure_constant_expression(self):
        self.assertTrue(self.check([sympy.Integer(-(2**31) - 10)]))
        self.assertFalse(self.check([sympy.Integer(0)]))

    def test_any_offender_triggers_detection(self):
        x0 = sympy.Symbol("x0", integer=True)
        good = sympy.Integer(42) + x0
        bad = sympy.Integer(-(2**31) - 1) + x0
        self.assertTrue(self.check([good, bad]))


class TestIndexExprUpperBounds(InductorTestCase):
    """Tests for the variable-scaled bound check in
    ``SIMDKernelFeatures.any_index_expr_overflows_int32``, which bounds the
    addressing expression over each loop variable's iteration range (catching
    fused `V * x0` terms while letting a stride on a size-1 dim drop out)."""

    def make_feats(self, deps):
        node = types.SimpleNamespace(
            read_writes=types.SimpleNamespace(reads=deps, writes=[])
        )
        feats = SIMDKernelFeatures.__new__(SIMDKernelFeatures)
        feats.scheduler_nodes = lambda: [node]
        feats.indexing_node_schedule = [node]
        return feats

    def dep(self, index, var_names, sizes):
        return MemoryDep("buf", index, tuple(var_names), tuple(sizes))

    def check(self, deps):
        return self.make_feats(deps).any_index_expr_overflows_int32()

    def test_chunked_cross_buffer_overflow_caught(self):
        # `V * x0 + i`: per-chunk stride V over the fused numel overflows int32
        # even though no single buffer's storage does.
        x0, i = sympy.symbols("x0 i", integer=True)
        dep = self.dep(410_000_000 * x0 + i, [x0, i], [16384, 128])
        self.assertTrue(self.check([dep]))

    def test_in_range_index_not_flagged(self):
        # stride 16 over numel 4M stays within int32.
        x0 = sympy.Symbol("x0", integer=True)
        dep = self.dep(16 * x0, [x0], [4_000_000])
        self.assertFalse(self.check([dep]))

    def test_stride_on_size_one_dim_drops_out(self):
        # Layout shape=(1, 1M), stride=(1M, 1): the large stride multiplies a
        # size-1 dim and must not force int64 (the Option A false positive).
        d0, d1 = sympy.symbols("d0 d1", integer=True)
        dep = self.dep(1_000_000 * d0 + d1, [d0, d1], [1, 1_000_000])
        self.assertFalse(self.check([dep]))

    def test_symbolic_size_skipped(self):
        # Dynamic dims are covered by the storage-size check; the precise bound
        # skips them rather than flagging or crashing on a symbolic size.
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        d0 = sympy.Symbol("d0", integer=True)
        dep = self.dep(1_000_000_000_000 * d0, [d0], [s0])
        self.assertFalse(self.check([dep]))

    def test_uses_indexing_schedule(self):
        x0 = sympy.Symbol("x0", integer=True)
        regular = self.make_feats([self.dep(x0, [x0], [2])])
        overflow = types.SimpleNamespace(
            read_writes=types.SimpleNamespace(
                reads=[self.dep(2**31 + x0, [x0], [2])], writes=[]
            )
        )
        regular.indexing_node_schedule = [overflow]
        self.assertTrue(regular.any_index_expr_overflows_int32())


class TestEvaluateMinMax(InductorTestCase):
    def test_evaluate_min_multiple(self):
        """min(u0, k*u0) resolves via GCD: gcd(u0, k*u0)=u0.
        UNSOUND: if u0 < 0 (e.g. u0=-1) true min is 10*u0=-10, not -1."""
        sizevars = SizeVarAllocator()
        u0 = sizevars.shape_env.create_unbacked_symint().node.expr
        self.assertEqual(sizevars.evaluate_min(u0, 10 * u0), u0)
        self.assertEqual(sizevars.evaluate_min(10 * u0, u0), u0)
        self.assertEqual(sizevars.evaluate_max(u0, 10 * u0), 10 * u0)

    def test_evaluate_max_concrete(self):
        """works with concrete values even when negative.  Sound."""
        sizevars = SizeVarAllocator()
        self.assertEqual(sizevars.evaluate_max(-5, 3), 3)
        self.assertEqual(sizevars.evaluate_min(-5, 3), -5)

    def test_evaluate_min_product_gcd(self):
        """evaluate_min(u0, u0*u1) resolves via GCD fallback: gcd(u0, u0*u1)=u0.
        UNSOUND: when u1=0 the true min is 0, not u0; when u0<0 ordering inverts."""
        sizevars = SizeVarAllocator()
        u0 = sizevars.shape_env.create_unbacked_symint().node.expr
        u1 = sizevars.shape_env.create_unbacked_symint().node.expr
        self.assertEqual(sizevars.evaluate_min(u0, u0 * u1), u0)

    def test_evaluate_min_product_with_both_gt_gcd(self):
        """evaluate_min(u0, u0*u1) with u0>0, u1>0 resolves via GCD.
        Sound: u1>=1 guarantees u0*u1 >= u0."""
        sizevars = SizeVarAllocator()
        u0 = sizevars.shape_env.create_unbacked_symint().node.expr
        u1 = sizevars.shape_env.create_unbacked_symint().node.expr
        sizevars.check(sympy.Gt(u0, 0))
        sizevars.check(sympy.Gt(u1, 0))
        self.assertEqual(sizevars.evaluate_min(u0, u0 * u1), u0)

    def test_guard_or_false_le_unbacked_symint_with_check(self):
        """guard_or_false(Le(u0, k*u0)) resolves after constraining u0 >= 0."""
        sizevars = SizeVarAllocator()
        u0 = sizevars.shape_env.create_unbacked_symint().node.expr
        sizevars.check(sympy.Ge(u0, 0))
        # Le(u0, 10*u0) => 9*u0 >= 0, provable with u0 >= 0
        self.assertTrue(sizevars.guard_or_false(sympy.Le(u0, 10 * u0)))
        # Le(10*u0, u0) => -9*u0 >= 0 => u0 <= 0, not provable with u0 >= 0
        self.assertFalse(sizevars.guard_or_false(sympy.Le(10 * u0, u0)))
        # Lt(u0, 10*u0) => 9*u0 > 0 => u0 > 0, not provable (u0 could be 0)
        self.assertFalse(sizevars.guard_or_false(sympy.Lt(u0, 10 * u0)))


class TestPrecomputedSizeHinting(InductorTestCase):
    """Tests for optimization_hint and guarding_hint_or_throw with PRECOMPUTED_SIZE symbols."""

    def test_optimization_hint_with_precomputed_size(self):
        """Test that optimization_hint correctly resolves PRECOMPUTED_SIZE symbols.

        When a complex expression is replaced with a precomputed size symbol (ps0, ps1, etc.),
        optimization_hint must use inv_precomputed_replacements to resolve the symbol
        back to its original expression before computing the hint.
        """
        sizevars = SizeVarAllocator()

        # Create a backed symbol with a concrete hint value
        s0 = sizevars.shape_env.create_symbol(168, source=ConstantSource("s0"))
        sizevars.shape_env.var_to_val[s0] = sympy.Integer(168)
        sizevars.backed_var_to_val[s0] = sympy.Integer(168)

        # Create a complex expression that would be precomputed
        complex_expr = s0 * 8  # Should evaluate to 168 * 8 = 1344

        # Register the expression as a precomputed size (simulating what Inductor does)
        ps_symbol = sizevars.lookup_precomputed_size(complex_expr)

        # Verify the precomputed symbol was created
        self.assertIn(complex_expr, sizevars.precomputed_replacements)
        self.assertIn(ps_symbol, sizevars.inv_precomputed_replacements)

        # Test optimization_hint resolves the ps symbol correctly
        hint = sizevars.optimization_hint(ps_symbol)
        expected = 168 * 8  # The concrete value of s0 * 8
        self.assertEqual(hint, expected)

    def test_guarding_hint_or_throw_with_precomputed_size(self):
        """Test that guarding_hint_or_throw correctly resolves PRECOMPUTED_SIZE symbols."""
        sizevars = SizeVarAllocator()

        # Create a backed symbol with a concrete hint value
        s0 = sizevars.shape_env.create_symbol(42, source=ConstantSource("s0"))
        sizevars.shape_env.var_to_val[s0] = sympy.Integer(42)
        sizevars.backed_var_to_val[s0] = sympy.Integer(42)

        # Create a complex expression
        complex_expr = s0 * 2

        # Register as precomputed size
        ps_symbol = sizevars.lookup_precomputed_size(complex_expr)

        # Test guarding_hint_or_throw resolves correctly
        hint = sizevars.guarding_hint_or_throw(ps_symbol)
        expected = 42 * 2
        self.assertEqual(hint, expected)

    def test_optimization_hint_with_expression_containing_precomputed_size(self):
        """Test optimization_hint with an expression that contains a PRECOMPUTED_SIZE symbol."""
        sizevars = SizeVarAllocator()

        # Create a backed symbol
        s0 = sizevars.shape_env.create_symbol(10, source=ConstantSource("s0"))
        sizevars.shape_env.var_to_val[s0] = sympy.Integer(10)
        sizevars.backed_var_to_val[s0] = sympy.Integer(10)

        # Register s0 * 5 as precomputed (ps0 = 50)
        ps_symbol = sizevars.lookup_precomputed_size(s0 * 5)

        # Create an expression using the precomputed symbol: ps0 + 3
        expr = ps_symbol + 3

        # optimization_hint should resolve ps0 -> s0*5 -> 50, then add 3 -> 53
        hint = sizevars.optimization_hint(expr)
        self.assertEqual(hint, 53)

    def test_optimization_hint_overrides_replaced_symbol(self):
        """An override of a symbol also applies to a symbol the shape env has since
        replaced with an expression of it."""
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        shape_env = ShapeEnv()
        a, b = (
            shape_env.create_symbol(
                v, ConstantSource(n), dynamic_dim=DimDynamic.DYNAMIC
            )
            for n, v in (("a", 64), ("b", 65))
        )
        shape_env.evaluate_expr(sympy.Eq(a, b - 1))
        ((replaced, expr),) = shape_env.replacements.items()
        (canonical,) = expr.free_symbols
        sizevars = SizeVarAllocator(shape_env)
        with sizevars.optimization_hint_overrides({canonical: 1000}):
            self.assertEqual(
                sizevars.optimization_hint(replaced), int(expr.subs(canonical, 1000))
            )


class TestHintDisproves(InductorTestCase):
    """Tests for hint-disproves fast-path in statically_known_true."""

    def test_hint_disproves_false_claim(self):
        """If the hint says the expression is False, statically_known_true
        should return False without expensive sympy reasoning."""
        sizevars = SizeVarAllocator()
        s0 = sizevars.shape_env.create_symbol(10, source=ConstantSource("s0"))
        sizevars.backed_var_to_val[s0] = sympy.Integer(10)

        # s0 < 5 is False when s0=10
        self.assertFalse(sizevars.statically_known_true(s0 < 5))

    def test_hint_does_not_prove_true_claim(self):
        """If the hint says True, statically_known_true should not
        short-circuit — it must fall through to full reasoning."""
        sizevars = SizeVarAllocator()
        s0 = sizevars.shape_env.create_symbol(10, source=ConstantSource("s0"))
        sizevars.backed_var_to_val[s0] = sympy.Integer(10)

        # s0 > 5 is True for hint=10, but not provably universal
        # (statically_known_true may or may not return True depending
        # on range info — we just verify it doesn't crash)
        sizevars.statically_known_true(s0 > 5)

    def test_hint_disproves_with_complex_expr(self):
        """Hint fast-path works on multi-symbol expressions."""
        sizevars = SizeVarAllocator()
        s0 = sizevars.shape_env.create_symbol(160, source=ConstantSource("s0"))
        s1 = sizevars.shape_env.create_symbol(200, source=ConstantSource("s1"))
        sizevars.backed_var_to_val[s0] = sympy.Integer(160)
        sizevars.backed_var_to_val[s1] = sympy.Integer(200)

        # (s0 + s1) < 100 is False when hints sum to 360
        self.assertFalse(sizevars.statically_known_true((s0 + s1) < 100))


class TestWideExpressionThresholds(InductorTestCase):
    """Verify that safe_gcd / free-symbols thresholds only affect WIDE
    expressions.  Small expressions must still get full simplification."""

    def test_safe_gcd_small_expressions(self):
        from torch.utils._sympy.functions import safe_gcd

        a, b, c = sympy.symbols("a b c", integer=True, positive=True)
        self.assertEqual(safe_gcd(a + b + c, 3), sympy.gcd(a + b + c, 3))
        self.assertEqual(safe_gcd(a * b, a), sympy.gcd(a * b, a))

    def test_safe_gcd_wide_expressions_use_fallback(self):
        from torch.utils._sympy.functions import safe_gcd, simple_floordiv_gcd

        syms = sympy.symbols(" ".join(f"s{i}" for i in range(30)), integer=True)
        wide = sum(syms)
        self.assertEqual(safe_gcd(wide, 160), simple_floordiv_gcd(wide, 160))

    def test_is_multiple_of_structural_rules_on_wide(self):
        sizevars = SizeVarAllocator()
        syms = sympy.symbols(" ".join(f"s{i}" for i in range(30)), integer=True)
        wide = sum(syms)
        # Rule 2 (Mul): const * wide_expr divisible by const
        self.assertTrue(sizevars._is_multiple_of(4096 * wide, 4096))
        self.assertTrue(sizevars._is_multiple_of(160 * wide, 32))
        # Rule 2 (Mul): wide_expr * other_const divisible by other_const
        self.assertTrue(sizevars._is_multiple_of(wide * 256, 256))
        self.assertTrue(sizevars._is_multiple_of(wide * 256, 64))
        # Rule 2 (Mul): nested — 4096 * (wide + 1) divisible by 4096
        self.assertTrue(sizevars._is_multiple_of(4096 * (wide + 1), 4096))
        # Rule 2 (Mul): wide * a * b divisible by a*b
        self.assertTrue(sizevars._is_multiple_of(wide * 12 * 8, 96))
        # Rule 4 (FloorDiv): FloorDiv(wide * 160, 160) divisible by 1
        self.assertTrue(sizevars._is_multiple_of(FloorDiv(wide * 160, 160), 1))
        # statically_known_multiple_of: symbolic self-division
        self.assertTrue(sizevars.statically_known_multiple_of(wide, wide))
        self.assertTrue(sizevars.statically_known_multiple_of(wide * 4, wide * 4))

    def test_remove_zero_terms_still_works_small(self):
        sizevars = SizeVarAllocator()
        i0 = sympy.Symbol("i0", integer=True, nonneg=True)
        i1 = sympy.Symbol("i1", integer=True, nonneg=True)
        result = sizevars.simplify_with_ranges(FloorDiv(i0 + 128 * i1, 8192), {i0: 128})
        self.assertEqual(result, FloorDiv(128 * i1, 8192))

    def test_modular_indexing_simplification_small(self):
        i0 = sympy.Symbol("i0", integer=True, nonnegative=True)
        i1 = sympy.Symbol("i1", integer=True, nonnegative=True)
        self.assertEqual(
            ModularIndexing(i0 + i1 * 10, 1, 10),
            ModularIndexing(i0, 1, 10),
        )

    def test_statically_known_multiple_of_equality(self):
        sizevars = SizeVarAllocator()
        syms = sympy.symbols(" ".join(f"s{i}" for i in range(30)), integer=True)
        wide = sum(syms)
        self.assertTrue(sizevars.statically_known_multiple_of(wide, wide))

    def test_statically_known_multiple_of_factorable_add_floordiv(self):
        sizevars = SizeVarAllocator()
        s52, s97 = sympy.symbols("s52 s97", integer=True, positive=True)
        k = FloorDiv(s97, s52)
        denominator = s52 * k + k
        numerator = 128 * s52 * k + 128 * k

        self.assertTrue(sizevars.statically_known_multiple_of(numerator, denominator))

    def test_wide_modular_indexing_not_decomposed(self):
        """ModularIndexing with a wide base should not enter the per-term
        simplification loop (its result would feed into sympy.expand which
        has combinatorial cost on wide Add expressions)."""
        syms = sympy.symbols(" ".join(f"s{i}" for i in range(40)), integer=True)
        wide = sum(syms) + 138560
        result = ModularIndexing(wide, 160, 930)
        # Wide base should be left unsimplified
        self.assertIsInstance(result, ModularIndexing)
        self.assertEqual(result.args[0], wide)

    def test_wide_simplify_with_ranges(self):
        """simplify_with_ranges on expressions containing wide shapes
        should still return a valid expression (not hang or error)."""
        sizevars = SizeVarAllocator()
        syms = sympy.symbols(" ".join(f"s{i}" for i in range(40)), integer=True)
        wide = sum(syms)
        i0 = sympy.Symbol("i0", integer=True)
        expr = ModularIndexing(wide, 1, 160) + 160 * FloorDiv(wide, 160)
        result = sizevars.simplify_with_ranges(expr, {i0: 10})
        self.assertIsInstance(result, sympy.Basic)


class TestOptimizationHintZeroDivision(InductorTestCase):
    """Test that optimization_hint handles ZeroDivisionError from ModularIndexing with zero-valued unbacked symbols."""

    def test_modular_indexing_with_zero_divisor(self):
        sizevars = SizeVarAllocator()
        u0 = sizevars.shape_env.create_unbacked_symint().node.expr
        u1 = sizevars.shape_env.create_unbacked_symint().node.expr

        # u0 + 1 ensures base != 0 after substitution; u1 is the divisor.
        # With fallback=0: u0->0, u1->0, so (0+1) // 0 -> ZeroDivisionError.
        # optimization_hint catches ZeroDivisionError and returns fallback.
        expr = ModularIndexing(u0 + 1, u1, 4)
        hint = sizevars.optimization_hint(expr, fallback=0)
        self.assertEqual(hint, 0)

    def test_floor_div_with_zero_divisor(self):
        """optimization_hint should not crash when FloorDiv has an unbacked
        symbol as divisor that gets substituted with 0."""
        sizevars = SizeVarAllocator()
        u0 = sizevars.shape_env.create_unbacked_symint().node.expr
        u1 = sizevars.shape_env.create_unbacked_symint().node.expr

        # With fallback=0: u0->0, u1->0, FloorDiv(0+1, 0) -> ZeroDivisionError.
        # optimization_hint catches ZeroDivisionError and returns fallback.
        expr = FloorDiv(u0 + 1, u1)
        hint = sizevars.optimization_hint(expr, fallback=0)
        self.assertEqual(hint, 0)

    def test_modular_indexing_zero_divisor_nonzero_fallback(self):
        """When fallback is nonzero, the hint should still not crash."""
        sizevars = SizeVarAllocator()
        u0 = sizevars.shape_env.create_unbacked_symint().node.expr
        u1 = sizevars.shape_env.create_unbacked_symint().node.expr

        # With fallback=8192: u0->8192, u1->8192
        # (8192+1) // 8192 = 1, 1 % 4 = 1
        expr = ModularIndexing(u0 + 1, u1, 4)
        hint = sizevars.optimization_hint(expr, fallback=8192)
        self.assertEqual(hint, 1)


class TestOptimizationHintWideUnbackedSubstitution(InductorTestCase):
    """Tests for bounded unbacked replacement canonicalization in optimization_hint."""

    def test_expression_replacements_still_apply_for_small_expr(self):
        sizevars = SizeVarAllocator()
        shape_env = sizevars.shape_env
        u0 = shape_env.create_unbacked_symint().node.expr
        u1 = shape_env.create_unbacked_symint().node.expr
        shape_env.deferred_runtime_asserts.setdefault(u1, []).append(
            SimpleNamespace(expr=sympy.Eq(u1 + 1, u0 + 2))
        )

        self.assertEqual(sizevars.optimization_hint(u0 + 2, fallback=0), 1)

    def test_expression_replacements_precede_symbol_replacements(self):
        sizevars = SizeVarAllocator()
        shape_env = sizevars.shape_env
        u0 = shape_env.create_unbacked_symint().node.expr
        u1 = shape_env.create_unbacked_symint().node.expr
        u2 = shape_env.create_unbacked_symint().node.expr
        shape_env.guard_or_defer_runtime_assert(sympy.Eq(u0, u1), "u0 == u1")
        shape_env.guard_or_defer_runtime_assert(sympy.Eq(u1 + 1, u2), "u1 + 1 == u2")

        self.assertEqual(
            sizevars.optimization_hint(u1 + 1, fallback=0),
            sizevars.optimization_hint(u2, fallback=0),
        )

    def test_wide_expression_skips_expensive_expr_subs(self):
        sizevars = SizeVarAllocator()
        shape_env = sizevars.shape_env
        unbacked = [shape_env.create_unbacked_symint().node.expr for _ in range(128)]
        for i, sym in enumerate(unbacked[1:], start=1):
            shape_env.deferred_runtime_asserts.setdefault(sym, []).append(
                SimpleNamespace(expr=sympy.Eq(sym + 1, unbacked[0] + i + 1))
            )

        expr = sum((i + 1) * sym for i, sym in enumerate(unbacked))

        def fail_subs(*args, **kwargs):
            raise AssertionError("wide optimization_hint should avoid sympy subs")

        with unittest.mock.patch.object(sympy.Basic, "subs", fail_subs):
            self.assertEqual(sizevars.optimization_hint(expr, fallback=0), 0)

    def test_hint_respects_symbolic_upper_bound_assert(self):
        # A reducing slice x[u0:] is sized s0 - u0. The invariant u0 <= s0 lives
        # only in deferred_runtime_asserts, not var_to_range (which keeps the loose
        # [0, fallback]). optimization_hint must honor it so u0 is capped at s0's
        # hint rather than the generic fallback; otherwise s0 - u0 hints negative
        # (16 - fallback) and overflows downstream allocations such as the AOTI
        # autotuning example tensors.
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.symbolic_shapes import DimDynamic

        sizevars = SizeVarAllocator()
        shape_env = sizevars.shape_env
        s0 = shape_env.create_symbol(
            16,
            source=ConstantSource("__test_s0"),
            dynamic_dim=DimDynamic.DYNAMIC,
            constraint_dim=None,
        )
        u0 = shape_env.create_unbacked_symint().node.expr
        shape_env.guard_or_defer_runtime_assert(u0 <= s0, "u0 <= s0")

        self.assertLessEqual(sizevars.optimization_hint(u0, fallback=1024), 16)
        self.assertGreaterEqual(sizevars.optimization_hint(s0 - u0, fallback=1024), 0)


@instantiate_parametrized_tests
class ReductionInvariantIndexingTests(InductorTestCase):
    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "test_configs.force_filter_reduction_configs": True,
            "triton.cta_uniform_outer_reduction_loads": True,
            "triton.max_tiles": 1,
            "triton.persistent_reductions": False,
            "split_reductions": False,
        }
    )
    def test_cta_uniform_outer_load_short_and_long_reductions(self):
        def fn(value, scale):
            return (value * scale[:, :, None]).sum(dim=0)

        for reduction_rows, output_rows in (
            (33, 63),
            (4095, 64),
            (4096, 64),
            (4097, 63),
            (4097, 64),
        ):
            with self.subTest(reduction_rows=reduction_rows, output_rows=output_rows):
                inputs = (
                    torch.randn(reduction_rows, output_rows, 128, device=GPU_TYPE),
                    torch.randn(reduction_rows, output_rows, device=GPU_TYPE),
                )
                with config.patch({"triton.cta_uniform_outer_reduction_loads": False}):
                    reference, native = run_and_get_kernels(
                        torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
                    )
                actual, narrowed = run_and_get_kernels(
                    torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
                )
                self.assertEqual(reference, actual, atol=0, rtol=0)
                self.assertEqual(1, len(native))
                self.assertEqual(1, len(narrowed))
                if reduction_rows < 4096 or output_rows == 63:
                    self.assertEqual(native[0], narrowed[0])
                else:
                    self.assertNotEqual(native, narrowed)
                    FileCheck().check_not("_cta_uniform").run(native[0])
                    FileCheck().check("if 128 % XBLOCK == 0:").check_regex(
                        r"x\d+_cta_uniform = xoffset // 128"
                    ).check_regex(r"tl\.load\([^\n]*_cta_uniform").run(narrowed[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "test_configs.force_filter_reduction_configs": True,
            "triton.cta_uniform_outer_reduction_loads": True,
            "triton.max_tiles": 1,
            "triton.persistent_reductions": False,
            "split_reductions": False,
        }
    )
    def test_cta_uniform_outer_load_rejects_lane_varying_and_pointwise(self):
        def lane_varying(value, scale):
            return (value * scale.T[None, :, :]).sum(dim=0)

        def pointwise(value, scale):
            return value * scale[:, :, None]

        value = torch.randn(4097, 64, 128, device=GPU_TYPE)
        for fn, scale in (
            (lane_varying, torch.randn(128, 64, device=GPU_TYPE)),
            (pointwise, torch.randn(4097, 64, device=GPU_TYPE)),
        ):
            with self.subTest(fn=fn.__name__):
                with config.patch({"triton.cta_uniform_outer_reduction_loads": False}):
                    reference, native = run_and_get_kernels(
                        torch.compile(fn, fullgraph=True),
                        value,
                        scale,
                        remove_quote=True,
                    )
                actual, narrowed = run_and_get_kernels(
                    torch.compile(fn, fullgraph=True), value, scale, remove_quote=True
                )
                self.assertEqual(reference, actual, atol=0, rtol=0)
                self.assertEqual(native, narrowed)

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "test_configs.force_filter_reduction_configs": True,
            "triton.cta_uniform_outer_reduction_loads": True,
            "triton.max_tiles": 1,
            "triton.persistent_reductions": False,
            "split_reductions": False,
        }
    )
    def test_cta_uniform_outer_load_row_independent_and_predicated(self):
        def row_independent(value, scale):
            return (value * scale[None, :, None]).sum(dim=0)

        def masked(value, scale, predicate):
            return torch.where(predicate[:, :, None], value * scale[:, :, None], 0).sum(
                dim=0
            )

        value = torch.randn(4097, 64, 128, device=GPU_TYPE)
        inputs = (
            (row_independent, (value, torch.randn(64, device=GPU_TYPE))),
            (
                masked,
                (
                    value,
                    torch.randn(4097, 64, device=GPU_TYPE),
                    torch.rand(4097, 64, device=GPU_TYPE) > 0.5,
                ),
            ),
        )
        for fn, args in inputs:
            with self.subTest(fn=fn.__name__):
                with config.patch({"triton.cta_uniform_outer_reduction_loads": False}):
                    reference, native = run_and_get_kernels(
                        torch.compile(fn, fullgraph=True), *args, remove_quote=True
                    )
                actual, narrowed = run_and_get_kernels(
                    torch.compile(fn, fullgraph=True), *args, remove_quote=True
                )
                self.assertEqual(reference, actual, atol=0, rtol=0)
                self.assertEqual(1, len(native))
                self.assertEqual(1, len(narrowed))
                if fn is row_independent:
                    self.assertEqual(native, narrowed)
                else:
                    self.assertNotEqual(native, narrowed)
                    FileCheck().check("_cta_uniform").check_regex(
                        r"tl\.load\([^\n]*_cta_uniform"
                    ).run(narrowed[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "test_configs.force_filter_reduction_configs": True,
            "triton.cta_uniform_outer_reduction_loads": True,
            "triton.max_tiles": 1,
            "triton.persistent_reductions": False,
            "split_reductions": False,
        }
    )
    def test_cta_uniform_outer_load_masked_bool(self):
        def fn(value, predicate):
            padded = torch.nn.functional.pad(predicate, (0, 0, 1, 0))
            return (value * padded[:, :, None]).sum(dim=0)

        inputs = (
            torch.randn(4097, 64, 128, device=GPU_TYPE),
            torch.rand(4096, 64, device=GPU_TYPE) > 0.5,
        )
        with config.patch({"triton.cta_uniform_outer_reduction_loads": False}):
            reference, native = run_and_get_kernels(
                torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
            )
        actual, narrowed = run_and_get_kernels(
            torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
        )
        self.assertEqual(reference, actual, atol=0, rtol=0)
        self.assertEqual(1, len(native))
        self.assertEqual(1, len(narrowed))
        self.assertNotEqual(native, narrowed)
        FileCheck().check("_cta_uniform").check_regex(
            r"tl\.load\([^\n]*_cta_uniform"
        ).run(narrowed[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "test_configs.force_filter_reduction_configs": True,
            "triton.cta_uniform_outer_reduction_loads": True,
            "triton.max_tiles": 1,
            "triton.persistent_reductions": False,
            "split_reductions": False,
        }
    )
    def test_cta_uniform_outer_load_dynamic_shapes_emit(self):
        def fn(value, scale):
            return (value * scale[:, :, None]).sum(dim=0)

        for reduction_rows in (33, 4096, 4097):
            with self.subTest(reduction_rows=reduction_rows):
                inputs = (
                    torch.randn(reduction_rows, 64, 128, device=GPU_TYPE),
                    torch.randn(reduction_rows, 64, device=GPU_TYPE),
                )
                torch._dynamo.mark_dynamic(inputs[0], 0)
                torch._dynamo.mark_dynamic(inputs[1], 0)
                with config.patch({"triton.cta_uniform_outer_reduction_loads": False}):
                    reference, native = run_and_get_kernels(
                        torch.compile(fn, fullgraph=True),
                        *inputs,
                        remove_quote=True,
                    )
                actual, narrowed = run_and_get_kernels(
                    torch.compile(fn, fullgraph=True),
                    *inputs,
                    remove_quote=True,
                )
                self.assertEqual(reference, actual, atol=0, rtol=0)
                if reduction_rows < 4096:
                    self.assertEqual(native, narrowed)
                else:
                    self.assertNotEqual(native, narrowed)
                    self.assertTrue(any("_cta_uniform" in code for code in narrowed))

    def test_cta_uniform_outer_load_unproved_divisor_stays_native(self):
        xindex = sympy.Symbol("xindex", integer=True, nonnegative=True)
        xoffset = sympy.Symbol("xoffset", integer=True, nonnegative=True)
        divisor = sympy.Symbol("divisor", integer=True, positive=True)
        root = SimpleNamespace(
            index_sym=lambda: xindex,
            block_offset=lambda: xoffset,
        )
        symbolic = SimpleNamespace(expr=FloorDiv(xindex, divisor), root=root)
        proven = SimpleNamespace(expr=FloorDiv(xindex, 128), root=root)

        self.assertIsNone(TritonKernel._cta_uniform_floor_div_rewrite(symbolic))
        self.assertEqual(
            TritonKernel._cta_uniform_floor_div_rewrite(proven),
            (FloorDiv(xoffset, 128), sympy.Integer(128)),
        )

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "test_configs.force_filter_reduction_configs": True,
            "triton.cta_uniform_outer_reduction_loads": True,
            "triton.max_tiles": 2,
            "triton.persistent_reductions": False,
            "split_reductions": False,
        }
    )
    def test_cta_uniform_outer_load_requires_single_tile(self):
        def fn(value, scale):
            return (value * scale[:, :, None]).sum(dim=0)

        inputs = (
            torch.randn(4097, 64, 128, device=GPU_TYPE),
            torch.randn(4097, 64, device=GPU_TYPE),
        )
        with config.patch({"triton.cta_uniform_outer_reduction_loads": False}):
            reference, native = run_and_get_kernels(
                torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
            )
        actual, narrowed = run_and_get_kernels(
            torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
        )

        self.assertEqual(reference, actual, atol=0, rtol=0)
        self.assertEqual(native, narrowed)
        FileCheck().check_not("_cta_uniform").run(narrowed[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "test_configs.force_filter_reduction_configs": True,
            "triton.cta_uniform_outer_reduction_loads": True,
            "triton.max_tiles": 1,
            "triton.persistent_reductions": True,
            "split_reductions": False,
        }
    )
    def test_cta_uniform_outer_load_rejects_persistent_reduction(self):
        def fn(value, scale):
            return (value * scale[:, :, None]).sum(dim=0)

        inputs = (
            torch.randn(33, 64, 128, device=GPU_TYPE),
            torch.randn(33, 64, device=GPU_TYPE),
        )
        with patch(
            "torch._inductor.codegen.triton._CTA_UNIFORM_OUTER_REDUCTION_MIN_NUMEL",
            1,
        ):
            with config.patch({"triton.cta_uniform_outer_reduction_loads": False}):
                reference, native = run_and_get_kernels(
                    torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
                )
            actual, narrowed = run_and_get_kernels(
                torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
            )

        self.assertEqual(reference, actual, atol=0, rtol=0)
        self.assertEqual(native, narrowed)
        FileCheck().check("@triton_heuristics.persistent_reduction").check_not(
            "_cta_uniform"
        ).run(narrowed[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @parametrize("persistent_reductions", [False, True])
    def test_reduction_invariant_masked_index_load(self, persistent_reductions):
        def fn(index, source0, source1, value0, value1):
            gathered0 = torch.index_select(source0, 0, index)
            gathered1 = torch.index_select(source1, 0, index)
            values = torch.cat((value0 + gathered0, value1 + gathered1), dim=1)
            return values.square().sum(dim=-1)

        inputs = (
            torch.randperm(16, device=GPU_TYPE),
            torch.randn(16, 2, 64, device=GPU_TYPE),
            torch.randn(16, 3, 64, device=GPU_TYPE),
            torch.randn(16, 2, 64, device=GPU_TYPE),
            torch.randn(16, 3, 64, device=GPU_TYPE),
        )
        with config.patch(
            {
                "force_disable_caches": True,
                "triton.persistent_reductions": persistent_reductions,
            }
        ):
            actual, kernels = run_and_get_kernels(
                torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
            )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        kernel = kernels[0]
        FileCheck().check_regex(REDUCTION_INVARIANT_X_LOAD).check_regex(
            REDUCTION_INVARIANT_X_LOAD
        ).run(kernel)
        FileCheck().check_regex(REDUCTION_DEPENDENT_LOAD).check_regex(
            REDUCTION_DEPENDENT_LOAD
        ).check_regex(REDUCTION_DEPENDENT_LOAD).check_regex(
            REDUCTION_DEPENDENT_LOAD
        ).run(kernel)
        if persistent_reductions:
            FileCheck().check("@triton_heuristics.persistent_reduction").check_not(
                "for r0_offset in tl.range"
            ).run(kernel)
        else:
            FileCheck().check_not("@triton_heuristics.persistent_reduction").check(
                "for r0_offset in tl.range"
            ).run(kernel)

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @parametrize("row_dtype", [torch.float32, torch.bfloat16, torch.bool])
    def test_reduction_invariant_masked_load_dtypes(self, row_dtype):
        def fn(row, value0, value1):
            broadcast_row = row[:, None, None]
            values = torch.cat((value0 + broadcast_row, value1 + broadcast_row), dim=1)
            return values.square().sum(dim=-1)

        if row_dtype == torch.bool:
            row = torch.randint(0, 2, (16,), device=GPU_TYPE, dtype=row_dtype)
        else:
            row = torch.randn(16, device=GPU_TYPE, dtype=row_dtype)
        value_dtype = torch.float16 if row_dtype == torch.float32 else torch.float32
        inputs = (
            row,
            torch.randn(16, 2, 64, device=GPU_TYPE, dtype=value_dtype),
            torch.randn(16, 3, 64, device=GPU_TYPE, dtype=value_dtype),
        )
        with config.patch(
            {
                "force_disable_caches": True,
                "triton.persistent_reductions": True,
            }
        ):
            actual, kernels = run_and_get_kernels(
                torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
            )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        kernel = kernels[0]
        FileCheck().check_regex(REDUCTION_INVARIANT_X_LOAD).check_regex(
            REDUCTION_INVARIANT_X_LOAD
        ).run(kernel)

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(force_disable_caches=True)
    def test_reduction_invariant_load_direct_reduction(self):
        def fn(row0, row1):
            value0 = row0[:, :, None].expand(-1, -1, 65)
            value1 = row1[:, :, None].expand(-1, -1, 65)
            return torch.cat((value0, value1), dim=1).sum(dim=-1)

        inputs = (
            torch.randn(16, 2, device=GPU_TYPE),
            torch.randn(16, 3, device=GPU_TYPE),
        )
        actual, kernels = run_and_get_kernels(
            torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
        )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        FileCheck().check_regex(REDUCTION_INVARIANT_X_LOAD).check_regex(
            REDUCTION_INVARIANT_X_LOAD
        ).check("tl.broadcast_to").check("[XBLOCK, R0_BLOCK]").check("tl.sum").run(
            kernels[0]
        )

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @parametrize("persistent_reductions", [False, True])
    def test_reduction_invariant_indirect_load(self, persistent_reductions):
        def fn(index, source, value0, value1):
            row = torch.index_select(source, 0, index)
            values = torch.cat(
                (value0 + row[:, None, None], value1 + row[:, None, None]), dim=1
            )
            return values.square().sum(dim=-1)

        inputs = (
            torch.randperm(16, device=GPU_TYPE),
            torch.randn(16, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(16, 2, 64, device=GPU_TYPE),
            torch.randn(16, 3, 64, device=GPU_TYPE),
        )
        with config.patch(
            {
                "force_disable_caches": True,
                "triton.persistent_reductions": persistent_reductions,
            }
        ):
            actual, kernels = run_and_get_kernels(
                torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
            )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        kernel = kernels[0]
        FileCheck().check_regex(REDUCTION_INVARIANT_X_LOAD).check_regex(
            REDUCTION_INVARIANT_X_LOAD
        ).check_regex(REDUCTION_INVARIANT_X_LOAD).check_regex(
            REDUCTION_INVARIANT_X_LOAD
        ).run(kernel)
        if persistent_reductions:
            FileCheck().check("@triton_heuristics.persistent_reduction").run(kernel)
        else:
            FileCheck().check("for r0_offset in tl.range").run(kernel)

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "triton.persistent_reductions": False,
        }
    )
    def test_loop_epilogue_indirect_load_scope(self):
        def fn(x, source, index):
            index = index.unsqueeze(-1)
            selected = torch.gather(source, -2, index)
            updated = selected + x.mean(dim=-1, keepdim=True)
            return x / updated, source.scatter(-2, index, updated)

        x = torch.ones(2, 2, 8, device=GPU_TYPE)
        source = torch.arange(1, 17, device=GPU_TYPE, dtype=torch.float32).reshape(
            2, 8, 1
        )
        index = torch.arange(2, device=GPU_TYPE).repeat(2, 1)
        actual, kernels = run_and_get_kernels(
            torch.compile(fn, fullgraph=True, dynamic=True),
            x,
            source,
            index,
            remove_quote=True,
        )

        self.assertEqual(fn(x, source, index), actual)
        reduction_kernels = [kernel for kernel in kernels if "tl.sum(" in kernel]
        self.assertEqual(1, len(reduction_kernels))
        indirect_load = r"tl\.load\([^\n]*\+ \(tmp\d+"
        FileCheck().check("for r0_offset in tl.range").check_regex(indirect_load).check(
            "tl.store"
        ).check_regex(indirect_load).run(reduction_kernels[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "triton.prefer_nd_tiling": True,
            "triton.tile_reductions": True,
        }
    )
    def test_partially_reduction_invariant_masked_load(self):
        def fn(value0, value1, row):
            values = torch.cat((value0 * row[:, None], value1), dim=0)
            return values.square().sum()

        inputs = (
            torch.randn(64, 128, device=GPU_TYPE),
            torch.randn(32, 128, device=GPU_TYPE),
            torch.randn(64, device=GPU_TYPE, dtype=torch.float16),
        )
        actual, kernels = run_and_get_kernels(
            torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
        )

        self.assertEqual(fn(*inputs), actual)
        FileCheck().check_regex(r"tl\.load\([^\n]*R0_BLOCK[^\n]*, 1\]").run(
            "\n".join(kernels)
        )

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @parametrize("persistent_reductions", [False, True])
    @config.patch(
        {
            "force_disable_caches": True,
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.max_tiles": 3,
            "triton.multi_kernel": 0,
            "triton.prefer_nd_tiling": True,
            "triton.tile_reductions": True,
            "triton.use_block_ptr": False,
        }
    )
    def test_reduction_invariant_pointwise_load(self, persistent_reductions):
        def fn(row, value):
            padded = torch.cat(
                (
                    row,
                    torch.zeros(
                        value.shape[0] - row.shape[0],
                        device=row.device,
                        dtype=row.dtype,
                    ),
                )
            )
            return (value.float() + padded.float()[:, None, None]).square().sum(dim=-1)

        inputs = (
            torch.randint(-4, 5, (13,), device=GPU_TYPE, dtype=torch.int64),
            torch.randn(26, 65, 65, device=GPU_TYPE, dtype=torch.bfloat16),
        )
        with config.patch({"triton.persistent_reductions": persistent_reductions}):
            actual, kernels = run_and_get_kernels(
                torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
            )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        FileCheck().check_regex(REDUCTION_INVARIANT_YX_LOAD).run(kernels[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "benchmark_combo_kernel": False,
            "combo_kernel_allow_mixed_sizes": 2,
            "combo_kernel_max_distance": -1,
            "combo_kernel_peak_memory_increase_gb": None,
            "combo_kernel_peak_memory_pct_threshold": None,
            "combo_kernel_per_subkernel_blocks": False,
            "combo_kernels": True,
            "combo_kernels_autotune": 0,
            "compile_threads": 1,
            "force_disable_caches": True,
            "max_autotune": False,
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.mix_order_reduction": False,
            "triton.multi_kernel": 0,
            "triton.persistent_reductions": True,
            "triton.prefer_nd_tiling": True,
            "triton.tile_reductions": True,
            "triton.use_block_ptr": False,
        }
    )
    def test_combo_reduction_invariant_pointwise_load(self):
        def reduction(target, value):
            padded = torch.cat(
                (
                    target,
                    torch.zeros(
                        value.shape[0] - target.shape[0],
                        device=value.device,
                        dtype=target.dtype,
                    ),
                )
            )
            return (value.float() + padded.float()[:, None, None]).square().sum(dim=-1)

        def fn(target0, value0, target1, value1):
            return reduction(target0, value0), reduction(target1, value1)

        inputs = (
            torch.randint(-4, 5, (13,), device=GPU_TYPE, dtype=torch.int64),
            torch.randn(17, 97, 64, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randint(-4, 5, (11,), device=GPU_TYPE, dtype=torch.int64),
            torch.randn(19, 129, 64, device=GPU_TYPE, dtype=torch.bfloat16),
        )
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), *inputs)

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(code))
        FileCheck().check_regex(REDUCTION_INVARIANT_YX_LOAD).check_regex(
            REDUCTION_INVARIANT_YX_LOAD
        ).run(code[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    @config.patch(
        {
            "benchmark_combo_kernel": False,
            "combo_kernel_allow_mixed_sizes": 2,
            "combo_kernel_max_distance": -1,
            "combo_kernel_peak_memory_increase_gb": None,
            "combo_kernel_peak_memory_pct_threshold": None,
            "combo_kernel_per_subkernel_blocks": False,
            "combo_kernels": True,
            "combo_kernels_autotune": 0,
            "compile_threads": 1,
            "force_disable_caches": True,
            "max_autotune": False,
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.mix_order_reduction": False,
            "triton.multi_kernel": 0,
            "triton.persistent_reductions": True,
            "triton.use_block_ptr": False,
        }
    )
    def test_combo_reduction_invariant_zero_pointwise_extent(self):
        def reduction(mask, target, value):
            pointwise_extent = torch.nonzero(mask).numel()
            value = value[:, :pointwise_extent, :]
            padded = torch.cat(
                (
                    target,
                    torch.zeros(
                        value.shape[0] - target.shape[0],
                        device=value.device,
                        dtype=target.dtype,
                    ),
                )
            )
            return (value.float() + padded.float()[:, None, None]).square().sum(dim=-1)

        def fn(mask0, target0, value0, mask1, target1, value1):
            return reduction(mask0, target0, value0), reduction(mask1, target1, value1)

        inputs = (
            torch.zeros(16, device=GPU_TYPE, dtype=torch.bool),
            torch.randint(-4, 5, (13,), device=GPU_TYPE, dtype=torch.int64),
            torch.randn(17, 16, 64, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.ones(16, device=GPU_TYPE, dtype=torch.bool),
            torch.randint(-4, 5, (11,), device=GPU_TYPE, dtype=torch.int64),
            torch.randn(19, 16, 64, device=GPU_TYPE, dtype=torch.bfloat16),
        )
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), *inputs)

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(0, actual[0].numel())
        self.assertEqual((19, 16), actual[1].shape)
        self.assertEqual(1, len(code))
        FileCheck().check("SequentialComboKernelGrid").check_regex(
            REDUCTION_INVARIANT_X_LOAD
        ).check_regex(REDUCTION_INVARIANT_X_LOAD).run(code[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @parametrize("pointwise_dependency", ["address", "predicate"])
    @config.patch(
        {
            "force_disable_caches": True,
            "split_reductions": False,
            "triton.cooperative_reductions": False,
            "triton.force_cooperative_reductions": False,
            "triton.max_tiles": 3,
            "triton.multi_kernel": 0,
            "triton.persistent_reductions": True,
            "triton.prefer_nd_tiling": True,
            "triton.tile_reductions": True,
            "triton.use_block_ptr": False,
        }
    )
    def test_pointwise_dependent_load_keeps_pointwise_axis(self, pointwise_dependency):
        if pointwise_dependency == "address":

            def fn(row, value0, value1):
                values = torch.cat(
                    (value0.float() + row.float()[:, :, None], value1.float()),
                    dim=1,
                )
                return values.square().sum(dim=-1)

            inputs = (
                torch.randint(-4, 5, (26, 2), device=GPU_TYPE, dtype=torch.int64),
                torch.randn(26, 2, 65, device=GPU_TYPE, dtype=torch.bfloat16),
                torch.randn(26, 3, 65, device=GPU_TYPE, dtype=torch.bfloat16),
            )
        else:

            def fn(row, value):
                padded = torch.cat(
                    (
                        row[:, None],
                        torch.zeros(
                            (row.shape[0], value.shape[1] - 1),
                            device=row.device,
                            dtype=row.dtype,
                        ),
                    ),
                    dim=1,
                )
                return (value.float() + padded.float()[:, :, None]).square().sum(dim=-1)

            inputs = (
                torch.randint(-4, 5, (26,), device=GPU_TYPE, dtype=torch.int64),
                torch.randn(26, 65, 65, device=GPU_TYPE, dtype=torch.bfloat16),
            )

        actual, kernels = run_and_get_kernels(
            torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
        )

        self.assertEqual(fn(*inputs), actual)
        reduction_kernels = [kernel for kernel in kernels if "tl.sum(" in kernel]
        self.assertEqual(1, len(reduction_kernels))
        FileCheck().check_regex(r"tl\.load\([^\n]*\[YBLOCK, XBLOCK, 1\]").run(
            reduction_kernels[0]
        )

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(force_disable_caches=True)
    def test_reduction_dependent_pointer_keeps_masked_index_load_dense(self):
        def fn(index, source, left):
            gathered = torch.index_select(source, 2, index).float()
            values = torch.cat((left, gathered), dim=1)
            return values.square().sum(dim=-1)

        inputs = (
            torch.randperm(64, device=GPU_TYPE)[:32],
            torch.randn(16, 2, 64, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(16, 1, 32, device=GPU_TYPE),
        )
        actual, kernels = run_and_get_kernels(
            torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
        )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        FileCheck().check_regex(r"tl\.load\([^\n]*r0_[^\n]*R0_BLOCK").run(kernels[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(force_disable_caches=True)
    def test_reduction_dependent_mask_keeps_masked_index_load_dense(self):
        def fn(index, source, value):
            gathered = torch.index_select(source, 0, index)
            values = torch.cat((gathered, value), dim=-1)
            return values.square().sum(dim=-1)

        inputs = (
            torch.randperm(16, device=GPU_TYPE),
            torch.randn(16, 2, 32, device=GPU_TYPE),
            torch.randn(16, 2, 16, device=GPU_TYPE),
        )
        actual, kernels = run_and_get_kernels(
            torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
        )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        FileCheck().check_regex(DENSE_X_INDEX_LOAD).run(kernels[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "force_disable_caches": True,
            "triton.dense_indexing": True,
        }
    )
    def test_explicit_dense_indexing_keeps_masked_index_load_dense(self):
        def fn(index, source, value):
            gathered = torch.index_select(source, 0, index)
            values = torch.cat((gathered, value), dim=1)
            return values.square().sum(dim=-1)

        inputs = (
            torch.randperm(16, device=GPU_TYPE),
            torch.randn(16, 2, 64, device=GPU_TYPE),
            torch.randn(16, 3, 64, device=GPU_TYPE),
        )
        actual, kernels = run_and_get_kernels(
            torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
        )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        FileCheck().check_regex(DENSE_X_INDEX_LOAD).run(kernels[0])

    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @parametrize("dense_indexing", [False, True])
    @config.patch(
        {
            "force_disable_caches": True,
            "triton.persistent_reductions": False,
        }
    )
    def test_loop_epilogue_masked_index_load_scope(self, dense_indexing):
        def fn(index, mask, value):
            positions = torch.arange(index.numel(), device=index.device)
            masked_index = torch.ops.aten._unsafe_masked_index(
                index, mask, [positions], 0
            )
            reduced = (value + masked_index[:, None]).sum(dim=-1)
            return reduced + masked_index

        inputs = (
            torch.arange(16, device=GPU_TYPE, dtype=torch.int64),
            torch.tensor([True, False] * 8, device=GPU_TYPE),
            torch.randn(16, 64, device=GPU_TYPE),
        )
        with config.patch("triton.dense_indexing", dense_indexing):
            actual, kernels = run_and_get_kernels(
                torch.compile(fn, fullgraph=True), *inputs, remove_quote=True
            )

        self.assertEqual(fn(*inputs), actual)
        self.assertEqual(1, len(kernels))
        kernel = kernels[0]
        check = FileCheck().check("for r0_offset in tl.range")
        if dense_indexing:
            check.check_regex(DENSE_X_INDEX_LOAD)
        else:
            check.check_regex(REDUCTION_INVARIANT_X_LOAD)
        check.check("tl.sum").check_regex(r"tl\.load\(").run(kernel)


class TestOptimizationHintIdentityExpansion(InductorTestCase):
    """Test that optimization_hint expands Identity wrappers after _sub_unbacked_exprs."""

    def test_identity_wrapped_expr_resolves_to_int(self):
        """An expression containing Identity-wrapped constants and an unbacked
        symbol should resolve to a concrete int after substitution."""
        sizevars = SizeVarAllocator()
        u0 = sizevars.shape_env.create_unbacked_symint().node.expr

        one = Identity(sympy.Integer(1), evaluate=False)
        zero = Identity(sympy.Integer(0), evaluate=False)
        expr = -u0 * (-one + zero)
        hint = sizevars.optimization_hint(expr, fallback=42)
        self.assertEqual(hint, 42)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_CPU or HAS_GPU:
        run_tests("sympy")
