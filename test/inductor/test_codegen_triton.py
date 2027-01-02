# Owner(s): ["module: inductor"]
import ast
import contextlib
import dataclasses
import re
import unittest
from collections import namedtuple, OrderedDict
from enum import Enum, IntEnum
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import sympy

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._inductor import ir
from torch._inductor.choices import InductorChoices
from torch._inductor.codegen import triton_utils
from torch._inductor.codegen.common import ArgName, CSEVariable, SizeArg, TensorArg
from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu
from torch._inductor.codegen.simd import IterationRangesRoot
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import (
    _materialize_trunc_to_float_expr,
    BlockParameters,
    BlockPtrOptions,
    FixedTritonConfig,
    get_triton_reduction_function,
    IndexingOptions,
    ReductionRunLoad,
    TensorDescriptorOptions,
    texpr,
    TMACompatibilityChecker,
    TritonCSEVariable,
    TritonKernel,
    TritonKernelOverrides,
    TritonScheduling,
    TritonSymbols,
)
from torch._inductor.codegen.wrapper import (
    _escape_triton_kernel_source_for_wrapper,
    render_user_defined_triton_kernel_transitive_closure,
    user_defined_triton_kernel_transitive_closure,
    user_defined_triton_kernel_transitive_closure_source_code,
)
from torch._inductor.dtype_propagation import DtypePropagationOpsHandler, promote_types
from torch._inductor.graph import GraphLowering
from torch._inductor.runtime.hints import AutotuneHint, DeviceProperties
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import (
    get_importable_constexpr_types,
    is_triton_fp8_dtype_supported,
    run_and_get_code,
    run_and_get_kernels,
)
from torch._inductor.virtualized import ops, V
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_CPU,
    HAS_GPU,
    HAS_GPU_AND_TRITON,
    TRITON_HAS_CPU,
)
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import (
    CeilToInt,
    FloorDiv,
    FloorToInt,
    Identity,
    ModularIndexing,
    TruncToFloat,
    TruncToInt,
)
from torch.utils._sympy.symbol import make_symbol, SymT
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._triton import get_triton_version, has_triton_package


if has_triton_package():
    import triton
    import triton as triton_alias
    import triton.language as tl
    from triton import jit as triton_jit

    @triton.jit(
        noinline=True,
        debug=True,
        do_not_specialize=["x"],
    )
    def noinline_helper_for_codegen(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        values = tl.load(x + offsets, mask=mask)
        tl.store(out + offsets, values + 1, mask=mask)

    @triton.jit
    def root_for_noinline_helper(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
        noinline_helper_for_codegen(x, out, n_elements, BLOCK_SIZE)

    @triton.jit(noinline=True, debug=True)
    def root_decorator_for_codegen(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        values = tl.load(x + offsets, mask=mask)
        tl.store(out + offsets, values + 1, mask=mask)

    @triton.jit(
        do_not_specialize=["specialization_value"],
        do_not_specialize_on_alignment=["multiple_of_16"],
    )
    def root_specialization_for_codegen(
        x,
        out,
        specialization_value,
        multiple_of_16,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        values = tl.load(x + offsets, mask=mask)
        tl.store(
            out + offsets,
            values + specialization_value + multiple_of_16,
            mask=mask,
        )

    NOINLINE_FOR_CODEGEN = True

    @triton_jit(noinline=NOINLINE_FOR_CODEGEN, debug=True)
    def aliased_jit_helper_for_codegen(x):
        return x + 1

    @triton.jit
    def root_for_aliased_jit_helper(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        values = aliased_jit_helper_for_codegen(tl.load(x + offsets, mask=mask))
        tl.store(out + offsets, values, mask=mask)

    @triton_alias.jit(noinline=True, debug=True)
    def module_aliased_jit_helper_for_codegen(x):
        return x + 1

    @triton.jit
    def root_for_module_aliased_jit_helper(
        x, out, n_elements, BLOCK_SIZE: tl.constexpr
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        values = module_aliased_jit_helper_for_codegen(tl.load(x + offsets, mask=mask))
        tl.store(out + offsets, values, mask=mask)

    def repr_for_codegen(*args, **kwargs):
        return "repr"

    @triton.jit(repr=repr_for_codegen)
    def global_option_jit_helper_for_codegen(x):
        return x + 1

    @triton.jit
    def root_for_global_option_jit_helper(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        values = global_option_jit_helper_for_codegen(tl.load(x + offsets, mask=mask))
        tl.store(out + offsets, values, mask=mask)


try:
    from .triton_constexpr_configs import (
        tl as TritonLanguageShadowConfig,
        UserDefinedAttrsLikeConfig,
        UserDefinedPydanticLikeConfig,
        UserDefinedTritonKernelConfigMode,
        UserDefinedTritonKernelConfigNamespace,
        UserDefinedTritonKernelEnumConfig,
        UserDefinedTritonKernelHiddenConfig,
        UserDefinedTritonKernelNestedConfig,
        UserDefinedTritonKernelNonInitConfig,
    )
except ImportError:
    from triton_constexpr_configs import (
        tl as TritonLanguageShadowConfig,
        UserDefinedAttrsLikeConfig,
        UserDefinedPydanticLikeConfig,
        UserDefinedTritonKernelConfigMode,
        UserDefinedTritonKernelConfigNamespace,
        UserDefinedTritonKernelEnumConfig,
        UserDefinedTritonKernelHiddenConfig,
        UserDefinedTritonKernelNestedConfig,
        UserDefinedTritonKernelNonInitConfig,
    )


if has_triton_package():
    import triton

    # triton.constexpr_function was introduced in Triton 3.5.
    if hasattr(triton, "constexpr_function"):
        try:
            from .triton_kernel_helpers import (
                maximum as transitive_user_maximum,
                transitive_constexpr_helper as transitive_constexpr_alias,
                transitive_jit_helper as transitive_jit_alias,
                transitive_triton_alias_kernel,
            )
        except ImportError:
            from triton_kernel_helpers import (
                maximum as transitive_user_maximum,
                transitive_constexpr_helper as transitive_constexpr_alias,
                transitive_jit_helper as transitive_jit_alias,
                transitive_triton_alias_kernel,
            )

    @triton.jit
    def _test_transitive_helper(x):
        return x + 1

    @triton.jit
    def _test_transitive_kernel(x):
        return _test_transitive_helper(x)

    if hasattr(triton, "constexpr_function"):
        # This test exercises a constexpr alias. The constexpr is used with a
        # different symbol name than its definition.
        @triton.jit
        def _test_transitive_alias_kernel(x):
            return transitive_constexpr_alias(x)

        @triton.jit
        def _test_transitive_jit_alias_kernel(x):
            return transitive_jit_alias(x)


# Inductor emits the reduction loop unroll hint only on CUDA with Triton >= 3.3.
requires_loop_unroll_hint = unittest.skipUnless(
    HAS_GPU_AND_TRITON
    and GPU_TYPE == "cuda"
    and not torch.version.hip
    and get_triton_version() >= (3, 3),
    "requires CUDA and Triton >= 3.3",
)


class _FixedConfigChoices(InductorChoices):
    def __init__(self, fixed_config):
        self.fixed_config = fixed_config

    def triton_kernel_kwargs(self, kernel_cls, features, groups, kernel_kwargs):
        return {
            **kernel_kwargs,
            "fixed_config": FixedTritonConfig(self.fixed_config),
        }


@instantiate_parametrized_tests
class TestCodegenTriton(InductorTestCase):
    def setUp(self):
        super().setUp()

        class DummyModule(torch.nn.Module):
            def forward(self, x):
                return x * 2

        self._gm = torch.fx.symbolic_trace(DummyModule())
        self._graph = GraphLowering(self._gm)

        self._stack = contextlib.ExitStack()
        self._stack.enter_context(V.set_graph_handler(self._graph))

    def tearDown(self):
        self._stack.close()
        super().tearDown()

    def test_cse_index_dtype_flag_mismatch_marks_body_not_reusable(self):
        """CSE.generate returns the variable already made for the same code. When that
        variable does not follow the index dtype but the new request does, its
        earlier uses were never checked, so the kernel's body is marked not reusable
        for the int64 version. The reverse case marks nothing."""
        from torch._inductor.codegen.common import CSE
        from torch._inductor.utils import IndentedBuffer

        reasons = []
        kernel = SimpleNamespace(
            current_node=None,
            create_cse_var=CSEVariable,
            mark_body_not_reusable=reasons.append,
        )
        with V.set_kernel_handler(kernel):
            cse = CSE()
            buf = IndentedBuffer()
            first = cse.generate(buf, "x + 1", dtype=torch.int32)
            again = cse.generate(
                buf, "x + 1", dtype=torch.int32, index_dtype_derived=True
            )
            self.assertIs(again, first)
            self.assertFalse(again.index_dtype_derived)
            self.assertEqual(len(reasons), 1)

            reasons.clear()
            flagged = cse.generate(
                buf, "y + 1", dtype=torch.int32, index_dtype_derived=True
            )
            self.assertIs(cse.generate(buf, "y + 1", dtype=torch.int32), flagged)
            self.assertEqual(reasons, [])

    def test_index_dtype_propagation_rules(self):
        from torch._inductor.codegen.common import CSE, CSEProxy
        from torch._inductor.utils import IndentedBuffer

        reasons = []
        kernel = SimpleNamespace(
            write_index_dtype_as_placeholder=True,
            cse=CSE(),
            compute=IndentedBuffer(),
            current_node=None,
            create_cse_var=CSEVariable,
            mark_body_not_reusable=reasons.append,
            record_op_trace=Mock(),
        )
        index = CSEVariable("idx", ValueRanges.unknown(), torch.int32, ("XBLOCK",))
        index.index_dtype_derived = True
        fixed = CSEVariable("fixed", ValueRanges.unknown(), torch.int32, ("XBLOCK",))
        wide = CSEVariable("wide", ValueRanges.unknown(), torch.int64, ("XBLOCK",))
        proxy = CSEProxy(kernel, TritonKernelOverrides)
        with (
            V.set_kernel_handler(kernel),
            patch(
                "torch._inductor.codegen.common.get_current_backend",
                return_value="triton",
            ),
            patch.object(
                self._graph,
                "get_current_device_or_throw",
                return_value=torch.device("cuda"),
            ),
        ):
            self.assertTrue(proxy.add(index, fixed).index_dtype_derived)
            self.assertFalse(proxy.add(index, wide).index_dtype_derived)
            comparison = proxy.lt(index, fixed)
            self.assertFalse(comparison.index_dtype_derived)
            self.assertTrue(proxy.where(comparison, index, fixed).index_dtype_derived)
            self.assertTrue(proxy.where(comparison, fixed, index).index_dtype_derived)
            self.assertFalse(proxy.where(comparison, fixed, fixed).index_dtype_derived)
            self.assertEqual(reasons, [])

    @unittest.skipIf(not HAS_GPU, "requires a GPU")
    def test_dual_index_dtype_kernel_attributes_safe_to_copy(self):
        """SIMDKernel.make_version_from_shared_body knows how to copy every attribute
        of the kernels built here. If someone adds an attribute it does not know, the
        int64 kernel stops reusing the body, and this test fails with the attribute's
        name and type."""
        from torch._inductor.codegen.simd import SIMDKernel

        found = []
        is_reusable = SIMDKernel.is_generated_body_reusable

        def record(self):
            if self.write_index_dtype_as_placeholder:
                found.append(self._find_attribute_unsafe_to_copy())
            return is_reusable(self)

        def fn(x):
            return torch.softmax(x, -1) + torch.cat([x, x], 0)[: x.shape[0]]

        torch._dynamo.reset()
        with (
            inductor_config.patch(dual_index_dtype_kernels=True),
            patch.object(SIMDKernel, "is_generated_body_reusable", record),
        ):
            torch.compile(fn, dynamic=True)(torch.randn(64, 512, device=GPU_TYPE))
        self.assertTrue(found)
        unknown = OrderedSet(f for f in found if f is not None)
        self.assertFalse(
            unknown, f"make_version_from_shared_body cannot copy: {', '.join(unknown)}"
        )

    def test_tma_store_can_use_descriptor_local_int32_indexing(self):
        layout = SimpleNamespace(offset=0, stride=[512, 1])
        buffer = Mock(spec=ir.Buffer)
        buffer.get_layout.return_value = layout
        buffer.get_name.return_value = "buf0"
        buffer.has_tensor_output.return_value = True
        kernel = SimpleNamespace(index_dtype="tl.int64", output_node=None)
        checker = TMACompatibilityChecker(
            kernel, torch.bfloat16, for_store=True, force=False, buffer_name="buf0"
        )

        with (
            patch.object(self._graph, "try_get_buffer", return_value=buffer),
            patch.object(
                self._graph,
                "get_current_device_or_throw",
                return_value=torch.device("cuda"),
            ),
            patch.object(self._graph, "get_allocation_size", return_value=[128, 512]),
            patch.object(
                self._graph, "get_allocation_storage_size", return_value=128 * 512
            ),
        ):
            self.assertTrue(checker.can_use_32bit_indexing())

        kernel.output_node = buffer
        with (
            patch.object(self._graph, "try_get_buffer", return_value=None),
            patch.object(
                self._graph,
                "get_current_device_or_throw",
                return_value=torch.device("cuda"),
            ),
            patch.object(self._graph, "get_allocation_size", return_value=[128, 512]),
            patch.object(
                self._graph, "get_allocation_storage_size", return_value=128 * 512
            ),
        ):
            self.assertTrue(checker.can_use_32bit_indexing())

    def test_tma_descriptor_local_int32_indexing_fails_closed(self):
        int32_max = torch.iinfo(torch.int32).max
        size = sympy.Symbol("s", positive=True, integer=True)
        kernel = SimpleNamespace(index_dtype="tl.int64", output_node=None)

        def can_use(
            *,
            for_store=True,
            device="cuda",
            offset=0,
            stride=(1,),
            shape=(1,),
            storage=1,
        ):
            layout = SimpleNamespace(offset=offset, stride=stride)
            buffer = Mock(spec=ir.Buffer)
            buffer.get_layout.return_value = layout
            buffer.has_tensor_output.return_value = True
            checker = TMACompatibilityChecker(
                kernel,
                torch.bfloat16,
                for_store=for_store,
                force=False,
                buffer_name="buf0",
            )
            with (
                patch.object(self._graph, "try_get_buffer", return_value=buffer),
                patch.object(
                    self._graph,
                    "get_current_device_or_throw",
                    return_value=torch.device(device),
                ),
                patch.object(self._graph, "get_allocation_size", return_value=shape),
                patch.object(
                    self._graph,
                    "get_allocation_storage_size",
                    return_value=storage,
                ),
            ):
                return checker.can_use_32bit_indexing()

        self.assertFalse(can_use(for_store=False))
        self.assertFalse(can_use(device="cpu"))
        self.assertFalse(can_use(offset=-1))
        self.assertFalse(can_use(stride=(-1,)))
        self.assertFalse(can_use(shape=(size,), storage=size))
        self.assertFalse(can_use(shape=(int32_max + 1,), storage=int32_max + 1))
        self.assertFalse(can_use(shape=(1,), storage=int32_max + 1))

    def test_strict_signed_zero_reduction_function(self):
        for reduction_type in ("min", "max"):
            self.assertEqual(
                get_triton_reduction_function(reduction_type),
                f"triton_helpers.{reduction_type}2",
            )
            with inductor_config.patch(strict_signed_zero=True):
                self.assertEqual(
                    get_triton_reduction_function(reduction_type),
                    f"triton_helpers.{reduction_type}2_strict",
                )

    def test_gen_driver_setup_default(self):
        setup = TritonKernel.gen_driver_setup
        self.assertEqual(setup("cpu"), "triton_helpers.set_driver_to_cpu()")
        self.assertEqual(setup(GPU_TYPE), "triton_helpers.set_driver_to_gpu()")

    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @inductor_config.patch(force_disable_caches=True)
    def test_gen_driver_setup_override(self):
        def fn(x):
            return x.sin() + 1

        x = torch.randn(16, device=GPU_TYPE)
        _, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertIn("triton_helpers.set_driver_to_gpu()", " ".join(code))

        torch._dynamo.reset()
        no_setup = classmethod(lambda cls, device_type: "")
        with patch.object(TritonKernel, "gen_driver_setup", no_setup):
            out, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(out, fn(x))
        self.assertNotIn("set_driver_to_gpu", " ".join(code))

    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_strict_signed_zero_unrolled_reduction(self):
        def fn(x):
            return torch.amin(x, dim=1), torch.amax(x, dim=1)

        x = torch.tensor(
            [
                [0.0, -0.0, -0.0, -0.0],
                [-0.0, 0.0, 0.0, 0.0],
                [1.0, float("nan"), -1.0, 0.0],
            ],
            device=GPU_TYPE,
        )
        expected_min, expected_max = fn(x)
        with inductor_config.patch(strict_signed_zero=True):
            (actual_min, actual_max), code = run_and_get_code(
                torch.compile(fn, fullgraph=True), x
            )

        actual_min_bits = actual_min[:2].view(torch.int32)
        actual_max_bits = actual_max[:2].view(torch.int32)
        expected_min_bits = expected_min[:2].view(torch.int32)
        expected_max_bits = expected_max[:2].view(torch.int32)
        self.assertEqual(actual_min_bits, expected_min_bits)
        self.assertEqual(actual_max_bits, expected_max_bits)
        self.assertTrue(torch.isnan(actual_min[2]).item())
        self.assertTrue(torch.isnan(actual_max[2]).item())
        self.assertIn("tl.where", " ".join(code))

    @requires_loop_unroll_hint
    def test_reduction_loop_unroll_factor(self):
        def fn(x):
            return x.sum(dim=0)

        # An unsplit outer reduction gets a small-tile config on every CUDA
        # arch, and 17000 is not a multiple of its R0_BLOCK, so the hint is
        # active and the compiled kernel runs the unrolled loop.
        x = torch.randn(17000, 1024, device=GPU_TYPE)
        for factor in (1, 8):
            torch._dynamo.reset()
            autotuners = []
            precompile = CachingAutotuner.precompile

            def capture_precompile(autotuner, *args, **kwargs):
                autotuners.append(autotuner)
                return precompile(autotuner, *args, **kwargs)

            with (
                inductor_config.patch(
                    {
                        "split_reductions": False,
                        "triton.reduction_loop_unroll_factor": factor,
                        "triton._reduction_loop_unroll_max_loads": 3,
                        # One config, so that the launched one is known.
                        "max_autotune": False,
                        "max_autotune_pointwise": False,
                        "max_autotune_reduction": False,
                        "coordinate_descent_tuning": False,
                    }
                ),
                patch.object(CachingAutotuner, "precompile", capture_precompile),
            ):
                actual, (code,) = run_and_get_code(torch.compile(fn), x)
            self.assertEqual(actual, fn(x), atol=1e-3, rtol=1e-4)
            loop_headers = re.findall(r"for r0_offset in tl\.range\(.*\):", code)
            self.assertEqual(len(loop_headers), 1)
            if factor > 1:
                self.assertIn(
                    f"loop_unroll_factor={factor} if (17000 % R0_BLOCK"
                    f" and 17000 >= {factor} * R0_BLOCK)"
                    " and XBLOCK * R0_BLOCK <= 1024 else None",
                    loop_headers[0],
                )
                self.assertEqual(len(autotuners), 1)
                self.assertEqual(len(autotuners[0].launchers), 1)
                kwargs = autotuners[0].launchers[0].config.kwargs
                self.assertNotEqual(17000 % kwargs["R0_BLOCK"], 0)
                self.assertGreaterEqual(17000, factor * kwargs["R0_BLOCK"])
                self.assertLessEqual(kwargs["XBLOCK"] * kwargs["R0_BLOCK"], 1024)
            else:
                self.assertNotIn("loop_unroll_factor", loop_headers[0])

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.tile_reductions": True,
            "triton.prefer_nd_tiling": True,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_factor_innermost_loop_only(self):
        def fn(x):
            return x[:, :, :250].sum((1, 2))

        x = torch.randn(64, 300, 512, device=GPU_TYPE)
        actual, codes = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(actual, fn(x), atol=1e-3, rtol=1e-4)
        code = "\n".join(codes)
        r0_headers = re.findall(r"for r0_offset in tl\.range\(.*\):", code)
        r1_headers = re.findall(r"for r1_offset in tl\.range\(.*\):", code)
        self.assertEqual(len(r0_headers), 1)
        self.assertEqual(len(r1_headers), 1)
        self.assertNotIn("loop_unroll_factor", r0_headers[0])
        self.assertIn("loop_unroll_factor=8 if (250 % R1_BLOCK", r1_headers[0])

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_max_loads(self):
        def fn(*xs):
            return sum(xs).sum(dim=1)

        def fn_with_bias(x, y, z, bias):
            return (x + y + z + bias[:, None]).sum(dim=1)

        # The bias load does not depend on the reduction index, so it is
        # hoisted out of the loop and the loop body keeps three loads.
        xs = [torch.randn(64, 17920, device=GPU_TYPE) for _ in range(3)]
        bias = torch.randn(64, device=GPU_TYPE)
        actual, codes = run_and_get_code(torch.compile(fn_with_bias), *xs, bias)
        self.assertEqual(actual, fn_with_bias(*xs, bias), atol=1e-3, rtol=1e-4)
        loop_headers = re.findall(
            r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
        )
        self.assertEqual(len(loop_headers), 1)
        self.assertIn("loop_unroll_factor=8 if (17920 % R0_BLOCK", loop_headers[0])

        # The fused kernel loads every input inside the reduction loop.
        for num_inputs in (3, 4):
            torch._dynamo.reset()
            xs = [torch.randn(64, 17920, device=GPU_TYPE) for _ in range(num_inputs)]
            actual, codes = run_and_get_code(torch.compile(fn), *xs)
            self.assertEqual(actual, fn(*xs), atol=1e-3, rtol=1e-4)
            loop_headers = re.findall(
                r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
            )
            self.assertEqual(len(loop_headers), 1)
            if num_inputs <= 3:
                self.assertIn(
                    "loop_unroll_factor=8 if (17920 % R0_BLOCK", loop_headers[0]
                )
            else:
                self.assertNotIn("loop_unroll_factor", loop_headers[0])

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_max_loads_per_loop(self):
        def fn(x, y):
            z = x + y
            return (z - z.amax(dim=1, keepdim=True)).abs().sum(dim=1)

        # Each of the two reduction loops over the row loads x and y, so each
        # loop is judged by its own two loads rather than four for the kernel.
        x = torch.randn(64, 17920, device=GPU_TYPE)
        y = torch.randn(64, 17920, device=GPU_TYPE)
        actual, codes = run_and_get_code(torch.compile(fn), x, y)
        self.assertEqual(actual, fn(x, y), atol=1e-2, rtol=1e-4)
        loop_headers = re.findall(
            r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
        )
        self.assertEqual(len(loop_headers), 2)
        for header in loop_headers:
            self.assertIn("loop_unroll_factor=8 if (17920 % R0_BLOCK", header)

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_welford_factor(self):
        def fn(x):
            return torch.var_mean(x, dim=1)

        # The var_mean loop updates welford accumulators, so its factor is
        # capped by _reduction_loop_unroll_welford_factor.
        x = torch.randn(64, 17920, device=GPU_TYPE)
        for welford_factor in (4, 1):
            torch._dynamo.reset()
            with inductor_config.patch(
                {"triton._reduction_loop_unroll_welford_factor": welford_factor}
            ):
                actual, codes = run_and_get_code(torch.compile(fn), x)
            self.assertEqual(actual, fn(x), atol=1e-4, rtol=1e-4)
            loop_headers = re.findall(
                r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
            )
            self.assertEqual(len(loop_headers), 1)
            if welford_factor > 1:
                self.assertIn(
                    "loop_unroll_factor=4 if (17920 % R0_BLOCK and 17920 >= 4 * R0_BLOCK)",
                    loop_headers[0],
                )
            else:
                self.assertNotIn("loop_unroll_factor", loop_headers[0])

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton._reduction_loop_unroll_max_loads": 3,
            "triton._reduction_loop_unroll_welford_factor": 4,
        }
    )
    def test_reduction_loop_unroll_welford_factor_per_loop(self):
        # Only the loop that updates welford accumulators is capped, whether it
        # comes before or after a sum or max loop; the cap is a min, so a
        # smaller global factor applies to both loops.
        def welford_first(x):
            return F.layer_norm(x, x.shape[-1:]).abs().sum(dim=1)

        def welford_second(x):
            return torch.var_mean(x - x.amax(dim=1, keepdim=True), dim=1)

        x = torch.randn(64, 17920, device=GPU_TYPE)
        for fn, factor, expected in (
            (welford_first, 8, ["4", "8"]),
            (welford_second, 8, ["8", "4"]),
            (welford_second, 2, ["2", "2"]),
        ):
            torch._dynamo.reset()
            with inductor_config.patch({"triton.reduction_loop_unroll_factor": factor}):
                actual, codes = run_and_get_code(torch.compile(fn), x)
            self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-4)
            loop_headers = re.findall(
                r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
            )
            self.assertEqual(
                [
                    re.search(r"loop_unroll_factor=(\d+) if", h).group(1)
                    for h in loop_headers
                ],
                expected,
            )

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {"split_reductions": False, "triton.reduction_loop_unroll_factor": 8}
    )
    def test_reduction_loop_unroll_max_loads_counts_masked_loads(self):
        def fn(*xs):
            return torch.cat(xs, dim=1).sum(dim=1)

        # Each input of the fused cat is loaded under its own mask, so the
        # loads are emitted with the loop's compute rather than its loads.
        xs = [torch.randn(64, 4480, device=GPU_TYPE) for _ in range(4)]
        for max_loads in (3, 4):
            torch._dynamo.reset()
            with inductor_config.patch(
                {"triton._reduction_loop_unroll_max_loads": max_loads}
            ):
                actual, codes = run_and_get_code(torch.compile(fn), *xs)
            self.assertEqual(actual, fn(*xs), atol=1e-3, rtol=1e-4)
            loop_headers = re.findall(
                r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
            )
            self.assertEqual(len(loop_headers), 1)
            if max_loads >= 4:
                self.assertIn(
                    "loop_unroll_factor=8 if (17920 % R0_BLOCK", loop_headers[0]
                )
            else:
                self.assertNotIn("loop_unroll_factor", loop_headers[0])

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
            "triton.force_cooperative_reductions": True,
        }
    )
    def test_reduction_loop_unroll_factor_skips_cooperative(self):
        def fn(x):
            return x.sum(dim=1)

        # Cooperative loops can run from rsplit_start > rsplit_end, where an
        # unrolled tl.range would still execute iterations. 180000 is a size
        # that gets the hint without the exclusion.
        x = torch.randn(4, 180000, device=GPU_TYPE)
        actual, codes = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-4)
        code = "\n".join(codes)
        self.assertIn("tl.range(rsplit_start, rsplit_end", code)
        self.assertNotIn("loop_unroll_factor", code)

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
            "triton.cooperative_reductions": False,
            "split_reductions": True,
            "triton.split_reductions_as_grid": True,
        }
    )
    def test_reduction_loop_unroll_factor_skips_split_as_grid(self):
        def fn(x):
            return x.sum()

        # The first stage of a split-as-grid reduction loops from rsplit_start
        # to rsplit_end, like a cooperative reduction.
        x = torch.randn(1_049_576, device=GPU_TYPE)
        actual, codes = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-4)
        headers = re.findall(r"for r0_offset in tl\.range\(.*\):", "\n".join(codes))
        partitioned = [h for h in headers if "rsplit_start" in h]
        self.assertTrue(partitioned)
        for header in partitioned:
            self.assertNotIn("loop_unroll_factor", header)

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_factor_skips_unsatisfiable_sizes(self):
        # No power-of-two block of at most 1024 that leaves `factor` full blocks
        # fails to divide a power of two (16384), a multiple of 1024 (18432),
        # or 3584 (512 * 7: blocks of 1024 leave 3 full blocks), so their
        # headers stay as without the hint; 17920 gets it.
        def fn(x):
            return x.sum(dim=1)

        for size, hinted in (
            (16384, False),
            (18432, False),
            (3584, False),
            (17920, True),
        ):
            torch._dynamo.reset()
            x = torch.randn(64, size, device=GPU_TYPE)
            actual, codes = run_and_get_code(torch.compile(fn), x)
            self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-4)
            code = "\n".join(codes)
            self.assertEqual(len(re.findall(r"for r0_offset in tl\.range\(", code)), 1)
            if hinted:
                self.assertIn(f"loop_unroll_factor=8 if ({size} % R0_BLOCK", code)
            else:
                self.assertNotIn("loop_unroll_factor", code)

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_factor_skips_loops_without_loads(self):
        def fn(x):
            return (x[:, None] + torch.arange(17920, device=x.device)).sin().sum(1)

        # The load of x is hoisted out of the loop, which then only computes.
        x = torch.randn(64, device=GPU_TYPE)
        actual, codes = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-4)
        loop_headers = re.findall(
            r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
        )
        self.assertEqual(len(loop_headers), 1)
        self.assertNotIn("loop_unroll_factor", loop_headers[0])

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_factor_skips_multiple_arg_reductions(self):
        # One arg reduction per loop gets the hint, also in each of two loops;
        # two in one loop get none. Triton took minutes to compile an unrolled
        # loop with two arg reductions of the same value, and the guard counts
        # all arg reductions.
        x = torch.randn(64, 17920, device=GPU_TYPE)
        for fn, expected in (
            (lambda x: x.argmax(dim=1), [True]),
            (lambda x: (x - x.argmax(dim=1, keepdim=True)).argmax(dim=1), [True, True]),
            (lambda x: (x.argmax(dim=1), x.argmin(dim=1)), [False]),
        ):
            torch._dynamo.reset()
            actual, codes = run_and_get_code(torch.compile(fn), x)
            self.assertEqual(actual, fn(x))
            loop_headers = re.findall(
                r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
            )
            self.assertEqual(
                ["loop_unroll_factor" in header for header in loop_headers], expected
            )

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_factor_skips_scans(self):
        # A loop with a scan gets no hint, also when a reduction shares it:
        # unrolled cummax loops took minutes to compile, and the guard covers
        # all scans. A reduction loop after a scan loop keeps the hint.
        x = torch.randn(64, 17920, device=GPU_TYPE)
        for fn, expected in (
            (lambda x: x.cumsum(dim=1), [False]),
            (lambda x: (x.sum(dim=1), x.cumsum(dim=1)), [False]),
            (
                lambda x: (x.cumsum(dim=1), (x - x.amax(dim=1, keepdim=True)).sum(1)),
                [False, True],
            ),
        ):
            torch._dynamo.reset()
            actual, codes = run_and_get_code(torch.compile(fn), x)
            self.assertEqual(actual, fn(x), atol=1e-2, rtol=1e-3)
            loop_headers = re.findall(
                r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
            )
            self.assertEqual(
                ["loop_unroll_factor" in header for header in loop_headers], expected
            )

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "split_reductions": False,
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_factor_skips_loops_without_reduction(self):
        def fn(x, w, b):
            return F.layer_norm(x, x.shape[-1:], w, b)

        # layer_norm's second loop loads x, w and b and stores the result
        # without reducing, so only its first (welford) loop gets the hint.
        x = torch.randn(64, 17920, device=GPU_TYPE)
        w = torch.randn(17920, device=GPU_TYPE)
        b = torch.randn(17920, device=GPU_TYPE)
        actual, codes = run_and_get_code(torch.compile(fn), x, w, b)
        self.assertEqual(actual, fn(x, w, b), atol=1e-4, rtol=1e-4)
        loop_headers = re.findall(
            r"for r0_offset in tl\.range\(.*\):", "\n".join(codes)
        )
        self.assertEqual(len(loop_headers), 2)
        self.assertIn("loop_unroll_factor=4 if (17920 % R0_BLOCK", loop_headers[0])
        self.assertNotIn("loop_unroll_factor", loop_headers[1])

    @requires_loop_unroll_hint
    @inductor_config.patch(
        {
            "triton.reduction_loop_unroll_factor": 8,
            "triton._reduction_loop_unroll_max_loads": 3,
        }
    )
    def test_reduction_loop_unroll_factor_dynamic_size(self):
        def fn(x):
            return x.sum(dim=1)

        x = torch.randn(64, 17920, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 1)
        actual, codes = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(actual, fn(x), atol=1e-3, rtol=1e-4)
        code = "\n".join(codes)
        self.assertRegex(code, r"for r0_offset in tl\.range\(")
        self.assertNotIn("loop_unroll_factor", code)

    def test_range_tree_entry_ownership_uses_root_identity(self):
        class AlternateR0Root(IterationRangesRoot):
            def block_size(self):
                return sympy.Symbol("ALT_R0_BLOCK", integer=True, positive=True)

        kernel = TritonKernel(
            {"x": sympy.Integer(4), "r0_": sympy.Integer(512)},
            features=SIMDKernelFeatures([], sympy.Integer(4), sympy.Integer(512)),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )
        x_tree, r_tree = kernel.range_trees
        alt_r_tree = AlternateR0Root(
            "alt_r0_index",
            sympy.Integer(4),
            "r0_",
            r_tree.index,
            kernel,
            pid_cache=r_tree.pid_cache,
            is_loop=r_tree.is_loop,
            tensor_dim=r_tree.tensor_dim,
            grid_dim=r_tree.grid_dim,
            has_zdim=r_tree.has_zdim,
        )

        with V.set_kernel_handler(kernel):
            parent_entry = r_tree.full_range()
            alt_entry = alt_r_tree.full_range()

            self.assertEqual(
                alt_r_tree.vars_and_sizes(parent_entry.symbol() + alt_entry.symbol()),
                ([alt_entry.symbol()], [alt_r_tree.numel]),
            )
            saved_range_trees = kernel.range_trees
            kernel.range_trees = [x_tree, alt_r_tree]
            try:
                self.assertEqual(
                    TritonSymbols.get_block_shape(parent_entry.symbol()),
                    (1, "R0_BLOCK"),
                )
            finally:
                kernel.range_trees = saved_range_trees

    def test_importable_constexpr_types_nested_values(self):
        type_specs = get_importable_constexpr_types(
            [
                {
                    "cfg": UserDefinedTritonKernelNestedConfig(
                        nested=UserDefinedTritonKernelConfigNamespace.Nested(offset=2)
                    )
                }
            ]
        )
        self.assertEqual(
            type_specs,
            [
                (
                    UserDefinedTritonKernelConfigNamespace.__module__,
                    "UserDefinedTritonKernelConfigNamespace.Nested",
                    "UserDefinedTritonKernelConfigNamespace",
                ),
                (
                    UserDefinedTritonKernelNestedConfig.__module__,
                    "UserDefinedTritonKernelNestedConfig",
                    "UserDefinedTritonKernelNestedConfig",
                ),
            ],
        )

    def test_importable_constexpr_types_sibling_nested_classes(self):
        namespace = UserDefinedTritonKernelConfigNamespace
        type_specs = get_importable_constexpr_types(
            [namespace.Nested(offset=1), namespace.Sibling(offset=2)]
        )
        self.assertEqual(len(type_specs), 1)
        self.assertEqual(type_specs[0].module, namespace.__module__)
        self.assertEqual(type_specs[0].root_name, namespace.__name__)

    def test_importable_constexpr_types_bare_nested_class_repr(self):
        nested_type = UserDefinedTritonKernelConfigNamespace.BareNested
        value = nested_type(offset=2)
        with self.assertRaisesRegex(ImportError, "uses the bare name BareNested"):
            get_importable_constexpr_types([value])

    def test_importable_constexpr_types_skip_hidden_dataclass_field(self):
        @dataclasses.dataclass
        class LocalHiddenValue:
            offset: int

        type_specs = get_importable_constexpr_types(
            [UserDefinedTritonKernelHiddenConfig(2, LocalHiddenValue(3))]
        )
        self.assertEqual(len(type_specs), 1)
        self.assertEqual(
            type_specs[0].qualname,
            UserDefinedTritonKernelHiddenConfig.__qualname__,
        )

    def test_importable_constexpr_types_non_init_dataclass_field_error(self):
        value = UserDefinedTritonKernelNonInitConfig(offset=2)
        with self.assertRaisesRegex(
            ImportError, "repr-visible field derived with init=False"
        ):
            get_importable_constexpr_types([value])

    def test_importable_constexpr_types_skip_builtin_repr(self):
        with patch("builtins.repr") as repr_mock:
            self.assertEqual(get_importable_constexpr_types([{"values": [1, 2]}]), [])
        repr_mock.assert_not_called()

    def test_importable_constexpr_types_skip_namedtuple(self):
        # NamedTuples go through namedtuple_helpers, not user-module imports.
        Pair = namedtuple("Pair", ["x", "y"])
        self.assertEqual(get_importable_constexpr_types([Pair(1, 2)]), [])

    def test_importable_constexpr_types_reserved_name_error(self):
        with self.assertRaisesRegex(ImportError, "import name tl.*reserved"):
            get_importable_constexpr_types([TritonLanguageShadowConfig(offset=2)])

    def test_importable_constexpr_types_set(self):
        namespace = UserDefinedTritonKernelConfigNamespace
        type_specs = get_importable_constexpr_types(
            [
                {
                    UserDefinedTritonKernelNestedConfig(namespace.Nested(offset=2)),
                    UserDefinedTritonKernelHiddenConfig(3, "hidden"),
                }
            ]
        )
        root_names = [type_spec.root_name for type_spec in type_specs]
        self.assertEqual(root_names, sorted(root_names))
        self.assertEqual(
            root_names,
            [
                "UserDefinedTritonKernelConfigNamespace",
                "UserDefinedTritonKernelHiddenConfig",
                "UserDefinedTritonKernelNestedConfig",
            ],
        )

    def test_importable_constexpr_types_repr_protocols(self):
        nested_type = UserDefinedTritonKernelConfigNamespace.Nested

        @dataclasses.dataclass
        class LocalHiddenValue:
            offset: int

        for config_type in (UserDefinedAttrsLikeConfig, UserDefinedPydanticLikeConfig):
            type_specs = get_importable_constexpr_types(
                [config_type(nested_type(offset=2), LocalHiddenValue(3))]
            )
            self.assertEqual(
                [type_spec.qualname for type_spec in type_specs],
                [config_type.__qualname__, nested_type.__qualname__],
            )

    def test_importable_constexpr_types_local_class_error(self):
        @dataclasses.dataclass(frozen=True)
        class LocalConfig:
            offset: int

        with self.assertRaisesRegex(ImportError, "not importable"):
            get_importable_constexpr_types([LocalConfig(offset=2)])

    def test_escape_triton_kernel_source_for_wrapper(self):
        source = """\
@triton.jit
def helper(x):
    s = "slash \\\\"
    t = '''quoted'''
    \"\"\"doc\"\"\"
    return x
"""

        for cpp_wrapper in (False, True):
            with inductor_config.patch("cpp_wrapper", cpp_wrapper):
                escaped = _escape_triton_kernel_source_for_wrapper(source)

            wrapper_src = f"async_compile.triton('helper', '''{escaped}''')"
            compile(wrapper_src, "<test-wrapper-source>", "exec")

            if cpp_wrapper:
                nested_src = f'wrapper_src = r"""{wrapper_src}"""'
                compile(nested_src, "<test-nested-wrapper-source>", "exec")
                wrapper_src = ast.literal_eval(ast.parse(nested_src).body[0].value)

            call = ast.parse(wrapper_src).body[0].value
            self.assertEqual(ast.literal_eval(call.args[1]), source)

    @unittest.skipUnless(has_triton_package(), "requires Triton")
    def test_user_defined_triton_kernel_transitive_closure(self):
        source_modules = user_defined_triton_kernel_transitive_closure(
            _test_transitive_kernel
        )
        source = user_defined_triton_kernel_transitive_closure_source_code(
            _test_transitive_kernel
        )

        # The root kernel is always retained, independent of imported modules.
        kernel_source = source_modules[0]
        self.assertIsNone(kernel_source.module_name)
        self.assertIn("def _test_transitive_kernel", kernel_source.source)

        # Dependencies retain their defining module for filtering.
        self.assertTrue(
            any(
                source_module.module_name == _test_transitive_helper.fn.__module__
                and "def _test_transitive_helper" in source_module.source
                for source_module in source_modules
            )
        )

        # The compatibility API composes collection and formatting.
        self.assertEqual(
            source,
            render_user_defined_triton_kernel_transitive_closure(source_modules),
        )

    @unittest.skipUnless(
        has_triton_package() and hasattr(triton, "constexpr_function"),
        "requires triton.constexpr_function",
    )
    def test_user_defined_triton_kernel_with_alias(self):
        module_name = transitive_constexpr_alias.fn.__module__
        source_modules = user_defined_triton_kernel_transitive_closure(
            _test_transitive_alias_kernel
        )
        # We want to simulate substituting an import for a module's source code.
        # The tricky part is how to handle aliases.
        # `from helper import *` defines `transitive_constexpr_helper`, not the
        # `transitive_constexpr_alias` referenced by the kernel.
        source_modules = [
            dataclasses.replace(
                source_module,
                source=f"from {module_name} import *\n",
            )
            if source_module.module_name == module_name
            else source_module
            for source_module in source_modules
        ]
        source = render_user_defined_triton_kernel_transitive_closure(source_modules)
        rendered_globals: dict[str, object] = {}
        exec(source, rendered_globals)

        # The renderer must emit
        # `transitive_constexpr_alias = transitive_constexpr_helper`.
        self.assertIs(
            rendered_globals["transitive_constexpr_alias"],
            transitive_constexpr_alias,
        )

    @unittest.skipUnless(
        has_triton_package() and hasattr(triton, "constexpr_function"),
        "requires triton.constexpr_function",
    )
    def test_user_defined_triton_kernel_with_jit_alias(self):
        module_name = transitive_jit_alias.fn.__module__
        source_modules = user_defined_triton_kernel_transitive_closure(
            _test_transitive_jit_alias_kernel
        )
        source_modules = [
            dataclasses.replace(
                source_module,
                source=f"from {module_name} import *\n",
            )
            if source_module.module_name == module_name
            else source_module
            for source_module in source_modules
        ]
        rendered_globals: dict[str, object] = {}
        exec(
            render_user_defined_triton_kernel_transitive_closure(source_modules),
            rendered_globals,
        )

        self.assertIs(
            rendered_globals["transitive_jit_alias"],
            transitive_jit_alias,
        )

    @unittest.skipUnless(
        has_triton_package() and hasattr(triton, "constexpr_function"),
        "requires triton.constexpr_function",
    )
    def test_user_defined_triton_kernel_with_imported_module_alias(self):
        module_name = transitive_jit_alias.fn.__module__
        source_modules = user_defined_triton_kernel_transitive_closure(
            _test_transitive_jit_alias_kernel
        )
        source = render_user_defined_triton_kernel_transitive_closure(
            source_modules,
            imported_modules=(module_name,),
        )
        self.assertNotIn("def transitive_jit_helper", source)
        self.assertIn("def _test_transitive_jit_alias_kernel", source)
        self.assertIn("transitive_jit_alias = transitive_jit_helper", source)

        rendered_globals: dict[str, object] = {}
        exec(f"from {module_name} import *\n" + source, rendered_globals)
        self.assertIs(rendered_globals["transitive_jit_alias"], transitive_jit_alias)

    @unittest.skipUnless(
        has_triton_package() and hasattr(triton, "constexpr_function"),
        "requires triton.constexpr_function",
    )
    def test_user_defined_triton_kernel_with_triton_alias(self):
        """Avoid overwriting a user helper with an aliased Triton import.

        This simulates replacing a helper module's inline source with an import.

        Unsafe:
            def maximum(...): ...
            from triton.language import maximum
            tl_maximum = maximum  # `maximum` no longer refers to the helper.

        Safe:
            from triton.language import maximum as tl_maximum
        """
        module_name = transitive_triton_alias_kernel.fn.__module__

        def check_bindings(expected):
            sources = user_defined_triton_kernel_transitive_closure(
                transitive_triton_alias_kernel
            )
            source = render_user_defined_triton_kernel_transitive_closure(
                sources, imported_modules=(module_name,)
            )
            rendered_globals: dict[str, object] = {}
            exec(f"from {module_name} import maximum\n" + source, rendered_globals)
            self.assertIs(rendered_globals["maximum"], transitive_user_maximum)
            self.assertIs(rendered_globals["tl_maximum"], expected)

        check_bindings(tl.maximum)
        with patch.dict(transitive_user_maximum.fn.__globals__, tl_maximum=tl.minimum):
            check_bindings(tl.minimum)

    @unittest.skipUnless(has_triton_package(), "requires Triton")
    def test_user_defined_triton_kernel_unhashable_code(self):
        def kernel(n):
            return triton_alias.cdiv(n, 2)

        # Keep the instructions intact while making the code object unhashable.
        code = kernel.__code__
        kernel.__code__ = code.replace(co_consts=(*code.co_consts, []))
        source = user_defined_triton_kernel_transitive_closure_source_code(
            triton.jit(kernel)
        )
        namespace: dict[str, object] = {}
        exec(source, namespace)
        self.assertIs(namespace["triton_alias"], triton)

    def test_persistent_reduction_choice_two_arg_override(self):
        seen_scores = []

        class CustomChoices(InductorChoices):
            @staticmethod
            def should_use_persistent_reduction(features, cooperative_reduction):
                seen_scores.append(features.tiling_scores)
                return False

        tiling_scores = {"x": sympy.Integer(1), "r0_": sympy.Integer(32)}
        with V.set_choices_handler(CustomChoices()):
            kernel = TritonKernel(
                {"x": sympy.Integer(4), "r0_": sympy.Integer(512)},
                features=SIMDKernelFeatures([], sympy.Integer(4), sympy.Integer(512)),
                tiling_scores=tiling_scores,
                override_cooperative_reduction=False,
            )

        self.assertFalse(kernel.persistent_reduction)
        self.assertEqual(seen_scores, [tiling_scores])

    @parametrize(
        "reduction_type,identity,reduction_fn",
        (("sum", "0", "tl.sum"), ("prod", "1", "triton_helpers.prod")),
    )
    @parametrize(
        "xnumel,optimize_mask",
        ((sympy.Integer(40961), False), (sympy.Integer(1), True)),
    )
    def test_mix_order_partial_accumulate_masks_x(
        self, reduction_type, identity, reduction_fn, xnumel, optimize_mask
    ):
        self._stack.enter_context(self._graph.set_current_device(torch.device("cpu")))
        rnumel = sympy.Integer(129)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            mix_order_reduction=True,
            optimize_mask=optimize_mask,
            override_persistent_reduction=True,
            override_cooperative_reduction=False,
        )

        with kernel:
            x_tree, r_tree = kernel.range_trees
            xvalue = ops.index_expr(x_tree.full_range().symbol(), torch.float32)
            rvalue = ops.index_expr(r_tree.full_range().symbol(), torch.float32)
            value = ops.add(xvalue, rvalue)
            value = ops.add(value, ops.constant(0.25, torch.float32))
            ops.partial_accumulate("out", reduction_type, value, {})
            kernel.codegen_body()

        code = kernel.body.getvalue()
        masked_reduction = re.compile(
            rf"(?P<masked>tmp\d+) = tl\.where\(xmask, tmp\d+, {identity}\)\n"
            rf"\s+tmp\d+ = {re.escape(reduction_fn)}\((?P=masked), 0\)"
        )
        self.assertRegex(code, masked_reduction)

    def test_mix_order_rejects_tma_xblock_above_heuristic_limit(self):
        xnumel = sympy.Integer(8192)
        rnumel = sympy.Integer(8)
        with self._graph.set_current_device(torch.device("cpu")):
            kernel = TritonKernel(
                {"x": xnumel, "r0_": rnumel},
                features=SIMDKernelFeatures([], xnumel, rnumel),
                mix_order_reduction=True,
                override_persistent_reduction=True,
                override_cooperative_reduction=False,
            )
        kernel.rsplit_size = 64
        xblock = TritonSymbols.block_sizes[SymT.XBLOCK]
        block_params = BlockParameters(
            shape=[rnumel, xnumel],
            block_shape=[rnumel, FloorDiv(xblock, rnumel)],
            strides=[xnumel, sympy.Integer(1)],
            offsets=[sympy.Integer(0), sympy.Integer(0)],
        )

        checker = TMACompatibilityChecker(
            kernel, torch.float32, for_store=False, force=False
        )
        with self._graph.set_current_device(torch.device("cuda")):
            compatible = checker.are_block_parameters_compatible(block_params)
        self.assertFalse(compatible)
        self.assertEqual(kernel.tma_min_block_sizes, {})

    @unittest.skipUnless(torch.version.hip is not None, "gfx1250 TDM is ROCm-only")
    def test_persistent_tdm_tiles_must_fit_in_shared_memory(self):
        # TDM stages every descriptor tile in shared memory, and a persistent
        # reduction fixes R0_BLOCK, so a descriptor whose 16-byte minimum raises
        # XBLOCK until another tile cannot fit must use a regular load / store.
        xnumel = sympy.Integer(4096)
        rnumel = sympy.Integer(512)
        with self._graph.set_current_device(torch.device("cpu")):
            kernel = TritonKernel(
                {"x": xnumel, "r0_": rnumel},
                features=SIMDKernelFeatures([], xnumel, rnumel),
                override_persistent_reduction=True,
                override_cooperative_reduction=False,
            )
        block_sizes = TritonSymbols.block_sizes
        xblock = block_sizes[SymT.XBLOCK]
        row_tile = BlockParameters(
            shape=[xnumel, rnumel],
            block_shape=[xblock, block_sizes[SymT.R0_INDEX]],
            strides=[rnumel, sympy.Integer(1)],
            offsets=[sympy.Integer(0), sympy.Integer(0)],
        )
        # Rows of a nested reduction grouped along x, whose block is a kernel-local
        # symbol.
        nested_tile = BlockParameters(
            shape=[sympy.Integer(8), rnumel],
            block_shape=[
                sympy.Symbol("nested_X_REDUCED_BLOCK", integer=True, positive=True),
                block_sizes[SymT.R0_INDEX],
            ],
            strides=[rnumel, sympy.Integer(1)],
            offsets=[sympy.Integer(0), sympy.Integer(0)],
        )

        def transposed_store(heads):
            # A per-row value stored through a transposed view, whose innermost
            # block dimension is XBLOCK // heads.
            return BlockParameters(
                shape=[xnumel // heads],
                block_shape=[FloorDiv(xblock, heads)],
                strides=[sympy.Integer(1)],
                offsets=[sympy.Integer(0)],
            )

        def compatible(buffer_name, block_params, dtype=torch.float32, for_store=False):
            checker = TMACompatibilityChecker(
                kernel, dtype, for_store, force=False, buffer_name=buffer_name
            )
            if not checker.are_block_parameters_compatible(block_params):
                return False
            # codegen_block_ptr registers each access that uses a descriptor.
            kernel._device_tma_buffers.add(buffer_name)
            return True

        with (
            self._graph.set_current_device(torch.device("cuda")),
            V.set_kernel_handler(kernel),
            patch.object(
                TMACompatibilityChecker, "_gfx1250_capable", return_value=True
            ),
            patch(
                "torch._inductor.codegen.triton.is_unaligned_buffer_name",
                return_value=False,
            ),
            patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(shared_memory_per_block=320 * 1024),
            ),
        ):
            self.assertTrue(compatible("buf0", row_tile))
            self.assertTrue(compatible("buf1", row_tile, torch.bfloat16))
            # Its size is unknown, which must not stop the other tiles from being
            # checked.
            self.assertTrue(compatible("buf2", nested_tile))
            # XBLOCK >= 128 makes the row tiles 256 KB and 128 KB. Their sum
            # exceeds the limit, but tiles that are not live together share memory.
            self.assertTrue(compatible("buf3", transposed_store(32), for_store=True))
            self.assertEqual(kernel.tma_min_block_sizes, {"XBLOCK": 128})
            # XBLOCK >= 256 makes the float32 row tile 512 KB.
            self.assertFalse(compatible("buf4", transposed_store(64), for_store=True))
            self.assertEqual(kernel.tma_min_block_sizes, {"XBLOCK": 128})
            # Once that buffer is removed, its tile no longer counts.
            kernel.removed_buffers.add("buf0")
            self.assertTrue(compatible("buf5", transposed_store(64), for_store=True))
            self.assertEqual(kernel.tma_min_block_sizes, {"XBLOCK": 256})
            # At XBLOCK = 256 a float32 row tile takes 512 KB, a bfloat16 one 256 KB.
            self.assertFalse(compatible("buf6", row_tile))
            self.assertTrue(compatible("buf7", row_tile, torch.bfloat16))
            # Configs also keep XBLOCK >= min_xblock, at which a bfloat16 row tile
            # takes 512 KB.
            kernel.min_xblock = 512
            self.assertFalse(compatible("buf8", row_tile, torch.bfloat16))

    def test_tma_metadata_uses_own_removed_buffers(self):
        xnumel = sympy.Integer(4096)
        rnumel = sympy.Integer(128)
        with self._graph.set_current_device(torch.device("cpu")):
            kernel = TritonKernel(
                {"x": xnumel, "r0_": rnumel},
                features=SIMDKernelFeatures([], xnumel, rnumel),
                mix_order_reduction=True,
                override_persistent_reduction=True,
                override_cooperative_reduction=False,
            )
            ambient_kernel = TritonKernel(
                {"x": xnumel},
                features=SIMDKernelFeatures([], xnumel, sympy.Integer(1)),
                override_cooperative_reduction=False,
            )

        removed_name = "buf0"
        kernel._device_tma_buffers.add(removed_name)
        kernel._record_tma_min_block_size(removed_name, "XBLOCK", 4)
        kernel.removed_buffers.add(removed_name)
        with V.set_kernel_handler(ambient_kernel):
            metadata = kernel.inductor_meta_per_kernel()

        self.assertNotIn("uses_tma", metadata)
        self.assertNotIn("uses_device_tma", metadata)
        self.assertNotIn("tma_min_block_sizes", metadata)

    @inductor_config.patch("triton.enable_host_side_tma", False)
    def test_tensor_descriptor_reuse_scoped_to_owning_buffer(self):
        # In-place aliases share a kernel arg, but each descriptor definition is
        # deferred on the buffer that created it. Removing one alias must not drop
        # a non-lifted definition that a live alias uses.
        xnumel = sympy.Integer(16)
        rnumel = sympy.Integer(7168)
        with self._graph.set_current_device(torch.device("cpu")):
            kernel = TritonKernel(
                {"x": xnumel, "r0_": rnumel},
                features=SIMDKernelFeatures([], xnumel, rnumel),
                override_persistent_reduction=False,
                override_cooperative_reduction=False,
            )
        block_sizes = TritonSymbols.block_sizes
        params = BlockParameters(
            shape=[xnumel, rnumel],
            block_shape=[block_sizes[SymT.XBLOCK], block_sizes[SymT.R0_INDEX]],
            strides=[rnumel, sympy.Integer(1)],
            offsets=[sympy.Integer(0), sympy.Integer(0)],
        )
        options = TensorDescriptorOptions(
            params=params,
            constant_offset=sympy.Integer(0),
            order=[1, 0],
            mask_vars=OrderedSet(),
            broadcast_shape=params.block_shape,
            broadcasting_dims=[False, False],
            final_shape=params.block_shape,
            stride_sorter=BlockParameters.IdentityStrideSorter([7168, 1], [0, 1]),
            _boundary_check=[],
        )

        with (
            V.set_kernel_handler(kernel),
            patch.object(self._graph, "get_dtype", return_value=torch.float32),
        ):
            kernel.codegen_block_ptr("buf0", "in_out_ptr0", options)
            live, _ = kernel.codegen_block_ptr("buf1", "in_out_ptr0", options)
            reused, _ = kernel.codegen_block_ptr("buf1", "in_out_ptr0", options)
            kernel.inplaced_to_remove.add("buf0")
            body = kernel.body.getvalue()

        self.assertEqual(reused, live)
        self.assertIn(f"{live} = tl.make_tensor_descriptor(in_out_ptr0", body)

    @parametrize(
        "split_size,fixed_config,error",
        (
            (
                48,
                {"XBLOCK": 32},
                "RSPLIT_SIZE=48 is incompatible with fixed XBLOCK=32",
            ),
            (
                18,
                {"XBLOCK": 2, "RSPLIT_SIZE": 32, "NUM_STAGES": 1},
                "fixed RSPLIT_SIZE=32 does not match scheduled RSPLIT_SIZE=18",
            ),
            (
                18,
                {"XBLOCK": 3, "NUM_STAGES": 1},
                "fixed XBLOCK=3 must be a positive power of two",
            ),
        ),
    )
    def test_mix_order_rejects_incompatible_fixed_config(
        self, split_size, fixed_config, error
    ):
        xnumel = sympy.Integer(40961)
        rnumel = sympy.Integer(129)
        with (
            self._graph.set_current_device(torch.device("cpu")),
            V.set_choices_handler(_FixedConfigChoices(fixed_config)),
            self.assertRaisesRegex(ValueError, error),
        ):
            TritonScheduling(None)._create_kernel_for_mix_order_reduction(
                SIMDKernelFeatures([], xnumel, rnumel),
                split_size=split_size,
            )

    @parametrize(
        "fixed_config",
        (
            {"XBLOCK": 1, "RSPLIT_SIZE": 18, "NUM_STAGES": 1},
            {"XBLOCK": 2, "NUM_STAGES": 1},
        ),
    )
    def test_mix_order_normalizes_fixed_config(self, fixed_config):
        xnumel = sympy.Integer(40961)
        rnumel = sympy.Integer(129)
        with (
            self._graph.set_current_device(torch.device("cpu")),
            V.set_choices_handler(_FixedConfigChoices(fixed_config)),
        ):
            kernel = TritonScheduling(None)._create_kernel_for_mix_order_reduction(
                SIMDKernelFeatures([], xnumel, rnumel),
                split_size=18,
            )

        self.assertFalse(kernel.no_x_dim)
        self.assertEqual(kernel.fixed_config["RSPLIT_SIZE"], 18)

    @parametrize("base_offset", [0, 16])
    def test_mod_div_block_indexing_with_constant_residual(self, base_offset):
        self._stack.enter_context(self._graph.set_current_device(torch.device("cpu")))
        xnumel = sympy.Integer(16)
        kernel = TritonKernel(
            {"x": xnumel},
            features=SIMDKernelFeatures([], xnumel, sympy.S.One),
            override_index_dtype=torch.int32,
        )
        with (
            V.set_kernel_handler(kernel),
            patch(
                "torch._inductor.codegen.triton.use_block_ptr_enabled",
                return_value=True,
            ),
        ):
            x = kernel.range_trees[0].full_range().symbol()
            index = 128 * FloorDiv(x, 4) + ModularIndexing(16 * x + 8, 1, 64)
            options = kernel.indexing(index + base_offset, block_ptr=True)

        self.assertIsInstance(options, BlockPtrOptions)
        self.assertEqual(options.params.shape, [4, 4])
        self.assertEqual(options.params.strides, [128, 16])
        self.assertEqual(options.constant_offset, base_offset + 8)

    def test_reduction_invariant_load_indexing(self):
        self._stack.enter_context(self._graph.set_current_device(torch.device("cuda")))
        xnumel = sympy.Integer(65)
        rnumel = sympy.Integer(65)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )

        with V.set_kernel_handler(kernel):
            x_tree, r_tree = kernel.range_trees
            invariant_index = sympy.Symbol("s0", integer=True, positive=True)
            x_index = x_tree.full_range().symbol()
            r_index = r_tree.full_range().symbol()
            scalar_mask = TritonCSEVariable(
                "tmp0", ValueRanges.unknown(), torch.bool, shape=("1", "1")
            )

            def indexing(index):
                options = kernel.indexing(
                    index,
                    allow_reduction_invariant_indexing=True,
                )
                self.assertIsInstance(options, IndexingOptions)
                return options

            with patch.object(kernel, "_load_mask", scalar_mask):
                invariant_options = indexing(invariant_index)
                x_options = indexing(x_index)
                reduction_options = indexing(r_index)

            self.assertEqual(
                tuple(map(str, invariant_options.expand_shape or ())), ("1", "1")
            )
            self.assertEqual(
                tuple(map(str, x_options.expand_shape or ())), ("XBLOCK", "1")
            )
            self.assertTrue(invariant_options.reduction_axes_omitted)
            self.assertTrue(x_options.reduction_axes_omitted)
            self.assertFalse(reduction_options.reduction_axes_omitted)

            x_mask = TritonCSEVariable(
                "tmp1", ValueRanges.unknown(), torch.bool, shape=("XBLOCK", "1")
            )
            with patch.object(kernel, "_load_mask", x_mask):
                predicate_options = indexing(invariant_index)
            self.assertEqual(
                tuple(map(str, predicate_options.expand_shape or ())),
                ("XBLOCK", "1"),
            )
            self.assertTrue(predicate_options.reduction_axes_omitted)

    def test_reduction_invariant_load_indexing_extents(self):
        self._stack.enter_context(self._graph.set_current_device(torch.device("cuda")))
        xnumel = sympy.Integer(65)
        rnumel = sympy.Integer(65)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )

        with V.set_kernel_handler(kernel):
            x_tree, r_tree = kernel.range_trees
            self.assertTrue(r_tree.is_loop)
            invariant_index = sympy.Symbol("s0", integer=True, positive=True)

            def indexing(mask):
                with patch.object(kernel, "_load_mask", mask):
                    options = kernel.indexing(
                        invariant_index,
                        allow_reduction_invariant_indexing=True,
                    )
                self.assertIsInstance(options, IndexingOptions)
                return options

            scalar_mask = TritonCSEVariable(
                "tmp0", ValueRanges.unknown(), torch.bool, shape=("1", "1")
            )
            for reduction_numel in (
                sympy.Symbol("u1", integer=True, nonnegative=True),
                sympy.S.Zero,
            ):
                with (
                    self.subTest(reduction_numel=reduction_numel),
                    patch.object(r_tree, "numel", reduction_numel),
                ):
                    self.assertTrue(indexing(scalar_mask).reduction_axes_omitted)

        persistent_kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            optimize_mask=False,
            override_persistent_reduction=True,
            override_cooperative_reduction=False,
        )
        with V.set_kernel_handler(persistent_kernel):
            r_tree = persistent_kernel.range_trees[1]
            self.assertFalse(r_tree.is_loop)
            scalar_mask = TritonCSEVariable(
                "tmp1", ValueRanges.unknown(), torch.bool, shape=("1", "1")
            )

            def persistent_indexing():
                with patch.object(persistent_kernel, "_load_mask", scalar_mask):
                    options = persistent_kernel.indexing(
                        sympy.Symbol("s1", integer=True, positive=True),
                        allow_reduction_invariant_indexing=True,
                    )
                self.assertIsInstance(options, IndexingOptions)
                return options

            self.assertTrue(persistent_indexing().reduction_axes_omitted)
            for reduction_numel in (
                sympy.Symbol("u2", integer=True, nonnegative=True),
                sympy.S.Zero,
            ):
                with (
                    self.subTest(persistent_reduction_numel=reduction_numel),
                    patch.object(r_tree, "numel", reduction_numel),
                ):
                    self.assertFalse(persistent_indexing().reduction_axes_omitted)

        no_x_kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            fixed_config=FixedTritonConfig({"XBLOCK": 1, "R0_BLOCK": 128}),
            is_combo_kernel=True,
            optimize_mask=False,
            per_subkernel_blocks=True,
            override_persistent_reduction=True,
            override_cooperative_reduction=False,
        )
        with V.set_kernel_handler(no_x_kernel):
            x_tree, r_tree = no_x_kernel.range_trees
            self.assertTrue(no_x_kernel.no_x_dim)
            self.assertIsNone(x_tree.tensor_dim)
            self.assertEqual(r_tree.tensor_dim, 0)
            scalar_mask = TritonCSEVariable(
                "tmp2", ValueRanges.unknown(), torch.bool, shape=("1",)
            )

            def no_x_indexing():
                with patch.object(no_x_kernel, "_load_mask", scalar_mask):
                    options = no_x_kernel.indexing(
                        sympy.Symbol("s1", integer=True, positive=True),
                        allow_reduction_invariant_indexing=True,
                    )
                self.assertIsInstance(options, IndexingOptions)
                return options

            self.assertEqual(
                tuple(map(str, no_x_indexing().expand_shape or ())),
                ("1",),
            )
            for pointwise_numel in (
                sympy.Symbol("u0", integer=True, nonnegative=True),
                sympy.S.Zero,
            ):
                with (
                    self.subTest(pointwise_numel=pointwise_numel),
                    patch.object(x_tree, "numel", pointwise_numel),
                ):
                    self.assertTrue(no_x_indexing().reduction_axes_omitted)

    def test_reduction_invariant_load_indexing_device_gate(self):
        xnumel = sympy.Integer(65)
        rnumel = sympy.Integer(65)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )

        with V.set_kernel_handler(kernel):
            x_index = kernel.range_trees[0].full_range().symbol()
            x_mask = TritonCSEVariable(
                "tmp0", ValueRanges.unknown(), torch.bool, shape=("XBLOCK", "1")
            )
            self.assertIsNone(self._graph.current_device)
            for device, expected_narrowing in (
                (None, False),
                (torch.device("cpu"), False),
                (torch.device("cuda"), True),
            ):
                device_context = (
                    contextlib.nullcontext()
                    if device is None
                    else self._graph.set_current_device(device)
                )
                with (
                    self.subTest(device=device),
                    device_context,
                    patch.object(kernel, "_load_mask", x_mask),
                ):
                    options = kernel.indexing(
                        x_index,
                        allow_reduction_invariant_indexing=True,
                    )
                self.assertIsInstance(options, IndexingOptions)
                self.assertEqual(expected_narrowing, options.reduction_axes_omitted)

    def test_reduction_run_load_guards(self):
        xnumel = sympy.Integer(65)
        props = DeviceProperties(
            type="cuda", index=0, multi_processor_count=1, cc=80, major=8, warp_size=32
        )
        eligible = dict(
            cc=80, persistent=True, width=128, cooperative=False, dense_indexing=False
        )

        def run_load(index, expand_str=None, shape=None):
            options = IndexingOptions("", OrderedSet(), expand_str, True, index, shape)
            return V.kernel._reduction_run_load(options, dtype=torch.float32)

        # The first case is eligible. Each later case changes one condition.
        for change in (
            {},
            {"cc": 75},
            {"persistent": False},
            {"width": 96},
            {"width": "symbolic"},
            {"cooperative": True},
            {"dense_indexing": True},
        ):
            case = SimpleNamespace(**{**eligible, **change})
            symbolic = case.width == "symbolic"
            rnumel = sympy.Integer(128 if symbolic else case.width)
            with (
                self.subTest(**(change or {"eligible": True})),
                self._graph.set_current_device(torch.device("cuda")),
                patch.object(torch.version, "hip", None),
                patch.object(
                    DeviceProperties, "create", return_value=props._replace(cc=case.cc)
                ),
                inductor_config.patch(
                    {
                        "triton.dense_indexing": case.dense_indexing,
                        "triton.mix_order_reduction_run_loads": True,
                    }
                ),
            ):
                kernel = TritonKernel(
                    {"x": xnumel, "r0_": rnumel},
                    features=SIMDKernelFeatures([], xnumel, rnumel),
                    override_persistent_reduction=case.persistent,
                    override_cooperative_reduction=case.cooperative,
                )
                kernel.mix_order_reduction = True
                s0 = sympy.Symbol("s0", integer=True, positive=True)
                with (
                    V.set_kernel_handler(kernel),
                    patch.object(
                        kernel.range_trees[-1], "numel", s0 if symbolic else rnumel
                    ),
                ):
                    x, r = (tree.full_range().symbol() for tree in kernel.range_trees)
                    run = FloorDiv(r, 16)
                    setup = kernel.body.getvalue()
                    loads = [
                        run_load(8 * x + run),
                        # 48 does not divide 128, so runs are gcd(128, 48) = 16 long.
                        run_load(8 * x + FloorDiv(r, 48)),
                        # ModularIndexing(r, 1, 8) gives runs of 1, below the minimum.
                        run_load(8 * x + run + ModularIndexing(r, 1, 8)),
                        # A bare r0 term changes the address within a run.
                        run_load(8 * x + run + r),
                        # indexing() already broadcast this address.
                        run_load(8 * x + run, expand_str="[XBLOCK, R0_BLOCK]"),
                        # expand() cannot rebuild this shape. No run index is emitted.
                        run_load(8 * x + FloorDiv(r, 32), shape=("1", "R0_BLOCK")),
                    ]
                if change:
                    self.assertEqual(loads, [None] * 6)
                    # Rejected loads emit nothing.
                    self.assertEqual(kernel.body.getvalue(), setup)
                    continue
                # Both run loads read one lane per run of 16 at tmp0 = tl.arange(0, 8).
                # The rejected loads emit nothing.
                self.assertEqual(
                    kernel.body.getvalue(), setup + "tmp0 = tl.arange(0, 8)[None, :]\n"
                )
                expected = [
                    ReductionRunLoad(index, ("XBLOCK", "8"), 16, ("XBLOCK", "R0_BLOCK"))
                    for index in ("tmp0 + 8*x0", "8*x0 + (tmp0 // 3)")
                ]
                self.assertEqual(loads, expected + [None] * 4)

    def test_reduction_invariant_load_indexing_unknown_mask(self):
        self._stack.enter_context(self._graph.set_current_device(torch.device("cuda")))
        xnumel = sympy.Integer(65)
        rnumel = sympy.Integer(65)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )

        with V.set_kernel_handler(kernel):
            scalar_mask = TritonCSEVariable(
                "tmp0", ValueRanges.unknown(), torch.bool, shape=("1", "1")
            )
            indirect = kernel.cse.namedvar("tmp1", dtype=torch.int64, shape=("1", "1"))
            self.assertIsInstance(indirect, TritonCSEVariable)
            indirect_index = sympy.Symbol(indirect.name, integer=True)

            with patch.object(kernel, "_load_mask", scalar_mask):
                resolved_options = kernel.indexing(
                    indirect_index,
                    allow_reduction_invariant_indexing=True,
                )
                indirect.mask_vars.add("unknown_mask")
                options = kernel.indexing(
                    indirect_index,
                    allow_reduction_invariant_indexing=True,
                )

            self.assertIsInstance(resolved_options, IndexingOptions)
            self.assertTrue(resolved_options.reduction_axes_omitted)
            self.assertIsInstance(options, IndexingOptions)
            self.assertFalse(options.reduction_axes_omitted)
            self.assertEqual(
                tuple(map(str, options.expand_shape or ())),
                ("XBLOCK", "R0_BLOCK"),
            )

    def test_reduction_invariant_load_indexing_schedule_guards(self):
        self._stack.enter_context(self._graph.set_current_device(torch.device("cuda")))
        xnumel = sympy.Integer(65)
        rnumel = sympy.Integer(65)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )

        with V.set_kernel_handler(kernel):
            x_tree = kernel.range_trees[0]
            x_index = x_tree.full_range().symbol()
            scalar_mask = TritonCSEVariable(
                "tmp0", ValueRanges.unknown(), torch.bool, shape=("1", "1")
            )
            x_mask = TritonCSEVariable(
                "tmp1", ValueRanges.unknown(), torch.bool, shape=("XBLOCK", "1")
            )
            invariant_index = sympy.Symbol("s0", integer=True, positive=True)
            for guarded_mode in (
                "cooperative_reduction",
                "mix_order_reduction",
            ):
                with (
                    self.subTest(guarded_mode=guarded_mode),
                    patch.object(kernel, guarded_mode, True),
                ):
                    with patch.object(kernel, "_load_mask", scalar_mask):
                        options = kernel.indexing(
                            invariant_index,
                            allow_reduction_invariant_indexing=True,
                        )
                        self.assertIsInstance(options, IndexingOptions)
                        self.assertFalse(options.reduction_axes_omitted)
                    with patch.object(kernel, "_load_mask", x_mask):
                        options = kernel.indexing(
                            x_index,
                            allow_reduction_invariant_indexing=True,
                        )
                        self.assertIsInstance(options, IndexingOptions)
                        self.assertFalse(options.reduction_axes_omitted)

    def test_reduction_invariant_load_indexing_copy_shape(self):
        xnumel = sympy.Integer(65)
        rnumel = sympy.Integer(65)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )

        with V.set_kernel_handler(kernel):
            x_index = kernel.range_trees[0].full_range().symbol()
            x_mask = TritonCSEVariable(
                "tmp0", ValueRanges.unknown(), torch.bool, shape=("XBLOCK", "1")
            )
            with patch.object(kernel, "_load_mask", x_mask):
                options = kernel.indexing(
                    x_index,
                    copy_shape=("XBLOCK", "R0_BLOCK"),
                    allow_reduction_invariant_indexing=True,
                )

        self.assertIsInstance(options, IndexingOptions)
        self.assertFalse(options.reduction_axes_omitted)
        self.assertEqual(options.expand_shape, ("XBLOCK", "R0_BLOCK"))

    def test_reduction_invariant_load_indexing_override_mask(self):
        xnumel = sympy.Integer(65)
        rnumel = sympy.Integer(65)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )

        with V.set_kernel_handler(kernel):
            x_tree, r_tree = kernel.range_trees
            x_index = x_tree.full_range().symbol()
            override_mask = r_tree.mask_name()
            x_mask = TritonCSEVariable(
                "tmp0", ValueRanges.unknown(), torch.bool, shape=("XBLOCK", "1")
            )
            with patch.object(kernel, "_load_mask", x_mask):
                options = kernel.indexing(
                    x_index,
                    override_mask=override_mask,
                    allow_reduction_invariant_indexing=True,
                )

        self.assertIsInstance(options, IndexingOptions)
        self.assertFalse(options.reduction_axes_omitted)
        self.assertEqual(options.expand_shape, ("XBLOCK", "R0_BLOCK"))
        self.assertIn(override_mask, options.mask_vars)

    @inductor_config.patch("triton.divisible_by_16", True)
    def test_config_of_sizearg(self):
        from torch._inductor.utils import (
            get_triton_attrs_descriptor_version,
            TritonAttrsDescriptorVersion,
        )

        two = sympy.Integer(2)
        eight = sympy.Integer(8)
        sixteen = sympy.Integer(16)
        s0 = sympy.Symbol("s0", positive=True, integer=True)
        s1 = sympy.Symbol("s1", positive=True, integer=True)

        def _check_divisibility(expected_divisible_indices, config):
            if get_triton_attrs_descriptor_version() in {
                TritonAttrsDescriptorVersion.V1_COMPILER,
                TritonAttrsDescriptorVersion.V0_NO_TRITON,
            }:
                self.assertEqual(expected_divisible_indices, config.divisible_by_16)
            elif get_triton_attrs_descriptor_version() in {
                TritonAttrsDescriptorVersion.V2_BACKENDS,
                TritonAttrsDescriptorVersion.V3_BACKENDS_TUPLE,
            }:
                self.assertEqual(expected_divisible_indices, config.divisibility_16)
            else:
                if (
                    get_triton_attrs_descriptor_version()
                    != TritonAttrsDescriptorVersion.V4_DICT
                ):
                    raise AssertionError
                self.assertIsInstance(config, dict)

                for idx in expected_divisible_indices:
                    # config is in the form
                    # {(idx,): [["tt.divisibility", 16]]}
                    # where (idx,) is a tuple in order to support tuple inputs to triton kernels.
                    self.assertTrue((idx,) in config)
                    self.assertTrue(["tt.divisibility", 16] in config[(idx,)])

        _check_divisibility(
            (2,),
            triton_utils.config_of(
                [
                    SizeArg("A", two),  # no
                    SizeArg("B", eight),  # no
                    SizeArg("C", sixteen),  # yes
                    SizeArg("D", s0),  # no
                    SizeArg("E", s1),  # no
                ]
            ),
        )

        _check_divisibility(
            (0, 2, 4, 5, 6),
            triton_utils.config_of(
                [
                    SizeArg("A", two * eight),  # 0: yes
                    SizeArg("B", eight * s0),  # 1: no
                    SizeArg("C", two * eight * s0),  # 2: yes
                    SizeArg("D", s0 * s1),  # 3: no
                    SizeArg("E", sixteen * s0),  # 4: yes
                    SizeArg("F", sixteen * eight * s0 * s1),  # 5: yes
                    SizeArg("G", two * eight * s0 * s1),  # 6: yes
                ]
            ),
        )

        _check_divisibility(
            (0,),
            triton_utils.config_of(
                [SizeArg("A", sixteen), SizeArg("B", sixteen)],
                divisible_by_16_exclusions=(1,),
            ),
        )
        self.assertEqual(
            triton_utils.equal_1_arg_indices(
                [SizeArg("A", sympy.S.One), SizeArg("B", sympy.S.One)],
                exclusions=(1,),
            ),
            (0,),
        )

    def test_config_of_sizearg_with_check_constraint(self):
        from torch.utils._sympy.functions import Mod

        s2 = sympy.Symbol("s2", positive=True, integer=True)

        self.assertFalse(
            V.graph.sizevars.statically_known_multiple_of(s2, 16),
        )

        shape_env = V.graph.sizevars.shape_env
        shape_env.axioms[sympy.Eq(Mod(s2, 16), 0)] = sympy.true

        self.assertTrue(
            V.graph.sizevars.statically_known_multiple_of(s2, 16),
        )

    @inductor_config.patch("triton.divisible_by_16", True)
    def test_config_of_skips_graph_input_tensor_divisibility_for_cpp_wrapper_jit(self):
        from torch._inductor.utils import (
            get_triton_attrs_descriptor_version,
            TritonAttrsDescriptorVersion,
        )

        def _has_divisibility_16(config, idx):
            if get_triton_attrs_descriptor_version() in {
                TritonAttrsDescriptorVersion.V1_COMPILER,
                TritonAttrsDescriptorVersion.V0_NO_TRITON,
            }:
                return idx in config.divisible_by_16
            if get_triton_attrs_descriptor_version() in {
                TritonAttrsDescriptorVersion.V2_BACKENDS,
                TritonAttrsDescriptorVersion.V3_BACKENDS_TUPLE,
            }:
                return idx in config.divisibility_16
            self.assertIsInstance(config, dict)
            return (idx,) in config and ["tt.divisibility", 16] in config[(idx,)]

        input_arg = TensorArg(name="in_ptr0", buffer="arg0_1", dtype=torch.float32)
        buffer_arg = TensorArg(name="out_ptr0", buffer="buf0", dtype=torch.float32)
        V.graph.graph_inputs[input_arg.buffer] = object()

        original_cpp_wrapper = V.graph.cpp_wrapper
        original_aot_mode = V.graph.aot_mode
        original_graph_input_names = list(V.graph.graph_input_names)
        original_inputs_to_check = V.graph.inputs_to_check
        try:
            V.graph.graph_input_names = [input_arg.buffer]
            with patch.object(triton_utils, "is_unaligned_buffer", return_value=False):

                def _check(input_divisible, buffer_divisible, *, skip=False):
                    triton_config = triton_utils.config_of(
                        [input_arg, buffer_arg],
                        skip_cpp_wrapper_input_tensor_alignment=skip,
                    )
                    self.assertEqual(
                        input_divisible, _has_divisibility_16(triton_config, 0)
                    )
                    self.assertEqual(
                        buffer_divisible, _has_divisibility_16(triton_config, 1)
                    )

                V.graph.cpp_wrapper = False
                _check(True, True)

                V.graph.cpp_wrapper = True
                V.graph.aot_mode = False
                _check(True, True)

                V.graph.inputs_to_check = ()
                _check(True, True, skip=True)

                V.graph.inputs_to_check = (0,)
                _check(False, True, skip=True)

                V.graph.aot_mode = True
                _check(True, True, skip=True)
        finally:
            V.graph.cpp_wrapper = original_cpp_wrapper
            V.graph.aot_mode = original_aot_mode
            V.graph.graph_input_names = original_graph_input_names
            V.graph.inputs_to_check = original_inputs_to_check
            V.graph.graph_inputs.pop(input_arg.buffer, None)

    def test_cpp_wrapper_python_fallback_return_slots_skip_mutation_outputs(self):
        original_cpp_wrapper = V.graph.cpp_wrapper
        try:
            V.graph.cpp_wrapper = True
            with torch.library._scoped_library(
                "cpp_wrapper_fallback_test", "FRAGMENT"
            ) as m:
                m.define(
                    "mutate_and_return_(Tensor(a!) out, Tensor x, str tag) -> Tensor"
                )

                op_overload = (
                    torch.ops.cpp_wrapper_fallback_test.mutate_and_return_.default
                )
                wrapper = CppWrapperCpu()
                mutation_output = object.__new__(ir.MutationOutput)
                raw_args = [
                    SimpleNamespace(codegen_reference=lambda: "out_handle"),
                    SimpleNamespace(codegen_reference=lambda: "x_handle"),
                    "tag",
                ]

                wrapper.generate_fallback_kernel_with_runtime_lookup_python(
                    "buf",
                    "test_kernel",
                    op_overload,
                    raw_args=raw_args,
                    output_args=["mutated", "actual"],
                    raw_outputs=[mutation_output, object()],
                )

                code = "\n".join(str(line) for line in wrapper.lines)
                self.assertIn(
                    "actual = reinterpret_cast<AtenTensorHandle>("
                    "PyCapsule_GetPointer(py_buf.get(), NULL));",
                    code,
                )
                self.assertNotIn("PyList_GET_ITEM(py_buf.get(), 1)", code)
                self.assertNotIn("RAIIAtenTensorHandle mutated;", code)
        finally:
            V.graph.cpp_wrapper = original_cpp_wrapper

    def test_pow_uses_active_override_constant_lowering(self):
        exponent = CSEVariable("ks0", ValueRanges.unknown(), torch.int64)

        class TestTritonKernelOverrides(TritonKernelOverrides):
            @classmethod
            def constant(cls, value, dtype):
                return f"custom_constant({value}, {dtype})"

        self.assertEqual(
            TestTritonKernelOverrides.pow(2, exponent),
            "libdevice.pow(custom_constant(2, torch.float64), (ks0).to(tl.float64))",
        )

    def test_pow_preserves_integer_dtype_for_unsigned_scalar_exponents(self):
        exponent = CSEVariable("ks0", ValueRanges.unknown(), torch.uint32)

        self.assertEqual(
            DtypePropagationOpsHandler().pow(2, exponent),
            promote_types([2, exponent]),
        )

    def test_pow_uses_integer_helper_for_unsigned_scalar_exponents(self):
        exponent = CSEVariable("ks0", ValueRanges.unknown(), torch.uint32)

        class TestTritonKernelOverrides(TritonKernelOverrides):
            @classmethod
            def constant(cls, value, dtype):
                return f"custom_constant({value}, {dtype})"

        self.assertEqual(
            TestTritonKernelOverrides.pow(3, exponent),
            "triton_helpers.pow_integer(custom_constant(3, torch.uint32), ks0)",
        )

    def test_materialize_trunc_to_float_expr_preserves_integer_subexpressions(self):
        s0 = sympy.Symbol("s0")

        trunc_expr = TruncToInt(s0)
        self.assertEqual(
            _materialize_trunc_to_float_expr(trunc_expr, torch.float64),
            TruncToFloat(s0),
        )

        integer_expr = FloorDiv(trunc_expr, sympy.Integer(5))
        self.assertEqual(
            _materialize_trunc_to_float_expr(integer_expr, torch.float64),
            integer_expr,
        )

        predicate_expr = sympy.Eq(trunc_expr, sympy.Integer(9007199254740993))
        self.assertEqual(
            _materialize_trunc_to_float_expr(predicate_expr, torch.float64),
            predicate_expr,
        )

        float_expr = sympy.Float(0.5) + trunc_expr
        self.assertEqual(
            _materialize_trunc_to_float_expr(float_expr, torch.float64),
            sympy.Float(0.5) + TruncToFloat(s0),
        )

    def test_rounding_to_int_printer_dispatches_sympy_composite(self):
        x = sympy.Symbol("x")
        expr = CeilToInt(2 * FloorToInt(x))
        self.assertIs(expr.func, CeilToInt)

        with V.set_kernel_handler(
            SimpleNamespace(index_dtype_or_placeholder="tl.int32")
        ):
            self.assertEqual(
                texpr(expr),
                "triton_helpers.rounding_to_int(2*triton_helpers.rounding_to_int(x, tl.int32, 'floor'), tl.int32, 'ceil')",
            )

    def test_trunc_to_float_printer_uses_helper(self):
        expr = TruncToFloat(sympy.Symbol("x", integer=True))
        with patch(
            "torch._inductor.codegen.triton.TritonPrinter._get_scalar_float_type",
            return_value="tl.float64",
        ):
            self.assertEqual(
                texpr(expr),
                "triton_helpers.trunc_to_float(x, tl.float64)",
            )

    @parametrize("scheduled", [False, True])
    @parametrize(
        "shape, stride, expected",
        [
            ((32, 32), (32, 1), True),
            ((2**30 - 1,), (1,), True),
            ((2**30,), (1,), False),
            ((2,), (2**30,), False),
        ],
    )
    def test_constant_pointer_range_survives_scheduling(
        self, scheduled, shape, stride, expected
    ):
        self._graph.constants["weight"] = torch.empty_strided(
            shape, stride, dtype=torch.float16, device="meta"
        )
        scheduler = Mock()
        scheduler.get_buffer_layout.side_effect = KeyError("weight")
        arg = TensorArg(name="in_ptr0", buffer="weight", dtype=torch.float16)

        with patch.object(self._graph, "scheduler", scheduler if scheduled else None):
            self.assertEqual(triton_utils._is_tensor_within_2gb(arg), expected)

    @parametrize("scheduled", [False, True])
    @parametrize(
        "storage_numel, expected",
        [(2**30 - 1, True), (2**30, False), (2**30 + 1, False)],
    )
    def test_constant_pointer_range_checks_backing_storage(
        self, scheduled, storage_numel, expected
    ):
        self._graph.constants["weight"] = torch.empty(
            storage_numel, dtype=torch.float16, device="meta"
        )[:32]
        scheduler = Mock()
        scheduler.get_buffer_layout.side_effect = KeyError("weight")
        arg = TensorArg(name="in_ptr0", buffer="weight", dtype=torch.float16)

        with patch.object(self._graph, "scheduler", scheduler if scheduled else None):
            self.assertEqual(triton_utils._is_tensor_within_2gb(arg), expected)

    @inductor_config.patch("triton.emit_pointer_range_32", True)
    def test_config_of_emit_pointer_range_32_enabled(self):
        from torch._inductor.utils import (
            get_triton_attrs_descriptor_version,
            TritonAttrsDescriptorVersion,
        )

        sixteen = sympy.Integer(16)
        s0 = sympy.Symbol("s0", positive=True, integer=True)

        config = triton_utils.config_of(
            [SizeArg("A", sixteen), SizeArg("B", s0)],
            pointer_range_override=(0,),
        )

        if get_triton_attrs_descriptor_version() in {
            TritonAttrsDescriptorVersion.V0_NO_TRITON,
            TritonAttrsDescriptorVersion.V1_COMPILER,
            TritonAttrsDescriptorVersion.V2_BACKENDS,
            TritonAttrsDescriptorVersion.V3_BACKENDS_TUPLE,
        }:
            self.assertEqual(config.pointer_range_32, (0,))
        else:
            self.assertIsInstance(config, dict)
            self.assertIn(["tt.pointer_range", 32], config[(0,)])

    @inductor_config.patch("triton.emit_pointer_range_32", False)
    def test_config_of_emit_pointer_range_32_disabled(self):
        from torch._inductor.utils import (
            get_triton_attrs_descriptor_version,
            TritonAttrsDescriptorVersion,
        )

        sixteen = sympy.Integer(16)
        s0 = sympy.Symbol("s0", positive=True, integer=True)

        config = triton_utils.config_of(
            [SizeArg("A", sixteen), SizeArg("B", s0)],
            pointer_range_override=(),
        )

        if get_triton_attrs_descriptor_version() in {
            TritonAttrsDescriptorVersion.V0_NO_TRITON,
            TritonAttrsDescriptorVersion.V1_COMPILER,
            TritonAttrsDescriptorVersion.V2_BACKENDS,
            TritonAttrsDescriptorVersion.V3_BACKENDS_TUPLE,
        }:
            self.assertEqual(config.pointer_range_32, ())
        else:
            self.assertIsInstance(config, dict)
            if (0,) in config:
                self.assertNotIn(["tt.pointer_range", 32], config[(0,)])

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_pointer_range_in_generated_code(self):
        """Verify tt.pointer_range=32 appears in generated Triton code on HIP."""

        def fn(x):
            return x + 1

        x = torch.randn(64, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        _, code = run_and_get_code(torch.compile(fn), x)
        code_str = " ".join(code)
        self.assertIn("tt.pointer_range", code_str)

    def _pointwise_kernel(self, numel=12):
        with self._graph.set_current_device(torch.device("cpu")):
            return TritonKernel(
                {"x": sympy.Integer(numel)},
                features=SIMDKernelFeatures([], sympy.Integer(numel)),
            )

    def test_record_negative_offset_non_hip(self):
        kernel = self._pointwise_kernel()
        self._graph.inputs_with_negative_as_strided_offset.add("arg0")
        with (
            patch.object(torch.version, "hip", None),
            patch.object(
                sympy, "expand", side_effect=AssertionError("unexpected expand")
            ),
        ):
            kernel._record_negative_offset("arg0", sympy.Integer(-6))
        self.assertFalse(kernel.negative_offset_found)

    @parametrize("rebased", [False, True])
    @parametrize("index", [-6, None])
    def test_record_negative_offset_rebase(self, rebased, index):
        kernel = self._pointwise_kernel()
        if rebased:
            self._graph.inputs_with_negative_as_strided_offset.add("arg0")
        # None stands for an index only known at runtime, as in bucketize.
        index = None if index is None else sympy.Integer(index)
        with patch.object(torch.version, "hip", "test"):
            kernel._record_negative_offset("arg0", index)
        self.assertEqual(kernel.negative_offset_found, rebased)

    @parametrize("precomputed", [False, True])
    def test_record_negative_offset_symbolic_rebase(self, precomputed):
        kernel = self._pointwise_kernel()
        size = make_symbol(SymT.SIZE, 0)
        self._graph.sizevars.shape_env.var_to_range[size] = ValueRanges(6, 12)
        self._graph.inputs_with_negative_as_strided_offset.add("arg0")
        offset = size + 1
        if precomputed:
            offset = self._graph.sizevars.lookup_precomputed_size(offset)
        with kernel, patch.object(torch.version, "hip", "test"):
            x = kernel.range_trees[0].full_range().symbol()
            # x + offset - 2 has a negative term but is at least 5, which only
            # the bounds analysis on the replaced precomputed size can show.
            for index in (x + offset, x + offset - 2):
                kernel._record_negative_offset("arg0", index)
                self.assertFalse(kernel.negative_offset_found)
            kernel._record_negative_offset("arg0", x - offset)
            self.assertTrue(kernel.negative_offset_found)

    def test_record_negative_offset_constant_identity(self):
        kernel = self._pointwise_kernel()
        self._graph.inputs_with_negative_as_strided_offset.add("arg0")
        with patch.object(torch.version, "hip", "test"):
            kernel._record_negative_offset("arg0", Identity(sympy.Integer(-6)) + 1)
        self.assertTrue(kernel.negative_offset_found)

    def test_record_negative_offset_store_to_mutated_input(self):
        kernel = self._pointwise_kernel()
        self._graph.inputs_with_negative_as_strided_offset.add("arg0")
        scheduler = MagicMock(mutation_real_name={"buf0": "arg0"})
        with (
            patch.object(self._graph, "scheduler", scheduler),
            patch.object(torch.version, "hip", "test"),
        ):
            kernel._record_negative_offset("buf0", sympy.Integer(-6))
        self.assertTrue(kernel.negative_offset_found)

    @parametrize("hip", [None, "test"])
    @parametrize("offset", [0, 6, 7])
    def test_negative_as_strided_rebase_marker(self, hip, offset):
        from torch._inductor.lowering import as_strided

        x = ir.TensorBox.create(
            ir.InputBuffer(
                name="arg0",
                layout=ir.FixedLayout(
                    torch.device("cpu"), torch.float32, [sympy.Integer(6)]
                ),
            )
        )
        self._graph.graph_input_storage_offsets["arg0"] = sympy.Integer(6)
        with patch.object(torch.version, "hip", hip):
            as_strided(x, [sympy.Integer(6)], [sympy.Integer(1)], offset)
        self.assertEqual(
            "arg0" in self._graph.inputs_with_negative_as_strided_offset,
            hip is not None and offset < 6,
        )

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @inductor_config.patch("triton.emit_pointer_range_32", True)
    @parametrize(
        "case", ["pad", "as_strided", "masked_as_strided", "elementwise", "cat"]
    )
    def test_pointer_range_negative_rebase(self, case):
        self._skip_unless_annotation_is_literal()

        def fn(x):
            if case == "pad":
                return torch.nn.functional.pad(x, (64, 64)) + 1
            if case == "as_strided":
                return x.as_strided((12,), (1,), 0) + 1
            if case == "masked_as_strided":
                return (
                    torch.nn.functional.pad(x.as_strided((12,), (1,), 0), (64, 64)) + 1
                )
            if case == "cat":
                return torch.cat((x, x)) + 1
            return x + 1

        # Padding a shifted input is safe; padding an explicitly rebased view
        # still has active negative lanes relative to that same input pointer.
        x = torch.arange(12, device=GPU_TYPE, dtype=torch.float32)[6:]
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual, fn(x))
        self.assertEqual(
            " ".join(code).count("tt.pointer_range"),
            0 if case in ("as_strided", "masked_as_strided") else 2,
        )

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @inductor_config.patch("triton.emit_pointer_range_32", True)
    @parametrize("op", ["fill", "copy"])
    def test_pointer_range_negative_rebase_store(self, op):
        self._skip_unless_annotation_is_literal()

        def fn(x, y):
            view = x.as_strided((12,), (1,), 0)
            if op == "fill":
                view.fill_(3.0)
            else:
                view.copy_(y)

        # The kernel only stores through the rebased view; the whole storage,
        # including the six elements before ``x``, must be written.
        y = torch.arange(100, 112, device=GPU_TYPE, dtype=torch.float32)
        expected = torch.arange(12, device=GPU_TYPE, dtype=torch.float32)
        fn(expected[6:], y)
        actual = torch.arange(12, device=GPU_TYPE, dtype=torch.float32)
        _, code = run_and_get_code(torch.compile(fn, fullgraph=True), actual[6:], y)
        self.assertEqual(actual, expected)
        self.assertEqual(" ".join(code).count("tt.pointer_range"), 0)

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @inductor_config.patch("triton.emit_pointer_range_32", True)
    @parametrize("op", ["bucketize", "searchsorted_2d", "searchsorted_sorter"])
    def test_pointer_range_negative_rebase_lookup(self, op):
        self._skip_unless_annotation_is_literal()

        def fn(x, values, boundaries):
            view = x.as_strided((12,), (1,), 0)
            if op == "bucketize":
                return torch.bucketize(values, view)
            if op == "searchsorted_2d":
                return torch.searchsorted(view.view(2, 6), values.view(2, -1))
            return torch.searchsorted(boundaries, values, sorter=view)

        # The binary search reads the six storage elements before ``x``. For
        # the sorter case they hold the order of the descending boundaries.
        storage = torch.arange(18, device=GPU_TYPE)
        if op == "searchsorted_sorter":
            storage[:12] = torch.arange(11, -1, -1, device=GPU_TYPE)
        else:
            storage = storage.float()
        x = storage[6:]
        values = torch.linspace(-1, 12, 512, device=GPU_TYPE)
        boundaries = torch.arange(11, -1, -1, device=GPU_TYPE, dtype=torch.float32)
        actual, code = run_and_get_code(
            torch.compile(fn, fullgraph=True), x, values, boundaries
        )
        self.assertEqual(actual, fn(x, values, boundaries))
        self.assertEqual(" ".join(code).count("tt.pointer_range"), 0)

    def _skip_unless_annotation_is_literal(self):
        """Only the V4 descriptor puts ``tt.pointer_range`` in the generated code.

        Earlier versions carry it as a ``pointer_range_32`` field on a descriptor
        object, so asserting on the literal string would pass whatever the code did.
        """
        from torch._inductor.utils import (
            get_triton_attrs_descriptor_version,
            TritonAttrsDescriptorVersion,
        )

        if (
            get_triton_attrs_descriptor_version()
            != TritonAttrsDescriptorVersion.V4_DICT
        ):
            self.skipTest(
                "tt.pointer_range is only literal with the V4 attrs descriptor"
            )

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @inductor_config.patch({"freezing": True, "triton.emit_pointer_range_32": True})
    def test_constant_pointer_range_in_generated_code(self):
        self._skip_unless_annotation_is_literal()

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "weight", torch.randn(32, 32, device=GPU_TYPE, dtype=torch.float16)
                )

            def forward(self, x):
                return x + self.weight

        x = torch.randn(32, 32, device=GPU_TYPE, dtype=torch.float32)
        with torch.no_grad():
            _, kernels = run_and_get_kernels(
                torch.compile(Module().eval(), fullgraph=True), x, remove_quote=True
            )
        self.assertEqual(len(kernels), 1)
        meta = next(
            keyword.value
            for node in ast.walk(ast.parse(kernels[0]))
            if isinstance(node, ast.Call)
            for keyword in node.keywords
            if keyword.arg == "triton_meta"
        )
        meta = {key.value: value for key, value in zip(meta.keys, meta.values)}
        signature = ast.literal_eval(meta["signature"])
        configs = ast.literal_eval(meta["configs"])
        # Only the frozen weight has an fp16 pointer; input and output are fp32.
        weight_indices = [
            idx for idx, dtype in enumerate(signature.values()) if dtype == "*fp16"
        ]
        self.assertEqual(len(weight_indices), 1)
        self.assertIn(["tt.pointer_range", 32], configs[0][(weight_indices[0],)])

    @staticmethod
    def _flex_inputs(requires_grad=False):
        return [
            torch.randn(
                1,
                4,
                256,
                64,
                device=GPU_TYPE,
                dtype=torch.float16,
                requires_grad=requires_grad,
            )
            for _ in range(3)
        ]

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_pointer_range_applied_to_template_kernel(self):
        """A template kernel without atomics must still be tagged.

        The positive half of the two tests below: without it, a regression that
        dropped the annotation for every template kernel -- losing buffer ops on
        every matmul and attention kernel on ROCm -- would leave them all green.
        """
        self._skip_unless_annotation_is_literal()
        from torch.nn.attention.flex_attention import flex_attention

        q, k, v = self._flex_inputs()
        _, kernels = run_and_get_kernels(
            torch.compile(flex_attention, fullgraph=True), q, k, v, remove_quote=True
        )
        templates = [x for x in kernels if "triton_tem_" in x]
        self.assertTrue(templates, "no template kernel was generated")
        self.assertTrue(
            any("tt.pointer_range" in x for x in templates),
            "template kernel without atomics should carry tt.pointer_range",
        )

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @inductor_config.patch("triton.emit_pointer_range_32", False)
    def test_pointer_range_disabled_for_template_kernels(self):
        """The config flag must reach template kernels, not just the pointwise path.

        Template kernels build their own triton_meta in
        TritonTemplateKernel.jit_lines() rather than going through
        TritonKernel.codegen_kernel(), so the two can disagree.
        """
        self._skip_unless_annotation_is_literal()
        from torch.nn.attention.flex_attention import flex_attention

        q, k, v = self._flex_inputs()
        _, kernels = run_and_get_kernels(
            torch.compile(flex_attention, fullgraph=True), q, k, v, remove_quote=True
        )
        templates = [x for x in kernels if "triton_tem_" in x]
        self.assertTrue(templates, "no template kernel was generated")
        for kernel in templates:
            self.assertNotIn("tt.pointer_range", kernel)

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_pointer_range_not_applied_to_template_kernel_with_atomics(self):
        """Kernels using atomics must not be tagged, including template kernels.

        A score_mod capturing a tensor that requires grad makes the flex_attention
        backward accumulate into it with tl.atomic_add. Tagging that kernel lets the
        backend pick buffer atomics, which are far slower than global atomics when
        many lanes target the same address.
        """
        self._skip_unless_annotation_is_literal()
        from torch.nn.attention.flex_attention import flex_attention

        q, k, v = self._flex_inputs(requires_grad=True)
        bias = torch.randn(4, device=GPU_TYPE, dtype=torch.float16, requires_grad=True)

        def score_mod(score, b, h, q_idx, kv_idx):
            return score + bias[h]

        def fwd_bwd(q, k, v):
            out = torch.compile(flex_attention, fullgraph=True)(
                q, k, v, score_mod=score_mod
            )
            out.sum().backward()
            return out

        _, kernels = run_and_get_kernels(fwd_bwd, q, k, v, remove_quote=True)
        atomic = [x for x in kernels if re.search(r"tl\.atomic_\w+", x)]
        # the whole point is the *template* kernel, so a pointwise atomic kernel
        # alone would not exercise this
        self.assertTrue(
            any("triton_tem_" in x for x in atomic),
            "no template kernel using atomics was generated",
        )
        for kernel in atomic:
            self.assertNotIn("tt.pointer_range", kernel)

    def test_is_multiple_of_rules(self):
        """Test structural divisibility rules in _is_multiple_of."""
        from torch.utils._sympy.functions import FloorDiv, Mod

        sv = V.graph.sizevars
        shape_env = sv.shape_env

        s1 = sympy.Symbol("s1", positive=True, integer=True)
        s2 = sympy.Symbol("s2", positive=True, integer=True)
        s3 = sympy.Symbol("s3", positive=True, integer=True)

        # Product: any factor divisible → product divisible
        self.assertTrue(sv.statically_known_multiple_of(16 * s1, 16))
        self.assertTrue(sv.statically_known_multiple_of(4 * 4 * s1, 16))
        shape_env.axioms[sympy.Eq(Mod(s1, 16), 0)] = sympy.true
        self.assertTrue(sv.statically_known_multiple_of(s1 * s2, 16))
        self.assertFalse(sv.statically_known_multiple_of(s2 * s3, 16))

        # Sum: all terms divisible → sum divisible
        self.assertFalse(sv.statically_known_multiple_of(s1 + s2, 16))
        shape_env.axioms[sympy.Eq(Mod(s2, 16), 0)] = sympy.true
        self.assertTrue(sv.statically_known_multiple_of(s1 + s2, 16))
        self.assertTrue(sv.statically_known_multiple_of(s1 + 32, 16))
        self.assertFalse(sv.statically_known_multiple_of(s1 + 3, 16))

        # FloorDiv(a, b): a must be multiple of b*n
        self.assertFalse(sv.statically_known_multiple_of(FloorDiv(s1, 3), 16))
        shape_env.axioms[sympy.Eq(Mod(s3, 48), 0)] = sympy.true
        self.assertTrue(sv.statically_known_multiple_of(FloorDiv(s3, 3), 16))

        # Mod(a, b): both a and b must be multiples of n
        self.assertTrue(sv.statically_known_multiple_of(Mod(s1, 48), 16))
        s_nodiv = sympy.Symbol("s_nodiv", positive=True, integer=True)
        self.assertFalse(sv.statically_known_multiple_of(Mod(s_nodiv, 32), 16))
        self.assertFalse(sv.statically_known_multiple_of(Mod(s1, 7), 16))

        # Axiom fallback: bare symbol resolved via statically_known_true
        s4 = sympy.Symbol("s4", positive=True, integer=True)
        self.assertFalse(sv.statically_known_multiple_of(s4, 8))
        shape_env.axioms[sympy.Eq(Mod(s4, 8), 0)] = sympy.true
        self.assertTrue(sv.statically_known_multiple_of(s4, 8))

    def test_signature_of_fp8_dtypes(self):
        """fp8 dtypes should produce correct Triton pointer signatures via _type_of."""
        expected = {
            torch.float8_e4m3fn: "*fp8e4nv",
            torch.float8_e5m2: "*fp8e5",
            torch.float8_e4m3fnuz: "*fp8e4b8",
            torch.float8_e5m2fnuz: "*fp8e5b16",
        }
        for dtype, expected_sig in expected.items():
            arg = TensorArg(name="x", buffer="buf0", dtype=dtype)
            sig = triton_utils.signature_of(arg, size_dtype=None)
            self.assertEqual(
                sig, expected_sig, lambda msg: f"{msg}\nwrong signature for {dtype}"
            )

    def test_mtia_rank_zero_tensor_signature_uses_pointer(self):
        class FakeGraph:
            mutated_buffers = set()
            wrapper_code = SimpleNamespace(preserve_zero_dim_tensor_args=True)

            def is_unspec_arg(self, name):
                return True

            def get_current_device_or_throw(self):
                return torch.device("cpu")

        arg = TensorArg(name="in_ptr0", buffer="buf0", dtype=torch.float32)
        with V.set_graph_handler(FakeGraph()):
            self.assertFalse(triton_utils.should_unwrap_unspec_arg(arg.buffer))
            self.assertEqual(triton_utils.signature_of(arg, size_dtype=None), "*fp32")

    @unittest.skipUnless(has_triton_package(), "requires Triton package")
    def test_fp8_dtype_support_matrix(self):
        # The pinned Triton lists fp8e4nv from sm89 on; triton-windows on every arch.
        if not IS_WINDOWS:
            self.assertFalse(
                is_triton_fp8_dtype_supported(
                    torch.float8_e4m3fn, triton_backend="cuda", triton_arch=80
                )
            )
        self.assertTrue(
            is_triton_fp8_dtype_supported(
                torch.float8_e4m3fn, triton_backend="cuda", triton_arch=89
            )
        )
        self.assertTrue(
            is_triton_fp8_dtype_supported(
                torch.float8_e5m2, triton_backend="cuda", triton_arch=75
            )
        )
        self.assertFalse(
            is_triton_fp8_dtype_supported(
                torch.float8_e4m3fnuz, triton_backend="cuda", triton_arch=100
            )
        )
        self.assertFalse(
            is_triton_fp8_dtype_supported(
                torch.float8_e5m2fnuz, triton_backend="cuda", triton_arch=100
            )
        )
        self.assertTrue(
            is_triton_fp8_dtype_supported(
                torch.float8_e4m3fnuz, triton_backend="hip", triton_arch="gfx942"
            )
        )
        self.assertTrue(
            is_triton_fp8_dtype_supported(
                torch.float8_e5m2fnuz, triton_backend="hip", triton_arch="gfx942"
            )
        )

    def test_signature_of_float8_e4m3fn_uses_uint8_on_pre_sm89_cuda_inputs(self):
        class FakeGraph:
            mutated_buffers = set()

            def is_unspec_arg(self, name):
                return False

            def get_current_device_or_throw(self):
                return torch.device("cuda")

        props = DeviceProperties(
            type="cuda",
            index=0,
            multi_processor_count=1,
            cc=80,
            major=8,
        )
        arg = TensorArg(name="in_ptr0", buffer="buf0", dtype=torch.float8_e4m3fn)
        out_arg = TensorArg(name="out_ptr0", buffer="buf0", dtype=torch.float8_e4m3fn)

        with (
            patch.object(torch.version, "hip", None),
            V.set_graph_handler(FakeGraph()),
            patch.object(DeviceProperties, "create", return_value=props),
        ):
            self.assertEqual(triton_utils.signature_of(arg, size_dtype=None), "*u8")
            self.assertEqual(
                triton_utils.signature_of(out_arg, size_dtype=None), "*fp8e4nv"
            )

        with (
            patch.object(torch.version, "hip", None),
            V.set_graph_handler(FakeGraph()),
            patch.object(
                DeviceProperties, "create", return_value=props._replace(cc=89)
            ),
        ):
            self.assertEqual(
                triton_utils.signature_of(arg, size_dtype=None), "*fp8e4nv"
            )

    @inductor_config.patch("_use_fp64_for_unbacked_floats", True)
    @patch(
        "torch._inductor.codegen.triton_utils.device_supports_fp64",
        return_value=True,
    )
    def test_signature_to_meta_can_match_triton_python_float_signature(self, mock):
        class FakeGraph:
            current_device = torch.device("cuda")

        signature = [
            SizeArg("scale", 0.5),
            SizeArg("runtime_scale", make_symbol(SymT.UNBACKED_FLOAT, 0)),
        ]
        argdefs = [ArgName("scale"), ArgName("runtime_scale")]
        with V.set_graph_handler(FakeGraph()):
            self.assertEqual(
                triton_utils.signature_to_meta(
                    signature, size_dtype=None, argdefs=argdefs
                ),
                {"scale": "fp64", "runtime_scale": "fp64"},
            )
            self.assertEqual(
                triton_utils.signature_to_meta(
                    signature,
                    size_dtype=None,
                    argdefs=argdefs,
                    use_fp64_for_python_float=False,
                ),
                {"scale": "fp32", "runtime_scale": "fp32"},
            )

    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @patch("torch._inductor.codegen.triton.device_supports_fp64", return_value=False)
    @patch(
        "torch._inductor.codegen.triton_utils.device_supports_fp64",
        return_value=False,
    )
    def test_no_fp64_in_kernel_when_device_unsupported(self, mock1, mock2):
        """Compile a kernel with dynamic shape division to verify fp64 is
        downgraded to fp32 in the generated Triton kernel body when the device
        does not support fp64.

        ``x / x.shape[0]`` with dynamic shapes keeps the shape as a sympy
        symbol, so the int-to-float cast goes through TritonPrinter._print_ToFloat
        which respects device_supports_fp64().
        """
        import re

        def div_by_shape(x):
            return x / x.shape[0]

        x = torch.randn(16, 16, device=GPU_TYPE)
        compiled = torch.compile(div_by_shape, dynamic=True)
        _, kernels = run_and_get_kernels(compiled, x, remove_quote=True)
        # Extract only the function body (after ``def triton_...:``) to avoid
        # matching metadata like ``'has_fp64': True`` in DeviceProperties.
        matched_kernel_body = False
        for kernel in kernels:
            m = re.search(r"def triton_\w+\([^)]*\):\n(.*)", kernel, re.DOTALL)
            if m:
                matched_kernel_body = True
                body = m.group(1)
                self.assertNotIn("tl.float64", body)
                self.assertIn("tl.float32", body)
        self.assertTrue(
            matched_kernel_body,
            "Expected at least one generated Triton kernel body to match",
        )

    @unittest.skipUnless(torch.version.hip is not None, "pointer_range_32 is HIP-only")
    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_pointer_range_not_in_user_defined_triton_kernel(self):
        """User-defined Triton kernels should not get pointer_range_32."""
        import triton
        import triton.language as tl

        @triton.jit
        def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            tl.store(out_ptr + offsets, x + y, mask=mask)

        def fn(x, y):
            out = torch.empty_like(x)
            n = x.numel()

            def grid(meta):
                return (triton.cdiv(n, meta["BLOCK_SIZE"]),)

            add_kernel[grid](x, y, out, n, BLOCK_SIZE=128)
            return out

        x = torch.randn(64, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        y = torch.randn(64, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        _, code = run_and_get_code(torch.compile(fn), x, y)
        code_str = " ".join(code)
        self.assertNotIn("tt.pointer_range", code_str)

    @unittest.skipUnless(has_triton_package(), "requires Triton")
    def test_user_defined_triton_kernel_omits_root_jit_decorator(self):
        from torch._inductor.codegen.wrapper import (
            user_defined_triton_kernel_transitive_closure_source_code,
        )

        source = user_defined_triton_kernel_transitive_closure_source_code(
            root_decorator_for_codegen
        )
        self.assertNotIn("@triton.jit", source)
        self.assertIn("def root_decorator_for_codegen", source)
        self.assertNotIn("noinline=True", source)
        self.assertNotIn("debug=True", source)

    @parametrize("specialization_value", (1, 16))
    @unittest.skipUnless(
        HAS_GPU_AND_TRITON or (HAS_CPU and TRITON_HAS_CPU),
        "requires CPU or GPU Triton",
    )
    def test_user_defined_triton_kernel_honors_root_specialization_options(
        self, specialization_value
    ):
        from torch._inductor.codegen import wrapper

        def fn(x):
            out = torch.empty_like(x)
            root_specialization_for_codegen[(1,)](
                x,
                out,
                specialization_value,
                16,
                x.numel(),
                BLOCK_SIZE=128,
            )
            return out

        device = GPU_TYPE if HAS_GPU_AND_TRITON else "cpu"
        x = torch.randn(64, device=device)
        with patch.object(wrapper, "config_of", wraps=wrapper.config_of) as config_of:
            result, code = run_and_get_code(torch.compile(fn), x)

        self.assertEqual(result, x + specialization_value + 16)
        user_config_call = next(
            call
            for call in config_of.call_args_list
            if call.kwargs.get("pointer_range_override") == ()
        )
        self.assertEqual(user_config_call.kwargs["equal_to_1_exclusions"], (2,))
        self.assertEqual(user_config_call.kwargs["divisible_by_16_exclusions"], (2, 3))
        if specialization_value == 1:
            code_str = " ".join(code)
            self.assertIn("'specialization_value': 'i32'", code_str)
            self.assertNotIn("'specialization_value': 'constexpr'", code_str)

    @unittest.skipUnless(has_triton_package(), "requires Triton")
    def test_user_defined_triton_cache_keys_include_root_specialization(self):
        from torch._functorch._aot_autograd.autograd_cache import (
            AOTAutogradCacheDetails,
        )
        from torch._higher_order_ops.triton_kernel_wrap import (
            kernel_side_table,
            triton_kernel_wrapper_mutation,
        )
        from torch._inductor.codecache import FxGraphHashDetails

        graph = torch.fx.Graph()
        kernel_idx = kernel_side_table.add_kernel(root_specialization_for_codegen)
        constant_args_idx = kernel_side_table.add_constant_args({})
        graph.call_function(
            triton_kernel_wrapper_mutation,
            kwargs={
                "kernel_idx": kernel_idx,
                "constant_args_idx": constant_args_idx,
                "grid": [(1,)],
                "tma_descriptor_metadata": {},
                "kwargs": {},
            },
        )
        graph.output(None)
        gm = torch.fx.GraphModule({}, graph)

        fx_details = FxGraphHashDetails(gm, [], {}, [])
        self.assertEqual(fx_details.user_defined_triton_source[0][1:3], ((2,), (2, 3)))

        aot_details = object.__new__(AOTAutogradCacheDetails)
        with patch.object(
            AOTAutogradCacheDetails,
            "_iter_triton_kernels_from_node",
            return_value=[root_specialization_for_codegen],
        ):
            aot_sources = aot_details.get_triton_source_codes_from_gm(gm)
        self.assertEqual(aot_sources[0][1:], ((2,), (2, 3)))

    @unittest.skipUnless(
        HAS_GPU_AND_TRITON or (HAS_CPU and TRITON_HAS_CPU),
        "requires CPU or GPU Triton",
    )
    def test_user_defined_triton_kernel_without_alignment_specialization_metadata(
        self,
    ):
        from torch._inductor.codegen.wrapper import PythonWrapperCodegen

        def fn(x):
            out = torch.empty_like(x)
            root_decorator_for_codegen[(1,)](
                x,
                out,
                x.numel(),
                BLOCK_SIZE=128,
            )
            return out

        define_kernel = PythonWrapperCodegen.define_user_defined_triton_kernel

        def define_kernel_without_alignment_metadata(self, kernel, *args, **kwargs):
            # Older Triton KernelParam instances predate this attribute. Remove
            # it only during Inductor codegen so current Triton can capture the HOP.
            alignment_options = [
                getattr(param, "do_not_specialize_on_alignment", False)
                for param in kernel.params
            ]
            try:
                for param in kernel.params:
                    del param.do_not_specialize_on_alignment
                return define_kernel(self, kernel, *args, **kwargs)
            finally:
                for param, alignment_option in zip(kernel.params, alignment_options):
                    param.do_not_specialize_on_alignment = alignment_option

        device = GPU_TYPE if HAS_GPU_AND_TRITON else "cpu"
        x = torch.randn(64, device=device)
        with patch.object(
            PythonWrapperCodegen,
            "define_user_defined_triton_kernel",
            define_kernel_without_alignment_metadata,
        ):
            result, _ = run_and_get_code(torch.compile(fn), x)

        self.assertEqual(result, x + 1)

    @unittest.skipUnless(
        HAS_GPU_AND_TRITON or (HAS_CPU and TRITON_HAS_CPU),
        "requires CPU or GPU Triton",
    )
    def test_user_defined_triton_kernel_preserves_helper_noinline(self):
        from torch._inductor.codegen.wrapper import (
            user_defined_triton_kernel_transitive_closure_source_code,
        )

        source = user_defined_triton_kernel_transitive_closure_source_code(
            root_for_noinline_helper
        )
        decorator_idx = source.index("@triton.jit(")
        helper_idx = source.index("def noinline_helper_for_codegen")
        self.assertLess(decorator_idx, helper_idx)
        self.assertIn("noinline=True", source)
        self.assertNotIn("debug=True", source)
        self.assertNotIn("do_not_specialize", source)

        def fn(x):
            out = torch.empty_like(x)
            n_elements = x.numel()
            root_for_noinline_helper[(1,)](x, out, n_elements, BLOCK_SIZE=128)
            return out

        device = GPU_TYPE if HAS_GPU_AND_TRITON else "cpu"
        x = torch.randn(64, device=device)
        result, _ = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(result, x + 1)

    @unittest.skipUnless(has_triton_package(), "requires Triton")
    def test_user_defined_triton_kernel_preserves_aliased_helper_noinline(self):
        from torch._inductor.codegen.wrapper import (
            user_defined_triton_kernel_transitive_closure_source_code,
        )

        test_cases = (
            (root_for_aliased_jit_helper, "def aliased_jit_helper_for_codegen"),
            (
                root_for_module_aliased_jit_helper,
                "def module_aliased_jit_helper_for_codegen",
            ),
        )
        for root, helper_def in test_cases:
            source = user_defined_triton_kernel_transitive_closure_source_code(root)
            decorator_idx = source.index("@triton.jit(")
            helper_idx = source.index(helper_def)
            self.assertLess(decorator_idx, helper_idx)
            self.assertIn("noinline=True", source)
            self.assertNotIn("debug=True", source)

    @unittest.skipUnless(has_triton_package(), "requires Triton")
    def test_user_defined_triton_kernel_ignores_root_only_helper_option(self):
        from torch._inductor.codegen.wrapper import (
            user_defined_triton_kernel_transitive_closure_source_code,
        )

        source = user_defined_triton_kernel_transitive_closure_source_code(
            root_for_global_option_jit_helper
        )
        self.assertIn("@triton.jit\ndef global_option_jit_helper_for_codegen", source)
        self.assertNotIn("repr=", source)

    @unittest.skipUnless(
        HAS_GPU_AND_TRITON or (HAS_CPU and TRITON_HAS_CPU),
        "requires CPU or GPU Triton",
    )
    def test_user_defined_triton_kernel_non_builtin_constexpr(self):
        import triton
        import triton.language as tl

        @triton.jit
        def add_constexpr_kernel(
            x,
            out,
            n_elements,
            cfg: tl.constexpr,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            values = tl.load(x + offsets, mask=mask)
            tl.store(out + offsets, values + cfg.nested.offset, mask=mask)

        def fn(x):
            out = torch.empty_like(x)
            n_elements = x.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            add_constexpr_kernel[grid](
                x,
                out,
                n_elements,
                cfg=UserDefinedTritonKernelNestedConfig(
                    nested=UserDefinedTritonKernelConfigNamespace.Nested(offset=2)
                ),
                BLOCK_SIZE=128,
            )
            return out

        device = GPU_TYPE if HAS_GPU_AND_TRITON else "cpu"
        x = torch.randn(1024, device=device)
        actual = torch.compile(fn)(x)
        self.assertEqual(actual, x + 2)

    @unittest.skipUnless(
        HAS_GPU_AND_TRITON or (HAS_CPU and TRITON_HAS_CPU),
        "requires CPU or GPU Triton",
    )
    def test_user_defined_triton_kernel_python_float_arg_signature_matches_triton(self):
        import triton
        import triton.language as tl
        from triton.runtime.jit import mangle_type

        @triton.jit
        def scale_kernel(in_ptr, out_ptr, n_elements, scale, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, x * scale, mask=mask)

        def fn(x):
            out = torch.empty_like(x)
            n = x.numel()

            def grid(meta):
                return (triton.cdiv(n, meta["BLOCK_SIZE"]),)

            scale_kernel[grid](x, out, n, 0.5, BLOCK_SIZE=128)
            return out

        device = GPU_TYPE if HAS_GPU_AND_TRITON else "cpu"
        x = torch.randn(64, 64, device=device)
        result, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(result, x * 0.5)
        code_str = " ".join(code)
        expected_signature = mangle_type(0.5)
        self.assertIn(f"'scale': '{expected_signature}'", code_str)
        if expected_signature != "fp64":
            self.assertNotIn("'scale': 'fp64'", code_str)

    def test_imports_for_benchmark_kernel_multiline_get_raw_stream(self):
        # Regression: a backend whose import_get_raw_stream_as returns a
        # multi-line snippet (e.g. the CPU override, which MTIA uses) must not
        # break the textwrap.dedent of the benchmark-kernel imports. Formatting
        # before dedenting used to leave the imports indented (IndentationError).
        # TritonKernel and ComboKernel carry identical copies of this helper.
        from torch._inductor.codegen.triton_combo_kernel import ComboKernel

        class FakeDeviceOps:
            def import_get_raw_stream_as(self, name):
                return f"def {name}(_):\n    return 0"

        class FakeGraph:
            device_ops = FakeDeviceOps()

        for kernel_cls in (TritonKernel, ComboKernel):
            with V.set_graph_handler(FakeGraph()):
                # imports_for_benchmark_kernel does not use self.
                imports = kernel_cls.imports_for_benchmark_kernel(None)
            # Compiles without IndentationError and the top-level imports stay at
            # column 0 (they would be indented if dedent ran after substitution).
            compile(imports, "<benchmark_kernel_imports>", "exec")
            self.assertIn("\nfrom torch._dynamo.testing import rand_strided\n", imports)
            self.assertIn("\nimport torch\n", imports)

    def test_sanitize_for_repr(self):
        from torch._inductor.codegen.wrapper import _sanitize_for_repr

        class Color(Enum):
            RED = "red"
            BLUE = "blue"

        class Priority(IntEnum):
            LOW = 0
            HIGH = 1

        # Enum -> value
        self.assertEqual(_sanitize_for_repr(Color.RED), "red")
        self.assertEqual(_sanitize_for_repr(Priority.HIGH), 1)

        # Recursion into containers
        self.assertEqual(
            _sanitize_for_repr({"a": Color.RED, "b": [Priority.LOW, 42]}),
            {"a": "red", "b": [0, 42]},
        )

        # Tuples
        self.assertEqual(
            _sanitize_for_repr((Color.BLUE, 1)),
            ("blue", 1),
        )

        # Namedtuples
        Pair = namedtuple("Pair", ["x", "y"])
        result = _sanitize_for_repr(Pair(Color.RED, Priority.HIGH))
        self.assertIsInstance(result, Pair)
        self.assertEqual(result, Pair("red", 1))

        # Enum as dict key
        self.assertEqual(
            _sanitize_for_repr({Color.RED: 1}),
            {"red": 1},
        )

        # Nested enum value
        class Outer(Enum):
            INNER = Color.RED

        self.assertEqual(_sanitize_for_repr(Outer.INNER), "red")

        config = UserDefinedTritonKernelEnumConfig(
            UserDefinedTritonKernelConfigMode.FAST
        )
        self.assertEqual(len(get_importable_constexpr_types([config])), 1)
        sanitized_config = _sanitize_for_repr(config)
        self.assertIsInstance(sanitized_config, UserDefinedTritonKernelEnumConfig)
        self.assertEqual(sanitized_config.mode, 1)
        compile(repr(sanitized_config), "<sanitized-constexpr>", "eval")

        for config_type in (UserDefinedAttrsLikeConfig, UserDefinedPydanticLikeConfig):
            config = config_type(UserDefinedTritonKernelConfigMode.FAST, "hidden")
            self.assertEqual(len(get_importable_constexpr_types([config])), 1)
            sanitized_config = _sanitize_for_repr(config)
            self.assertIsInstance(sanitized_config.nested, int)
            compile(repr(sanitized_config), "<sanitized-constexpr>", "eval")

            unchanged_config = config_type(1, "hidden")
            self.assertIs(_sanitize_for_repr(unchanged_config), unchanged_config)

        sanitized_set = _sanitize_for_repr({UserDefinedTritonKernelConfigMode.FAST})
        self.assertIsInstance(next(iter(sanitized_set)), int)
        unchanged_set = {1}
        self.assertIs(_sanitize_for_repr(unchanged_set), unchanged_set)
        sanitized_frozenset = _sanitize_for_repr(
            frozenset({UserDefinedTritonKernelConfigMode.FAST})
        )
        self.assertIsInstance(next(iter(sanitized_frozenset)), int)

        mapping = OrderedDict([("mode", UserDefinedTritonKernelConfigMode.FAST)])
        sanitized_mapping = _sanitize_for_repr(mapping)
        self.assertIsInstance(sanitized_mapping, OrderedDict)
        self.assertIsInstance(sanitized_mapping["mode"], int)

        unchanged_mapping = OrderedDict([("mode", 1)])
        self.assertIs(_sanitize_for_repr(unchanged_mapping), unchanged_mapping)

        class ComputedReprArgs:
            @property
            def computed(self):
                return 1

            def __repr_args__(self):
                return (("computed", self.computed),)

        computed = ComputedReprArgs()
        self.assertIs(_sanitize_for_repr(computed), computed)

        class PositionalReprArgs:
            def __repr_args__(self):
                return ((None, 1),)

        positional = PositionalReprArgs()
        self.assertIs(_sanitize_for_repr(positional), positional)

        class LabelledMapping(dict):
            def __init__(self, label, values):
                super().__init__(values)
                self.label = label

        labelled_mapping = LabelledMapping("config", {"mode": 1})
        self.assertIs(_sanitize_for_repr(labelled_mapping), labelled_mapping)

        # Non-enum passthrough
        self.assertEqual(_sanitize_for_repr(42), 42)
        self.assertEqual(_sanitize_for_repr("hello"), "hello")

    @unittest.skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_enum_constexpr_in_user_defined_triton_kernel(self):
        """Custom Triton kernel with IntEnum constexpr generates valid code."""
        import triton
        import triton.language as tl

        class Mode(IntEnum):
            ADD = 1
            MUL = 2

        @triton.jit
        def enum_kernel(
            in_ptr, out_ptr, numel, MODE: tl.constexpr, BLOCK_SIZE: tl.constexpr
        ):
            offsets = tl.arange(0, BLOCK_SIZE)
            mask = offsets < numel
            x = tl.load(in_ptr + offsets, mask=mask)
            if MODE == 1:
                output = x + 1
            else:
                output = x * 2
            tl.store(out_ptr + offsets, output, mask=mask)

        def fn(x):
            y = torch.empty_like(x)
            enum_kernel[(1,)](x, y, x.numel(), Mode.ADD, 256)
            return y

        x = torch.randn(128, device=GPU_TYPE)
        fn_c = torch.compile(fn)
        res, code = run_and_get_code(fn_c, x)
        self.assertEqual(fn(x), res)
        # Verify generated code doesn't contain invalid Enum repr like <Mode.ADD: 1>
        self.assertNotIn("<Mode.", code[0])

    def test_autotune_hints_meta_is_ordered(self):
        # inductor_meta is rendered into the kernel source, so the hints must
        # not depend on set iteration order.
        xnumel, rnumel = sympy.Integer(64), sympy.Integer(8192)
        kernel = TritonKernel(
            {"x": xnumel, "r0_": rnumel},
            features=SIMDKernelFeatures([], xnumel, rnumel),
            override_persistent_reduction=False,
            override_cooperative_reduction=False,
        )
        kernel.autotune_hints.add(AutotuneHint.SCALAR_ACCUMULATORS)
        kernel.autotune_hints.add(AutotuneHint.ONE_ELEMENT_PER_THREAD)
        with V.set_kernel_handler(kernel):
            hints = kernel.inductor_meta_per_kernel()["autotune_hints"]
        self.assertEqual(
            hints,
            (AutotuneHint.ONE_ELEMENT_PER_THREAD, AutotuneHint.SCALAR_ACCUMULATORS),
        )
        self.assertEqual(
            repr(hints),
            "(AutotuneHint.ONE_ELEMENT_PER_THREAD, AutotuneHint.SCALAR_ACCUMULATORS)",
        )

    @parametrize("persistent_reduction", [False, True])
    def test_reduction_skips_identity_broadcast(self, persistent_reduction):
        xnumel, rnumel = sympy.Integer(64), sympy.Integer(128)
        expected = "tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])"
        with patch.object(
            self._graph,
            "get_current_device_or_throw",
            return_value=torch.device("cpu"),
        ):
            for shape, expect_broadcast in (
                (("XBLOCK", "R0_BLOCK"), False),
                (["XBLOCK", "R0_BLOCK"], False),
                ((1, 1), True),
                (("XBLOCK", 1), True),
            ):
                with self.subTest(shape=shape):
                    kernel = TritonKernel(
                        {"x": xnumel, "r0_": rnumel},
                        features=SIMDKernelFeatures([], xnumel, rnumel),
                        override_persistent_reduction=persistent_reduction,
                        override_cooperative_reduction=False,
                    )
                    kernel.inside_reduction = True
                    value = TritonCSEVariable(
                        "tmp0", ValueRanges.unknown(), torch.float32, shape=shape
                    )
                    with V.set_kernel_handler(kernel):
                        kernel.reduction(torch.float32, torch.float32, "sum", value)
                    code = kernel.compute.getvalue()
                    if expect_broadcast:
                        self.assertIn(expected, code)
                    else:
                        self.assertNotIn("tl.broadcast_to(", code)

    @parametrize("cooperative_reduction", [False, True])
    def test_softmax_fallback_scopes_cse(self, cooperative_reduction):
        xnumel, rnumel = sympy.Integer(64), sympy.Integer(128)
        with patch.object(
            self._graph,
            "get_current_device_or_throw",
            return_value=torch.device("cpu"),
        ):
            kernel = TritonKernel(
                {"x": xnumel, "r0_": rnumel},
                features=SIMDKernelFeatures([], xnumel, rnumel),
                override_persistent_reduction=True,
                override_cooperative_reduction=cooperative_reduction,
            )
            cse = kernel.cse
            with kernel:
                value = kernel.cse.newvar(
                    dtype=torch.float32, shape=("XBLOCK", "R0_BLOCK")
                )
                vmax, _ = kernel.reduction(
                    torch.float32, torch.float32, "online_softmax_reduce", value
                )
                ops.exp(ops.sub(value, vmax))
            self.assertIs(kernel.cse, cse)
            expression = f" = {value} - {vmax}\n"
            self.assertEqual(
                kernel.compute.getvalue().count(expression),
                2 if cooperative_reduction else 1,
            )


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_CPU or HAS_GPU:
        run_tests("sympy")
