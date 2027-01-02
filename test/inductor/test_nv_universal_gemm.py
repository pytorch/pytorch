# Owner(s): ["module: inductor"]


import ast
import inspect
import math
import re
import textwrap
import threading
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock, patch

import sympy

import torch
from torch._dynamo.utils import counters
from torch._higher_order_ops import flex_gemm
from torch._inductor import config, ir
from torch._inductor.codegen.cuda.cuda_env import is_datacenter_blackwell_arch
from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import GemmVariant
from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
    NVUniversalGemmKernel,
)
from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
    _nvgemm_benchmark_tensor_specs,
    _nvgemm_precompile_input_metadata,
    _render_nvgemm_benchmark_helpers,
    EPILOGUE_FN_NAME,
    NVGemmGeneratedSource,
)
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.graph import GraphLowering
from torch._inductor.heuristics.template.nv_universal_gemm import (
    HeuristicConfig,
    NVUniversalGemmHeuristics,
)
from torch._inductor.kernel.gemm_epilogue import GemmEpiloguePlan
from torch._inductor.scheduler import Scheduler
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import (
    ceildiv,
    ensure_nv_universal_gemm_available,
    ensure_nvmatmul_heuristics_available,
    run_and_get_code,
)
from torch._inductor.virtualized import V
from torch.testing._internal.common_cuda import SM90OrLater
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    dtype_name,
    instantiate_parametrized_tests,
    IS_FBCODE,
    parametrize,
)
from torch.utils._ordered_set import OrderedSet
from torch.utils._triton import has_triton_reduction_ordering


def _round_up(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple


def _prep_k(K, scale_size):
    """Prepare K dimension for swizzle requirements (round up ceildiv to multiple of 4)."""
    return _round_up(ceildiv(K, scale_size), 4)


def _create_tensor_with_layout(layout, rows, cols, dtype, device="cuda"):
    """Create a tensor with the specified layout and dtype.

    Supports float16, bfloat16, float8_e4m3fn, and float4_e2m1fn_x2.
    """
    is_fp4 = dtype == torch.float4_e2m1fn_x2
    is_fp8 = dtype in (torch.float8_e4m3fn, torch.float8_e5m2)

    def _make_flat(n):
        if is_fp4:
            return torch.randint(0, 256, (n,), device=device, dtype=torch.uint8).view(
                torch.float4_e2m1fn_x2
            )
        elif is_fp8:
            return torch.randint(-1, 2, (n,), device=device).to(dtype)
        else:
            return torch.randn(n, device=device, dtype=dtype)

    if layout == "contiguous":
        if is_fp4:
            return torch.randint(
                0, 256, (rows, cols), device=device, dtype=torch.uint8
            ).view(torch.float4_e2m1fn_x2)
        elif is_fp8:
            return torch.randint(-1, 2, (rows, cols), device=device).to(dtype)
        else:
            return torch.randn(rows, cols, device=device, dtype=dtype)
    elif layout == "aligned_offset":
        storage = _make_flat(rows * cols + 512)
        offset = 16 // storage.element_size()
        return torch.as_strided(storage[offset:], (rows, cols), (cols, 1))
    elif layout == "view":
        return _make_flat(rows * cols).view(rows, cols)
    elif layout == "padded":
        row_pitch = cols + 8
        storage = _make_flat(rows * row_pitch)
        return torch.as_strided(storage, (rows, cols), (row_pitch, 1))
    else:
        raise ValueError(f"Unknown layout: {layout}")


def _make_nvfp4_scaled_mm_inputs(m, n, k, *, device="cuda"):
    packed_k = k // 2
    a = _create_tensor_with_layout(
        "contiguous", m, packed_k, torch.float4_e2m1fn_x2, device
    )
    b = _create_tensor_with_layout(
        "contiguous", n, packed_k, torch.float4_e2m1fn_x2, device
    ).T
    scale_k = _prep_k(k, 16)
    scale_a = torch.rand(_round_up(m, 128) * scale_k, device=device).to(
        torch.float8_e4m3fn
    )
    scale_b = torch.rand(_round_up(n, 128) * scale_k, device=device).to(
        torch.float8_e4m3fn
    )
    return a, b, scale_a, scale_b


def _nvfp4_scaled_mm(a, b, scale_a, scale_b, *, out_dtype=torch.bfloat16):
    return torch._scaled_mm(
        a,
        b,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=out_dtype,
    )


def _nvfp4_scaled_mm_with_output_scale(a, b, scale_a, scale_b, output_scale):
    return _nvfp4_scaled_mm(a, b, scale_a, scale_b) * output_scale


def _make_output_scale_match(*, scale_dtype, use_fast_accum=False):
    graph = torch.fx.Graph()

    def placeholder(name, dtype, device="meta"):
        node = graph.placeholder(name)
        node.meta["val"] = torch.empty((), device=device, dtype=dtype)
        return node

    mat_a = placeholder("mat_a", torch.float4_e2m1fn_x2)
    mat_b = placeholder("mat_b", torch.float4_e2m1fn_x2)
    scale_a = placeholder("scale_a", scale_dtype)
    scale_b = placeholder("scale_b", scale_dtype)
    output_scale = placeholder("output_scale", torch.float32, "cuda")
    scaled_mm = graph.call_function(
        torch.ops.aten._scaled_mm.default,
        (mat_a, mat_b),
        {
            "scale_a": scale_a,
            "scale_b": scale_b,
            "out_dtype": torch.bfloat16,
            **({"use_fast_accum": True} if use_fast_accum else {}),
        },
    )
    scaled = graph.call_function(torch.ops.aten.mul.Tensor, (scaled_mm, output_scale))
    return SimpleNamespace(
        nodes=[scaled_mm, scaled],
        kwargs={"output_scale": output_scale},
        output_node=lambda: scaled,
    )


def _nvgemm_config(**overrides):
    """Standard NVGEMM test config. Always disables ATen fallback."""
    cfg = {
        "max_autotune": True,
        "max_autotune_gemm_backends": "NVGEMM",
        "nvgemm_max_profiling_configs": 3,
        "autotune_fallback_to_aten": False,
    }
    cfg.update(overrides)
    return cfg


def _force_nvgemm_choice(predicate):
    """Return a selector patch that assigns the best time to one choice class."""
    from torch._inductor.select_algorithm import AlgorithmSelectorCache

    def benchmark(_selector, choices, *_args, **_kwargs):
        return {choice: 0.1 if predicate(choice) else 1.0 for choice in choices}

    return mock.patch.object(
        AlgorithmSelectorCache,
        "benchmark",
        autospec=True,
        side_effect=benchmark,
    )


def _force_pdl_nvgemm_choice():
    """Return a selector patch that deterministically chooses a PDL provider."""
    from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
        NVUniversalGemmCaller,
    )

    def is_pdl_choice(choice):
        if not isinstance(choice, NVUniversalGemmCaller):
            return False
        return bool(
            getattr(
                getattr(choice.kernel, "impl", None),
                "use_pdl",
                getattr(choice.kernel.metadata.design, "use_pdl", False),
            )
        )

    return _force_nvgemm_choice(is_pdl_choice)


@unittest.skipIf(
    not (ensure_nv_universal_gemm_available() and SM90OrLater),
    "NVIDIA Universal GEMM (cutlass.operators) library not available or GPU is older than SM90",
)
@instantiate_parametrized_tests
class TestNVUniversalGemmDense(TestCase):
    """Dense NVIDIA Universal GEMM coverage for SM90 and later."""

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize(
        "layout_a,layout_b",
        (
            ("contiguous", "contiguous"),
            ("aligned_offset", "contiguous"),
            ("contiguous", "aligned_offset"),
            ("contiguous", "view"),
            ("aligned_offset", "view"),
            ("padded", "contiguous"),
            ("contiguous", "padded"),
        ),
    )
    def test_matmul(self, dtype, layout_a, layout_b):
        """Test matmul with various dtypes and tensor layouts.

        M=513 tests that non-divisible M dimension works
        (only N and K must be divisible by 16).
        """
        m, n, k = 513, 512, 512

        def matmul(a, b):
            return a @ b

        a = _create_tensor_with_layout(layout_a, m, k, dtype)
        b = _create_tensor_with_layout(layout_b, k, n, dtype)
        expected = matmul(a, b)

        torch._dynamo.reset()

        with config.patch(_nvgemm_config()):
            compiled_fn = torch.compile(matmul)
            result = compiled_fn(a, b)

        torch.testing.assert_close(result, expected)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_matmul_swap_ab(self, dtype):
        """swap_ab computes (B^T @ A^T)^T so the large N lands on the M-axis,
        improving tile utilization for small-M shapes. Verify a small-M matmul
        stays numerically correct with swap_ab enabled (the swapped operands and
        transposed output view must round-trip to the original result).
        """
        m, n, k = 16, 512, 512

        def matmul(a, b):
            return a @ b

        a = _create_tensor_with_layout("contiguous", m, k, dtype)
        b = _create_tensor_with_layout("contiguous", k, n, dtype)
        expected = matmul(a, b)

        torch._dynamo.reset()

        with config.patch(_nvgemm_config(nvgemm_swap_ab=True)):
            compiled_fn = torch.compile(matmul)
            result = compiled_fn(a, b)

        torch.testing.assert_close(result, expected)


@instantiate_parametrized_tests
class TestNVUniversalGemmPDLMetadata(TestCase):
    """Hardware-independent tests for selective NVGEMM PDL metadata."""

    @staticmethod
    def _make_pdl_chain():
        from torch._inductor.codegen.triton import TritonKernel

        previous_write = SimpleNamespace(name="gemm_output")
        current_read = SimpleNamespace(name="gemm_output")
        previous_node = MagicMock()
        previous_node.read_writes.writes = (previous_write,)
        current_node = MagicMock()
        current_node.read_writes.reads = (current_read,)
        current_node.mutation_renames = {}
        kernel = object.__new__(TritonKernel)
        kernel.current_node = current_node
        kernel.is_combo_kernel = False
        kernel._from_combo_codegen = False
        kernel._is_first_combo_launch = False
        kernel._in_multi_kernel = False
        kernel._nvgemm_pdl_enabled = False
        kernel.cooperative_reduction = False
        kernel.mix_order_reduction = False
        kernel.args = SimpleNamespace(workspace_args=())
        graph = MagicMock()
        graph.scheduler.previous_nodes = [previous_node]
        graph.get_current_device_or_throw.return_value = torch.device("cuda")
        return kernel, graph, previous_node, current_node, current_read

    def _pdl_codegen_enabled(
        self, kernel, graph, *, previous_uses_pdl=True, policy="auto"
    ):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
            NVUniversalGemmScheduling,
        )
        from torch._inductor.codegen.triton import TritonKernel

        with (
            V.set_graph_handler(graph),
            V.set_kernel_handler(kernel),
            config.patch({"triton.enable_pdl": False, "nvgemm_pdl": policy}),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            mock.patch.object(
                NVUniversalGemmScheduling,
                "is_pdl_enabled_template",
                return_value=previous_uses_pdl,
            ) as is_nvgemm,
        ):
            return TritonKernel._enable_pdl_codegen(), is_nvgemm

    def test_pdl_candidate_preference_preserves_fallback(self):
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            prefer_pdl_kernels,
        )

        def kernel(use_pdl):
            return SimpleNamespace(
                impl=SimpleNamespace(use_pdl=use_pdl),
                metadata=SimpleNamespace(design=SimpleNamespace(use_pdl=use_pdl)),
            )

        non_pdl = kernel(False)
        pdl = kernel(True)
        for candidates, enabled, expected in (
            ([non_pdl, pdl], True, [pdl]),
            ([non_pdl], True, [non_pdl]),
            ([non_pdl, pdl], False, [non_pdl, pdl]),
        ):
            self.assertEqual(
                prefer_pdl_kernels(candidates, candidates, enabled),
                (expected, expected),
            )

    def test_pdl_chain_rejects_ineligible_consumers(self):
        kernel, graph, _, _, current_read = self._make_pdl_chain()

        kernel.args.workspace_args = (object(),)
        enabled, _ = self._pdl_codegen_enabled(kernel, graph)
        self.assertFalse(enabled)
        kernel.args.workspace_args = ()

        enabled, is_nvgemm = self._pdl_codegen_enabled(kernel, graph, policy="0")
        self.assertFalse(enabled)
        is_nvgemm.assert_not_called()

        kernel._nvgemm_pdl_enabled = False
        enabled, _ = self._pdl_codegen_enabled(kernel, graph, previous_uses_pdl=False)
        self.assertFalse(enabled)

        current_read.name = "unrelated"
        kernel._nvgemm_pdl_enabled = False
        enabled, _ = self._pdl_codegen_enabled(kernel, graph)
        self.assertFalse(enabled)

    @parametrize(
        "attribute",
        (
            "is_combo_kernel",
            "_from_combo_codegen",
            "_in_multi_kernel",
            "cooperative_reduction",
            "mix_order_reduction",
        ),
    )
    def test_pdl_chain_rejects_composite_kernel(self, attribute):
        kernel, graph, _, _, _ = self._make_pdl_chain()
        setattr(kernel, attribute, True)

        enabled, _ = self._pdl_codegen_enabled(kernel, graph)
        self.assertFalse(enabled)
        if attribute == "_from_combo_codegen":
            kernel._is_first_combo_launch = True
            kernel._nvgemm_pdl_enabled = False
            enabled, _ = self._pdl_codegen_enabled(kernel, graph)
            self.assertTrue(enabled)

    def test_pdl_composite_codegen_marks_kernels(self):
        from torch._inductor.codegen.triton import TritonScheduling

        def kernel(source, *, persistent=False):
            result = MagicMock(
                persistent_reduction=persistent,
                cooperative_reduction=False,
                _in_multi_kernel=False,
                _from_combo_codegen=False,
                _is_first_combo_launch=False,
            )
            result.codegen_kernel.return_value = source
            return result

        scheduling = object.__new__(TritonScheduling)
        first = kernel("first", persistent=True)
        second = kernel("second")
        scheduling.kernel_type = MagicMock(return_value=second)
        with config.patch({"triton.multi_kernel": True}):
            kernels = scheduling.add_multi_kernel_choices(first, [], {})
        self.assertEqual(len(kernels), 2)
        self.assertTrue(all(kernel._in_multi_kernel for kernel in kernels))

        scheduling.process_kernel = MagicMock()
        node_info = SimpleNamespace(
            tiling={}, features=MagicMock(), tiling_scores={}, node_schedule=[]
        )
        for is_first in (True, False):
            with self.subTest(is_first=is_first):
                expected = kernel(f"source_{is_first}")
                scheduling.kernel_type = MagicMock(return_value=expected)
                source, actual = scheduling._codegen_standalone_kernel(
                    node_info, False, is_first
                )
                self.assertEqual(source, f"source_{is_first}")
                self.assertIs(actual, expected)
                self.assertTrue(actual._from_combo_codegen)
                self.assertEqual(actual._is_first_combo_launch, is_first)

    def test_pdl_chain_checks_selected_nvgemm_kernel(self):
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
            NVUniversalGemmScheduling,
        )
        from torch._inductor.ir import MultiTemplateBuffer, NVUniversalGemmBuffer
        from torch._inductor.scheduler import FusedSchedulerNode, SchedulerNode

        node = object.__new__(SchedulerNode)
        for use_pdl in (True, False):
            buffer = object.__new__(NVUniversalGemmBuffer)
            buffer.kernel_metadata = {"use_pdl": use_pdl}
            node.node = buffer
            self.assertEqual(
                NVUniversalGemmScheduling.is_pdl_enabled_template(node), use_pdl
            )

        multi_template = object.__new__(MultiTemplateBuffer)
        node.node = multi_template
        caller = object.__new__(NVUniversalGemmCaller)
        caller.kernel = MagicMock()
        for use_pdl in (True, False):
            caller.kernel.impl.use_pdl = use_pdl
            multi_template._render_caller = caller
            self.assertEqual(
                NVUniversalGemmScheduling.is_pdl_enabled_template(node), use_pdl
            )

        multi_template._render_caller = MagicMock()
        self.assertFalse(NVUniversalGemmScheduling.is_pdl_enabled_template(node))

        caller.kernel.impl.use_pdl = True
        multi_template._render_caller = caller

        fused = object.__new__(FusedSchedulerNode)
        with mock.patch.object(
            FusedSchedulerNode, "get_template_node", return_value=multi_template
        ):
            self.assertTrue(NVUniversalGemmScheduling.is_pdl_enabled_template(fused))


# EFC and block-scaled tests below remain Blackwell-only.
# TODO(nikhilap): Remove Blackwell restriction once cutlass_api includes H100 kernels
@unittest.skipIf(
    not (ensure_nv_universal_gemm_available() and is_datacenter_blackwell_arch()),
    "NVIDIA Universal GEMM (cutlass.operators) library not available or not on Blackwell",
)
@instantiate_parametrized_tests
class TestNVUniversalGemm(TestCase):
    """Test cases for NVIDIA Universal GEMM functionality."""

    def _compile_pdl_consumer(self, fn, *args, **overrides):
        torch._dynamo.reset()
        options = {
            "nvgemm_pdl": "auto",
            "epilogue_fusion": False,
            "force_disable_caches": True,
            "triton.enable_pdl": False,
        }
        options.update(overrides)
        with (
            config.patch(_nvgemm_config(**options)),
            _force_pdl_nvgemm_choice(),
        ):
            compiled = torch.compile(fn)
            actual, (code,) = run_and_get_code(compiled, *args)
        return compiled, actual, code

    def _assert_single_pdl_launch(self, code):
        self.assertEqual(code.count("'launch_pdl': True"), 1)
        self.assertEqual(code.count("gdc_wait"), 1)
        self.assertEqual(code.count("gdc_launch"), 1)

    def test_pdl_chain_follows_nvgemm_on_the_same_stream(self):
        m, n, k = 32, 1024, 1024
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        a2, b2, scale_a2, scale_b2 = _make_nvfp4_scaled_mm_inputs(m, n, k)
        side_input = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

        def scaled_mm_with_interleaved_streams(a, b, scale_a, scale_b, side_input):
            producer_stream = torch.cuda.Stream()
            side_stream = torch.cuda.Stream()
            with torch.cuda.stream(producer_stream):
                gemm = _nvfp4_scaled_mm(a, b, scale_a, scale_b)
            with torch.cuda.stream(side_stream):
                side = side_input + 1
            with torch.cuda.stream(producer_stream):
                result = gemm.float() + 1
            producer_stream.synchronize()
            side_stream.synchronize()
            return result, side

        expected = scaled_mm_with_interleaved_streams(
            a, b, scale_a, scale_b, side_input
        )
        repeated_expected = scaled_mm_with_interleaved_streams(
            a2, b2, scale_a2, scale_b2, side_input
        )
        compiled, actual, code = self._compile_pdl_consumer(
            scaled_mm_with_interleaved_streams,
            a,
            b,
            scale_a,
            scale_b,
            side_input,
        )
        repeated = compiled(a2, b2, scale_a2, scale_b2, side_input)

        self.assertEqual(actual[0], expected[0], equal_nan=True, atol=0, rtol=0)
        self.assertEqual(actual[1], expected[1])
        self.assertEqual(
            repeated[0], repeated_expected[0], equal_nan=True, atol=0, rtol=0
        )
        self.assertEqual(repeated[1], repeated_expected[1])
        consumer_marker = "Original ATen: [aten._to_copy, aten.add]"
        side_marker = "Original ATen: [aten.add]"
        consumer_start = code.index(consumer_marker)
        side_start = code.index(side_marker, consumer_start + len(consumer_marker))
        consumer_code = code[consumer_start:side_start]
        side_code = code[side_start:]
        self.assertIn("'launch_pdl': True", consumer_code)
        self.assertIn("gdc_wait", consumer_code)
        self.assertIn("gdc_launch", consumer_code)
        self.assertIn("'launch_pdl': False", side_code)
        self.assertNotIn("gdc_wait", side_code)
        self.assertNotIn("gdc_launch", side_code)

    def test_pdl_chain_skips_cross_stream_consumer(self):
        m, n, k = 32, 1024, 1024
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)

        def scaled_mm_across_streams(a, b, scale_a, scale_b):
            producer_stream = torch.cuda.Stream()
            consumer_stream = torch.cuda.Stream()
            event = torch.cuda.Event()
            with torch.cuda.stream(producer_stream):
                gemm = _nvfp4_scaled_mm(a, b, scale_a, scale_b)
                event.record()
            with torch.cuda.stream(consumer_stream):
                event.wait()
                result = gemm.float() + 1
            consumer_stream.synchronize()
            return result

        expected = scaled_mm_across_streams(a, b, scale_a, scale_b)
        _, actual, code = self._compile_pdl_consumer(
            scaled_mm_across_streams, a, b, scale_a, scale_b
        )

        self.assertEqual(actual, expected, equal_nan=True, atol=0, rtol=0)
        self.assertIn("use_pdl=True", code)
        self.assertNotIn("'launch_pdl': True", code)
        self.assertNotIn("gdc_wait", code)
        self.assertNotIn("gdc_launch", code)

    def test_pdl_chain_supports_single_launch_reduction(self):
        m, n, k = 32, 1024, 1024
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)

        def scaled_mm_then_reduce(a, b, scale_a, scale_b):
            gemm = _nvfp4_scaled_mm(a, b, scale_a, scale_b)
            return gemm.float().sum(dim=-1)

        expected = scaled_mm_then_reduce(a, b, scale_a, scale_b)
        _, actual, code = self._compile_pdl_consumer(
            scaled_mm_then_reduce,
            a,
            b,
            scale_a,
            scale_b,
            **{
                "triton.cooperative_reductions": False,
                "triton.multi_kernel": False,
            },
        )

        self.assertEqual(actual, expected, equal_nan=True)
        self._assert_single_pdl_launch(code)

    def test_pdl_chain_handles_deferred_alignment_copy(self):
        m, n, k = 32, 1024, 1024
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        consumer_input = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

        def scaled_mm_with_consumer_input(a, b, scale_a, scale_b, consumer_input):
            gemm = _nvfp4_scaled_mm(a, b, scale_a, scale_b)
            return gemm.float() + consumer_input.float()

        expected = scaled_mm_with_consumer_input(a, b, scale_a, scale_b, consumer_input)
        compiled, actual, code = self._compile_pdl_consumer(
            scaled_mm_with_consumer_input,
            a,
            b,
            scale_a,
            scale_b,
            consumer_input,
        )

        misaligned_storage = torch.empty(m * n + 1, device="cuda", dtype=torch.bfloat16)
        misaligned_input = misaligned_storage[1:].view(m, n)
        misaligned_input.copy_(consumer_input)
        self.assertNotEqual(misaligned_input.data_ptr() % 16, 0)
        repeated = compiled(a, b, scale_a, scale_b, misaligned_input)

        self.assertEqual(actual, expected, equal_nan=True, atol=0, rtol=0)
        self.assertEqual(repeated, expected, equal_nan=True, atol=0, rtol=0)
        self.assertIn("copy_if_misaligned", code)
        self._assert_single_pdl_launch(code)

    def test_direct_epilogue_cache_signature_distinguishes_wrapped_tensors(self):
        from cutlass.operators.utils.tensor import TensorWrapper

        from torch._inductor.codegen.nv_universal_gemm.kernel_cache import (
            _epilogue_args_signature,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            CuTeDSLEpilogueArguments,
        )

        source = "def epilogue(accum, D):\n    return D"

        def signature(tensor, alignment_bytes=16, *, preserve_layout=False):
            args = CuTeDSLEpilogueArguments(source, D=tensor)
            args.to_tensor_wrappers()
            if preserve_layout or alignment_bytes != 16:
                args.tensors["D"] = TensorWrapper(tensor, alignment_bytes)
            return _epilogue_args_signature(args)

        contiguous = torch.empty(4, 8, device="cuda", dtype=torch.bfloat16)
        transposed = torch.empty(8, 4, device="cuda", dtype=torch.bfloat16).T
        different_shape = torch.empty(8, 8, device="cuda", dtype=torch.bfloat16)
        different_dtype = contiguous.float()
        scalar = torch.empty((), device="cuda", dtype=torch.bfloat16)
        scalar_physical_shape = torch.empty(8, 1, device="cuda", dtype=torch.bfloat16)

        signatures = {
            signature(contiguous, alignment_bytes=4),
            signature(transposed, preserve_layout=True),
            *(
                signature(tensor)
                for tensor in (
                    contiguous,
                    different_shape,
                    different_dtype,
                    scalar,
                    scalar_physical_shape,
                )
            ),
        }
        self.assertEqual(len(signatures), 7)

    def test_vendored_dense_efc_uses_operators_0_2_interfaces(self):
        try:
            from cutlass.operators.providers.cutedsl.evt.efc.dense_gemm.sm100 import (
                DenseGemmEFC,
            )
        except ModuleNotFoundError:
            self.skipTest("Requires nvidia-cutlass-operators>=0.2.0")

        import inspect

        from torch._inductor.kernel.vendored_templates.cutedsl.dense_gemm_efc import (
            PersistentDenseGemmEFCKernel,
        )
        from torch._inductor.kernel.vendored_templates.cutedsl.wrappers.dense_gemm_efc_kernel import (
            VendoredDenseGemmEFCOperator,
        )

        self.assertIsNotNone(VendoredDenseGemmEFCOperator)
        dtype_parameter = inspect.signature(
            PersistentDenseGemmEFCKernel.epilogue_gmem_copy_and_partition
        ).parameters["dtype"]
        self.assertIsNone(dtype_parameter.default)
        self.assertIs(PersistentDenseGemmEFCKernel.JIT, DenseGemmEFC.JIT)
        self.assertIs(PersistentDenseGemmEFCKernel.Kernel, DenseGemmEFC.Kernel)

    def test_nvgemm_cache_key_distinguishes_epilogue_source(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _create_gemm_cache_key,
            _make_disk_config_key,
        )

        inputs = (torch.empty_strided((4, 4), (4, 1)),) * 2
        out = torch.empty_strided((4, 4), (4, 1))
        kwargs = {"has_epilogue": True, "aux_tensors": ()}
        self.assertNotEqual(
            _create_gemm_cache_key(inputs, out, epilogue_source="first", **kwargs),
            _create_gemm_cache_key(inputs, out, epilogue_source="second", **kwargs),
        )
        self.assertNotEqual(
            _make_disk_config_key(
                "kernel", "GEMM", torch.float32, epilogue_source="first"
            ),
            _make_disk_config_key(
                "kernel", "GEMM", torch.float32, epilogue_source="second"
            ),
        )

    def test_direct_epilogue_schema_separates_local_reduce_result(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            CuTeDSLEpilogueArguments,
        )

        args = CuTeDSLEpilogueArguments(
            "def epilogue(accum, D):\n"
            "    _local_reduce = accum\n"
            "    return D, _local_reduce",
            D=torch.empty(1),
        )
        schema = args.epilogue_fn.schema
        self.assertEqual(schema.outputs, ("D",))
        self.assertEqual(schema.parameter_names, ("D",))
        self.assertTrue(schema.returns_local_reduce)

    def test_arch_filter_rejects_min_cc_only_kernels(self):
        """designed_for_min_cc <= device cc is insufficient: an arch-conditional
        sm90 kernel reports min_cc=90 but only lists a cc=90 target and won't
        compile on sm100. The exact-arch filter (via _device_target) must reject
        kernels a min_cc-only check would wrongly accept.
        """
        from torch._inductor.codegen.nv_universal_gemm import kernel_cache

        major, minor = torch.cuda.get_device_capability()
        cc = major * 10 + minor
        device_target = kernel_cache._device_target(cc)

        kernel_cache.clear_cache()
        manifest = kernel_cache._get_kernel_cache()
        min_cc_ok = [k for k in manifest.values() if k.designed_for_min_cc <= cc]
        arch_ok = [
            k
            for k in min_cc_ok
            if device_target.supports_operators_from(k.metadata.supported_targets)
        ]

        self.assertTrue(min_cc_ok, "no kernels pass the min_cc check")
        self.assertLess(
            len(arch_ok),
            len(min_cc_ok),
            "exact-arch filter should reject kernels that min_cc alone accepts",
        )

    def test_scaled_mm_swap_ab_cudagraph_output_scale(self):
        """The swapped NVFP4 kernel must update its raw pointers on
        every invocation and consume a scalar multiply through its alpha arg.
        """
        m, n, k = 32, 1024, 1024
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        alpha_source = torch.rand(1 << 22, device="cuda")

        def scaled_mm(a, b, scale_a, scale_b, alpha_source):
            alpha = alpha_source.mean()
            return _nvfp4_scaled_mm(a, b, scale_a, scale_b) * alpha

        expected = scaled_mm(a, b, scale_a, scale_b, alpha_source)
        torch._dynamo.reset()

        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )

        def is_target(caller):
            return (
                isinstance(caller, NVUniversalGemmCaller)
                and caller.swap_ab
                and caller.kernel.metadata.operator_class.__name__
                == "VendoredDenseBlockScaledGemmKernel"
            )

        with (
            config.patch(
                _nvgemm_config(
                    nvgemm_max_profiling_configs=3,
                    benchmark_epilogue_fusion=False,
                    compile_threads=2,
                    force_disable_caches=True,
                )
            ),
            _force_nvgemm_choice(is_target),
        ):
            compiled = torch.compile(scaled_mm)
            result, (code,) = run_and_get_code(
                compiled, a, b, scale_a, scale_b, alpha_source
            )
            self.assertEqual(result, expected, equal_nan=True, atol=0, rtol=0)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_result = compiled(a, b, scale_a, scale_b, alpha_source)
            torch.cuda.synchronize()
            alpha_source.fill_(0.25)
            torch.cuda.synchronize()
            replay_expected = scaled_mm(a, b, scale_a, scale_b, alpha_source)
            graph_result.zero_()
            graph.replay()
            torch.cuda.synchronize()

        self.assertEqual(graph_result, replay_expected, equal_nan=True, atol=0, rtol=0)
        self.assertIn("swap_ab=True", code)
        self.assertIn("output_scale=", code)

    def test_pdl_control_calls_are_guarded_and_release_is_not_warp_gated(self):
        from torch._inductor.kernel.vendored_templates.cutedsl.dense_blockscaled_gemm_persistent import (
            Sm100BlockScaledPersistentDenseGemmKernel,
        )

        source = textwrap.dedent(
            inspect.getsource(Sm100BlockScaledPersistentDenseGemmKernel.kernel)
        )
        tree = ast.parse(source)
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }

        def calls_named(name):
            return [
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == name
            ]

        wait_calls = calls_named("griddepcontrol_wait")
        release_calls = calls_named("griddepcontrol_launch_dependents")
        self.assertEqual(len(wait_calls), 2)
        self.assertEqual(len(release_calls), 1)

        def guard_expression(call):
            statement = parents[call]
            guard = parents[statement]
            self.assertIsInstance(statement, ast.Expr)
            self.assertIsInstance(guard, ast.If)
            self.assertIsInstance(guard.test, ast.Call)
            self.assertIsInstance(guard.test.func, ast.Attribute)
            self.assertEqual(guard.test.func.attr, "const_expr")
            self.assertEqual(len(guard.test.args), 1)
            return ast.unparse(guard.test.args[0]), guard

        waits_by_guard = {guard_expression(call)[0]: call for call in wait_calls}
        self.assertEqual(
            set(waits_by_guard),
            {
                "self.use_pdl and (not self.late_pdl_wait)",
                "self.use_pdl and self.late_pdl_wait",
            },
        )
        pipeline_waits = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "pipeline_init_wait"
        ]
        descriptor_prefetches = calls_named("prefetch_descriptor")
        self.assertEqual(len(pipeline_waits), 1)
        self.assertGreater(
            waits_by_guard["self.use_pdl and self.late_pdl_wait"].lineno,
            pipeline_waits[0].lineno,
        )
        self.assertGreater(
            waits_by_guard["self.use_pdl and self.late_pdl_wait"].lineno,
            max(call.lineno for call in descriptor_prefetches),
        )
        late_wait_guard = guard_expression(
            waits_by_guard["self.use_pdl and self.late_pdl_wait"]
        )[1]
        self.assertIsInstance(parents[late_wait_guard], ast.FunctionDef)
        memory_copies = calls_named("copy")
        self.assertGreater(len(memory_copies), 0)
        self.assertLess(
            waits_by_guard["self.use_pdl and self.late_pdl_wait"].lineno,
            min(call.lineno for call in memory_copies),
        )
        release_expression, release_guard = guard_expression(release_calls[0])
        self.assertEqual(release_expression, "self.use_pdl")

        # The release is directly under the positive PDL guard at function
        # scope, with no warp/lane predicate or election around it.
        self.assertIsInstance(parents[release_guard], ast.FunctionDef)

    def test_compile_propagates_late_pdl_wait_policy(self):
        from torch._inductor.kernel.vendored_templates.cutedsl.wrappers.dense_blockscaled_gemm_kernel import (
            VendoredDenseBlockScaledGemmKernel,
        )

        source = textwrap.dedent(
            inspect.getsource(VendoredDenseBlockScaledGemmKernel._compile)
        )
        tree = ast.parse(source)
        make_impl_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_make_impl"
        ]
        self.assertEqual(len(make_impl_calls), 1)
        late_wait_args = {
            keyword.arg: keyword.value for keyword in make_impl_calls[0].keywords
        }
        self.assertIn("late_pdl_wait", late_wait_args)
        self.assertEqual(
            ast.unparse(late_wait_args["late_pdl_wait"]),
            "self._use_late_pdl_wait(args)",
        )

    def test_late_pdl_wait_adapter_prefers_logical_m(self):
        from torch._inductor.kernel.vendored_templates.cutedsl.wrappers.dense_blockscaled_gemm_kernel import (
            VendoredDenseBlockScaledGemmKernel,
        )

        kernel = object.__new__(VendoredDenseBlockScaledGemmKernel)
        kernel.use_pdl = True
        kernel.sf_vec_size = 16
        args = SimpleNamespace(
            logical_m=64,
            A=SimpleNamespace(shape=(64, 5120)),
            out=SimpleNamespace(shape=(128, 32)),
        )
        self.assertTrue(kernel._use_late_pdl_wait(args))

    @unittest.skipIf(IS_FBCODE, "CUTLASS Operator API is not available in fbcode")
    @parametrize("tile_n", (8, 16, 32))
    def test_scaled_gemm_narrow_n_tile_compiles_and_runs(self, tile_n):
        from cutlass import Float32
        from cutlass.operators import ScaleMode, ScaleSwizzleMode

        from torch._inductor.codegen.nv_universal_gemm.kernel_cache import (
            _scaled_candidates,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _create_gemm_arguments,
        )
        from torch._inductor.kernel.vendored_templates.cutedsl.dense_blockscaled_gemm_persistent import (
            Sm100BlockScaledPersistentDenseGemmKernel,
        )

        def make_args(n):
            a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(128, n, 512)
            out = torch.empty((128, n), device="cuda", dtype=torch.bfloat16)
            args = _create_gemm_arguments(
                "SCALED_GEMM",
                (a, b, scale_a, scale_b),
                out,
                Float32,
                scale_mode_a=ScaleMode.Blockwise1x16,
                swizzle_mode_a=ScaleSwizzleMode.Swizzle32x4x4,
                scale_mode_b=ScaleMode.Blockwise1x16,
                swizzle_mode_b=ScaleSwizzleMode.Swizzle32x4x4,
            )
            return args, (a, b, scale_a, scale_b), out

        args, inputs, out = make_args(tile_n)
        self.assertTrue(
            Sm100BlockScaledPersistentDenseGemmKernel.is_valid_mma_tiler_and_cluster_shape(
                (128, tile_n), (1, 1)
            )
        )
        self.assertFalse(
            Sm100BlockScaledPersistentDenseGemmKernel.is_valid_mma_tiler_and_cluster_shape(
                (256, tile_n), (2, 1)
            )
        )
        self.assertFalse(
            Sm100BlockScaledPersistentDenseGemmKernel.is_valid_mma_tiler_and_cluster_shape(
                (128, tile_n), (1, 2)
            )
        )
        candidates = _scaled_candidates(
            args,
            100,
            efc_only=False,
            prefetch_mode="0",
            use_pdl=False,
        )
        narrow_candidates = [
            candidate
            for candidate in candidates
            if candidate.metadata.design.tile_shape[1] < 64
        ]
        self.assertTrue(narrow_candidates)
        self.assertTrue(
            all(
                candidate.metadata.design.cluster_shape[1] == 1
                for candidate in narrow_candidates
            )
        )
        kernel = next(
            candidate
            for candidate in narrow_candidates
            if candidate.metadata.operator_class.__name__
            == "VendoredDenseBlockScaledGemmKernel"
            and candidate.metadata.design.tile_shape == (128, tile_n, 256)
            and candidate.metadata.design.cluster_shape == (1, 1, 1)
        )
        self.assertTrue(kernel.supports(args))

        reference_b = inputs[1]
        if tile_n < 16:
            packed_k = inputs[0].shape[-1]
            padded_b = torch.zeros((16, packed_k), device="cuda", dtype=torch.uint8)
            padded_b[:tile_n].copy_(inputs[1].T.view(torch.uint8))
            reference_b = padded_b.view(torch.float4_e2m1fn_x2).T
        expected = torch._scaled_mm(
            inputs[0],
            reference_b,
            scale_a=inputs[2],
            scale_b=inputs[3],
            out_dtype=torch.bfloat16,
        )[:, :tile_n]
        artifact = kernel.compile(args)
        kernel.run(
            args,
            artifact,
            stream=torch.cuda.current_stream(),
            assume_supported_args=True,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, equal_nan=True, atol=0, rtol=0)

        oversized_args, _, _ = make_args(tile_n + 8)
        status = kernel.supports(oversized_args)
        self.assertFalse(status)
        self.assertIn("single N tile", str(status.error))

    @parametrize("scale_first", (False, True))
    @parametrize("explicit_fast_accum", (False, True))
    def test_scaled_mm_output_scale_folds_before_split_fanout(
        self, scale_first, explicit_fast_accum
    ):
        """Fold output scaling before QKV-style split/view fan-out."""
        m, n, k = 32, 6144, 2048
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        alpha = torch.rand((), device="cuda")

        def scaled_mm_qkv(a, b, scale_a, scale_b, alpha):
            if explicit_fast_accum:
                gemm = torch._scaled_mm(
                    a,
                    b,
                    scale_a=scale_a,
                    scale_b=scale_b,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=False,
                )
            else:
                gemm = _nvfp4_scaled_mm(a, b, scale_a, scale_b)
            out = alpha * gemm if scale_first else gemm * alpha
            return torch.split(out, (4096, 1024, 1024), dim=-1)

        expected = scaled_mm_qkv(a, b, scale_a, scale_b, alpha)
        torch._dynamo.reset()
        counters["inductor"]["scaled_mm_output_scale_fused"] = 0

        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )

        with (
            config.patch(
                _nvgemm_config(
                    nvgemm_swap_ab=True,
                    nvgemm_max_profiling_configs=1,
                    benchmark_epilogue_fusion=False,
                    compile_threads=2,
                )
            ),
            _force_nvgemm_choice(
                lambda caller: isinstance(caller, NVUniversalGemmCaller)
                and caller.swap_ab
            ),
        ):
            compiled = torch.compile(scaled_mm_qkv)
            result, (code,) = run_and_get_code(compiled, a, b, scale_a, scale_b, alpha)

        torch.testing.assert_close(result, expected, equal_nan=True, atol=0, rtol=0)
        self.assertEqual(counters["inductor"]["scaled_mm_output_scale_fused"], 1)
        self.assertIn("output_scale=", code)
        self.assertNotIn("triton_poi_fused_mul", code)

    @parametrize(
        "scale_dtype,use_fast_accum",
        (
            (torch.float8_e4m3fn, True),
            (torch.float8_e8m0fnu, False),
        ),
    )
    def test_scaled_mm_output_scale_rejects_unsupported_recipe(
        self, scale_dtype, use_fast_accum
    ):
        from torch._inductor.fx_passes.post_grad import _can_fold_scaled_mm_output_scale

        match = _make_output_scale_match(
            scale_dtype=scale_dtype,
            use_fast_accum=use_fast_accum,
        )

        with config.patch(_nvgemm_config()):
            self.assertFalse(_can_fold_scaled_mm_output_scale(match))

    def test_scaled_mm_output_scale_does_not_fold_with_pipelined_autotuning(self):
        """Keep the original graph when native-choice failures are deferred."""
        from torch._inductor.fx_passes.post_grad import _can_fold_scaled_mm_output_scale

        match = _make_output_scale_match(scale_dtype=torch.float8_e4m3fn)
        with config.patch(
            {
                "max_autotune": True,
                "pipeline_max_autotune_gemm": True,
            }
        ):
            self.assertFalse(_can_fold_scaled_mm_output_scale(match))

    def test_scaled_mm_public_scale_result_preserves_bf16_semantics(self):
        """Keep a following multiply when scaled-mm already has scale_result."""
        m, n, k = 32, 512, 512
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        scale_result = torch.full((), 2.0, device="cuda")
        output_scale = torch.full((), 0.5, device="cuda")

        def scaled_mm(a, b, scale_a, scale_b, scale_result, output_scale):
            return (
                torch._scaled_mm(
                    a,
                    b,
                    scale_a=scale_a,
                    scale_b=scale_b,
                    scale_result=scale_result,
                    out_dtype=torch.bfloat16,
                )
                * output_scale
            )

        expected = scaled_mm(a, b, scale_a, scale_b, scale_result, output_scale)
        torch._dynamo.reset()
        counters["inductor"]["scaled_mm_output_scale_fused"] = 0
        with config.patch(_nvgemm_config()):
            actual = torch.compile(scaled_mm)(
                a, b, scale_a, scale_b, scale_result, output_scale
            )

        torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=0)
        self.assertEqual(counters["inductor"]["scaled_mm_output_scale_fused"], 0)

    def test_scaled_mm_output_scale_does_not_duplicate_shared_gemm(self):
        """Keep the multiply when the unscaled GEMM result is also returned."""
        m, n, k = 32, 512, 512
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        alpha = torch.rand((), device="cuda")

        def scaled_mm_with_shared_output(a, b, scale_a, scale_b, alpha):
            result = _nvfp4_scaled_mm(a, b, scale_a, scale_b)
            return result, result * alpha

        expected = scaled_mm_with_shared_output(a, b, scale_a, scale_b, alpha)
        torch._dynamo.reset()
        counters["inductor"]["scaled_mm_output_scale_fused"] = 0
        with config.patch(_nvgemm_config()):
            actual = torch.compile(scaled_mm_with_shared_output)(
                a, b, scale_a, scale_b, alpha
            )

        torch.testing.assert_close(
            actual[0], expected[0], equal_nan=True, atol=0, rtol=0
        )
        torch.testing.assert_close(
            actual[1], expected[1], equal_nan=True, atol=0, rtol=1e-2
        )
        self.assertEqual(counters["inductor"]["scaled_mm_output_scale_fused"], 0)

    def test_scaled_mm_output_scale_aten_fallback_uses_matching_policy(self):
        """Keep the ATen fallback comparable to the native NVGEMM choice."""
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller
        from torch._inductor.kernel import mm

        m, n, k = 32, 512, 512
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        alpha = torch.rand((), device="cuda")

        expected = _nvfp4_scaled_mm_with_output_scale(a, b, scale_a, scale_b, alpha)
        torch._dynamo.reset()
        counters["inductor"]["scaled_mm_output_scale_fused"] = 0
        with (
            config.patch(
                _nvgemm_config(
                    max_autotune_gemm_backends="ATEN,TRITON,CPP,NVGEMM",
                    autotune_cudagraph_benchmarking=True,
                    compile_threads=1,
                    force_disable_caches=True,
                )
            ),
            mock.patch.object(
                NVUniversalGemmCaller, "benchmark", return_value=float("inf")
            ),
            mock.patch.object(
                mm.aten__scaled_mm_with_output_scale,
                "maybe_append_choice",
                wraps=mm.aten__scaled_mm_with_output_scale.maybe_append_choice,
            ) as add_aten_choice,
        ):
            actual, (code,) = run_and_get_code(
                torch.compile(_nvfp4_scaled_mm_with_output_scale),
                a,
                b,
                scale_a,
                scale_b,
                alpha,
            )

        torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=0)
        self.assertEqual(counters["inductor"]["scaled_mm_output_scale_fused"], 1)
        self.assertIn("extern_kernels.scaled_mm_with_output_scale", code)
        benchmark_policy = add_aten_choice.call_args.kwargs["benchmark_request_kwargs"]
        self.assertEqual(benchmark_policy["cudagraph_unroll"], 16)
        self.assertEqual(benchmark_policy["cudagraph_cold_cache_input_indices"], (1, 3))

    def test_scaled_mm_output_scale_falls_back_after_native_choice_failure(self):
        """Resume ordinary lowering when every native-scale choice fails."""
        from torch._inductor.kernel import mm
        from torch._inductor.select_algorithm import NoValidChoicesError

        m, n, k = 32, 512, 512
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        alpha = torch.rand((), device="cuda")

        expected = _nvfp4_scaled_mm_with_output_scale(a, b, scale_a, scale_b, alpha)
        original_select = mm.autotune_select_algorithm
        select_calls = 0

        def fail_native_scale_once(*args, **kwargs):
            nonlocal select_calls
            select_calls += 1
            if select_calls == 1:
                raise NoValidChoicesError("injected native-scale failure")
            return original_select(*args, **kwargs)

        torch._dynamo.reset()
        with (
            config.patch(_nvgemm_config(max_autotune_gemm_backends="ATEN,NVGEMM")),
            mock.patch.object(
                mm,
                "autotune_select_algorithm",
                side_effect=fail_native_scale_once,
            ),
        ):
            actual = torch.compile(_nvfp4_scaled_mm_with_output_scale)(
                a, b, scale_a, scale_b, alpha
            )

        torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=1e-2)
        self.assertGreaterEqual(select_calls, 2)

    @parametrize(
        "packed_value,input_scale,output_scale,expected_kind",
        (
            (0x77, 448.0, 1e-5, "inf"),
            (0x11, 1.0, 1e-8, "zero"),
        ),
    )
    def test_scaled_mm_output_scale_preserves_rounding(
        self, packed_value, input_scale, output_scale, expected_kind
    ):
        """Apply output scaling after both the GEMM and scalar output casts."""
        m, n, k = 32, 32, 512
        packed_k = k // 2
        scale_k = _prep_k(k, 16)
        a = torch.full(
            (m, packed_k), packed_value, device="cuda", dtype=torch.uint8
        ).view(torch.float4_e2m1fn_x2)
        b = (
            torch.full((n, packed_k), packed_value, device="cuda", dtype=torch.uint8)
            .view(torch.float4_e2m1fn_x2)
            .T
        )
        scale_a = torch.full(
            (_round_up(m, 128) * scale_k,), input_scale, device="cuda"
        ).to(torch.float8_e4m3fn)
        scale_b = torch.full(
            (_round_up(n, 128) * scale_k,), input_scale, device="cuda"
        ).to(torch.float8_e4m3fn)
        output_scale = torch.tensor(output_scale, device="cuda")

        def scaled_mm(a, b, scale_a, scale_b, output_scale):
            return (
                _nvfp4_scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.float16)
                * output_scale
            )

        expected = scaled_mm(a, b, scale_a, scale_b, output_scale)
        if expected_kind == "inf":
            self.assertTrue(torch.isinf(expected).all())
        else:
            self.assertEqual(expected.count_nonzero(), 0)
        torch._dynamo.reset()
        counters["inductor"]["scaled_mm_output_scale_fused"] = 0
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=1)):
            actual, (code,) = run_and_get_code(
                torch.compile(scaled_mm), a, b, scale_a, scale_b, output_scale
            )

        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        self.assertEqual(counters["inductor"]["scaled_mm_output_scale_fused"], 1)
        self.assertIn("output_scale=", code)

    @parametrize("scale_kind", ("vector", "literal"))
    def test_scaled_mm_rejects_non_native_output_scale(self, scale_kind):
        m, n, k = 32, 512, 512
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        output_scale = torch.rand(1, device="cuda") if scale_kind == "vector" else None

        def scaled_mm(a, b, scale_a, scale_b, output_scale):
            result = _nvfp4_scaled_mm(a, b, scale_a, scale_b)
            return result * (0.5 if output_scale is None else output_scale)

        expected = scaled_mm(a, b, scale_a, scale_b, output_scale)
        torch._dynamo.reset()
        counters["inductor"]["scaled_mm_output_scale_fused"] = 0
        with config.patch(_nvgemm_config()):
            actual = torch.compile(scaled_mm)(a, b, scale_a, scale_b, output_scale)

        if scale_kind == "vector":
            self.assertEqual(actual.dtype, torch.float32)
            self.assertEqual(actual.shape, expected.shape)
        torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=0)
        self.assertEqual(counters["inductor"]["scaled_mm_output_scale_fused"], 0)

    def test_blockscaled_operator_cache_tracks_generation_policy(self):
        from torch._inductor.codegen.nv_universal_gemm import kernel_cache

        policies = (("0", False), ("autotune", False), ("0", True), ("0", False))
        seen = []

        class Provider:
            @staticmethod
            def generate_operators_for_policy(
                metadata_filter, *, prefetch_mode, use_pdl
            ):
                seen.append((prefetch_mode, use_pdl))
                return []

        kernel_cache.clear_cache()
        self.addCleanup(kernel_cache.clear_cache)
        with mock.patch.object(
            kernel_cache, "_blockscaled_provider_classes", return_value=[Provider]
        ):
            for policy in policies:
                kernel_cache._blockscaled_operators(*policy)

        self.assertEqual(seen, [("0", False), ("autotune", False), ("0", True)])

        kernel_cache.clear_cache()
        with mock.patch.object(
            kernel_cache, "_blockscaled_operators", return_value=()
        ) as generated:
            for prefetch_mode, use_pdl in policies:
                kernel_cache._blockscaled_manifest(100, (), prefetch_mode, use_pdl)

        self.assertEqual(
            [call.args for call in generated.call_args_list],
            [("0", False), ("autotune", False), ("0", True)],
        )

        class Operand:
            dtype = torch.float16
            shape = (2, 2)
            stride = (2, 1)

        args = MagicMock(
            A=Operand(), B=Operand(), out=Operand(), accumulator_type=torch.float32
        )
        overridden = []

        def overridden_candidates(*unused_args, prefetch_mode=None, use_pdl=None):
            self.assertEqual(prefetch_mode, "autotune")
            kernel = MagicMock()
            kernel.metadata.operator_name = f"test_override_{use_pdl}"
            overridden.append((use_pdl, kernel))
            return [kernel]

        kernel_cache.clear_cache()
        try:
            with (
                mock.patch.object(
                    kernel_cache,
                    "_scaled_candidates",
                    side_effect=overridden_candidates,
                ) as generated,
                config.patch(nvgemm_pdl="1"),
            ):
                explicit_off = kernel_cache.partition_compatible_kernels(
                    args,
                    100,
                    lambda metadata: 0,
                    1,
                    candidate_source="scaled",
                    classifier_key="test",
                    scaled_use_pdl=False,
                )
                explicit_on = kernel_cache.partition_compatible_kernels(
                    args,
                    100,
                    lambda metadata: 0,
                    1,
                    candidate_source="scaled",
                    classifier_key="test",
                    scaled_use_pdl=True,
                )
                explicit_off_repeated = kernel_cache.partition_compatible_kernels(
                    args,
                    100,
                    lambda metadata: 0,
                    1,
                    candidate_source="scaled",
                    classifier_key="test",
                    scaled_use_pdl=False,
                )
        finally:
            kernel_cache.clear_cache()

        self.assertEqual(generated.call_count, 2)
        self.assertEqual([use_pdl for use_pdl, _ in overridden], [False, True])
        self.assertIs(explicit_off[0][0], explicit_off_repeated[0][0])
        self.assertIsNot(explicit_off[0][0], explicit_on[0][0])

    def test_cudagraphs_intermediate_addmm(self):
        """An NVGEMM addmm whose bias-epilogue output is an intermediate consumed
        downstream must not leave that output retained by the cached EFC kernel,
        or CUDA graph capture fails ("tensor(s) in the cudagraph pool not tracked
        as outputs") and the tensor leaks. The cached kernel is built from
        meta-device tensors, so runtime outputs flow only through the per-call
        arguments.
        """
        dtype = torch.bfloat16
        m, k = 512, 512
        # Scaled down so the chained bf16 matmul stays well-conditioned.
        bias = torch.randn(k, dtype=dtype, device="cuda") * 0.1
        x = torch.randn(m, k, dtype=dtype, device="cuda") * 0.1
        w = torch.randn(k, k, dtype=dtype, device="cuda") * 0.1

        def chain(bias, x, w):
            # h is an NVGEMM addmm output consumed downstream (not the graph's
            # final output), which is what triggers the retention bug.
            h = torch.addmm(bias, x, w.t())
            return torch.addmm(bias, h, w.t())

        expected = chain(bias.float(), x.float(), w.float()).to(dtype)

        torch._dynamo.reset()

        cfg = _nvgemm_config()
        cfg["triton.cudagraphs"] = True
        with config.patch(cfg):
            compiled_fn = torch.compile(chain)
            for _ in range(3):
                result = compiled_fn(bias, x, w)

        torch.testing.assert_close(result, expected, rtol=1.6e-2, atol=1e-1)

    @unittest.skipIf(IS_FBCODE, "CUTLASS Operator API is not available in fbcode")
    def test_vendored_dense_grouped_n_feed_main_filters_cta_shapes(self):
        from cutlass import Float32

        from torch._inductor.codegen.nv_universal_gemm.kernel_cache import (
            _args_query_candidates,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _create_gemm_arguments,
        )
        from torch._inductor.kernel.gemm_epilogue import GemmReductionArguments

        m, n, k = 128, 128, 64
        a = torch.empty((m, k), device="cuda", dtype=torch.bfloat16)
        b = torch.empty((k, n), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        feed = torch.empty((m, n), device="cuda")
        args = _create_gemm_arguments(
            "GEMM",
            (a, b),
            out,
            Float32,
            local_reduce=GemmReductionArguments(
                group=16,
                axis=1,
                reduction_type="sum",
                feeds_main=True,
                feed_output=feed,
                consumer_fn=(
                    "def consumer(accumulator, reduction, _secondary):\n"
                    "    return accumulator + reduction"
                ),
            ),
        )
        kernels = [
            kernel
            for kernel in _args_query_candidates(args, 100, efc_only=True)
            if "VendoredDenseGemmEFCOperator" in kernel.metadata.operator_name
        ]

        self.assertTrue(kernels)
        for kernel in kernels:
            design = kernel.metadata.design
            self.assertFalse(design.use_2cta_mma)
            self.assertEqual(design.tile_shape[0], 128)

    @unittest.skipIf(IS_FBCODE, "CUTLASS Operator API is not available in fbcode")
    def test_vendored_dense_efc_exposes_wide_n_tiles(self):
        from cutlass import Float32

        from torch._inductor.codegen.nv_universal_gemm.kernel_cache import (
            _args_query_candidates,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _create_gemm_arguments,
        )

        m, n, k = 256, 512, 64
        a = torch.empty((m, k), device="cuda", dtype=torch.bfloat16)
        b = torch.empty((k, n), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        args = _create_gemm_arguments("GEMM", (a, b), out, Float32)
        tile_ns = {
            kernel.metadata.design.tile_shape[1]
            for kernel in _args_query_candidates(args, 100, efc_only=True)
            if "VendoredDenseGemmEFCOperator" in kernel.metadata.operator_name
        }

        self.assertTrue({64, 128, 160, 192, 224, 256}.issubset(tile_ns))

    def test_efc_epilogue_lookup_no_deadlock(self):
        """get_efc_kernel_with_epilogue holds _cache_lock and, when the base EFC
        kernel is not pre-resolved and misses the args cache, calls
        get_kernel_by_name -> _ensure_caches, which re-acquires _cache_lock on the
        same thread. With a plain (non-reentrant) lock this self-deadlocks; the
        lock is an RLock. Run the reentrant path in a worker thread and assert it
        completes (a plain Lock would hang here).
        """
        from torch._inductor.codegen.nv_universal_gemm import kernel_cache

        # Force the manifest-fallback re-entry: no cached manifest, empty args
        # cache, unknown name, no pre-resolved base_kernel.
        kernel_cache.clear_cache()
        result = []

        def worker():
            result.append(
                kernel_cache.get_efc_kernel_with_epilogue(
                    "__nonexistent_kernel__", None, base_kernel=None
                )
            )

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=120)
        self.assertFalse(
            t.is_alive(),
            "get_efc_kernel_with_epilogue deadlocked (reentrant _cache_lock)",
        )
        self.assertIsNone(result[0])

    def test_efc_epilogue_cache_separates_reduction_specializations(self):
        from torch._inductor.codegen.nv_universal_gemm import kernel_cache

        class FakeOperator:
            def __init__(self, metadata):
                self.metadata = metadata

        base_metadata = mock.Mock(
            operands=object(),
            design=object(),
            operator_name="test_efc",
            operator_class=FakeOperator,
            supported_targets=object(),
        )
        base_kernel = FakeOperator(base_metadata)
        epilogue_args = mock.Mock(tensors={})
        sum_specialization = (("reduction_type", "sum"),)
        max_specialization = (("reduction_type", "max"),)

        kernel_cache.clear_cache()
        try:
            with (
                mock.patch.object(
                    kernel_cache, "_meta_epilogue_metadata", return_value=object()
                ),
                mock.patch(
                    "cutlass.operators.metadata.OperatorMetadata",
                    side_effect=lambda **kwargs: mock.Mock(**kwargs),
                ),
            ):
                first = kernel_cache.get_efc_kernel_with_epilogue(
                    "test_efc",
                    epilogue_args,
                    epilogue_source="same_epilogue",
                    base_kernel=base_kernel,
                    specialization=sum_specialization,
                )
                same = kernel_cache.get_efc_kernel_with_epilogue(
                    "test_efc",
                    epilogue_args,
                    epilogue_source="same_epilogue",
                    base_kernel=base_kernel,
                    specialization=sum_specialization,
                )
                different = kernel_cache.get_efc_kernel_with_epilogue(
                    "test_efc",
                    epilogue_args,
                    epilogue_source="same_epilogue",
                    base_kernel=base_kernel,
                    specialization=max_specialization,
                )
        finally:
            kernel_cache.clear_cache()

        self.assertIs(first, same)
        self.assertIsNot(first, different)

    def test_unaligned_base_pointer_rejected(self):
        """Test that matmul with unaligned base pointer is rejected.

        cutlass.operators requires 16-byte aligned base pointers. Since alignment
        can't be checked at compile time (FakeTensors don't have real pointers),
        Inductor must guard against unaligned buffers.
        """
        m, n, k = 512, 512, 512
        dtype = torch.bfloat16
        device = "cuda"

        def matmul(a, b):
            return a @ b

        # offset=117 elements * 2 bytes = 234 bytes (NOT 16-byte aligned)
        storage = torch.randn(m * k + 512, device=device, dtype=dtype)
        a = torch.as_strided(storage[117:], (m, k), (k, 1))
        b = torch.randn(k, n, device=device, dtype=dtype)

        torch._dynamo.reset()

        with config.patch(_nvgemm_config()):
            compiled_fn = torch.compile(matmul)
            with self.assertRaisesRegex(
                Exception, "NoValidChoicesError|no valid choice"
            ):
                compiled_fn(a, b)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_reinterpret_view_from_slice(self, dtype):
        """Test that sliced tensors (creating ReinterpretViews) work correctly.

        When tensors are slices of a shared buffer (e.g., from a fused projection),
        they become ReinterpretViews with non-contiguous strides.
        """
        m, n, k = 512, 512, 512
        device = "cuda"

        def fn(x, weight):
            projected = x @ weight  # (m, 2*n)
            a, b = projected.split(n, dim=1)  # Each is (m, n)
            return a @ b.t()  # (m, m)

        x = torch.randn(m, k, device=device, dtype=dtype)
        weight = torch.randn(k, 2 * n, device=device, dtype=dtype)
        expected = fn(x, weight)

        torch._dynamo.reset()

        with config.patch(_nvgemm_config()):
            compiled_fn = torch.compile(fn)
            result = compiled_fn(x, weight)

        torch.testing.assert_close(result, expected)

    def test_workspace_allocation(self):
        """Test that workspace allocation works correctly.

        Since no current CUTLASS kernels require a workspace, we mock the
        kernel.get_workspace_size method to return a non-zero value.
        """
        m, n, k = 512, 512, 512
        dtype = torch.bfloat16
        device = "cuda"

        def matmul(a, b):
            return a @ b

        a = torch.randn(m, k, device=device, dtype=dtype)
        b = torch.randn(k, n, device=device, dtype=dtype)
        expected = matmul(a, b)

        torch._dynamo.reset()

        import cutlass.operators
        from cutlass.operators.workspace import AllocationRequirement

        def patched_get_workspace_size(self, args):
            return AllocationRequirement(size_bytes=1024, ptr_alignment=1)

        with patch.object(
            cutlass.operators.Operator,
            "get_workspace_size",
            patched_get_workspace_size,
        ):
            with config.patch(_nvgemm_config()):
                result, (code,) = run_and_get_code(
                    torch.compile(matmul),
                    a,
                    b,
                )

        self.assertIn("workspace=workspace", code)
        torch.testing.assert_close(result, expected)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_bmm_non_standard_batch_stride(self, dtype):
        """Test BMM path with non-standard batch strides."""
        batch, m, n, k = 8, 64, 256, 128
        device = "cuda"

        def bmm(a, b):
            return torch.bmm(a, b)

        # Transpose creates non-largest batch stride
        a_base = torch.randn(m, batch, k, device=device, dtype=dtype)
        a = a_base.transpose(0, 1)  # (batch, m, k) with stride (k, batch*k, 1)

        b_base = torch.randn(k, batch, n, device=device, dtype=dtype)
        b = b_base.transpose(0, 1)  # (batch, k, n) with stride (n, batch*n, 1)

        if a.stride()[0] == a.shape[1] * a.shape[2]:
            raise AssertionError(
                "Test setup error: a should have non-standard batch stride"
            )
        if b.stride()[0] == b.shape[1] * b.shape[2]:
            raise AssertionError(
                "Test setup error: b should have non-standard batch stride"
            )

        expected = bmm(a, b)

        torch._dynamo.reset()

        with config.patch(_nvgemm_config()):
            compiled_fn = torch.compile(bmm)
            result = compiled_fn(a, b)

        torch.testing.assert_close(result, expected)

    @parametrize(
        "layout_a",
        ("contiguous", "aligned_offset", "view"),
    )
    @parametrize(
        "m,n,k",
        (
            (256, 512, 1024),
            (256, 1024, 512),
            (128, 256, 512),
            (512, 256, 1024),
        ),
    )
    def test_scaled_gemm_mxfp8(self, layout_a, m, n, k):
        """Test MXFP8 scaled GEMM with NVGEMM backend."""
        block_size = 32

        def scaled_mm(a, b, scale_a, scale_b):
            return torch._scaled_mm(
                a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.float32
            )

        a_fp8 = _create_tensor_with_layout(layout_a, m, k, torch.float8_e4m3fn)
        b_fp8 = torch.randint(-1, 2, (n, k), device="cuda").to(torch.float8_e4m3fn).T

        scale_a = torch.rand(m, _prep_k(k, block_size), device="cuda").to(
            torch.float8_e8m0fnu
        )
        scale_b = torch.rand(_prep_k(k, block_size), n, device="cuda").to(
            torch.float8_e8m0fnu
        )

        expected = scaled_mm(a_fp8, b_fp8, scale_a, scale_b)

        torch._dynamo.reset()

        with config.patch(_nvgemm_config()):
            compiled_fn = torch.compile(scaled_mm)
            result = compiled_fn(a_fp8, b_fp8, scale_a, scale_b)

        torch.testing.assert_close(result, expected)

    @parametrize(
        "m,n,k",
        (
            (16, 512, 1024),
            (32, 256, 512),
            (64, 512, 1024),
            (64, 64, 512),
        ),
    )
    def test_scaled_gemm_nvf4_padded_scales(self, m, n, k):
        """Test NVF4 with padded scales (M or N < 128).

        torch._scaled_mm creates scales with block_size_mn=128 padding,
        producing more elements than the kernel expects. The kernel's
        _supports() must accept both padded and unpadded scale numels.
        """
        packed_k = k // 2

        def scaled_mm(a, b, scale_a, scale_b):
            return torch._scaled_mm(
                a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16
            )

        a_fp4 = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b_fp4 = torch.randint(
            0, 256, (n, packed_k), device="cuda", dtype=torch.uint8
        ).view(torch.float4_e2m1fn_x2)
        b_fp4_t = b_fp4.T

        num_k_blocks = ceildiv(k, 16)
        padded_k_blocks = _round_up(num_k_blocks, 4)
        scale_a_numel = _round_up(m, 128) * padded_k_blocks
        scale_b_numel = _round_up(n, 128) * padded_k_blocks

        scale_a = torch.rand(scale_a_numel, device="cuda").to(torch.float8_e4m3fn)
        scale_b = torch.rand(scale_b_numel, device="cuda").to(torch.float8_e4m3fn)

        expected = scaled_mm(a_fp4, b_fp4_t, scale_a, scale_b)

        torch._dynamo.reset()

        with config.patch(
            _nvgemm_config(
                **{"test_configs.autotune_choice_desc_regex": "inductor_vendored"}
            )
        ):
            compiled_fn = torch.compile(scaled_mm)
            result = compiled_fn(a_fp4, b_fp4_t, scale_a, scale_b)

        torch.testing.assert_close(result, expected, equal_nan=True)

    @unittest.skipIf(IS_FBCODE, "CUTLASS Operator API is not available in fbcode")
    def test_scaled_gemm_grouped_n_reduce_provider(self):
        from cutlass import Float32
        from cutlass.operators import ScaleMode, ScaleSwizzleMode

        from torch._inductor.codegen.nv_universal_gemm.kernel_cache import (
            _scaled_candidates,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _create_gemm_arguments,
        )
        from torch._inductor.kernel.gemm_epilogue import GemmReductionArguments

        m, n, k = 128, 128, 512
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        group = 32
        reduce_out = torch.empty((m, n // group), device="cuda", dtype=torch.float32)
        mode = ScaleMode.Blockwise1x16
        swizzle = ScaleSwizzleMode.Swizzle32x4x4
        args = _create_gemm_arguments(
            "SCALED_GEMM",
            (a, b, scale_a, scale_b),
            out,
            Float32,
            scale_mode_a=mode,
            swizzle_mode_a=swizzle,
            scale_mode_b=mode,
            swizzle_mode_b=swizzle,
            local_reduce=GemmReductionArguments(
                output=reduce_out,
                group=group,
                axis=1,
            ),
        )
        kernel = next(
            candidate
            for candidate in _scaled_candidates(args, 100, efc_only=True)
            if candidate.metadata.design.tile_shape[1] == n
        )
        artifact = kernel.compile(args)
        kernel.run(
            args,
            artifact,
            stream=torch.cuda.current_stream(),
            assume_supported_args=True,
        )
        torch.cuda.synchronize()
        self.assertEqual(
            reduce_out,
            out.float().view(m, -1, group).sum(-1),
        )

    @unittest.skipIf(IS_FBCODE, "CUTLASS Operator API is not available in fbcode")
    def test_scaled_gemm_unit_dim_epilogue_non_current_stream(self):
        from cutlass import Float32
        from cutlass.operators import ScaleMode, ScaleSwizzleMode
        from cutlass.operators.arguments import EpilogueArguments

        from torch._inductor.codegen.nv_universal_gemm.kernel_cache import (
            _scaled_candidates,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _create_gemm_arguments,
        )

        m, n, k = 1, 128, 512
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        bias = torch.randn((1, 1), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        expected = (
            torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            + bias
        )
        epilogue = EpilogueArguments(
            epilogue_fn="def epilogue(accum, bias):\n    D = accum + bias\n    return D\n",
            bias=bias,
            D=out,
        )
        mode = ScaleMode.Blockwise1x16
        swizzle = ScaleSwizzleMode.Swizzle32x4x4
        args = _create_gemm_arguments(
            "SCALED_GEMM",
            (a, b, scale_a, scale_b),
            out,
            Float32,
            scale_mode_a=mode,
            swizzle_mode_a=swizzle,
            scale_mode_b=mode,
            swizzle_mode_b=swizzle,
            epilogue=epilogue,
        )
        selection_args = _create_gemm_arguments(
            "SCALED_GEMM",
            (a, b, scale_a, scale_b),
            out,
            Float32,
            scale_mode_a=mode,
            swizzle_mode_a=swizzle,
            scale_mode_b=mode,
            swizzle_mode_b=swizzle,
        )
        kernel = next(
            candidate
            for candidate in _scaled_candidates(selection_args, 100, efc_only=True)
            if candidate.metadata.design.tile_shape[1] == n
        )
        artifact = kernel.compile(args)
        torch.cuda.synchronize()
        torch.cuda._sleep(10_000_000)
        stream = torch.cuda.Stream()
        kernel.run(args, artifact, stream=stream, assume_supported_args=True)
        stream.synchronize()
        self.assertEqual(out, expected)

    @parametrize("out_dtype", (torch.float32, torch.bfloat16))
    @parametrize(
        "layout_a",
        ("contiguous", "aligned_offset", "view"),
    )
    @parametrize(
        "m,n,k",
        (
            (256, 512, 1024),
            (256, 1024, 512),
            (128, 256, 512),
            (512, 256, 1024),
        ),
    )
    def test_scaled_gemm_nvf4(self, out_dtype, layout_a, m, n, k):
        """Test NVF4 (Float4 + Float8E4M3FN scales, block_size=16) with NVGEMM backend."""
        packed_k = k // 2
        block_size = 16

        def scaled_mm(a, b, scale_a, scale_b):
            return torch._scaled_mm(
                a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype
            )

        a_fp4 = _create_tensor_with_layout(
            layout_a, m, packed_k, torch.float4_e2m1fn_x2
        )
        b_fp4 = torch.randint(
            0, 256, (n, packed_k), device="cuda", dtype=torch.uint8
        ).view(torch.float4_e2m1fn_x2)
        b_fp4_t = b_fp4.T

        num_k_blocks = ceildiv(k, block_size)
        padded_k_blocks = _round_up(num_k_blocks, 4)
        block_size_mn = 128
        scale_a_numel = block_size_mn * ceildiv(m, block_size_mn) * padded_k_blocks
        scale_b_numel = block_size_mn * ceildiv(n, block_size_mn) * padded_k_blocks

        scale_a = torch.rand(scale_a_numel, device="cuda").to(torch.float8_e4m3fn)
        scale_b = torch.rand(scale_b_numel, device="cuda").to(torch.float8_e4m3fn)

        expected = scaled_mm(a_fp4, b_fp4_t, scale_a, scale_b)

        torch._dynamo.reset()

        with config.patch(
            _nvgemm_config(
                **{"test_configs.autotune_choice_desc_regex": "inductor_vendored"}
            )
        ):
            compiled_fn = torch.compile(scaled_mm)
            result = compiled_fn(a_fp4, b_fp4_t, scale_a, scale_b)

        # a_fp4 and b_fp4_t could come with NaNs.
        torch.testing.assert_close(result, expected, equal_nan=True)

    @parametrize(
        "layout_a",
        ("contiguous", "aligned_offset", "view", "padded"),
    )
    def test_grouped_gemm(self, layout_a):
        """Test grouped GEMM with NVGEMM backend and various A layouts.

        GroupedGemm currently only supports TN layout (column-major B).
        """
        g, k, n = 4, 256, 256
        dtype = torch.bfloat16
        device = "cuda"

        def grouped_mm(a, b, offsets):
            return torch._grouped_mm(a, b, offs=offsets)

        b = torch.randn(g, n, k, device=device, dtype=dtype).permute(0, 2, 1)

        m_per_group = [64, 64, 64, 64]
        total_m = sum(m_per_group)
        offsets = torch.tensor(
            [sum(m_per_group[: i + 1]) for i in range(g)],
            device=device,
            dtype=torch.int32,
        )
        a = _create_tensor_with_layout(layout_a, total_m, k, dtype, device)

        expected = grouped_mm(a, b, offsets)

        torch._dynamo.reset()

        with config.patch(_nvgemm_config()):
            compiled_fn = torch.compile(grouped_mm)
            result = compiled_fn(a, b, offsets)

        torch.testing.assert_close(result, expected)

    def test_grouped_gemm_varying_offsets(self):
        """Test that different offset distributions produce correct results.

        Runs the same compiled function with two different offset distributions
        (same total_m) to verify offsets are handled dynamically at runtime.
        """
        g, k, n = 4, 256, 256
        dtype = torch.bfloat16
        device = "cuda"

        def grouped_mm(a, b, offsets):
            return torch._grouped_mm(a, b, offs=offsets)

        b = torch.randn(g, n, k, device=device, dtype=dtype).permute(0, 2, 1)

        m_per_group_1 = [64, 64, 64, 64]
        total_m = sum(m_per_group_1)
        offsets_1 = torch.tensor(
            [sum(m_per_group_1[: i + 1]) for i in range(g)],
            device=device,
            dtype=torch.int32,
        )
        a_1 = torch.randn(total_m, k, device=device, dtype=dtype)

        m_per_group_2 = [32, 96, 48, 80]
        if sum(m_per_group_2) != total_m:
            raise AssertionError("Total M must match for cache key test")
        offsets_2 = torch.tensor(
            [sum(m_per_group_2[: i + 1]) for i in range(g)],
            device=device,
            dtype=torch.int32,
        )
        a_2 = torch.randn(total_m, k, device=device, dtype=dtype)

        expected_1 = grouped_mm(a_1, b, offsets_1)
        expected_2 = grouped_mm(a_2, b, offsets_2)

        torch._dynamo.reset()

        with config.patch(_nvgemm_config()):
            compiled_fn = torch.compile(grouped_mm)

            result_1 = compiled_fn(a_1, b, offsets_1)
            torch.testing.assert_close(result_1, expected_1)

            result_2 = compiled_fn(a_2, b, offsets_2)
            torch.testing.assert_close(result_2, expected_2)

            self.assertFalse(torch.allclose(result_1, result_2))


@unittest.skipIf(
    not ensure_nv_universal_gemm_available(), "cutlass.operators not available"
)
@instantiate_parametrized_tests
class TestNVUniversalGemmDiscovery(TestCase):
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    @parametrize("padded_a", (False, True))
    @parametrize("column_major_b", (False, True))
    @parametrize(
        "g,m,n,k",
        (
            (2, 16, 64, 64),
            (8, 512, 4096, 14336),
            (256, 2048, 4096, 7168),
            (2, 32, 64, 7),
        ),
    )
    def test_grouped_query_matches_provider(
        self, dtype, padded_a, column_major_b, g, m, n, k
    ):
        import cutlass.operators
        from cutlass.operators.providers.cutedsl.gemm.sm100_contiguous_offset_2d3d_dense_gemm import (
            ContiguousOffset2D3DGemmDenseOperator,
        )

        from torch._inductor.codegen.nv_universal_gemm import kernel_cache

        a = torch.empty_strided(
            (m, k), (k + 8 if padded_a else k, 1), device="meta", dtype=dtype
        )
        b_stride = (k * n, 1, k) if column_major_b else (k * n, n, 1)
        b = torch.empty_strided((g, k, n), b_stride, device="meta", dtype=dtype)
        out = torch.empty((m, n), device="meta", dtype=dtype)
        offsets = torch.empty(g, device="meta", dtype=torch.int32)
        args = cutlass.operators.GroupedGemmArguments(
            a, b, out, accumulator_type=torch.float32, offsets=offsets
        )
        reference = kernel_cache._filter_supported(
            ContiguousOffset2D3DGemmDenseOperator.generate_operators(lambda md: True),
            args,
            100,
        )
        with (
            patch.object(kernel_cache, "_partition_cache", {}),
            patch.object(kernel_cache, "_ops_by_name", {}),
            patch.object(
                kernel_cache,
                "_get_kernel_cache",
                side_effect=AssertionError("manifest used"),
            ),
        ):
            (queried,) = kernel_cache.partition_compatible_kernels(
                args,
                100,
                lambda md: 0,
                1,
                candidate_source="args",
                classifier_key="grouped_query_test",
            )
            self.assertEqual(
                {op.metadata.operator_name for op in queried},
                {op.metadata.operator_name for op in reference},
            )
            self.assertEqual(bool(queried), column_major_b and k % 8 == 0)
            for op in queried:
                self.assertIs(
                    kernel_cache.get_kernel_by_name(op.metadata.operator_name), op
                )


@unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
class TestNVUniversalGemmScheduling(TestCase):
    def setUp(self):
        super().setUp()

        def make_buffer(name, size, stride=None):
            if stride is None:
                stride = ir.FlexibleLayout.contiguous_strides(size)
            layout = ir.FixedLayout(torch.device("cuda"), torch.bfloat16, size, stride)
            return ir.InputBuffer(name=name, layout=layout)

        storage = torch.empty(32768, device="cuda", dtype=torch.bfloat16)
        bias_example = storage[30000:30016].view(4, 4)
        shared_example = storage[:32]
        fx_graph = torch.fx.Graph()
        bias_input = fx_graph.placeholder("bias")
        shared_input = fx_graph.placeholder("shared_storage")
        fx_graph.output((bias_input, shared_input))
        graph = GraphLowering(
            torch.fx.GraphModule(torch.nn.Module(), fx_graph),
            example_inputs=[bias_example, shared_example],
        )
        with V.set_graph_handler(graph):
            graph.run(bias_example, shared_example)
            constant_storage = torch.empty(64, device="cuda", dtype=torch.bfloat16)
            constant_input = graph.add_tensor_constant(
                constant_storage[1:17], name="constant_input"
            ).data.data
            constant_epilogue = graph.add_tensor_constant(
                constant_storage[2:18], name="constant_epilogue"
            ).data.data
        self.graph = graph
        self.bias = graph.graph_inputs["bias"].data.data
        self.shared_storage = graph.graph_inputs["shared_storage"].data.data
        self.constant_input = constant_input
        self.constant_epilogue = constant_epilogue
        self.assertEqual(graph.graph_input_storage_offsets["bias"], 30000)
        self.assertEqual(graph.constants["constant_input"].storage_offset(), 1)
        self.assertEqual(graph.constants["constant_epilogue"].storage_offset(), 2)
        self.b = ir.Buffer(
            name="b",
            layout=ir.NonOwningLayout(
                ir.ReinterpretView(
                    data=self.shared_storage,
                    layout=ir.FixedLayout(
                        torch.device("cuda"),
                        torch.bfloat16,
                        [4, 4],
                        [1, 4],
                        offset=1,
                    ),
                )
            ),
        )
        self.nested = ir.Buffer(
            name="nested",
            layout=ir.NonOwningLayout(
                ir.ReinterpretView(
                    data=ir.StorageBox(self.b),
                    layout=ir.FixedLayout(
                        torch.device("cuda"), torch.bfloat16, [2], [1], offset=2
                    ),
                )
            ),
        )
        self.unnamed_nested = ir.Buffer(
            name="unnamed_nested",
            layout=ir.NonOwningLayout(
                ir.ReinterpretView(
                    data=ir.StorageBox(
                        ir.ReinterpretView(
                            data=ir.StorageBox(self.shared_storage),
                            layout=ir.FixedLayout(
                                torch.device("cuda"),
                                torch.bfloat16,
                                [2],
                                [1],
                                offset=9,
                            ),
                        )
                    ),
                    layout=ir.FixedLayout(
                        torch.device("cuda"),
                        torch.bfloat16,
                        [2],
                        [1],
                        offset=4,
                    ),
                )
            ),
        )
        self.equal_layout_nested = ir.Buffer(
            name="equal_layout_nested",
            layout=ir.NonOwningLayout(
                ir.ReinterpretView(
                    data=self.unnamed_nested.layout.view.data,
                    layout=ir.FixedLayout(
                        torch.device("cuda"), torch.bfloat16, [2], [1], offset=9
                    ),
                )
            ),
        )
        self.out = make_buffer("out", [4, 4], [5, 1])
        self.epilogue_input = ir.ReinterpretView(
            data=self.shared_storage,
            layout=ir.FixedLayout(
                torch.device("cuda"), torch.bfloat16, [2], [1], offset=2
            ),
        )
        self.adjacent_epilogue = ir.Buffer(
            name="adjacent",
            layout=ir.NonOwningLayout(
                ir.ReinterpretView(
                    data=self.shared_storage,
                    layout=ir.FixedLayout(
                        torch.device("cuda"), torch.bfloat16, [2], [1], offset=17
                    ),
                )
            ),
        )
        self.large_stride_epilogue = make_buffer(
            "large_stride_epilogue", [4, 1], [1_000_000_000, 1]
        )
        graph.name_to_buffer.update(
            {
                buf.get_name(): buf
                for buf in (
                    self.bias,
                    self.b,
                    self.nested,
                    self.unnamed_nested,
                    self.equal_layout_nested,
                    self.out,
                    self.epilogue_input,
                    self.adjacent_epilogue,
                    self.large_stride_epilogue,
                )
            }
        )

    def _make_benchmark_kernel(self, *, is_evt_fallback=False, workspace_size=4096):
        with V.set_graph_handler(self.graph):
            return NVUniversalGemmKernel(
                kernel_name="nv_gemm_",
                input_nodes=[self.bias, self.b, self.constant_input],
                output_node=self.out,
                kernel_metadata={"kernel_name": "fixture", "min_cc": 90},
                accumulator_type=torch.float32,
                variant=GemmVariant.GEMM,
                workspace_size=workspace_size,
                bias_node=self.bias,
                epilogue=GemmEpiloguePlan(
                    source=f"def {EPILOGUE_FN_NAME}(accum):\n    return accum",
                    reads=(
                        self.nested.get_name(),
                        self.unnamed_nested.get_name(),
                        self.equal_layout_nested.get_name(),
                        self.epilogue_input.get_name(),
                        self.adjacent_epilogue.get_name(),
                        self.constant_input.get_name(),
                        self.constant_epilogue.get_name(),
                        self.large_stride_epilogue.get_name(),
                    ),
                    writes=(self.out.get_name(),),
                    renames={"D": self.out.get_name()},
                    is_evt_fallback=is_evt_fallback,
                ),
            )

    def test_benchmark_storage_reconstruction(self):
        kernel = self._make_benchmark_kernel()
        with V.set_graph_handler(self.graph):
            arguments = kernel.ordered_arguments()
            parameter_names = ", ".join(argument.name for argument in arguments)
            kernel_source = kernel.render()
            self.assertIn(
                f"def {kernel.kernel_name}_main({parameter_names}, stream=None):",
                kernel_source,
            )
            self.assertIn("stream=stream, workspace=workspace,", kernel_source)
            source = _render_nvgemm_benchmark_helpers(
                NVGemmGeneratedSource(source="", kernel=kernel)
            )
            self.assertIn("nv_gemm__main(*args, stream=stream)", source)
            self.graph.wrapper_code = PythonWrapperCodegen()
            self.assertEqual(
                self.equal_layout_nested.layout.view.codegen_reference(),
                self.shared_storage.get_name(),
            )
        namespace = {}
        exec(compile(source, "<nvgemm-benchmark>", "exec"), namespace)
        args = namespace["get_args"]()
        args_by_name = dict(
            zip((argument.name for argument in arguments), args, strict=True)
        )

        self.assertEqual(
            [
                (argument.name, argument.buffer_name, argument.kind)
                for argument in arguments
            ],
            [
                ("in_ptr0", "bias", "input"),
                ("in_ptr1", "b", "input"),
                ("in_ptr2", "constant_input", "input"),
                ("out_ptr0", "out", "output"),
                ("nested", "nested", "epilogue"),
                ("unnamed_nested", "unnamed_nested", "epilogue"),
                ("equal_layout_nested", "equal_layout_nested", "epilogue"),
                ("shared_storage", "shared_storage", "epilogue"),
                ("adjacent", "adjacent", "epilogue"),
                ("constant_input", "constant_input", "epilogue"),
                ("constant_epilogue", "constant_epilogue", "epilogue"),
                ("large_stride_epilogue", "large_stride_epilogue", "epilogue"),
                ("bias", "bias", "epilogue"),
                ("workspace", None, "workspace"),
            ],
        )
        expected_layouts = {
            "in_ptr0": ((4, 4), (4, 1), 0),
            "in_ptr1": ((4, 4), (1, 4), 1),
            "in_ptr2": ((16,), (1,), 1),
            "out_ptr0": ((4, 4), (5, 1), 0),
            "nested": ((2,), (1,), 3),
            "unnamed_nested": ((2,), (1,), 4),
            "equal_layout_nested": ((2,), (1,), 0),
            "shared_storage": ((2,), (1,), 2),
            "adjacent": ((2,), (1,), 17),
            "constant_input": ((16,), (1,), 1),
            "constant_epilogue": ((16,), (1,), 2),
            "large_stride_epilogue": ((4, 1), (2, 1), 0),
            "bias": ((4, 4), (4, 1), 0),
        }
        self.assertEqual(
            {
                name: (
                    args_by_name[name].shape,
                    args_by_name[name].stride(),
                    args_by_name[name].storage_offset(),
                )
                for name in expected_layouts
            },
            expected_layouts,
        )
        self.assertTrue(
            torch._C._is_alias_of(
                args_by_name["in_ptr1"], args_by_name["shared_storage"]
            )
        )
        self.assertTrue(
            torch._C._is_alias_of(args_by_name["in_ptr1"], args_by_name["nested"])
        )
        self.assertTrue(
            torch._C._is_alias_of(
                args_by_name["in_ptr1"], args_by_name["unnamed_nested"]
            )
        )
        self.assertTrue(
            torch._C._is_alias_of(
                args_by_name["equal_layout_nested"], args_by_name["shared_storage"]
            )
        )
        self.assertTrue(
            torch._C._is_alias_of(args_by_name["in_ptr1"], args_by_name["adjacent"])
        )
        self.assertEqual(args_by_name["in_ptr1"].data_ptr() % 16, 2)
        self.assertEqual(args_by_name["nested"].data_ptr() % 16, 6)
        self.assertEqual(
            args_by_name["nested"].data_ptr() - args_by_name["in_ptr1"].data_ptr(), 4
        )
        self.assertEqual(args_by_name["shared_storage"].data_ptr() % 16, 4)
        self.assertEqual(args_by_name["in_ptr2"].data_ptr() % 16, 2)
        self.assertEqual(args_by_name["constant_epilogue"].data_ptr() % 16, 4)
        self.assertTrue(
            torch._C._is_alias_of(
                args_by_name["in_ptr2"], args_by_name["constant_epilogue"]
            )
        )
        self.assertIs(args_by_name["in_ptr2"], args_by_name["constant_input"])
        self.assertEqual(args_by_name["in_ptr0"].untyped_storage().nbytes(), 32)
        self.assertEqual(args_by_name["in_ptr1"].untyped_storage().nbytes(), 48)
        self.assertEqual(args_by_name["in_ptr2"].untyped_storage().nbytes(), 48)
        self.assertEqual(args_by_name["out_ptr0"].untyped_storage().nbytes(), 48)
        self.assertFalse(args_by_name["large_stride_epilogue"].is_contiguous())
        self.assertEqual(
            args_by_name["large_stride_epilogue"].untyped_storage().nbytes(), 16
        )
        self.assertIs(args_by_name["in_ptr0"], args_by_name["bias"])
        self.assertFalse(
            torch._C._is_alias_of(args_by_name["in_ptr0"], args_by_name["in_ptr1"])
        )
        self.assertFalse(
            torch._C._is_alias_of(args_by_name["out_ptr0"], args_by_name["in_ptr1"])
        )
        self.assertEqual(args_by_name["workspace"].shape, (4096,))
        self.assertEqual(args_by_name["workspace"].dtype, torch.int8)

    def test_kernel_without_workspace(self):
        kernel = self._make_benchmark_kernel(workspace_size=0)
        with V.set_graph_handler(self.graph):
            arguments = kernel.ordered_arguments()
            source = kernel.render()
        self.assertFalse(any(argument.kind == "workspace" for argument in arguments))
        self.assertIn("workspace=None", source)

    def test_precompile_input_metadata_uses_ordered_arguments(self):
        kernel = self._make_benchmark_kernel()
        with V.set_graph_handler(self.graph):
            shapes, strides, dtypes = _nvgemm_precompile_input_metadata(kernel)

        self.assertEqual(
            shapes,
            {"in_ptr0": [4, 4], "in_ptr1": [4, 4], "in_ptr2": [16]},
        )
        self.assertEqual(
            strides,
            {"in_ptr0": [4, 1], "in_ptr1": [1, 4], "in_ptr2": [1]},
        )
        self.assertEqual(
            dtypes,
            {"in_ptr0": "bfloat16", "in_ptr1": "bfloat16", "in_ptr2": "bfloat16"},
        )

    def test_benchmark_evt_fallback_preserves_stride(self):
        kernel = self._make_benchmark_kernel(is_evt_fallback=True)
        with V.set_graph_handler(self.graph):
            arguments = kernel.ordered_arguments()
            specs = _nvgemm_benchmark_tensor_specs(kernel)

        index = next(
            i
            for i, argument in enumerate(arguments)
            if argument.name == "large_stride_epilogue"
        )
        spec = specs[index]
        if spec is None:
            raise AssertionError("expected fallback epilogue tensor metadata")
        self.assertEqual(spec.stride, (1_000_000_000, 1))
        self.assertGreater(spec.storage_size, 4)


@instantiate_parametrized_tests
class TestNVUniversalGemmHeuristics(TestCase):
    """Unit tests for NVUniversalGemmHeuristics without requiring actual libraries."""

    @staticmethod
    def _make_nvfp4_benchmark_request(
        *, m=32, backends="NVGEMM", has_output_scale=False
    ):
        from torch._inductor.autotune_process import TensorMeta
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            GemmVariant,
            NVUniversalGemmBenchmarkRequest,
        )
        from torch.nn.functional import ScalingType  # type: ignore[attr-defined]

        def tensor_meta(dtype, sizes, strides):
            return TensorMeta(
                device=torch.device("cuda"),
                dtype=dtype,
                sizes=sizes,
                strides=strides,
                offset=0,
            )

        inputs = [
            tensor_meta(torch.float4_e2m1fn_x2, (m, 4096), (4096, 1)),
            tensor_meta(torch.float4_e2m1fn_x2, (4096, 4096), (4096, 1)),
        ]
        output = tensor_meta(torch.bfloat16, (m, 4096), (4096, 1))
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": backends,
                "autotune_cudagraph_benchmarking": True,
            }
        ):
            return NVUniversalGemmBenchmarkRequest(
                "kernel",
                inputs,
                output,
                MagicMock(),
                torch.float32,
                GemmVariant.SCALED_GEMM,
                scale_type_a=ScalingType.BlockWise1x16,
                scale_type_b=ScalingType.BlockWise1x16,
                has_output_scale=has_output_scale,
            )

    @parametrize("cc", (100, 103, 107))
    def test_compile_uses_device_capability(self, cc):
        from torch._inductor.codegen.nv_universal_gemm import (
            nv_universal_gemm_kernel as nvgemm,
        )

        kernel = MagicMock()
        with patch.object(nvgemm, "_create_gemm_arguments") as args:
            nvgemm._compile_nvgemm(
                "SCALED_GEMM", (), None, None, kernel_obj=kernel, cc=cc
            )

        kernel.compile.assert_called_once_with(args.return_value, target_sm=f"{cc}a")

    def test_atomic_reduction_fusion_hooks(self):
        from torch._inductor.codegen.cuda_combined_scheduling import (
            CUDACombinedScheduling,
        )

        scheduling = CUDACombinedScheduling.__new__(CUDACombinedScheduling)
        nvgemm = MagicMock()
        triton = MagicMock()
        scheduling._nv_universal_gemm_scheduling = nvgemm
        scheduling._triton_scheduling = triton
        node1, node2 = MagicMock(), MagicMock()

        nvgemm.has_conflicting_epilogue_reductions.return_value = True
        self.assertFalse(scheduling.can_fuse_reduction_pair(node1, node2))

        nvgemm.get_fusion_pair_priority.return_value = 1
        self.assertEqual(scheduling.get_fusion_pair_priority(node1, node2), 1)
        triton.get_fusion_pair_priority.assert_not_called()

        nvgemm.get_fusion_pair_priority.return_value = 2
        triton.get_fusion_pair_priority.return_value = 4
        self.assertEqual(scheduling.get_fusion_pair_priority(node1, node2), 6)

        nvgemm.has_nvgemm_bool_output.side_effect = (False, True)
        self.assertFalse(scheduling.can_fuse_horizontal(node1, node2))

    def test_conflicting_epilogue_reductions_need_a_common_producer(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
            NVUniversalGemmScheduling,
        )

        def snode(*names):
            reads = [SimpleNamespace(name=name) for name in names]
            return SimpleNamespace(read_writes=SimpleNamespace(reads=reads))

        buffers = {name: MagicMock(spec=ir.Buffer) for name in ("gemm", "other")}
        graph = MagicMock(try_get_buffer=buffers.get)
        scheduling = NVUniversalGemmScheduling.__new__(NVUniversalGemmScheduling)
        scheduling._has_nvgemm_choice = lambda buffer: buffer is buffers["gemm"]
        program = SimpleNamespace(has_unclaimed_reduction=True)
        scheduling._lower_epilogue = MagicMock(return_value=program)

        large = snode("input", "other", "gemm")
        with V.set_graph_handler(graph):
            for small, expected in (
                (snode("gemm"), True),
                (snode("other"), False),
                (snode("input"), False),
                (snode(), False),
            ):
                for nodes in ((small, large), (large, small)):
                    conflict = scheduling.has_conflicting_epilogue_reductions(*nodes)
                    self.assertEqual(conflict, expected)
            without_gemm = snode("input", "other")
            conflict = scheduling.has_conflicting_epilogue_reductions(
                snode("gemm"), without_gemm
            )
            self.assertFalse(conflict)
            program.has_unclaimed_reduction = False
            conflict = scheduling.has_conflicting_epilogue_reductions(
                snode("gemm"), large
            )
            self.assertFalse(conflict)

    def test_supports_reduction_epilogue_checks_each_choice(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            GemmVariant,
            NVUniversalGemmCaller,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
            NVUniversalGemmScheduling,
        )
        from torch._inductor.ir import ReductionEpilogue

        def choice(tile_shape, swap_ab=False, supports_epilogue_fusion=True):
            caller = NVUniversalGemmCaller.__new__(NVUniversalGemmCaller)
            caller.name = "nvgemm"
            caller.variant = GemmVariant.GEMM
            caller.swap_ab = swap_ab
            caller.supports_epilogue_fusion = supports_epilogue_fusion
            caller.kernel = MagicMock()
            caller.kernel.metadata.design.tile_shape = tile_shape
            caller.kernel.metadata.design.use_2cta_mma = False
            return caller

        def epilogue():
            return ReductionEpilogue.__new__(ReductionEpilogue)

        with mock.patch.object(
            NVUniversalGemmScheduling,
            "reduction_epilogue_min_tile_shape",
            return_value=(0, 64),
        ) as min_tile_shape:
            # Groups of 64 along N, or along M for swap_ab choices.
            reduction = epilogue()
            self.assertEqual(
                [
                    c.supports_reduction_epilogue(reduction)
                    for c in (
                        choice((128, 128)),
                        choice((128, 32)),
                        choice((64, 128), swap_ab=True),
                        choice((32, 128), swap_ab=True),
                        choice((128, 128), supports_epilogue_fusion=False),
                    )
                ],
                [True, False, True, False, False],
            )
            min_tile_shape.assert_called_once()

            # No choice can host a reduction epilogue NVGEMM can't fuse.
            min_tile_shape.return_value = None
            self.assertFalse(choice((128, 128)).supports_reduction_epilogue(epilogue()))

    def test_grouped_reduction_affine_index_rejects_offset(self):
        from torch._inductor.codegen.nv_universal_gemm.epilogue_lowering import (
            _matches_affine_index,
        )

        i, j, r = sympy.symbols("i j r", integer=True)
        strides = (32, 4, 1)

        def known_equals(left, right):
            return sympy.simplify(left - right) == 0

        self.assertTrue(
            _matches_affine_index(32 * i + 4 * j + r, (i, j, r), strides, known_equals)
        )
        self.assertFalse(
            _matches_affine_index(
                32 * i + 4 * j + r + 1, (i, j, r), strides, known_equals
            )
        )
        self.assertTrue(
            _matches_affine_index(32 * i + 4 * j + r, (), strides, known_equals)
        )
        self.assertFalse(
            _matches_affine_index(32 * i + 4 * j + r + 1, (), strides, known_equals)
        )

    def test_reduction_source_rejects_different_load_indices(self):
        from torch._inductor.kernel.loop_ir_cutedsl_codegen import LoopIRCuteDSLCodegen
        from torch._inductor.kernel.loop_ir_epilogue_lowering import (
            GemmEpilogueIRExpression as Expr,
        )

        index = sympy.Symbol("index", integer=True)
        source = Expr(
            "mul",
            (
                Expr("load", ("gemm", index, None)),
                Expr("load", ("gemm", index + 1, None)),
            ),
        )
        with self.assertRaisesRegex(NotImplementedError, "one logical element"):
            LoopIRCuteDSLCodegen.source_from_expression("gemm", source, "source")

    def test_epilogue_rejects_remapped_same_shape_load(self):
        from torch._inductor.kernel.loop_ir_cutedsl_codegen import LoopIRCuteDSLCodegen
        from torch._inductor.kernel.loop_ir_epilogue_lowering import (
            GemmEpilogueIRAnalysis,
            GemmEpilogueIRExpression as Expr,
            GemmEpilogueIRStore,
        )

        i, j = sympy.symbols("i j", integer=True)
        buffers = {name: MagicMock() for name in ("gemm", "other", "out")}
        for buffer in buffers.values():
            buffer.get_size.return_value = (4, 4)
            buffer.get_stride.return_value = (4, 1)
            buffer.get_layout.return_value.offset = 0
        graph = MagicMock(graph_inputs={})
        graph.get_buffer.side_effect = buffers.get
        graph.sizevars.statically_known_equals.side_effect = lambda a, b: a == b
        analysis = GemmEpilogueIRAnalysis(
            {
                "out": GemmEpilogueIRStore(
                    4 * i + j,
                    Expr("load", ("other", i + 4 * j, None)),
                )
            },
            index_vars={"out": (i, j)},
        )

        with (
            V.set_graph_handler(graph),
            self.assertRaisesRegex(NotImplementedError, "remapped tensor loads"),
        ):
            LoopIRCuteDSLCodegen("gemm", OrderedSet())._validate_load_indices(
                analysis, "out"
            )

    def test_output_scale_rejects_value_changing_cast(self):
        from torch._inductor.kernel.loop_ir_cutedsl_codegen import LoopIRCuteDSLCodegen
        from torch._inductor.kernel.loop_ir_epilogue_lowering import (
            GemmEpilogueIRExpression as Expr,
        )

        scale = MagicMock()
        scale.get_dtype.return_value = torch.float32
        scale.get_size.return_value = (1,)
        graph = MagicMock(
            name_to_buffer={},
            graph_inputs={"scale": scale},
        )
        graph.sizevars.statically_known_equals.side_effect = lambda left, right: (
            left == right
        )
        codegen = LoopIRCuteDSLCodegen("gemm", OrderedSet(("gemm",)))
        accumulator = Expr("load", ("gemm", 0, None))
        scale_load = Expr("load", ("scale", 0, None))
        with V.set_graph_handler(graph):
            self.assertEqual(
                codegen._output_scale_name(Expr("mul", (accumulator, scale_load))),
                "scale",
            )
            self.assertEqual(
                codegen._output_scale_name(
                    Expr(
                        "mul",
                        (accumulator, Expr("to_dtype", (scale_load, torch.float32))),
                    )
                ),
                "scale",
            )
            self.assertIsNone(
                codegen._output_scale_name(
                    Expr(
                        "mul",
                        (accumulator, Expr("to_dtype", (scale_load, torch.int32))),
                    )
                )
            )

    def test_grouped_reduction_conversion_contract(self):
        from torch._inductor.kernel.loop_ir_epilogue_lowering import (
            GemmEpilogueIRExpression as Expr,
            GemmEpilogueIRStore,
            grouped_reduction_pattern_ir,
        )

        load = Expr("load", ("gemm", 0, None))

        def classify(value):
            square = Expr("mul", (value, value))
            reduction = Expr("reduction", (torch.float32, torch.float32, "sum", square))
            return grouped_reduction_pattern_ir(
                GemmEpilogueIRStore(0, reduction), "gemm", 4, torch.bfloat16
            )

        fp32 = Expr("to_dtype", (load, torch.float32))
        result = classify(fp32)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "sum")
        self.assertEqual(result[1].op, "mul")
        fp16_then_fp32 = Expr(
            "to_dtype", (Expr("to_dtype", (load, torch.float16)), torch.float32)
        )
        self.assertIsNone(classify(fp16_then_fp32))
        bitcast = Expr("to_dtype_bitcast", (load, torch.bfloat16, torch.bfloat16))
        self.assertIsNone(classify(Expr("to_dtype", (bitcast, torch.float32))))

    @parametrize(
        "is_scaled_gemm,dtype,scale_block,m,expected",
        (
            (True, torch.float4_e2m1fn_x2, "BlockWise1x16", 32, 16),
            (True, torch.bfloat16, "BlockWise1x16", 32, 7),
            (True, torch.float4_e2m1fn_x2, "BlockWise1x16", 64, 16),
            (True, torch.float4_e2m1fn_x2, "BlockWise1x16", 256, 16),
            (True, torch.float4_e2m1fn_x2, "BlockWise1x16", 257, 7),
            (False, torch.float4_e2m1fn_x2, "BlockWise1x16", 32, 7),
            (True, torch.float4_e2m1fn_x2, "BlockWise1x32", 32, 7),
        ),
    )
    def test_decode_m_nvfp4_cudagraph_unroll_is_scoped(
        self, is_scaled_gemm, dtype, scale_block, m, expected
    ):
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            nvgemm_cudagraph_unroll,
        )
        from torch.nn.functional import ScalingType  # type: ignore[attr-defined]

        scale_type = getattr(ScalingType, scale_block)
        with config.patch(
            {
                "max_autotune_gemm_backends": "NVGEMM",
                "autotune_cudagraph_benchmarking_iters": 7,
            }
        ):
            self.assertEqual(
                nvgemm_cudagraph_unroll(
                    is_scaled_gemm,
                    dtype,
                    dtype,
                    (m, 4096),
                    scale_type,
                    scale_type,
                ),
                expected,
            )

    def test_mixed_backend_nvfp4_cudagraph_unroll_uses_global_policy(self):
        """Mixed backends use one replay count so their timings stay comparable."""
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            nvgemm_cudagraph_unroll,
        )
        from torch.nn.functional import ScalingType  # type: ignore[attr-defined]

        with config.patch(
            {
                "max_autotune_gemm_backends": "ATEN,NVGEMM",
                "autotune_cudagraph_benchmarking_iters": 7,
            }
        ):
            nvgemm_unroll = nvgemm_cudagraph_unroll(
                True,
                torch.float4_e2m1fn_x2,
                torch.float4_e2m1fn_x2,
                (32, 4096),
                ScalingType.BlockWise1x16,
                ScalingType.BlockWise1x16,
            )

        self.assertEqual(nvgemm_unroll, 7)

    @parametrize(
        "shape,expected",
        (
            ((1, 65536), True),
            ((32, 32768), True),
            ((64, 4096), True),
            ((256, 65536), True),
            ((257, 4096), False),
        ),
    )
    def test_decode_nvfp4_cold_cache_is_scoped(self, shape, expected):
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            nvgemm_cold_cache_shape,
        )

        self.assertEqual(nvgemm_cold_cache_shape(shape), expected)

    @parametrize(
        "general_limit,expected_general,expected_nvfp4",
        ((7, 7, 3), (2, 2, 2), (None, 20, 20)),
    )
    def test_nvfp4_profiling_cap_composes_with_general_cap(
        self, general_limit, expected_general, expected_nvfp4
    ):
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            nvgemm_max_configs,
        )

        with config.patch(nvgemm_max_profiling_configs=general_limit):
            self.assertEqual(nvgemm_max_configs(False, 20), expected_general)
            self.assertEqual(nvgemm_max_configs(True, 20), expected_nvfp4)

    @parametrize(
        "force_swap,m,n,dtype,expected",
        (
            (False, 32, 1024, torch.float4_e2m1fn_x2, True),
            (False, 256, 1024, torch.float4_e2m1fn_x2, True),
            (False, 257, 1024, torch.float4_e2m1fn_x2, False),
            (False, 32, 512, torch.float4_e2m1fn_x2, False),
            (False, 32, 1024, torch.bfloat16, False),
            (True, 512, 512, torch.bfloat16, True),
        ),
    )
    def test_nvfp4_swap_ab_is_automatic_for_decode_shapes(
        self, force_swap, m, n, dtype, expected
    ):
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            use_swap_ab_for_scaled_gemm,
        )
        from torch.nn.functional import ScalingType  # type: ignore[attr-defined]

        with config.patch(nvgemm_swap_ab=force_swap):
            self.assertEqual(
                use_swap_ab_for_scaled_gemm(
                    dtype,
                    dtype,
                    ScalingType.BlockWise1x16,
                    ScalingType.BlockWise1x16,
                    m,
                    n,
                ),
                expected,
            )

    @parametrize(
        "policy,m,n,k,expected",
        (
            ("auto", 32, 2688, 3712, True),
            ("auto", 64, 5120, 2048, True),
            ("auto", 64, 10304, 2688, False),
            ("auto", 64, 2688, 3712, False),
            ("auto", 64, 4096, 4096, True),
            ("auto", 128, 2688, 3712, True),
            ("auto", 256, 4096, 4096, True),
            ("auto", 257, 4096, 4096, False),
            ("auto", 32, 512, 4096, False),
            ("auto", 32, 4096, 512, False),
            ("auto", 32, 4096, 65536, True),
            ("auto", 32, 4096, 65538, False),
            ("1", 64, 2688, 3712, True),
            ("0", 32, 4096, 4096, False),
        ),
    )
    def test_nvfp4_pdl_shape_policy(self, policy, m, n, k, expected):
        from torch._inductor.heuristics.template.nv_universal_gemm import use_nvfp4_pdl

        with config.patch(nvgemm_pdl=policy):
            self.assertEqual(use_nvfp4_pdl(m, n, k // 2), expected)

    @parametrize(
        "use_pdl,sf_vec_size,logical_m,logical_k,expected",
        (
            (True, 16, 32, 4096, True),
            (True, 16, 32, 5120, False),
            (True, 16, 64, 5120, True),
            (True, 16, 64, 6144, False),
            (True, 16, 65, 5120, False),
            (True, 32, 32, 4096, False),
            (False, 16, 32, 4096, False),
        ),
    )
    def test_late_pdl_wait_is_scoped_to_small_k_nvfp4_decode(
        self, use_pdl, sf_vec_size, logical_m, logical_k, expected
    ):
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            use_nvfp4_late_pdl_wait,
        )

        self.assertEqual(
            use_nvfp4_late_pdl_wait(
                use_pdl=use_pdl,
                sf_vec_size=sf_vec_size,
                logical_m=logical_m,
                logical_k=logical_k,
            ),
            expected,
        )

    def test_nvfp4_pdl_policy_reaches_scaled_choice_generation(self):
        from torch._inductor.codegen.nv_universal_gemm import (
            kernel_cache,
            nv_universal_gemm,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            GemmVariant,
        )
        from torch.nn.functional import ScalingType  # type: ignore[attr-defined]

        input_nodes = [MagicMock() for _ in range(4)]
        for node in input_nodes:
            node.get_dtype.return_value = torch.float4_e2m1fn_x2
        layout = SimpleNamespace(size=(64, 10304), dtype=torch.bfloat16)

        def generated_pdl_for(
            mnk,
            *,
            swap_ab=False,
            input_dtype=torch.float4_e2m1fn_x2,
            scale_type=ScalingType.BlockWise1x16,
        ):
            mm_inputs = MagicMock()
            mm_inputs._mat1_idx = 0
            mm_inputs._mat2_idx = 1
            mm_inputs.dtype.return_value = input_dtype
            mm_inputs.mnk_hinted.return_value = mnk
            with (
                config.patch(nvgemm_pdl="auto"),
                mock.patch("torch._inductor.utils._ensure_fp4_dtype_registered"),
                mock.patch.object(
                    nv_universal_gemm,
                    "_create_dummy_tensor_from_layout",
                    return_value=MagicMock(),
                ),
                mock.patch.object(
                    nv_universal_gemm,
                    "_create_gemm_arguments",
                    return_value=MagicMock(),
                ),
                mock.patch.object(
                    nv_universal_gemm,
                    "_get_scaled_gemm_modes",
                    return_value=(MagicMock(),) * 4,
                ),
                mock.patch.object(nv_universal_gemm, "get_cuda_arch", return_value=100),
                mock.patch.object(
                    kernel_cache,
                    "partition_compatible_kernels",
                    return_value=([], []),
                ) as partition,
            ):
                nv_universal_gemm._add_nv_gemm_choices_impl(
                    [],
                    layout,
                    input_nodes,
                    GemmVariant.SCALED_GEMM,
                    torch.float32,
                    mm_inputs=mm_inputs,
                    scale_type_a=scale_type,
                    scale_type_b=scale_type,
                    swap_ab=swap_ab,
                )
            return partition.call_args.kwargs["scaled_use_pdl"]

        # mnk_hinted() exposes packed FP4 K. The centralized policy converts it
        # while preserving the original output dimensions for both orientations.
        self.assertFalse(generated_pdl_for((64, 10304, 1344)))
        self.assertFalse(generated_pdl_for((10304, 64, 1344), swap_ab=True))
        self.assertTrue(generated_pdl_for((64, 5120, 1024)))
        self.assertTrue(generated_pdl_for((64, 6144, 2048)))
        self.assertFalse(
            generated_pdl_for((64, 5120, 1024), scale_type=ScalingType.BlockWise1x32)
        )
        self.assertFalse(
            generated_pdl_for((64, 5120, 2048), input_dtype=torch.float8_e4m3fn)
        )

    def test_nvgemm_benchmark_policy_is_snapshotted_and_cached(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )

        request = self._make_nvfp4_benchmark_request()

        self.assertTrue(request.config_cudagraph_benchmarking)
        self.assertEqual(request.cudagraph_unroll, 16)
        self.assertTrue(request.cold_cache_benchmarking)
        self.assertEqual(request.cudagraph_cold_cache_input_indices, (1, 3))

        caller = object.__new__(NVUniversalGemmCaller)
        caller.bmreq = request
        caller._benchmark_with_cudagraphs = False
        with patch.object(NVUniversalGemmCaller, "kernel_hash_key", return_value="k"):
            self.assertEqual(
                caller.hash_key(), "k_cudagraph=auto_unroll=16_cold_cache=1"
            )
            caller._benchmark_with_cudagraphs = True
            self.assertEqual(
                caller.hash_key(), "k_cudagraph=required_unroll=16_cold_cache=1"
            )
            caller._benchmark_with_cudagraphs = False
            request.config_cudagraph_benchmarking = False
            self.assertEqual(caller.hash_key(), "k_cudagraph=off_unroll=1_cold_cache=0")

        mixed_request = self._make_nvfp4_benchmark_request(backends="ATEN,NVGEMM")

        self.assertEqual(mixed_request.cudagraph_unroll, 1)
        self.assertFalse(mixed_request.cold_cache_benchmarking)

        for m, unroll, cold_cache in ((32, 16, True), (257, 1, False)):
            request = self._make_nvfp4_benchmark_request(
                m=m,
                backends="ATEN,NVGEMM",
                has_output_scale=True,
            )
            self.assertEqual(request.cudagraph_unroll, unroll)
            self.assertEqual(request.cold_cache_benchmarking, cold_cache)
            self.assertEqual(
                request.cudagraph_cold_cache_input_indices,
                (1, 3) if cold_cache else (),
            )

    @parametrize(
        "variant,source,input_count",
        (
            (GemmVariant.GEMM, "args", 2),
            (GemmVariant.GROUPED_GEMM, "args", 3),
            (GemmVariant.SCALED_GEMM, "scaled", 4),
        ),
    )
    def test_gemm_candidate_discovery_source(self, variant, source, input_count):
        from torch._inductor.codegen.nv_universal_gemm import (
            kernel_cache,
            nv_universal_gemm as nvgemm,
        )

        args = object()
        with (
            patch("torch._inductor.utils._ensure_fp4_dtype_registered"),
            patch.object(
                nvgemm, "_create_dummy_tensor_from_layout", return_value=torch.empty(1)
            ),
            patch.object(nvgemm, "_create_gemm_arguments", return_value=args),
            patch.object(nvgemm, "_get_scaled_gemm_modes", return_value=(None,) * 4),
            patch.object(nvgemm, "get_cuda_arch", return_value=100),
            patch.object(
                kernel_cache, "partition_compatible_kernels", return_value=([], [])
            ) as query,
        ):
            nvgemm._add_nv_gemm_choices_impl(
                [],
                SimpleNamespace(size=(32, 128)),
                [MagicMock() for _ in range(input_count)],
                variant,
                torch.float32,
            )
        query.assert_called_once()
        self.assertIs(query.call_args.args[0], args)
        self.assertEqual(query.call_args.kwargs["candidate_source"], source)

    def test_grouped_gemm_candidates_sample_tile_shapes(self):
        from torch._inductor.codegen.nv_universal_gemm import (
            nv_universal_gemm as nvgemm,
        )

        def kernel(tile_shape, cluster_shape, use_2cta_mma):
            return SimpleNamespace(
                metadata=SimpleNamespace(
                    design=SimpleNamespace(
                        tile_shape=tile_shape,
                        cluster_shape=cluster_shape,
                        use_2cta_mma=use_2cta_mma,
                    )
                ),
                get_workspace_size=lambda _args: SimpleNamespace(size_bytes=0),
            )

        tile_shapes = ((128, 128, 64), (256, 128, 64), (256, 256, 64))
        cluster_shapes = (
            (2, 1, 1),
            (2, 2, 1),
            (2, 4, 1),
            (4, 1, 1),
            (4, 2, 1),
            (4, 4, 1),
        )
        kernels = [
            kernel(tile_shape, cluster_shape, True)
            for tile_shape in tile_shapes
            for cluster_shape in cluster_shapes
        ]
        kernels.extend(
            kernel(tile_shape, (1, 1, 1), False)
            for tile_shape in ((64, 128, 64), (128, 128, 64))
        )

        selected = nvgemm._select_grouped_gemm_kernels(kernels, 10)

        self.assertEqual(nvgemm._select_grouped_gemm_kernels(kernels, 0), [])
        self.assertEqual(len(selected), 10)
        self.assertEqual(
            sum(kernel.metadata.design.use_2cta_mma for kernel in selected), 8
        )
        self.assertEqual(
            {
                kernel.metadata.design.tile_shape
                for kernel in selected
                if kernel.metadata.design.use_2cta_mma
            },
            set(tile_shapes),
        )
        for tile_shape in tile_shapes:
            selected_clusters = {
                kernel.metadata.design.cluster_shape
                for kernel in selected
                if kernel.metadata.design.tile_shape == tile_shape
            }
            self.assertIn((2, 1, 1), selected_clusters)
            self.assertIn((4, 1, 1), selected_clusters)

        choices = []
        input_nodes = [MagicMock() for _ in range(3)]
        for node in input_nodes:
            node.get_layout.return_value = MagicMock()
            node.get_dtype.return_value = torch.bfloat16
        with (
            patch("torch._inductor.utils._ensure_fp4_dtype_registered"),
            patch.object(
                nvgemm,
                "_create_dummy_tensor_from_layout",
                return_value=torch.empty(1),
            ),
            patch.object(nvgemm, "_create_gemm_arguments", return_value=object()),
            patch.object(nvgemm, "get_cuda_arch", return_value=100),
            patch.object(nvgemm, "nvgemm_max_configs", return_value=10),
            patch.object(
                nvgemm,
                "prefer_pdl_kernels",
                side_effect=lambda non_efc, efc, _use_pdl: (non_efc, efc),
            ),
            patch.object(
                nvgemm,
                "NVUniversalGemmCaller",
                side_effect=lambda **kwargs: SimpleNamespace(kernel=kwargs["kernel"]),
            ),
            patch(
                "torch._inductor.codegen.nv_universal_gemm.kernel_cache.partition_compatible_kernels",
                return_value=(kernels, []),
            ),
        ):
            nvgemm._add_nv_gemm_choices_impl(
                choices,
                SimpleNamespace(size=(32, 8)),
                input_nodes,
                nvgemm.GemmVariant.GROUPED_GEMM,
                torch.float32,
            )

        self.assertEqual(
            [id(choice.kernel) for choice in choices],
            [id(selected_kernel) for selected_kernel in selected],
        )

    def test_grouped_benchmark_generates_valid_offsets(self):
        from torch._inductor.autotune_process import TensorMeta
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmBenchmarkRequest,
        )
        from torch._inductor.kernel.mm_grouped import (
            _create_balanced_grouped_mm_offsets,
        )

        def tensor_meta(dtype, sizes, strides):
            return TensorMeta(
                device=torch.device("cpu"),
                dtype=dtype,
                sizes=sizes,
                strides=strides,
                offset=0,
            )

        request = NVUniversalGemmBenchmarkRequest(
            "kernel",
            [
                tensor_meta(torch.bfloat16, (32, 16), (16, 1)),
                tensor_meta(torch.bfloat16, (4, 16, 8), (128, 1, 16)),
                tensor_meta(torch.int32, (4,), (1,)),
            ],
            tensor_meta(torch.bfloat16, (32, 8), (8, 1)),
            MagicMock(),
            torch.float32,
            GemmVariant.GROUPED_GEMM,
        )
        a = torch.randn(32, 16, dtype=torch.bfloat16)
        b = torch.randn(4, 16, 8, dtype=torch.bfloat16)
        offsets = torch.tensor([0, 8, 24, 32], dtype=torch.int32)
        out = torch.empty(32, 8, dtype=torch.bfloat16)
        device_interface = MagicMock()
        request._benchmark_on_current_device = MagicMock(return_value=1.25)

        with patch(
            "torch._dynamo.device_interface.get_interface_for_device",
            return_value=device_interface,
        ):
            self.assertEqual(request.benchmark(a, b, offsets, out=out), 1.25)
            passed_inputs, passed_out = (
                request._benchmark_on_current_device.call_args.args
            )
            self.assertIsNot(passed_inputs[0], a)
            self.assertIsNot(passed_inputs[1], b)
            self.assertIsNot(passed_inputs[2], offsets)
            self.assertEqual(
                passed_inputs[2], torch.tensor([8, 16, 24, 32], dtype=torch.int32)
            )
            self.assertIs(passed_out, out)

            request.input_tensor_meta = [
                tensor_meta(torch.bfloat16, (13, 16), (16, 1)),
                tensor_meta(torch.bfloat16, (20, 16, 8), (128, 1, 16)),
                tensor_meta(torch.int32, (20,), (1,)),
            ]
            request.output_tensor_meta = tensor_meta(torch.bfloat16, (13, 8), (8, 1))
            request._benchmark_on_current_device.reset_mock()
            self.assertEqual(request.benchmark(), 1.25)
            generated_inputs, _ = request._benchmark_on_current_device.call_args.args
            generated_offsets = generated_inputs[2]
            self.assertEqual(generated_offsets, generated_offsets.cummax(0).values)
            self.assertEqual(
                generated_offsets[:-1] % 8, torch.zeros(19, dtype=torch.int32)
            )
            self.assertEqual(generated_offsets[-1], 13)

        large_total = 2**24 + 3
        large_offsets = _create_balanced_grouped_mm_offsets(
            large_total, 3, 8, torch.int32, torch.device("cpu")
        )
        self.assertEqual(large_offsets[-1], large_total)
        self.assertEqual(large_offsets, large_offsets.cummax(0).values)
        self.assertEqual(
            _create_balanced_grouped_mm_offsets(
                31, 4, 8, torch.int32, torch.device("cpu")
            ),
            torch.tensor([8, 16, 24, 31], dtype=torch.int32),
        )

    def test_worker_precompile_preserves_logical_m_for_swap_ab(self):
        from torch._inductor.autotune_process import TensorMeta
        from torch._inductor.codegen.nv_universal_gemm import nv_universal_gemm_kernel
        from torch._inductor.runtime import compile_tasks
        from torch.nn.functional import (  # type: ignore[attr-defined]
            ScalingType,
            SwizzleType,
        )

        def tensor_meta(dtype, sizes, strides):
            return TensorMeta(
                device=torch.device("cuda"),
                dtype=dtype,
                sizes=sizes,
                strides=strides,
                offset=0,
            )

        inputs = [
            tensor_meta(torch.float4_e2m1fn_x2, (128, 2048), (2048, 1)),
            tensor_meta(torch.float4_e2m1fn_x2, (2048, 32), (1, 2048)),
            tensor_meta(torch.float8_e4m3fn, (32768,), (1,)),
            tensor_meta(torch.float8_e4m3fn, (8192,), (1,)),
        ]
        output = tensor_meta(torch.bfloat16, (128, 32), (32, 1))
        artifact = MagicMock()

        with (
            patch("torch._inductor.utils._ensure_fp4_dtype_registered"),
            patch.object(
                compile_tasks,
                "_apply_subprocess_env_and_clear_caches",
            ),
            patch.object(
                nv_universal_gemm_kernel,
                "_patch_max_active_clusters",
                return_value=[],
            ),
            patch.object(nv_universal_gemm_kernel, "_restore_max_active_clusters"),
            patch.object(
                nv_universal_gemm_kernel,
                "_get_scaled_gemm_modes",
                return_value=(MagicMock(),) * 4,
            ),
            patch.object(
                nv_universal_gemm_kernel,
                "_compile_nvgemm",
                return_value=(artifact, MagicMock(), MagicMock(), False),
            ) as compile_nvgemm,
            patch.object(
                nv_universal_gemm_kernel,
                "_create_gemm_cache_key",
                return_value=("cache",),
            ) as create_cache_key,
        ):
            nv_universal_gemm_kernel._worker_nvgemm_autotuning_precompile(
                "kernel",
                "SCALED_GEMM",
                torch.float32,
                inputs,
                output,
                {},
                SimpleNamespace(device_capability=(10, 0), max_active_clusters=1),
                scale_type_a=ScalingType.BlockWise1x16,
                scale_type_b=ScalingType.BlockWise1x16,
                swizzle_type_a=SwizzleType.SWIZZLE_32_4_4,
                swizzle_type_b=SwizzleType.SWIZZLE_32_4_4,
                swap_ab=True,
            )

        call = compile_nvgemm.call_args
        self.assertEqual(call.args[2].shape, (32, 128))
        self.assertEqual(call.kwargs["args_kwargs"]["logical_m"], 128)
        self.assertEqual(create_cache_key.call_args.kwargs["logical_m"], 128)

    def test_nvgemm_cache_key_includes_logical_m(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _create_gemm_cache_key,
        )

        inputs = (torch.empty(2, 2), torch.empty(2, 2))
        out = torch.empty_strided((32, 128), (1, 32))
        key_m32 = _create_gemm_cache_key(inputs, out, logical_m=32)
        key_m128 = _create_gemm_cache_key(inputs, out, logical_m=128)
        self.assertNotEqual(key_m32, key_m128)

    @unittest.skipIf(torch.cuda.device_count() < 2, "requires two CUDA devices")
    def test_nvgemm_benchmark_uses_tensor_device(self):
        from torch._inductor.autotune_process import TensorMeta
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            GemmVariant,
            NVUniversalGemmBenchmarkRequest,
        )

        input_meta = TensorMeta(
            device=torch.device("cuda:1"),
            dtype=torch.float4_e2m1fn_x2,
            sizes=(32, 4096),
            strides=(4096, 1),
            offset=0,
        )
        output_meta = TensorMeta(
            device=torch.device("cuda:1"),
            dtype=torch.bfloat16,
            sizes=(32, 4096),
            strides=(4096, 1),
            offset=0,
        )
        with config.patch(max_autotune_gemm_backends="NVGEMM"):
            request = NVUniversalGemmBenchmarkRequest(
                "kernel",
                [input_meta],
                output_meta,
                MagicMock(),
                torch.float32,
                GemmVariant.SCALED_GEMM,
            )
        observed_devices = []

        def make_run_fn(*args, **kwargs):
            observed_devices.append(torch.cuda.current_device())
            return lambda: None

        request.make_run_fn = MagicMock(side_effect=make_run_fn)
        request.benchmark_run_fn = MagicMock(return_value=1.25)
        request.cleanup_run_fn = MagicMock()

        original_device = torch.cuda.current_device()
        try:
            torch.cuda.set_device(0)
            self.assertEqual(request.benchmark(), 1.25)
            self.assertEqual(observed_devices, [1])
            self.assertEqual(torch.cuda.current_device(), 0)
        finally:
            torch.cuda.set_device(original_device)

    @parametrize("autotune", (False, True))
    def test_flex_gemm_nvgemm_autotune_config(self, autotune):
        from torch._inductor.kernel.flex_gemm import lowering

        graph_module = MagicMock()
        subgraph = MagicMock(graph_module=graph_module)

        def observe_config(_graph_module, _args):
            return {
                "max_autotune": config.max_autotune,
                "backends": config.max_autotune_gemm_backends,
                "max_configs": config.nvgemm_max_profiling_configs,
                "supplements": config.nvgemm_supplement_configs,
                "swap_ab": config.nvgemm_swap_ab,
            }

        outer_config = {
            "nvgemm_max_profiling_configs": 3,
            "nvgemm_supplement_configs": False,
            "nvgemm_swap_ab": False,
        }
        with (
            config.patch(outer_config),
            mock.patch.object(lowering, "decompose_nvgemm_additive_gemm"),
            mock.patch.object(
                lowering, "process_subgraph_nodes", side_effect=observe_config
            ),
        ):
            observed = lowering.flex_gemm_lowering.__wrapped__(
                None,
                subgraph,
                (),
                {},
                {"backend": "NVGEMM", "autotune": autotune},
            )
            self.assertEqual(observed["max_autotune"], True)
            self.assertEqual(observed["backends"], "NVGEMM")
            # Without autotune, NVGEMM keeps only its top heuristic config.
            self.assertEqual(observed["max_configs"], None if autotune else 1)
            self.assertEqual(observed["supplements"], autotune)
            self.assertEqual(observed["swap_ab"], autotune)
            self.assertEqual(config.nvgemm_max_profiling_configs, 3)
            self.assertEqual(config.nvgemm_supplement_configs, False)
            self.assertEqual(config.nvgemm_swap_ab, False)

    def test_dense_reduction_capabilities(self):
        import dataclasses

        from torch._inductor.codegen.nv_universal_gemm.epilogue_capabilities import (
            DENSE_GEMM_REDUCTION_CAPABILITIES,
        )
        from torch._inductor.kernel.gemm_epilogue import GemmReductionPlan

        capabilities = DENSE_GEMM_REDUCTION_CAPABILITIES
        self.assertTrue(capabilities.supports("max"))
        self.assertFalse(capabilities.supports("unsupported"))

        from torch._inductor.codegen.nv_universal_gemm import GemmVariant

        plan = GemmReductionPlan(
            reduction_output=None,
            group=4,
            axis=1,
            reduction_type="sum",
            source_fn="def source(value):\n    return value",
            primary_output="out",
        )
        self.assertTrue(GemmVariant.GEMM.supports_reduction(plan))
        non_power_of_two = dataclasses.replace(plan, group=3)
        self.assertFalse(GemmVariant.GEMM.supports_reduction(non_power_of_two))
        self.assertFalse(GemmVariant.SCALED_GEMM.supports_reduction(non_power_of_two))
        wide_consumer = dataclasses.replace(
            plan,
            group=64,
            feeds_main=True,
            feed_output="feed",
            consumer_fn="generated_consumer",
        )
        self.assertFalse(GemmVariant.GEMM.supports_reduction(wide_consumer))
        self.assertFalse(GemmVariant.SCALED_GEMM.supports_reduction(wide_consumer))
        unsupported = dataclasses.replace(plan, reduction_type="unsupported")
        self.assertFalse(GemmVariant.GEMM.supports_reduction(unsupported))
        self.assertTrue(GemmVariant.SCALED_GEMM.supports_reduction(plan))
        generated_source = dataclasses.replace(
            plan, source_fn="def source(value):\n    return value * value"
        )
        self.assertTrue(GemmVariant.GEMM.supports_reduction(generated_source))
        self.assertTrue(GemmVariant.SCALED_GEMM.supports_reduction(generated_source))
        secondary = dataclasses.replace(plan, secondary_feed_output="secondary")
        self.assertFalse(GemmVariant.GEMM.supports_reduction(secondary))
        self.assertFalse(GemmVariant.SCALED_GEMM.supports_reduction(secondary))
        custom_secondary = dataclasses.replace(
            secondary, secondary_consumer_fn="generated_consumer"
        )
        self.assertTrue(GemmVariant.GEMM.supports_reduction(custom_secondary))
        self.assertTrue(
            GemmVariant.GEMM.supports_reduction(
                dataclasses.replace(custom_secondary, feeds_main=True)
            )
        )
        self.assertFalse(GemmVariant.SCALED_GEMM.supports_reduction(custom_secondary))
        normalized_secondary = dataclasses.replace(
            secondary,
            axis=0,
            feeds_main=True,
            secondary_consumer_fn="generated_consumer",
        )
        self.assertTrue(GemmVariant.GEMM.supports_reduction(normalized_secondary))
        self.assertTrue(
            GemmVariant.GEMM.supports_reduction(
                dataclasses.replace(normalized_secondary, axis=1)
            )
        )
        self.assertFalse(GemmVariant.SCALED_GEMM.supports_reduction(unsupported))
        self.assertFalse(GemmVariant.GROUPED_GEMM.supports_reduction(plan))

    def test_grouped_reduction_ir_preserves_primitive_and_source(self):
        from torch._inductor.kernel.loop_ir_epilogue_lowering import (
            GemmEpilogueIRExpression as Expr,
            GemmEpilogueIRStore,
            grouped_reduction_pattern_ir,
        )

        load = Expr("load", ("gemm", 0, None))
        reduction = Expr("reduction", (torch.float32, torch.float32, "sum", load))
        pattern = grouped_reduction_pattern_ir(
            GemmEpilogueIRStore(0, reduction), "gemm", 4, torch.float32
        )
        self.assertIsNotNone(pattern)
        reduction_type, source = pattern
        self.assertEqual(reduction_type, "sum")
        self.assertIs(source, load)

    def test_loop_ir_epilogue_region_preserves_multiple_reductions(self):
        import sympy

        from torch._inductor.kernel.loop_ir_epilogue_lowering import (
            _GemmEpilogueIRHandler,
            GemmEpilogueIRAnalysis,
        )
        from torch._inductor.virtualized import V

        index = sympy.Symbol("i", integer=True, nonnegative=True)
        handler = _GemmEpilogueIRHandler()
        with V.set_ops_handler(handler):
            value = V.ops.load("gemm", index)
            reductions = [
                V.ops.reduction(torch.float32, torch.float32, kind, value)
                for kind in ("sum", "max", "prod")
            ]
            V.ops.store(
                "out", index, V.ops.add(reductions[0], V.ops.add(*reductions[1:]))
            )

        region = GemmEpilogueIRAnalysis(handler.stores).reduction_region(
            "out", "gemm", 16, torch.float32
        )
        self.assertIsNotNone(region)
        self.assertEqual(
            tuple(reduction.reduction_type for reduction in region.reductions),
            ("sum", "max", "prod"),
        )

    def test_reduction_consumer_receives_finalized_value(self):
        import dataclasses

        from torch._inductor.kernel import gemm_epilogue_codegen
        from torch._inductor.kernel.gemm_epilogue import (
            GEMM_REDUCTION_IDENTITY_SOURCE,
            GemmReductionArguments,
        )
        from torch._inductor.kernel.gemm_epilogue_codegen import (
            MaterializedTensorSSAReduction,
        )

        reduction = MaterializedTensorSSAReduction(
            "reduce",
            "init",
            lambda x, y: x + y,
            lambda value: value,
            lambda value, group: ("builtin", value, group),
        )
        callbacks = {
            GEMM_REDUCTION_IDENTITY_SOURCE: lambda value: value,
            "consumer": lambda accumulator, primary, secondary: (
                accumulator,
                primary,
                secondary,
            ),
            "finalizer": lambda value, group: ("generated", value, group),
            "consumer_finalizer": lambda value, group: ("consumer", value, group),
        }
        with (
            mock.patch.object(
                gemm_epilogue_codegen,
                "materialize_tensorssa_reduction",
                return_value=reduction,
            ),
            mock.patch.object(
                gemm_epilogue_codegen,
                "materialize_epilogue_function",
                side_effect=lambda source, _cute: callbacks[source],
            ),
        ):
            args = GemmReductionArguments(group=4, consumer_fn="consumer")
            compile_config = gemm_epilogue_codegen.GemmReductionCompileConfig.from_args(
                args, object()
            )
            self.assertEqual(
                compile_config.consumer("acc", "raw", "secondary"),
                ("acc", "raw", "secondary"),
            )

            args = dataclasses.replace(args, finalizer_fn="finalizer")
            compile_config = gemm_epilogue_codegen.GemmReductionCompileConfig.from_args(
                args, object()
            )
            self.assertEqual(
                compile_config.reduction.finalize("raw", 4),
                ("generated", "raw", 4),
            )
            self.assertEqual(
                compile_config.consumer("acc", "raw", "secondary"),
                ("acc", "raw", "secondary"),
            )

            args = dataclasses.replace(args, consumer_finalizer_fn="consumer_finalizer")
            compile_config = gemm_epilogue_codegen.GemmReductionCompileConfig.from_args(
                args, object()
            )
            self.assertEqual(
                compile_config.reduction.finalize("raw", 4),
                ("generated", "raw", 4),
            )
            self.assertEqual(
                compile_config.consumer("acc", "raw", "secondary"),
                ("acc", ("consumer", "raw", 4), "secondary"),
            )

            args = dataclasses.replace(
                args,
                consumer_finalizer_fn=None,
                secondary_consumer_fn="consumer",
            )
            compile_config = gemm_epilogue_codegen.GemmReductionCompileConfig.from_args(
                args, object()
            )
            self.assertEqual(
                compile_config.consumer("acc", "raw", "secondary"),
                ("acc", "raw", "secondary"),
            )
            self.assertEqual(
                compile_config.secondary_consumer("acc", "raw", "secondary"),
                ("acc", "raw", "secondary"),
            )

    def test_feed_plan_preserves_reduction_finalizer(self):
        import dataclasses

        from torch._inductor.codegen.nv_universal_gemm.epilogue_lowering import (
            NVGemmEpilogueCapture,
            NVGemmEpilogueLowering,
            NVGemmFeedPlan,
            NVGemmReductionPartition,
            NVGemmReductionRegion,
        )
        from torch._inductor.kernel.gemm_epilogue import (
            GEMM_REDUCTION_IDENTITY_SOURCE,
            GemmReductionConfig,
            GemmReductionPlan,
        )

        finalizer = "def finalize(value, group):\n    return value / group"
        config = GemmReductionConfig(
            output_name="mean",
            group=4,
            axis=1,
            reduction_type="sum",
            source_fn=GEMM_REDUCTION_IDENTITY_SOURCE,
            finalizer_fn=finalizer,
        )
        feed_plan = NVGemmFeedPlan(
            plan=GemmReductionPlan.from_config(
                dataclasses.replace(config, output_name="main", finalizer_fn=None),
                reduction_output=None,
                primary_output="out",
                feeds_main=True,
            )
        )
        gemm = mock.Mock()
        gemm.get_name.return_value = "out"
        plan = NVGemmEpilogueLowering._static_reduction_plan(
            NVGemmEpilogueCapture(gemm=gemm, nodes=(), analysis=None),
            NVGemmReductionPartition((NVGemmReductionRegion(config=config, nodes=()),)),
            feed_plan,
        )

        self.assertIsNotNone(plan)
        self.assertEqual(plan.reduction_output, "mean")
        self.assertEqual(plan.finalizer_fn, finalizer)

    @unittest.skipUnless(
        ensure_nv_universal_gemm_available(), "Requires cutlass.operators"
    )
    def test_dense_reduction_uses_generated_callback_contract(self):
        import dataclasses

        import cutlass.cute as cute

        from torch._inductor.codegen.nv_universal_gemm.epilogue_capabilities import (
            BLOCK_SCALED_GEMM_REDUCTION_CAPABILITIES,
            DENSE_GEMM_REDUCTION_CAPABILITIES,
        )
        from torch._inductor.kernel.gemm_epilogue import (
            GemmReductionArguments,
            GemmReductionPlan,
        )
        from torch._inductor.kernel.gemm_epilogue_codegen import (
            GemmReductionCompileConfig,
        )

        args = GemmReductionArguments(
            group=8,
            axis=1,
            reduction_type="sum",
            source_fn="def source(value):\n    return value * value",
            feeds_main=True,
            finalizer_fn=("def finalize(value, group):\n    return value / group"),
        )
        config = GemmReductionCompileConfig.from_args(args, cute)

        self.assertEqual(
            config.constexprs()[:4],
            (8, 1, True, False),
        )
        self.assertEqual(config.reduction.source(3.0), 9.0)
        self.assertEqual(config.reduction.finalize(16.0, 8), 2.0)
        self.assertTrue(DENSE_GEMM_REDUCTION_CAPABILITIES.supports("sum"))
        secondary = dataclasses.replace(
            args,
            feeds_main=False,
            secondary_feed_output="secondary",
            secondary_consumer_fn=(
                "def consume(accumulator, primary, secondary):\n"
                "    return accumulator > 0.0"
            ),
        )
        self.assertTrue(DENSE_GEMM_REDUCTION_CAPABILITIES.supports_contract(secondary))
        self.assertFalse(
            BLOCK_SCALED_GEMM_REDUCTION_CAPABILITIES.supports_contract(secondary)
        )

        generated_args = GemmReductionArguments(
            group=4,
            axis=1,
            reduction_type=None,
            source_fn=None,
        )
        generated_config = GemmReductionCompileConfig.from_args(generated_args, cute)
        self.assertEqual(generated_config.constexprs()[:4], (4, 1, False, True))
        self.assertIsNone(generated_config.reduction.reduce_op)
        self.assertEqual(generated_config.reduction.finalize(3.0, 4), 3.0)
        generated_plan = GemmReductionPlan(
            reduction_output="reduction",
            primary_output="output",
            group=4,
            axis=1,
            reduction_type=None,
            source_fn=None,
        )
        self.assertTrue(
            DENSE_GEMM_REDUCTION_CAPABILITIES.supports_contract(generated_plan)
        )
        self.assertTrue(
            BLOCK_SCALED_GEMM_REDUCTION_CAPABILITIES.supports_contract(generated_plan)
        )
        physical_generated_plan = GemmReductionPlan(
            reduction_output="reduction",
            primary_output="output",
            group=64,
            axis=1,
            reduction_type=None,
            source_fn=None,
            combine_fn="def combine(lhs, rhs):\n    return lhs + rhs",
            finalizer_fn="def finalize(value, group):\n    return value / group",
        )
        self.assertTrue(
            DENSE_GEMM_REDUCTION_CAPABILITIES.supports_contract(physical_generated_plan)
        )
        self.assertTrue(
            BLOCK_SCALED_GEMM_REDUCTION_CAPABILITIES.supports_contract(
                physical_generated_plan
            )
        )
        with self.assertRaisesRegex(
            RuntimeError, "specify both reduction_type and source_fn or neither"
        ):
            dataclasses.replace(generated_plan, reduction_type="sum")

    def test_grouped_reduction_rejects_ambiguous_composite(self):
        from torch._inductor.kernel.loop_ir_epilogue_lowering import (
            GemmEpilogueIRExpression as Expr,
            GemmEpilogueIRStore,
            grouped_reduction_pattern_ir,
        )

        summed = Expr(
            "reduction",
            (torch.float32, torch.float32, "sum", Expr("load", ("gemm", 0, None))),
        )
        maximum = Expr(
            "reduction",
            (torch.float32, torch.float32, "max", Expr("load", ("gemm", 0, None))),
        )
        store = GemmEpilogueIRStore(0, Expr("add", (summed, maximum)))
        self.assertIsNone(grouped_reduction_pattern_ir(store, "gemm", 4, torch.float32))

    def test_epilogue_ir_preserves_empty_tuple_argument(self):
        from torch._inductor.kernel.loop_ir_epilogue_lowering import (
            GemmEpilogueIRExpression,
        )

        expression = GemmEpilogueIRExpression("reshape", ("value", ()))
        self.assertEqual(expression.args, ("value", ()))
        self.assertEqual(expression.kwargs, ())

    def test_local_reduce_cache_specialization(self):
        import dataclasses

        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _local_reduce_specialization,
        )
        from torch._inductor.kernel.gemm_epilogue import (
            GemmReductionArguments,
            GemmReductionPlan,
        )

        argument_fields = {
            field.name for field in dataclasses.fields(GemmReductionArguments)
        }
        classified_fields = set(GemmReductionArguments.TENSOR_FIELDS) | set(
            GemmReductionArguments.SPECIALIZATION_FIELDS
        )
        self.assertEqual(argument_fields, classified_fields)
        plan_fields = {field.name for field in dataclasses.fields(GemmReductionPlan)}
        self.assertTrue(
            set(GemmReductionArguments.SPECIALIZATION_FIELDS).issubset(plan_fields)
        )

        base = GemmReductionArguments(group=4, reduction_type="mean")
        mapped = dataclasses.replace(
            base, output="output", secondary_feed_output="secondary"
        ).map_tensors(str.upper)
        self.assertEqual(mapped.output, "OUTPUT")
        self.assertIsNone(mapped.feed_output)
        self.assertEqual(mapped.secondary_feed_output, "SECONDARY")
        self.assertEqual(mapped.group, base.group)

        plan = GemmReductionPlan(
            reduction_output=None,
            group=8,
            axis=0,
            reduction_type="max",
            source_fn="def source(value):\n    return abs(value)",
            primary_output="out",
            feeds_main=True,
        )
        from_plan = GemmReductionArguments.from_plan(plan, output="output")
        self.assertEqual(from_plan.output, "output")
        self.assertEqual(from_plan.group, plan.group)
        self.assertEqual(from_plan.reduction_type, plan.reduction_type)

        specialization = _local_reduce_specialization({"local_reduce": base})
        for field, value in (("group", 8), ("axis", 0), ("feeds_main", True)):
            variant = dataclasses.replace(base, **{field: value})
            self.assertNotEqual(
                specialization,
                _local_reduce_specialization({"local_reduce": variant}),
            )

        tensor = torch.empty((4, 8))
        tensor_specialization = _local_reduce_specialization(
            {"local_reduce": dataclasses.replace(base, output=tensor)}
        )
        self.assertNotEqual(
            tensor_specialization,
            _local_reduce_specialization({"local_reduce": base}),
        )
        self.assertNotEqual(
            tensor_specialization,
            _local_reduce_specialization(
                {"local_reduce": dataclasses.replace(base, output=torch.empty((8, 4)))}
            ),
        )
        self.assertNotEqual(
            tensor_specialization,
            _local_reduce_specialization(
                {"local_reduce": dataclasses.replace(base, feed_output=tensor)}
            ),
        )

    def test_reduction_compile_config_preserves_callback_group(self):
        from torch._inductor.kernel import gemm_epilogue_codegen

        reduction = mock.Mock(
            reduce_op="reduce",
            init_val="init",
            combine="combine",
            source="source",
            finalize="finalize",
        )
        args = mock.Mock(
            group=4,
            axis=1,
            reduction_type="sum",
            feeds_main=True,
            tensor_epilogue_returns_local_reduce=False,
        )
        config = gemm_epilogue_codegen.GemmReductionCompileConfig(
            args=args,
            reduction=reduction,
            consumer="consumer",
            secondary_consumer="secondary_consumer",
        )

        self.assertIs(config.args, args)
        common = (4, 1, True, False)
        primary = (
            "reduce",
            "init",
            "combine",
            "source",
            "finalize",
            "consumer",
        )
        self.assertEqual(
            config.constexprs(),
            (*common, *primary, "secondary_consumer"),
        )

    def test_local_reduce_plan_deduplicates_outputs(self):
        from torch._inductor.kernel.gemm_epilogue import GemmReductionPlan

        plan = GemmReductionPlan(
            reduction_output="aux",
            group=4,
            axis=1,
            reduction_type="sum",
            source_fn="def source(value):\n    return value",
            primary_output="output",
            feed_output="aux",
            secondary_feed_output="output",
        )
        self.assertEqual(plan.auxiliary_outputs, ("aux",))

    def _create_mock_kernel(
        self,
        tile_m,
        tile_n,
        tile_k,
        cluster_m,
        cluster_n,
        *,
        design_use_2cta=False,
        impl_use_2cta=False,
        use_prefetch=False,
    ):
        """Create a mock kernel with the given tile/cluster configuration."""
        kernel = MagicMock()
        if design_use_2cta is None:
            kernel.metadata.design = MagicMock(
                spec=["tile_shape", "cluster_shape", "use_prefetch"]
            )
        kernel.metadata.design.tile_shape = (tile_m, tile_n, tile_k)
        kernel.metadata.design.cluster_shape = (cluster_m, cluster_n)
        if design_use_2cta is not None:
            kernel.metadata.design.use_2cta_mma = design_use_2cta
        if impl_use_2cta is None:
            kernel.impl = MagicMock(spec=[])
        else:
            kernel.impl.use_2cta_instrs = impl_use_2cta
        kernel.metadata.design.use_prefetch = use_prefetch
        return kernel

    def _create_mock_inputs(self, m=512, n=512, k=512, dtype=torch.float16):
        """Create a mock MMKernelInputs."""
        inputs = MagicMock()
        inputs.mnk_hinted.return_value = (m, n, k)
        inputs.mnk_symbolic.return_value = tuple(map(sympy.Integer, (m, n, k)))
        inputs.dtype.return_value = dtype
        inputs._mat1_idx = 0
        inputs._mat2_idx = 1
        inputs.strides_hinted.return_value = ((k, 1), (n, 1))
        return inputs

    @staticmethod
    def _heuristic_config(kernel, runtime=0.001):
        design = kernel.metadata.design
        return HeuristicConfig(
            *design.tile_shape,
            *design.cluster_shape,
            4,
            1,
            64,
            64,
            32,
            runtime,
        )

    def _filter_mock_kernels(
        self,
        kernels,
        *,
        inputs=None,
        heuristic_configs,
        count=1,
        **kwargs,
    ):
        heuristics = NVUniversalGemmHeuristics()
        with (
            patch.object(heuristics, "should_run", return_value=True),
            patch.object(
                heuristics,
                "_get_heuristic_configs",
                return_value=heuristic_configs,
            ),
        ):
            return heuristics.filter_kernels(
                kernels,
                inputs if inputs is not None else self._create_mock_inputs(),
                count=count,
                **kwargs,
            )

    @parametrize("fallback_reason", ("disabled", "unextractable"))
    def test_filter_kernels_fallback(self, fallback_reason):
        heuristics = NVUniversalGemmHeuristics()
        inputs = self._create_mock_inputs()
        if fallback_reason == "disabled":
            prefetch = self._create_mock_kernel(128, 128, 64, 1, 1, use_prefetch=True)
            expected = [self._create_mock_kernel(128, 128, 64, 1, 1) for _ in range(10)]
            kernels = [prefetch, *expected]
            default_count, fallback_count = 3, 7
            should_run = False
        else:
            kernels = [MagicMock() for _ in range(5)]
            for kernel in kernels:
                kernel.metadata.design = MagicMock(spec=[])
            expected = kernels
            default_count, fallback_count = 2, 4
            should_run = True

        with patch.object(heuristics, "should_run", return_value=should_run):
            default_result = heuristics.filter_kernels(
                kernels, inputs, count=default_count
            )
            result = heuristics.filter_kernels(
                kernels,
                inputs,
                count=default_count,
                fallback_count=fallback_count,
            )

        self.assertEqual(default_result, expected[:default_count])
        self.assertEqual(result, expected[:fallback_count])

    @parametrize(
        "tile_m,design_use_2cta,impl_use_2cta",
        (
            (256, True, True),  # Dense 2-CTA kernel.
            (128, True, False),  # Block-scaled 1-CTA kernel.
            (256, True, None),  # Fall back to design metadata.
            (128, None, None),  # Legacy metadata defaults to 1-CTA.
        ),
    )
    def test_filter_kernels_matches_per_cta_tile_m(
        self, tile_m, design_use_2cta, impl_use_2cta
    ):
        heuristics = NVUniversalGemmHeuristics()
        other = self._create_mock_kernel(64, 128, 64, 2, 1)
        target = self._create_mock_kernel(
            tile_m,
            128,
            64,
            2,
            1,
            design_use_2cta=design_use_2cta,
            impl_use_2cta=impl_use_2cta,
        )
        config = HeuristicConfig(128, 128, 64, 2, 1, 4, 1, 64, 64, 32, 0.001)
        inputs = self._create_mock_inputs()

        with (
            patch.object(heuristics, "should_run", return_value=True),
            patch.object(heuristics, "_get_heuristic_configs", return_value=[config]),
        ):
            result = heuristics.filter_kernels([other, target], inputs, 1)

        self.assertEqual(len(result), 1)
        self.assertIs(result[0], target)

    def test_supplement_configs_preserve_raw_2cta_tile_m(self):
        heuristics = NVUniversalGemmHeuristics()
        selected = self._create_mock_kernel(128, 192, 64, 4, 1)
        supplement = self._create_mock_kernel(
            256,
            192,
            64,
            4,
            1,
            design_use_2cta=True,
            impl_use_2cta=True,
        )
        heuristic_config = HeuristicConfig(128, 192, 64, 4, 1, 4, 1, 64, 64, 32, 0.001)
        inputs = self._create_mock_inputs()
        config_to_kernels = heuristics._extract_config_to_kernels(
            [selected, supplement]
        )
        self.assertEqual(list(config_to_kernels), [(128, 192, 4, 1)])
        self.assertEqual(len(config_to_kernels[(128, 192, 4, 1)]), 2)

        with (
            config.patch({"nvgemm_supplement_configs": True}),
            patch.object(heuristics, "should_run", return_value=True),
            patch.object(
                heuristics,
                "_get_heuristic_configs",
                return_value=[heuristic_config],
            ),
        ):
            result = heuristics.filter_kernels([selected, supplement], inputs, 1)

        self.assertEqual(len(result), 2)
        self.assertIs(result[0], selected)
        self.assertIs(result[1], supplement)

    def test_filter_kernels_sorts_by_runtime(self):
        """Test that filter_kernels returns kernels sorted by estimated runtime and respects count."""
        kernel_a = self._create_mock_kernel(128, 128, 64, 1, 1)
        kernel_b = self._create_mock_kernel(256, 128, 64, 2, 1)
        kernel_c = self._create_mock_kernel(128, 256, 32, 1, 2)
        kernels = [kernel_a, kernel_b, kernel_c]
        heuristic_configs = [
            self._heuristic_config(kernel_a, 0.003),
            self._heuristic_config(kernel_b, 0.001),
            self._heuristic_config(kernel_b, 0.002),
            self._heuristic_config(kernel_c, 0.002),
        ]

        self.assertEqual(
            self._filter_mock_kernels(
                kernels, heuristic_configs=heuristic_configs, count=2
            ),
            [kernel_b, kernel_c],
        )
        self.assertEqual(
            self._filter_mock_kernels(
                kernels, heuristic_configs=heuristic_configs, count=10
            ),
            [kernel_b, kernel_c, kernel_a],
        )

    def test_filter_kernels_supplements_large_m_nvfp4_config(self):
        ranked_kernel = self._create_mock_kernel(128, 192, 256, 2, 1)
        flux_kernel = self._create_mock_kernel(
            256,
            192,
            256,
            2,
            2,
            design_use_2cta=True,
            impl_use_2cta=True,
        )
        flux_swizzle_kernel = self._create_mock_kernel(
            256,
            192,
            256,
            2,
            2,
            design_use_2cta=True,
            impl_use_2cta=True,
        )
        ranked_config = self._heuristic_config(ranked_kernel)
        kernels = [ranked_kernel, flux_kernel, flux_swizzle_kernel]
        inputs = self._create_mock_inputs(
            m=4608, n=55296, k=6144, dtype=torch.float4_e2m1fn_x2
        )

        with config.patch(nvgemm_supplement_configs=True):
            result = self._filter_mock_kernels(
                kernels,
                inputs=inputs,
                heuristic_configs=[ranked_config],
                is_nvfp4=True,
            )

        self.assertEqual(result, [ranked_kernel, flux_kernel, flux_swizzle_kernel])

        with config.patch(nvgemm_supplement_configs=False):
            result = self._filter_mock_kernels(
                kernels,
                inputs=inputs,
                heuristic_configs=[ranked_config],
                is_nvfp4=True,
            )

        self.assertEqual(result, [ranked_kernel])

    @parametrize(
        "logical_m,logical_n,packed_k,n_is_static,swap_ab,targets,prefetch",
        (
            (
                128,
                5120,
                12800,
                True,
                False,
                ((128, 64, 1, 1), (128, 64, 1, 2), (128, 128, 1, 1), (128, 128, 1, 2)),
                ((128, 64, 1, 4), (128, 128, 1, 2), (128, 128, 1, 4)),
            ),
            (
                128,
                10240,
                2560,
                True,
                True,
                ((256, 128, 4, 1), (256, 64, 2, 2), (128, 64, 2, 2)),
                ((256, 64, 2, 2), (256, 64, 4, 2), (128, 64, 2, 2)),
            ),
            (
                64,
                35840,
                2560,
                True,
                True,
                ((128, 64, 1, 1),),
                ((256, 64, 2, 2), (256, 64, 4, 2)),
            ),
            (64, 4480, 3920, True, False, ((256, 64, 2, 2),), ()),
            (
                32,
                4096,
                2048,
                True,
                True,
                ((128, 32, 1, 1), (128, 64, 1, 1), (128, 32, 4, 1), (128, 32, 2, 1)),
                ((128, 32, 4, 1),),
            ),
            (
                8,
                10240,
                2560,
                True,
                True,
                (
                    (128, 32, 1, 1),
                    (128, 64, 1, 1),
                    (128, 32, 4, 1),
                    (128, 8, 1, 1),
                    (128, 8, 4, 1),
                    (128, 16, 1, 1),
                ),
                (),
            ),
        ),
    )
    def test_nvfp4_candidate_config_policy(
        self,
        logical_m,
        logical_n,
        packed_k,
        n_is_static,
        swap_ab,
        targets,
        prefetch,
    ):
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            _nvfp4_candidate_configs,
        )

        with config.patch(nvgemm_supplement_configs=False):
            actual_targets, all_variants, actual_prefetch = _nvfp4_candidate_configs(
                logical_m=logical_m,
                logical_n=logical_n,
                packed_k=packed_k,
                n_is_static=n_is_static,
                swap_ab=swap_ab,
            )

        self.assertEqual(tuple(actual_targets), targets)
        self.assertEqual(tuple(all_variants), ())
        self.assertEqual(tuple(actual_prefetch), prefetch)

    def test_filter_kernels_supplements_medium_m_nvfp4_swap_configs(self):
        ranked_kernel = self._create_mock_kernel(128, 128, 256, 2, 1)
        tile_128_cluster_4 = self._create_mock_kernel(256, 128, 256, 4, 1)
        tile_128_cluster_4_alt = self._create_mock_kernel(256, 128, 256, 4, 1)
        tile_64_cluster_2x2 = self._create_mock_kernel(256, 64, 256, 2, 2)
        tile_64_cluster_4x2_prefetch = self._create_mock_kernel(
            256, 64, 256, 4, 2, use_prefetch=True
        )
        result = self._filter_mock_kernels(
            [
                ranked_kernel,
                tile_128_cluster_4,
                tile_128_cluster_4_alt,
                tile_64_cluster_2x2,
                tile_64_cluster_4x2_prefetch,
            ],
            inputs=self._create_mock_inputs(
                m=10240, n=128, k=2560, dtype=torch.float4_e2m1fn_x2
            ),
            heuristic_configs=[self._heuristic_config(ranked_kernel)],
            is_nvfp4=True,
            swap_ab=True,
        )

        self.assertEqual(
            result,
            [
                ranked_kernel,
                tile_128_cluster_4,
                tile_64_cluster_2x2,
                tile_64_cluster_4x2_prefetch,
            ],
        )

    def test_filter_kernels_does_not_apply_nvfp4_policy_to_mxfp4(self):
        ranked_kernel = self._create_mock_kernel(128, 128, 256, 2, 1)
        nvfp4_only_kernel = self._create_mock_kernel(128, 32, 256, 1, 1)
        result = self._filter_mock_kernels(
            [ranked_kernel, nvfp4_only_kernel],
            inputs=self._create_mock_inputs(
                m=4096, n=32, k=2048, dtype=torch.float4_e2m1fn_x2
            ),
            heuristic_configs=[self._heuristic_config(ranked_kernel)],
            is_nvfp4=False,
        )

        self.assertEqual(result, [ranked_kernel])

    def test_filter_kernels_skips_narrow_n_tactics_for_dynamic_n(self):
        heuristics = NVUniversalGemmHeuristics()
        ranked_kernel = self._create_mock_kernel(128, 128, 256, 2, 1)
        narrow_kernel = self._create_mock_kernel(128, 8, 256, 1, 1)
        inputs = self._create_mock_inputs(
            m=10240, n=8, k=2560, dtype=torch.float4_e2m1fn_x2
        )
        inputs.mnk_symbolic.return_value = (
            sympy.Integer(10240),
            sympy.Symbol("dynamic_n", positive=True, integer=True),
            sympy.Integer(2560),
        )

        result = self._filter_mock_kernels(
            [ranked_kernel, narrow_kernel],
            inputs=inputs,
            heuristic_configs=[self._heuristic_config(ranked_kernel)],
            is_nvfp4=True,
            swap_ab=True,
        )

        self.assertEqual(result, [ranked_kernel])

        with patch.object(heuristics, "should_run", return_value=False):
            fallback_result = heuristics.filter_kernels(
                [narrow_kernel, ranked_kernel],
                inputs,
                count=2,
                is_nvfp4=True,
                swap_ab=True,
            )

        self.assertEqual(fallback_result, [ranked_kernel])


@unittest.skipIf(
    not (
        ensure_nv_universal_gemm_available()
        and is_datacenter_blackwell_arch()
        and ensure_nvmatmul_heuristics_available()
    ),
    "Requires cutlass.operators, nvMatmulHeuristics, and Blackwell GPU",
)
class TestNVUniversalGemmHeuristicsIntegration(TestCase):
    """Integration tests for nvMatmulHeuristics with real library calls."""

    def test_fp4_heuristic_configs(self):
        """Test that nvMatmulHeuristics returns configs for FP4 blockscaled GEMM."""
        heuristics = NVUniversalGemmHeuristics()

        m, n, k = 256, 512, 1024
        configs = heuristics._get_heuristic_configs(
            m,
            n,
            k,
            dtype_a=torch.float4_e2m1fn_x2,
            layout_a="row",
            layout_b="col",
            count=5,
            valid_configs=OrderedSet(),
            accumulator_type=torch.float32,
            dtype_b=torch.float4_e2m1fn_x2,
            out_dtype=torch.float32,
        )

        self.assertGreater(
            len(configs), 0, "nvMatmulHeuristics returned no FP4 configs"
        )
        for cfg in configs:
            self.assertGreater(cfg.tile_m, 0)
            self.assertGreater(cfg.tile_n, 0)
            self.assertGreater(cfg.estimated_runtime, 0)

    def test_fp8_heuristic_configs(self):
        """Test that nvMatmulHeuristics returns configs for FP8 GEMM."""
        heuristics = NVUniversalGemmHeuristics()

        m, n, k = 256, 512, 1024
        configs = heuristics._get_heuristic_configs(
            m,
            n,
            k,
            dtype_a=torch.float8_e4m3fn,
            layout_a="row",
            layout_b="col",
            count=5,
            valid_configs=OrderedSet(),
            accumulator_type=torch.float32,
            dtype_b=torch.float8_e4m3fn,
            out_dtype=torch.float32,
        )

        self.assertGreater(
            len(configs), 0, "nvMatmulHeuristics returned no FP8 configs"
        )
        for cfg in configs:
            self.assertGreater(cfg.tile_m, 0)
            self.assertGreater(cfg.tile_n, 0)
            self.assertGreater(cfg.estimated_runtime, 0)


@unittest.skipIf(
    not (ensure_nv_universal_gemm_available() and is_datacenter_blackwell_arch()),
    "NVIDIA Universal GEMM (cutlass.operators) library not available or not on Blackwell",
)
@instantiate_parametrized_tests
class TestNVUniversalGemmDynamicShapes(TestCase):
    """Test cases for NVIDIA Universal GEMM with dynamic shapes."""

    @torch._dynamo.config.patch({"capture_dynamic_output_shape_ops": True})
    def test_unbacked_rows(self):
        def fn(x, w):
            m = torch.nonzero(x).size(0)
            torch._check(m > 0)
            torch._check(m <= 256)
            torch._dynamo.override_optimization_hint(m, 65)
            a = torch.full((m, 256), 0.5, dtype=w.dtype, device=w.device)
            return a @ w

        w = torch.randn(256, 128, dtype=torch.bfloat16, device="cuda")
        indices = torch.arange(256, device="cuda")
        counters.clear()
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled = torch.compile(fn, fullgraph=True)
            for count in (1, 7, 65, 129):
                x = indices < count
                if count == 1:
                    result, code = run_and_get_code(compiled, x, w)
                    self.assertIn("_nvgemm_run(", "\n".join(code))
                else:
                    result = compiled(x, w)
                self.assertEqual(result, fn(x, w))
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    @torch._dynamo.config.patch({"capture_dynamic_output_shape_ops": True})
    def test_unbacked_rows_may_be_empty(self):
        def fn(x, w):
            m = torch.nonzero(x).size(0)
            torch._dynamo.override_optimization_hint(m, 65)
            a = torch.ones((m, 256), dtype=w.dtype, device=w.device)
            return a @ w

        w = torch.randn(256, 128, dtype=torch.bfloat16, device="cuda")
        x = torch.arange(256, device="cuda") < 65
        with config.patch(_nvgemm_config(max_autotune_gemm_backends="NVGEMM,ATEN")):
            compiled = torch.compile(fn, fullgraph=True)
            result, code = run_and_get_code(compiled, x, w)
            self.assertNotIn("_nvgemm_run(", "\n".join(code))
            self.assertEqual(result, fn(x, w))
            empty = torch.zeros_like(x)
            self.assertEqual(compiled(empty, w), fn(empty, w))

    def test_empty_contraction(self):
        def fn(a, b):
            return a @ b

        a = torch.empty((64, 0), dtype=torch.bfloat16, device="cuda")
        b = torch.empty((0, 128), dtype=a.dtype, device=a.device)
        with config.patch(_nvgemm_config(max_autotune_gemm_backends="NVGEMM,ATEN")):
            result, code = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        self.assertEqual(result, torch.zeros_like(result))
        self.assertNotIn("_nvgemm_run(", "\n".join(code))

    @parametrize("dimension", ("k", "n"))
    @torch._dynamo.config.patch({"capture_dynamic_output_shape_ops": True})
    def test_unbacked_extent_alignment(self, dimension):
        def fn(x, *, aligned):
            extent = torch.nonzero(x).size(0)
            torch._check(extent > 1)
            torch._check(extent <= 32)
            torch._dynamo.override_optimization_hint(extent, 16)
            if aligned:
                extent = 8 * extent
            k, n = (extent, 128) if dimension == "k" else (256, extent)
            a = torch.ones((64, k), dtype=torch.bfloat16, device=x.device)
            b = torch.ones((k, n), dtype=a.dtype, device=x.device)
            return a @ b

        indices = torch.arange(32, device="cuda")
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled = torch.compile(fn, fullgraph=True)
            result, code = run_and_get_code(compiled, indices < 16, aligned=True)
            self.assertIn("_nvgemm_run(", "\n".join(code))
            self.assertEqual(result, fn(indices < 16, aligned=True))
            self.assertEqual(
                compiled(indices < 17, aligned=True), fn(indices < 17, aligned=True)
            )
            with self.assertRaisesRegex(
                Exception, "NoValidChoicesError|no valid choice"
            ):
                compiled(indices < 16, aligned=False)

    def test_backed_and_unbacked_rows_choose_same_kernel(self):
        from torch._dynamo.decorators import mark_unbacked
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.select_algorithm import AlgorithmSelectorCache

        def fn(a, b):
            return a @ b

        expected_guard_counts = []
        check = NVUniversalGemmCaller._check_guarded_requirements

        def track_checks(caller, *, install_guards):
            env = V.graph.sizevars.shape_env
            before = len(env.guards)
            result = check(caller, install_guards=install_guards)
            expected_guard_counts.append(len(env.guards) - before)
            return result

        candidates = []

        def deterministic_benchmark(_selector, choices, *_args, **_kwargs):
            candidates.append(tuple(choice.description for choice in choices))
            return {choice: float(i + 1) for i, choice in enumerate(choices)}

        b = torch.randn(256, 128, dtype=torch.bfloat16, device="cuda")
        providers = []
        for mark_rows in (torch._dynamo.mark_dynamic, mark_unbacked):
            torch._dynamo.reset()
            a = torch.randn(65, 256, dtype=b.dtype, device=b.device)
            mark_rows(a, 0, min=2, max=256, hint_override=65)
            with (
                config.patch(_nvgemm_config(force_disable_caches=True)),
                mock.patch.object(
                    NVUniversalGemmCaller, "_check_guarded_requirements", track_checks
                ),
                mock.patch.object(
                    AlgorithmSelectorCache,
                    "benchmark",
                    autospec=True,
                    side_effect=deterministic_benchmark,
                ),
            ):
                result, code = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
            self.assertEqual(result, fn(a, b))
            self.assertIn("_nvgemm_run(", "\n".join(code))
            providers.append(
                re.findall(r"^_KERNEL_NAME = (.+)$", "\n".join(code), re.MULTILINE)
            )
        self.assertTrue(providers[0])
        self.assertEqual(providers[0], providers[1])
        self.assertEqual(len(candidates), 2)
        self.assertEqual(candidates[0], candidates[1])
        self.assertTrue(expected_guard_counts)
        self.assertEqual(set(expected_guard_counts), {0})

    @torch._dynamo.config.patch({"capture_scalar_outputs": True})
    def test_unbounded_unbacked_rows_decline(self):
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

        def fn(count, w):
            # Unlike nonzero on a fixed-size tensor, the scalar has no implicit
            # upper bound from the number of input elements.
            m = count.item()
            torch._check(m > 0)
            torch._dynamo.override_optimization_hint(m, 65)
            return torch.ones((m, 256), dtype=w.dtype, device=w.device) @ w

        w = torch.randn(256, 128, dtype=torch.bfloat16, device="cuda")
        with (
            config.patch(_nvgemm_config(max_autotune_gemm_backends="NVGEMM,ATEN")),
            _force_nvgemm_choice(
                lambda choice: isinstance(choice, NVUniversalGemmCaller)
            ),
        ):
            count = torch.tensor(65, device="cuda")
            result, code = run_and_get_code(torch.compile(fn, fullgraph=True), count, w)
        self.assertNotIn("_nvgemm_run(", "\n".join(code))
        self.assertEqual(result, fn(count, w))

    def test_dynamic_shapes(self):
        """Test NVGEMM across backed symbolic shapes."""

        def matmul(a, b):
            return a @ b

        torch._dynamo.reset()

        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled_fn = torch.compile(matmul, dynamic=True)

            shapes = (
                (4, 4, 4, False),
                (16, 16, 16, True),
                (2048, 64, 128, True),
                (4, 4, 4, False),
                (64, 2048, 128, True),
                (128, 128, 2048, True),
                (2048, 2048, 512, True),
                (16, 16, 16, True),
            )

            for m, n, k, supported in shapes:
                a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                b = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")
                if not supported:
                    with self.assertRaisesRegex(
                        Exception, "NoValidChoicesError|no valid choice"
                    ):
                        compiled_fn(a, b)
                else:
                    self.assertEqual(compiled_fn(a, b), a @ b)


@unittest.skipIf(
    not (ensure_nv_universal_gemm_available() and is_datacenter_blackwell_arch()),
    "Requires cutlass.operators and Blackwell",
)
class TestNVUniversalGemmDynamicShapeComments(TestCase):
    @parametrize("op", ("addmm", "bmm"))
    def test_computed_view_requires_aligned_offset(self, device, op):
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

        def fn(x, b, bias):
            buf = x + 1
            if op == "bmm":
                a = buf[1:].view(2, 64, 256)
                return torch.bmm(a, b)
            a = buf[1:].view(64, 256)
            return torch.addmm(bias, a, b)

        batch = 2 if op == "bmm" else 1
        x = torch.randn(batch * 64 * 256 + 1, dtype=torch.bfloat16, device=device)
        b_shape = (2, 256, 128) if op == "bmm" else (256, 128)
        b = torch.randn(b_shape, dtype=x.dtype, device=device)
        bias = torch.randn(128, dtype=x.dtype, device=device)
        with (
            config.patch(_nvgemm_config(max_autotune_gemm_backends="NVGEMM,ATEN")),
            _force_nvgemm_choice(
                lambda choice: isinstance(choice, NVUniversalGemmCaller)
            ),
        ):
            result, code = run_and_get_code(
                torch.compile(fn, dynamic=False, fullgraph=True), x, b, bias
            )
        self.assertNotIn("_nvgemm_run(", "\n".join(code))
        self.assertEqual(result, fn(x, b, bias))

    def test_compatible_shapes_share_graph(self, device):
        def fn(a, b):
            return a @ b

        torch._dynamo.reset()
        counters.clear()
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled = torch.compile(fn, dynamic=True)
            for m, n, k in ((64, 128, 256), (65, 128, 256), (128, 256, 512)):
                a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
                b = torch.randn(k, n, device=device, dtype=torch.bfloat16)
                self.assertEqual(compiled(a, b), fn(a, b))
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    @parametrize(
        "operand,valid,invalid",
        (("a", 264, 262), ("b", 264, 262), ("extent", 256, 254)),
    )
    def test_view_layout_guard(self, device, operand, valid, invalid):
        def fn(a, b):
            return a @ b

        def inputs(pitch):
            a = torch.randn(64, 256, device=device, dtype=torch.bfloat16)
            b = torch.randn(256, 128, device=device, dtype=torch.bfloat16)
            if operand == "extent":
                a = torch.randn(64, 264, device=device, dtype=a.dtype)[:, :pitch]
                b = torch.randn(pitch, 128, device=device, dtype=b.dtype)
            elif operand == "a":
                a = torch.randn(64, pitch, device=device, dtype=a.dtype)[:, :256]
            else:
                b = torch.randn(128, pitch, device=device, dtype=b.dtype)[:, :256].T
            return a, b

        torch._dynamo.reset()
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled = torch.compile(fn, dynamic=True)
            args = inputs(valid)
            self.assertEqual(compiled(*args), fn(*args))
            with self.assertRaisesRegex(
                Exception, "NoValidChoicesError|no valid choice"
            ):
                compiled(*inputs(invalid))
            self.assertEqual(compiled(*args), fn(*args))

    def test_symbolic_scalar_epilogue_stays_unfused(self, device):
        def fn(a, b):
            return (a @ b) * a.shape[0]

        torch._dynamo.reset()
        counters.clear()
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled = torch.compile(fn, dynamic=True)
            code = None
            for m in (64, 128):
                a = torch.randn(m, 256, device=device, dtype=torch.bfloat16)
                b = torch.randn(256, 128, device=device, dtype=torch.bfloat16)
                if code is None:
                    actual, code = run_and_get_code(compiled, a, b)
                else:
                    actual = compiled(a, b)
                self.assertEqual(actual, fn(a, b), atol=1e-1, rtol=1e-2)
        self.assertIn("_nvgemm_run(", "\n".join(code))
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_symbolic_reduction_group_stays_unfused(self, device):
        def fn(a, b):
            return (a @ b).sum(-1, keepdim=True)

        torch._dynamo.reset()
        counters.clear()
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled = torch.compile(fn, dynamic=True)
            code = None
            for n in (128, 256):
                a = torch.randn(64, 256, device=device, dtype=torch.bfloat16)
                b = torch.randn(256, n, device=device, dtype=torch.bfloat16)
                if code is None:
                    actual, code = run_and_get_code(compiled, a, b)
                else:
                    actual = compiled(a, b)
                self.assertEqual(actual, fn(a, b), atol=1e-2, rtol=1e-2)
                self.assertNotIn(
                    "'local_reduce': GemmReductionArguments", "\n".join(code)
                )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)


instantiate_device_type_tests(
    TestNVUniversalGemmDynamicShapeComments, globals(), only_for="cuda"
)


@unittest.skipIf(
    not ensure_nv_universal_gemm_available(),
    "Requires cutlass.operators",
)
@instantiate_parametrized_tests
class TestNVUniversalGemmLaunchContract(TestCase):
    """Boundary tests for guarded launch and operand requirements."""

    INT32_MAX = 2**31 - 1

    def _launch_ok(
        self,
        values,
        *,
        batch=None,
        clc=False,
        provider=None,
        workspace=0,
        offset=0,
        static=False,
    ):
        from cutlass.operators.providers.cutedsl.gemm.sm100_persistent import (
            PersistentDenseGemmOperator,
        )

        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )

        m, n, k = (
            values if static else (sympy.Symbol(name, integer=True) for name in "mnk")
        )
        lead = [] if batch is None else [batch]

        def layout(rows, cols, layout_offset=0):
            size = [*lead, rows, cols]
            stride = [rows * cols, cols, 1][-len(size) :]
            return ir.FixedLayout(
                torch.device("cuda"), torch.bfloat16, size, stride, layout_offset
            )

        operand = SimpleNamespace(
            ptr_alignment_bytes=16,
            stride=(*[None] * (len(lead) + 1), 1),
            divisibility=1,
        )
        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        caller.swap_ab = False
        caller.workspace_size = workspace
        caller.input_nodes = [
            ir.Buffer(name="a", layout=layout(m, k, offset)),
            ir.Buffer(name="b", layout=layout(k, n)),
        ]
        caller._kernel_layout = layout(m, n)
        metadata = SimpleNamespace(
            operands=SimpleNamespace(A=operand, B=operand, out=operand),
            design=SimpleNamespace(
                tile_shape=(64, 128, 64), cluster_shape=(1, 2, 1), use_2cta_mma=False
            ),
        )
        if provider is None:
            caller.kernel = object.__new__(PersistentDenseGemmOperator)
            caller.kernel._metadata = metadata
        else:
            caller.kernel = provider(metadata=metadata)
        caller.kernel.impl = SimpleNamespace(use_clc_dynamic_scheduler=clc)
        subs = {} if static else dict(zip((m, n, k), values, strict=True))
        with V.set_graph_handler(SimpleNamespace(unaligned_buffers=set())):
            return all(
                sympy.sympify(condition).xreplace(subs) is sympy.true
                for condition, _ in caller._guarded_requirements()
            )

    @parametrize("clc", (False, True))
    def test_grid_y_limit(self, clc):
        # ceil(N / 128) rounded up to cluster_n = 2 must stay <= 65535.
        self.assertTrue(self._launch_ok((64, 65534 * 128, 8), clc=clc))
        self.assertFalse(self._launch_ok((64, 65534 * 128 + 1, 8), clc=clc))
        self.assertFalse(self._launch_ok((64, 8388608, 8), clc=clc))

    def test_static_clc_grid_limit(self):
        # supports() accepts this and the launch fails with an invalid config.
        self.assertTrue(self._launch_ok((64, 65534 * 128, 8), clc=True, static=True))
        self.assertFalse(self._launch_ok((64, 8388608, 8), clc=True, static=True))

    def test_static_shapes_keep_static_scheduler_and_other_providers(self):
        # The static scheduler's grid is capped by occupancy; static shapes on
        # providers without a modeled grid keep relying on supports().
        self.assertTrue(self._launch_ok((64, 8388608, 8), static=True))
        self.assertTrue(self._launch_ok((64, 128, 8), batch=65536, static=True))
        self.assertTrue(
            self._launch_ok(
                (64, 8388608, 8), provider=SimpleNamespace, workspace=1, static=True
            )
        )

    def test_grid_z_limit(self):
        self.assertTrue(self._launch_ok((64, 128, 8), batch=65535))
        self.assertFalse(self._launch_ok((64, 128, 8), batch=65536))

    def test_clc_flattened_cluster_limit(self):
        # 300 M clusters x 1 N cluster x batch; only CLC flattens into grid z.
        self.assertTrue(self._launch_ok((64 * 300, 256, 8), batch=218, clc=True))
        self.assertFalse(self._launch_ok((64 * 300, 256, 8), batch=219, clc=True))
        self.assertTrue(self._launch_ok((64 * 300, 256, 8), batch=219, clc=False))

    def test_int32_dimension_limit(self):
        self.assertTrue(self._launch_ok((self.INT32_MAX, 1, 1)))
        self.assertFalse(self._launch_ok((self.INT32_MAX + 1, 1, 1)))

    def test_int32_element_span_limit(self):
        # A is (M, 8) with stride (8, 1): span (M - 1) * 8 + 7.
        self.assertTrue(self._launch_ok((2**28, 8, 8)))
        self.assertFalse(self._launch_ok((2**28 + 1, 8, 8)))

    def test_nonempty_problem(self):
        self.assertTrue(self._launch_ok((1, 128, 8)))
        for values in ((0, 128, 8), (64, 0, 8), (64, 128, 0)):
            self.assertFalse(self._launch_ok(values))

    def test_offset_alignment(self):
        # BF16: 8 elements are 16 bytes.
        self.assertTrue(self._launch_ok((64, 128, 8), offset=8))
        self.assertFalse(self._launch_ok((64, 128, 8), offset=1))

    def test_unaudited_symbolic_provider_or_workspace_declines(self):
        with self.assertRaisesRegex(ValueError, "no symbolic launch contract"):
            self._launch_ok((64, 128, 8), provider=SimpleNamespace)
        with self.assertRaisesRegex(ValueError, "no symbolic launch contract"):
            self._launch_ok((64, 128, 8), workspace=1)

    @parametrize("alignment", (4, 16, 32))
    def test_operand_base_alignment(self, alignment):
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

        constraint = SimpleNamespace(
            stride=None, divisibility=1, ptr_alignment_bytes=alignment
        )
        checks = NVUniversalGemmCaller._tensor_constraint_checks(
            [128], [1], constraint, torch.float8_e8m0fnu
        )
        if alignment > 16:
            with self.assertRaisesRegex(ValueError, "unsupported base alignment"):
                list(checks)
        else:
            self.assertTrue(all(condition is sympy.true for condition, _ in checks))

    @parametrize("alignment", (4, 16))
    def test_unaligned_scale_operand_declines(self, alignment):
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller

        matrix = SimpleNamespace(ptr_alignment_bytes=16)
        scale = SimpleNamespace(ptr_alignment_bytes=alignment)
        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.SCALED_GEMM
        caller.swap_ab = False
        caller.kernel = SimpleNamespace(
            metadata=SimpleNamespace(
                operands=SimpleNamespace(
                    A=SimpleNamespace(quantized=matrix, scale=scale),
                    B=SimpleNamespace(quantized=matrix, scale=scale),
                    out=matrix,
                )
            )
        )
        layout = ir.FixedLayout(torch.device("cuda"), torch.float8_e8m0fnu, [128], [1])
        caller.input_nodes = [
            ir.Buffer(name=name, layout=layout) for name in ("a", "b", "sa", "sb")
        ]
        caller._kernel_layout = layout
        with V.set_graph_handler(SimpleNamespace(unaligned_buffers={"sa"})):
            if alignment >= 16:
                with self.assertRaisesRegex(
                    ValueError, "base pointer violates alignment"
                ):
                    list(caller._operand_constraints())
            else:
                self.assertEqual(len(list(caller._operand_constraints())), 5)


@instantiate_parametrized_tests
class TestNVUniversalGemmOriginalGuardContracts(TestCase):
    @parametrize("mode", ("frozen", "size_oblivious"))
    @parametrize("proven", (False, True))
    def test_guards_require_existing_proof(self, mode, proven):
        import torch.fx.experimental._config as exp_config
        from torch._dynamo.source import LocalSource
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        env = ShapeEnv()
        size = env.create_symbol(256, LocalSource("size"), DimDynamic.DYNAMIC)
        sizevars = SizeVarAllocator(env)
        if proven:
            sizevars.guard_or_false(sympy.Eq(sympy.Mod(size, 8), 0))
        if mode == "frozen":
            env.freeze()
        before = len(env.guards)
        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        constraint = SimpleNamespace(
            stride=(None, 1), divisibility=8, ptr_alignment_bytes=16
        )
        caller._kernel_launch_checks = mock.Mock(return_value=[])
        caller._operand_constraints = mock.Mock(
            return_value=[([64, size], [size, 1], constraint, torch.bfloat16, 0)]
        )
        with (
            exp_config.patch(backed_size_oblivious=mode == "size_oblivious"),
            V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
        ):
            self.assertEqual(
                caller._check_guarded_requirements(install_guards=False), proven
            )
            if proven:
                caller._check_guarded_requirements(install_guards=True)
        self.assertEqual(len(env.guards), before)
        self.assertEqual(env.counter["ignored_backward_guard"], 0)

    def test_commit_after_freeze_explains_failure(self):
        from torch._dynamo.source import LocalSource
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        env = ShapeEnv()
        size = env.create_symbol(256, LocalSource("size"), DimDynamic.DYNAMIC)
        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        caller._kernel_launch_checks = mock.Mock(return_value=[])
        constraint = SimpleNamespace(
            stride=(None, 1), divisibility=8, ptr_alignment_bytes=16
        )
        caller._operand_constraints = mock.Mock(
            return_value=[([64, size], [size, 1], constraint, torch.bfloat16, 0)]
        )
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator(env))):
            self.assertTrue(caller._check_guarded_requirements(install_guards=False))
            env.freeze()
            with self.assertRaisesRegex(AssertionError, "before the ShapeEnv froze"):
                caller._check_guarded_requirements(install_guards=True)
        self.assertEqual(env.counter["ignored_backward_guard"], 0)

    @parametrize(
        "size,stride,expected,accepted",
        (
            ([64, 256], [256, 1], [None, 1], True),
            ([64, 256], [262, 1], [None, 1], False),
            ([64, 254], [256, 1], [None, 1], False),
            ([64, 256], [256, 1], [None, None, None, 1], False),
            ([64, 256], [256, 1], [None, None], False),
        ),
    )
    def test_invalid_constraint_is_filtered(self, size, stride, expected, accepted):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.sizevars import SizeVarAllocator

        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        constraint = SimpleNamespace(
            stride=expected, divisibility=8, ptr_alignment_bytes=16
        )
        caller._kernel_launch_checks = mock.Mock(return_value=[])
        caller._operand_constraints = mock.Mock(
            return_value=[(size, stride, constraint, torch.bfloat16, 0)]
        )
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())):
            self.assertEqual(
                caller._check_guarded_requirements(install_guards=False), accepted
            )

    @parametrize("provable", (False, True))
    def test_grouped_pointwise_geometry_requires_proof(self, provable):
        from torch._dynamo.source import LocalSource
        from torch._inductor.codegen.nv_universal_gemm.epilogue_lowering import (
            NVGemmEpilogueLowering,
        )
        from torch._inductor.ir import Pointwise
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        # The epilogue adds GEMM rows 2i and 2i + 1, so fusing it bakes in
        # M == 2 * out_m. Hints of 128 and 64 alone must not establish that.
        env = ShapeEnv()
        out_m = env.create_symbol(64, LocalSource("out_m"), DimDynamic.DYNAMIC)
        m = (
            2 * out_m
            if provable
            else env.create_symbol(128, LocalSource("m"), DimDynamic.DYNAMIC)
        )
        n = 128
        r0, r1 = sympy.symbols("r0 r1", integer=True, nonnegative=True)
        gemm = SimpleNamespace(get_size=lambda: (m, n), get_name=lambda: "gemm")
        buffer = SimpleNamespace(data=mock.Mock(spec=Pointwise, ranges=(out_m, n)))
        reads = [
            SimpleNamespace(name="gemm", index=2 * n * r0 + offset + r1)
            for offset in (0, n)
        ]
        node = SimpleNamespace(
            read_writes=SimpleNamespace(reads=reads, range_vars=(r0, r1))
        )
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator(env))):
            geometry = NVGemmEpilogueLowering._grouped_pointwise_geometry(
                gemm, buffer, node
            )
        if provable:
            self.assertEqual((geometry.group, geometry.axis), (2, 0))
        else:
            self.assertIsNone(geometry)
        self.assertEqual(env.guards, [])

    def test_epilogue_declines_symbolic_index_expr(self):
        from torch._inductor.kernel.gemm_epilogue_codegen import (
            GemmEpilogueCuteDSLOpOverrides,
        )

        with self.assertRaises(NotImplementedError):
            GemmEpilogueCuteDSLOpOverrides.index_expr(sympy.Symbol("s0"), torch.int64)

    def test_speculative_output_does_not_install_guards(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )

        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        caller._check_guarded_requirements = mock.Mock(return_value=True)
        buffer = SimpleNamespace(get_name=lambda: "cached")
        caller._cached_output_node = SimpleNamespace(data=SimpleNamespace(data=buffer))
        with V.set_graph_handler(SimpleNamespace(name_to_buffer={"cached": buffer})):
            self.assertIs(
                caller.output_node(install_guards=False), caller._cached_output_node
            )
            caller._check_guarded_requirements.assert_not_called()
            self.assertIs(caller.output_node(), caller._cached_output_node)
            caller._check_guarded_requirements.assert_called_once_with(
                install_guards=True
            )

    def test_guardless_alignment_check_does_not_install_guards(self):
        from torch._dynamo.source import LocalSource
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        env = ShapeEnv()
        size = env.create_symbol(256, LocalSource("size"), DimDynamic.DYNAMIC)
        sizevars = SizeVarAllocator(env)
        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        caller._kernel_launch_checks = mock.Mock(return_value=[])
        caller._operand_constraints = mock.Mock(
            return_value=[
                (
                    [64, size],
                    [size, 1],
                    SimpleNamespace(
                        stride=(None, 1), divisibility=8, ptr_alignment_bytes=16
                    ),
                    torch.bfloat16,
                    0,
                )
            ]
        )
        before = len(env.guards)
        with (
            V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
            mock.patch.object(
                sizevars, "guard_or_false", wraps=sizevars.guard_or_false
            ) as evaluate,
        ):
            self.assertTrue(caller._check_guarded_requirements(install_guards=False))
        evaluate.assert_any_call(sympy.Eq(sympy.Mod(size, 8), 0))
        self.assertEqual(len(env.guards), before)

    def test_considering_candidate_leaves_shape_env_unchanged(self):
        from torch._dynamo.source import LocalSource
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        env = ShapeEnv()
        size = env.create_symbol(64, LocalSource("size"), DimDynamic.DYNAMIC)
        stride = size - 63
        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        caller._kernel_launch_checks = mock.Mock(return_value=[])
        caller._operand_constraints = mock.Mock(
            return_value=[
                (
                    [64, 256],
                    [256, stride],
                    SimpleNamespace(
                        stride=(None, 1), divisibility=1, ptr_alignment_bytes=16
                    ),
                    torch.bfloat16,
                    0,
                )
            ]
        )

        def snapshot():
            return (
                len(env.guards),
                dict(env.replacements),
                dict(env.axioms),
                env._version_counter,
            )

        before = snapshot()
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator(env))):
            self.assertTrue(caller._check_guarded_requirements(install_guards=False))
            self.assertEqual(snapshot(), before)
            self.assertTrue(caller._check_guarded_requirements(install_guards=True))
        self.assertEqual(len(env.guards), before[0] + 1)
        self.assertEqual(env.replacements[size], 64)

    @parametrize("accepted", (False, True))
    def test_commitment_evaluates_alignment_directly(self, accepted):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )

        size = sympy.Symbol("size", integer=True, positive=True)
        condition = sympy.Eq(sympy.Mod(size, 8), 0)
        sizevars = SimpleNamespace(
            shape_env=SimpleNamespace(frozen=False),
            guard_or_false=mock.Mock(
                side_effect=lambda expr: True if expr is sympy.true else accepted
            ),
            optimization_hints=mock.Mock(
                side_effect=AssertionError(
                    "commitment must evaluate, not substitute hints"
                )
            ),
        )
        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        caller._kernel_launch_checks = mock.Mock(return_value=[])
        caller._operand_constraints = mock.Mock(
            return_value=[
                (
                    [64, size],
                    [size, 1],
                    SimpleNamespace(
                        stride=(None, 1), divisibility=8, ptr_alignment_bytes=16
                    ),
                    torch.bfloat16,
                    0,
                )
            ]
        )
        with V.set_graph_handler(SimpleNamespace(sizevars=sizevars)):
            if accepted:
                self.assertTrue(caller._check_guarded_requirements(install_guards=True))
            else:
                with self.assertRaisesRegex(
                    AssertionError, "extent violates alignment"
                ):
                    caller._check_guarded_requirements(install_guards=True)
        sizevars.guard_or_false.assert_any_call(condition)
        sizevars.optimization_hints.assert_not_called()

    def test_static_unbacked_alignment_proof_is_reused(self):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        env = ShapeEnv()
        size = 8 * env.create_unbacked_symint().node.expr
        sizevars = SizeVarAllocator(env)
        caller = object.__new__(NVUniversalGemmCaller)
        caller.variant = GemmVariant.GEMM
        caller._kernel_launch_checks = mock.Mock(return_value=[])
        caller._operand_constraints = mock.Mock(
            return_value=[
                (
                    [64, size],
                    [size, 1],
                    SimpleNamespace(
                        stride=(None, 1), divisibility=8, ptr_alignment_bytes=16
                    ),
                    torch.bfloat16,
                    0,
                )
            ]
        )
        with (
            V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
            mock.patch.object(
                sizevars,
                "optimization_hints",
                side_effect=AssertionError("static proofs do not require hints"),
            ),
        ):
            self.assertTrue(caller._check_guarded_requirements(install_guards=False))
            self.assertTrue(caller._check_guarded_requirements(install_guards=True))
        self.assertEqual(len(env.guards), 0)


@unittest.skipIf(
    not (ensure_nv_universal_gemm_available() and is_datacenter_blackwell_arch()),
    "NVIDIA Universal GEMM (cutlass.operators) library not available or not on Blackwell",
)
@instantiate_parametrized_tests
class TestNVUniversalGemmEpilogueFusion(TestCase):
    """Test cases for NVIDIA Universal GEMM epilogue fusion.

    Tests verify both correctness and that fusion actually occurs by examining
    generated code for epilogue markers. Benchmarks are mocked to make fusion
    decisions independent of GPU noise.
    """

    M, N, K = 512, 512, 512

    def _compile_and_check(self, fn, *args):
        torch._dynamo.reset()
        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "NVGEMM",
                    "nvgemm_max_profiling_configs": 2,
                    "force_disable_caches": True,
                }
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_fused_nodes",
                return_value=(1.0, ""),
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_codegened_module",
                return_value=(0.5, ""),
            ),
        ):
            result, code_list = run_and_get_code(torch.compile(fn), *args)
        code = "\n".join(code_list)
        epilogue_fused = EPILOGUE_FN_NAME in code and "EpilogueArguments" in code
        return result, code, epilogue_fused

    def _make_bf16_grouped_reduce_epilogue(self, axis, group, reduction):
        m, n, k = 128, 128, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.1

        def fn(a, b):
            result = a @ b
            grouped = (
                result.float().view(-1, group, n)
                if axis == 0
                else result.float().view(m, -1, group)
            )
            source, _, reduce_op = reduction.rpartition("_")
            if source == "square":
                grouped = grouped.square()
            elif source == "abs":
                grouped = grouped.abs()
            reduced = getattr(grouped, reduce_op)(1 if axis == 0 else -1)
            return torch.relu(result), reduced

        return fn, a, b

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_matmul_pointwise_epilogue_fusion(self, dtype):
        """Pointwise op (relu) is fused into the GEMM epilogue."""
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)

        def fn(a, b):
            return torch.relu(a @ b)

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        torch.testing.assert_close(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused, "pointwise op was NOT fused into epilogue")

    def test_matmul_multi_store_epilogue_fusion(self):
        a = torch.randn(self.M, self.K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(self.K, self.N, device="cuda", dtype=torch.bfloat16)

        def fn(a, b):
            result = (a @ b).float()
            return torch.relu(result), result + 1.0

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        self.assertIn("EpilogueArguments", code)
        self.assertIn("CuTeDSLEpilogueArguments", code)
        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused)
        self.assertIn("out_ptr1", code)

    def test_flex_gemm_pointwise_epilogue_fusion(self):
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)

        def fn(a, b):
            return flex_gemm(
                torch.mm,
                (a, b),
                torch.relu,
                kernel_options={"backend": "NVGEMM"},
            )

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        torch.testing.assert_close(result, torch.relu(a @ b), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused, "FlexGEMM body was NOT fused into epilogue")

    def test_flex_gemm_preserves_output_for_unfused_reduction(self):
        dtype = torch.bfloat16
        a = torch.randn(128, 64, device="cuda", dtype=dtype)
        b = torch.randn(64, 128, device="cuda", dtype=dtype)

        def fn(a, b):
            def epilogue(acc):
                grouped = acc.float().view(128, -1, 32)
                return acc.relu(), grouped.sum(-1)

            return flex_gemm(
                torch.mm,
                (a, b),
                epilogue,
                kernel_options={"backend": "NVGEMM"},
            )

        result, _, _ = self._compile_and_check(fn, a, b)
        expected = fn(a, b)
        torch.testing.assert_close(result[0], expected[0], atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(result[1], expected[1], atol=1e-1, rtol=1e-2)

    @parametrize("feeds_main", (False, True))
    def test_flex_gemm_grouped_n_reduce_epilogue_fusion(self, feeds_main):
        m, n, k, group = 128, 128, 64, 16
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        def epilogue(acc):
            grouped = acc.float().view(m, -1, group)
            sums = grouped.sum(-1, keepdim=True)
            if feeds_main:
                return (grouped / sums).reshape(m, n).to(torch.bfloat16)
            return torch.relu(acc), sums.squeeze(-1)

        def fn(a, b):
            return flex_gemm(
                torch.mm,
                (a, b),
                epilogue,
                kernel_options={"backend": "NVGEMM"},
            )

        result, code, _ = self._compile_and_check(fn, a, b)
        self.assertEqual(result, epilogue(a @ b))
        self.assertIn("VendoredDenseGemmEFCOperator", code)
        self.assertIn("group=16", code)
        self.assertIn(f"feeds_main={feeds_main}", code)

    @parametrize(
        "case",
        (
            (1, 4, "sum"),
            (1, 16, "mean"),
            (1, 16, "prod"),
            (1, 16, "amax"),
            (1, 16, "amin"),
            (1, 16, "square_mean"),
            (1, 64, "abs_amax"),
            (0, 2, "sum"),
            (0, 16, "mean"),
            (0, 16, "prod"),
            (0, 16, "amax"),
            (0, 16, "amin"),
            (0, 16, "square_mean"),
            (0, 64, "abs_amax"),
        ),
        name_fn=lambda case: f"axis_{case[0]}_group_{case[1]}_{case[2]}",
    )
    def test_bf16_grouped_reduce_epilogue_fusion(self, case):
        axis, group, reduction = case
        fn, a, b = self._make_bf16_grouped_reduce_epilogue(axis, group, reduction)

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        if not epilogue_fused:
            self.assertEqual(case, (1, 64, "abs_amax"))
            self.assertNotIn("has_epilogue=True", code)
            return
        if f"axis={axis}" not in code:
            self.assertEqual(case, (1, 64, "abs_amax"))
            self.assertIn("has_epilogue=True", code)
            return
        self.assertIn("VendoredDenseGemmEFCOperator", code)
        self.assertIn(f"axis={axis}", code)
        self.assertIn(f"group={group}", code)
        self.assertIn("reduction_type=None", code)
        self.assertIn("source_fn=None", code)
        self.assertNotIn("_LOCAL_REDUCE_SOURCE_FN_SRC", code)
        if axis == 0 or group > 32:
            self.assertIn("_LOCAL_REDUCE_COMBINE_FN_SRC", code)

    @parametrize(
        "axis_group",
        ((1, 16), (1, 32), (1, 64)),
    )
    def test_bf16_grouped_reduce_epilogue_fusion_swap_ab(self, axis_group):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import (
            NVUniversalGemmScheduling,
        )

        axis, group = axis_group
        m, n, k = 512, 256, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.1

        def fn(a, b):
            result = a @ b
            grouped = (
                result.float().view(-1, group, n)
                if axis == 0
                else result.float().view(m, -1, group)
            )
            dim = 1 if axis == 0 else -1
            reduced = (
                (grouped.abs().amax(dim) + 1.0).sqrt()
                if axis == 0 and group == 128
                else grouped.mean(dim)
            )
            return torch.relu(result), reduced

        benchmarked_orientations = set()

        def is_target(caller):
            min_tile_shape = (group, 0) if axis == 0 else (0, group)
            return (
                caller.swap_ab
                and caller.supports_epilogue_fusion
                and NVUniversalGemmScheduling._supports_reduction_layout(
                    caller, min_tile_shape
                )
            )

        def benchmark(caller, *args, **kwargs):
            benchmarked_orientations.add(caller.swap_ab)
            return 0.1 if is_target(caller) else 1.0

        def best_epilogue_choice(ir_node, **kwargs):
            return next(
                choice
                for choice in ir_node._choices
                if isinstance(choice, NVUniversalGemmCaller) and is_target(choice)
            )

        torch._dynamo.reset()
        with (
            config.patch(
                _nvgemm_config(
                    nvgemm_swap_ab=True,
                    nvgemm_max_profiling_configs=1,
                    compile_threads=1,
                    force_disable_caches=True,
                )
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_fused_nodes",
                return_value=(1.0, ""),
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_codegened_module",
                return_value=(0.5, ""),
            ),
            mock.patch.object(
                NVUniversalGemmCaller, "benchmark", autospec=True, side_effect=benchmark
            ),
            mock.patch.object(
                NVUniversalGemmScheduling,
                "_best_nvgemm_choice",
                side_effect=best_epilogue_choice,
            ),
        ):
            result, code_list = run_and_get_code(torch.compile(fn), a, b)

        code = "\n".join(code_list)
        expected = fn(a, b)
        self.assertEqual(result, expected, atol=1e-2, rtol=1e-2)
        self.assertEqual(result[1].stride(), expected[1].stride())
        result[1].view(-1)
        self.assertIn("VendoredDenseGemmEFCOperator", code)
        self.assertIn("swap_ab=True", code)
        self.assertIn(f"axis={1 - axis}", code)
        self.assertIn(f"group={group}", code)
        self.assertEqual(benchmarked_orientations, {False, True})
        self.assertIn("_LOCAL_REDUCE_COMBINE_FN_SRC", code)
        if axis == 0 and group == 128:
            self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)

    @parametrize(
        "case",
        (
            (0, 16, True),
            (0, 32, False),
            (0, 64, False),
            (1, 16, True),
            (1, 64, True),
        ),
    )
    def test_bf16_grouped_reduce_swap_ab_dense_2cta_layouts(self, case):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            NVUniversalGemmKernelWrapper,
        )

        axis, group, expect_swapped_2cta = case
        m, n, k = 64, 4096, 512
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.1

        def fn(a, b):
            result = a @ b
            grouped = (
                result.float().view(-1, group, n)
                if axis == 0
                else result.float().view(m, -1, group)
            )
            return torch.relu(result), grouped.mean(1 if axis == 0 else -1)

        def benchmark(caller, *args, **kwargs):
            physical_axis = 1 - axis
            per_cta_extent = caller.kernel.metadata.design.tile_shape[physical_axis]
            if physical_axis == 0 and caller.kernel.metadata.design.use_2cta_mma:
                per_cta_extent //= 2
            is_target = (
                caller.swap_ab
                and caller.supports_epilogue_fusion
                and caller.kernel.metadata.design.use_2cta_mma
                and group <= per_cta_extent
            )
            return 0.1 if is_target else 1.0

        original_run = NVUniversalGemmKernelWrapper.run

        def run(kernel, a, b, out, reduced, **kwargs):
            reduced.fill_(float("nan"))
            return original_run(kernel, a, b, out, reduced, **kwargs)

        torch._dynamo.reset()
        with (
            config.patch(
                _nvgemm_config(
                    nvgemm_swap_ab=True,
                    nvgemm_max_profiling_configs=1,
                    compile_threads=1,
                    force_disable_caches=True,
                )
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_fused_nodes",
                return_value=(1.0, ""),
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_codegened_module",
                return_value=(0.5, ""),
            ),
            mock.patch.object(
                NVUniversalGemmCaller, "benchmark", autospec=True, side_effect=benchmark
            ),
            mock.patch.object(NVUniversalGemmKernelWrapper, "run", new=run),
        ):
            result, code_list = run_and_get_code(torch.compile(fn), a, b)

        code = "\n".join(code_list)
        self.assertEqual(result, fn(a, b), atol=2e-2, rtol=2e-2)
        self.assertIn("VendoredDenseGemmEFCOperator", code)
        self.assertEqual("2cta" in code and "swap_ab=True" in code, expect_swapped_2cta)
        selected_axis = 1 - axis if "swap_ab=True" in code else axis
        self.assertIn(f"axis={selected_axis}", code)
        self.assertIn(f"group={group}", code)

    def test_bf16_grouped_m_reduce_finalizes_after_cross_warp_combine(self):
        m, n, k, group = 128, 128, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.1

        def fn(a, b):
            result = a @ b
            grouped = result.float().view(-1, group, n)
            reduced = (grouped.abs().amax(1) + 1.0).sqrt()
            return torch.relu(result), reduced

        result, code, _ = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertIn("_LOCAL_REDUCE_COMBINE_FN_SRC", code)
        self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)
        self.assertIn("group=64", code)

    def test_bf16_grouped_n_reduce_post_op_feeds_main(self):
        m, n, k, group = 128, 128, 64, 4
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.1

        def fn(a, b):
            result = a @ b
            grouped = result.float().view(m, -1, group)
            mean = grouped.sum(-1, keepdim=True) / group
            return (grouped - mean).reshape(m, n)

        result, code, _ = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertIn("feeds_main=True", code)
        self.assertNotIn("_LOCAL_REDUCE_CONSUMER_FINALIZER_FN_SRC", code)

    def test_bf16_grouped_n_reduce_raw_feed_and_finalized_output(self):
        m, n, k, group = 128, 128, 64, 4
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.1

        def fn(a, b):
            result = a @ b
            grouped = result.float().view(m, -1, group)
            sums = grouped.sum(-1, keepdim=True)
            means = sums / group
            return (grouped - sums).reshape(m, n), means

        result, code, _ = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertIn("feeds_main=True", code)
        self.assertNotIn("_LOCAL_REDUCE_CONSUMER_FINALIZER_FN_SRC", code)
        self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)

    def test_bf16_grouped_m_mean_feeds_main_before_output_finalizer(self):
        m, n, k, group = 128, 64, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.1

        def fn(a, b):
            result = a @ b
            grouped = result.float().view(-1, group, n)
            means = grouped.square().mean(1, keepdim=True)
            roots = means.sqrt()
            centered = result.float() - means.expand(-1, group, -1).reshape(m, n)
            return centered, roots

        result, code, _ = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertIn("_LOCAL_REDUCE_CONSUMER_FINALIZER_FN_SRC", code)
        self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)

    def test_bf16_grouped_n_mean_feeds_main_before_output_finalizer(self):
        m, n, k, group = 128, 128, 64, 4
        a = torch.rand(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        b = torch.rand(k, n, device="cuda", dtype=torch.bfloat16) * 0.1

        def fn(a, b):
            result = a @ b
            grouped = result.float().view(m, -1, group)
            means = grouped.mean(-1, keepdim=True)
            roots = means.sqrt()
            return (grouped - means).reshape(m, n), roots

        result, code, _ = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertIn("_LOCAL_REDUCE_CONSUMER_FINALIZER_FN_SRC", code)
        self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)

    def test_bf16_grouped_n_composite_reduction_defers(self):
        m, n, k, group = 128, 64, 64, 4
        a = torch.rand(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(k, n, device="cuda", dtype=torch.bfloat16)

        def fn(a, b):
            result = a @ b
            grouped = result.float().view(m, -1, group)
            scale = grouped.sum(-1) + grouped.amax(-1)
            return (
                torch.relu(result),
                (grouped / scale.unsqueeze(-1)).view(m, n),
                scale,
            )

        result, code, _ = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=2e-2, rtol=2e-2)
        self.assertNotIn("cute.ReductionOp.ADD", code)
        self.assertNotIn("cute.ReductionOp.MAX", code)

    def test_bf16_grouped_n_distinct_reduction_consumers(self):
        m, n, k, group = 128, 64, 64, 4
        a = torch.rand(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(k, n, device="cuda", dtype=torch.bfloat16)

        def fn(a, b):
            result = a @ b
            grouped = result.float().view(m, -1, group)
            sums = grouped.sum(-1, keepdim=True)
            maxima = grouped.amax(-1, keepdim=True)
            return (grouped - sums).reshape(m, n), (grouped - maxima).reshape(m, n)

        result, _, _ = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=2e-2, rtol=2e-2)

    def test_scaled_mm_grouped_n_composite_reduction_defers(self):
        m, n, k, group = 128, 128, 512, 4
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.float().view(m, -1, group)
            magnitude = grouped.abs()
            scale = magnitude.sum(-1) + magnitude.amax(-1) + 1.0
            return (
                torch.relu(result),
                (grouped / scale.unsqueeze(-1)).view(m, n),
                scale,
            )

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        self.assertEqual(result, fn(a, b, scale_a, scale_b), atol=2e-2, rtol=2e-2)
        self.assertNotIn("cute.ReductionOp.ADD", code)
        self.assertNotIn("cute.ReductionOp.MAX", code)

    def test_scaled_mm_grouped_m_reduce_finalizes_after_cross_warp_combine(self):
        m, n, k, group = 128, 128, 512, 64
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.float().view(-1, group, n)
            reduced = (grouped.abs().amax(1) + 1.0).sqrt()
            return result, reduced

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        self.assertEqual(result, fn(a, b, scale_a, scale_b), atol=1e-2, rtol=1e-2)
        self.assertIn("_LOCAL_REDUCE_COMBINE_FN_SRC", code)
        self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)
        self.assertIn("group=64", code)

    @parametrize("operation", ("mul", "sigmoid", "gelu"))
    def test_scaled_mm_pointwise_epilogue_fusion(self, operation):
        """Unary pointwise op is fused into an NVFP4 scaled GEMM epilogue."""
        m, n, k = self.M, self.N, self.K
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            if operation == "sigmoid":
                return torch.sigmoid(result)
            if operation == "gelu":
                return torch.nn.functional.gelu(result)
            return result * 0.5

        result, code, epilogue_fused = self._compile_and_check(
            fn, a, b, scale_a, scale_b
        )
        self.assertIn("CuTeDSLEpilogueArguments", code)
        torch.testing.assert_close(result, fn(a, b, scale_a, scale_b), equal_nan=True)
        self.assertTrue(
            epilogue_fused, f"{operation} was NOT fused into scaled epilogue"
        )

    @parametrize("nonpointwise_consumer", (False, True))
    def test_scaled_mm_output_scale_consumer_boundary(self, nonpointwise_consumer):
        m, n, k = self.M, self.N, self.K
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        output_scale = torch.rand((), device="cuda")

        def fn(a, b, scale_a, scale_b, output_scale):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            result = torch.relu(result * output_scale)
            return result.sum() if nonpointwise_consumer else result

        counters["inductor"]["scaled_mm_output_scale_fused"] = 0
        result, code, epilogue_fused = self._compile_and_check(
            fn, a, b, scale_a, scale_b, output_scale
        )
        reference = fn(a, b, scale_a, scale_b, output_scale)
        if nonpointwise_consumer:
            torch.testing.assert_close(
                result, reference, equal_nan=True, atol=0, rtol=0
            )
        else:
            torch.testing.assert_close(
                result, reference, equal_nan=True, atol=0, rtol=1e-2
            )
        expected_folds = int(nonpointwise_consumer)
        self.assertEqual(
            counters["inductor"]["scaled_mm_output_scale_fused"], expected_folds
        )
        if nonpointwise_consumer:
            self.assertIn("output_scale=", code)
        else:
            self.assertIn("CuTeDSLEpilogueArguments", code)
            self.assertTrue(epilogue_fused)

    def test_matmul_single_store_epilogue_chain(self):
        a = torch.randn(self.M, self.K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(self.K, self.N, device="cuda", dtype=torch.bfloat16)

        def fn(a, b):
            return torch.relu((a @ b).float()) + 1.0

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused)
        self.assertNotIn("out_ptr1", code)

    def test_scaled_mm_multi_store_epilogue_fusion(self):
        m, n, k = self.M, self.N, self.K
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            result_fp32 = result.float()
            return result, torch.relu(result_fp32), result_fp32 * 0.5

        result, code, epilogue_fused = self._compile_and_check(
            fn, a, b, scale_a, scale_b
        )
        expected = fn(a, b, scale_a, scale_b)
        self.assertEqual(result, expected)
        self.assertTrue(epilogue_fused)
        self.assertIn("out_ptr1", code)
        self.assertIn("out_ptr2", code)

    def test_scaled_mm_large_epilogue_fusion(self):
        m, n, k = self.M, self.N, self.K
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)
        biases = tuple(
            torch.randn(n, device="cuda", dtype=torch.bfloat16) for _ in range(5)
        )

        def fn(a, b, scale_a, scale_b, *biases):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            values = tuple(result + bias for bias in biases)
            return result, *values

        result, code, epilogue_fused = self._compile_and_check(
            fn, a, b, scale_a, scale_b, *biases
        )
        self.assertEqual(result, fn(a, b, scale_a, scale_b, *biases))
        self.assertTrue(epilogue_fused)
        for index in range(1, 6):
            self.assertIn(f"out_ptr{index}", code)

    @parametrize(
        "case",
        (
            ((((M, N), torch.bfloat16),), True),
            ((((N,), torch.bfloat16),), True),
            ((((1, N), torch.bfloat16),), True),
            ((((M, 1), torch.bfloat16),), True),
            ((((N,), torch.bfloat16), ((M, 1), torch.bfloat16)), True),
            ((((N,), torch.float32),), True),
        ),
        name_fn=lambda case: "_and_".join(
            f"{'x'.join(map(str, sh))}_{dtype_name(dt)}" for sh, dt in case[0]
        ),
    )
    def test_scaled_mm_broadcast_epilogue_fusion(self, case):
        bias_specs, expected_fused = case
        m, n, k = self.M, self.N, self.K
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        biases = tuple(
            torch.randn(shape, device="cuda", dtype=dtype)
            for shape, dtype in bias_specs
        )

        def fn(a, b, scale_a, scale_b, *biases):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            for bias in biases:
                result = result + bias
            return torch.relu(result)

        result, code, epilogue_fused = self._compile_and_check(
            fn, a, b, scale_a, scale_b, *biases
        )
        self.assertEqual(epilogue_fused, expected_fused)
        # Random packed FP4 operands can produce NaNs in the reference GEMM.
        torch.testing.assert_close(
            result, fn(a, b, scale_a, scale_b, *biases), equal_nan=True
        )

    @parametrize("bias_shape", ((1,), (1, 1)))
    def test_scaled_mm_unit_dim_broadcast_epilogue_fusion(self, bias_shape):
        m, n, k = 1, 128, self.K
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        bias = torch.randn(bias_shape, device="cuda", dtype=torch.bfloat16)

        def fn(a, b, scale_a, scale_b, bias):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            return torch.relu(result + bias)

        result, _, epilogue_fused = self._compile_and_check(
            fn, a, b, scale_a, scale_b, bias
        )
        self.assertTrue(epilogue_fused)
        self.assertEqual(result, fn(a, b, scale_a, scale_b, bias))

    @parametrize(
        "case",
        (
            (0, "sum", 4),
            (0, "mean", 4),
            (0, "prod", 4),
            (0, "amax", 4),
            (0, "amin", 4),
            (0, "sum", 8),
            (0, "mean", 8),
            (0, "prod", 8),
            (0, "amax", 8),
            (0, "amin", 8),
            (0, "sum", 16),
            (0, "mean", 16),
            (0, "prod", 16),
            (0, "amax", 16),
            (0, "amin", 16),
            (1, "sum", 32),
            (1, "mean", 32),
            (1, "prod", 32),
            (1, "amax", 32),
            (1, "amin", 32),
            (1, "sum", 64),
            (1, "mean", 64),
            (1, "prod", 64),
            (1, "amax", 64),
            (1, "amin", 64),
        ),
        name_fn=lambda case: f"axis_{case[0]}_{case[1]}_group_{case[2]}",
    )
    def test_scaled_mm_grouped_reduce_fusion(self, case):
        axis, reduction, group = case
        m, n, k = 128, 256 if group > 32 else 128, 512
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = (
                result.float().view(-1, group, n)
                if axis == 0
                else result.float().view(m, -1, group)
            )
            dim = 1 if axis == 0 else -1
            if reduction == "sum":
                reduced = grouped.sum(dim)
            elif reduction == "mean":
                reduced = grouped.mean(dim)
            elif reduction == "prod":
                reduced = grouped.prod(dim)
            elif reduction == "amax":
                reduced = grouped.amax(dim)
            else:
                reduced = grouped.amin(dim)
            return result, reduced

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        expected = fn(a, b, scale_a, scale_b)
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])
        self.assertIn("output=", code)

        if case == (1, "sum", 32):
            if not has_triton_reduction_ordering():
                self.skipTest("requires INNER_TREE Triton")
            with config.patch({"numerics": "strict"}):
                _, strict_code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
            self.assertNotIn("'local_reduce': GemmReductionArguments", strict_code)
            self.assertIn("ReductionOrdering.INNER_TREE", strict_code)

    def test_scaled_mm_grouped_reduce_shared_sum_not_folded(self):
        m, n, k, group = 128, 128, 512, 32
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.float().view(m, -1, group)
            summed = grouped.sum(-1)
            return summed / group, summed

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        expected = fn(a, b, scale_a, scale_b)
        self.assertEqual(result, expected)
        self.assertNotIn("'local_reduce_type': 'mean'", code)

    def test_scaled_mm_grouped_reduce_sum_then_div_fusion(self):
        m, n, k, group = 128, 128, 512, 32
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.float().view(m, -1, group)
            summed = grouped.sum(-1)
            return summed / group

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        self.assertEqual(result, fn(a, b, scale_a, scale_b))
        self.assertIn("VendoredDenseBlockScaledGemmEFC", code)
        self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)

    @parametrize(
        "axis_group",
        ((0, 64), (0, 128), (1, 16), (1, 32), (1, 64), (1, 128)),
    )
    def test_scaled_mm_grouped_reduce_swap_ab_defers_efc(self, axis_group):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            NVUniversalGemmCaller,
        )

        axis, group = axis_group
        m, n, k = 512, 256, 512
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = (
                result.float().view(-1, group, n)
                if axis == 0
                else result.float().view(m, -1, group)
            )
            return torch.relu(result), grouped.mean(1 if axis == 0 else -1)

        benchmarked_orientations = set()

        def benchmark(caller, *args, **kwargs):
            benchmarked_orientations.add(caller.swap_ab)
            is_target = caller.swap_ab and not caller.supports_epilogue_fusion
            return 0.1 if is_target else 1.0

        torch._dynamo.reset()
        with (
            config.patch(
                _nvgemm_config(
                    epilogue_fusion=False,
                    nvgemm_swap_ab=True,
                    nvgemm_max_profiling_configs=1,
                    compile_threads=1,
                    force_disable_caches=True,
                )
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_fused_nodes",
                return_value=(1.0, ""),
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_codegened_module",
                return_value=(0.5, ""),
            ),
            mock.patch.object(
                NVUniversalGemmCaller, "benchmark", autospec=True, side_effect=benchmark
            ),
        ):
            result, code_list = run_and_get_code(
                torch.compile(fn), a, b, scale_a, scale_b
            )

        code = "\n".join(code_list)
        expected = fn(a, b, scale_a, scale_b)
        self.assertEqual(result, expected, atol=2e-2, rtol=2e-2)
        self.assertEqual(result[1].stride(), expected[1].stride())
        result[1].view(-1)
        self.assertIn("swap_ab=True", code)
        self.assertNotIn("VendoredDenseBlockScaledGemmEFC", code)
        self.assertEqual(benchmarked_orientations, {False, True})

    def test_scaled_mm_grouped_reduce_source_fusion(self):
        m, n, k, group = 128, 128, 512, 32
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.float().view(m, -1, group)
            return torch.relu(result), grouped.square().mean(-1)

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        expected = fn(a, b, scale_a, scale_b)
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])
        self.assertIn("output=", code)
        self.assertNotIn("_LOCAL_REDUCE_SOURCE_FN_SRC", code)
        self.assertIn("reduction_type=None", code)
        self.assertIn("source_fn=None", code)
        self.assertIn(" * ", code)

    @config.patch(emulate_precision_casts=True)
    def test_scaled_mm_grouped_reduce_rejects_intermediate_fp16(self):
        m, n, k, group = 128, 128, 512, 32
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.half().float().view(m, -1, group)
            return torch.relu(result), grouped.square().mean(-1)

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        self.assertEqual(result, fn(a, b, scale_a, scale_b))
        self.assertNotIn("'local_reduce': GemmReductionArguments", code)

    def test_scaled_mm_grouped_reduce_feeds_main(self):
        m, n, k, group = 128, 128, 512, 4
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.float().view(-1, group, n)
            mean = (grouped.sum(1, keepdim=True) / group).expand(-1, group, -1)
            return result.float() - mean.reshape(m, n)

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        self.assertEqual(result, fn(a, b, scale_a, scale_b))
        self.assertIn("feeds_main=True", code)
        self.assertNotIn("_LOCAL_REDUCE_CONSUMER_FINALIZER_FN_SRC", code)

    def test_scaled_mm_grouped_reduce_raw_feed_and_finalized_output(self):
        m, n, k, group = 128, 128, 512, 4
        packed_k = k // 2
        a = _create_tensor_with_layout(
            "contiguous", m, packed_k, torch.float4_e2m1fn_x2
        )
        b = torch.randint(0, 256, (n, packed_k), device="cuda", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        b = b.T
        padded_k_blocks = _round_up(ceildiv(k, 16), 4)
        scale_a = torch.rand(_round_up(m, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )
        scale_b = torch.rand(_round_up(n, 128) * padded_k_blocks, device="cuda").to(
            torch.float8_e4m3fn
        )

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.float().view(-1, group, n)
            sums = grouped.sum(1, keepdim=True)
            means = sums / group
            return result.float() - sums.expand(-1, group, -1).reshape(m, n), means

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        self.assertEqual(result, fn(a, b, scale_a, scale_b))
        self.assertIn("feeds_main=True", code)
        self.assertNotIn("_LOCAL_REDUCE_CONSUMER_FINALIZER_FN_SRC", code)
        self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)

    def test_scaled_mm_grouped_n_mean_feeds_main_before_output_finalizer(self):
        m, n, k, group = 128, 128, 512, 4
        a, b, scale_a, scale_b = _make_nvfp4_scaled_mm_inputs(m, n, k)

        def fn(a, b, scale_a, scale_b):
            result = torch._scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )
            grouped = result.float().view(m, -1, group)
            means = grouped.square().mean(-1, keepdim=True)
            roots = means.sqrt()
            centered = (grouped - means).reshape(m, n)
            return centered, roots

        result, code, _ = self._compile_and_check(fn, a, b, scale_a, scale_b)
        self.assertEqual(result, fn(a, b, scale_a, scale_b))
        self.assertIn("_LOCAL_REDUCE_CONSUMER_FINALIZER_FN_SRC", code)
        self.assertIn("_LOCAL_REDUCE_FINALIZER_FN_SRC", code)

    def test_matmul_add_relu_chained(self):
        """Multi-op pointwise chain (a@b + bias → relu) collapses to one
        ComputedBuffer and is fused as a single epilogue."""
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)
        bias = torch.randn(self.M, self.N, device="cuda", dtype=dtype)

        def fn(a, b, bias):
            return torch.relu((a @ b) + bias)

        result, code, epilogue_fused = self._compile_and_check(fn, a, b, bias)
        torch.testing.assert_close(result, fn(a, b, bias), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused, "bias+relu chain was NOT fused into epilogue")

    def test_matmul_cast_dtype(self):
        """Output-dtype cast in the epilogue."""
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)

        def fn(a, b):
            return (a @ b).to(torch.float32)

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        torch.testing.assert_close(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused, "dtype cast was NOT fused into epilogue")

    def test_plain_matmul_no_epilogue(self):
        """Test that plain matmul does NOT produce epilogue fusion markers."""
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)

        def fn(a, b):
            return a @ b

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        torch.testing.assert_close(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertFalse(
            epilogue_fused, "plain matmul should NOT have epilogue fusion markers"
        )

    @unittest.skip(
        "Disabled due to CI failures; see "
        "https://github.com/pytorch/pytorch/issues/190235"
    )
    def test_reduction_not_fused(self):
        """Test that reductions after GEMM are NOT fused into the epilogue."""
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)

        def fn(a, b):
            return (a @ b).sum(dim=-1)

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        expected = fn(a, b)
        torch.testing.assert_close(
            result.float(), expected.float(), atol=5e-2, rtol=5e-2
        )
        self.assertFalse(
            epilogue_fused,
            "reduction after GEMM should NOT be fused into NVGEMM epilogue",
        )

    def test_epilogue_fusion_eliminates_intermediate(self):
        """Verify that epilogue fusion eliminates the intermediate GEMM buffer.

        When relu is fused, the GEMM output should not be allocated separately.
        The fused kernel writes directly to the final output. We check that
        only one output buffer is allocated for the fused kernel, not two
        (one for GEMM + one for relu)."""
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)

        def fn(a, b):
            return torch.relu(a @ b)

        result, code, epilogue_fused = self._compile_and_check(fn, a, b)
        torch.testing.assert_close(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused, "relu was NOT fused into epilogue")
        # The fused kernel's main function should take exactly 3 positional
        # params (in_ptr0, in_ptr1, out_ptr0) plus stream. No extra intermediate.
        for line in code.split("\n"):
            if "_main(" in line and "def " in line and "nv_universal_gemm" in line:
                self.assertIn(
                    "in_ptr0, in_ptr1, out_ptr0, stream=None",
                    line,
                    lambda msg: f"{msg}\nUnexpected kernel signature: {line.strip()}",
                )

    def test_epilogue_with_aux_input(self):
        """Epilogue that reads an auxiliary tensor (bias) gets it as a kernel arg."""
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)
        bias = torch.randn(self.M, self.N, device="cuda", dtype=dtype)

        def fn(a, b, bias):
            return torch.relu((a @ b) + bias)

        result, code, epilogue_fused = self._compile_and_check(fn, a, b, bias)
        torch.testing.assert_close(result, fn(a, b, bias), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused, "bias+relu was NOT fused into epilogue")

    def test_epilogue_with_remapped_aux_input_falls_back(self):
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)
        bias = torch.randn(self.N, self.M, device="cuda", dtype=dtype)

        def fn(a, b, bias):
            return (a @ b).float() + bias.T

        result, code, epilogue_fused = self._compile_and_check(fn, a, b, bias)
        self.assertEqual(result, fn(a, b, bias), atol=1e-2, rtol=1e-2)
        self.assertFalse(epilogue_fused)
        self.assertIn("triton_poi", code)

    @parametrize(
        "bias_shape",
        ((N,), (1, N), (M, 1)),
        name_fn=lambda shape: "x".join(map(str, shape)),
    )
    def test_epilogue_with_broadcast_aux_input(self, bias_shape):
        dtype = torch.bfloat16
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.K, self.N, device="cuda", dtype=dtype)
        bias = torch.randn(bias_shape, device="cuda", dtype=dtype)

        def fn(a, b, bias):
            return torch.relu((a @ b) + bias)

        result, code, epilogue_fused = self._compile_and_check(fn, a, b, bias)
        torch.testing.assert_close(result, fn(a, b, bias), atol=1e-2, rtol=1e-2)
        self.assertTrue(epilogue_fused, "broadcast bias+relu was not fused")

    def test_efc_disk_cache_round_trip(self):
        """Verify that EFC kernel compiled artifacts can be serialized to disk
        and reloaded correctly.

        EFC kernels produce a closure-wrapped compiled_obj. The disk cache
        unwraps the inner JIT function for serialization and rewraps it on
        reload. This test compiles an EFC kernel, round-trips through disk
        cache, and verifies the reloaded artifact produces correct results."""
        from torch._inductor.codegen.nv_universal_gemm.kernel_cache import (
            _get_kernel_cache,
        )
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _rewrap_efc_compiled_obj,
            _unwrap_efc_compiled_obj,
        )
        from torch._inductor.runtime.cutedsl_cache import disk_cache_get, disk_cache_set

        cache = _get_kernel_cache()
        efc_kernel = None
        for name, k in cache.items():
            if (
                "EFC" in name
                and "ABFloat16" in name
                and "outBFloat16" in name
                and "ttt" in name
            ):
                efc_kernel = k
                break
        if efc_kernel is None:
            self.skipTest("No matching EFC kernel found in cache")

        import cutlass.operators
        from cutlass.operators.artifact import CompiledArtifact

        a = torch.randn(self.M, self.K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(self.K, self.N, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(self.M, self.N, device="cuda", dtype=torch.bfloat16)

        args = cutlass.operators.arguments.GemmArguments(
            a, b, out, accumulator_type=torch.float32
        )
        artifact = efc_kernel.compile(args)

        # Unwrap, serialize, reload, rewrap
        inner = _unwrap_efc_compiled_obj(artifact.compiled_obj)
        self.assertNotEqual(
            type(inner).__name__,
            "function",
            "unwrap should extract the JIT function, not the closure",
        )

        test_cache: dict = {}
        disk_cache_set(test_cache, "/tmp/test_efc_rt.py", ("efc",), ("key",), inner, 0)
        loaded = disk_cache_get({}, "/tmp/test_efc_rt.py", ("efc",), ("key",), 0)
        self.assertIsNotNone(loaded, "disk_cache_get returned None")

        rewrapped = _rewrap_efc_compiled_obj(loaded, efc_kernel)
        reloaded_artifact = CompiledArtifact(
            rewrapped, efc_kernel, artifact.compiled_for
        )

        # Run with reloaded artifact and verify correctness
        out2 = torch.empty(self.M, self.N, device="cuda", dtype=torch.bfloat16)
        args2 = cutlass.operators.arguments.GemmArguments(
            a, b, out2, accumulator_type=torch.float32
        )
        efc_kernel.run(
            args2,
            reloaded_artifact,
            stream=torch.cuda.current_stream(),
            workspace=None,
            assume_supported_args=True,
        )
        torch.cuda.synchronize()
        expected = a.float() @ b.float()
        torch.testing.assert_close(out2.float(), expected, atol=1e-2, rtol=1e-2)

    def test_workspace_runtime_integration(self):
        """Exercise a fused NVGEMM's nonzero workspace through autotuning."""
        import cutlass.operators
        from cutlass.operators.workspace import AllocationRequirement

        from torch._inductor.codegen.cuda_combined_scheduling import (
            CUDACombinedScheduling,
        )

        a = torch.randn(self.M, self.K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(self.K, self.N, device="cuda", dtype=torch.bfloat16)

        def fn(a, b):
            return torch.relu(a @ b)

        bench_results: list[tuple[float, str]] = []
        orig_bench = CUDACombinedScheduling._benchmark_nvgemm_module

        def capturing_bench(self, module):
            ms, path = orig_bench(self, module)
            bench_results.append((ms, path))
            return ms, path

        torch._dynamo.reset()
        with (
            patch.object(
                cutlass.operators.Operator,
                "get_workspace_size",
                lambda self, args: AllocationRequirement(
                    size_bytes=4096, ptr_alignment=1
                ),
            ),
            mock.patch.object(
                CUDACombinedScheduling, "_benchmark_nvgemm_module", capturing_bench
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "NVGEMM",
                    "nvgemm_max_profiling_configs": 2,
                    "benchmark_template_fusion": True,
                    "force_disable_caches": True,
                }
            ),
        ):
            result = torch.compile(fn)(a, b)

        self.assertEqual(result, fn(a, b), atol=1e-2, rtol=1e-2)
        self.assertTrue(bench_results, "_benchmark_nvgemm_module never invoked")
        self.assertTrue(
            any(math.isfinite(ms) for ms, _ in bench_results),
            f"No finite NVGEMM benchmarks: {bench_results}",
        )


@unittest.skipIf(
    not (ensure_nv_universal_gemm_available() and is_datacenter_blackwell_arch()),
    "Requires cutlass.operators and Blackwell",
)
class TestNVUniversalGemmDynamicOperators(TestCase):
    def _check_dynamic_shapes(self, fn, inputs, *, expected_graphs=1, **assert_options):
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(fn, dynamic=True, fullgraph=True)
        for index, args in enumerate(inputs):
            if index == 0:
                actual, code = run_and_get_code(compiled, *args)
                code = "\n".join(code)
                self.assertIn("_nvgemm_run(", code)
            else:
                actual = compiled(*args)
            self.assertEqual(actual, fn(*args), **assert_options)
        self.assertEqual(counters["stats"]["unique_graphs"], expected_graphs)
        return compiled, args, code

    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    def test_dynamic_addmm(self, device):
        inputs = []
        for m, n, k in ((64, 128, 256), (128, 256, 512), (64, 128, 256)):
            bias = torch.randn(n, dtype=torch.bfloat16, device=device)
            a = torch.randn(m, k, dtype=bias.dtype, device=device)
            b = torch.randn(k, n, dtype=bias.dtype, device=device)
            inputs.append((bias, a, b))
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled, args, _ = self._check_dynamic_shapes(
                torch.addmm, inputs, atol=1e-2, rtol=1.6e-2
            )
            bad_a = torch.randn(64, 254, dtype=a.dtype, device=device)
            bad_b = torch.randn(254, 128, dtype=b.dtype, device=device)
            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed, "NoValidChoicesError"
            ):
                compiled(args[0], bad_a, bad_b)
            self.assertEqual(
                compiled(*args), torch.addmm(*args), atol=1e-2, rtol=1.6e-2
            )

            column = torch.randn(64, dtype=a.dtype, device=device)

            def unbacked_addmm(count, aligned):
                extent = count.item()
                torch._check_is_size(extent)
                torch._check(extent > 0)
                torch._check(extent <= 32)
                k = 8 * extent if aligned else extent
                rows = torch.arange(64, device=device).to(a.dtype).view(64, 1)
                cols = torch.arange(k, device=device).to(a.dtype).view(1, k)
                return torch.addmm(
                    column, (rows + cols) % 3 - 1, b.new_ones((k, 64)) * column
                )

            compiled, args, _ = self._check_dynamic_shapes(
                unbacked_addmm, [(torch.tensor(value), True) for value in (2, 3)]
            )
            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed, "NoValidChoicesError"
            ):
                compiled(args[0], False)
            self.assertEqual(compiled(*args), unbacked_addmm(*args))

    def test_dynamic_bmm(self, device):
        inputs = []
        for batch, m, n, k in (
            (2, 64, 128, 256),
            (4, 128, 256, 512),
            (2, 64, 128, 256),
        ):
            a = torch.randn(batch, m, k, dtype=torch.bfloat16, device=device)
            b = torch.randn(batch, k, n, dtype=a.dtype, device=device)
            inputs.append((a, b))
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled, args, _ = self._check_dynamic_shapes(torch.bmm, inputs)
            bad_a = torch.randn(2, 64, 254, dtype=a.dtype, device=device)
            bad_b = torch.randn(2, 254, 128, dtype=b.dtype, device=device)
            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed, "NoValidChoicesError"
            ):
                compiled(bad_a, bad_b)
            self.assertEqual(compiled(*args), torch.bmm(*args))

    def test_dynamic_scaled_mm(self, device):
        inputs = []
        for m, n, k in (
            (128, 384, 64),
            (512, 384, 96),
            (128, 640, 128),
            (128, 384, 64),
        ):
            a, b, sa, sb = _make_nvfp4_scaled_mm_inputs(m, n, k, device=device)
            padded_a = torch.empty_strided(
                a.shape, (a.shape[1] + 16, 1), dtype=torch.uint8, device=device
            )
            padded_a.copy_(a.view(torch.uint8))
            a = padded_a.view(a.dtype)
            inputs.append((a, b, sa.view(m, -1), sb.view(n, -1)))
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled, args, _ = self._check_dynamic_shapes(
                _nvfp4_scaled_mm, inputs, equal_nan=True
            )
            bad = torch.randint(0, 256, (128, 46), device=device, dtype=torch.uint8)
            bad = bad.view(torch.float4_e2m1fn_x2)[:, :32]
            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed, "NoValidChoicesError"
            ):
                compiled(bad, *args[1:])
            self.assertEqual(compiled(*args), _nvfp4_scaled_mm(*args), equal_nan=True)
            scale = torch.empty(args[2].numel() + 4, dtype=torch.uint8, device=device)[
                4:
            ]
            scale.copy_(args[2].flatten().view(torch.uint8))
            bad_args = (
                args[0],
                args[1],
                scale.view(args[2].dtype).view_as(args[2]),
                args[3],
            )
            self.assertEqual(
                compiled(*bad_args), _nvfp4_scaled_mm(*args), equal_nan=True
            )
            torch._dynamo.reset()
            with (
                config.patch(force_disable_caches=True),
                self.assertRaisesRegex(
                    torch._dynamo.exc.BackendCompilerFailed, "NoValidChoicesError"
                ),
            ):
                torch.compile(_nvfp4_scaled_mm, dynamic=True, fullgraph=True)(*bad_args)
            self.assertEqual(compiled(*args), _nvfp4_scaled_mm(*args), equal_nan=True)

    def test_dynamic_scaled_mm_mxfp8(self, device):
        from torch._inductor.codegen.nv_universal_gemm import NVUniversalGemmCaller
        from torch._inductor.heuristics.template.nv_universal_gemm import (
            get_nvgemm_heuristics,
        )

        def scaled_mm(a, b, sa, sb):
            return torch._scaled_mm(a, b, sa, sb, out_dtype=torch.float32)

        def make_inputs(m, n, k, index):
            a = torch.randint(-1, 2, (m, k), device=device).to(torch.float8_e4m3fn)
            b = torch.randint(-1, 2, (n, k), device=device).to(a.dtype).T
            scale_k = _prep_k(k, 32)
            sa = (
                torch.randint(1, 3, (m, scale_k), device=device) * 2 ** (index % 2)
            ).to(torch.float8_e8m0fnu)
            sb = (
                torch.randint(1, 3, (scale_k, _round_up(n, 128)), device=device)
                * 4 ** (index // 2)
            ).to(torch.float8_e8m0fnu)
            return a, b, sa, sb

        shapes = ((384, 640, 128), (512, 640, 256), (384, 768, 128), (384, 640, 128))
        inputs = [make_inputs(m, n, k, index) for index, (m, n, k) in enumerate(shapes)]
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            self._check_dynamic_shapes(scaled_mm, inputs)

            def narrow(choice):
                return (
                    isinstance(choice, NVUniversalGemmCaller)
                    and choice.variant == GemmVariant.SCALED_GEMM
                    and choice.kernel.metadata.design.tile_shape[1] == 32
                )

            inputs = [
                make_inputs(128, n, 256, index)
                for index, n in enumerate((32, 16, 64, 32))
            ]

            def select_narrow(kernels, *_args, **_kwargs):
                selected = [
                    kernel
                    for kernel in kernels
                    if kernel.metadata.design.tile_shape[1] == 32
                ]
                return selected or kernels

            with (
                mock.patch.object(
                    get_nvgemm_heuristics(), "filter_kernels", side_effect=select_narrow
                ),
                _force_nvgemm_choice(narrow),
            ):
                _, _, code = self._check_dynamic_shapes(
                    scaled_mm, inputs, expected_graphs=2
                )
            self.assertRegex(code, "tile[0-9]+x32x")

    def test_dynamic_grouped_mm(self, device):
        def grouped_mm(a, b, base_offsets):
            return torch._grouped_mm(a, b, offs=(base_offsets + 1)[1:])

        inputs = []
        for group_ms, n, k in (
            ((64, 64), 384, 256),
            ((32, 96, 128, 128), 512, 512),
            ((32, 96), 384, 256),
            ((64, 64), 384, 256),
        ):
            g = len(group_ms)
            a = torch.randn(sum(group_ms), k, dtype=torch.bfloat16, device=device)
            b = (
                torch.empty_strided(
                    (g, n, k), (n * k + 16, k, 1), dtype=a.dtype, device=device
                )
                .normal_()
                .transpose(-1, -2)
            )
            base_offsets = torch.tensor(
                [-1] + [sum(group_ms[: index + 1]) - 1 for index in range(g)],
                dtype=torch.int32,
                device=device,
            )
            self.assertEqual(((base_offsets + 1)[1:]).data_ptr() % 16, 4)
            inputs.append((a, b, base_offsets))
        with config.patch(_nvgemm_config(nvgemm_max_profiling_configs=2)):
            compiled, args, _ = self._check_dynamic_shapes(grouped_mm, inputs)
            bad_b = (
                torch.empty_strided(
                    (g, n, k), (n * k + 2, k, 1), dtype=b.dtype, device=device
                )
                .normal_()
                .transpose(-1, -2)
            )
            with self.assertRaisesRegex(
                torch._dynamo.exc.BackendCompilerFailed, "NoValidChoicesError"
            ):
                compiled(args[0], bad_b, args[2])
            self.assertEqual(compiled(*args), grouped_mm(*args))


instantiate_device_type_tests(
    TestNVUniversalGemmDynamicOperators, globals(), only_for="cuda"
)


if __name__ == "__main__":
    run_tests()
