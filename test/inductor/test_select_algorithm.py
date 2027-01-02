# Owner(s): ["module: inductor"]
import ast
import contextlib
import functools
import re
import unittest.mock
from typing import Any
from unittest.mock import patch

import torch
import torch._dynamo.config as dynamo_config
import torch._inductor.config as inductor_config
import torch._inductor.select_algorithm as select_algorithm
import torch.nn.functional as F
from torch._dynamo.testing import (
    CompileCounterWithBackend,
    expectedFailureDynamicWrapper,
)
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.autotune_process import (
    BenchmarkRequest,
    CUTLASSBenchmarkRequest,
    ExternKernelGPUBenchmarkRequest,
    GPUDeviceBenchmarkMixin,
    TensorMeta,
    TritonBenchmarkRequest,
)
from torch._inductor.choices import InductorChoices
from torch._inductor.codegen.common import KernelTemplate
from torch._inductor.heuristics.registry import (
    _HEURISTIC_CACHE,
    _HEURISTIC_REGISTRY,
    register_template_heuristic,
)
from torch._inductor.heuristics.template.triton import (
    CUDAMMTemplateConfigHeuristic,
    GemmConfig,
)
from torch._inductor.ir import FixedLayout, ShapeAsConstantBuffer
from torch._inductor.kernel.bmm import bmm_template
from torch._inductor.kernel_inputs import KernelInputs
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.triton_compat import Config as TritonConfig
from torch._inductor.select_algorithm import (
    autotune_select_algorithm,
    ExternKernelChoice,
    PartialRender,
    TritonTemplate,
    TritonTemplateKernel,
)
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import is_big_gpu, run_and_get_code, run_and_get_kernels
from torch._inductor.virtualized import V
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND
from torch.profiler import kineto_available
from torch.testing import FileCheck
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    MI300_ARCH,
    parametrize,
    skipIfRocmArch,
    subtest,
    TEST_XPU,
    xfailIf,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU,
    IS_H100,
    MockExternalTemplateBuffer,
    patch_lowering,
    requires_gpu,
    requires_triton,
)


aten = torch.ops.aten


def patches(fn):
    def skip_cache(self, choices, name, key, benchmark, hint_override=None):
        if benchmark is None:
            return {}
        return benchmark(choices)

    for patcher in [
        dynamo_config.patch(verbose=True),
        inductor_config.patch(debug=True, max_autotune=True, epilogue_fusion=True),
        patch.object(select_algorithm, "VERIFY", dict(atol=1e-4, rtol=1e-4)),
        patch.object(select_algorithm.AlgorithmSelectorCache, "lookup", skip_cache),
        torch.backends.cudnn.flags(allow_tf32=False),
    ]:
        fn = patcher(fn)

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        counters.clear()
        torch.manual_seed(12345)
        if torch.backends.cuda.matmul.fp32_precision == "tf32":
            raise AssertionError("correctness testing is allergic to tf32")
        return fn(*args, **kwargs)

    return wrapped


class TestAlgorithmSelectorChoiceTypes(TestCase):
    @staticmethod
    def _tensor_meta(device):
        return TensorMeta(
            device=torch.device(device),
            dtype=torch.float32,
            sizes=(1,),
            strides=(1,),
            offset=0,
        )

    def _extern_kernel_caller(self, name):
        choice = ExternKernelChoice.lookup(name)
        if choice is None:
            self.fail(f"missing extern kernel choice: {name}")
        return choice.bind(input_nodes=[], layout=None)

    def test_pick_deterministic_choice_prefers_extern_kernel_caller(self):
        first_choice = select_algorithm.ChoiceCaller("not_extern", [], None, "")
        extern_choice = self._extern_kernel_caller("mm")

        picked = select_algorithm.AlgorithmSelectorCache().pick_deterministic_choice(
            [first_choice, extern_choice]
        )

        self.assertIs(picked, extern_choice)

    def test_classify_kernel_operation_uses_extern_kernel_caller_name(self):
        cases = (
            ("mm", "mm"),
            ("addmm", "mm"),
            ("convolution", "conv"),
        )
        for choice_name, expected in cases:
            with self.subTest(choice_name=choice_name):
                extern_choice = self._extern_kernel_caller(choice_name)

                self.assertEqual(
                    select_algorithm._classify_kernel_operation(
                        "unclassified_name", [extern_choice], []
                    ),
                    expected,
                )

    def test_extern_kernel_caller_hash_includes_benchmark_policy(self):
        choice = ExternKernelChoice.lookup("mm")
        self.assertIsNotNone(choice)
        with config.patch(autotune_cudagraph_benchmarking_iters=7):
            default = choice.bind(input_nodes=[], layout=None)
        unrolled = choice.bind(
            input_nodes=[],
            layout=None,
            benchmark_request_kwargs={"cudagraph_unroll": 4},
        )

        self.assertEqual(default.bmreq.cudagraph_unroll, 7)
        self.assertEqual(unrolled.bmreq.cudagraph_unroll, 4)
        self.assertNotEqual(default.hash_key(), unrolled.hash_key())

    def test_realize_inputs_preserves_shape_constant(self):
        import sympy

        out = select_algorithm.realize_inputs(sympy.Integer(2048))

        self.assertIsInstance(out, ShapeAsConstantBuffer)
        self.assertEqual(out.expr, sympy.Integer(2048))

    def test_benchmark_cache_key_is_unchanged_by_default(self):
        # inactive measurement policies add no suffix, so warm local caches still hit
        defaults = {
            "max_autotune": True,
            "benchmark_pre_start_sleep_us": 0,
            "max_autotune_extern_gemm_preference": 1.0,
            "max_autotune_near_tie_rebenchmark_reps": 3,
            "autotune_cudagraph_benchmarking_iters": 4,
        }
        with config.patch(autotune_cudagraph_benchmarking=False, **defaults):
            self.assertEqual(
                select_algorithm.create_benchmark_cache_key("inputs", "cuda", False),
                "inputs:benchmark_policy=eager",
            )
        with config.patch(autotune_cudagraph_benchmarking=True, **defaults):
            self.assertEqual(
                select_algorithm.create_benchmark_cache_key("inputs", "cuda", False),
                "inputs:benchmark_policy=cudagraph_auto:cudagraph_unroll=4",
            )
            self.assertEqual(
                select_algorithm.create_benchmark_cache_key("inputs", "cuda", True),
                "inputs:benchmark_policy=cudagraph_required:cudagraph_unroll=4",
            )

    def test_benchmark_cache_key_includes_measurement_policy(self):
        inputs_key = "inputs"
        with config.patch(
            max_autotune=True,
            benchmark_pre_start_sleep_us=100,
            autotune_cudagraph_benchmarking=False,
        ):
            eager = select_algorithm.create_benchmark_cache_key(
                inputs_key, "cuda", False
            )
        with config.patch(
            max_autotune=True,
            benchmark_pre_start_sleep_us=100,
            autotune_cudagraph_benchmarking=True,
            autotune_cudagraph_benchmarking_iters=4,
        ):
            automatic = select_algorithm.create_benchmark_cache_key(
                inputs_key, "cuda", False
            )
            required = select_algorithm.create_benchmark_cache_key(
                inputs_key, "cuda", True
            )
            cpu = select_algorithm.create_benchmark_cache_key(inputs_key, "cpu", False)
        with config.patch(
            max_autotune=True,
            benchmark_pre_start_sleep_us=100,
            autotune_cudagraph_benchmarking=True,
            autotune_cudagraph_benchmarking_iters=8,
        ):
            differently_unrolled = select_algorithm.create_benchmark_cache_key(
                inputs_key, "cuda", False
            )

        with config.patch(
            max_autotune=True,
            autotune_cudagraph_benchmarking=False,
            benchmark_pre_start_sleep_us=0,
        ):
            eager_no_sleep = select_algorithm.create_benchmark_cache_key(
                inputs_key, "cuda", False
            )
        # the reps key only while a preference turns re-benchmarking on
        reps_keys = {}
        for preference in (1.0, 1.05):
            for reps in (1, 3):
                with config.patch(
                    max_autotune=True,
                    autotune_cudagraph_benchmarking=False,
                    max_autotune_extern_gemm_preference=preference,
                    max_autotune_near_tie_rebenchmark_reps=reps,
                ):
                    reps_keys[preference, reps] = (
                        select_algorithm.create_benchmark_cache_key(
                            inputs_key, "cuda", False
                        )
                    )
        self.assertEqual(reps_keys[1.0, 1], reps_keys[1.0, 3])
        self.assertNotEqual(reps_keys[1.05, 1], reps_keys[1.05, 3])
        self.assertNotEqual(reps_keys[1.0, 3], reps_keys[1.05, 3])

        class PreferExtern(InductorChoices):
            def extern_choice_preference(self, timings):
                return 1.1

        hook_keys = set()
        with V.set_choices_handler(PreferExtern()):
            for reps in (1, 3):
                with config.patch(
                    max_autotune=True,
                    autotune_cudagraph_benchmarking=False,
                    max_autotune_extern_gemm_preference=1.0,
                    max_autotune_near_tie_rebenchmark_reps=reps,
                ):
                    hook_keys.add(
                        select_algorithm.create_benchmark_cache_key(
                            inputs_key, "cuda", False
                        )
                    )
        self.assertEqual(len(hook_keys), 2)

        policies = {eager, automatic, required, differently_unrolled}
        self.assertEqual(len(policies), 4)
        # The pre-start sleep only applies on NVIDIA GPUs.
        self.assertEqual(cpu, eager_no_sleep)
        self.assertEqual(cpu == eager, torch.version.hip is not None)

    # cudagraph benchmarking policy is CUDA-only (autotune_process.py)
    @xfailIf(TEST_XPU)
    def test_benchmark_request_restores_serialized_cudagraph_policy(self):
        import pickle

        tensor_meta = self._tensor_meta(GPU_TYPE)
        with config.patch(
            max_autotune=True,
            autotune_cudagraph_benchmarking=True,
        ):
            request = BenchmarkRequest("kernel", [tensor_meta], tensor_meta, ())
        request = pickle.loads(pickle.dumps(request))

        with config.patch(
            max_autotune=False,
            autotune_cudagraph_benchmarking=False,
        ):
            with request.apply_benchmark_config():
                self.assertTrue(config.max_autotune)
                self.assertTrue(config.autotune_cudagraph_benchmarking)

            self.assertFalse(config.max_autotune)
            self.assertFalse(config.autotune_cudagraph_benchmarking)

    def test_benchmark_request_restores_pre_start_sleep_policy(self):
        import pickle

        tensor_meta = self._tensor_meta(GPU_TYPE)
        with config.patch(
            max_autotune=False, max_autotune_gemm=True, benchmark_pre_start_sleep_us=50
        ):
            request = BenchmarkRequest("kernel", [tensor_meta], tensor_meta, ())
        request = pickle.loads(pickle.dumps(request))

        with config.patch(max_autotune_gemm=False, benchmark_pre_start_sleep_us=0):
            with request.apply_benchmark_config():
                self.assertTrue(config.max_autotune_gemm)
                self.assertEqual(config.benchmark_pre_start_sleep_us, 50)
            self.assertFalse(config.max_autotune_gemm)

    def test_benchmark_request_finds_gpu_after_cpu_auxiliary_input(self):
        cpu_meta = self._tensor_meta("cpu")
        gpu_meta = self._tensor_meta(GPU_TYPE)

        with config.patch(
            max_autotune=True,
            autotune_cudagraph_benchmarking=True,
        ):
            request = BenchmarkRequest("kernel", [cpu_meta], gpu_meta, ())

        self.assertEqual(request.config_cudagraph_benchmarking, GPU_TYPE == "cuda")

    def test_benchmark_request_preserves_explicit_device_without_metadata(self):
        with config.patch(
            max_autotune=True,
            autotune_cudagraph_benchmarking=True,
        ):
            request = ExternKernelGPUBenchmarkRequest(
                kernel_name="mm",
                input_tensor_meta=[],
                output_tensor_meta=[],
                extra_args=[],
                callable_path="extern_kernels.mm",
                benchmark_device_type="cuda",
            )

        self.assertTrue(request.config_cudagraph_benchmarking)

    # cudagraph benchmarking policy is CUDA-only (autotune_process.py)
    @xfailIf(TEST_XPU)
    def test_benchmark_request_uses_automatic_cudagraph_policy(self):
        class FakeBenchmarkRequest(BenchmarkRequest):
            def do_bench(self, fn, *input_tensors, out=None):
                return 2.0

            def do_bench_with_cudagraphs(self, fn, *input_tensors, out=None):
                return 1.0

        tensor_meta = self._tensor_meta(GPU_TYPE)
        with config.patch(
            max_autotune=True,
            autotune_cudagraph_benchmarking=True,
        ):
            request = FakeBenchmarkRequest("kernel", [tensor_meta], tensor_meta, ())

        request.do_bench = unittest.mock.MagicMock(wraps=request.do_bench)
        request.do_bench_with_cudagraphs = unittest.mock.MagicMock(
            wraps=request.do_bench_with_cudagraphs
        )

        self.assertEqual(request.benchmark_run_fn(lambda: None), 1.0)
        request.do_bench_with_cudagraphs.assert_called_once()
        request.do_bench.assert_not_called()

    def test_gpu_benchmark_device_uses_output_tensor_type(self):
        request = GPUDeviceBenchmarkMixin()
        out = torch.empty(1, device="meta")
        device_interface = unittest.mock.MagicMock()
        device_interface.current_device.return_value = 3

        with (
            patch(
                "torch._inductor.autotune_process.is_gpu",
                side_effect=lambda device_type: device_type == "meta",
            ),
            patch(
                "torch._inductor.autotune_process.get_interface_for_device",
                return_value=device_interface,
            ) as get_interface,
        ):
            interface, device_type, device_idx = request._get_benchmark_device(out=out)

        self.assertIs(interface, device_interface)
        self.assertEqual(device_type, "meta")
        self.assertEqual(device_idx, 3)
        get_interface.assert_called_once_with("meta")

    def test_automatic_cudagraph_policy_takes_precedence_over_profiler(self):
        from torch._inductor.codegen.cutlass import kernel as cutlass_kernel

        cases = (
            ("triton", select_algorithm.TritonTemplateCaller, select_algorithm),
            ("cutlass", cutlass_kernel.CUTLASSTemplateCaller, cutlass_kernel),
            ("subgraph", select_algorithm.SubgraphChoiceCaller, None),
        )
        for kind, caller_type, profiler_module in cases:
            with self.subTest(kind=kind):
                caller = object.__new__(caller_type)
                caller._benchmark_with_cudagraphs = False
                if kind == "subgraph":
                    caller._compiled_module = unittest.mock.MagicMock()
                    caller._ensure_compiled = unittest.mock.MagicMock()
                    caller.sym_input_values = []
                    caller.layout = unittest.mock.MagicMock()
                    caller.layout.device.type = "cuda"
                    caller._bmreq = unittest.mock.MagicMock()
                    caller._bmreq.config_cudagraph_benchmarking = True
                    caller._bmreq.benchmark_run_fn.return_value = 1.25
                    profiler_target = (
                        "torch._inductor.codegen.subgraph.do_bench_using_profiling"
                    )
                else:
                    caller.bmreq = unittest.mock.MagicMock()
                    caller.bmreq.config_cudagraph_benchmarking = True
                    caller.bmreq.benchmark.return_value = 1.25
                    profiler_target = (
                        f"{profiler_module.__name__}.do_bench_using_profiling"
                    )

                with (
                    config.patch(profile_bandwidth_with_do_bench_using_profiling=True),
                    patch(profiler_target) as profiler_bench,
                ):
                    result = caller.benchmark("input", out="output")

                self.assertEqual(result, 1.25)
                profiler_bench.assert_not_called()
                if kind == "subgraph":
                    caller._ensure_compiled.assert_called_once_with()
                    caller._bmreq.benchmark_run_fn.assert_called_once()
                    (run_fn,) = caller._bmreq.benchmark_run_fn.call_args.args
                    self.assertTrue(callable(run_fn))
                    self.assertEqual(
                        caller._bmreq.benchmark_run_fn.call_args.kwargs,
                        {"out": "output"},
                    )
                    self.assertFalse(caller._bmreq.benchmark_with_cudagraphs)
                else:
                    caller.bmreq.benchmark.assert_called_once_with(
                        "input", out="output"
                    )
                if kind == "cutlass":
                    self.assertFalse(caller.bmreq.benchmark_with_cudagraphs)

    def test_cutlass_benchmark_resolves_stream_at_invocation(self):
        request = object.__new__(CUTLASSBenchmarkRequest)
        request.kernel_name = "kernel"
        request.source_file = "source.cu"
        request.hash_key = "hash"
        request.extra_args = []
        request.workspace_size = 0
        request.workspace = None
        request.ensure_dll_loaded = unittest.mock.Mock()
        request.update_workspace_size = unittest.mock.Mock()
        request.device_interface = unittest.mock.Mock()
        request.device_interface.current_device.return_value = 0
        request.device_interface.get_raw_stream.side_effect = [11, 22]

        run_method = unittest.mock.Mock()
        request.DLL = unittest.mock.Mock(kernel=run_method)
        input_tensor = unittest.mock.Mock()
        input_tensor.data_ptr.return_value = 1
        out = unittest.mock.Mock()
        out.data_ptr.return_value = 2
        out.device = torch.device("cuda")

        run_fn = request.make_run_fn(input_tensor, out=out)
        run_fn()

        self.assertEqual(run_method.call_count, 2)
        self.assertEqual(run_method.call_args_list[0].args[-1].value, 11)
        self.assertEqual(run_method.call_args_list[1].args[-1].value, 22)


class TestBaseCase(TestCase):
    def setUp(self):
        super().setUp()
        if not is_big_gpu():
            return self.skipTest("Need a big GPU to run max_autotune=True")
        # Clear preprocessing functions to ensure clean state
        select_algorithm.clear_preprocessing_fns()

    def tearDown(self):
        super().tearDown()
        V.choices_handler = None
        select_algorithm.clear_preprocessing_fns()


class TestSelectAlgorithm(TestBaseCase):
    @patches
    def test_linear_relu(self):
        @torch.compile
        def foo(input, weight, bias):
            return F.relu(F.linear(input, weight, bias))

        foo(
            torch.randn(64, 32, device=GPU_TYPE),
            torch.randn(16, 32, device=GPU_TYPE),
            torch.randn(1, 16, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

        # It would be nice to assert this got fused into a single kernel, but that
        # only happens if we select a triton template (and not aten).

    @patches
    def test_addmm(self):
        @torch.compile
        def foo(input, weight, bias):
            return torch.addmm(bias, input, weight)

        inps = (
            torch.randn(20, 33, device=GPU_TYPE),
            torch.randn(33, 16, device=GPU_TYPE),
            torch.randn(20, 16, device=GPU_TYPE),
        )

        foo(*inps)
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_preprocessing_single_choice(self):
        # pass a list to the preprocessing function to assert that it was
        # actually called
        func_called = [False]

        # Register a preprocessing function that returns only the first choice
        # This in turn will lead to autotuning being skipped as it's a single
        # choice, and the counter itself will not be bumped
        def return_first_choice_only(choices):
            func_called[0] = True
            return choices[:1] if choices else []

        select_algorithm.add_preprocessing_fn(return_first_choice_only)

        @torch.compile
        def foo(input, weight, bias):
            return torch.addmm(bias, input, weight)

        inps = (
            torch.randn(20, 33, device=GPU_TYPE),
            torch.randn(33, 16, device=GPU_TYPE),
            torch.randn(20, 16, device=GPU_TYPE),
        )

        foo(*inps)
        # Since we only have one choice, autotuning should be skipped
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 0)
            # The preprocessing function should have been called
            self.assertTrue(func_called[0])

    @patch.object(select_algorithm, "VERIFY", dict(atol=5e-2, rtol=5e-2))
    @patches
    def test_addmm_fp16(self):
        @torch.compile
        def foo(input, weight, bias):
            return torch.addmm(bias, input, weight)

        inps = (
            torch.randn(2, 320, device=GPU_TYPE, dtype=torch.half),
            torch.randn(320, 320, device=GPU_TYPE, dtype=torch.half).t(),
            torch.empty(320, device=GPU_TYPE, dtype=torch.half),
        )

        foo(*inps)
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm(self):
        @torch.compile
        def foo(a, b):
            return torch.mm(a, b)

        foo(
            torch.randn(8, 32, device=GPU_TYPE),
            torch.randn(32, 8, device=GPU_TYPE),
        )
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test__int_mm(self):
        @torch.compile
        def foo(a, b):
            return torch._int_mm(a, b)

        foo(
            torch.randint(-10, 10, (64, 32), device=GPU_TYPE, dtype=torch.int8),
            torch.randint(-10, 10, (32, 64), device=GPU_TYPE, dtype=torch.int8),
        )
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm_skip(self):
        @torch.compile
        def foo(a, b):
            return torch.mm(a, b)

        foo(
            torch.randn(8, 32, device=GPU_TYPE, dtype=torch.float64),
            torch.randn(32, 8, device=GPU_TYPE, dtype=torch.float64),
        )
        # float64 not supported by tl.dot()
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 0)

    @patches
    def test_bmm(self):
        @torch.compile
        def foo(a, b):
            return torch.bmm(a, b)

        foo(
            torch.randn(2, 8, 32, device=GPU_TYPE),
            torch.randn(2, 32, 8, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_bmm_small_m(self):
        # Verify BMM works when M < BLOCK_M. The triton_bmm template's
        # tl.max_contiguous/tl.multiple_of hints must be guarded by
        # M >= BLOCK_M to avoid out-of-bounds vectorized loads (see #179267).
        @torch.compile
        def foo(a, b):
            return torch.bmm(a, b)

        # M=2 is smaller than any BLOCK_M autotuning config (typically >= 16)
        foo(
            torch.randn(4, 2, 64, device=GPU_TYPE),
            torch.randn(4, 64, 32, device=GPU_TYPE),
        )
        if not torch.version.hip:
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm_not_even_k(self):
        @torch.compile
        def foo(a, b):
            return torch.mm(a, b)

        foo(
            torch.randn(11, 22, device=GPU_TYPE),
            torch.randn(22, 33, device=GPU_TYPE),
        )
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_baddbmm(self):
        @torch.compile
        def foo(a, b, c):
            return torch.baddbmm(c, a, b)

        foo(
            torch.randn(2, 8, 32, device=GPU_TYPE),
            torch.randn(2, 32, 8, device=GPU_TYPE),
            torch.randn(2, 1, 8, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm_plus_mm(self):
        @torch.compile
        def foo(a, b, c, d):
            return (a @ b) + (c @ d)

        foo(
            torch.randn(32, 32, device=GPU_TYPE),
            torch.randn(32, 32, device=GPU_TYPE),
            torch.randn(32, 32, device=GPU_TYPE),
            torch.randn(32, 32, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm_plus_mm2(self):
        @torch.compile
        def foo(a, b, c, d):
            return (a @ b) + (c @ d)

        foo(
            torch.randn(512, 512, device=GPU_TYPE),
            torch.randn(512, 512, device=GPU_TYPE),
            torch.randn(512, 512, device=GPU_TYPE),
            torch.randn(512, 512, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm_plus_mm3(self):
        @torch.compile
        def foo(a, b, c, d):
            return (a @ b) + (c @ d)

        foo(
            torch.randn(512, 32, device=GPU_TYPE),
            torch.randn(32, 8, device=GPU_TYPE),
            torch.randn(512, 32, device=GPU_TYPE),
            torch.randn(32, 8, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm_dup_args(self):
        @torch.compile
        def foo(a):
            return torch.mm(a, a)

        foo(torch.randn(32, 32, device=GPU_TYPE))
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm_dup_args_view(self):
        @torch.compile
        def foo(a):
            q = a[:32, :]
            k = a[32:, :]
            return torch.mm(q, k.transpose(0, 1))

        foo(torch.randn(64, 64, device=GPU_TYPE))
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @unittest.skipIf(IS_H100, "Fails on H100, see #143412")
    @expectedFailureDynamicWrapper
    @patches
    def test_convolution1(self):
        @torch.compile
        def foo(x, w, b):
            return aten.convolution(
                x + 1,
                w,
                b,
                stride=(2, 3),
                padding=(4, 5),
                dilation=(1, 1),
                transposed=False,
                output_padding=(0, 0),
                groups=1,
            )

        foo(
            torch.randn(2, 33, 34, 41, device=GPU_TYPE),
            torch.randn(34, 33, 3, 3, device=GPU_TYPE),
            torch.randn(34, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    @torch._inductor.config.patch(max_autotune_conv_backends="ATEN,TRITON")
    def test_non_1x1_convolution_caps_template_warps(self):
        @torch.compile
        def foo(x, w, b):
            return aten.convolution(
                x + 1,
                w,
                b,
                stride=(2, 3),
                padding=(4, 5),
                dilation=(1, 1),
                transposed=False,
                output_padding=(0, 0),
                groups=1,
            )

        class EightWarpConvChoice(InductorChoices):
            def get_conv_configs(self, device_type: str | None = "cuda"):
                def configs(*args, **kwargs):
                    yield TritonConfig(
                        {"BLOCK_M": 1024, "BLOCK_N": 16, "BLOCK_K": 16},
                        num_stages=1,
                        num_warps=8,
                    )

                return configs

        recorded_conv_choices: list[tuple[bool, int]] = []
        maybe_append_choice = TritonTemplate.maybe_append_choice

        def record_conv_choice(template, choices, **kwargs):
            if template.name == "convolution2d":
                recorded_conv_choices.append((kwargs["UNROLL"], kwargs["num_warps"]))
            return maybe_append_choice(template, choices, **kwargs)

        x = torch.randn(2, 33, 34, 41, device=GPU_TYPE)
        w = torch.randn(34, 33, 3, 3, device=GPU_TYPE)
        b = torch.randn(34, device=GPU_TYPE)

        with (
            V.set_choices_handler(EightWarpConvChoice()),
            patch.object(TritonTemplate, "maybe_append_choice", record_conv_choice),
        ):
            result_compile = foo(x, w, b)
        result_eager = aten.convolution(
            x + 1,
            w,
            b,
            stride=(2, 3),
            padding=(4, 5),
            dilation=(1, 1),
            transposed=False,
            output_padding=(0, 0),
            groups=1,
        )

        torch.testing.assert_close(result_compile, result_eager)
        self.assertEqual(recorded_conv_choices, [(False, 4)])
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_mm_dropout(self):
        @torch.compile
        def fn(x1, x2, seed):
            mm_4 = torch.ops.aten.mm.default(x2, x1)
            rnd = torch.ops.prims.inductor_random.default(mm_4.shape, seed, "rand")
            return mm_4 * rnd

        # Triton MFMA matmul on AMD GPUs and Intel XPUs produces
        # ~1 ULP fp16 rounding differences vs the aten reference used by the
        # autotuner's internal VERIFY path. Max abs diff 0.0625 (= 2^-4),
        # max rel diff 2^-10 (fp16 mantissa LSB). Benign; expand tolerance
        # to match the existing XPU pattern.
        if GPU_TYPE == "xpu" or torch.version.hip:
            patcher = patch.object(
                select_algorithm, "VERIFY", dict(atol=1e-3, rtol=1e-3)
            )
            fn = patcher(fn)

        # sizes picked so triton autotuning wins
        _, (code,) = run_and_get_code(
            fn,
            torch.randn(512, 1024, dtype=torch.float16, device=GPU_TYPE),
            torch.randn(384, 512, dtype=torch.float16, device=GPU_TYPE),
            torch.tensor(12345, device=GPU_TYPE),
        )
        if GPU_TYPE == "cuda" and not torch.version.hip:
            self.assertEqual(code.count("triton_helpers.rand4x"), 0)
            self.assertEqual(code.count("tl.rand("), 1)
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    @torch._inductor.config.patch(conv_1x1_as_mm=False)
    def test_convolution2(self):
        @torch.compile
        def foo(x, w, b):
            return aten.convolution(
                x,
                w,
                b,
                stride=(1, 1),
                padding=(0, 0),
                dilation=(1, 1),
                transposed=False,
                output_padding=(0, 0),
                groups=1,
            )

        foo(
            torch.randn(1, 33, 16, 16, device=GPU_TYPE),
            torch.randn(34, 33, 1, 1, device=GPU_TYPE),
            torch.randn(34, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    @torch._inductor.config.patch(conv_1x1_as_mm=True)
    def test_convolution_as_mm(self):
        @torch.compile
        def foo(x, w, b):
            return aten.convolution(
                x + 1,
                w,
                b,
                stride=(1, 1),
                padding=(0, 0),
                dilation=(1, 1),
                transposed=False,
                output_padding=(0, 0),
                groups=1,
            )

        foo(
            torch.randn(2, 33, 16, 16, device=GPU_TYPE),
            torch.randn(34, 33, 1, 1, device=GPU_TYPE),
            torch.randn(34, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    @torch._inductor.config.patch(
        {"conv_1x1_as_mm": True, "max_autotune_gemm_backends": "TRITON"}
    )
    def test_convolution_as_mm_triton_only(self):
        # To convert the 1x1 conv to matmul, x is converted to a channels last
        # tensor and the channels dimension is permuted to be innermost. This
        # prologue should not be fused with the matmul since the prologue writes
        # discontiguously, whilst the mm template currently only supports reading
        # the input contiguously.
        #
        # Before the change associated with this PR, fusion would occur because the actual kernel
        # input nodes (which don't include views e.g. permute) would be passed to the
        # `TritonTemplateCaller` rather than the input nodes that include views.
        # For example after x is converted to channels last, its layout is shape @ stride
        # [2, 33, 16, 16] @ [8432, 1, 528, 33], or [2, 33, 256] @ [8432, 1, 33], and the
        # prologue writes this value discontiguously.
        # After the permute, the mm template fixes the layout to [512, 33] @ [33, 1] and
        # reads the input contiguously. If the kernel input node for x is passed to the
        # `TritonTemplateCaller`, then the scheduler will fuse the prologue since the
        # write is compatible with the read. If however the viewed input is passed
        # to `TritonTemplateCaller`, then the write won't be compatible with the read,
        # and the prologue won't be fused.
        def foo(x, w, b):
            return aten.convolution(
                x + 1,
                w,
                b,
                stride=(1, 1),
                padding=(0, 0),
                dilation=(1, 1),
                transposed=False,
                output_padding=(0, 0),
                groups=1,
            )

        x = torch.randn(2, 33, 16, 16, device=GPU_TYPE)
        w = torch.randn(34, 33, 1, 1, device=GPU_TYPE)
        b = torch.randn(34, device=GPU_TYPE)

        class SingleMMConfigChoice(InductorChoices):
            def get_template_configs(
                self,
                kernel_inputs: KernelInputs,
                templates: list[KernelTemplate | ExternKernelChoice],
                op_name: str,
                kwarg_overrides: dict[str, dict[str, Any]] | None = None,
            ):
                return super().get_template_configs(
                    kernel_inputs, templates, op_name, kwarg_overrides
                )[:1]

        with V.set_choices_handler(SingleMMConfigChoice()):
            result_compile = torch.compile(foo)(x, w, b)
        result_eager = foo(x, w, b)

        # If the prologue has been fused this should fail
        torch.testing.assert_close(result_compile, result_eager)

        # There should not be any autotuning
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 0)

    @patches
    @torch._inductor.config.patch(conv_1x1_as_mm=False)
    def test_convolution2_group(self):
        @torch.compile
        def foo(x, w, b):
            return aten.convolution(
                x,
                w,
                b,
                stride=(1, 1),
                padding=(1, 1),
                dilation=(1, 1),
                transposed=False,
                output_padding=(0, 0),
                groups=32,  # group is not 1
            )

        foo(
            torch.randn(1, 32, 16, 16, device=GPU_TYPE),
            torch.randn(32, 1, 3, 3, device=GPU_TYPE),
            torch.randn(32, device=GPU_TYPE),
        )
        # Autotuning checks correctness of each version
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_convolution_depthwise_conv1d(self):
        @torch.compile
        def foo(x, w, b):
            return aten.convolution(
                x,
                w,
                b,
                stride=(1,),
                padding=(4,),
                dilation=(1,),
                transposed=False,
                output_padding=(0,),
                groups=128,
            )

        foo(
            torch.randn(2, 128, 202, device=GPU_TYPE),
            torch.randn(128, 1, 9, device=GPU_TYPE),
            torch.randn(128, device=GPU_TYPE),
        )
        if not torch.version.hip:
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    @patches
    def test_convolution_depthwise_conv1d_no_bias(self):
        @torch.compile
        def foo(x, w):
            return aten.convolution(
                x,
                w,
                None,
                stride=(2,),
                padding=(1,),
                dilation=(1,),
                transposed=False,
                output_padding=(0,),
                groups=64,
            )

        foo(
            torch.randn(4, 64, 100, device=GPU_TYPE),
            torch.randn(64, 1, 3, device=GPU_TYPE),
        )
        if not torch.version.hip:
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    def test_TritonTemplateCaller_str(self):
        """
        Make sure str(TritonTemplateCaller) does not raise exceptions.
        """
        module_path = "abc.py"
        bmreq = TritonBenchmarkRequest(
            module_path=module_path,
            module_cache_key=None,
            kernel_name=None,
            extra_args=None,
            num_stages=None,
            num_warps=None,
            num_consumer_groups=None,
            num_buffers_warp_spec=None,
            input_tensor_meta=None,
            output_tensor_meta=None,
        )
        caller = select_algorithm.TritonTemplateCaller(
            None, None, None, None, "extra", bmreq
        )
        caller_str = str(caller)
        self.assertEqual(caller_str, f"TritonTemplateCaller({module_path}, extra)")


class TestBenchmarkChoiceFailures(TestCase):
    """A choice whose kernel fails in a compile-pool worker is handled like the
    same failure in process; a broken pool is still re-raised."""

    def _benchmark(self, exc):
        good, bad = unittest.mock.Mock(), unittest.mock.Mock()

        def benchmark_choice(choice, autotune_args):
            if choice is bad:
                raise exc
            return 1.0

        with patch.object(
            select_algorithm.AlgorithmSelectorCache,
            "benchmark_choice",
            side_effect=benchmark_choice,
        ):
            timings = select_algorithm.AlgorithmSelectorCache.benchmark_choices(
                [bad, good], None
            )
        return timings, bad, good

    def _pool_failure(self, job):
        # Worker-side job wrapper and parent-side future resolution, pickled.
        from concurrent.futures import Future

        from torch._inductor.compile_worker.subproc_pool import (
            SubprocMain,
            SubprocPickler,
            SubprocPool,
        )

        pickler = SubprocPickler()
        future = Future()
        data = SubprocMain.do_job(pickler, 0, pickler.dumps(job))
        SubprocPool._resolve_future(future, pickler.loads(data))
        return future.exception()

    def test_worker_compile_failure_drops_choice(self):
        msg = "PassManager::run failed"
        for job in (
            functools.partial(_raise, RuntimeError(msg)),
            # doesn't pickle: comes back as its builtin base, RuntimeError
            functools.partial(_raise_unpicklable, msg),
        ):
            with self.subTest(job.func.__name__):
                failure = self._pool_failure(job)
                self.assertIs(type(failure.__cause__), RuntimeError)
                timings, bad, good = self._benchmark(failure)
                self.assertEqual(timings, {bad: float("inf"), good: 1.0})

    @requires_triton()
    def test_triton_compilation_error_drops_choice(self):
        from triton.compiler.errors import CompilationError

        error = CompilationError(None, ast.AST(), "Descriptor block shape too small")
        for exc in (error, self._pool_failure(functools.partial(_raise, error))):
            with self.subTest(type(exc).__name__):
                timings, bad, good = self._benchmark(exc)
                self.assertEqual(timings, {bad: float("inf"), good: 1.0})

    def test_worker_fatal_failure_and_broken_pool_reraise(self):
        from torch._inductor.compile_worker.subproc_pool import SubprocException

        failure = self._pool_failure(functools.partial(_raise, ValueError("bad")))
        with self.assertRaises(SubprocException) as ctx:
            self._benchmark(failure)
        self.assertIsInstance(ctx.exception.__cause__, ValueError)

        broken = SubprocException("SubprocPool failed to deliver a result for job 0")
        with self.assertRaisesRegex(SubprocException, "failed to deliver"):
            self._benchmark(broken)

        with self.assertRaisesRegex(AssertionError, "Incorrect result from choice"):
            self._benchmark(
                self._pool_failure(functools.partial(_raise, AssertionError()))
            )


class _UnpicklableError(RuntimeError):
    def __reduce__(self):
        raise TypeError("not picklable")


def _raise(exc):
    raise exc


def _raise_unpicklable(msg):
    raise _UnpicklableError(msg)


class TestSelectAlgorithmOnlyXPU(TestBaseCase):
    @unittest.skipIf(GPU_TYPE != "xpu", "XPU only")
    @patches
    @inductor_config.patch(max_autotune_gemm_backends="TRITON")
    def test_mm_plus_mm_xpu_ascending_k_loop(self):
        # Regression: triton-xpu miscompiles descending-K loops
        # (range(K1, 0, -BLOCK_K)) when the K loop runs more than one iteration,
        # so XPU must render both mm_plus_mm K loops ascending.
        def foo(a, b, c, d):
            return (a @ b) + (c @ d)

        a = torch.randn(512, 512, device=GPU_TYPE)
        b = torch.randn(512, 512, device=GPU_TYPE)
        c = torch.randn(512, 512, device=GPU_TYPE)
        d = torch.randn(512, 512, device=GPU_TYPE)
        _, code = run_and_get_code(torch.compile(foo), a, b, c, d)
        code = code[0]
        # K1 is the mm_plus_mm template's K variable (plain mm uses K), so its
        # presence proves the fused template was selected and that it ascended.
        self.assertIn("tl.cdiv(K1, BLOCK_K)", code)
        FileCheck().check_not("range(K1, 0, -").run(code)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU only")
    @patches
    @inductor_config.patch(max_autotune_gemm_backends="TRITON")
    def test_bmm_xpu_ascending_k_loop(self):
        # Same regression guard for bmm (also used by baddbmm). K=512 keeps the
        # K loop multi-iteration for every admissible BLOCK_K (< 128).
        def foo(a, b):
            return torch.bmm(a, b)

        a = torch.randn(2, 128, 512, device=GPU_TYPE)
        b = torch.randn(2, 512, 128, device=GPU_TYPE)
        _, code = run_and_get_code(torch.compile(foo), a, b)
        code = code[0]
        self.assertIn("triton_tem_fused_bmm", code)
        FileCheck().check_not("range(K, 0, -").run(code)


class TestSelectAlgorithmCleanup(TestCase):
    def test_benchmark_only_clears_matching_precompile_cache_entry(self):
        """
        Autotune cleanup should release only the closure for the active site.
        Clearing the whole precompile cache regresses compile-time reuse for
        unrelated autotune sites.
        """
        cache = select_algorithm.AlgorithmSelectorCache()
        cache.precompile_cache = {"keep": dict, "drop": dict}

        with patch.object(cache, "make_benchmark_fn", return_value=lambda _choices: {}):
            cache.benchmark([], [], unittest.mock.Mock(), None, precompile_key="drop")

        self.assertIn("keep", cache.precompile_cache)
        self.assertNotIn("drop", cache.precompile_cache)

    def test_release_benchmark_artifacts_closes_and_clears_state(self):
        """
        Benchmark-only autotuners own temporary launchers and compile results.
        Cleanup must close their module owners and clear the references that
        otherwise keep Triton ``CompiledKernel`` objects alive.
        """
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        closed = []

        class FakeKernel:
            def __init__(self, name):
                self.name = name

            def close(self):
                closed.append(self.name)

        class FakeCompileResult:
            def __init__(self, name):
                self.kernel = FakeKernel(name)

        def fake_launcher():
            return None

        launcher_kernel = FakeKernel("launcher")
        fake_launcher.__self__ = launcher_kernel  # type: ignore[attr-defined]

        autotuner = object.__new__(CachingAutotuner)
        autotuner.launchers = [fake_launcher]
        autotuner.compile_results = [FakeCompileResult("compile_result")]
        autotuner.benchmark_failure_reasons = {fake_launcher: "failed"}
        autotuner._cached_launcher = fake_launcher
        autotuner._debug_call = object()

        autotuner.release_benchmark_artifacts()

        self.assertEqual(closed, ["launcher", "compile_result"])
        self.assertEqual(autotuner.launchers, [])
        self.assertEqual(autotuner.compile_results, [])
        self.assertEqual(autotuner.benchmark_failure_reasons, {})
        self.assertIsNone(autotuner._cached_launcher)
        self.assertIsNone(autotuner._debug_call)


class TestExternKernelCaller(TestCase):
    def test_extern_cudagraph_benchmark_rotates_selected_inputs(self):
        from torch._inductor.runtime.benchmarking import benchmarker

        input_meta, output_meta = self._mm_tensor_metas()
        request = ExternKernelGPUBenchmarkRequest(
            kernel_name="mm",
            input_tensor_meta=input_meta,
            output_tensor_meta=output_meta,
            extra_args=[],
            callable_path="extern_kernels.mm",
            cudagraph_unroll=4,
            cudagraph_cold_cache_input_indices=(1,),
        )
        inputs = tuple(torch.randn(64, 64) for _ in range(2))
        out = torch.empty(64, 64)
        run_fns = [unittest.mock.Mock(), unittest.mock.Mock()]
        make_run_fn = unittest.mock.Mock(return_value=run_fns[1])
        device_interface = unittest.mock.Mock()
        device_interface.device.return_value = contextlib.nullcontext()
        device_interface.get_device_properties.return_value.L2_cache_size = 1

        def run_cudagraph_benchmark(fn, *, device_type, cudagraph_unroll):
            self.assertEqual(device_type, "cuda")
            self.assertEqual(cudagraph_unroll, 4)
            for _ in range(cudagraph_unroll):
                fn()
            return 1.25

        with (
            patch.object(
                request,
                "_get_benchmark_device",
                return_value=(device_interface, "cuda", 0),
            ),
            patch.object(request, "make_run_fn", new=make_run_fn),
            patch.object(
                benchmarker,
                "benchmark_gpu_with_cuda_graph",
                side_effect=run_cudagraph_benchmark,
            ),
        ):
            self.assertEqual(
                request.do_bench_with_cudagraphs(run_fns[0], *inputs, out=out),
                1.25,
            )

        make_run_fn.assert_called_once()
        rotated_inputs = make_run_fn.call_args.args
        self.assertIs(rotated_inputs[0], inputs[0])
        self.assertIsNot(rotated_inputs[1], inputs[1])
        self.assertEqual(rotated_inputs[1], inputs[1])
        rotated_out = make_run_fn.call_args.kwargs["out"]
        self.assertIsNot(rotated_out, out)
        self.assertEqual(rotated_out.size(), out.size())
        self.assertEqual(rotated_out.stride(), out.stride())
        for run_fn in run_fns:
            self.assertEqual(run_fn.call_count, 2)
        device_interface.synchronize.assert_called_once()

    @requires_gpu()
    @patches
    @torch._inductor.config.patch(max_autotune_gemm_backends="ATEN")
    def test_extern_kernel_tensor_meta_failure(self):
        """
        Test that when TensorMeta.from_irnodes fails during ExternKernelCaller
        initialization, a warning is logged with the correct message.
        """
        from unittest.mock import patch

        def fn(a, b):
            return torch.mm(a, b)

        a = torch.randn(64, 64, device=GPU_TYPE)
        b = torch.randn(64, 64, device=GPU_TYPE)
        benchmark_device_types = []
        original_init = ExternKernelGPUBenchmarkRequest.__init__

        def capture_request(request, *args, **kwargs):
            benchmark_device_types.append(kwargs.get("benchmark_device_type"))
            original_init(request, *args, **kwargs)

        with (
            patch.object(
                TensorMeta, "from_irnodes", side_effect=ValueError("Mocked failure")
            ),
            patch.object(
                ExternKernelGPUBenchmarkRequest,
                "__init__",
                capture_request,
            ),
        ):
            with self.assertLogs(
                "torch._inductor.select_algorithm", level="WARNING"
            ) as log_context:
                compiled_fn = torch.compile(fn)
                result = compiled_fn(a, b)

        self.assertTrue(
            any(
                "Constructing input/output tensor meta failed for Extern Choice"
                in message
                for message in log_context.output
            ),
            lambda msg: f"{msg}\nExpected warning message not found in logs: {log_context.output}",
        )

        expected = torch.mm(a, b)
        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)
        self.assertTrue(benchmark_device_types)
        self.assertTrue(
            all(device_type == a.device.type for device_type in benchmark_device_types)
        )

    @patches
    def test_extern_kernel_caller_hash_key_deduplication(self):
        def fn(a, b, c, d):
            # Two identical matmuls with same shapes
            result1 = torch.mm(a, b)
            result2 = torch.mm(c, d)
            return result1 + result2

        # Use identical shapes for all tensors
        shape = (64, 64)
        a = torch.randn(*shape, device=GPU_TYPE)
        b = torch.randn(*shape, device=GPU_TYPE)
        c = torch.randn(*shape, device=GPU_TYPE)
        d = torch.randn(*shape, device=GPU_TYPE)

        compiled_fn = torch.compile(fn)
        result = compiled_fn(a, b, c, d)

        # Verify correctness
        expected = torch.mm(a, b) + torch.mm(c, d)
        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)

        # Only autotune once, cache hit
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    # gfx942: the 128x128x64 / 8-warp Triton candidate is miscompiled by the AMD
    # block-pingpong schedule (LDS race, stale-by-one-BLOCK_K A operands), so the
    # autotune correctness check fails intermittently; the compile-worker pool
    # does not forward TRITON_HIP_USE_BLOCK_PINGPONG, so it cannot be disabled
    # per test. https://github.com/triton-lang/triton/issues/11696
    @skipIfRocmArch(MI300_ARCH)
    @patches
    def test_extern_kernel_benchmark_valid_timing(self):
        def fn(a, b):
            return torch.mm(a, b)

        # Use larger matrices to ensure measurable timing
        a = torch.randn(256, 256, device=GPU_TYPE)
        b = torch.randn(256, 256, device=GPU_TYPE)

        compiled_fn = torch.compile(fn, mode="max-autotune-no-cudagraphs")
        result = compiled_fn(a, b)

        # Verify correctness
        expected = torch.mm(a, b)
        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)
        if not torch.version.hip:  # autotuning is not guaranteed to run on ROCm
            self.assertEqual(counters["inductor"]["select_algorithm_autotune"], 1)

    def _mm_tensor_metas(self):
        input_meta = [
            TensorMeta(
                device=torch.device(GPU_TYPE),
                dtype=torch.float32,
                sizes=(64, 64),
                strides=(64, 1),
                offset=0,
            ),
            TensorMeta(
                device=torch.device(GPU_TYPE),
                dtype=torch.float32,
                sizes=(64, 64),
                strides=(64, 1),
                offset=0,
            ),
        ]
        output_meta = TensorMeta(
            device=torch.device(GPU_TYPE),
            dtype=torch.float32,
            sizes=(64, 64),
            strides=(64, 1),
            offset=0,
        )
        return input_meta, output_meta

    @requires_gpu()
    def test_extern_kernel_benchmark_request_variations(self):
        """
        Test that ExternKernelBenchmarkRequest.benchmark behaves correctly across
        different configurations:
        - With has_out_variant=True
        - When out is None (tensors created from metadata)
        - When len(args) is 0

        The profile_bandwidth_with_do_bench_using_profiling variation lives in
        test_extern_kernel_benchmark_request_with_profiling, which needs Kineto.
        """
        input_meta, output_meta = self._mm_tensor_metas()

        # Test 1: has_out_variant=True with out=None and len(args)==0
        # This should call super().benchmark() which creates tensors from metadata
        request_out_variant = ExternKernelGPUBenchmarkRequest(
            kernel_name="mm",
            input_tensor_meta=input_meta,
            output_tensor_meta=output_meta,
            extra_args=[],
            callable_path="extern_kernels.mm",
            has_out_variant=True,
        )
        timing = request_out_variant.benchmark(out=None)
        self.assertIsInstance(timing, float)
        self.assertGreaterEqual(timing, 0.0)

        # Test 2: has_out_variant=False with out=None and len(args)==0
        # When has_out_variant=False but len(args)==0, it should still call super().benchmark()
        request_no_out_variant = ExternKernelGPUBenchmarkRequest(
            kernel_name="mm",
            input_tensor_meta=input_meta,
            output_tensor_meta=output_meta,
            extra_args=[],
            callable_path="extern_kernels.mm",
            has_out_variant=False,
        )
        timing = request_no_out_variant.benchmark(out=None)
        self.assertIsInstance(timing, float)
        self.assertGreaterEqual(timing, 0.0)

        # Test 3: has_out_variant=False with args provided
        # This should execute the non-out-variant path: call algo(*args) and copy result
        a = torch.randn(64, 64, device=GPU_TYPE)
        b = torch.randn(64, 64, device=GPU_TYPE)
        out = torch.empty(64, 64, device=GPU_TYPE)

        request_with_args = ExternKernelGPUBenchmarkRequest(
            kernel_name="mm",
            input_tensor_meta=input_meta,
            output_tensor_meta=output_meta,
            extra_args=[],
            callable_path="extern_kernels.mm",
            has_out_variant=False,
        )
        timing = request_with_args.benchmark(a, b, out=out)
        self.assertIsInstance(timing, float)
        self.assertGreaterEqual(timing, 0.0)
        # Verify that the output was copied correctly
        expected = torch.mm(a, b)
        torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)

    @requires_gpu()
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_extern_kernel_benchmark_request_with_profiling(self):
        """
        ExternKernelBenchmarkRequest.benchmark with
        profile_bandwidth_with_do_bench_using_profiling enabled, has_out_variant=False
        and len(args) > 0.

        do_bench_using_profiling times the kernel by capturing device events through
        the profiler, so a build without Kineto falls back to the legacy profiler and
        cannot run this path.
        """
        input_meta, output_meta = self._mm_tensor_metas()

        with config.patch(profile_bandwidth_with_do_bench_using_profiling=True):
            a = torch.randn(64, 64, device=GPU_TYPE)
            b = torch.randn(64, 64, device=GPU_TYPE)
            out = torch.empty(64, 64, device=GPU_TYPE)

            request_profiling = ExternKernelGPUBenchmarkRequest(
                kernel_name="mm",
                input_tensor_meta=input_meta,
                output_tensor_meta=output_meta,
                extra_args=[],
                callable_path="extern_kernels.mm",
                has_out_variant=False,
            )
            timing = request_profiling.benchmark(a, b, out=out)
            self.assertIsInstance(timing, float)
            self.assertGreaterEqual(timing, 0.0)


class TestDtypeViewAutotuning(TestCase):
    @requires_gpu()
    @unittest.skipIf(
        not hasattr(torch, "float4_e2m1fn_x2"),
        "float4_e2m1fn_x2 dtype not available",
    )
    @patches
    def test_benchmark_example_value_preserves_dtype_view(self):
        """
        Verify that benchmark_example_value preserves the dtype when the IR
        node is a dtype view (e.g. uint8 storage viewed as float4_e2m1fn_x2).
        """
        from torch._inductor import ir

        m, k = 256, 2048
        device = torch.device(GPU_TYPE)

        # We need a V.graph context for benchmark_example_value.
        # Compile a trivial function to set up V.graph, then call the
        # function under test within the compilation callback.
        captured_results = {}

        orig_lowering = torch._inductor.lowering.lowerings[aten.add.Tensor]

        def patched_lowering(*args, **kwargs):
            # We're inside compilation — V.graph is valid.
            # Construct a dtype-viewed IR node and test benchmark_example_value.
            base_layout = ir.FixedLayout(
                device=device, dtype=torch.uint8, size=[m, k], stride=[k, 1]
            )
            base_buf = ir.Buffer(name="test_buf", layout=base_layout)

            fp4_layout = ir.FixedLayout(
                device=device,
                dtype=torch.float4_e2m1fn_x2,
                size=[m, k],
                stride=[k, 1],
            )
            fp4_view = ir.ReinterpretView(data=base_buf, layout=fp4_layout)

            example = select_algorithm.AlgorithmSelectorCache.benchmark_example_value(
                fp4_view
            )
            captured_results["ir_dtype"] = fp4_view.get_dtype()
            captured_results["example_dtype"] = example.dtype
            captured_results["example_shape"] = tuple(example.shape)

            return orig_lowering(*args, **kwargs)

        torch._dynamo.reset()
        with patch.dict(
            torch._inductor.lowering.lowerings,
            {aten.add.Tensor: patched_lowering},
        ):
            compiled_fn = torch.compile(lambda x: x + 1)
            compiled_fn(torch.randn(4, device=device))

        self.assertIn("ir_dtype", captured_results, "Patched lowering was not called")
        self.assertEqual(
            captured_results["example_dtype"],
            torch.float4_e2m1fn_x2,
            lambda msg: f"{msg}\nbenchmark_example_value should preserve float4_e2m1fn_x2 dtype "
            f"after unwrapping the view, but got {captured_results['example_dtype']}",
        )
        self.assertEqual(captured_results["example_shape"], (m, k))


class TestGetInputsStorageSizeCheck(TestCase):
    def test_get_inputs_realloc_with_undersized_base(self):
        """
        Regression test: get_inputs compared storage size in bytes against
        needed size in elements.  For multi-byte dtypes the byte count
        exceeds the element count, so the check could miss cases where
        reallocation is required and torch.as_strided would crash.

        We mock benchmark_example_value to return a bf16 tensor whose
        storage is too small (in elements) for the IR node's padded
        strides, then call get_inputs with a mocked V.graph context.
        Without the fix the as_strided inside get_inputs raises
        RuntimeError; with the fix the reallocation branch fires.
        """
        from torch._inductor import ir

        device = torch.device("cpu")
        dtype = torch.bfloat16
        # Padded strides [100, 8, 1] with size [4, 5, 8] need 340
        # elements.  We give the base tensor only 200 elements (400
        # bytes), so 200 < 340 <= 400.
        node_size = [4, 5, 8]
        padded_strides = [100, 8, 1]
        base_elements = 200

        mock_graph = unittest.mock.MagicMock()
        mock_graph.sizevars.optimization_hints_with_override = (
            lambda exprs, hint_override=None: tuple(int(e) for e in exprs)
        )
        mock_graph.sizevars.optimization_hint_with_override = (
            lambda expr, hint_override=None: int(expr)
        )
        mock_graph.sizevars.optimization_hint = (
            lambda expr, fallback=None: int(expr) if expr is not None else fallback
        )
        mock_graph.buffer_layout_constraints = {}
        mock_graph.get_allocation_size = lambda node: node.get_size()

        with V.set_graph_handler(mock_graph):
            layout = ir.FixedLayout(
                device=device,
                dtype=dtype,
                size=node_size,
                stride=padded_strides,
            )
            buf = ir.Buffer(name="test_padded_buf", layout=layout)
            out_layout = ir.FixedLayout(
                device=device,
                dtype=dtype,
                size=node_size,
                stride=padded_strides,
            )

            def undersized_example(node, hint_override=None):
                if isinstance(node, ir.Layout):
                    sizes = tuple(int(s) for s in node.size)
                    strides = tuple(int(s) for s in node.stride)
                    needed = torch._prims_common.compute_required_storage_length(
                        sizes, strides, 0
                    )
                    t = torch.randn(needed, device=device, dtype=dtype)
                    return t.as_strided(sizes, strides, 0)
                return torch.randn(base_elements, device=device, dtype=dtype)

            with unittest.mock.patch.object(
                select_algorithm.AlgorithmSelectorCache,
                "benchmark_example_value",
                staticmethod(undersized_example),
            ):
                autotune_args = select_algorithm.AlgorithmSelectorCache.get_inputs(
                    choices=[],
                    input_nodes=[buf],
                    layout=out_layout,
                    input_gen_fns=None,
                )

            extern_inputs = autotune_args.extern.input_tensors
            self.assertEqual(len(extern_inputs), 1)
            self.assertEqual(extern_inputs[0].shape, torch.Size(node_size))


class TestGetInputsAddmmBias(TestCase):
    """
    Aten addmm benchmarks the original 1D bias while the Triton template
    benchmarks the bias expanded to [M, N], so get_inputs recovers the former
    from row 0 of the latter.  These drive that path directly: an M whose hint
    is 0 has no row 0 to recover from.
    """

    N = 8
    K = 4

    def _get_inputs(self, m):
        from torch._inductor import ir

        device = torch.device("cpu")
        dtype = torch.float32

        mock_graph = unittest.mock.MagicMock()
        mock_graph.sizevars.optimization_hints_with_override = (
            lambda exprs, hint_override=None: tuple(int(e) for e in exprs)
        )
        mock_graph.sizevars.optimization_hint_with_override = (
            lambda expr, hint_override=None: int(expr)
        )
        mock_graph.sizevars.optimization_hint = (
            lambda expr, fallback=None: int(expr) if expr is not None else fallback
        )
        mock_graph.buffer_layout_constraints = {}
        mock_graph.get_allocation_size = lambda node: node.get_size()

        def buf(name, size, stride):
            return ir.Buffer(
                name=name,
                layout=ir.FixedLayout(
                    device=device, dtype=dtype, size=size, stride=stride
                ),
            )

        with V.set_graph_handler(mock_graph):
            # The expanded bias and the 1D bias are distinct buffers, which is
            # what makes get_inputs reconcile the two.
            bias_2d = buf("bias_expanded", [m, self.N], [0, 1])
            bias_1d = buf("bias", [self.N], [1])
            mat1 = buf("mat1", [m, self.K], [self.K, 1])
            mat2 = buf("mat2", [self.K, self.N], [self.N, 1])

            extern_choice = unittest.mock.create_autospec(
                select_algorithm.ExternKernelCaller, instance=True
            )
            extern_choice.name = "addmm"
            extern_choice.input_nodes = [bias_1d, mat1, mat2]

            return select_algorithm.AlgorithmSelectorCache.get_inputs(
                choices=[extern_choice],
                input_nodes=[bias_2d, mat1, mat2],
                layout=ir.FixedLayout(
                    device=device, dtype=dtype, size=[m, self.N], stride=[self.N, 1]
                ),
                input_gen_fns=None,
            )

    def test_addmm_1d_bias(self):
        args = self._get_inputs(m=4)
        triton_bias = args.triton.input_tensors[0]
        extern_bias = args.extern.input_tensors[0]
        self.assertEqual(triton_bias.shape, torch.Size([4, self.N]))
        self.assertEqual(extern_bias.shape, torch.Size([self.N]))
        # Both choices must benchmark the same bias values.
        self.assertEqual(extern_bias, triton_bias[0])

    def test_addmm_1d_bias_zero_rows(self):
        args = self._get_inputs(m=0)
        self.assertEqual(args.triton.input_tensors[0].shape, torch.Size([0, self.N]))
        self.assertEqual(args.extern.input_tensors[0].shape, torch.Size([self.N]))


class TestGetInputsGeneratedView(TestCase):
    """
    input_gen_fns return the tensor an input holds at runtime. For a view input,
    layout-preserving choices (CuteDSL here) take that view, while Triton
    templates take the buffer under it and add the view's offset themselves.
    """

    def _get_inputs(self, gen_fn):
        from torch._inductor import ir
        from torch._inductor.codegen.cutedsl.cutedsl_template import (
            CuteDSLTemplateCaller,
        )

        device = torch.device("cpu")
        dtype = torch.float32

        mock_graph = unittest.mock.MagicMock()
        mock_graph.sizevars.optimization_hints_with_override = (
            lambda exprs, hint_override=None: tuple(int(e) for e in exprs)
        )
        mock_graph.sizevars.optimization_hint_with_override = (
            lambda expr, hint_override=None: int(expr)
        )
        mock_graph.sizevars.optimization_hint = (
            lambda expr, fallback=None: int(expr) if expr is not None else fallback
        )
        mock_graph.buffer_layout_constraints = {}
        mock_graph.get_allocation_size = lambda node: node.get_size()

        with V.set_graph_handler(mock_graph):
            buf = ir.Buffer(
                name="buf",
                layout=ir.FixedLayout(
                    device=device, dtype=dtype, size=[4, 8], stride=[8, 1]
                ),
            )
            # Rows 2-3, every other column.
            view = ir.ReinterpretView(
                data=buf,
                layout=ir.FixedLayout(
                    device=device, dtype=dtype, size=[2, 4], stride=[8, 2], offset=16
                ),
            )
            choice = unittest.mock.create_autospec(CuteDSLTemplateCaller, instance=True)
            choice.input_nodes = [view]
            return select_algorithm.AlgorithmSelectorCache.get_inputs(
                choices=[choice],
                input_nodes=[view],
                layout=ir.FixedLayout(
                    device=device, dtype=dtype, size=[2, 4], stride=[4, 1]
                ),
                input_gen_fns={0: gen_fn},
            )

    def test_view_over_benchmark_buffer(self):
        def gen_fn(node):
            cache = select_algorithm.AlgorithmSelectorCache
            value = cache.benchmark_example_view(
                node, cache.benchmark_example_value(node)
            )
            value.copy_(torch.arange(8.0).view(2, 4))
            return value

        args = self._get_inputs(gen_fn)
        (logical,) = args.extern.input_tensors
        (buffer,) = args.triton.input_tensors
        self.assertEqual(logical, torch.arange(8.0).view(2, 4))
        self.assertEqual(buffer.shape, torch.Size([4, 8]))
        self.assertEqual(buffer.stride(), (8, 1))
        self.assertEqual(buffer[2:, ::2], logical)

    def test_fresh_tensor(self):
        # A generator that allocates its own tensor has no buffer around it;
        # every choice gets the tensor itself.
        value = torch.arange(8.0).view(2, 4)
        args = self._get_inputs(lambda node: value)
        self.assertIs(args.triton.input_tensors[0], value)
        self.assertEqual(args.extern.input_tensors[0], value)


class TestTemplateRender(TestCase):
    @staticmethod
    def _template_kernel_has_atomic_add(code):
        template_kernels = code.split("@triton.jit\n")
        return any(
            kernel.startswith("def triton_tem")
            and "tl.atomic_add" in kernel.split("'''", 1)[0]
            for kernel in template_kernels
        )

    @requires_triton()
    def test_jit_lines_preserves_hip_options(self):
        kernel = unittest.mock.MagicMock()
        kernel.use_jit = False
        kernel.args.python_argdefs.return_value = ([], [], [], [])
        kernel.index_dtype = "tl.int32"
        kernel.output_node.get_device.return_value = torch.device("cuda")
        kernel.meta = {
            "matrix_instr_nonkdim": 16,
            "waves_per_eu": 0,
            "kpack": 1,
        }
        kernel.triton_meta = None
        kernel.inductor_meta_common.return_value = {}
        kernel.num_stages = 1
        kernel.num_warps = 4
        kernel.num_consumer_groups = 0
        kernel.num_buffers_warp_spec = 0

        with patch.object(
            select_algorithm,
            "triton_meta_device_props",
            return_value=unittest.mock.MagicMock(),
        ):
            TritonTemplateKernel.jit_lines(kernel)

        self.assertEqual(
            {
                key: kernel.triton_meta[key]
                for key in ("matrix_instr_nonkdim", "waves_per_eu", "kpack")
            },
            {
                "matrix_instr_nonkdim": 16,
                "waves_per_eu": 0,
                "kpack": 1,
            },
        )

    @requires_gpu()
    @requires_triton()
    @config.patch(cuda_backend="triton")
    def test_finalized_subclass_hooks(self):
        """
        Tests that all registered triton template hooks have been finalized,
        especially in the case that the hooks are finalized manually by the
        caller i.e. by calling template.finalize_hook(hook_name)
        """
        hook_identifier = "# CUSTOM_HOOK"

        class ExtensionTritonTemplateKernel(TritonTemplateKernel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._register_extra_template_env_fns(
                    self.custom_hook,
                )

            def custom_hook(self) -> str:
                """
                Custom hook that just returns a test string for validation
                """

                def hook() -> str:
                    return hook_identifier

                return self._register_hook("<CUSTOM_HOOK>", hook)

            def inductor_meta_common(self):
                return super().inductor_meta_common()

        class ExtensionTritonTemplate(TritonTemplate):
            kernel_type = ExtensionTritonTemplateKernel

        add_template = ExtensionTritonTemplate(
            name="add",
            grid=lambda *args, **kwargs: (1, 1, 1),
            source=(
                r"""
{{def_kernel("A", "B")}}
    {{custom_hook()}}
    xoffset = tl.program_id(0)
    xindex = xoffset + tl.arange(0, XBLOCK)
    xmask = tl.full([XBLOCK], True, tl.int1)
    tmp0 = tl.load(A + xindex)
    tmp1 = tl.load(B + xindex)
    tmp2 = tmp0 + tmp1
    {{store_output(("xindex",), "tmp2", mask="xmask", val_shape=("XBLOCK",))}}
    """
            ),
        )

        XBLOCK = 32
        custom_triton_meta = {"foo": "bar"}

        def add_override(a, b, alpha=None):
            layout = FixedLayout(a.get_device(), a.get_dtype(), a.get_size())
            choices = []
            add_template.maybe_append_choice(
                choices,
                input_nodes=(a, b),
                layout=layout,
                num_stages=1,
                num_warps=2,
                XBLOCK=XBLOCK,
                triton_meta=custom_triton_meta,
            )
            node, _ = autotune_select_algorithm("add", choices, [a, b], layout)
            return node

        with patch_lowering(
            {
                torch.ops.aten.add.Tensor: (
                    add_override,
                    True,
                    ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
                    False,
                )
            }
        ):

            @torch.compile
            def add(a, b):
                return a + b

            a = torch.zeros((XBLOCK,), device=GPU_TYPE)
            b = torch.zeros((XBLOCK,), device=GPU_TYPE)

            _result, kernels = run_and_get_kernels(add, a, b)
            if len(kernels) != 1:
                raise AssertionError
            if hook_identifier not in kernels[0]:
                raise AssertionError
            FileCheck().check("triton_meta=").check(str(custom_triton_meta)).run(
                kernels[0]
            )

    @requires_gpu()
    @requires_triton()
    @config.patch(cuda_backend="triton")
    @unittest.skipIf(TEST_XPU, "https://github.com/pytorch/pytorch/issues/179959")
    def test_external_template_prologue_epilogue_fusion(self):
        """
        Tests prologue fusion, epilogue fusion, and extra inputs through the
        ExternalTritonTemplateKernel render()-based path.

        Compiled function: relu(template_add(a, sigmoid(b))) * bias
          - Prologue: sigmoid(b) fused into template as <LOAD_INPUT_B>
          - Epilogue: relu(...) * bias fused into template as <STORE_OUTPUT_0>
          - Extra inputs: bias is read by the epilogue but is not among the
            template's original inputs, exercising kernel._extra_inputs
        """
        import torch._inductor.ir as ir
        from torch._inductor.ir import OrderedSet
        from torch._inductor.utils import Placeholder, run_and_get_code

        XBLOCK = 128
        render_called = [False]

        # Template source with placeholders filled in by render()
        _MOCK_ADD_KERNEL_TEMPLATE = (
            "import triton\n"
            "import triton.language as tl\n"
            "import torch\n"
            "from torch._inductor.runtime import triton_helpers\n"
            "\n"
            "@triton.jit\n"
            "def _mock_inner_add(A, B, {out_param}{extra_sig},"
            " numel, XBLOCK: tl.constexpr):\n"
            "    xoffset = tl.program_id(0) * XBLOCK\n"
            "    xindex = xoffset + tl.arange(0, XBLOCK)\n"
            "    xmask = xindex < numel\n"
            "    a = tl.load(A + xindex, mask=xmask)\n"
            "{prologue_load_b}"
            "    _kernel_val_0 = a + b\n"
            "    x_epilogue0_0 = xindex\n"
            "    _tile_mask_0 = xmask\n"
            "    <STORE_OUTPUT_0>\n"
            "\n"
            "def {kernel_name}(A, B, {out_param}{extra_sig}, numel):\n"
            "    grid = ((numel + {xblock} - 1) // {xblock},)\n"
            "    _mock_inner_add[grid]("
            "A, B, {out_param}{extra_sig}, numel, XBLOCK={xblock})\n"
            "    return {out_param}\n"
        )

        def render(tb, kernel):
            render_called[0] = True

            # Set up all fusion hooks in one call
            kernel._setup_fusion_hooks()

            # --- Prologue handling for B ---
            b_arg = tb.inputs[1].get_name()
            prologue_load_b = "    b = tl.load(B + xindex, mask=xmask)\n"
            if kernel._prologue_source_buffers.get("B") is not None:
                b_arg = kernel._prologue_source_buffers["B"]
                prologue_load_b = (
                    "    _prologue_B_xindex = xindex\n"
                    "    _prologue_B_xmask = xmask\n"
                    "    <LOAD_INPUT_B>\n"
                    "    b = _prologue_B_result\n"
                )

            call_args = [tb.inputs[0].get_name(), b_arg]

            # --- Epilogue handling ---
            out_param = "result"
            out_arg = tb.name
            for buf, param in kernel._extra_store_targets.items():
                out_param = param
                out_arg = buf
                break

            call_args.append(out_arg)

            # --- Extra inputs ---
            extra_params = []
            for buf_name, param_name in kernel._extra_inputs.items():
                extra_params.append(param_name)
                call_args.append(buf_name)

            numel = tb.get_size()[0]
            call_args.append(str(numel))

            extra_sig = ", " + ", ".join(extra_params) if extra_params else ""

            source = _MOCK_ADD_KERNEL_TEMPLATE.format(
                out_param=out_param,
                extra_sig=extra_sig,
                prologue_load_b=prologue_load_b,
                kernel_name=str(Placeholder.KERNEL_NAME),
                xblock=XBLOCK,
            )

            kernel._call_args = call_args

            return PartialRender(source, kernel.render_hooks)

        def add_override(a, b, alpha=None):
            layout = FixedLayout(a.get_device(), a.get_dtype(), a.get_size())
            a = ir.ExternKernel.require_stride1(ir.ExternKernel.realize_input(a))
            b = ir.ExternKernel.require_stride1(ir.ExternKernel.realize_input(b))
            tb = MockExternalTemplateBuffer(layout, [a, b], render)
            # Allow prologue fusion on input B (sigmoid(b) can be absorbed so
            # the template reads b directly)
            tb.load_input_fusion_allowed_inputs = OrderedSet([b.get_name()])
            tb.epilogue_fusable_outputs = {tb.name: "result"}
            return ir.TensorBox.create(tb)

        with patch_lowering(
            {
                torch.ops.aten.add.Tensor: (
                    add_override,
                    True,
                    ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
                    False,
                )
            }
        ):

            @torch.compile
            def f(a, b, bias):
                # Use * for bias so it doesn't trigger add_override again
                return torch.relu(a + torch.sigmoid(b)) * bias

            a = torch.randn(32, device=GPU_TYPE)
            b = torch.randn(32, device=GPU_TYPE)
            bias = torch.randn(32, device=GPU_TYPE)

            result, (code,) = run_and_get_code(f, a, b, bias)
            expected = torch.relu(a + torch.sigmoid(b)) * bias
            torch.testing.assert_close(result, expected)

            # Verify render() was called (new protocol)
            self.assertTrue(render_called[0])
            # Verify template kernel was used
            self.assertIn("_mock_inner_add", code)
            # Verify epilogue fusion: relu fused via hook
            self.assertIn("maximum", code)
            # Verify prologue fusion: sigmoid fused via hook
            self.assertIn("tl.sigmoid", code)

    def _patch_multi_output_external_add(self, boxes):
        """Lower aten.add.Tensor to an external template with a
        MultiOutputLayout whose outputs come from build_multi_outputs, as
        Helion's kernels do under torch.compile. The kernel allocates and
        returns its output, and the boxes build_multi_outputs returns are
        appended to ``boxes``."""
        import torch._inductor.ir as ir
        from torch._inductor.utils import Placeholder

        source = (
            "import triton\n"
            "import triton.language as tl\n"
            "import torch\n"
            "\n"
            "@triton.jit\n"
            "def _mock_multi_output_add(A, B, OUT, numel, XBLOCK: tl.constexpr):\n"
            "    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)\n"
            "    xmask = xindex < numel\n"
            "    a = tl.load(A + xindex, mask=xmask)\n"
            "    b = tl.load(B + xindex, mask=xmask)\n"
            "    tl.store(OUT + xindex, a + b, mask=xmask)\n"
            "\n"
            "def {kernel_name}(A, B):\n"
            "    out = torch.empty_like(A)\n"
            "    numel = A.numel()\n"
            "    grid = (triton.cdiv(numel, 128),)\n"
            "    _mock_multi_output_add[grid](A, B, out, numel, XBLOCK=128)\n"
            "    return (out,)\n"
        )

        def render(tb, kernel):
            kernel._setup_fusion_hooks()
            kernel._call_args = [inp.get_name() for inp in tb.inputs]
            return PartialRender(
                source.format(kernel_name=str(Placeholder.KERNEL_NAME)),
                kernel.render_hooks,
            )

        class MultiOutputTemplateBuffer(MockExternalTemplateBuffer):
            # The kernel allocates and returns its outputs; the template
            # buffer itself holds no data.
            def should_allocate(self):
                return False

            def get_size(self):
                return next(iter(self._multi_output_children.values())).get_size()

        def add_override(a, b, alpha=None):
            a = ir.ExternKernel.require_contiguous(ir.ExternKernel.realize_input(a))
            b = ir.ExternKernel.require_contiguous(ir.ExternKernel.realize_input(b))
            tb = MultiOutputTemplateBuffer(
                ir.MultiOutputLayout(device=a.get_device()), [a, b], render
            )
            out = V.graph.current_node.meta["val"]
            # The same tensor listed twice is one output with one box.
            first, second = ir.TemplateBuffer.build_multi_outputs(tb, (out, out))
            boxes.extend((first, second))
            return first

        return patch_lowering(
            {
                torch.ops.aten.add.Tensor: (
                    add_override,
                    True,
                    ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
                    False,
                )
            }
        )

    def _check_multi_output_boxes(self, boxes):
        import torch._inductor.ir as ir

        self.assertEqual(len(boxes), 2)
        self.assertIs(boxes[0], boxes[1])
        self.assertIsInstance(boxes[0], ir.TensorBox)
        self.assertIsInstance(boxes[0].data, ir.StorageBox)
        self.assertIsInstance(boxes[0].data.data, ir.MultiOutput)

    @requires_gpu()
    @requires_triton()
    @config.patch(cuda_backend="triton")
    @unittest.skipIf(TEST_XPU, "https://github.com/pytorch/pytorch/issues/179959")
    def test_external_multi_output_template_output_returned_and_reused(self):
        """A multi-output template's output that the graph returns and also
        uses again lowers. GraphLowering.run_node reads result.data.data for
        such a node, which failed on a bare TensorBox(MultiOutput) with
        "'MultiOutput' object has no attribute 'data'"."""
        boxes = []
        with self._patch_multi_output_external_add(boxes):

            @torch.compile
            def f(a, b):
                out = a + b
                return out, out * 2

            a = torch.randn(32, device=GPU_TYPE)
            b = torch.randn(32, device=GPU_TYPE)
            (out, doubled), (code,) = run_and_get_code(f, a, b)

        torch.testing.assert_close(out, a + b)
        torch.testing.assert_close(doubled, (a + b) * 2)
        self.assertIn("_mock_multi_output_add", code)
        # The template's kernel and Inductor's kernel for out * 2.
        self.assertEqual(code.count("@triton.jit"), 2)
        self._check_multi_output_boxes(boxes)

    @requires_gpu()
    @requires_triton()
    @config.patch(cuda_backend="triton")
    @unittest.skipIf(TEST_XPU, "https://github.com/pytorch/pytorch/issues/179959")
    def test_external_multi_output_template_output_returned_directly(self):
        """A multi-output template's output that the graph returns is the
        template's own buffer. A bare TensorBox(MultiOutput) was not seen as
        realized, so ExternKernel.realize_input copied it with an extra
        pointwise kernel."""
        boxes = []
        with self._patch_multi_output_external_add(boxes):

            @torch.compile
            def f(a, b):
                return a + b

            a = torch.randn(32, device=GPU_TYPE)
            b = torch.randn(32, device=GPU_TYPE)
            out, (code,) = run_and_get_code(f, a, b)

        torch.testing.assert_close(out, a + b)
        self.assertIn("_mock_multi_output_add", code)
        # The template's kernel and no copy kernel.
        self.assertEqual(code.count("@triton.jit"), 1)
        self._check_multi_output_boxes(boxes)

    @inductor_config.patch(
        {
            "epilogue_fusion_first": True,
            "epilogue_fusion_with_atomic_add": True,
            "max_autotune_gemm_backends": "TRITON",
        }
    )
    @requires_gpu()
    @requires_triton()
    @patches
    def test_template_atomic_add_epilogue_fusion(self):
        from torch._inductor.utils import run_and_get_code

        def fn(a, b, index, out):
            mm = torch.matmul(a, b)
            return out.index_add_(0, index, mm)

        a = torch.randn(64, 64, device=GPU_TYPE)
        b = torch.randn(64, 64, device=GPU_TYPE)
        index = torch.arange(64, device=GPU_TYPE) // 2
        out = torch.randn(32, 64, device=GPU_TYPE)

        expected = fn(a, b, index, out.clone())
        opt_fn = torch.compile(fn, mode="max-autotune-no-cudagraphs")
        actual, (code,) = run_and_get_code(opt_fn, a, b, index, out.clone())

        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        self.assertTrue(self._template_kernel_has_atomic_add(code))

    @inductor_config.patch(
        {
            "epilogue_fusion_first": True,
            "epilogue_fusion_with_atomic_add": False,
            "max_autotune_gemm_backends": "TRITON",
        }
    )
    @requires_gpu()
    @requires_triton()
    @patches
    def test_template_atomic_add_epilogue_fusion_disabled(self):
        from torch._inductor.utils import run_and_get_code

        def fn(a, b, index, out):
            mm = torch.matmul(a, b)
            return out.index_add_(0, index, mm)

        a = torch.randn(64, 64, device=GPU_TYPE)
        b = torch.randn(64, 64, device=GPU_TYPE)
        index = torch.arange(64, device=GPU_TYPE) // 2
        out = torch.randn(32, 64, device=GPU_TYPE)

        expected = fn(a, b, index, out.clone())
        opt_fn = torch.compile(fn, mode="max-autotune-no-cudagraphs")
        actual, (code,) = run_and_get_code(opt_fn, a, b, index, out.clone())

        self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
        self.assertIn("tl.atomic_add", code)
        self.assertFalse(self._template_kernel_has_atomic_add(code))


@requires_triton()
@unittest.skipIf(
    not torch.cuda.is_available() or torch.version.hip,
    "small bmm template is CUDA-only",
)
class TestSmallBmmTemplate(TestCase):
    """Default-mode Triton bmm choice for small matrices (bmm_small_template)."""

    def setUp(self):
        super().setUp()
        if not is_big_gpu():
            return self.skipTest("Need a big GPU for Triton templates")
        self.enterContext(inductor_config.patch(bmm_small_template=True))
        # The template is offered only on SM 10.0. Patch the check so these
        # tests run on any CUDA GPU.
        self.enterContext(self._patch_cc(100))
        # Record whether the template is offered, and select it when it is.
        self.offered = []

        def keep_template(choices):
            templates = [
                c
                for c in choices
                if isinstance(c, select_algorithm.TritonTemplateCaller)
            ]
            self.offered.append(bool(templates))
            return templates or choices

        select_algorithm.clear_preprocessing_fns()
        select_algorithm.add_preprocessing_fn(keep_template)
        self.addCleanup(select_algorithm.clear_preprocessing_fns)

    def _inputs(self, b, m, n, k, dtype=torch.bfloat16):
        return (
            torch.randn(b, m, k, device=GPU_TYPE, dtype=dtype),
            torch.randn(b, k, n, device=GPU_TYPE, dtype=dtype),
        )

    def _patch_cc(self, cc):
        return patch(
            "torch._inductor.heuristics.template.triton.DeviceProperties",
            **{"create.return_value.cc": cc},
        )

    def _check(self, offered, fn, *args):
        # Compare with eager, and check that the template is offered and used.
        out, code = run_and_get_code(torch.compile(fn), *args)
        self.assertEqual(out, fn(*args))
        self.assertEqual(self.offered, [offered])
        code = "\n".join(code)
        self.assertEqual("extern_kernels.bmm" in code, not offered)
        return code

    @parametrize(
        "b,m,n,k,dtype,offered",
        (
            subtest((4096, 16, 128, 8, torch.bfloat16, True), name="wide"),
            subtest((4096, 128, 16, 16, torch.float16, True), name="tall"),
            subtest((4096, 24, 64, 24, torch.bfloat16, True), name="partial_blocks"),
            subtest((4096, 16, 64, 64, torch.bfloat16, True), name="k_entry_bounds"),
            subtest((4096, 64, 16, 32, torch.bfloat16, True), name="rows_k_bound"),
            subtest((4096, 8, 96, 32, torch.bfloat16, True), name="cols_k_bound"),
            subtest((164, 16, 128, 8, torch.bfloat16, True), name="size_cutoff"),
            subtest((163, 16, 128, 8, torch.bfloat16, False), name="under_cutoff"),
            subtest((4096, 16, 16, 65, torch.bfloat16, False), name="large_k"),
            subtest((4096, 33, 16, 64, torch.bfloat16, False), name="rows_large_k"),
            subtest((4096, 16, 65, 48, torch.bfloat16, False), name="cols_large_k"),
            subtest((4096, 24, 64, 64, torch.bfloat16, False), name="large_entry"),
            subtest((4096, 0, 128, 8, torch.bfloat16, False), name="empty"),
            subtest((4096, 16, 64, 8, torch.float32, False), name="float32"),
        ),
    )
    def test_shapes(self, b, m, n, k, dtype, offered):
        self._check(offered, torch.bmm, *self._inputs(b, m, n, k, dtype))

    @parametrize(
        "patches,cc",
        (
            subtest(({"bmm_small_template": False}, 100), name="flag_off"),
            subtest(({"deterministic": True}, 100), name="deterministic"),
            subtest(({"batch_invariant": True}, 100), name="batch_invariant"),
            subtest(({}, 103), name="sm103"),
        ),
    )
    def test_disabled(self, patches, cc):
        with config.patch(patches), self._patch_cc(cc):
            self._check(False, torch.bmm, *self._inputs(4096, 16, 128, 8))

    def test_out_dtype(self):
        def fn(a, b):
            return torch.bmm(a, b, out_dtype=torch.float32)

        self._check(False, fn, *self._inputs(4096, 16, 128, 8))

    def test_dynamic_matrix_dim(self):
        a, b = self._inputs(4096, 16, 128, 16)
        torch._dynamo.mark_dynamic(a, 1, min=2, max=32)
        self._check(False, torch.bmm, a, b)

    def test_dynamic_batch_under_cutoff(self):
        a, b = self._inputs(64, 16, 128, 8)
        torch._dynamo.mark_dynamic(a, 0, min=2, max=64)
        torch._dynamo.mark_dynamic(b, 0, min=2, max=64)
        self._check(False, torch.bmm, a, b)

    @parametrize("unbacked", (False, True))
    def test_dynamic_batch(self, unbacked):
        # The first compile sees batch 3 and still offers the template. One kernel
        # then serves every batch size, including one above the 65535 grid limit.
        mark = (
            torch._dynamo.decorators.mark_unbacked
            if unbacked
            else torch._dynamo.mark_dynamic
        )
        cnt = CompileCounterWithBackend("inductor")
        fn = torch.compile(torch.bmm, backend=cnt)
        for batch in (3, 4096, 70001):
            a, b = self._inputs(batch, 16, 128, 8)
            mark(a, 0)
            mark(b, 0)
            self.assertEqual(fn(a, b), torch.bmm(a, b))
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(self.offered, [True])

    def test_broadcast_operand_and_epilogue(self):
        # A batch-broadcast operand, a transposed operand, M not a multiple of
        # BLOCK_M, and a pointwise consumer fused into the template.
        def fn(a, b):
            return torch.bmm(a, b) * 2

        a = torch.randn(1, 24, 16, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(4096, 128, 16, device=GPU_TYPE, dtype=torch.bfloat16)
        code = self._check(True, fn, a.expand(4096, 24, 16), b.mT)
        self.assertIn("triton_tem_fused_bmm_mul", code)

    def test_real_device_check(self):
        # Without the patch, the template is offered only on SM 10.0 GPUs.
        offered = torch.cuda.get_device_capability() == (10, 0)
        with patch(
            "torch._inductor.heuristics.template.triton.DeviceProperties",
            DeviceProperties,
        ):
            self._check(offered, torch.bmm, *self._inputs(4096, 16, 128, 8))

    @config.patch(max_autotune_allow_flexible_layouts=True)
    def test_flexible_layouts(self):
        self._check(True, torch.bmm, *self._inputs(4096, 16, 128, 8))

    @parametrize("max_autotune,flag", ((False, True), (True, True), (True, False)))
    def test_choices(self, max_autotune, flag):
        # Default mode offers aten and the small-matrix config. Max-autotune offers
        # aten and the stock configs (patched to one), with the flag on or off.
        seen = []

        def record(choices):
            seen.append(choices)
            return choices

        select_algorithm.clear_preprocessing_fns()
        select_algorithm.add_preprocessing_fn(record)
        with (
            config.patch(max_autotune=max_autotune, bmm_small_template=flag),
            patch.object(
                CUDAMMTemplateConfigHeuristic(),
                "mm_configs",
                [GemmConfig(32, 32, 32, 2, 4)],
            ),
        ):
            torch.compile(torch.bmm)(*self._inputs(4096, 16, 128, 8))
        (choices,) = seen
        names = [c.name for c in choices]
        stock = [n for n in names if re.fullmatch(r"triton_bmm_\d+", n)]
        self.assertEqual(len(stock), 1, names)
        self.assertTrue(
            any(isinstance(c, select_algorithm.ExternKernelCaller) for c in choices)
        )
        # Under max-autotune, other templates can join.
        if not max_autotune:
            self.assertEqual(len(choices), 2, names)
        # (BLOCK_M, BLOCK_K, BLOCK_N): the small-matrix tile, or the patched config
        # scaled down to the matrices.
        (template,) = [c for c in choices if c.name in stock]
        tile = "(16, 16, 32)" if max_autotune else "(16, 16, 128)"
        self.assertEqual(template.info_dict()["tile_shape"], tile)

    @config.patch(max_autotune=True, bmm_small_template=False)
    def test_heuristic_without_op_name(self):
        # A heuristic registered for the bmm template without an op name applies
        # to bmm.
        names = []

        def record(choices):
            names.extend(c.name for c in choices)
            return choices

        select_algorithm.add_preprocessing_fn(record)
        with patch.dict(_HEURISTIC_REGISTRY), patch.dict(_HEURISTIC_CACHE, clear=True):

            @register_template_heuristic(bmm_template.uid, "cuda")
            class OneConfig(CUDAMMTemplateConfigHeuristic):
                def __init__(self):
                    super().__init__()
                    self.mm_configs = [GemmConfig(32, 32, 32, 2, 4)]

            torch.compile(torch.bmm)(*self._inputs(4096, 16, 128, 8))
        stock = [n for n in names if re.fullmatch(r"triton_bmm_\d+", n)]
        self.assertEqual(len(stock), 1, names)


instantiate_parametrized_tests(TestSmallBmmTemplate)


class TestTemplateRenderOnlyCPU(TestCase):
    def test_subgraph_nodes_participate_in_template_index_dtype(self):
        """Covers implicit template buffers that are not explicit arguments."""
        import sympy

        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep, ReadWrites
        from torch._inductor.select_algorithm import template_subgraph_index_dtype_nodes
        from torch._inductor.virtualized import V
        from torch.utils._ordered_set import OrderedSet

        large_capture = ir.Buffer(
            name="large_capture",
            layout=FixedLayout(torch.device("cpu"), torch.float32, [2**31 + 1]),
        )

        class FakeSubgraph:
            def get_read_writes(self):
                return ReadWrites(
                    reads=OrderedSet(
                        [MemoryDep("large_capture", sympy.Integer(0), (), ())]
                    ),
                    writes=OrderedSet(),
                    index_exprs=OrderedSet(),
                )

        class FakeGraph:
            def try_get_buffer(self, name):
                return large_capture if name == "large_capture" else None

        with V.set_graph_handler(FakeGraph()):
            self.assertEqual(
                template_subgraph_index_dtype_nodes([FakeSubgraph()]),
                (large_capture,),
            )


if __name__ == "__main__":
    if HAS_GPU and is_big_gpu():
        run_tests()
