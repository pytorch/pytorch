# Owner(s): ["module: inductor"]

import contextlib
import os
import re
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch._dynamo.testing import reset_rng_state
from torch._dynamo.utils import counters
from torch._inductor import config, test_operators
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.codegen.multi_kernel import MultiKernelCall
from torch._inductor.runtime.benchmarking import set_gpu_benchmark_lock_context
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_code
from torch.nn import functional as F
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    LazyVal,
    parametrize,
    skipIfXpu,
    TEST_WITH_ROCM,
)
from torch.testing._internal.inductor_utils import is_big_gpu, requires_triton
from torch.utils._triton import has_triton


IS_BIG_GPU = LazyVal(lambda: torch.accelerator.is_available() and is_big_gpu())


class TransformerSnippet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(64)
        self.ln2 = nn.LayerNorm(64)

    def forward(self, x1, x2):
        x1 = F.dropout(x1, 0.1)
        x2 = F.dropout(self.ln1(x2), 0.1)

        return self.ln2(x1 + x2)

    def example_inputs(self, device):
        return (
            torch.randn(2, 64, device=device),
            torch.randn(2, 64, device=device),
        )


def _contains_multi_kernel_code(wrapper_code: str):
    return (
        re.search(r"multi_kernel_[^ ]* = async_compile.multi_kernel[(]", wrapper_code)
        is not None
    )


def _contains_size_hint_multi_kernel_code(wrapper_code: str):
    return (
        re.search(
            r"multi_kernel_[^ ]* = async_compile.size_hint_multi_kernel[(]",
            wrapper_code,
        )
        is not None
    )


def make_cpp_wrapper_test(orig_test, **extra_args):
    """
    Wrap an existing test into a new test with cpp-wrapper enabled.

    Make this as a free function rather than staticmethod in MultiKernelTest.
    Otherwise we get 'TypeError: 'staticmethod' object is not callable'
    error in py3.8. (py3.10 works)
    """

    @config.patch("cpp_wrapper", True)
    @config.patch("triton.autotune_at_compile_time", True)
    def fn(self, device):
        # The same kernel may have been compiled by previous tests with
        # cpp_wrapper disabled. Clear the cache so we go ahead to re-compile
        # the kernel with cpp_wrapper enabled.
        from torch._inductor import codecache

        codecache.PyCodeCache.cache_clear()
        return orig_test(self, device, **extra_args)

    return fn


def _benchmark_lock_call(events):
    def kernel(index):
        return SimpleNamespace(
            clone_args=lambda *args, **kwargs: (args, kwargs),
            run=lambda *args, **kwargs: events.append(f"run_{index}"),
            device_props=SimpleNamespace(type="cuda"),
        )

    multi_kernel_call = object.__new__(MultiKernelCall)
    multi_kernel_call._kernels = [kernel(0), kernel(1)]
    multi_kernel_call.arg_index = {
        0: [slice(0, 1)],
        1: [slice(0, 1)],
    }
    return multi_kernel_call


@instantiate_parametrized_tests
class MultiKernelTestGeneric(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_run_binds_the_picked_kernel(self):
        events = []
        call = _benchmark_lock_call(events)
        call.picked_kernel, call._recorded = 1, True
        call.run("arg")
        self.assertIs(call._bound_run, call._kernels[1].run)
        self.assertNotIn("run", vars(call))
        call.run("arg")
        split = _benchmark_lock_call(events)
        split.arg_index = {i: [slice(0, 1), slice(2, 3)] for i in (0, 1)}
        split.picked_kernel, split._recorded = 0, True
        split.run("a", "b", "c")
        self.assertIsNone(split._bound_run)
        self.assertEqual(events, ["run_1", "run_1", "run_0"])

    @parametrize("baseline_us,picked", [(15, 0), (30, 1)])
    def test_tma_pick_needs_a_20us_baseline(self, baseline_us, picked):
        call = _benchmark_lock_call([])
        call.multi_kernel_name = "multi_kernel_test"
        call.picked_kernel, call.disable_cache, call._recorded = None, True, True
        for kernel, meta in zip(call._kernels, ({}, {"tma_variant": True})):
            kernel.inductor_meta, kernel.size_hints = meta, {"x": 1}
        timings = [baseline_us / 1000, baseline_us / 1500]
        with unittest.mock.patch.object(
            call, "benchmark_sub_kernels", return_value=timings
        ):
            call.run("arg")
        self.assertEqual(call.picked_kernel, picked)

    def test_cache_file_path_separates_coordinate_descent(self):
        def call_with_cd(cd):
            call = _benchmark_lock_call([])
            for i, kernel in enumerate(call._kernels):
                kernel.fn = SimpleNamespace(cache_key=f"k{i}")
                kernel.size_hints = {"x": 1}
                kernel.triton_meta = {"signature": {}}
                kernel.inductor_meta = {"coordinate_descent_tuning": cd and i == 0}
            return call

        self.assertNotEqual(
            call_with_cd(False).cache_file_path(),
            call_with_cd(True).cache_file_path(),
        )
        self.assertEqual(
            call_with_cd(False).cache_file_path(),
            call_with_cd(False).cache_file_path(),
        )

    def test_template_benchmark_grid_uses_hint_override(self):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.select_algorithm import TritonTemplateKernel
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import V
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        m = shape_env.create_symbol(4096, ConstantSource("m"))
        kernel = SimpleNamespace(
            grid_fn=lambda m, n, meta: (m, n, 1),
            call_sizes=[m, 4096],
            meta={},
            hint_override=64,
        )
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator(shape_env))):
            grid = TritonTemplateKernel.kernel_benchmark_extra_args(kernel)
        self.assertEqual(grid, ["64", "4096", "1"])

    def test_failed_subkernels_remap_args_and_skip_single_survivor_benchmark(self):
        # A failed optional sub-kernel comes back as its exception, as one missing under no_compilation() does.
        counters.clear()
        with torch.compiler.precompile.no_compilation():
            failed = AsyncCompile().triton(
                "triton_missing", "def triton_missing():\n    pass\n", optional=True
            )
        self.assertEqual(counters["precompile"]["forbidden_compilation"], 0)
        events = []
        call = _benchmark_lock_call(events)
        k0, k1 = call._kernels
        call.multi_kernel_name = "multi_kernel_test"
        call._kernels = [k0, failed, k1]
        call.arg_index = {i: [slice(i, i + 1)] for i in range(3)}
        self.assertEqual(call.kernels, [k0, k1])
        self.assertEqual(call.arg_index, {0: [slice(0, 1)], 1: [slice(2, 3)]})
        self.assertEqual(call._get_filtered_args(("a", "b", "c"), 1), ["c"])

        single = _benchmark_lock_call(events)
        single.multi_kernel_name = "multi_kernel_test"
        single._kernels[0] = failed
        single.arg_index = {0: [slice(0, 1)], 1: [slice(1, 2)]}
        single.picked_kernel, single._recorded = None, True
        with unittest.mock.patch.object(single, "benchmark_sub_kernels") as benchmark:
            single.run("a", "b")
        benchmark.assert_not_called()
        self.assertEqual(single.picked_kernel, 0)
        self.assertEqual(events, ["run_1"])

    def test_benchmark_sub_kernels_holds_gpu_lock_across_candidates(self):
        events = []
        multi_kernel_call = _benchmark_lock_call(events)

        @contextlib.contextmanager
        def benchmark_lock():
            events.append("lock_enter")
            try:
                yield
            finally:
                events.append("lock_exit")

        def benchmark(fn, **kwargs):
            index = len([event for event in events if event.startswith("benchmark_")])
            events.append(f"benchmark_{index}")
            fn()
            return 2.0 - index

        previous = set_gpu_benchmark_lock_context(benchmark_lock)
        try:
            with unittest.mock.patch(
                "torch._inductor.codegen.multi_kernel.benchmarker.benchmark",
                side_effect=benchmark,
            ):
                timings = multi_kernel_call.benchmark_sub_kernels("arg")
        finally:
            set_gpu_benchmark_lock_context(previous)

        self.assertEqual(timings, [2.0, 1.0])
        self.assertEqual(
            events,
            [
                "lock_enter",
                "benchmark_0",
                "run_0",
                "benchmark_1",
                "run_1",
                "lock_exit",
            ],
        )

    def test_benchmark_sub_kernels_releases_gpu_lock_on_failure(self):
        events = []
        multi_kernel_call = _benchmark_lock_call(events)

        @contextlib.contextmanager
        def benchmark_lock():
            events.append("lock_enter")
            try:
                yield
            finally:
                events.append("lock_exit")

        previous = set_gpu_benchmark_lock_context(benchmark_lock)
        try:
            with (
                unittest.mock.patch(
                    "torch._inductor.codegen.multi_kernel.benchmarker.benchmark",
                    side_effect=RuntimeError("benchmark failed"),
                ),
                self.assertRaisesRegex(RuntimeError, "benchmark failed"),
            ):
                multi_kernel_call.benchmark_sub_kernels("arg")
        finally:
            set_gpu_benchmark_lock_context(previous)

        self.assertEqual(events, ["lock_enter", "lock_exit"])

    def test_benchmark_sub_kernels_disables_ignored_dispatch_modes(self):
        from torch.utils._python_dispatch import (
            _get_current_dispatch_mode_stack,
            TorchDispatchMode,
        )

        class RecordingMode(TorchDispatchMode):
            def __init__(self, ignore, *, push_fn_stack=False):
                self._ignore = ignore
                self._push_fn_stack = push_fn_stack
                self.ops = []

            def ignore_compile_internals(self):
                return self._ignore

            def __enter__(self):
                if self._push_fn_stack:
                    torch._C._push_on_torch_function_stack(self)
                return super().__enter__()

            def __exit__(self, *args):
                super().__exit__(*args)
                if self._push_fn_stack:
                    torch._C._pop_torch_function_stack()

            def __torch_function__(self, func, types, args=(), kwargs=None):
                self.ops.append(f"fn:{getattr(func, '__name__', func)}")
                return func(*args, **(kwargs or {}))

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.ops.append(str(func))
                return func(*args, **(kwargs or {}))

        kernel = SimpleNamespace(device_props=SimpleNamespace(type="cpu"))

        def clone_args(*args, **kwargs):
            self.assertFalse(torch.is_grad_enabled())
            torch.empty((2,)).zero_()
            return args, kwargs

        kernel.clone_args = clone_args
        kernel.run = lambda *args, **kwargs: None

        multi_kernel_call = object.__new__(MultiKernelCall)
        multi_kernel_call._kernels = [kernel]
        multi_kernel_call.arg_index = {0: [0]}

        ignored_mode = RecordingMode(ignore=True, push_fn_stack=True)
        kept_mode = RecordingMode(ignore=False)
        x = torch.zeros((2,), requires_grad=True)
        with ignored_mode, kept_mode:
            before_stack = _get_current_dispatch_mode_stack()
            before_fn_len = torch._C._len_torch_function_stack()
            timings = multi_kernel_call.benchmark_sub_kernels([x])
            self.assertEqual(_get_current_dispatch_mode_stack(), before_stack)
            self.assertEqual(torch._C._len_torch_function_stack(), before_fn_len)
            self.assertTrue(torch.is_grad_enabled())

        self.assertEqual(len(timings), 1)
        self.assertGreaterEqual(timings[0], 0.0)
        self.assertEqual(ignored_mode.ops, [])
        self.assertIn("aten.empty.memory_format", kept_mode.ops)
        self.assertIn("aten.zero_.default", kept_mode.ops)


class MultiKernelTestOnlyCuda(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_benchmark_sub_kernels_captures_on_current_stream(self):
        from torch._dynamo.device_interface import get_interface_for_device

        output = torch.zeros(1, device="cuda")
        multi_kernel_call = _benchmark_lock_call([])
        kernel = multi_kernel_call._kernels[0]
        multi_kernel_call._kernels = [kernel]

        def run(output, *, stream):
            with torch.cuda.stream(torch.cuda.ExternalStream(stream)):
                output.add_(1)

        kernel.run = run
        kernel.get_device_interface = lambda: get_interface_for_device("cuda")

        def benchmark(fn, **kwargs):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, stream=stream, capture_error_mode="thread_local"
            ):
                fn()
            torch.cuda.synchronize()
            output.zero_()
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(output, torch.ones_like(output))
            return 1.0

        with unittest.mock.patch(
            "torch._inductor.codegen.multi_kernel.benchmarker.benchmark",
            side_effect=benchmark,
        ):
            multi_kernel_call.benchmark_sub_kernels(
                output, stream=torch.cuda.current_stream().cuda_stream
            )


class MultiKernelTest(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._exit_stack.enter_context(
            config.patch(
                {
                    "triton.multi_kernel": int(
                        os.environ.get("TORCHINDUCTOR_MULTI_KERNEL", "1")
                    ),
                    "benchmark_kernel": True,
                    "multi_kernel_hints": [64, 256, 4096],
                }
            )
        )

    @requires_triton()
    @config.patch("triton.multi_kernel", 1)
    def test_subgraph_multi_kernel_names_unique(self, device):
        def f(pred, x, z):
            branch = torch.cond(
                pred, lambda x: x.sum(-1), lambda x: (x * 3).sum(-1), (x,)
            )
            return (z.relu() * 2).sum(-1), branch

        x = torch.randn(1024, 256, device=device)
        z = torch.randn(4096, 256, device=device)
        pred = torch.tensor(True, device=device)
        expected = f(pred, x, z)
        actual, (code,) = run_and_get_code(torch.compile(f, fullgraph=True), pred, x, z)
        self.assertEqual(expected, actual)
        # Subgraph wrappers are emitted into the parent's module, so a name
        # defined by both would shadow the parent's definition.
        names = re.findall(r"^(multi_kernel_\d+) = ", code, re.MULTILINE)
        self.assertGreater(len(names), 1)
        self.assertEqual(len(names), len(set(names)), names)

    def _check_softmax(self, device, expect_multi_kernel=True):
        x = torch.rand(2, 1024).to(device)
        ref = torch.softmax(x, -1)
        compiled_fn = torch.compile(torch.softmax)
        act, wrapper_code = run_and_get_code(compiled_fn, x, -1)

        # wrapper_code will contains 2 entries if cpp_wrapper=True.
        # One for the first pass and one for the second pass.
        # We mainly care about the wrapper for the final pass here.
        wrapper_code = wrapper_code[-1]
        self.assertEqual(ref, act)
        if expect_multi_kernel:
            self.assertTrue(_contains_multi_kernel_code(wrapper_code))
        else:
            self.assertFalse(_contains_multi_kernel_code(wrapper_code))

    def test_softmax(self, device, expect_multi_kernel=True):
        self._check_softmax(device, expect_multi_kernel)

    @requires_triton()
    @unittest.skipIf(not IS_BIG_GPU, "requires big gpu")
    def test_triton_gemm(self, device):
        def fn(x, y):
            return x @ y

        compiled_fn = torch.compile(
            fn,
            options={
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
        )
        x = torch.randn(4096, 4096, device=device)
        y = torch.randn(4096, 4096, device=device)
        torch._dynamo.mark_dynamic(x, 0)
        act, wrapper_code = run_and_get_code(compiled_fn, x, y)
        ref = fn(x, y)

        # wrapper_code will contains 2 entries if cpp_wrapper=True.
        # One for the first pass and one for the second pass.
        # We mainly care about the wrapper for the final pass here.
        wrapper_code = wrapper_code[-1]
        # fp32 accumulation-order divergence between the triton template and
        # hipblasLt (issue #196494) / oneDNN (intel/torch-xpu-ops#6391) at K=4096.
        use_tol = TEST_WITH_ROCM or self.device_type == "xpu"
        tol = {"atol": 2e-3, "rtol": 1e-3} if use_tol else {}
        self.assertEqual(ref, act, **tol)
        self.assertTrue(_contains_size_hint_multi_kernel_code(wrapper_code))

    @skipIfXpu(msg="https://github.com/intel/torch-xpu-ops/issues/6392")
    @unittest.skipIf(not IS_BIG_GPU, "requires big gpu")
    @requires_triton()
    def test_triton_relu_fused_gemm(self, device):
        def fn(x, y):
            return (x @ y).relu()

        compiled_fn = torch.compile(
            fn,
            options={
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
        )
        x = torch.randn(4096, 4096, device=device)
        y = torch.randn(4096, 4096, device=device)
        torch._dynamo.mark_dynamic(x, 0)
        act, wrapper_code = run_and_get_code(compiled_fn, x, y)
        ref = fn(x, y)

        # wrapper_code will contains 2 entries if cpp_wrapper=True.
        # One for the first pass and one for the second pass.
        # We mainly care about the wrapper for the final pass here.
        wrapper_code = wrapper_code[-1]
        # fp32 accumulation-order divergence between the triton template and
        # hipblasLt (issue #196494) / oneDNN (intel/torch-xpu-ops#6391) at K=4096.
        use_tol = TEST_WITH_ROCM or self.device_type == "xpu"
        tol = {"atol": 2e-3, "rtol": 1e-3} if use_tol else {}
        self.assertEqual(ref, act, **tol)
        self.assertTrue(_contains_size_hint_multi_kernel_code(wrapper_code))

    @parametrize("force_kernel", (0, 1))
    @unittest.mock.patch.dict(
        os.environ, {"TORCHINDUCTOR_DISABLE_MULTI_KERNEL_CACHE": "1"}
    )
    def test_softmax_force_non_persistent_reduction(self, device, force_kernel):
        """
        Force a specific sub-kernel being picked by mocking the benchmark result.
        """
        x = torch.rand(2, 1024).to(device)
        mock_latency = [0.2, 0.2]
        mock_latency[force_kernel] = 0.1  # this make sure force_kernel will be picked

        def f(x):
            return torch.softmax(x, -1) + force_kernel

        orig_run = MultiKernelCall.run
        picked_kernel = None

        def mock_run(self, *args, **kwargs):
            out = orig_run(self, *args, **kwargs)
            nonlocal picked_kernel
            picked_kernel = self.picked_kernel
            return out

        with (
            unittest.mock.patch.object(MultiKernelCall, "run", mock_run),
            unittest.mock.patch.object(
                MultiKernelCall,
                "benchmark_sub_kernels",
                lambda *args, **kwargs: mock_latency,
            ),
        ):
            torch.compile(f)(x)
        self.assertEqual(picked_kernel, force_kernel)

    @config.patch("warn_mix_layout", True)
    def test_softmax_warn_mixed_layout(self, device):
        self._check_softmax(device)

    test_softmax_cpp_wrapper = make_cpp_wrapper_test(
        test_softmax, expect_multi_kernel=True
    )
    test_softmax_autotune_at_compile_time = config.patch(
        "triton.autotune_at_compile_time", True
    )(test_softmax)
    test_triton_gemm_autotune_at_compile_time = config.patch(
        "triton.autotune_at_compile_time", True
    )(test_triton_gemm)

    def test_layernorm(self, device):
        ln = nn.LayerNorm(1024).to(device)
        x = torch.rand(2, 1024).to(device)
        ref = ln(x)
        act = torch.compile(ln)(x)
        self.assertEqual(ref, act, atol=1e-4, rtol=1e-4)

    def test_inplace_update(self, device):
        """
        Inductor generate inplace kernel for mul.
        """

        def f(x, y):
            return x.sum(dim=-1, keepdims=True) * (y @ y)

        x = torch.rand(1024, 1024).to(device)
        y = torch.rand(1024, 1024).to(device)
        ref = f(x, y)
        act = torch.compile(f)(x, y)
        self.assertEqual(ref, act)

    def _run_transformer_snippet(self, device):
        model = TransformerSnippet().to(device)
        x = model.example_inputs(device)

        def f(*x):
            y = model(*x)
            return y

        reset_rng_state()
        ref = f(*x)

        opt_f = torch.compile(f)
        reset_rng_state()
        act = opt_f(*x)

        # don't compare tensor if using inductor random number generator.
        # inductor random number implementation is different to eager.
        # We should fallback to eager if we want to test accuracy.
        if config.fallback_random:
            self.assertEqual(ref, act, atol=1e-4, rtol=1e-4)

    def test_transformer_snippet(self, device):
        self._run_transformer_snippet(device)

    def test_transformer_snippet_with_fallback_random(self, device):
        """
        Same as test_transformer_snippet but fallback the random number
        generator to eager so we can check accuracy.
        """
        with config.patch("fallback_random", True):
            self._run_transformer_snippet(device)

    def test_batchnorm_training(self, device):
        """
        For training, batchnorm will tracking running mean/variance during forward pass.
        The kernel generated by inductor currently will pass in those tensors twice as arguments:
        once for input and once for output. They are ruled out as in-out argument because
        they are considered as graph inputs.

        Multi-kernel previously assumes that we never pass the same argument multi times
        for a kernel. No matter if we change inductor behavior to assure that, it's better
        to make multi-kernel being able to handle those cases.
        """
        bn = nn.BatchNorm2d(3).to(device)

        @torch.compile
        def f(x):
            bn(x).sum().backward()

        _, (wrapper_code, _) = run_and_get_code(
            f, torch.randn(2, 3, 8, 8, device=device)
        )
        self.assertTrue(_contains_multi_kernel_code(wrapper_code))

    def test_pass_same_arg_multi_times(self, device):
        """
        A super simple example that simulate how BatchNorm update the running
        stats.

        Inductor currently pass the same tensor multiple times for the generated
        kernel: once for input and once for output.

        Here is a paster for the generated kernel (without multi-kernel enabled):
        https://gist.github.com/shunting314/f0b446b4b9a28f4940e31dcd3e809cf9
        """

        def f(x, y):
            x = x.sum(dim=1, keepdim=False)
            y.copy_(y * 0.9 + x * 0.1)

        x = torch.randn(8, 16, device=device)
        y = torch.randn(8, device=device)
        y_ref = y.clone()

        ref = f(x, y_ref)  # noqa: F841
        act = torch.compile(f)(x, y)  # noqa: F841
        self.assertEqual(y_ref, y)

    def test_reduction_scratch_buffer(self, device, force_multi_kernel=1):
        """
        The explicitly realized buffer in the test function will be passed in
        as a scratch buffer for the non-persistent reduction kernel but
        can be skipped for the persistent reduction kernel.

        This causes different argument lists for non-persistent reduction kernel and
        persistent reduction kernel.

        Check documentation around torch._inductor.config.triton.multi_kernel about
        how to interpret the force_multi_kernel argument.
        """

        def f(x):
            x = x.sum(dim=-1, keepdim=True) + x
            x = test_operators.realize(x)
            x = x.sum(dim=-1, keepdim=True) + x
            return x

        x = torch.rand(16, 16, device=device)
        ref = f(x)
        with config.patch("triton.multi_kernel", force_multi_kernel):
            act = torch.compile(f)(x)
        self.assertEqual(ref, act)

    def test_split_scan(self, device, force_multi_kernel=1):
        def f(x):
            x = x.view(-1)
            return torch.cumsum(x, 0)

        x = make_tensor(10, 3, 352, 352, low=0, dtype=torch.float32, device=device)
        expect = f(x)
        with config.patch("triton.multi_kernel", force_multi_kernel):
            actual = torch.compile(f)(x)
        # The decoupled look-back in split scan sums block prefixes in a
        # timing-dependent order, so fp32 results over 3.7M elements can
        # differ from eager by a few ulps more than the default rtol.
        self.assertEqual(expect, actual, atol=1e-5, rtol=1e-5)

    def test_sort_disables_multi_kernel(self, device, force_multi_kernel=1):
        """
        Sort currently requires a persistent kernel, so multi-kernel is not
        possible. Make sure this falls back gracefully.
        """

        def f(x):
            return x.sort(-1).values

        x = torch.rand(32, 32, device=device)
        expect = f(x)
        with config.patch("triton.multi_kernel", force_multi_kernel):
            actual = torch.compile(f)(x)
        self.assertEqual(expect, actual)

    # Use benchmarking to pick the faster kernel
    test_reduction_scratch_buffer_cpp_wrapper = make_cpp_wrapper_test(
        test_reduction_scratch_buffer, force_multi_kernel=1
    )
    # force pick persistent reduction. This can be a good test since this persistent
    # reduction uses less call arguments than the corresponding non-persistent
    # reduction.
    test_reduction_scratch_buffer_cpp_wrapper_persistent_reduction = (
        make_cpp_wrapper_test(test_reduction_scratch_buffer, force_multi_kernel=2)
    )
    # force pick non-persistent reduction
    test_reduction_scratch_buffer_cpp_wrapper_non_persistent_reduction = (
        make_cpp_wrapper_test(test_reduction_scratch_buffer, force_multi_kernel=3)
    )


instantiate_device_type_tests(
    MultiKernelTest, globals(), except_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(MultiKernelTestOnlyCuda, globals(), only_for="cuda")


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if has_triton():
        run_tests()
