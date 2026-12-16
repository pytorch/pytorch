# Owner(s): ["module: inductor"]

import contextlib
import os
import sys
import threading
import types
import unittest
from unittest.mock import patch

import torch
from torch._dynamo.utils import counters
from torch._inductor.config import (
    inductor_default_autotune_rep,
    inductor_default_autotune_warmup,
)
from torch._inductor.runtime.benchmarking import (
    _get_default_gpu_device_type,
    _triton_benchmarking_context,
    Benchmarker,
    InductorBenchmarker,
    TorchProfilerBenchmarker,
    TritonBenchmarker,
)
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    decorateIf,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_CPU, HAS_GPU


ALL_BENCHMARKER_CLASSES = (
    Benchmarker,
    TritonBenchmarker,
)


@instantiate_parametrized_tests
class TestBenchmarker(TestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(12345)
        counters.clear()

    @staticmethod
    def get_counter_value(benchmarker_cls, fn_name):
        return counters["inductor"][
            f"benchmarking.{benchmarker_cls.__name__}.{fn_name}"
        ]

    @staticmethod
    def make_params(device, size=100):
        fn, fn_args, fn_kwargs = torch.sum, (torch.randn(size, device=device),), {}
        _callable = lambda: fn(*fn_args, **fn_kwargs)  # noqa: E731
        return (fn, fn_args, fn_kwargs), _callable

    @unittest.skipIf(not HAS_CPU or not HAS_GPU, "requires CPU and GPU")
    @decorateIf(
        unittest.expectedFailure,
        lambda params: params["benchmarker_cls"] is Benchmarker
        and params["device"] == GPU_TYPE,
    )
    @parametrize("benchmarker_cls", ALL_BENCHMARKER_CLASSES)
    @parametrize("device", (GPU_TYPE, "cpu"))
    def test_benchmark_smoke(self, benchmarker_cls, device):
        benchmarker = benchmarker_cls()
        (fn, fn_args, fn_kwargs), _ = self.make_params(device)
        timing = benchmarker.benchmark(fn, fn_args, fn_kwargs)
        self.assertGreater(timing, 0)
        self.assertEqual(self.get_counter_value(benchmarker_cls, "benchmark"), 1)
        self.assertEqual(
            self.get_counter_value(
                benchmarker_cls, "benchmark_cpu" if device == "cpu" else "benchmark_gpu"
            ),
            1,
        )

    @unittest.skipIf(not HAS_CPU, "requires CPU")
    @parametrize("benchmarker_cls", ALL_BENCHMARKER_CLASSES)
    def test_benchmark_cpu_smoke(self, benchmarker_cls, device="cpu"):
        benchmarker = benchmarker_cls()
        _, _callable = self.make_params(device)
        timing = benchmarker.benchmark_cpu(_callable)
        self.assertGreater(timing, 0)
        self.assertEqual(self.get_counter_value(benchmarker_cls, "benchmark_cpu"), 1)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    @decorateIf(
        unittest.expectedFailure,
        lambda params: params["benchmarker_cls"] is Benchmarker,
    )
    @parametrize("benchmarker_cls", ALL_BENCHMARKER_CLASSES)
    def test_benchmark_gpu_smoke(self, benchmarker_cls, device=GPU_TYPE):
        benchmarker = benchmarker_cls()
        _, _callable = self.make_params(device)
        timing = benchmarker.benchmark_gpu(_callable)
        self.assertGreater(timing, 0)
        self.assertEqual(self.get_counter_value(benchmarker_cls, "benchmark_gpu"), 1)

    @unittest.skipIf(not HAS_CPU and not HAS_GPU, "requires CPU or GPU")
    @unittest.expectedFailure
    @parametrize("benchmarker_cls", ALL_BENCHMARKER_CLASSES)
    def test_benchmark_safely_infers_device_no_devices(
        self, benchmarker_cls, device="cpu" if HAS_CPU else GPU_TYPE
    ):
        benchmarker = benchmarker_cls()
        (fn, _, _), _ = self.make_params(device)
        benchmarker.benchmark(fn, (), {})

    @unittest.skipIf(not HAS_CPU or not HAS_GPU, "requires CPU and GPU")
    @unittest.expectedFailure
    @parametrize("benchmarker_cls", ALL_BENCHMARKER_CLASSES)
    def test_benchmark_safely_infers_device_many_devices(self, benchmarker_cls):
        benchmarker = benchmarker_cls()
        (fn, cpu_args, cpu_kwargs), _ = self.make_sum("cpu")
        (_, gpu_args, gpu_kwargs), _ = self.make_sum(GPU_TYPE)
        many_devices_args = cpu_args + gpu_args
        many_devices_kwargs = cpu_kwargs
        many_devices_kwargs.update(gpu_kwargs)
        benchmarker.benchmark(fn, many_devices_args, many_devices_kwargs)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_benchmark_warmup_and_rep_defaults(self):
        """Test that benchmark_gpu receives default warmup and rep values when not specified."""
        captured_kwargs = {}

        def capture_benchmark_gpu(self, _callable, **kwargs):
            captured_kwargs.update(kwargs)
            return 1.0  # Return a dummy timing

        benchmarker = TritonBenchmarker()
        (fn, fn_args, fn_kwargs), _ = self.make_params(GPU_TYPE)

        with patch.object(TritonBenchmarker, "benchmark_gpu", capture_benchmark_gpu):
            benchmarker.benchmark(fn, fn_args, fn_kwargs)

        self.assertEqual(captured_kwargs["warmup"], inductor_default_autotune_warmup)
        self.assertEqual(captured_kwargs["rep"], inductor_default_autotune_rep)

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    def test_benchmark_warmup_and_rep_custom_values(self):
        """Test that benchmark_gpu receives custom warmup and rep values when specified."""
        captured_kwargs = {}

        def capture_benchmark_gpu(self, _callable, **kwargs):
            captured_kwargs.update(kwargs)
            return 1.0  # Return a dummy timing

        benchmarker = TritonBenchmarker()
        (fn, fn_args, fn_kwargs), _ = self.make_params(GPU_TYPE)

        custom_warmup = 50
        custom_rep = 200

        with patch.object(TritonBenchmarker, "benchmark_gpu", capture_benchmark_gpu):
            benchmarker.benchmark(
                fn, fn_args, fn_kwargs, warmup=custom_warmup, rep=custom_rep
            )

        self.assertEqual(captured_kwargs["warmup"], custom_warmup)
        self.assertEqual(captured_kwargs["rep"], custom_rep)

    @unittest.skipIf(not HAS_CPU, "requires CPU")
    @parametrize("benchmarker_cls", ALL_BENCHMARKER_CLASSES)
    def test_benchmarker_cpu_override_dispatch(self, benchmarker_cls, device="cpu"):
        # Registers a custom handler for 'cpu' and verifies dispatch uses it instead of the default path.
        from torch._inductor.runtime import benchmarking as _bench

        benchmarker = benchmarker_cls()

        # Snapshot registry and restore at the end to avoid cross-test pollution.
        orig = dict(_bench._BENCHMARK_DISPATCH)
        try:
            seen = {"cpu_override": 0}

            def custom_cpu(self, fn, *, warmup, rep, **kw):
                seen["cpu_override"] += 1
                return "cpu-override"

            # Override the built-in 'cpu' registration
            _bench.register_benchmarker("cpu", custom_cpu, override=True)

            # Ensure default CPU/GPU methods are NOT called if registry override works.
            with (
                patch.object(
                    benchmarker_cls,
                    "benchmark_cpu",
                    side_effect=AssertionError(
                        "benchmark_cpu should not be called when a custom 'cpu' handler is registered"
                    ),
                    create=True,
                ),
                patch.object(
                    benchmarker_cls,
                    "benchmark_gpu",
                    side_effect=AssertionError(
                        "benchmark_gpu should not be called for 'cpu' device"
                    ),
                    create=True,
                ),
            ):
                (fn, fn_args, fn_kwargs), _ = self.make_params(device)
                out = benchmarker.benchmark(fn, fn_args, fn_kwargs)
                self.assertEqual(out, "cpu-override")
                self.assertEqual(seen["cpu_override"], 1)
        finally:
            _bench._BENCHMARK_DISPATCH.clear()
            _bench._BENCHMARK_DISPATCH.update(orig)

    @unittest.skipIf(not HAS_CPU, "requires CPU")
    @parametrize("benchmarker_cls", ALL_BENCHMARKER_CLASSES)
    def test_benchmarker_cpu_override_runs_callable(
        self, benchmarker_cls, device="cpu"
    ):
        from torch._inductor.runtime import benchmarking as _bench

        benchmarker = benchmarker_cls()
        orig = dict(_bench._BENCHMARK_DISPATCH)
        try:
            # Override CPU but still route to benchmark_cpu internally
            def custom_cpu(self, f, *, warmup, rep, **kw):
                # Just delegate to the original path; we want to ensure `f()` calls the user's fn.
                return self.benchmark_cpu(f, warmup=warmup, rep=rep, **kw)

            _bench.register_benchmarker("cpu", custom_cpu, override=True)
            # Define a simple op and ensure it actually runs without TypeError
            (fn, fn_args, fn_kwargs), _ = self.make_params(device)
            out = benchmarker.benchmark(fn, fn_args, fn_kwargs, warmup=1, rep=1)
            self.assertGreater(out, 0)
        finally:
            _bench._BENCHMARK_DISPATCH.clear()
            _bench._BENCHMARK_DISPATCH.update(orig)

    def test_default_profiler_benchmarker_selection_supports_xpu_only(self):
        from torch._inductor.runtime import benchmarking as _bench

        with (
            patch.object(
                _bench.inductor_config, "use_torch_profiler_benchmarker", True
            ),
            patch.object(_bench.inductor_config, "use_experimental_benchmarker", False),
            patch.object(
                _bench.torch.cuda,
                "is_available",
                side_effect=AssertionError("should not query CUDA availability"),
            ),
            patch.object(
                _bench.torch.xpu,
                "is_available",
                side_effect=AssertionError("should not query XPU availability"),
            ),
            patch.object(
                _bench.torch.mtia,
                "is_available",
                side_effect=AssertionError("should not query MTIA availability"),
            ),
        ):
            self.assertIsInstance(
                _bench._make_default_benchmarker(), TorchProfilerBenchmarker
            )

    def test_profiler_benchmarker_fallback_uses_correlated_device_events(self):
        from torch._inductor.runtime import benchmarking as _bench
        from torch.autograd import DeviceType

        class FakeProfilerEvent:
            def __init__(self, name, device_type, event_id, cpu_children=()):
                self.name = name
                self.device_type = device_type
                self.id = event_id
                self.cpu_children = list(cpu_children)

        class FakeKinetoEvent:
            def __init__(
                self,
                name,
                device_type,
                linked_correlation_id,
                correlation_id,
                activity_type,
                start_ns,
                end_ns,
            ):
                self._name = name
                self._device_type = device_type
                self._linked_correlation_id = linked_correlation_id
                self._correlation_id = correlation_id
                self._activity_type = activity_type
                self._start_ns = start_ns
                self._end_ns = end_ns

            def name(self):
                return self._name

            def device_type(self):
                return self._device_type

            def linked_correlation_id(self):
                return self._linked_correlation_id

            def correlation_id(self):
                return self._correlation_id

            def activity_type(self):
                return self._activity_type

            def start_ns(self):
                return self._start_ns

            def end_ns(self):
                return self._end_ns

        child_event = FakeProfilerEvent("aten::sum", DeviceType.CPU, 11)
        profiler_events = [
            FakeProfilerEvent(
                _bench._CALLABLE_PROFILE_EVENT_NAME,
                DeviceType.CPU,
                7,
                (child_event,),
            )
        ]
        kineto_events = [
            FakeKinetoEvent("unrelated", DeviceType.XPU, 0, 99, "kernel", 0, 1000),
            FakeKinetoEvent(
                "xpu_kernel", DeviceType.XPU, 11, 101, "kernel", 1000, 6000
            ),
            FakeKinetoEvent(
                _bench._CALLABLE_PROFILE_EVENT_NAME,
                DeviceType.XPU,
                7,
                7,
                "gpu_user_annotation",
                1000,
                9000,
            ),
        ]

        self.assertEqual(
            _bench._get_callable_device_kernel_time_us(
                kineto_events, profiler_events, 1, DeviceType.XPU
            ),
            5.0,
        )

    def test_gpu_benchmark_lock_without_registered_context_is_noop(self):
        from torch._inductor.runtime import benchmarking as _bench

        with patch(
            "torch.cuda.current_device",
            side_effect=AssertionError("should not query device"),
        ):
            with _bench.maybe_gpu_benchmark_lock():
                pass

    def test_gpu_benchmark_lock_uses_registered_context(self):
        from torch._inductor.runtime import benchmarking as _bench

        calls = []

        @contextlib.contextmanager
        def custom_context():
            calls.append("enter")
            try:
                yield
            finally:
                calls.append("exit")

        previous = _bench.set_gpu_benchmark_lock_context(custom_context)
        try:
            with patch(
                "torch.cuda.current_device",
                side_effect=AssertionError("custom context should not query device"),
            ):
                with _bench.maybe_gpu_benchmark_lock():
                    calls.append("body")
        finally:
            _bench.set_gpu_benchmark_lock_context(previous)

        self.assertEqual(calls, ["enter", "body", "exit"])

    def test_set_gpu_benchmark_lock_context_returns_previous_context(self):
        from torch._inductor.runtime import benchmarking as _bench

        @contextlib.contextmanager
        def first_context():
            yield

        @contextlib.contextmanager
        def second_context():
            yield

        previous = _bench.set_gpu_benchmark_lock_context(first_context)
        try:
            self.assertIs(
                _bench.set_gpu_benchmark_lock_context(second_context),
                first_context,
            )
        finally:
            _bench.set_gpu_benchmark_lock_context(previous)

    def test_do_bench_using_profiling_uses_gpu_benchmark_lock(self):
        from torch._inductor import utils as inductor_utils
        from torch._inductor.runtime import benchmarking as _bench

        calls = []

        @contextlib.contextmanager
        def custom_context():
            calls.append("enter")
            try:
                yield
            finally:
                calls.append("exit")

        def fake_do_bench(fn, warmup, rep, is_vetted_benchmarking):
            calls.append((warmup, rep, is_vetted_benchmarking))
            fn()
            return 3.0

        previous = _bench.set_gpu_benchmark_lock_context(custom_context)
        try:
            with patch.object(
                inductor_utils,
                "_do_bench_using_profiling",
                side_effect=fake_do_bench,
            ):
                result = inductor_utils.do_bench_using_profiling(
                    lambda: calls.append("fn"),
                    warmup=1,
                    rep=2,
                    is_vetted_benchmarking=True,
                )
        finally:
            _bench.set_gpu_benchmark_lock_context(previous)

        self.assertEqual(result, 3.0)
        self.assertEqual(calls, ["enter", (1, 2, True), "fn", "exit"])

    def _run_fake_cuda_graph_benchmark(
        self, iters, return_mode="min", grads=None, cudagraph_unroll=None, nested=False
    ):
        from torch._inductor.runtime import benchmarking as _bench

        class FakeCUDAGraph:
            def replay(self):
                calls.append("replay")

        class FakeBenchmarker(Benchmarker):
            @_bench.gpu_benchmark_lock
            def benchmark_gpu(self, _callable, **kwargs):
                # Like InductorBenchmarker: graph path unless timing a replay.
                if not self._in_cudagraph_benchmark:
                    return self.benchmark_gpu_with_cuda_graph(_callable, **kwargs)
                calls.append("benchmark_gpu")
                _callable()
                if kwargs.get("return_mode") == "all":
                    return [9.0, 18.0]
                return 9.0

        benchmarker = FakeBenchmarker()
        calls = []

        @contextlib.contextmanager
        def custom_context():
            calls.append("enter")
            try:
                yield
            finally:
                calls.append("exit")

        class FakeStream:
            def wait_stream(self, stream):
                pass

            def synchronize(self):
                pass

        current_stream = FakeStream()

        def fn():
            calls.append("call")
            # Emulates a callable that autotunes on its first launch.
            if nested and calls.count("call") == 1:
                benchmarker.benchmark_gpu(lambda: calls.append("inner"))

        previous = _bench.set_gpu_benchmark_lock_context(custom_context)
        try:
            with (
                patch.object(
                    _bench.inductor_config,
                    "autotune_cudagraph_benchmarking_iters",
                    iters,
                ),
                patch("torch.cuda.synchronize"),
                patch("torch.cuda.Stream", FakeStream),
                patch("torch.cuda.current_stream", return_value=current_stream),
                patch("torch.cuda.stream", return_value=contextlib.nullcontext()),
                patch("torch.cuda.CUDAGraph", FakeCUDAGraph),
                patch("torch.cuda.graph", return_value=contextlib.nullcontext()),
            ):
                kwargs = {}
                if cudagraph_unroll is not None:
                    kwargs["cudagraph_unroll"] = cudagraph_unroll
                result = benchmarker.benchmark_gpu_with_cuda_graph(
                    fn,
                    grad_to_none=grads,
                    return_mode=return_mode,
                    **kwargs,
                )
        finally:
            _bench.set_gpu_benchmark_lock_context(previous)
        return result, calls

    def test_benchmark_gpu_with_cuda_graph_uses_gpu_benchmark_lock(self):
        result, calls = self._run_fake_cuda_graph_benchmark(iters=1)
        self.assertEqual(result, 9.0)
        self.assertEqual(
            calls,
            [
                "enter",
                "call",
                "call",
                "call",
                "enter",
                "benchmark_gpu",
                "replay",
                "exit",
                "exit",
            ],
        )

    def test_cudagraph_recursion_guard_is_thread_local(self):
        # The guard is raised while timing the captured replay, per thread: one
        # thread finishing must not clear another thread's guard.
        benchmarker = InductorBenchmarker()
        both_entered = threading.Barrier(2)
        first_finished = threading.Event()
        observed = []
        errors = []

        class FakeStream:
            def wait_stream(self, stream):
                pass

            def synchronize(self):
                pass

        class FakeCUDAGraph:
            def replay(self):
                pass

        def time_replay(_self, _callable, **kwargs):
            both_entered.wait(timeout=5)
            if threading.current_thread().name == "second":
                self.assertTrue(first_finished.wait(timeout=5))
                observed.append(benchmarker._in_cudagraph_benchmark)
            return 1.0

        def run(name):
            try:
                benchmarker.benchmark_gpu_with_cuda_graph(lambda: None)
            except Exception as error:
                errors.append(error)
            finally:
                if name == "first":
                    first_finished.set()

        with (
            patch.object(InductorBenchmarker, "benchmark_gpu", time_replay),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.Stream", FakeStream),
            patch("torch.cuda.current_stream", return_value=FakeStream()),
            patch("torch.cuda.stream", return_value=contextlib.nullcontext()),
            patch("torch.cuda.CUDAGraph", FakeCUDAGraph),
            patch("torch.cuda.graph", return_value=contextlib.nullcontext()),
        ):
            first = threading.Thread(target=run, args=("first",), name="first")
            second = threading.Thread(target=run, args=("second",), name="second")
            first.start()
            second.start()
            first.join(timeout=5)
            second.join(timeout=5)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(observed, [True])
        self.assertFalse(benchmarker._in_cudagraph_benchmark)

    @parametrize(
        "return_mode, expected",
        (("min", 0.9), ("all", [0.9, 1.8])),
    )
    def test_benchmark_gpu_with_cuda_graph_amortizes_launches(
        self, return_mode, expected
    ):
        # 10 calls captured per graph; the replay time is reported per call
        result, calls = self._run_fake_cuda_graph_benchmark(
            iters=10, return_mode=return_mode
        )
        self.assertEqual(result, expected)
        self.assertEqual(calls.count("call"), 2 + 10)
        self.assertEqual(calls[-4:], ["benchmark_gpu", "replay", "exit", "exit"])

    def test_benchmark_gpu_with_cuda_graph_overrides_configured_unroll(self):
        result, calls = self._run_fake_cuda_graph_benchmark(
            iters=10, cudagraph_unroll=4
        )
        self.assertEqual(result, 2.25)
        self.assertEqual(calls.count("call"), 2 + 4)

    @parametrize("configured_unroll", (0, -1))
    def test_benchmark_gpu_with_cuda_graph_clamps_invalid_configured_unroll(
        self, configured_unroll
    ):
        result, calls = self._run_fake_cuda_graph_benchmark(iters=configured_unroll)
        self.assertEqual(result, 9.0)
        self.assertEqual(calls.count("call"), 2 + 1)

    @parametrize("cudagraph_unroll", (0, -1))
    def test_benchmark_gpu_with_cuda_graph_rejects_invalid_unroll(
        self, cudagraph_unroll
    ):
        with self.assertRaisesRegex(ValueError, "must be at least 1"):
            self._run_fake_cuda_graph_benchmark(
                iters=10, cudagraph_unroll=cudagraph_unroll
            )

    def test_benchmark_gpu_with_cuda_graph_clears_grads_per_iteration(self):
        class FakeTensor:
            def __init__(self):
                self.grad_clear_count = 0

            @property
            def grad(self):
                return None

            @grad.setter
            def grad(self, _value):
                self.grad_clear_count += 1

        tensor = FakeTensor()
        self._run_fake_cuda_graph_benchmark(iters=3, grads=[tensor])
        self.assertEqual(tensor.grad_clear_count, 1 + 3)

    def test_benchmark_gpu_with_cuda_graph_nested_benchmark_uses_graph(self):
        # Only the replay timing is guarded against graph capture; a benchmark
        # nested in the warmup gets its own warmup, capture and replay.
        _, calls = self._run_fake_cuda_graph_benchmark(iters=1, nested=True)
        inner = ["enter", "inner", "inner", "inner"]
        replay = ["enter", "benchmark_gpu", "replay", "exit"]
        self.assertEqual(
            calls,
            ["enter", "call", "enter", *inner, *replay, "exit", "exit"]
            + ["call", "call", *replay, "exit"],
        )

    def test_autotune_cudagraph_benchmarking_requires_max_autotune(self):
        from torch._inductor.runtime import benchmarking as _bench

        class FakeBuffer:
            def zero_(self):
                pass

        class FakeDeviceInterface:
            def synchronize(self):
                pass

        class FakeEvent:
            def record(self):
                pass

            def elapsed_time(self, other):
                return 1.0

        class FakeInductorBenchmarker(InductorBenchmarker):
            def __init__(self):
                super().__init__()
                self.cuda_graph_benchmark_calls = 0

            def benchmark_gpu_with_cuda_graph(self, _callable, **kwargs):
                self.cuda_graph_benchmark_calls += 1
                return 7.0

            def get_device_cache_size(self, device_type=None):
                return 4

            def get_event_pairs(self, iters, device_type=None):
                return [(FakeEvent(), FakeEvent()) for _ in range(iters)]

        def run_benchmark(max_autotune):
            benchmarker = FakeInductorBenchmarker()
            callable_calls = []
            with (
                patch.object(
                    _bench,
                    "get_interface_for_device",
                    return_value=FakeDeviceInterface(),
                ),
                patch.object(_bench.torch, "empty", return_value=FakeBuffer()),
                patch.object(_bench, "_rocm_mall_size", return_value=0),
                patch.object(_bench, "_rocm_read_flush", return_value=lambda: None),
                patch.object(
                    _bench.inductor_config, "autotune_cudagraph_benchmarking", True
                ),
                patch.object(_bench.inductor_config, "max_autotune", max_autotune),
            ):
                result = benchmarker.benchmark_gpu(
                    lambda: callable_calls.append("call"),
                    estimation_iters=1,
                    memory_warmup_iters=1,
                    benchmark_iters=1,
                    is_vetted_benchmarking=True,
                    device_type="cuda",
                )
            return result, benchmarker.cuda_graph_benchmark_calls, callable_calls

        result, cuda_graph_calls, callable_calls = run_benchmark(max_autotune=False)
        self.assertEqual(result, 1.0)
        self.assertEqual(cuda_graph_calls, 0)
        self.assertEqual(callable_calls, ["call", "call", "call"])

        result, cuda_graph_calls, callable_calls = run_benchmark(max_autotune=True)
        self.assertEqual(result, 7.0)
        self.assertEqual(cuda_graph_calls, 1)
        self.assertEqual(callable_calls, [])

    @unittest.skipIf(not HAS_GPU, "requires GPU")
    @unittest.skipIf(not torch.autograd.kineto_available(), "Kineto is required")
    @parametrize(
        "hip_value, expected_buffer_size_bytes",
        ((None, 1024), ("mock-hip", 256 * 1024 * 1024)),
    )
    def test_torch_profiler_benchmarker_reuses_inductor_helpers(
        self, hip_value, expected_buffer_size_bytes, device=GPU_TYPE
    ):
        benchmarker = TorchProfilerBenchmarker()
        benchmarker.__dict__["L2_cache_size"] = 1024
        _, _callable = self.make_params(device, size=16)

        captured_buffer_lengths = []
        captured_buffer_devices = []
        original_empty = torch.empty

        def empty_spy(*args, **kwargs):
            captured_buffer_lengths.append(args[0])
            captured_buffer_devices.append(kwargs["device"])
            return original_empty(*args, **kwargs)

        with patch.object(
            benchmarker,
            "get_event_pairs",
            wraps=benchmarker.get_event_pairs,
        ) as mock_get_event_pairs:
            with patch.object(torch.version, "hip", hip_value):
                with patch(
                    "torch._inductor.runtime.benchmarking.torch.empty",
                    side_effect=empty_spy,
                ):
                    timing = benchmarker.benchmark_gpu(
                        _callable,
                        rep=1,
                        estimation_iters=1,
                        memory_warmup_iters=0,
                    )

        self.assertGreater(timing, 0)
        mock_get_event_pairs.assert_called_once_with(1, device_type=device)
        self.assertGreater(len(captured_buffer_lengths), 0)
        self.assertEqual(captured_buffer_lengths[0], expected_buffer_size_bytes // 4)
        self.assertEqual(captured_buffer_devices[0], device)

    def test_inductor_benchmarker_flush_size_adds_rocm_mall(self):
        from torch._inductor.runtime import benchmarking as _bench

        MiB = 1024 * 1024
        benchmarker = InductorBenchmarker()
        benchmarker.__dict__["L2_cache_size"] = 4 * MiB
        with patch.object(torch.version, "hip", None):
            self.assertEqual(benchmarker.get_flush_size("cuda"), 4 * MiB)
        # A nonzero HSA size wins; otherwise the gfx table; unknown archs get L2 only.
        for arch, hsa_size, mall in (
            ("gfx950:sramecc+:xnack-", 256 * MiB, 256),
            ("gfx1201", 32 * MiB, 32),
            ("gfx942", 0, 256),
            ("gfx90a", 0, 0),
            ("gfx950:sramecc+:xnack-", None, 256),
            ("gfx942", None, 256),
            ("gfx90a", None, 0),
            ("gfx1100", None, 96),
            ("gfx1201", None, 64),
            ("gfx1250", 0, 192),
            ("gfx1250-strict", 0, 192),
            ("gfx9999", None, 0),
        ):
            props = unittest.mock.Mock(gcnArchName=arch)
            props.uuid.bytes = b"0123456789abcdef"
            _bench._rocm_mall_size.cache_clear()
            try:
                with (
                    patch.object(torch.version, "hip", "mock-hip"),
                    patch.object(_bench.torch.cuda, "current_device", return_value=0),
                    patch.object(
                        _bench.torch.cuda, "get_device_properties", return_value=props
                    ),
                    patch.object(
                        _bench, "_hsa_cache_beyond_l2", return_value=hsa_size
                    ) as hsa,
                ):
                    self.assertEqual(
                        benchmarker.get_flush_size("cuda"), (4 + mall) * MiB
                    )
                    hsa.assert_called_once_with(b"0123456789abcdef")
            finally:
                _bench._rocm_mall_size.cache_clear()

    def test_rocm_mall_size_is_cached_per_device(self):
        from torch._inductor.runtime import benchmarking as _bench

        # malformed or all-zero UUIDs never reach HSA
        for bad in (b"", b"0123", b"0" * 16):
            self.assertIsNone(_bench._hsa_cache_beyond_l2(bad))
        sizes = {b"0" * 15 + b"1": 64, b"0" * 15 + b"2": 256}
        props = {}
        for i, uuid in enumerate(sizes, start=1):
            props[i] = unittest.mock.Mock(gcnArchName="gfx950")
            props[i].uuid.bytes = uuid
        _bench._rocm_mall_size.cache_clear()
        try:
            with (
                patch.object(
                    _bench.torch.cuda, "get_device_properties", side_effect=props.get
                ),
                patch.object(
                    _bench, "_hsa_cache_beyond_l2", side_effect=sizes.get
                ) as hsa,
            ):
                self.assertEqual(
                    [_bench._rocm_mall_size(d) for d in (1, 2, 1, 2)], [64, 256] * 2
                )
                self.assertEqual(hsa.call_count, 2)
        finally:
            _bench._rocm_mall_size.cache_clear()

    @unittest.skipIf(not torch.version.hip, "ROCm only")
    @unittest.skipIf(not torch.cuda.is_available(), "needs a GPU")
    def test_rocm_mall_size_queries_hsa(self):
        from torch._inductor.runtime import benchmarking as _bench

        props = torch.cuda.get_device_properties(0)
        arch = props.gcnArchName.split(":", 1)[0]
        hsa_size = _bench._hsa_cache_beyond_l2(bytes(getattr(props.uuid, "bytes", b"")))
        _bench._rocm_mall_size.cache_clear()
        try:
            size = _bench._rocm_mall_size(0)
            if hsa_size:
                self.assertEqual(size, hsa_size)
            if arch in ("gfx942", "gfx950"):
                # a partitioned GPU (e.g. DPX) reports its share of the 256 MB
                self.assertGreater(size, 0)
                self.assertLessEqual(size, 256 * 1024 * 1024)
        finally:
            _bench._rocm_mall_size.cache_clear()
        # no agent has this UUID
        self.assertIsNone(_bench._hsa_cache_beyond_l2(b"f" * 16))

    @parametrize(
        "hip_value,triton",
        ((None, True), ("mock-hip", True), ("mock-hip", False), ("mock-hip", "broken")),
    )
    def test_inductor_benchmarker_flush_reads_on_rocm(self, hip_value, triton):
        # ROCm flushes by reading a float32 buffer twice with a Triton kernel (zero_()
        # leaves dirty lines whose write-back the timed call pays, and ATen's loads
        # skip the Infinity Cache on MI300); CUDA keeps the int32 zero_() flush.
        from torch._inductor.runtime import benchmarking as _bench

        calls = []

        class FakeBuffer:
            def zero_(self):
                calls.append("zero_")

        class FakeDeviceInterface:
            def synchronize(self):
                pass

        class FakeEvent:
            def record(self):
                pass

            def elapsed_time(self, other):
                return 1.0

        class FakeInductorBenchmarker(InductorBenchmarker):
            def get_device_cache_size(self, device_type=None):
                return 4

            def get_event_pairs(self, iters, device_type=None):
                return [(FakeEvent(), FakeEvent()) for _ in range(iters)]

        empty_calls = []

        def fake_empty(*args, **kwargs):
            empty_calls.append((args, kwargs))
            return FakeBuffer()

        flush_passes = []

        def fake_read_flush(buffer, passes):
            flush_passes.append(passes)
            if triton == "broken":
                raise RuntimeError("Triton compile failed")
            return lambda: calls.append("read")

        with (
            patch.object(
                _bench, "get_interface_for_device", return_value=FakeDeviceInterface()
            ),
            patch.object(_bench.torch, "empty", side_effect=fake_empty),
            patch.object(_bench.torch.cuda, "current_device", return_value=0),
            patch.object(_bench, "_rocm_mall_size", return_value=256),
            patch.object(_bench, "_rocm_read_flush", side_effect=fake_read_flush),
            patch.object(
                _bench.inductor_config, "autotune_cudagraph_benchmarking", False
            ),
            patch.object(torch.version, "hip", hip_value),
            patch.object(_bench, "has_triton", return_value=bool(triton)),
        ):
            FakeInductorBenchmarker().benchmark_gpu(
                lambda: calls.append("call"),
                estimation_iters=2,
                memory_warmup_iters=3,
                benchmark_iters=4,
                is_vetted_benchmarking=True,
                device_type="cuda",
            )

        (size,), kwargs = empty_calls[0]
        if hip_value and triton == "broken":
            # a Triton failure falls back to zero_() on the read-flush-sized buffer
            self.assertEqual((size, kwargs["dtype"]), ((4 + 256) // 4, torch.float32))
            flush, warmup_flushes, first = "zero_", 3, []
        elif hip_value and not triton:
            # no Triton: the CUDA zero_() flush, which only covers the L2
            self.assertEqual((size, kwargs["dtype"]), (4 // 4, torch.int))
            self.assertEqual(flush_passes, [])
            flush, warmup_flushes, first = "zero_", 3, []
        elif hip_value:
            self.assertEqual((size, kwargs["dtype"]), ((4 + 256) // 4, torch.float32))
            # two read passes per flush; the warmup runs half as many flushes,
            # rounded up
            self.assertEqual(flush_passes, [2])
            # one extra flush right after creating it, to catch Triton failures
            flush, warmup_flushes, first = "read", 2, ["read"]
        else:
            self.assertEqual((size, kwargs["dtype"]), (4 // 4, torch.int))
            flush, warmup_flushes, first = "zero_", 3, []
        self.assertEqual(
            calls,
            ["call", "zero_"]
            + first
            + [flush, "call"] * 2
            + [flush] * warmup_flushes
            + [flush, "call"] * 4,
        )


@unittest.skipIf(
    not torch.cuda.is_available() or torch.version.hip is not None, "requires CUDA"
)
class TestBenchmarkPreStartSleep(TestCase):
    def _trace(self, sleep_us, max_autotune_gemm=True):
        events = []
        real_sleep = torch.cuda._sleep
        x = torch.randn(256, 256, device="cuda")

        def fn():
            events.append("call")
            return x @ x

        def sleep(cycles):
            events.append(("sleep", cycles))
            real_sleep(cycles)

        with (
            patch("torch._inductor.config.benchmark_pre_start_sleep_us", sleep_us),
            patch("torch._inductor.config.max_autotune", False),
            patch("torch._inductor.config.max_autotune_gemm", max_autotune_gemm),
            patch.object(torch.cuda, "_sleep", sleep),
        ):
            InductorBenchmarker().benchmark_gpu(
                fn, estimation_iters=3, memory_warmup_iters=1, benchmark_iters=4
            )
        return events

    def test_sleep_precedes_every_timed_call(self):
        events = self._trace(50.0)
        # the first call is the untimed warmup; every timed call follows a sleep
        self.assertEqual(events[0], "call")
        timed = events[1:]
        self.assertEqual(len(timed), 2 * (3 + 4))
        for sleep, call in zip(timed[::2], timed[1::2]):
            self.assertEqual(call, "call")
            self.assertEqual(sleep[0], "sleep")
            clock_khz = torch.cuda.get_device_properties(0).clock_rate
            self.assertGreaterEqual(sleep[1], int(50.0 * clock_khz / 1000))

    def test_zero_disables_sleep(self):
        events = self._trace(0.0)
        self.assertEqual(events, ["call"] * (1 + 3 + 4))

    def test_no_sleep_without_max_autotune(self):
        events = self._trace(50.0, max_autotune_gemm=False)
        self.assertEqual(events, ["call"] * (1 + 3 + 4))


def _fake_choice(name, extern=False):
    from torch._inductor.ir import ChoiceCaller
    from torch._inductor.select_algorithm import ExternKernelCaller

    choice = object.__new__(ExternKernelCaller if extern else ChoiceCaller)
    choice.name = name
    return choice


class TestNearTieRebenchmark(TestCase):
    def _run(self, timings, rebench, preference=1.05, reps=3):
        from torch._inductor.select_algorithm import rebenchmark_near_ties

        calls = []

        def benchmark_fn(choices):
            calls.append([c.name for c in choices])
            return {c: rebench[c.name] for c in choices}

        with (
            patch(
                "torch._inductor.config.max_autotune_extern_gemm_preference",
                preference,
            ),
            patch(
                "torch._inductor.config.max_autotune_near_tie_rebenchmark_reps", reps
            ),
        ):
            return rebenchmark_near_ties(benchmark_fn, timings), calls

    def test_extern_vs_template_tie_is_rebenchmarked(self):
        t1, t2 = _fake_choice("t1"), _fake_choice("t2")
        mm = _fake_choice("mm", extern=True)
        # t1 and t2 are the top two, but the decision is t1 against the extern
        timings = {t1: 1.00, t2: 1.01, mm: 1.04}
        out, calls = self._run(timings, {"t1": 1.10, "mm": 0.99})
        self.assertEqual(calls, [["mm", "t1"], ["t1", "mm"], ["mm", "t1"]])
        # each keeps its min over the original and re-benchmarked samples
        self.assertEqual(out, {t1: 1.00, t2: 1.01, mm: 0.99})

    def test_rebenchmark_just_past_decision_boundary(self):
        t1, mm = _fake_choice("t1"), _fake_choice("mm", extern=True)
        # 1.06 is just past the 1.05 preference, where the template would win
        timings = {t1: 1.00, mm: 1.06}
        out, calls = self._run(timings, {"t1": 1.01, "mm": 1.02})
        self.assertEqual(len(calls), 3)
        self.assertEqual(out, {t1: 1.00, mm: 1.02})

    def test_no_rebenchmark_outside_band(self):
        t1, mm = _fake_choice("t1"), _fake_choice("mm", extern=True)
        for mm_timing in (1.20, 0.98):
            timings = {t1: 1.00, mm: mm_timing}
            out, calls = self._run(timings, {"t1": 0.5, "mm": 0.5})
            self.assertEqual(calls, [])
            self.assertIs(out, timings)

    def test_no_rebenchmark_without_extern(self):
        t1, t2 = _fake_choice("t1"), _fake_choice("t2")
        timings = {t1: 1.00, t2: 1.01}
        out, calls = self._run(timings, {"t1": 0.5, "t2": 0.5})
        self.assertEqual(calls, [])
        self.assertIs(out, timings)

    def test_disabled_without_preference(self):
        t1, mm = _fake_choice("t1"), _fake_choice("mm", extern=True)
        timings = {t1: 1.00, mm: 1.01}
        for preference, reps in ((1.0, 3), (1.05, 0)):
            out, calls = self._run(timings, {"t1": 0.5, "mm": 0.5}, preference, reps)
            self.assertEqual(calls, [])
            self.assertIs(out, timings)

    def test_failed_rebenchmark_keeps_original_sample(self):
        t1, mm = _fake_choice("t1"), _fake_choice("mm", extern=True)
        timings = {t1: 1.00, mm: 1.01}
        out, _ = self._run(timings, {"t1": float("inf"), "mm": 0.9})
        self.assertEqual(out, {t1: 1.00, mm: 0.9})

    def test_autotune_benchmark_rebenchmarks_except_collectives(self):
        from torch._inductor.select_algorithm import AlgorithmSelectorCache

        t1, mm = _fake_choice("t1"), _fake_choice("mm", extern=True)
        for is_collective, expected_calls in ((False, 4), (True, 1)):
            calls = []

            def benchmark_fn(choices):
                calls.append([c.name for c in choices])
                return {c: {"t1": 1.00, "mm": 1.01}[c.name] for c in choices}

            with (
                patch.object(
                    AlgorithmSelectorCache,
                    "make_benchmark_fn",
                    lambda *a, **k: benchmark_fn,
                ),
                patch(
                    "torch._inductor.config.max_autotune_extern_gemm_preference", 1.05
                ),
            ):
                AlgorithmSelectorCache().benchmark(
                    [t1, mm], [], None, None, is_collective=is_collective
                )
            self.assertEqual(len(calls), expected_calls)


class TestGpuBenchmarkDeviceTypes(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_default_delegates_to_get_gpu_type(self):
        # _get_default_gpu_device_type is a thin delegate to
        # torch._inductor.utils.get_gpu_type, which owns GPU discovery
        # (DeviceInterface.is_gpu()) and multi-GPU disambiguation. Patching
        # get_gpu_type at the module attribute is picked up because the
        # delegate imports it by name at each call, sidestepping its
        # functools.cache.
        sentinel = "privateuse1_test_device"
        with patch("torch._inductor.utils.get_gpu_type", return_value=sentinel):
            self.assertEqual(_get_default_gpu_device_type(), sentinel)


_BENCHMARKING = "torch._inductor.runtime.benchmarking"


class TestTritonBenchmarkingContext(TestCase):
    def setUp(self):
        super().setUp()
        _triton_benchmarking_context.cache_clear()
        self.addCleanup(_triton_benchmarking_context.cache_clear)

    @staticmethod
    def _fake_collector():
        """A triton.magnon.collector stub whose benchmarking() counts entries and
        records whether it is active."""
        collector = types.ModuleType("triton.magnon.collector")
        collector.entered = 0
        collector.active = False

        @contextlib.contextmanager
        def benchmarking():
            collector.entered += 1
            collector.active = True
            try:
                yield
            finally:
                collector.active = False

        collector.benchmarking = benchmarking
        return collector

    @staticmethod
    def _patch_compile_iq(*, collect="1", collector=None, flags=None, fbtriton=True):
        """Patch TRITON_COMPILE_IQ_COLLECT (None unsets it), fbtriton detection, and a
        stub triton.magnon package.

        `collector` becomes triton.magnon.collector; None makes importing it fail.
        `flags` maps triton.magnon.flags function names to their return values; None
        makes importing triton.magnon.flags fail.
        """
        magnon = types.ModuleType("triton.magnon")
        magnon.__path__ = []
        modules = {"triton.magnon": magnon, "triton.magnon.collector": collector}
        if flags is None:
            modules["triton.magnon.flags"] = None
        else:
            magnon.flags = types.ModuleType("triton.magnon.flags")
            for name, value in flags.items():
                setattr(magnon.flags, name, lambda value=value: value)
            modules["triton.magnon.flags"] = magnon.flags
        stack = contextlib.ExitStack()
        stack.enter_context(patch.dict(os.environ))
        os.environ.pop("TRITON_COMPILE_IQ_COLLECT", None)
        if collect is not None:
            os.environ["TRITON_COMPILE_IQ_COLLECT"] = collect
        stack.enter_context(patch.dict(sys.modules, modules))
        stack.enter_context(
            patch("torch.utils._triton.has_triton_compile_iq", return_value=fbtriton)
        )
        return stack

    def test_enters_collector_benchmarking_context(self):
        collector = self._fake_collector()
        seen_active = []
        with self._patch_compile_iq(collector=collector):
            Benchmarker().benchmark_cpu(
                lambda: seen_active.append(collector.active), warmup=0, rep=0
            )
        self.assertEqual(collector.entered, 1)
        self.assertTrue(seen_active)
        self.assertTrue(all(seen_active))
        self.assertFalse(collector.active)

    def test_do_bench_using_profiling_enters_collector_benchmarking_context(self):
        from torch._inductor import utils as inductor_utils

        def fake_do_bench_using_profiling(fn, warmup, rep, is_vetted_benchmarking):
            fn()
            return 1.0

        collector = self._fake_collector()
        seen_active = []
        with (
            self._patch_compile_iq(collector=collector),
            patch.object(
                inductor_utils,
                "_do_bench_using_profiling",
                side_effect=fake_do_bench_using_profiling,
            ),
        ):
            inductor_utils.do_bench_using_profiling(
                lambda: seen_active.append(collector.active)
            )
        self.assertEqual(collector.entered, 1)
        self.assertEqual(seen_active, [True])
        self.assertFalse(collector.active)

    def test_import_error_falls_back_to_nullcontext(self):
        with (
            self._patch_compile_iq(collector=None),
            self.assertLogs(_BENCHMARKING, level="WARNING") as logs,
        ):
            self.assertIs(_triton_benchmarking_context(), contextlib.nullcontext)
            Benchmarker().benchmark_cpu(lambda: None, warmup=0, rep=0)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("TRITON_COMPILE_IQ_COLLECT", logs.output[0])

    def test_collect_follows_magnon_flag_parsing(self):
        with self._patch_compile_iq(
            collect="0",
            collector=self._fake_collector(),
            flags={"collect_enabled": False},
        ):
            self.assertIs(_triton_benchmarking_context(), contextlib.nullcontext)

    def test_collect_without_magnon_flags_treats_any_value_as_on(self):
        collector = self._fake_collector()
        with self._patch_compile_iq(collect="0", collector=collector):
            self.assertIs(_triton_benchmarking_context(), collector.benchmarking)

    def test_without_fbtriton_skips_collector_import(self):
        with self._patch_compile_iq(collector=self._fake_collector(), fbtriton=False):
            self.assertIs(_triton_benchmarking_context(), contextlib.nullcontext)

    def test_collect_unset_uses_nullcontext(self):
        with self._patch_compile_iq(collect=None, collector=self._fake_collector()):
            self.assertIs(_triton_benchmarking_context(), contextlib.nullcontext)


if __name__ == "__main__":
    run_tests()
